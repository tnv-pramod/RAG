"""
Diagnose your Branched RAG sources: prints what config actually loaded and tests
each connection. Run this whenever a branch "isn't hitting".

    python check_sources.py
"""
import sys

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _mask(secret: str) -> str:
    if not secret:
        return "(empty)"
    return secret[:8] + "…" + secret[-4:] if len(secret) > 14 else "(set)"


def main():
    print("=== Config actually loaded by the app ===")
    print(f"  OPENAI_API_KEY   : {_mask(config.OPENAI_API_KEY)}")
    print(f"  NOTION_API_KEY   : {_mask(config.NOTION_API_KEY)}")
    print(f"  NOTION_PAGE_ID   : {config.NOTION_PAGE_ID or '(empty)'}")
    print(f"  POSTGRES_URL     : {_mask(config.POSTGRES_URL)}")
    print(f"  POSTGRES_TABLES  : {config.POSTGRES_TABLES or '(all public tables)'}")
    print()

    # --- Which branches will actually be available to the router? ---
    from src.router import available_branches
    active = available_branches()
    print(f"Branches the router can choose from: {', '.join(active) or '(none)'}")
    if "postgres" not in active:
        print("  -> postgres is OFF. POSTGRES_URL is empty in the .env for THIS folder.")
        print("     Edit .env here and set POSTGRES_URL, then re-run this check.")
    print()

    # --- Test the PostgreSQL connection directly ---
    if config.POSTGRES_URL:
        print("=== Testing PostgreSQL connection ===")
        try:
            import psycopg
        except ImportError:
            print('  psycopg NOT installed. Run: python -m pip install "psycopg[binary]"')
            return
        try:
            from src.postgres_retriever import parse_url
            clean_url, schema = parse_url(config.POSTGRES_URL)
            options = {"options": f"-c search_path={schema}"} if schema else {}
            with psycopg.connect(clean_url, **options) as conn:
                with conn.cursor() as cur:
                    # Who / where are we actually connected as?
                    cur.execute("SELECT current_database(), current_user, current_schema()")
                    db, who, cur_schema = cur.fetchone()
                    print(f"  Connected to database '{db}' as '{who}'  (search_path schema: {schema}, current_schema: {cur_schema})")

                    # ALL tables in the DB (from the catalog — NOT privilege-filtered)
                    cur.execute(
                        "SELECT schemaname, tablename FROM pg_catalog.pg_tables "
                        "WHERE schemaname NOT IN ('pg_catalog', 'information_schema') "
                        "ORDER BY schemaname, tablename"
                    )
                    catalog = cur.fetchall()

                    # Tables your ROLE can actually read columns from (what the SQL branch sees)
                    cur.execute(
                        "SELECT DISTINCT table_schema, table_name FROM information_schema.columns "
                        "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') "
                        "ORDER BY table_schema, table_name"
                    )
                    readable = cur.fetchall()

            if catalog:
                print("  Tables that exist in this database:")
                for sch, t in catalog:
                    print(f"    - {sch}.{t}")
            else:
                print("  NO user tables exist in this database.")
                print("  => You're almost certainly connected to the WRONG DATABASE.")
                print("     Check the /DATABASE part of POSTGRES_URL points to your app's db.")

            if catalog and not readable:
                print("  WARNING: tables exist but your login has NO read access to them.")
                print("           The SQL branch can only see tables it can read. Grant access, e.g.:")
                print("             GRANT USAGE ON SCHEMA public TO your_role;")
                print("             GRANT SELECT ON ALL TABLES IN SCHEMA public TO your_role;")
        except Exception as e:
            print(f"  Connection FAILED: {type(e).__name__}: {e}")
            print("  Check host/port/user/password/dbname in POSTGRES_URL and that the server is running.")
    else:
        print("Skipping PostgreSQL test — POSTGRES_URL is empty.")


if __name__ == "__main__":
    main()
