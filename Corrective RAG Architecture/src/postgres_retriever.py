"""
Phase 5 (Branched RAG): the PostgreSQL branch.

Unlike the Notion and PDF branches, this source is NOT embedded. PostgreSQL holds
*structured* data (rows and columns), so the right way to fetch from it is a SQL
query — not a similarity search. This module turns a plain-English question into a
safe, read-only SQL SELECT, runs it, and returns the rows as text "chunks" that
slot into the same pipeline as everything else.

Safety (this matters — the query is written by an LLM):
  - We only ever allow a single SELECT. Anything else (INSERT/UPDATE/DELETE/DROP/…)
    is rejected before it touches the database.
  - The query runs in a READ-ONLY transaction, so even a clever query can't write.
  - Results are hard-capped with a LIMIT so a huge table can't flood the context.

Setup you provide (in .env):
  POSTGRES_URL = postgresql://USER:PASSWORD@HOST:PORT/DATABASE
  POSTGRES_TABLES = (optional) comma-separated tables to expose; blank = all public tables
"""
import re

import config

# Keywords that must never appear — a generated query containing any of these is
# rejected outright rather than executed.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|"
    r"comment|copy|merge|call|do|vacuum|analyze)\b",
    re.IGNORECASE,
)


# Query params that ORMs (Prisma, SQLAlchemy, poolers) add to a URL but psycopg's
# underlying libpq driver rejects. We strip these so a copied ORM URL just works.
_INCOMPATIBLE_PARAMS = (
    "schema", "pgbouncer", "connection_limit", "pool_timeout",
    "socket_timeout", "statement_cache_size", "sslaccept", "prepared_statements",
)


def parse_url(url: str) -> tuple[str, str]:
    """
    Clean an ORM-style connection URL for psycopg and pull out the schema.

    e.g. postgresql://u:p@host:5432/db?schema=public&sslmode=require
         -> ("postgresql://u:p@host:5432/db?sslmode=require", "public")

    Returns (clean_url, schema_name). Schema defaults to "public".
    """
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    parts = urlsplit(url)
    params = dict(parse_qsl(parts.query))
    schema = params.get("schema", "public")
    for bad in _INCOMPATIBLE_PARAMS:
        params.pop(bad, None)
    clean = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))
    return clean, schema


def _connect():
    """Open a psycopg connection. Imported lazily so the app runs without psycopg."""
    try:
        import psycopg
    except ImportError as e:
        raise RuntimeError(
            "psycopg is not installed. Run: python -m pip install \"psycopg[binary]\""
        ) from e
    if not config.POSTGRES_URL:
        raise RuntimeError("POSTGRES_URL is missing. Add your connection string to .env")
    url, _schema = parse_url(config.POSTGRES_URL)
    # search_path is set explicitly (quoted) after connecting — see retrieve().
    return psycopg.connect(url)


_SIMPLE_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def _quote_ident(name: str) -> str:
    """
    Quote an identifier unless it's a simple all-lowercase name.

    PostgreSQL folds unquoted identifiers to lowercase, so a mixed-case schema or
    table (e.g. "Login") must be double-quoted or the query won't find it.
    """
    if _SIMPLE_IDENT.match(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _schema_text(conn) -> str:
    """
    Describe the tables/columns so the LLM can write a valid query.

    Reads column names/types from every NON-system schema (not just "public"), and
    qualifies table names with their schema when it isn't public (e.g.
    "app.unified_profiles"). This way the model always references a real, resolvable
    table regardless of which schema your app uses.

    Set POSTGRES_TABLES in .env to limit which tables are exposed.
    """
    allow = [t.strip().lower() for t in (config.POSTGRES_TABLES or "").split(",") if t.strip()]
    sql = (
        "SELECT table_schema, table_name, column_name, data_type "
        "FROM information_schema.columns "
        "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') "
    )
    params = []
    if allow:
        sql += "AND lower(table_name) = ANY(%s) "   # case-insensitive allowlist match
        params.append(allow)
    sql += "ORDER BY table_schema, table_name, ordinal_position"

    tables: dict[str, list[str]] = {}
    with conn.cursor() as cur:
        cur.execute(sql, params or None)
        for schema, table, col, dtype in cur.fetchall():
            # Qualify + quote so mixed-case names like "Login"."unified_profiles" resolve.
            if schema == "public":
                name = _quote_ident(table)
            else:
                name = f"{_quote_ident(schema)}.{_quote_ident(table)}"
            # Quote mixed-case columns too (e.g. "userId") so the model copies the
            # exact, resolvable form — unquoted Postgres folds them to lowercase.
            tables.setdefault(name, []).append(f"{_quote_ident(col)} ({dtype})")

    lines = [f"- {t}({', '.join(cols)})" for t, cols in tables.items()]
    return "\n".join(lines) if lines else "(no tables found)"


def _generate_sql(question: str, schema: str) -> str:
    """Ask the LLM for ONE read-only SELECT that answers the question."""
    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    system = (
        "You translate a question into ONE PostgreSQL SELECT query. Rules: read-only "
        "(SELECT only, never modify data); use ONLY the tables/columns listed in the "
        "schema, and write each table AND column name EXACTLY as shown — including any "
        "schema prefix (e.g. 'app.users') and any double quotes around mixed-case names "
        "(e.g. \"userId\"). Never strip those quotes: unquoted, PostgreSQL folds names to "
        "lowercase and the query fails. Keep it simple; return ONLY the SQL — no "
        "explanation, no markdown fences."
    )
    user = f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"
    resp = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0,
    )
    sql = resp.choices[0].message.content.strip()
    sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.IGNORECASE).strip()  # strip fences
    return sql.rstrip(";").strip()


def looks_like_sql(text: str) -> bool:
    """True if the input already looks like a query the user typed (starts with SELECT/WITH)."""
    return bool(re.match(r"^\s*(select|with)\b", text or "", re.IGNORECASE))


def _is_safe_select(sql: str) -> bool:
    """A query is safe only if it's a single SELECT with no write/DDL keywords."""
    if ";" in sql:                       # no stacked statements
        return False
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        return False
    if _FORBIDDEN.search(sql):
        return False
    return True


def _rows_to_chunks(columns: list[str], rows: list[tuple]) -> list[dict]:
    """Turn SQL rows into text chunks matching the pipeline's standard shape."""
    chunks = []
    for i, row in enumerate(rows):
        text = " | ".join(f"{col}: {val}" for col, val in zip(columns, row))
        chunks.append({
            "id": f"postgres::row-{i}",
            "source": "postgresql",
            "source_type": "postgres",
            "text": text,
        })
    return chunks


def retrieve(question: str) -> list[dict]:
    """
    The PostgreSQL branch entry point: question -> safe SQL -> rows as text chunks.

    Returns [] on any problem (no connection, unsafe SQL, query error) so a broken
    database branch never takes down the whole answer — the other branches still run.
    """
    try:
        with _connect() as conn:
            # Make the whole SESSION read-only (defense in depth; SELECT-only is
            # also enforced below). This must be set BEFORE any query runs — which
            # is why we can't do "SET TRANSACTION READ ONLY" after introspecting
            # the schema: Postgres rejects it once a query is already in flight.
            try:
                conn.read_only = True
            except Exception:
                pass  # older/!psycopg3 driver: safety still comes from _is_safe_select

            # Put the app's schema on the search_path (properly quoted) so table names
            # resolve WITHOUT a schema prefix — e.g. plain `unified_profiles` works even
            # though the schema is the case-sensitive "Login". This avoids command-line
            # quoting headaches entirely.
            _url, schema_name = parse_url(config.POSTGRES_URL)
            if schema_name and schema_name != "public":
                try:
                    with conn.cursor() as cur:
                        cur.execute(f'SET search_path TO {_quote_ident(schema_name)}, public')
                    print(f'  [postgres] search_path set to {_quote_ident(schema_name)}, public')
                except Exception as e:
                    print(f"  [postgres] could not set search_path ({e})")

            candidate = question.strip().rstrip(";").strip()
            if _is_safe_select(candidate):
                # The user typed a SELECT directly — run it verbatim (still read-only).
                sql = candidate
                print("  [postgres] using your SQL directly (bypassing text-to-SQL)")
            else:
                # Natural-language question — translate it to SQL against the schema.
                schema = _schema_text(conn)
                visible = [ln[2:].split("(")[0] for ln in schema.splitlines() if ln.startswith("- ")]
                print(f"  [postgres] tables visible: {', '.join(visible) or '(none)'}")
                sql = _generate_sql(question, schema)
                if not _is_safe_select(sql):
                    print(f"  [postgres] rejected unsafe query: {sql[:120]}")
                    return []

            safe_sql = f"SELECT * FROM ({sql}) AS _q LIMIT {config.POSTGRES_MAX_ROWS}"
            print(f"  [postgres] running SQL: {sql}")
            with conn.cursor() as cur:
                cur.execute(safe_sql)
                columns = [d.name for d in cur.description]
                rows = cur.fetchall()
            print(f"  [postgres] {len(rows)} row(s) returned")
            return _rows_to_chunks(columns, rows)
    except Exception as e:
        print(f"  [postgres] branch skipped ({type(e).__name__}: {e})")
        return []
