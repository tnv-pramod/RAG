"""
PostgreSQL retriever — the "database" tool for Agentic RAG.

Structured data isn't embedded; it's queried. This turns a plain-English question
into a safe, read-only SQL SELECT, runs it, and returns the rows as text.

Safety (the SQL is written by an LLM):
  - Only a single SELECT is ever allowed (no INSERT/UPDATE/DELETE/DROP, no stacked
    statements). Anything else is rejected before it touches the database.
  - The connection is opened read-only, so even a clever query can't write.
  - Results are hard-capped with a LIMIT.

Handles real-world connection strings: it strips ORM-only params (e.g. Prisma's
?schema=), puts the schema on the search_path, and quotes mixed-case names like
"Login" so table names resolve.
"""
import re

import config

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|"
    r"comment|copy|merge|call|do|vacuum|analyze)\b",
    re.IGNORECASE,
)
_SIMPLE_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
_INCOMPATIBLE_PARAMS = (
    "schema", "pgbouncer", "connection_limit", "pool_timeout",
    "socket_timeout", "statement_cache_size", "sslaccept", "prepared_statements",
)


def _quote_ident(name: str) -> str:
    """Quote an identifier unless it's a simple all-lowercase name."""
    return name if _SIMPLE_IDENT.match(name) else '"' + name.replace('"', '""') + '"'


def parse_url(url: str) -> tuple[str, str]:
    """Clean an ORM-style URL for psycopg and return (clean_url, schema)."""
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    parts = urlsplit(url)
    params = dict(parse_qsl(parts.query))
    schema = params.get("schema", "public")
    for bad in _INCOMPATIBLE_PARAMS:
        params.pop(bad, None)
    clean = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))
    return clean, schema


def _connect():
    try:
        import psycopg
    except ImportError as e:
        raise RuntimeError('psycopg not installed. Run: python -m pip install "psycopg[binary]"') from e
    if not config.POSTGRES_URL:
        raise RuntimeError("POSTGRES_URL is missing. Add it to your .env")
    url, _schema = parse_url(config.POSTGRES_URL)
    return psycopg.connect(url)


def _schema_text(conn) -> str:
    """Describe tables/columns across all non-system schemas, with quoted names."""
    allow = [t.strip().lower() for t in (config.POSTGRES_TABLES or "").split(",") if t.strip()]
    sql = (
        "SELECT table_schema, table_name, column_name, data_type "
        "FROM information_schema.columns "
        "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') "
    )
    params = []
    if allow:
        sql += "AND lower(table_name) = ANY(%s) "
        params.append(allow)
    sql += "ORDER BY table_schema, table_name, ordinal_position"

    tables: dict[str, list[str]] = {}
    with conn.cursor() as cur:
        cur.execute(sql, params or None)
        for schema, table, col, dtype in cur.fetchall():
            name = _quote_ident(table) if schema == "public" else f"{_quote_ident(schema)}.{_quote_ident(table)}"
            tables.setdefault(name, []).append(f"{col} ({dtype})")
    lines = [f"- {t}({', '.join(cols)})" for t, cols in tables.items()]
    return "\n".join(lines) if lines else "(no tables found)"


def _generate_sql(question: str, schema: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    system = (
        "You translate a question into ONE PostgreSQL SELECT query. Read-only "
        "(SELECT only). Use only the tables/columns given, and write each table "
        "name EXACTLY as shown including any schema prefix (e.g. \"Login\".users). "
        "Return ONLY the SQL — no explanation, no markdown fences."
    )
    resp = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"}],
        temperature=0.0,
    )
    sql = resp.choices[0].message.content.strip()
    sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.IGNORECASE).strip()
    return sql.rstrip(";").strip()


def _is_safe_select(sql: str) -> bool:
    if ";" in sql:
        return False
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        return False
    return not _FORBIDDEN.search(sql)


def _rows_to_text(columns: list[str], rows: list[tuple]) -> str:
    if not rows:
        return "(query ran, but returned no rows)"
    return "\n".join(" | ".join(f"{c}: {v}" for c, v in zip(columns, r)) for r in rows)


def query(question: str) -> str:
    """
    Agent tool entry point: natural-language question -> safe SQL -> rows as text.
    Returns a human-readable string (never raises) so the agent can read the result.
    """
    try:
        with _connect() as conn:
            try:
                conn.read_only = True
            except Exception:
                pass
            _url, schema_name = parse_url(config.POSTGRES_URL)
            if schema_name and schema_name != "public":
                try:
                    with conn.cursor() as cur:
                        cur.execute(f'SET search_path TO {_quote_ident(schema_name)}, public')
                except Exception:
                    pass

            schema = _schema_text(conn)
            sql = _generate_sql(question, schema)
            if not _is_safe_select(sql):
                return f"Refused unsafe SQL: {sql[:120]}"
            safe_sql = f"SELECT * FROM ({sql}) AS _q LIMIT {config.POSTGRES_MAX_ROWS}"
            with conn.cursor() as cur:
                cur.execute(safe_sql)
                columns = [d.name for d in cur.description]
                rows = cur.fetchall()
            return f"SQL: {sql}\nResult:\n{_rows_to_text(columns, rows)}"
    except Exception as e:
        return f"Database error: {type(e).__name__}: {e}"
