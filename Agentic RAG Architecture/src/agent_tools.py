"""
Agentic RAG: the toolbox.

In Agentic RAG the LLM is an *agent* that is handed several tools and decides,
on its own, which to call (and in what order) to answer a question. This file
defines those tools and describes them to the model in OpenAI's "function calling"
format.

The five tools:
  - document_search : semantic + keyword search over your Notion/PDF index (RAG core)
  - sql_query       : safe read-only SQL over your PostgreSQL database
  - web_search      : DuckDuckGo web search for external/current info
  - calculator      : exact arithmetic
  - current_datetime: today's date/time (for "this week", "last month", etc.)

Each tool is a plain Python function that takes simple arguments and returns a
STRING (the "observation" the agent reads). TOOLS is the JSON schema list we pass
to the model; TOOL_FUNCS maps a tool name to its function.
"""
import ast
import operator
from datetime import datetime

import config


# --- Tool 1: document search (the RAG core) --------------------------------
def document_search(query: str) -> str:
    """Search the Notion/PDF index and return the most relevant chunks as text."""
    from src.hybrid_retriever import hybrid_search
    from src.reranker import rerank
    hits = hybrid_search(query)
    top = rerank(query, hits, config.TOP_K_FINAL)
    if not top:
        return "No relevant documents found."
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in top)


# --- Tool 2: SQL over PostgreSQL -------------------------------------------
def sql_query(question: str) -> str:
    """Answer a question about structured data by running safe read-only SQL."""
    from src.postgres_retriever import query
    return query(question)


# --- Tool 3: web search (DuckDuckGo, no key) -------------------------------
def web_search(query: str) -> str:
    """Search the web for external/current information."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
    except ImportError:
        return "Web search unavailable — run: python -m pip install ddgs"
    try:
        out = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=5):
                out.append(f"{r.get('title','')} — {r.get('body','')} ({r.get('href','')})")
        return "\n".join(out) if out else "No web results."
    except Exception as e:
        return f"Web search failed: {type(e).__name__}: {e}"


# --- Tool 4: calculator (safe arithmetic) ----------------------------------
_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a plain arithmetic expression (no variables, no functions)."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception:
        return f"Could not evaluate: {expression!r}"


# --- Tool 5: current date/time ---------------------------------------------
def current_datetime(_: str = "") -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%A, %Y-%m-%d %H:%M")


# --- Registry: JSON schemas (for the model) + dispatch (name -> function) ---
TOOLS = [
    {"type": "function", "function": {
        "name": "document_search",
        "description": "Search internal knowledge base (Notion pages, PDFs) for policies, docs, how-tos.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what to search for"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "sql_query",
        "description": "Query the PostgreSQL database for structured facts (users, roles, counts, records, dates).",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "the question to answer with SQL"}}, "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the public web for current or external information not in the docs or database.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "web search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '12 * 2000'.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "arithmetic expression"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "current_datetime",
        "description": "Get the current date and time.",
        "parameters": {"type": "object", "properties": {}}}},
]

TOOL_FUNCS = {
    "document_search": document_search,
    "sql_query": sql_query,
    "web_search": web_search,
    "calculator": calculator,
    "current_datetime": current_datetime,
}
