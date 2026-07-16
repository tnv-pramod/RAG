"""
Phase 5 (Branched RAG): the router.

The router looks at the question and decides WHICH source(s) to search — instead
of blindly hitting all of them. It's the "brain" of Branched RAG.

  - "What does the leave policy say?"        -> notion / pdf (written knowledge)
  - "How many users signed up last month?"   -> postgres (structured data)
  - "Summarise the handbook and our headcount" -> pdf + postgres

If the router is unsure or its output can't be parsed, it safely falls back to
"search everything", so a bad routing decision never means a missing answer.
"""
import json

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

# Short description of each branch so the LLM can route sensibly.
_BRANCH_HELP = {
    "notion": "internal notes & knowledge pages written in Notion (concepts, policies, how-tos)",
    "pdf":    "uploaded PDF documents (reports, handbooks, manuals)",
    "postgres": "a SQL database of structured/tabular data (users, orders, counts, dates, numbers, records)",
}


def available_branches() -> list[str]:
    """Branches that are actually usable given the current config."""
    branches = []
    for b in config.BRANCHES:
        if b == "postgres" and not config.POSTGRES_URL:
            continue  # postgres branch needs a connection string to exist
        branches.append(b)
    return branches


def route(question: str) -> list[str]:
    """Return the subset of branches worth searching for this question."""
    branches = available_branches()
    if len(branches) <= 1:
        return branches  # nothing to decide

    catalog = "\n".join(f"- {b}: {_BRANCH_HELP.get(b, b)}" for b in branches)
    system = (
        "You route a question to the most relevant data sources. Choose one or more "
        "from the list. Prefer the SQL database for counts/numbers/records, and the "
        "document sources for explanations/policies/how-tos. When unsure, include more. "
        'Respond ONLY as JSON: {"branches": ["notion", "postgres"]}'
    )
    user = f"Sources:\n{catalog}\n\nQuestion: {question}"
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        picked = json.loads(resp.choices[0].message.content).get("branches", [])
        chosen = [b for b in picked if b in branches]
        return chosen or branches   # empty pick -> search everything
    except Exception:
        return branches             # any failure -> safe fallback: all branches
