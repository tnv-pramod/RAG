"""
RAG-Fusion — generate several versions of the question, not just one.

=========================  THE ARCHITECTURE  =========================

A single phrasing of a question only retrieves the chunks that happen to match
THAT wording. Ask "how do I get my money back?" and you might miss the chunk titled
"Refund policy" simply because you didn't use the word "refund".

RAG-Fusion fixes this: it asks the LLM to rewrite the question into several
alternative search queries (different words, different angles), retrieves for EACH
of them, and then fuses all the result lists together. Chunks that show up for
multiple phrasings rise to the top.

This file just generates the alternative queries; the fusion + answering lives in
src/fusion_pipeline.py.
"""
import json

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_SYSTEM = (
    "You expand a user's question into alternative search queries for a retrieval "
    "system. Produce {n} DIFFERENT rephrasings that use different words/synonyms or "
    "approach the question from a slightly different angle, while keeping the same "
    "intent. Keep each short. "
    'Respond ONLY as JSON: {{"queries": ["...", "..."]}}'
)


def generate_query_variations(question: str, n: int = None) -> list[str]:
    """Return n alternative phrasings of the question ([] on failure)."""
    n = n or config.FUSION_NUM_QUERIES
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM.format(n=n)},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
            temperature=0.4,   # a little variety helps produce genuinely different queries
        )
        queries = json.loads(resp.choices[0].message.content).get("queries", [])
        return [q.strip() for q in queries if isinstance(q, str) and q.strip()][:n]
    except Exception:
        return []
