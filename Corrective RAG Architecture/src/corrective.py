"""
Phase 8: Corrective RAG (CRAG) — grade what you retrieved, and fix it if it's bad.

=========================  THE ARCHITECTURE  =========================

Plain RAG trusts whatever the retriever returns. But retrieval sometimes brings
back chunks that are off-topic or wrong — and if you answer from those, you get a
confident but incorrect answer. Corrective RAG adds a quality gate.

    question
       │
       ▼
   retrieve chunks (document index)
       │
       ▼
   ┌──────────────────┐
   │  GRADE each chunk │   is it actually relevant to the question?
   │  for relevance    │
   └────────┬─────────┘
            │
   ┌────────┼──────────────────────────────┐
   ▼        ▼                              ▼
 CORRECT  AMBIGUOUS                     INCORRECT
 (all      (some good, some bad)        (none good)
  good)     keep good chunks +           throw them out,
 use the    add a WEB SEARCH             answer from a
 good        correction                  WEB SEARCH instead
 chunks
            └──────────────┬─────────────┘
                           ▼
                    write the answer

This file provides the two helpers CRAG needs:
  - grade_documents() : ask the LLM which retrieved chunks are truly relevant
  - web_search()      : the "correction" — fetch fresh info from the web when the
                        retrieved chunks aren't good enough

The orchestration that uses them lives in src/corrective_pipeline.py.
"""
import json

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

# --- Retrieval evaluator: is each chunk actually relevant? ------------------
_GRADE_SYSTEM = (
    "You are a strict relevance grader. Given a QUESTION and a numbered list of "
    "retrieved passages, decide for EACH passage whether it contains information "
    "that genuinely helps answer the question. Be strict: off-topic or only "
    "loosely related passages are NOT relevant. "
    'Respond ONLY as JSON: {"grades": [{"id": 0, "relevant": true}, {"id": 1, "relevant": false}]}'
)


def grade_documents(question: str, chunks: list[dict]) -> list[bool]:
    """
    Return a list of booleans aligned with `chunks` — True where the chunk is
    relevant to the question. On any error, treat everything as relevant so the
    pipeline still answers from what it has.
    """
    if not chunks:
        return []
    numbered = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks))
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": _GRADE_SYSTEM},
                {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGES:\n{numbered}"},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        grades = json.loads(resp.choices[0].message.content)["grades"]
        verdict = [True] * len(chunks)
        for g in grades:
            i = g.get("id")
            if isinstance(i, int) and 0 <= i < len(chunks):
                verdict[i] = bool(g.get("relevant", True))
        return verdict
    except Exception:
        return [True] * len(chunks)


# --- Correction step: pull fresh info from the web -------------------------
def web_search(question: str, max_results: int = None) -> list[dict]:
    """
    The CRAG "correction": search the web and return results as chunk dicts.

    Uses DuckDuckGo (no API key). If the package isn't installed or the network is
    unavailable, returns [] gracefully — CRAG then answers from whatever it has.
    """
    max_results = max_results or config.CORRECTIVE_WEB_RESULTS
    try:
        try:
            from ddgs import DDGS          # newer package name
        except ImportError:
            from duckduckgo_search import DDGS   # older package name
    except ImportError:
        print('  [corrective] web search unavailable — run: python -m pip install ddgs')
        return []

    try:
        results = []
        with DDGS() as ddgs:
            for i, r in enumerate(ddgs.text(question, max_results=max_results)):
                title = r.get("title", "")
                body = r.get("body", "")
                url = r.get("href", "web")
                results.append({
                    "id": f"web::{i}",
                    "source": url,
                    "source_type": "web",
                    "text": f"{title} — {body}".strip(" —"),
                })
        return results
    except Exception as e:
        print(f"  [corrective] web search failed ({type(e).__name__}: {e})")
        return []
