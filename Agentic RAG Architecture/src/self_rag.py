"""
Phase 9: Self-RAG — the model reflects on its own retrieval and its own answer.

=========================  THE ARCHITECTURE  =========================

Plain RAG always retrieves, always trusts what it got, and never checks its own
answer. Self-RAG makes the model *reflect* at each step using small yes/no style
judgements the paper calls "reflection tokens":

    question
       │
       ▼
   ┌────────────────────┐
   │ RETRIEVE?           │  Does this question even need documents?
   │ (reflection token)  │   no → answer directly
   └─────────┬──────────┘
             │ yes
             ▼
       retrieve chunks
             │
             ▼
   ┌────────────────────┐
   │ IsREL               │  Which retrieved passages are actually relevant?
   │ (per passage)       │   keep only those
   └─────────┬──────────┘
             ▼
        write an answer
             │
             ▼
   ┌────────────────────┐
   │ IsSUP + IsUSE       │  Is the answer SUPPORTED by the passages? Is it USEFUL?
   │ (self-critique)     │
   └─────────┬──────────┘
             │
     supported? ── yes ──▶ done
             │
             no  → reflect: reformulate the query, retrieve again, retry
                            (up to SELF_RAG_MAX_ATTEMPTS)

The whole point: the model polices *itself*. It decides when to look things up,
throws out irrelevant passages, and refuses to settle for an answer its own
evidence doesn't support — it tries again instead.

This file provides the reflection helpers; the loop that uses them lives in
src/self_rag_pipeline.py.
"""
import json

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)


def _json_call(system: str, user: str) -> dict:
    """Small helper: one JSON-mode chat call, returns {} on any failure."""
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return {}


# --- Reflection token 1: RETRIEVE? -----------------------------------------
def needs_retrieval(question: str) -> bool:
    """Decide whether the question needs document retrieval at all."""
    data = _json_call(
        "Decide if answering this question needs looking up documents/knowledge, "
        "or if it can be answered directly (greeting, small talk, simple math, "
        'common knowledge). Respond JSON: {"retrieve": true}',
        question,
    )
    return bool(data.get("retrieve", True))  # default: retrieve (safe)


# --- Reflection token 2: IsREL (relevance of each passage) ------------------
def grade_relevance(question: str, chunks: list[dict]) -> list[bool]:
    """Return per-chunk relevance flags (True = relevant). Defaults to all True."""
    if not chunks:
        return []
    numbered = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks))
    data = _json_call(
        "For each passage, decide if it is RELEVANT to answering the question "
        '(be strict). Respond JSON: {"grades":[{"id":0,"relevant":true}]}',
        f"QUESTION: {question}\n\nPASSAGES:\n{numbered}",
    )
    verdict = [True] * len(chunks)
    for g in data.get("grades", []):
        i = g.get("id")
        if isinstance(i, int) and 0 <= i < len(chunks):
            verdict[i] = bool(g.get("relevant", True))
    return verdict


# --- Reflection token 3: IsSUP (is the answer supported by the passages?) ---
def assess_support(question: str, answer: str, chunks: list[dict]) -> str:
    """Return "fully", "partial", or "no" — how well the passages support the answer."""
    context = "\n\n".join(c["text"] for c in chunks) or "(no passages)"
    data = _json_call(
        "Judge how well the PASSAGES support the ANSWER's claims. Reply with "
        'one of "fully", "partial", "no". Respond JSON: {"support":"fully"}',
        f"QUESTION: {question}\n\nANSWER: {answer}\n\nPASSAGES:\n{context}",
    )
    support = str(data.get("support", "partial")).lower()
    return support if support in ("fully", "partial", "no") else "partial"


# --- Reflection token 4: IsUSE (is the answer useful?) ----------------------
def assess_utility(question: str, answer: str) -> int:
    """Return a usefulness score 1-5 for how well the answer addresses the question."""
    data = _json_call(
        "Rate from 1 (useless) to 5 (fully answers it) how USEFUL the answer is "
        'for the question. Respond JSON: {"utility": 4}',
        f"QUESTION: {question}\n\nANSWER: {answer}",
    )
    try:
        return max(1, min(5, int(data.get("utility", 3))))
    except (TypeError, ValueError):
        return 3


# --- Used on retry: rewrite the query to retrieve better next time ----------
def reformulate(question: str) -> str:
    """Rewrite the question into a different search query for the next retrieval."""
    data = _json_call(
        "Rewrite the question as a different, more specific search query that "
        'might retrieve better passages. Respond JSON: {"query":"..."}',
        question,
    )
    return (data.get("query") or question).strip()
