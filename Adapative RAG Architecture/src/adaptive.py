"""
Phase 7: Adaptive RAG — match the retrieval effort to the question.

=========================  THE ARCHITECTURE  =========================

Plain RAG always does the same thing: retrieve, then answer. That's wasteful for
easy questions ("hi", "what is 2+2?") and too weak for hard ones ("compare our
refund policy with our cancellation policy and say which is stricter"), which
really need several lookups.

Adaptive RAG adds a small "traffic controller" in front of retrieval. It first
CLASSIFIES how complex the question is, then routes to the cheapest strategy that
will actually work:

    question
       │
       ▼
   ┌───────────────┐
   │  classify      │   (one small LLM call)
   │  complexity    │
   └──────┬─────────┘
          │
   ┌──────┼───────────────────────────┐
   ▼      ▼                           ▼
 "none"  "single"                   "multi"
 answer  retrieve ONCE              break into sub-questions,
 directly then answer               retrieve for EACH, then answer
 (no     (normal RAG)               (multi-step retrieval)
 lookup)

Why this helps:
  - "none"   saves a retrieval + is faster for questions the model already knows.
  - "single" is ordinary RAG — the right default for most factual lookups.
  - "multi"  handles questions that need several pieces of evidence, which a
             single search would only partly cover.

This file provides the two LLM helpers the controller needs:
  - classify()  -> decide "none" / "single" / "multi"
  - decompose() -> split a complex question into smaller sub-questions

The orchestration that USES them lives in src/adaptive_pipeline.py.
"""
import json

from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

# --- Strategy classifier ---------------------------------------------------
_CLASSIFY_SYSTEM = (
    "You are a router for a retrieval system. Decide how much document retrieval a "
    "question needs, and reply with ONE of these strategies:\n"
    '  "none"   - the question is a greeting, small talk, simple math, or general '
    "knowledge the assistant can answer WITHOUT looking anything up.\n"
    '  "single" - a straightforward factual question answerable from ONE retrieval '
    "over the documents.\n"
    '  "multi"  - a complex question that needs SEVERAL pieces of information '
    "(comparisons, multi-part, multi-hop) and so needs multiple retrievals.\n"
    'Respond ONLY as JSON: {"strategy": "single", "reason": "short reason"}'
)


def classify(question: str) -> tuple[str, str]:
    """Return (strategy, reason). Falls back to 'single' — the safe default — on error."""
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": _CLASSIFY_SYSTEM},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        data = json.loads(resp.choices[0].message.content)
        strategy = data.get("strategy", "single")
        if strategy not in ("none", "single", "multi"):
            strategy = "single"
        return strategy, data.get("reason", "")
    except Exception:
        return "single", "classifier fell back to single retrieval"


# --- Question decomposer (used only for the "multi" strategy) --------------
_DECOMPOSE_SYSTEM = (
    "Break the user's complex question into 2-4 smaller, self-contained "
    "sub-questions that together cover everything needed to answer it. Each "
    "sub-question should be searchable on its own. "
    'Respond ONLY as JSON: {"subquestions": ["...", "..."]}'
)


def decompose(question: str) -> list[str]:
    """Split a complex question into sub-questions. Falls back to [question] on error."""
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": _DECOMPOSE_SYSTEM},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        subs = json.loads(resp.choices[0].message.content).get("subquestions", [])
        subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()]
        return subs[: config.ADAPTIVE_MAX_SUBQUESTIONS] or [question]
    except Exception:
        return [question]
