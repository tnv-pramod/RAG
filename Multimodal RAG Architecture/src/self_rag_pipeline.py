"""
Phase 9: Self-RAG orchestrator — the self-reflection loop.

Flow (each reflection token is a small LLM judgement from src/self_rag.py):
  1. RETRIEVE?  If the question doesn't need documents, answer directly and stop.
  2. Otherwise retrieve, then grade each passage's relevance (IsREL) and keep the
     relevant ones.
  3. Write an answer, then self-critique it: IsSUP (supported by the passages?) and
     IsUSE (useful?).
  4. If the answer is "fully" supported, stop. If not, REFLECT: reformulate the
     query, retrieve again, and retry — up to SELF_RAG_MAX_ATTEMPTS. Keep the best
     answer seen across attempts.

Self-contained: uses only the base retrieval (hybrid_search) and the base answer
generator, plus the reflection helpers. No other pipeline is involved.

Use it via:  python ask_self.py "your question"
"""
from openai import OpenAI

import config
from src.hybrid_retriever import hybrid_search
from src.generator import generate_answer
from src.self_rag import (
    needs_retrieval, grade_relevance, assess_support, assess_utility, reformulate,
)

_client = OpenAI(api_key=config.OPENAI_API_KEY)

# Rank support levels so we can keep the "best" answer across retries.
_SUPPORT_RANK = {"no": 0, "partial": 1, "fully": 2}


def _direct_answer(question: str) -> str:
    """Answer with no retrieval (used when RETRIEVE? says no)."""
    resp = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": "Answer the question directly and concisely."},
                  {"role": "user", "content": question}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def self_rag_ask(question: str) -> dict:
    # 1. Reflection: does this need retrieval at all?
    if not needs_retrieval(question):
        print("  [self-rag] RETRIEVE? no -> answering directly")
        answer = _direct_answer(question)
        return {
            "question": question, "retrieved": False, "attempts": 0,
            "support": "n/a", "utility": assess_utility(question, answer),
            "answer": answer, "sources": [], "chunks": [],
        }

    print("  [self-rag] RETRIEVE? yes")
    query = question
    best = None  # keeps the strongest attempt so far

    for attempt in range(1, config.SELF_RAG_MAX_ATTEMPTS + 1):
        # 2. Retrieve + grade relevance (IsREL).
        candidates = hybrid_search(query)
        rel = grade_relevance(question, candidates)
        relevant = [c for c, ok in zip(candidates, rel) if ok][: config.TOP_K_FINAL]

        # 3. Answer, then self-critique (IsSUP + IsUSE).
        answer = generate_answer(question, relevant) if relevant else \
            "The retrieved documents don't seem to contain the answer."
        support = assess_support(question, answer, relevant)
        utility = assess_utility(question, answer)
        print(f"  [self-rag] attempt {attempt}: {len(relevant)}/{len(candidates)} relevant, "
              f"IsSUP={support}, IsUSE={utility}  (query: {query!r})")

        current = {
            "question": question, "retrieved": True, "attempts": attempt,
            "support": support, "utility": utility, "answer": answer,
            "sources": [{"id": c["id"], "source": c["source"],
                         "source_type": c.get("source_type", "doc")} for c in relevant],
            "chunks": relevant,
        }

        # 4. Keep the best-so-far (by support, then utility).
        if best is None or (_SUPPORT_RANK[support], utility) > (_SUPPORT_RANK[best["support"]], best["utility"]):
            best = current

        # Good enough? stop. Otherwise reflect and retry with a new query.
        if support == "fully":
            break
        if attempt < config.SELF_RAG_MAX_ATTEMPTS:
            query = reformulate(question)
            print(f"  [self-rag] answer not fully supported -> reformulating and retrying")

    # Report the TOTAL number of attempts made (not the index of the winning one).
    best["attempts"] = attempt
    return best


# Backwards-friendly alias
def ask(question: str) -> dict:
    return self_rag_ask(question)
