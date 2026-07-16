"""
Phase 7: Adaptive RAG orchestrator.

This is where the "traffic controller" from src/adaptive.py is actually used. It
classifies the question, then runs one of three strategies:

    strategy   what happens
    --------   ------------------------------------------------------------------
    none       Answer directly from the model — NO retrieval at all. Best for
               greetings, general knowledge, and simple math.
    single     Ordinary RAG: retrieve once (hybrid search), re-rank, then answer.
    multi      Multi-step retrieval: break the question into sub-questions,
               retrieve for EACH, merge everything, re-rank, then answer.

It reuses the same building blocks as the rest of the project (hybrid_search,
rerank, generate_answer), so Adaptive RAG is really just smart *routing* around
tools you already have — it doesn't reinvent retrieval.

Kept separate from the plain pipeline.ask() so existing paths and the evaluation
harness are untouched. Use it via:  python ask_adaptive.py "your question"
"""
from openai import OpenAI

import config
from src.adaptive import classify, decompose
from src.hybrid_retriever import hybrid_search, _rrf_merge
from src.reranker import rerank
from src.generator import generate_answer

_client = OpenAI(api_key=config.OPENAI_API_KEY)


def _direct_answer(question: str) -> str:
    """The 'none' strategy: answer straight from the model, with no documents."""
    resp = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Answer the question directly and concisely."},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def adaptive_ask(question: str) -> dict:
    # 1. Decide how much retrieval this question needs.
    strategy, reason = classify(question)
    print(f"  [adaptive] strategy = {strategy}  ({reason})")

    # 2a. NONE -> no retrieval, answer directly.
    if strategy == "none":
        answer = _direct_answer(question)
        return {
            "question": question, "strategy": strategy, "reason": reason,
            "subquestions": [], "answer": answer, "sources": [], "chunks": [],
        }

    # 2b. MULTI -> split into sub-questions and retrieve for each, then merge.
    if strategy == "multi":
        subquestions = decompose(question)
        print(f"  [adaptive] sub-questions: {subquestions}")
        per_sub = [hybrid_search(sq) for sq in subquestions]
        candidates = _rrf_merge(*per_sub, k=config.RRF_K)[: config.TOP_K_RERANK_IN]
    # 2c. SINGLE -> ordinary one-shot retrieval.
    else:
        subquestions = [question]
        candidates = hybrid_search(question)

    # 3. Re-rank the gathered candidates and 4. write one grounded answer.
    top_chunks = rerank(question, candidates, config.TOP_K_FINAL)
    answer = generate_answer(question, top_chunks) if top_chunks else \
        "I couldn't find anything relevant in the documents."

    return {
        "question": question,
        "strategy": strategy,
        "reason": reason,
        "subquestions": subquestions,
        "answer": answer,
        "sources": [{"id": c["id"], "source": c["source"]} for c in top_chunks],
        "chunks": top_chunks,
    }
