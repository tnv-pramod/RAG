"""
Phase 5: Branched RAG orchestrator.

Flow:
    question
      -> router picks branches            (src/router.py)
      -> each branch retrieves its own way:
           notion / pdf -> hybrid search over embeddings   (semantic + keyword)
           postgres     -> safe read-only SQL              (NOT embedded)
      -> merge all branch results (Reciprocal Rank Fusion)
      -> re-rank the merged shortlist
      -> LLM writes one grounded answer

This is separate from the plain `pipeline.ask()` so the simple path (and the
evaluation harness) keep working untouched.
"""
import config
from src.router import route, available_branches
from src.hybrid_retriever import _rrf_merge
from src.reranker import rerank
from src.generator import generate_answer
from src.postgres_retriever import looks_like_sql


def _retrieve_branch(branch: str, query: str) -> list[dict]:
    """Fetch candidates from one branch, each in its own native way."""
    if branch in ("notion", "pdf", "txt"):
        from src.hybrid_retriever import hybrid_search
        return hybrid_search(query, source_type=branch)[: config.TOP_K_PER_BRANCH]
    if branch == "postgres":
        from src.postgres_retriever import retrieve as pg_retrieve
        return pg_retrieve(query)[: config.TOP_K_PER_BRANCH]
    return []


def branched_ask(question: str) -> dict:
    # 1. Router decides which sources to use.
    #    Shortcut: if the user typed raw SQL, send it straight to postgres.
    if looks_like_sql(question) and "postgres" in available_branches():
        branches = ["postgres"]
    else:
        branches = route(question)

    # 2. Each selected branch retrieves independently.
    per_branch = {}
    all_lists = []
    for b in branches:
        hits = _retrieve_branch(b, question)
        per_branch[b] = len(hits)
        if hits:
            all_lists.append(hits)

    # 3. Merge every branch's ranked list into one (Reciprocal Rank Fusion).
    merged = _rrf_merge(*all_lists, k=config.RRF_K) if all_lists else []
    candidates = merged[: config.TOP_K_RERANK_IN]

    # 4. Re-rank the shortlist and 5. generate one grounded answer.
    top_chunks = rerank(question, candidates, config.TOP_K_FINAL)
    answer = generate_answer(question, top_chunks) if top_chunks else \
        "I couldn't find anything relevant in the connected sources."

    return {
        "question": question,
        "branches_used": branches,       # which sources the router picked
        "branch_hit_counts": per_branch,  # how many results each branch returned
        "answer": answer,
        "sources": [
            {"id": c["id"], "source": c["source"], "source_type": c.get("source_type", "doc")}
            for c in top_chunks
        ],
        "chunks": top_chunks,
    }
