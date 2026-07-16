"""
RAG-Fusion orchestrator.

Flow:
  1. Rewrite the question into several alternative queries (src/rag_fusion.py).
  2. Retrieve for EACH query (original + variations) using the hybrid retriever.
  3. Fuse ALL the result lists into one ranking with Reciprocal Rank Fusion (RRF).
     Chunks retrieved by multiple phrasings get boosted.
  4. Re-rank the fused shortlist and write the answer.

Note the two levels of fusion:
  - each query already fuses vector + BM25 (that's Hybrid RAG), and
  - RAG-Fusion then fuses across the different QUERY phrasings.

Reuses the base retriever, re-ranker and generator — no new retrieval logic.

Use it via:  python ask_fusion.py "your question"
"""
import config
from src.hybrid_retriever import hybrid_search, _rrf_merge
from src.reranker import rerank
from src.generator import generate_answer
from src.rag_fusion import generate_query_variations


def fusion_ask(question: str) -> dict:
    # 1. Original question + LLM-generated rephrasings (de-duplicated).
    queries = [question] + generate_query_variations(question)
    seen, unique = set(), []
    for q in queries:
        if q.lower() not in seen:
            seen.add(q.lower())
            unique.append(q)

    print("  [fusion] queries:")
    # 2. Retrieve for each query (each retrieval is itself hybrid: vector + BM25).
    per_query = []
    for q in unique:
        hits = hybrid_search(q)
        per_query.append(hits)
        print(f"     - {q!r} -> {len(hits)} hits")

    # 3. Fuse across all the query result lists.
    fused = _rrf_merge(*per_query, k=config.RRF_K) if per_query else []
    candidates = fused[: config.TOP_K_RERANK_IN]
    print(f"  [fusion] fused {len(unique)} queries -> {len(candidates)} unique candidates")

    # 4. Re-rank against the ORIGINAL question, then answer.
    top_chunks = rerank(question, candidates, config.TOP_K_FINAL)
    answer = generate_answer(question, top_chunks) if top_chunks else \
        "I couldn't find anything relevant in the documents."

    return {
        "question": question,
        "queries": unique,
        "answer": answer,
        "sources": [{"id": c["id"], "source": c["source"]} for c in top_chunks],
        "chunks": top_chunks,
    }
