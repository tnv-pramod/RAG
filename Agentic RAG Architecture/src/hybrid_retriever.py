"""
Phase 2: Combine vector search + BM25 keyword search into one ranked list,
using Reciprocal Rank Fusion (RRF) - a simple, well-tested way to merge two
different ranking systems without hand-tuning score weights.
"""
import config
from src.vector_store import vector_search
from src.keyword_store import keyword_search


def _rrf_merge(*ranked_lists: list[dict], k: int) -> list[dict]:
    scores: dict[str, float] = {}
    lookup: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item["id"]] = scores.get(item["id"], 0.0) + 1.0 / (k + rank + 1)
            lookup[item["id"]] = item
    merged_ids = sorted(scores, key=scores.get, reverse=True)
    return [lookup[i] for i in merged_ids]


def hybrid_search(query: str, source_type: str = None) -> list[dict]:
    """
    Run both search types and merge their rankings into one candidate list.

    Pass source_type ("notion" / "pdf" / "txt") to search only that branch —
    Branched RAG uses this to retrieve from each document source separately.
    """
    vector_hits = vector_search(query, config.TOP_K_VECTOR, source_type=source_type)
    keyword_hits = keyword_search(query, config.TOP_K_BM25, source_type=source_type)
    merged = _rrf_merge(vector_hits, keyword_hits, k=config.RRF_K)
    return merged[: config.TOP_K_RERANK_IN]
