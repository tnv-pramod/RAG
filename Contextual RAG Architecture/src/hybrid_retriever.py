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


# Set True (via set_verbose) to print the dense/sparse retrieval breakdown — the
# CLI turns this on so you can SEE the hybrid search working; the eval leaves it off.
_VERBOSE = False


def set_verbose(on: bool) -> None:
    global _VERBOSE
    _VERBOSE = on


def hybrid_search(query: str, source_type: str = None) -> list[dict]:
    """
    Hybrid retrieval: run BOTH a dense (vector) and a sparse (BM25 keyword) search,
    then merge their rankings with Reciprocal Rank Fusion into one candidate list.

    Pass source_type ("notion" / "pdf" / "txt") to restrict to one source.
    """
    vector_hits = vector_search(query, config.TOP_K_VECTOR, source_type=source_type)
    keyword_hits = keyword_search(query, config.TOP_K_BM25, source_type=source_type)
    merged = _rrf_merge(vector_hits, keyword_hits, k=config.RRF_K)

    if _VERBOSE:
        vids = {h["id"] for h in vector_hits}
        kids = {h["id"] for h in keyword_hits}
        print(f"  [hybrid] vector(dense): {len(vector_hits)} hits | "
              f"BM25(sparse): {len(keyword_hits)} hits | "
              f"in both: {len(vids & kids)} | merged (RRF): {len(merged)}")

    return merged[: config.TOP_K_RERANK_IN]
