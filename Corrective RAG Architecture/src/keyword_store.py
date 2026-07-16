"""
Phase 2: Traditional BM25 keyword search, to complement vector search.

Vector search is great at "meaning" (e.g. a query like "cute dog videos"
matches on intent), but it can miss very specific terms (e.g. "German
Shepherd"). BM25 nails exact keyword matches, so we run both and merge them.
"""
import pickle
from rank_bm25 import BM25Okapi

import config


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def build_bm25_index(chunks: list[dict]) -> None:
    """Build and save a BM25 index alongside the chunk data it was built from."""
    tokenized = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)


def keyword_search(query: str, top_k: int, source_type: str = None) -> list[dict]:
    """
    Return the top_k chunks with the strongest keyword overlap with the query.

    Pass source_type to restrict results to one branch (notion / pdf / txt).
    """
    with open(config.BM25_INDEX_PATH, "rb") as f:
        data = pickle.load(f)
    bm25, chunks = data["bm25"], data["chunks"]

    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    if source_type:
        ranked = [(c, s) for c, s in ranked if c.get("source_type") == source_type]
    return [c for c, _score in ranked[:top_k]]
