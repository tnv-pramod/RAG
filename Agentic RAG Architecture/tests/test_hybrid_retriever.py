from src.hybrid_retriever import _rrf_merge


def test_rrf_merge_favors_items_ranked_high_in_both_lists():
    vector_hits = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    keyword_hits = [{"id": "b"}, {"id": "a"}, {"id": "d"}]

    merged = _rrf_merge(vector_hits, keyword_hits, k=60)
    merged_ids = [m["id"] for m in merged]

    # "a" and "b" appear near the top of both lists, so they should rank
    # above "c" and "d", which each only appear in one list.
    assert merged_ids.index("a") < merged_ids.index("c")
    assert merged_ids.index("b") < merged_ids.index("d")


def test_rrf_merge_dedupes_shared_ids():
    vector_hits = [{"id": "a"}]
    keyword_hits = [{"id": "a"}]
    merged = _rrf_merge(vector_hits, keyword_hits, k=60)
    assert len(merged) == 1
