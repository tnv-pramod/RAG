"""
Phase 2: Cross-encoder-style re-ranking.

A "real" cross-encoder model (e.g. sentence-transformers CrossEncoder) scores
the query and each chunk *together*, which is more accurate than scoring them
separately the way vector search does - but it drags in a heavy dependency
(PyTorch). To keep this project light for a first build, we get the same
"query + chunk together" scoring behavior by asking the chat model to score
every candidate in one call. Swap this out for a local cross-encoder later
if you want to cut cost/latency at higher volume.
"""
import json
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_RERANK_INSTRUCTIONS = """You are a relevance scorer. Given a QUESTION and a numbered \
list of CANDIDATES, score how well each candidate would help answer the question, \
from 0 (irrelevant) to 10 (directly answers it).

Respond with ONLY this JSON shape, one entry per candidate:
{"scores": [{"id": 0, "score": 7}, {"id": 1, "score": 2}]}"""


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []

    numbered = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(candidates))
    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _RERANK_INSTRUCTIONS},
            {"role": "user", "content": f"QUESTION: {query}\n\nCANDIDATES:\n{numbered}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    try:
        scored = json.loads(response.choices[0].message.content)["scores"]
        order = sorted(scored, key=lambda x: x["score"], reverse=True)
        ranked = [candidates[item["id"]] for item in order if 0 <= item["id"] < len(candidates)]
        return ranked[:top_k] or candidates[:top_k]
    except (json.JSONDecodeError, KeyError, TypeError, IndexError):
        # Never let a scoring hiccup take down the whole pipeline - fall back
        # to the hybrid-search order instead.
        return candidates[:top_k]
