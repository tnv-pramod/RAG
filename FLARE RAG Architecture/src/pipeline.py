"""
Ties every phase together into one call: ask a question, get a cited answer.

This is plain RAG: retrieve (hybrid) -> re-rank -> generate a grounded answer.
It's what ask.py and the evaluation harness use.
"""
import config
from src.hybrid_retriever import hybrid_search
from src.reranker import rerank
from src.generator import generate_answer


def ask(question: str) -> dict:
    candidates = hybrid_search(question)                          # Phase 2: hybrid retrieval
    top_chunks = rerank(question, candidates, config.TOP_K_FINAL)  # Phase 2: re-rank
    answer = generate_answer(question, top_chunks)                # Phase 1: generate + cite

    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"id": c["id"], "source": c["source"],
             "image_path": c.get("image_path", "")}   # non-empty for image results
            for c in top_chunks
        ],
        "chunks": top_chunks,  # kept around for the Phase 3 faithfulness eval
    }
