"""
Ties every phase together into one call: ask a question, get a cited answer.

Phase 4 adds an OPTIONAL memory layer: pass a session_id and the pipeline will
remember the conversation, rewrite follow-up questions so retrieval still works,
and answer coherently with the earlier turns. Leave session_id out (the default)
and it behaves exactly like the original memory-less RAG - which is what the
evaluation harness relies on.
"""
import config
from src.hybrid_retriever import hybrid_search
from src.reranker import rerank
from src.generator import generate_answer


def ask(question: str, session_id: str = None) -> dict:
    # --- Memory layer (only active when a session_id is given) ---
    memory = None
    history_text = ""
    if session_id:
        from src.memory import ConversationMemory
        from src.condenser import condense_question
        memory = ConversationMemory(session_id)
        history_text = memory.history_text()
        # Rewrite the follow-up into a standalone question SO RETRIEVAL WORKS.
        search_query = condense_question(question, history_text)
    else:
        search_query = question

    # --- Core RAG (unchanged), but searching with the standalone question ---
    candidates = hybrid_search(search_query)                       # Phase 2: hybrid retrieval
    top_chunks = rerank(search_query, candidates, config.TOP_K_FINAL)  # Phase 2: re-rank
    answer = generate_answer(question, top_chunks, history=history_text)  # Phase 1 + memory

    # --- Save this exchange so the next question can see it ---
    if memory:
        memory.add_turn(question, answer)

    return {
        "question": question,
        "search_query": search_query,   # the standalone question we actually searched with
        "answer": answer,
        "sources": [{"id": c["id"], "source": c["source"]} for c in top_chunks],
        "chunks": top_chunks,  # kept around for the Phase 3 faithfulness eval
    }
