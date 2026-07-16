"""
Ties every phase together into one call: ask a question, get a cited answer.

Phase 4 adds an OPTIONAL long-term USER memory layer. Pass a user_id and the
pipeline will:
  - recall durable facts it has learned about that user (across ALL past chats)
    and use them to tailor HOW it answers, and
  - after answering, extract any new durable facts from the user's message and
    save them for the future.

Follow-up questions within the current chat are handled with a short live
transcript passed in as `history_text` (kept in RAM by chat.py) - this is only
used to rewrite pronouns/ellipsis so retrieval works, and is NOT persisted.

Leave user_id and history_text out (the defaults) and this behaves exactly like
the original memory-less RAG - which is what the evaluation harness relies on.
"""
import config
from src.hybrid_retriever import hybrid_search
from src.reranker import rerank
from src.generator import generate_answer


def ask(question: str, user_id: str = None, history_text: str = "") -> dict:
    # --- Resolve follow-ups using the current chat's live transcript (if any) ---
    if history_text.strip():
        from src.condenser import condense_question
        search_query = condense_question(question, history_text)
    else:
        search_query = question

    # --- Long-term memory: recall what we know about this user ---
    user_facts = []
    memory = None
    if user_id:
        from src.user_memory import UserMemory
        memory = UserMemory()
        user_facts = memory.recall(user_id, search_query)
    user_facts_text = "\n".join(f"- {f}" for f in user_facts)

    # --- Core RAG (unchanged), searching with the standalone question ---
    candidates = hybrid_search(search_query)                            # Phase 2: hybrid retrieval
    top_chunks = rerank(search_query, candidates, config.TOP_K_FINAL)    # Phase 2: re-rank
    answer = generate_answer(                                            # Phase 1 + memory
        question, top_chunks, history=history_text, user_facts=user_facts_text
    )

    # --- Learn new durable facts from what the user just said ---
    new_facts = []
    if user_id:
        from src.fact_extractor import extract_facts
        new_facts = extract_facts(question)
        for fact in new_facts:
            memory.store_fact(user_id, fact)

    return {
        "question": question,
        "search_query": search_query,     # the standalone question we searched with
        "answer": answer,
        "recalled_facts": user_facts,     # user facts we used this turn
        "learned_facts": new_facts,       # new user facts we saved this turn
        "sources": [{"id": c["id"], "source": c["source"]} for c in top_chunks],
        "chunks": top_chunks,             # kept around for the Phase 3 faithfulness eval
    }
