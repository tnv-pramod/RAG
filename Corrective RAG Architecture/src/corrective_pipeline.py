"""
Phase 8: Corrective RAG (CRAG) orchestrator.

Steps:
  1. Retrieve chunks from the document index (Chroma + BM25).
  2. Grade each chunk for relevance to the question.
  3. Choose an action from the grades:
       CORRECT    - every chunk is relevant   -> answer from those chunks.
       INCORRECT  - no chunk is relevant      -> discard them, WEB SEARCH, answer
                                                  from the web results instead.
       AMBIGUOUS  - some relevant, some not   -> keep the good chunks AND add web
                                                  search results, then answer.
  4. Write one grounded answer from the final (corrected) context.

Self-contained: it only uses the base retrieval (hybrid_search), the base answer
generator, and the CRAG helpers in src/corrective.py. It does not touch the
adaptive, branched, or any other pipeline.

Use it via:  python ask_corrective.py "your question"
"""
import config
from src.hybrid_retriever import hybrid_search
from src.generator import generate_answer
from src.corrective import grade_documents, web_search


def corrective_ask(question: str) -> dict:
    # 1. Retrieve from the document index.
    candidates = hybrid_search(question)

    # 2. Grade each retrieved chunk for relevance.
    verdicts = grade_documents(question, candidates)
    relevant = [c for c, ok in zip(candidates, verdicts) if ok]
    n_rel, n = len(relevant), len(candidates)

    # 3. Decide the corrective action.
    used_web = False
    if n > 0 and n_rel == n:
        action = "CORRECT"                 # all good -> trust the retrieved chunks
        final = relevant
    elif n_rel == 0:
        action = "INCORRECT"               # none good -> replace with web results
        final = web_search(question)
        used_web = True
    else:
        action = "AMBIGUOUS"               # mixed -> keep good chunks + add web
        final = relevant + web_search(question)
        used_web = True

    print(f"  [corrective] {n_rel}/{n} chunks relevant -> action = {action}"
          f"{' (+ web search)' if used_web else ''}")

    # 4. Answer from the corrected context. Keep only the top few for a tight prompt.
    final = final[: config.TOP_K_FINAL]
    answer = generate_answer(question, final) if final else \
        "I couldn't find or verify a reliable answer for that."

    return {
        "question": question,
        "action": action,
        "used_web": used_web,
        "relevant_count": n_rel,
        "retrieved_count": n,
        "answer": answer,
        "sources": [
            {"id": c["id"], "source": c["source"], "source_type": c.get("source_type", "doc")}
            for c in final
        ],
        "chunks": final,
    }
