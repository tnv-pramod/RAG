"""
FLARE — Forward-Looking Active REtrieval.

=========================  THE ARCHITECTURE  =========================

Ordinary RAG retrieves ONCE, up front, then generates the whole answer. That's a
problem for long answers: you don't know everything you'll need until you're partway
through writing. A fact needed in sentence 4 might not have been retrieved by the
original question.

FLARE retrieves *during* generation, driven by the model's own uncertainty:

    retrieve once for the question  →  seed context
    loop, sentence by sentence:
        1. DRAFT the next sentence (look ahead at what you're about to say)
        2. check the model's CONFIDENCE in that draft (token probabilities)
        3. if it's UNCERTAIN about the upcoming content:
               use the draft as a search query → retrieve fresh evidence
               → REGENERATE that sentence, now grounded in the new context
           else: keep the sentence as-is
        4. append the sentence; stop when the answer is complete

"Forward-looking" = it drafts the *upcoming* sentence first, then retrieves for it.
"Active" = retrieval is triggered on demand by low confidence, not on a fixed
schedule. So evidence is fetched exactly where and when the model needs it.

Confidence comes from the OpenAI logprobs: we look at the least-confident token in
the drafted sentence. If even one token is very low-probability (below
FLARE_CONFIDENCE_THRESHOLD), the model is "unsure" and we retrieve.
"""
import math

from openai import OpenAI

import config
from src.hybrid_retriever import hybrid_search

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_SYSTEM = (
    "You are answering a question using the provided context. Write ONLY the NEXT "
    "single sentence that continues the answer. Ground it in the context. When the "
    "answer is already complete, reply with exactly: [DONE]"
)


def _format(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks) or "(no context yet)"


def _next_sentence(question: str, answer_so_far: str, context: str) -> tuple[str, float, bool]:
    """
    Draft the next sentence and measure confidence.
    Returns (sentence, min_token_probability, done).
    """
    user = (f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\n"
            f"ANSWER SO FAR: {answer_so_far or '(nothing yet)'}\n\nNext sentence:")
    resp = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": _SYSTEM},
                  {"role": "user", "content": user}],
        temperature=0.0,
        logprobs=True,   # so we can read per-token confidence
    )
    text = (resp.choices[0].message.content or "").strip()
    done = (text == "[DONE]" or text == "")

    # Least-confident token → the model's weakest spot in this sentence.
    min_prob = 1.0
    lp = resp.choices[0].logprobs
    if lp and lp.content:
        min_prob = min(math.exp(tok.logprob) for tok in lp.content)
    return text, min_prob, done


def flare_ask(question: str) -> dict:
    # Seed context with one ordinary retrieval on the question.
    seed = hybrid_search(question)[: config.TOP_K_FINAL]
    used = {c["id"]: c for c in seed}
    context = _format(list(used.values()))

    sentences = []
    for step in range(1, config.FLARE_MAX_SENTENCES + 1):
        # 1. Draft the upcoming sentence and 2. check confidence.
        draft, min_prob, done = _next_sentence(question, " ".join(sentences), context)
        if done:
            break

        # 3. If uncertain, retrieve for THIS upcoming sentence and regenerate.
        if min_prob < config.FLARE_CONFIDENCE_THRESHOLD:
            print(f"  [flare] sentence {step}: low confidence ({min_prob:.2f}) -> "
                  f"retrieving for draft: {draft!r}")
            fresh = hybrid_search(draft)[: config.TOP_K_FINAL]   # forward-looking retrieval
            for c in fresh:
                used[c["id"]] = c
            context = _format(list(used.values()))
            draft, min_prob, done = _next_sentence(question, " ".join(sentences), context)
            if done:
                break
        else:
            print(f"  [flare] sentence {step}: confident ({min_prob:.2f})")

        sentences.append(draft)

    return {
        "question": question,
        "answer": " ".join(sentences),
        "sources": [{"id": c["id"], "source": c["source"]} for c in used.values()],
        "chunks": list(used.values()),
    }
