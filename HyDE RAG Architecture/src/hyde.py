"""
Phase 6: HyDE — Hypothetical Document Embeddings.

The problem HyDE solves: a short question ("what's the refund window?") often
embeds poorly, because it looks nothing like the *documents* that answer it. Its
vector lands far from the passages you actually want.

The trick: before searching, ask the LLM to write a short, confident, made-up
answer to the question — a "hypothetical document". That passage reads like real
reference text, so its embedding sits much closer to the true answer chunks. We
then search the vector store with the HYPOTHETICAL's embedding instead of the raw
question's.

Important: the hypothetical may be factually wrong — that's fine. We never show it
to the user or answer from it. It's used only as a better *search probe*; the real
answer still comes from the actual chunks it retrieves.

Keyword (BM25) search keeps using the ORIGINAL question, because exact words
(names, codes) matter there and a hypothetical passage would only add noise.
"""
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_HYDE_SYSTEM = (
    "Write a short, plausible passage (2-4 sentences) that could appear in a "
    "reference document and would directly answer the user's question. Write it "
    "as confident factual prose, as if quoted from documentation. Do NOT say you "
    "are unsure or that you lack information — just write the hypothetical answer."
)


def generate_hypothetical(question: str) -> str:
    """Return a short hypothetical answer passage to use as the vector-search probe."""
    if not question.strip():
        return question
    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _HYDE_SYSTEM},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip() or question
