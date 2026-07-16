"""
Phase 4: Question condensing (a.k.a. "history-aware retrieval").

The problem: search works on the words in the question. If you ask a follow-up
like "what about the remote one?", those words match nothing useful in the index
- the real subject ("remote work policy") lives in the earlier conversation, not
in this question. So retrieval fails on follow-ups.

The fix: before searching, use the LLM to REWRITE the follow-up into a complete,
standalone question using the conversation so far. For example:

    History:  User: What is the leave policy?    Assistant: ...
    Follow-up: "what about remote?"
    Rewritten: "What is the remote work policy?"

We search with the rewritten question (so retrieval works), but still answer the
user's original wording (so the reply feels natural).

If there's no history, there's nothing to rewrite, so we skip the LLM call
entirely - keeping cost and latency at zero for the first question in a chat.
"""
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_CONDENSE_SYSTEM = (
    "You rewrite a user's follow-up question into a single, self-contained "
    "question using the conversation history. Keep it faithful to what the user "
    "is actually asking. Output ONLY the rewritten question, nothing else. If the "
    "question is already self-contained, return it unchanged."
)


def condense_question(question: str, history_text: str) -> str:
    """Rewrite a follow-up into a standalone question. No history -> return as-is."""
    if not history_text.strip():
        return question

    user_msg = (
        f"Conversation history:\n{history_text}\n\n"
        f"Follow-up question: {question}\n\n"
        f"Rewritten standalone question:"
    )
    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _CONDENSE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,   # deterministic: we want a faithful rewrite, not creativity
    )
    return response.choices[0].message.content.strip()
