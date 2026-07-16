"""
Phase 1, Step 3 (generation) using the Phase 2 versioned prompt template.
"""
from openai import OpenAI

import config
from src.prompt_loader import load_prompt

_client = OpenAI(api_key=config.OPENAI_API_KEY)


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i+1}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks)
    )


def generate_answer(question: str, chunks: list[dict], history: str = "",
                    user_facts: str = "") -> str:
    prompt = load_prompt()
    context = _format_context(chunks)
    user_msg = prompt["user_template"].format(context=context, question=question)

    # Memory layer: if we have conversation history, prepend it so the answer is
    # coherent with what was said earlier. Default "" keeps old callers unchanged.
    if history.strip():
        user_msg = (
            f"CONVERSATION SO FAR (for context; answer only the final question):\n"
            f"{history}\n\n{user_msg}"
        )

    # Long-term memory: what we durably know about this user. Used to personalise
    # tone/level, NOT as a source of facts to answer from (that's the context).
    if user_facts.strip():
        user_msg = (
            f"WHAT YOU KNOW ABOUT THIS USER (use to tailor HOW you answer, e.g. "
            f"depth and tone; do not treat as document facts):\n{user_facts}\n\n{user_msg}"
        )

    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content
