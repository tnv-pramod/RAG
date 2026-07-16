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


def generate_answer(question: str, chunks: list[dict]) -> str:
    prompt = load_prompt()
    context = _format_context(chunks)
    user_msg = prompt["user_template"].format(context=context, question=question)

    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content
