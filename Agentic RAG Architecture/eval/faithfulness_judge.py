"""
Phase 3: faithfulness judge.

Faithfulness asks a narrower question than "is this correct?" - it asks
"is every claim in the answer actually backed by the retrieved chunks?"
That's what catches the model confidently making things up.
"""
import json
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_JUDGE_INSTRUCTIONS = """You are a strict fact-checker. Given CONTEXT and an ANSWER, \
decide whether every claim in the ANSWER is directly supported by the CONTEXT.

Respond with ONLY this JSON shape:
{"faithfulness_score": 0.0, "unsupported_claims": []}

1.0 = every claim is supported by the context.
0.0 = the answer is entirely unsupported or fabricated.
Use the range in between for partially-supported answers."""


def score_faithfulness(context: str, answer: str) -> dict:
    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(response.choices[0].message.content)
