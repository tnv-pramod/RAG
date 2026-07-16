"""
Agentic RAG orchestrator — the agent loop.

The LLM plans and acts in a loop:

    question
       │
       ▼
   ┌────────────────────┐
   │ LLM decides:        │  answer now, or call a tool?
   │ answer or use tool? │
   └─────────┬──────────┘
             │ tool call(s)
             ▼
        run the tool(s)  (document_search / sql_query / web_search / ...)
             │
             ▼
        feed results back ──▶ loop (up to AGENT_MAX_STEPS)
             │
             ▼ no more tools needed
        final grounded answer

Unlike the other pipelines (which follow a FIXED path), the agent chooses its own
path: it may search documents, then query the database, then do a calculation —
all for one question — before answering. Powered by OpenAI "function calling".

Use it via:  python ask_agent.py "your question"
"""
import json

from openai import OpenAI

import config
from src.agent_tools import TOOLS, TOOL_FUNCS

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_SYSTEM = (
    "You are a helpful research agent. Answer the user's question using the tools "
    "when they help. Prefer document_search for policies/how-tos, sql_query for "
    "counts/records in the database, web_search for external/current facts, and "
    "calculator for math. You may call several tools, in sequence, before "
    "answering. When you have enough information, give a concise final answer and "
    "mention which source(s) it came from."
)


def agent_ask(question: str) -> dict:
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": question}]
    steps = []  # a record of tool calls, for transparency

    for step in range(1, config.AGENT_MAX_STEPS + 1):
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.0,
        )
        msg = resp.choices[0].message

        # No tool calls -> the agent is done and this is the final answer.
        if not msg.tool_calls:
            return {"question": question, "answer": msg.content or "", "steps": steps}

        # Record the assistant's tool-call turn, then run each tool.
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            func = TOOL_FUNCS.get(name)
            print(f"  [agent] step {step}: calling {name}({args})")
            result = func(**args) if func else f"Unknown tool: {name}"
            steps.append({"tool": name, "args": args, "result": result[:200]})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

    # Ran out of steps — ask the model to answer from what it has gathered.
    messages.append({"role": "user", "content": "Give your best final answer now from what you found."})
    final = _client.chat.completions.create(
        model=config.CHAT_MODEL, messages=messages, temperature=0.0,
    )
    return {"question": question, "answer": final.choices[0].message.content or "", "steps": steps}
