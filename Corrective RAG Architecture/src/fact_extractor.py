"""
Phase 4: Fact extraction for long-term user memory.

After a user sends a message, we ask the LLM: "does this contain any DURABLE fact
about the user worth remembering?" Durable = a preference, background detail, goal,
or constraint that would still be true in a future conversation.

Examples:
  "I'm a beginner in Python and prefer short answers"
      -> ["The user is a beginner in Python", "The user prefers short answers"]
  "How do I use a for loop?"
      -> []   (a question, not a fact about the user)
  "Thanks!"
      -> []   (transient, nothing to remember)

Extracting facts (instead of storing the whole message) keeps memory small, clean,
and searchable, and avoids remembering throwaway chatter.
"""
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_EXTRACT_SYSTEM = (
    "You extract durable facts about the USER from their message - stable things "
    "like preferences, background, goals, or constraints that would still be true "
    "in a future conversation. Do NOT include questions, one-off requests, or "
    "transient remarks. Write each fact as a short third-person statement starting "
    "with 'The user'. Output one fact per line. If there are no durable facts, "
    "output exactly: NONE"
)


def extract_facts(message: str) -> list[str]:
    """Return a list of durable user facts found in the message (possibly empty)."""
    if not message.strip():
        return []

    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": message},
        ],
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()
    if raw.upper() == "NONE" or not raw:
        return []

    facts = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-•* ").strip()  # tidy any bullet formatting
        if line and line.upper() != "NONE":
            facts.append(line)
    return facts
