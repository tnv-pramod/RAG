"""
Phase 4: Conversation memory.

Plain RAG answers each question in isolation - it has no idea what you asked a
moment ago. This layer remembers the back-and-forth of a conversation so that
follow-up questions ("what about the remote one?", "and how many days?") make
sense.

How it fits the architecture:
  - Memory is SEPARATE from the document index. The Chroma/BM25 index holds your
    *knowledge* (Notion/PDF/txt). Memory holds the *conversation*. They never mix.
  - Each conversation is a "session", saved as one JSON file in MEMORY_DIR, so a
    chat survives even after you close the program and come back later.

A "turn" is one exchange: {"question": ..., "answer": ...}.
"""
import os
import json

import config


class ConversationMemory:
    """Remembers the turns of one chat session and saves them to disk."""

    def __init__(self, session_id: str, max_turns: int = None):
        self.session_id = session_id
        self.max_turns = max_turns or config.MEMORY_MAX_TURNS
        self.path = os.path.join(config.MEMORY_DIR, f"{session_id}.json")
        self.turns: list[dict] = self._load()

    def _load(self) -> list[dict]:
        """Read this session's saved turns from disk (empty list if brand new)."""
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def save(self) -> None:
        """Write all turns back to disk so the conversation persists across runs."""
        os.makedirs(config.MEMORY_DIR, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.turns, f, ensure_ascii=False, indent=2)

    def add_turn(self, question: str, answer: str) -> None:
        """Record one exchange and persist it immediately."""
        self.turns.append({"question": question, "answer": answer})
        self.save()

    def recent(self, n: int = None) -> list[dict]:
        """Return the last n turns (defaults to max_turns) — the ones we send to the LLM."""
        n = n or self.max_turns
        return self.turns[-n:]

    def history_text(self, n: int = None) -> str:
        """
        Format recent turns as a readable transcript for prompts:

            User: ...
            Assistant: ...
            User: ...
            Assistant: ...
        """
        lines = []
        for turn in self.recent(n):
            lines.append(f"User: {turn['question']}")
            lines.append(f"Assistant: {turn['answer']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Forget this session (wipe memory + delete its file)."""
        self.turns = []
        if os.path.exists(self.path):
            os.remove(self.path)
