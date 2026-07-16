"""
Chat with your RAG system, WITH memory.

Unlike ask.py (which answers one question and forgets), this keeps a running
conversation so follow-up questions work:

    You: What is the leave policy?
    Bot: ... (answer)
    You: what about remote work?      <-- understood as "the remote work policy"
    Bot: ... (answer)

The conversation is saved under memory_store/<session>.json, so you can close
this and resume the same session later with the same session name.

Usage:
    python chat.py                 # new session (auto-named by date/time)
    python chat.py my-session      # named session (resumes if it already exists)

Commands while chatting:
    /new     start a fresh session (forget the current conversation context)
    /clear   erase this session's saved memory
    /exit    quit
"""
import sys
from datetime import datetime

from src.pipeline import ask
from src.memory import ConversationMemory

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _new_session_id() -> str:
    return "session-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def main():
    session_id = sys.argv[1] if len(sys.argv) > 1 else _new_session_id()
    print(f"Chat session: {session_id}")
    print("Type your question. Commands: /new  /clear  /exit\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not question:
            continue
        if question == "/exit":
            print("Bye.")
            break
        if question == "/new":
            session_id = _new_session_id()
            print(f"Started new session: {session_id}\n")
            continue
        if question == "/clear":
            ConversationMemory(session_id).clear()
            print("Memory cleared for this session.\n")
            continue

        result = ask(question, session_id=session_id)

        # Show the rewritten question when it differs, so you can SEE memory working.
        if result["search_query"] != question:
            print(f"  (searched as: {result['search_query']})")

        print(f"Bot: {result['answer']}")
        print(f"     sources: {', '.join(s['source'] for s in result['sources'])}\n")


if __name__ == "__main__":
    main()
