"""
Chat with your RAG system, with LONG-TERM USER MEMORY.

The bot remembers durable facts about *you* (the user) across completely separate
chats. Tell it something about yourself in one run, quit, come back later in a new
run, and it still knows.

    # Monday
    $ python chat.py priya
    You: I'm a beginner in Python and prefer short answers.
    Bot: Got it! ...            (saved: "The user is a beginner in Python", ...)

    # Friday - brand new run, same user
    $ python chat.py priya
    You: How do I use a for loop?
      (recalled about you: The user is a beginner in Python; prefers short answers)
    Bot: <short, beginner-level answer>

The first argument is the USER id (not a session). Facts are stored per user in a
Chroma collection, so different users never see each other's memory.

Within a single run, a short transcript is kept in memory so follow-up questions
("what about the remote one?") still resolve - but that transcript is NOT saved;
only durable facts about you are.

Commands while chatting:
    /facts    show everything the bot remembers about you
    /forget   erase everything the bot remembers about you
    /exit     quit
"""
import sys

import config
from src.pipeline import ask
from src.user_memory import UserMemory

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _history_text(turns: list[dict]) -> str:
    """Format the last few in-RAM turns for follow-up resolution (not persisted)."""
    recent = turns[-config.MEMORY_MAX_TURNS:]
    lines = []
    for t in recent:
        lines.append(f"User: {t['q']}")
        lines.append(f"Assistant: {t['a']}")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print('Usage: python chat.py <user-id>     e.g.  python chat.py priya')
        sys.exit(1)

    user_id = sys.argv[1]
    live_turns: list[dict] = []   # this run's transcript, RAM only

    print(f"Chatting as user: {user_id}")
    print("Commands: /facts  /forget  /exit\n")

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
        if question == "/facts":
            facts = UserMemory().all_facts(user_id)
            if facts:
                print("I remember about you:")
                for f in facts:
                    print(f"  - {f}")
            else:
                print("I don't remember anything about you yet.")
            print()
            continue
        if question == "/forget":
            removed = UserMemory().forget(user_id)
            print(f"Forgot {removed} fact(s) about you.\n")
            continue

        result = ask(question, user_id=user_id, history_text=_history_text(live_turns))
        live_turns.append({"q": question, "a": result["answer"]})

        if result["recalled_facts"]:
            print("  (recalled about you: " + "; ".join(result["recalled_facts"]) + ")")
        print(f"Bot: {result['answer']}")
        if result["learned_facts"]:
            print("  (noted about you: " + "; ".join(result["learned_facts"]) + ")")
        print(f"     sources: {', '.join(s['source'] for s in result['sources'])}\n")


if __name__ == "__main__":
    main()
