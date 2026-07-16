"""
Ask a question using Agentic RAG.

An LLM agent decides which tools to use — document search, SQL database, web
search, calculator, date/time — and can chain several before answering. The
terminal shows each tool call so you can watch the agent reason.

Setup:
    python -m pip install -r requirements.txt   # includes psycopg + ddgs
    set POSTGRES_URL in .env for the sql_query tool

Usage:
    python ask_agent.py "How many active mentors do we have, and what does the payout policy say?"
    python ask_agent.py "If we have 12 active mentors each paid 2000, what's the total?"
"""
import sys

from src.agent_pipeline import agent_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_agent.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = agent_ask(question)

    if result["steps"]:
        print("\nTOOLS USED:")
        for s in result["steps"]:
            print(f"  - {s['tool']}({s['args']})")
    print("\nANSWER:\n" + result["answer"])


if __name__ == "__main__":
    main()
