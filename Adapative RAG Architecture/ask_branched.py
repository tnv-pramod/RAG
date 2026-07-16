"""
Ask a question using Branched RAG across all your sources (Notion, PDF, PostgreSQL).

A router decides which source(s) to search, each retrieves in its own way, and
the results are merged into one grounded answer.

Usage:
    python ask_branched.py "How many active users do we have?"
    python ask_branched.py "What does the mentor handbook say about response times?"
"""
import sys

import config
from src.router import available_branches
from src.branched_pipeline import branched_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _check_sources():
    """Warn about any branch that's configured but currently switched off."""
    active = available_branches()
    print(f"Active branches: {', '.join(active)}")
    if "postgres" in config.BRANCHES and not config.POSTGRES_URL:
        print("  NOTE: the postgres branch is OFF because POSTGRES_URL is empty in .env.")
        print("        Set  POSTGRES_URL=\"postgresql://user:pass@host:5432/dbname\"  to enable it.")
    print()


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_branched.py "your question here"')
        sys.exit(1)

    _check_sources()
    question = " ".join(sys.argv[1:])
    result = branched_ask(question)

    print(f"\nROUTER chose: {', '.join(result['branches_used'])}")
    print(f"Branch hits:  {result['branch_hit_counts']}")
    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - [{s['source_type']}] {s['source']} ({s['id']})")


if __name__ == "__main__":
    main()
