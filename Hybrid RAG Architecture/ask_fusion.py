"""
Ask a question using RAG-Fusion.

It rewrites your question into several alternative search queries, retrieves for
each, fuses all the results (Reciprocal Rank Fusion), re-ranks, and answers. This
catches relevant chunks that a single phrasing of the question would miss.

The terminal shows the generated queries so you can see the fusion happen.

Usage:
    python ask_fusion.py "how do I get my money back?"
    python ask_fusion.py "what is the remote work policy?"
"""
import sys

from src.fusion_pipeline import fusion_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_fusion.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = fusion_ask(question)

    print("\nQUERIES USED:")
    for q in result["queries"]:
        print(f"  - {q}")
    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['id']} ({s['source']})")


if __name__ == "__main__":
    main()
