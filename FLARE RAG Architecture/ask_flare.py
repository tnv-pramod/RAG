"""
Ask a question using FLARE (Forward-Looking Active Retrieval).

Instead of retrieving once, FLARE builds the answer one sentence at a time. Before
committing each sentence it checks the model's confidence; when the model is unsure
about what it's about to say, it retrieves fresh evidence for that upcoming sentence
and regenerates it. So retrieval happens exactly where the answer needs support.

The terminal prints each sentence's confidence and any mid-answer retrievals.

Usage:
    python ask_flare.py "what is our refund process and how long does it take?"
"""
import sys

from src.flare_pipeline import flare_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_flare.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = flare_ask(question)

    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['id']} ({s['source']})")


if __name__ == "__main__":
    main()
