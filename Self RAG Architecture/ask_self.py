"""
Ask a question using Self-RAG.

The model reflects on itself at each step ("reflection tokens"):
  - RETRIEVE?  decide whether to look anything up
  - IsREL      keep only the retrieved passages that are actually relevant
  - IsSUP      is the answer supported by those passages? (fully / partial / no)
  - IsUSE      is the answer useful? (1-5)
If the answer isn't fully supported, it reformulates the query and retries.

The terminal prints each reflection so you can watch the self-checking happen.

Usage:
    python ask_self.py "what is our leave policy?"
    python ask_self.py "hi there"
"""
import sys

from src.self_rag_pipeline import self_rag_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_self.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = self_rag_ask(question)

    print(f"\nREFLECTION: retrieved={result['retrieved']}, attempts={result['attempts']}, "
          f"support={result['support']}, utility={result['utility']}/5")
    print("\nANSWER:\n" + result["answer"])
    if result["sources"]:
        print("\nSOURCES:")
        for s in result["sources"]:
            print(f"  - [{s['source_type']}] {s['source']} ({s['id']})")


if __name__ == "__main__":
    main()
