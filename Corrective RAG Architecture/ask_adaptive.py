"""
Ask a question using Adaptive RAG.

A classifier first decides how much retrieval the question needs, then answers:
  - "none"   -> answers directly, no lookup
  - "single" -> one retrieval (ordinary RAG)
  - "multi"  -> breaks the question up, retrieves for each part, then answers

The terminal shows which strategy was chosen (and why), so you can watch the
"adaptive" decision happen.

Usage:
    python ask_adaptive.py "hi there"                              # -> none
    python ask_adaptive.py "what is the leave policy?"             # -> single
    python ask_adaptive.py "compare the leave and remote policies" # -> multi
"""
import sys

from src.adaptive_pipeline import adaptive_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_adaptive.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = adaptive_ask(question)

    print(f"\nSTRATEGY: {result['strategy']}  ({result['reason']})")
    if result["subquestions"] and result["strategy"] == "multi":
        print("SUB-QUESTIONS:")
        for sq in result["subquestions"]:
            print(f"  - {sq}")
    print("\nANSWER:\n" + result["answer"])
    if result["sources"]:
        print("\nSOURCES:")
        for s in result["sources"]:
            print(f"  - {s['id']} ({s['source']})")


if __name__ == "__main__":
    main()
