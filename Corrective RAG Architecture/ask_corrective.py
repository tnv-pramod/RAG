"""
Ask a question using Corrective RAG (CRAG).

It retrieves, GRADES whether the retrieved chunks are actually relevant, and then:
  - CORRECT   (all relevant)  -> answers from those chunks
  - AMBIGUOUS (some relevant) -> keeps the good ones and adds a web search
  - INCORRECT (none relevant) -> discards them and answers from a web search

The terminal shows the grade and the chosen action, so you can watch the
correction happen.

Web search uses DuckDuckGo (no API key). Install it once:
    python -m pip install ddgs

Usage:
    python ask_corrective.py "what is our leave policy?"
    python ask_corrective.py "who won the cricket world cup in 2023?"
"""
import sys

from src.corrective_pipeline import corrective_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_corrective.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = corrective_ask(question)

    print(f"\nACTION: {result['action']}  "
          f"({result['relevant_count']}/{result['retrieved_count']} retrieved chunks relevant"
          f"{', web search used' if result['used_web'] else ''})")
    print("\nANSWER:\n" + result["answer"])
    if result["sources"]:
        print("\nSOURCES:")
        for s in result["sources"]:
            print(f"  - [{s['source_type']}] {s['source']} ({s['id']})")


if __name__ == "__main__":
    main()
