"""
Ask the pipeline a question from the command line.

Usage:
    python ask.py "What is the remote work policy?"
"""
import sys
from src.pipeline import ask


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = ask(question)

    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['id']} ({s['source']})")


if __name__ == "__main__":
    main()
