"""
Ask a question using Hybrid RAG.

Hybrid RAG runs TWO retrievers over your index and merges them:
  - dense  : vector search (Chroma) — matches by MEANING
  - sparse : BM25 keyword search    — matches EXACT words
Their rankings are fused (Reciprocal Rank Fusion), re-ranked, and answered.

The terminal prints the retrieval breakdown so you can see the hybrid search work.
If an image is the best match, its file path is shown and opened.

Usage:
    python ask_hybrid.py "What is the remote work policy?"
"""
import os
import sys
import subprocess

from src.pipeline import ask
from src.hybrid_retriever import set_verbose

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _open_image(path: str) -> None:
    """Open an image in the OS default viewer (terminals can't render images)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                    # Windows
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])      # macOS
        else:
            subprocess.Popen(["xdg-open", path])  # Linux
    except Exception as e:
        print(f"  (couldn't auto-open {path}: {e})")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_hybrid.py "your question here"')
        sys.exit(1)

    set_verbose(True)   # show the dense/sparse retrieval breakdown
    question = " ".join(sys.argv[1:])
    result = ask(question)

    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    images = []
    for s in result["sources"]:
        print(f"  - {s['id']} ({s['source']})")
        if s.get("image_path"):
            images.append(s["image_path"])
    if images:
        print("\nIMAGES (open these to view):")
        for path in images:
            print(f"  - {path}")
        print(f"\nOpening the top image: {images[0]}")
        _open_image(images[0])


if __name__ == "__main__":
    main()
