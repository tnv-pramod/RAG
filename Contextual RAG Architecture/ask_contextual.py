"""
Ask a question using Contextual RAG.

Contextual RAG's magic is at BUILD time: each chunk was stored with a short blurb
situating it in its document (run `python build_index.py` with
USE_CONTEXTUAL_RETRIEVAL = True). Querying is ordinary hybrid retrieval — but it
works better because the chunks are now self-explanatory instead of ambiguous.

Usage:
    python build_index.py                      # build the context-enriched index first
    python ask_contextual.py "how long does manager refund approval take?"
"""
import os
import sys
import subprocess

from src.pipeline import ask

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
        print('Usage: python ask_contextual.py "your question here"')
        sys.exit(1)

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
