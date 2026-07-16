"""
Ask the pipeline a question from the command line.

Usage:
    python ask.py "What is the remote work policy?"
"""
import os
import sys
import subprocess
from src.pipeline import ask

# Source names come from Notion titles, which can contain emoji that the default
# Windows console encoding (cp1252) cannot represent.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _open_image(path: str) -> None:
    """Open an image in the OS default viewer (terminals can't render images)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                        # Windows
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])          # macOS
        else:
            subprocess.Popen(["xdg-open", path])      # Linux
    except Exception as e:
        print(f"  (couldn't auto-open {path}: {e})")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question here"')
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
        # A terminal can't render images, so pop the best match in the OS viewer.
        print(f"\nOpening the top image: {images[0]}")
        _open_image(images[0])


if __name__ == "__main__":
    main()
