"""
Incrementally embed images into the search index (multi-modal RAG).

For each image it uses a vision model to write a description + OCR transcription,
embeds that text (so the image is findable by meaning), and stores the image's
file path (so retrieval can return the actual image to display).

It works ON TOP of your existing index — add images alongside Notion/PDF content
without a full rebuild. Only the images you point at are embedded.

Usage:
    python embed_images.py data/images            # every image in the folder
    python embed_images.py "C:/path/to/pic.png"   # one image
"""
import os
import sys

import config
from src.ingest import chunk_text
from src.image_loader import load_single_image, load_image_documents
from src.vector_store import delete_doc, store_chunks, all_chunks
from src.keyword_store import build_bm25_index

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _chunks_for_docs(docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        doc_id = doc.get("doc_id") or doc["source"]
        for i, piece in enumerate(
            chunk_text(doc["text"], config.CHUNK_SIZE_TOKENS, config.CHUNK_OVERLAP_TOKENS)
        ):
            chunks.append({
                "id": f"{doc_id}::chunk-{i}",
                "doc_id": doc_id,
                "source": doc["source"],
                "source_type": "image",
                "image_path": doc.get("image_path", ""),
                "text": piece,
            })
    return chunks


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    target = sys.argv[1]
    if os.path.isdir(target):
        print(f"Reading every image in folder: {target}")
        docs = load_image_documents(target)
    elif target.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")):
        print(f"Reading image: {target}")
        docs = load_single_image(target)
    else:
        print(f"Not an image file or folder: {target}")
        sys.exit(1)

    if not docs:
        print("No images found.")
        sys.exit(1)

    chunks = _chunks_for_docs(docs)
    print(f"Described {len(docs)} image(s) -> {len(chunks)} chunk(s).")

    for doc in docs:
        delete_doc(doc.get("doc_id") or doc["source"])
    print("Embedding the image descriptions (this is the only OpenAI embedding cost)...")
    store_chunks(chunks)

    print("Refreshing the keyword (BM25) index from stored data...")
    build_bm25_index(all_chunks())

    print(f"Done. Added/updated {len(docs)} image(s). Ask a question to retrieve them.")


if __name__ == "__main__":
    main()
