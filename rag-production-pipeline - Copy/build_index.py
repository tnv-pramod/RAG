"""
Run this once (and again any time your documents change) to build the
searchable index: chunk the docs, embed them into Chroma, and build the
BM25 keyword index.

Usage:
    python build_index.py
"""
import sys

import config
from src.ingest import build_chunks
from src.vector_store import reset_collection, store_chunks
from src.keyword_store import build_bm25_index

# Notion titles can contain emoji, which the default Windows console encoding
# (cp1252) cannot represent; without this, printing a title raises UnicodeEncodeError.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    source_label = "Notion" if config.SOURCE_TYPE == "notion" else config.DATA_DIR
    mode = "Contextual" if config.USE_CONTEXTUAL_RETRIEVAL else "plain"
    print(f"Loading + chunking documents from {source_label} ({mode} retrieval) ...")
    chunks = build_chunks(config.DATA_DIR, config.CHUNK_SIZE_TOKENS, config.CHUNK_OVERLAP_TOKENS)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding chunks into the vector store (this calls the OpenAI API)...")
    reset_collection()  # rebuild from scratch, like the BM25 index below
    store_chunks(chunks)

    print("Building BM25 keyword index...")
    build_bm25_index(chunks)

    print('Done. Try: python ask_contextual.py "your question here"')


if __name__ == "__main__":
    main()
