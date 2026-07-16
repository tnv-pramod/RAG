"""
Run this once (and again any time your documents change) to build the
searchable index: chunk the docs, embed them into Chroma, and build the
BM25 keyword index.

Usage:
    python build_index.py
"""
import config
from src.ingest import build_chunks
from src.vector_store import store_chunks
from src.keyword_store import build_bm25_index


def main():
    print(f"Loading + chunking documents from {config.DATA_DIR} ...")
    chunks = build_chunks(config.DATA_DIR, config.CHUNK_SIZE_TOKENS, config.CHUNK_OVERLAP_TOKENS)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding chunks into the vector store (this calls the OpenAI API)...")
    store_chunks(chunks)

    print("Building BM25 keyword index...")
    build_bm25_index(chunks)

    print('Done. Try: python ask.py "your question here"')


if __name__ == "__main__":
    main()
