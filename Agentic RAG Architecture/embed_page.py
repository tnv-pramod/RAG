"""
Incrementally embed a SINGLE Notion page (or a page + its sub-pages) without
re-embedding everything else. This is the money-saving alternative to
build_index.py: you only pay OpenAI to embed the page(s) you name here.

How it stays correct and cheap:
  1. Read only the page(s) you asked for from Notion.
  2. Delete that page's OLD chunks from the vector store (so edits/shrinks don't
     leave stale text behind), then embed + upsert the fresh chunks. Only these
     new chunks hit the OpenAI embedding API - nothing else is re-embedded.
  3. Rebuild the BM25 keyword index from what's ALREADY stored in the vector DB.
     This is free (no OpenAI calls) but keeps keyword search complete.

Usage (run in the terminal):
    python embed_page.py <notion-page-url-or-id>
    python embed_page.py <notion-page-url-or-id> --with-subpages

Examples:
    python embed_page.py https://www.notion.so/My-Note-1234abcd...   # just this page
    python embed_page.py 12678ca374658031953de636c7dc88e9 --with-subpages
"""
import sys

import config
from src.ingest import chunk_text
from src.notion_loader import (
    load_single_page,
    load_page_tree,
    normalize_page_id,
)
from src.vector_store import delete_doc, store_chunks, all_chunks
from src.keyword_store import build_bm25_index

# Notion titles can contain emoji that the default Windows console can't print.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _chunks_for_docs(docs: list[dict]) -> list[dict]:
    """Turn loaded pages into chunk dicts (same format build_index.py produces)."""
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
                "source_type": doc.get("source_type", "notion"),
                "text": piece,
            })
    return chunks


def main():
    args = [a for a in sys.argv[1:]]
    with_subpages = "--with-subpages" in args
    positional = [a for a in args if not a.startswith("--")]

    if not positional:
        print(__doc__)
        sys.exit(1)

    page_id = normalize_page_id(positional[0])

    # 1. Read only the page(s) requested.
    if with_subpages:
        print(f"Reading page {page_id} AND its sub-pages from Notion...")
        docs = load_page_tree(page_id)
    else:
        print(f"Reading single page {page_id} from Notion...")
        docs = load_single_page(page_id)

    if not docs:
        print("No text found on that page. Nothing to embed. "
              "(Is the integration shared with this page?)")
        sys.exit(1)

    chunks = _chunks_for_docs(docs)
    print(f"Loaded {len(docs)} page(s) -> {len(chunks)} chunk(s).")

    # 2. Replace each page's old chunks, then embed only the new ones.
    for doc in docs:
        delete_doc(doc.get("doc_id") or doc["source"])
    print("Embedding only these new/changed chunks (this is the only OpenAI cost)...")
    store_chunks(chunks)

    # 3. Rebuild BM25 from everything now in the vector store (free, no API).
    print("Refreshing the keyword (BM25) index from stored data...")
    build_bm25_index(all_chunks())

    print(f"Done. Updated {len(docs)} page(s). Everything else was left untouched.")


if __name__ == "__main__":
    main()
