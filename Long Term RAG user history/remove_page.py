"""
Remove a page from the search index after you delete it in Notion.

When you delete a page in Notion, embed_page.py won't know about it - the page's
old chunks just sit in the vector store forever and keep showing up in answers.
Run this to drop them cleanly. Costs nothing (no OpenAI calls).

What it does:
  1. Delete every chunk belonging to that page from the vector store.
  2. Rebuild the BM25 keyword index from what's LEFT, so keyword search agrees.

Usage (in the terminal):
    python remove_page.py <notion-page-url-or-id>

You can pass the old Notion URL or just the 32-character page id.
"""
import sys

import config
from src.notion_loader import normalize_page_id
from src.vector_store import delete_doc, all_chunks
from src.keyword_store import build_bm25_index

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    page_id = normalize_page_id(sys.argv[1])

    before = len(all_chunks())
    print(f"Removing page {page_id} from the index...")
    delete_doc(page_id)

    remaining = all_chunks()
    removed = before - len(remaining)

    print("Refreshing the keyword (BM25) index from what remains...")
    build_bm25_index(remaining)

    if removed > 0:
        print(f"Done. Removed {removed} chunk(s). Everything else was left untouched.")
    else:
        print("No chunks matched that page id - nothing was in the index for it.")


if __name__ == "__main__":
    main()
