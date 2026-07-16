"""
Incrementally embed a PDF (or a whole folder of PDFs) WITHOUT re-embedding
everything else. This is the PDF version of embed_page.py, and it works on top
of whatever is already in your index (Notion pages, other PDFs, etc.).

You only pay OpenAI to embed the PDF(s) you name here - nothing else is touched.

What it does:
  1. Extract text from the PDF(s) you point it at.
  2. Delete each PDF's OLD chunks (so re-adding an edited PDF doesn't duplicate),
     then embed + upsert the fresh chunks. Only these hit the OpenAI API.
  3. Rebuild the BM25 keyword index from what's ALREADY stored (free, no API).

Usage (in the terminal):
    python embed_pdf.py "C:/path/to/file.pdf"     # one PDF
    python embed_pdf.py "C:/path/to/folder"       # every .pdf in a folder

Tip: put your PDFs in the data/pdfs folder and run:  python embed_pdf.py data/pdfs
"""
import os
import sys

import config
from src.ingest import chunk_text
from src.pdf_loader import load_single_pdf, load_pdf_documents
from src.vector_store import delete_doc, store_chunks, all_chunks
from src.keyword_store import build_bm25_index

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _chunks_for_docs(docs: list[dict]) -> list[dict]:
    """Turn loaded PDFs into chunk dicts (same format build_index.py produces)."""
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
                "source_type": doc.get("source_type", "pdf"),
                "text": piece,
            })
    return chunks


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    target = sys.argv[1]

    # Accept either a single .pdf file or a folder of PDFs.
    if os.path.isdir(target):
        print(f"Reading every PDF in folder: {target}")
        docs = load_pdf_documents(target)
    elif target.lower().endswith(".pdf"):
        print(f"Reading PDF: {target}")
        docs = load_single_pdf(target)
    else:
        print(f"Not a PDF file or folder: {target}")
        sys.exit(1)

    if not docs:
        print("No extractable text found. If this is a scanned PDF (images of "
              "pages), it needs OCR before it can be embedded.")
        sys.exit(1)

    chunks = _chunks_for_docs(docs)
    print(f"Loaded {len(docs)} PDF(s) -> {len(chunks)} chunk(s).")

    for doc in docs:
        delete_doc(doc.get("doc_id") or doc["source"])
    print("Embedding only these new/changed chunks (this is the only OpenAI cost)...")
    store_chunks(chunks)

    print("Refreshing the keyword (BM25) index from stored data...")
    build_bm25_index(all_chunks())

    print(f"Done. Added/updated {len(docs)} PDF(s). Everything else was left untouched.")


if __name__ == "__main__":
    main()
