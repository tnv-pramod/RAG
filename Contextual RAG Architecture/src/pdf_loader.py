"""
Phase 1, Step 1 (PDF source): read text out of PDF files.

Just like the .txt and Notion loaders, this returns the standard shape the rest
of the pipeline expects:

    [{"source": <filename>, "doc_id": <filename>, "text": <extracted text>}, ...]

so chunking, embedding, indexing and answering all work unchanged.

Note: this reads *text-based* PDFs (the normal kind you export from Word, Google
Docs, most reports). It cannot read *scanned* PDFs that are really just images of
pages - those need OCR, which is a separate step. If a PDF returns no text, it's
almost always a scanned/image PDF.
"""
import os
import glob

from pypdf import PdfReader


def extract_pdf_text(path: str) -> str:
    """Pull the plain text out of every page of one PDF and join it together."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""   # None if the page has no extractable text
        if text.strip():
            pages.append(text)
    return "\n".join(pages)


def load_single_pdf(path: str) -> list[dict]:
    """Read ONE PDF file into the standard [{"source","doc_id","text"}] shape."""
    name = os.path.basename(path)
    text = extract_pdf_text(path)
    if not text.strip():
        return []   # scanned/image-only PDF, or genuinely empty
    return [{"source": name, "doc_id": name, "text": text, "source_type": "pdf"}]


def load_pdf_documents(pdf_dir: str) -> list[dict]:
    """Read every .pdf file in pdf_dir. Returns one dict per PDF."""
    docs: list[dict] = []
    for path in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
        docs.extend(load_single_pdf(path))
    return docs
