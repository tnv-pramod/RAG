"""
Phase 1, Step 1: Ingest & chunk documents.

Turns raw .txt files into a list of overlapping text chunks, each tagged
with a source filename so the model can later cite where an answer came from.
"""
import os
import glob
import tiktoken

import config

_encoder = tiktoken.get_encoding("cl100k_base")


def load_documents(data_dir: str) -> list[dict]:
    """Read every .txt file in data_dir. Returns [{"source", "doc_id", "text"}]."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        name = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            docs.append({"source": name, "doc_id": name, "text": f.read(), "source_type": "txt"})
    return docs


def load_source_documents(data_dir: str) -> list[dict]:
    """
    Pick where documents come from based on config.SOURCE_TYPE and return them
    in the standard [{"source", "text"}] shape.

      - "txt"    -> load_documents() reads .txt files from data_dir
      - "notion" -> load_notion_documents() reads pages from Notion
      - "pdf"    -> load_pdf_documents() reads .pdf files from PDF_DIR
      - "image"  -> load_image_documents() caption+OCRs images from IMAGE_DIR

    They all return the identical shape, so the rest of the pipeline never changes.
    """
    if config.SOURCE_TYPE == "notion":
        # imported here so the app still runs with .txt files even if the
        # notion-client package isn't installed.
        from src.notion_loader import load_notion_documents
        return load_notion_documents()
    if config.SOURCE_TYPE == "pdf":
        from src.pdf_loader import load_pdf_documents
        return load_pdf_documents(config.PDF_DIR)
    if config.SOURCE_TYPE == "image":
        from src.image_loader import load_image_documents
        return load_image_documents(config.IMAGE_DIR)
    return load_documents(data_dir)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping chunks measured in *tokens* (not characters),
    since that's what embedding and chat models actually bill/limit on.
    """
    tokens = _encoder.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)  # guard against overlap >= chunk_size
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        chunks.append(_encoder.decode(window))
        if start + chunk_size >= len(tokens):
            break
        start += step
    return chunks


def build_chunks(data_dir: str, chunk_size: int, overlap: int) -> list[dict]:
    """
    Full Phase 1 / Step 1 pipeline: load every doc, chunk it, and return a
    flat list of {"id", "source", "text"} ready to be embedded in Step 2.
    """
    chunks = []
    for doc in load_source_documents(data_dir):
        # Key chunks on doc_id, not the title: Notion page titles can repeat,
        # which would collide into the same chunk id.
        doc_id = doc.get("doc_id") or doc["source"]
        source_type = doc.get("source_type", config.SOURCE_TYPE)  # notion / pdf / txt / image
        image_path = doc.get("image_path", "")                    # set for images (approach 3)
        pieces = chunk_text(doc["text"], chunk_size, overlap)
        for i, piece in enumerate(pieces):
            text = piece
            # Contextual RAG: prepend an LLM-written blurb situating this chunk in
            # its document, so a lone chunk is self-explanatory and retrievable.
            if config.USE_CONTEXTUAL_RETRIEVAL:
                from src.contextualizer import contextualize_chunk
                context = contextualize_chunk(doc["text"], piece)
                if context:
                    text = f"{context}\n\n{piece}"
                print(f"  [contextual] {doc['source']} chunk {i+1}/{len(pieces)} situated")
            chunks.append({
                "id": f"{doc_id}::chunk-{i}",
                "doc_id": doc_id,            # lets us find/replace all chunks of one page
                "source": doc["source"],
                "source_type": source_type,  # which branch this chunk belongs to
                "image_path": image_path,    # the image file to display, if any
                "text": text,                # context-enriched when Contextual RAG is on
            })
    return chunks
