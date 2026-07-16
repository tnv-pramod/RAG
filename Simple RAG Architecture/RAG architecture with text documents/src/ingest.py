"""
Phase 1, Step 1: Ingest & chunk documents.

Turns raw .txt files into a list of overlapping text chunks, each tagged
with a source filename so the model can later cite where an answer came from.
"""
import os
import glob
import tiktoken

_encoder = tiktoken.get_encoding("cl100k_base")


def load_documents(data_dir: str) -> list[dict]:
    """Read every .txt file in data_dir. Returns [{"source": filename, "text": content}]."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text": f.read()})
    return docs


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
    for doc in load_documents(data_dir):
        for i, piece in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            chunks.append({
                "id": f"{doc['source']}::chunk-{i}",
                "source": doc["source"],
                "text": piece,
            })
    return chunks
