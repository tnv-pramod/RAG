"""
Phase 1, Step 2: Embed chunks and store them in a vector database.

Uses ChromaDB (runs locally, no server to set up - good for a first project)
with OpenAI embeddings.
"""
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import config


def _client():
    return chromadb.PersistentClient(path=config.VECTOR_DB_DIR)


def get_collection():
    embed_fn = OpenAIEmbeddingFunction(
        api_key=config.OPENAI_API_KEY,
        model_name=config.EMBEDDING_MODEL,
    )
    return _client().get_or_create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=embed_fn,
    )


def reset_collection() -> None:
    """
    Drop the collection so the next build starts empty.

    store_chunks() upserts, which only ever adds or overwrites: a chunk that
    disappears from the source (a deleted page, a renamed file) would linger in
    the vector store forever and keep showing up in search results. The BM25
    index is rebuilt from scratch every time, so without this the two stores
    drift apart and disagree about which chunks exist.
    """
    client = _client()
    if any(c.name == config.COLLECTION_NAME for c in client.list_collections()):
        client.delete_collection(config.COLLECTION_NAME)


def store_chunks(chunks: list[dict]) -> None:
    """Embed + upsert every chunk into the vector store."""
    if not chunks:
        return
    collection = get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "source": c["source"],
                "doc_id": c.get("doc_id", c["source"]),
                "source_type": c.get("source_type", "doc"),  # which branch this chunk is
                "image_path": c.get("image_path", ""),        # image to display, if any
            }
            for c in chunks
        ],
    )


def delete_doc(doc_id: str) -> None:
    """
    Remove every chunk belonging to one source document (page/file).

    Called before re-embedding a single page so that if the page shrank (fewer
    chunks than before), the leftover old chunks don't linger in the index.
    """
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})


def all_chunks() -> list[dict]:
    """
    Return every chunk currently stored in the vector DB as
    [{"id", "doc_id", "source", "text"}].

    Used to rebuild the BM25 keyword index for FREE - the text is already stored
    in Chroma, so no OpenAI embedding calls are needed to refresh keyword search.
    """
    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    chunks = []
    for i in range(len(data["ids"])):
        meta = data["metadatas"][i] or {}
        chunks.append({
            "id": data["ids"][i],
            "doc_id": meta.get("doc_id", meta.get("source", "")),
            "source": meta.get("source", ""),
            "source_type": meta.get("source_type", "doc"),
            "image_path": meta.get("image_path", ""),
            "text": data["documents"][i],
        })
    return chunks


def vector_search(query: str, top_k: int, source_type: str = None) -> list[dict]:
    """
    Return the top_k chunks whose *meaning* is closest to the query.

    Pass source_type ("notion" / "pdf" / "txt") to restrict the search to one
    branch — this is what makes Branched RAG's per-source retrieval possible.
    """
    collection = get_collection()
    where = {"source_type": source_type} if source_type else None
    results = collection.query(query_texts=[query], n_results=top_k, where=where)
    hits = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i] or {}
        hits.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": meta.get("source", ""),
            "source_type": meta.get("source_type", "doc"),
            "image_path": meta.get("image_path", ""),
        })
    return hits
