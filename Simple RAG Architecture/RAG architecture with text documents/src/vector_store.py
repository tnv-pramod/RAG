"""
Phase 1, Step 2: Embed chunks and store them in a vector database.

Uses ChromaDB (runs locally, no server to set up - good for a first project)
with OpenAI embeddings.
"""
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import config


def get_collection():
    client = chromadb.HttpClient(host="localhost", port=8000)
    # client = chromadb.PersistentClient(path=config.VECTOR_DB_DIR)
    embed_fn = OpenAIEmbeddingFunction(
        api_key=config.OPENAI_API_KEY,
        model_name=config.EMBEDDING_MODEL,
    )
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=embed_fn,
    )


def store_chunks(chunks: list[dict]) -> None:
    """Embed + upsert every chunk into the vector store."""
    if not chunks:
        return
    collection = get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
    )


def vector_search(query: str, top_k: int) -> list[dict]:
    """Return the top_k chunks whose *meaning* is closest to the query."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)
    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
        })
    return hits
