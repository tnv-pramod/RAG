"""
Phase 4: Long-term USER memory (remember the person, not just the conversation).

Where the old session memory stored a raw chat transcript per session, this stores
durable *facts about a user* (preferences, background, goals) as embeddings in
their own vector store. Because facts are embedded, we can semantically recall the
ones relevant to the current question - and because they're tagged with a user_id,
they follow that user into every future chat, even a brand-new one.

This is the same machinery as the document index (Chroma + OpenAI embeddings), just
a separate collection holding facts instead of document chunks. Facts never mix
with your knowledge base, and one user's facts never leak into another's (every
read/write is filtered by user_id).

A fact is one short statement, e.g. "prefers short answers" or "is a Python beginner".
"""
import hashlib

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import config


def _fact_id(user_id: str, fact: str) -> str:
    """
    Stable id for a fact so re-stating the same fact overwrites instead of
    duplicating. Same user + same wording -> same id.
    """
    digest = hashlib.md5(fact.strip().lower().encode("utf-8")).hexdigest()[:12]
    return f"{user_id}::{digest}"


class UserMemory:
    """A per-user store of durable facts, backed by a Chroma collection."""

    def __init__(self):
        client = chromadb.PersistentClient(path=config.VECTOR_DB_DIR)
        embed_fn = OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.EMBEDDING_MODEL,
        )
        self.collection = client.get_or_create_collection(
            name=config.USER_MEMORY_COLLECTION,
            embedding_function=embed_fn,
        )

    def store_fact(self, user_id: str, fact: str) -> None:
        """Embed + save one fact about a user (idempotent: duplicates collapse)."""
        fact = fact.strip()
        if not fact:
            return
        self.collection.upsert(
            ids=[_fact_id(user_id, fact)],
            documents=[fact],
            metadatas=[{"user_id": user_id, "fact": fact}],
        )

    def recall(self, user_id: str, query: str, top_k: int = None) -> list[str]:
        """
        Return this user's facts most relevant to the current question.

        Filtered by user_id so we only ever see THIS user's facts. If the user has
        no facts yet, returns an empty list.
        """
        top_k = top_k or config.USER_MEMORY_TOP_K
        # How many facts does this user have? (avoids asking for more than exist)
        existing = self.collection.get(where={"user_id": user_id})
        if not existing["ids"]:
            return []
        n = min(top_k, len(existing["ids"]))
        results = self.collection.query(
            query_texts=[query],
            n_results=n,
            where={"user_id": user_id},
        )
        return list(results["documents"][0])

    def all_facts(self, user_id: str) -> list[str]:
        """Every fact stored for a user (for the /facts command and debugging)."""
        data = self.collection.get(where={"user_id": user_id})
        return [m["fact"] for m in data["metadatas"]]

    def forget(self, user_id: str) -> int:
        """Delete all of a user's facts. Returns how many were removed."""
        data = self.collection.get(where={"user_id": user_id})
        count = len(data["ids"])
        if count:
            self.collection.delete(where={"user_id": user_id})
        return count
