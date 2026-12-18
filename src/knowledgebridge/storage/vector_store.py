"""ChromaDB vector store (notebook cells 39–44)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..embeddings import Embedder

EMAIL_COLLECTION = "operational_emails"
THREAD_COLLECTION = "service_request_threads"


class VectorStore:
    def __init__(self, path: Path, embedder: Embedder):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.embedder = embedder
        self.client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.emails = self._collection(EMAIL_COLLECTION)
        self.threads = self._collection(THREAD_COLLECTION)

    def _collection(self, name: str):
        return self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def reset(self) -> None:
        """Drop and recreate both collections (used by a full rebuild)."""
        for name in (EMAIL_COLLECTION, THREAD_COLLECTION):
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self.emails = self._collection(EMAIL_COLLECTION)
        self.threads = self._collection(THREAD_COLLECTION)

    def populate(self, collection, documents: list[dict]) -> int:
        if not documents:
            raise ValueError("No documents to index")
        embeddings = self.embedder.encode([d["text"] for d in documents])
        collection.upsert(
            ids=[d["id"] for d in documents],
            documents=[d["text"] for d in documents],
            embeddings=[list(map(float, e)) for e in embeddings],
            metadatas=[d["metadata"] for d in documents],
        )
        return collection.count()

    def search(self, query: str, collection, top_k: int = 5, where: dict | None = None) -> pd.DataFrame:
        n = collection.count()
        if n == 0:
            return pd.DataFrame()
        params = {
            "query_embeddings": [list(map(float, self.embedder.encode([query])[0]))],
            "n_results": min(top_k, n),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            params["where"] = where
        res = collection.query(**params)
        return pd.DataFrame([
            {
                "id": res["ids"][0][i],
                "similarity": round(1 - res["distances"][0][i], 4),
                "text": doc,
                **res["metadatas"][0][i],
            }
            for i, doc in enumerate(res["documents"][0])
        ])
