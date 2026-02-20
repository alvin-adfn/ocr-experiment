"""
In-memory vector store using numpy cosine similarity.
Replaces Qdrant for the prototype. Two collections:
  - agent_capabilities: for semantic agent selection
  - knowledge_base: for RAG retrieval per agent
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VectorEntry:
    id: str
    embedding: np.ndarray
    metadata: dict


@dataclass
class VectorCollection:
    entries: list[VectorEntry] = field(default_factory=list)

    def add(self, id: str, embedding: list[float], metadata: dict | None = None):
        """Add or replace a vector."""
        # Remove existing entry with same id
        self.entries = [e for e in self.entries if e.id != id]
        self.entries.append(
            VectorEntry(
                id=id,
                embedding=np.array(embedding, dtype=np.float32),
                metadata=metadata or {},
            )
        )

    def remove(self, id: str):
        """Remove a vector by id."""
        self.entries = [e for e in self.entries if e.id != id]

    def remove_by_metadata(self, key: str, value: str):
        """Remove all vectors matching a metadata filter."""
        self.entries = [e for e in self.entries if e.metadata.get(key) != value]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        threshold: float = 0.0,
        filter_key: str | None = None,
        filter_value: str | None = None,
    ) -> list[tuple[str, float, dict]]:
        """
        Search for the top-K most similar vectors.
        Returns list of (id, score, metadata) tuples sorted by score descending.
        """
        if not self.entries:
            return []

        query = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []

        results = []
        for entry in self.entries:
            # Apply metadata filter if specified
            if filter_key and filter_value:
                if entry.metadata.get(filter_key) != filter_value:
                    continue

            entry_norm = np.linalg.norm(entry.embedding)
            if entry_norm == 0:
                continue

            score = float(np.dot(query, entry.embedding) / (query_norm * entry_norm))
            if score >= threshold:
                results.append((entry.id, score, entry.metadata))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


class VectorStore:
    """Global in-memory vector store with named collections."""

    def __init__(self):
        self.collections: dict[str, VectorCollection] = {
            "agent_capabilities": VectorCollection(),
            "knowledge_base": VectorCollection(),
        }

    def get_collection(self, name: str) -> VectorCollection:
        if name not in self.collections:
            self.collections[name] = VectorCollection()
        return self.collections[name]


# Singleton instance
vector_store = VectorStore()
