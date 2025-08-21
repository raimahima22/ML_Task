# app/core/vector_store.py
from typing import List, Dict, Any, Optional, Tuple
import os
import uuid
import numpy as np

from abc import ABC, abstractmethod

class VectorStore(ABC):
    @abstractmethod
    async def upsert(self, vectors: List[Tuple[str, List[float], Dict[str, Any]]]) -> None:
        """
        vectors: list of (id, vector, metadata)
        """
        ...

    @abstractmethod
    async def search(self, query_vector: List[float], top_k: int = 5, similarity: str = "cosine") -> List[Dict[str, Any]]:
        """
        returns list of {"id":..., "score":..., "metadata":...}
        """
        ...

# ---- In-memory fallback useful for local dev/testing
class InMemoryVectorStore(VectorStore):
    def __init__(self):
        self._store = {}  # id -> (vector, metadata)
        self._vectors = [] # list of vectors for fast numpy ops

    async def upsert(self, vectors):
        for _id, vec, meta in vectors:
            self._store[_id] = (np.array(vec, dtype=float), meta)
        return

    async def search(self, query_vector, top_k=5, similarity="cosine"):
        import numpy as np
        q = np.array(query_vector, dtype=float)
        items = []
        for _id, (vec, meta) in self._store.items():
            if similarity == "cosine":
                score = float(np.dot(q, vec) / (np.linalg.norm(q) * np.linalg.norm(vec) + 1e-8))
            else:  # dot
                score = float(np.dot(q, vec))
            items.append((_id, score, meta))
        items.sort(key=lambda x: x[1], reverse=True)
        return [{"id": i[0], "score": i[1], "metadata": i[2]} for i in items[:top_k]]

# ---- Qdrant adapter (example)
if os.getenv("VECTOR_DB", "qdrant") == "qdrant":
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels

    class QdrantAdapter(VectorStore):
        def __init__(self, collection_name: str = "documents"):
            url = os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = os.getenv("QDRANT_API_KEY", None) or None
            self.client = QdrantClient(url=url, api_key=api_key)
            self.collection = collection_name
            # create collection if not exists
            try:
                self.client.recreate_collection(
                    collection_name=self.collection,
                    vectors_config=qmodels.VectorParams(size=384, distance=qmodels.Distance.COSINE)
                )
            except Exception:
                # if recreation fails, it's ok — collection might exist with different params
                pass

        async def upsert(self, vectors):
            # qdrant client is sync — run in thread
            from asyncio import to_thread
            def _upsert():
                points = []
                for _id, vec, meta in vectors:
                    points.append(qmodels.PointStruct(id=_id, vector=vec, payload=meta))
                self.client.upsert(collection_name=self.collection, points=points)
            await to_thread(_upsert)

        async def search(self, query_vector, top_k=5, similarity="cosine"):
            from asyncio import to_thread
            def _search():
                hits = self.client.search(collection_name=self.collection, query_vector=query_vector, limit=top_k)
                out = []
                for h in hits:
                    out.append({"id": str(h.id), "score": float(h.score), "metadata": h.payload})
                return out
            return await to_thread(_search)

    VectorStoreImpl = QdrantAdapter
else:
    VectorStoreImpl = InMemoryVectorStore
