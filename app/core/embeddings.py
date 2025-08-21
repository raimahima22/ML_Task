# app/core/embeddings.py
from typing import List, Sequence
import os
import numpy as np
from abc import ABC, abstractmethod

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai")

class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        ...

    @abstractmethod
    def embed_texts_sync(self, texts: Sequence[str]) -> List[List[float]]:
        ...

# OpenAI implementation (async wrapper)
if EMBEDDING_PROVIDER == "openai":
    import openai
    openai.api_key = os.getenv("OPENAI_API_KEY")

    class OpenAIEmbeddings(EmbeddingProvider):
        model = "text-embedding-3-small"

        async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
            # using blocking call inside thread to keep simple (or use httpx+async)
            from asyncio import to_thread
            return await to_thread(self.embed_texts_sync, texts)

        def embed_texts_sync(self, texts: Sequence[str]) -> List[List[float]]:
            # chunk requests to avoid long lists
            result = []
            for i in range(0, len(texts), 100):
                batch = texts[i:i+100]
                resp = openai.Embedding.create(model=self.model, input=batch)
                for item in resp["data"]:
                    result.append(item["embedding"])
            return result

    EmbeddingProviderImpl = OpenAIEmbeddings

else:
    # sentence-transformers local embeddings
    from sentence_transformers import SentenceTransformer

    class HFEmbeddings(EmbeddingProvider):
        def __init__(self, model_name: str = None):
            model_name = model_name or os.getenv("HF_MODEL", "all-MiniLM-L6-v2")
            self.model = SentenceTransformer(model_name)

        async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
            # keep it simple: run sync in thread
            from asyncio import to_thread
            return await to_thread(self.embed_texts_sync, texts)

        def embed_texts_sync(self, texts: Sequence[str]) -> List[List[float]]:
            arr = self.model.encode(list(texts), show_progress_bar=False, convert_to_numpy=True)
            return arr.tolist()

    EmbeddingProviderImpl = HFEmbeddings
