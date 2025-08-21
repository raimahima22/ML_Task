# app/eval/evaluator.py
import time
import asyncio
from typing import List, Dict
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from app.core.chunking import chunk_by_fixed, chunk_by_sentences
from app.core.vector_store import InMemoryVectorStore
from sentence_transformers import SentenceTransformer

# Load local embedding model
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

async def run_experiment(
    corpus_texts: List[str],
    qas: List[Dict[str, str]],
    chunking_method: str,
    similarity: str,
    top_k: int = 5
):
    store = InMemoryVectorStore()
    all_chunks = []

    # Chunk documents
    for doc in corpus_texts:
        if chunking_method == "fixed":
            chunks = chunk_by_fixed(doc, max_chars=1000, overlap=200)
        else:
            chunks = chunk_by_sentences(doc, max_chars=1000)
        all_chunks.extend(chunks)

    # Embed chunks locally
    embs = EMBEDDER.encode(all_chunks, convert_to_numpy=True)
    vectors = [(str(i), list(map(float, e)), {"text": all_chunks[i]}) for i, e in enumerate(embs)]
    await store.upsert(vectors)

    # Run queries
    preds = []
    truths = []
    latencies = []

    for qa in qas:
        q = qa["question"]
        true = qa["answer"]
        truths.append(true)

        t0 = time.perf_counter()
        q_emb = EMBEDDER.encode([q], convert_to_numpy=True)[0]
        hits = await store.search(q_emb, top_k=top_k, similarity=similarity)
        pred = hits[0]["metadata"]["text"] if hits else ""
        t1 = time.perf_counter()

        latencies.append(t1 - t0)
        preds.append(pred)

    # Compute metrics (binary token-overlap)
    bin_preds, bin_truths = [], []
    for p, t in zip(preds, truths):
        bin_truths.append(1)
        bin_preds.append(1 if t.lower() in p.lower() else 0)

    accuracy = accuracy_score(bin_truths, bin_preds)
    precision = precision_score(bin_truths, bin_preds, zero_division=0)
    recall = recall_score(bin_truths, bin_preds, zero_division=0)
    f1 = f1_score(bin_truths, bin_preds, zero_division=0)
    avg_latency = float(np.mean(latencies))

    return {
        "chunking_method": chunking_method,
        "similarity": similarity,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_latency_seconds": avg_latency,
        "num_queries": len(qas),
    }

if __name__ == "__main__":
    # Example test
    corpus = [
        "FastAPI is a modern, fast (high-performance), web framework for building APIs with Python.",
        "OpenAI develops AI models like GPT and embedding models for natural language tasks."
    ]
    qas = [
        {"question": "What is FastAPI?", "answer": "web framework"},
        {"question": "Who develops GPT?", "answer": "OpenAI"},
    ]

    result = asyncio.run(run_experiment(
        corpus_texts=corpus,
        qas=qas,
        chunking_method="sentences",
        similarity="cosine",
        top_k=3
    ))

    print(result)
