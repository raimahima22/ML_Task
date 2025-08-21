# app/api/chat.py
from fastapi import APIRouter, HTTPException
from app.models.schemas import ChatRequest, ChatResponse
from app.core.embeddings import EmbeddingProviderImpl
from app.core.vector_store import VectorStoreImpl
from app.core.redis_mem import read_messages, append_message
from typing import List
import os
import openai
import asyncio

router = APIRouter()
EMBEDDER = EmbeddingProviderImpl()
VSTORE = VectorStoreImpl(collection_name="documents")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

async def call_llm(system_prompt: str, user_prompt: str) -> str:
    # minimal wrapper for OpenAI ChatCompletion
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini" if os.getenv("OPENAI_GPT_MODEL") else "gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=512,
        temperature=0.0
    )
    return resp["choices"][0]["message"]["content"].strip()

@router.post("/", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    # 1. get chat memory
    history = await read_messages(req.chat_id, limit=6)  # last 6 messages
    # 2. embed query
    q_emb = EMBEDDER.embed_texts_sync([req.message])[0]
    # 3. retrieve neighbors
    hits = await VSTORE.search(q_emb, top_k=req.top_k, similarity=req.similarity)
    # 4. prepare context
    context_texts = [h["metadata"].get("text", "") for h in hits]
    sources = [{"id": h["id"], "score": h["score"], "meta": h["metadata"]} for h in hits]
    context_block = "\n\n---\n".join(context_texts)[:4000]  # truncate for safety

    # 5. build prompt with memory + context
    mem_block = "\n".join([f'{m["role"]}: {m["text"]}' for m in history])
    system_prompt = "You are an assistant answering questions using the provided context. If the answer is unknown, say you don't know."
    user_prompt = f"{mem_block}\nUser: {req.message}\n\nContext:\n{context_block}\n\nAnswer concisely and cite sources by chunk id."

    # 6. call LLM
    reply = await asyncio.to_thread(call_llm, system_prompt, user_prompt)

    # 7. append both user and assistant to Redis memory
    await append_message(req.chat_id, "user", req.message)
    await append_message(req.chat_id, "assistant", reply)

    return ChatResponse(reply=reply, sources=sources)
# app/api/chat.py
# from fastapi import APIRouter, HTTPException
# from app.models.schemas import ChatRequest, ChatResponse
# from app.core.embeddings import EmbeddingProviderImpl
# from app.core.vector_store import VectorStoreImpl
# from app.core.redis_mem import read_messages, append_message
# import os
# import openai
# import asyncio

# router = APIRouter()

# # Initialize embeddings and vector store
# EMBEDDER = EmbeddingProviderImpl()
# VSTORE = VectorStoreImpl(collection_name="documents")

# # Set OpenAI API key
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# openai.api_key = OPENAI_API_KEY

# # Minimal wrapper for OpenAI ChatCompletion
# async def call_llm(system_prompt: str, user_prompt: str) -> str:
#     try:
#         resp = openai.ChatCompletion.create(
#             model="gpt-4o-mini" if os.getenv("OPENAI_GPT_MODEL") else "gpt-3.5-turbo",
#             messages=[
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt},
#             ],
#             max_tokens=512,
#             temperature=0.0
#         )
#         return resp["choices"][0]["message"]["content"].strip()
#     except Exception as e:
#         print("LLM call error:", e)
#         return "Error: Could not generate response."

# @router.post("/", response_model=ChatResponse)
# async def chat_endpoint(req: ChatRequest):
#     try:
#         print("Received request:", req)

#         # Use default similarity if not provided
#         similarity = req.similarity if req.similarity is not None else 0.8

#         # 1. Get chat memory
#         try:
#             history = await read_messages(req.chat_id, limit=6)
#         except Exception as e:
#             print("Redis read error:", e)
#             history = []

#         # 2. Embed query
#         try:
#             q_emb = EMBEDDER.embed_texts_sync([req.message])[0]
#         except Exception as e:
#             print("Embedding error:", e)
#             q_emb = None

#         # 3. Retrieve neighbors
#         hits = []
#         if q_emb is not None:
#             try:
#                 hits = await VSTORE.search(q_emb, top_k=req.top_k, similarity=similarity)
#             except Exception as e:
#                 print("Vector store search error:", e)

#         # 4. Prepare context
#         context_texts = [h["metadata"].get("text", "") for h in hits] if hits else []
#         sources = [{"id": h.get("id"), "score": h.get("score"), "meta": h.get("metadata")} for h in hits] if hits else []
#         context_block = "\n\n---\n".join(context_texts)[:4000]  # truncate

#         # 5. Build prompt with memory + context
#         mem_block = "\n".join([f'{m["role"]}: {m["text"]}' for m in history]) if history else ""
#         system_prompt = "You are an assistant answering questions using the provided context. If unknown, say you don't know."
#         user_prompt = f"{mem_block}\nUser: {req.message}\n\nContext:\n{context_block}\n\nAnswer concisely and cite sources by chunk id."

#         # 6. Call LLM
#         reply = await asyncio.to_thread(call_llm, system_prompt, user_prompt)

#         # 7. Append messages to Redis memory
#         try:
#             await append_message(req.chat_id, "user", req.message)
#             await append_message(req.chat_id, "assistant", reply)
#         except Exception as e:
#             print("Redis append error:", e)

#         return ChatResponse(reply=reply, sources=sources)

#     except Exception as e:
#         print("Unhandled error in chat_endpoint:", e)
#         raise HTTPException(status_code=500, detail=f"Internal Server Error: {e}")
