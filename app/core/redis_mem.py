# app/core/redis_mem.py
import os
import json
import redis.asyncio as redis
from typing import List

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)

CHAT_PREFIX = "chat:"

async def append_message(chat_id: str, role: str, text: str, max_messages: int = 50):
    key = CHAT_PREFIX + chat_id
    obj = {"role": role, "text": text}
    await r.rpush(key, json.dumps(obj))
    await r.ltrim(key, -max_messages, -1)

async def read_messages(chat_id: str, limit: int = 10) -> List[dict]:
    key = CHAT_PREFIX + chat_id
    vals = await r.lrange(key, -limit, -1)
    out = []
    for v in vals:
        out.append(json.loads(v))
    return out
