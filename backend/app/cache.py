"""Redis JSON cache for embeddings, retrieval results, LLM answers and judge verdicts."""

import hashlib
import json
from typing import Any

import redis.asyncio as redis

from app.config import settings

client: redis.Redis = redis.from_url(settings.redis_url, decode_responses=True)


def make_key(namespace: str, *parts: Any) -> str:
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()
    return f"{namespace}:{digest}"


async def get_json(key: str) -> Any | None:
    raw = await client.get(key)
    await client.incr("cache:stats:hits" if raw is not None else "cache:stats:misses")
    return None if raw is None else json.loads(raw)


async def set_json(key: str, value: Any, ttl: int | None = None) -> None:
    await client.set(key, json.dumps(value, default=str), ex=ttl or settings.cache_ttl_seconds)


async def stats() -> dict[str, int]:
    hits, misses = await client.mget("cache:stats:hits", "cache:stats:misses")
    return {"hits": int(hits or 0), "misses": int(misses or 0)}
