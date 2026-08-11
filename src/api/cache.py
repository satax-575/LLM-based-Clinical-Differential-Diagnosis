"""
api/cache.py

Response caching layer using Redis (with in-memory dict fallback).
Caches generated differential diagnoses by SHA-256 hash of input text & params.
"""

from __future__ import annotations

import json
import hashlib
import time
from typing import Any, Dict, Optional, Tuple
from src.utils.logger import get_logger

log = get_logger("api.cache")

try:
    import redis.asyncio as aioredis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    log.warning("redis-py not installed — using in-memory cache fallback")


class ResponseCache:
    """
    Async response cache with Redis backend and in-memory fallback.

    Parameters
    ----------
    redis_url : str
        Redis connection string (e.g. "redis://localhost:6379").
    ttl : int
        Cache expiration time in seconds (default 3600 = 1 hour).
    """

    def __init__(self, redis_url: str = "redis://localhost:6379", ttl: int = 3600):
        self.redis_url = redis_url
        self.ttl = ttl
        self._client: Optional[Any] = None
        self._memory_cache: Dict[str, Tuple[float, str]] = {}  # key -> (expires_at, json_data)
        self.hits = 0
        self.misses = 0

    async def connect(self) -> bool:
        """Connect to Redis server."""
        if not REDIS_AVAILABLE:
            log.info("Redis library unavailable; operating in memory cache mode.")
            return False

        try:
            self._client = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_timeout=3.0,
            )
            await self._client.ping()
            log.info(f"Connected to Redis cache @ {self.redis_url}")
            return True
        except Exception as exc:
            log.warning(f"Could not connect to Redis ({exc}); falling back to memory cache.")
            self._client = None
            return False

    async def close(self):
        """Close connection."""
        if self._client:
            await self._client.close()

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    def _make_key(
        self,
        clinical_text: str,
        mode: str,
        use_rag: bool,
        top_k: int,
    ) -> str:
        """Generate deterministic cache key."""
        raw = f"dx:{clinical_text.strip()}:{mode}:{use_rag}:{top_k}"
        return "dx_cache:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(
        self,
        clinical_text: str,
        mode: str,
        use_rag: bool,
        top_k: int,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached response if available."""
        key = self._make_key(clinical_text, mode, use_rag, top_k)

        # 1. Redis lookup
        if self._client:
            try:
                val = await self._client.get(key)
                if val:
                    self.hits += 1
                    log.debug(f"Redis cache HIT for key={key[:16]}")
                    data = json.loads(val)
                    data["cached"] = True
                    return data
            except Exception as exc:
                log.error(f"Redis get error: {exc}")

        # 2. In-memory lookup
        if key in self._memory_cache:
            expires_at, val = self._memory_cache[key]
            if time.time() < expires_at:
                self.hits += 1
                log.debug(f"Memory cache HIT for key={key[:16]}")
                data = json.loads(val)
                data["cached"] = True
                return data
            else:
                del self._memory_cache[key]

        self.misses += 1
        return None

    async def set(
        self,
        clinical_text: str,
        mode: str,
        use_rag: bool,
        top_k: int,
        response_data: Dict[str, Any],
    ) -> bool:
        """Cache response data."""
        key = self._make_key(clinical_text, mode, use_rag, top_k)
        payload = json.dumps(response_data)

        # 1. Redis store
        if self._client:
            try:
                await self._client.setex(key, self.ttl, payload)
                log.debug(f"Cached response in Redis key={key[:16]} ttl={self.ttl}s")
                return True
            except Exception as exc:
                log.error(f"Redis set error: {exc}")

        # 2. In-memory store
        self._memory_cache[key] = (time.time() + self.ttl, payload)
        log.debug(f"Cached response in memory key={key[:16]}")
        return True

    async def flush(self) -> int:
        """Flush cache."""
        count = 0
        if self._client:
            try:
                keys = await self._client.keys("dx_cache:*")
                if keys:
                    count = await self._client.delete(*keys)
            except Exception as exc:
                log.error(f"Redis flush error: {exc}")

        count += len(self._memory_cache)
        self._memory_cache.clear()
        self.hits = 0
        self.misses = 0
        log.info(f"Flushed {count} cache keys")
        return count

    def get_metrics(self) -> Dict[str, Any]:
        """Return cache hit/miss statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(hit_rate, 4),
            "backend": "redis" if self._client else "memory",
            "memory_items": len(self._memory_cache),
        }
