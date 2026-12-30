"""
api/cache.py

Response caching layer using Redis.
Caches generated differential diagnoses by SHA-256 hash of input text & params.
Optional dependency — degrades gracefully to uncached inference on connection or
transient Redis errors.
"""

from __future__ import annotations

import json
import hashlib
import time
from typing import Any, Dict, Optional, Tuple

import redis.asyncio as aioredis

from src.utils.logger import get_logger

log = get_logger("api.cache")


class ResponseCache:
    """
    Async Redis response cache for differential diagnosis results.

    Parameters
    ----------
    redis_url : str
        Redis connection string (e.g. "redis://localhost:6379").
    ttl : int
        Cache expiration time in seconds (default 3600 = 1 hour).
    """

    def __init__(self, redis_url: str, ttl: int = 3600):
        self.redis_url = redis_url
        self.ttl = ttl
        self._client: Optional[Any] = None
        self.hits = 0
        self.misses = 0

    async def connect(self) -> bool:
        """Connect to Redis server. Returns True on success, False on failure."""
        try:
            self._client = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
            )
            await self._client.ping()
            log.info(f"Connected to Redis cache @ {self.redis_url}")
            return True
        except Exception as exc:
            log.error(f"Redis connection failed at {self.redis_url}: {exc}")
            self._client = None
            return False

    async def close(self):
        """Close connection."""
        if self._client:
            await self._client.aclose()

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
        """Retrieve cached response if available. Returns None on miss or Redis error."""
        if not self._client:
            self.misses += 1
            return None

        key = self._make_key(clinical_text, mode, use_rag, top_k)
        try:
            val = await self._client.get(key)
            if val:
                self.hits += 1
                log.debug(f"Redis cache HIT for key={key[:16]}")
                data = json.loads(val)
                data["cached"] = True
                return data
        except Exception as exc:
            log.warning(f"Redis GET error (degrading to uncached inference): {exc}")
            self.misses += 1
            return None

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
        """Cache response data. Returns False on Redis error."""
        if not self._client:
            return False

        key = self._make_key(clinical_text, mode, use_rag, top_k)
        payload = json.dumps(response_data)
        try:
            await self._client.setex(key, self.ttl, payload)
            log.debug(f"Cached response in Redis key={key[:16]} ttl={self.ttl}s")
            return True
        except Exception as exc:
            log.warning(f"Redis SET error (continuing without caching): {exc}")
            return False

    async def flush(self) -> int:
        """Flush cache. Returns 0 if disconnected or on Redis error."""
        if not self._client:
            return 0

        try:
            keys = await self._client.keys("dx_cache:*")
            count = await self._client.delete(*keys) if keys else 0
            self.hits = 0
            self.misses = 0
            log.info(f"Flushed {count} cache keys")
            return count
        except Exception as exc:
            log.warning(f"Redis flush error: {exc}")
            return 0

    def get_metrics(self) -> Dict[str, Any]:
        """Return cache hit/miss statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(hit_rate, 4),
            "backend": "redis",
        }
