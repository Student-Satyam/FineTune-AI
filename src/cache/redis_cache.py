from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger("fintune_ai")


def build_cache_key(
    *,
    model_version: str,
    question: str,
    context: str | None,
    max_new_tokens: int | None,
    temperature: float | None,
) -> str:
    payload = {
        "model_version": model_version,
        "question": question.strip().lower(),
        "context": (context or "").strip().lower(),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"fintune_ai:chat:{model_version}:{digest}"


class ResponseCache:
    """Redis response cache with safe graceful fallback if Redis is unavailable."""

    def __init__(self, redis_url: str, ttl_seconds: int = 3600) -> None:
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self._client: Any = None
        self.available: bool = False

    def connect(self) -> None:
        try:
            import redis

            client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            client.ping()
            self._client = client
            self.available = True
            logger.info("Connected to Redis cache at %s", self.redis_url)
        except Exception as exc:
            self._client = None
            self.available = False
            logger.warning("Redis unavailable (%s); continuing without cache", exc)

    def ping(self) -> bool:
        if not self._client:
            return False
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def get_json(self, key: str) -> dict[str, Any] | None:
        if not self.available or not self._client:
            return None
        try:
            raw = self._client.get(key)
            if not raw:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis GET error for %s: %s", key, exc)
            return None

    def set_json(self, key: str, value: dict[str, Any]) -> None:
        if not self.available or not self._client:
            return
        try:
            self._client.setex(key, self.ttl_seconds, json.dumps(value))
        except Exception as exc:
            logger.warning("Redis SET error for %s: %s", key, exc)
