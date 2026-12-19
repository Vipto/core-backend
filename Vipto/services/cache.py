"""Redis caching for full generation results and reusable empty scene backgrounds."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import redis

from config.settings import Settings, get_settings


def hash_text(text: str) -> str:
    """Short deterministic SHA-256 prefix for prompt strings."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class GenerationCache:
    """Caches generation outputs and empty scene backgrounds in Redis."""

    RESULT_PREFIX = "vipto:cache:gen"
    SCENE_PREFIX = "vipto:cache:scene"

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        result_ttl: int | None = None,
        scene_ttl: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._redis = redis_client or redis.Redis.from_url(
            self._settings.redis_url,
            decode_responses=True,
        )
        self._result_ttl = (
            result_ttl if result_ttl is not None else self._settings.cache_ttl_seconds
        )
        self._scene_ttl = (
            scene_ttl if scene_ttl is not None else self._settings.scene_cache_ttl_seconds
        )

    @classmethod
    def build_result_key(
        cls,
        *,
        category: str,
        style: str,
        mode: str,
        prompt: str,
        size: str,
        seed: int | None,
        input_image_hash: str,
    ) -> str:
        """Key on (category, style, mode, prompt hash, size, seed, input image hash)."""
        p_hash = hash_text(prompt)
        seed_part = str(seed) if seed is not None else "auto"
        return (
            f"{cls.RESULT_PREFIX}:"
            f"{category}:{style}:{mode}:{p_hash}:{size}:{seed_part}:{input_image_hash}"
        )

    @classmethod
    def build_scene_key(
        cls,
        *,
        category: str,
        style: str,
        prompt: str,
        size: str,
        seed: int | None,
    ) -> str:
        """Key on (category, style, prompt hash, size, seed) for reusable scenes."""
        p_hash = hash_text(prompt)
        seed_part = str(seed) if seed is not None else "default"
        return f"{cls.SCENE_PREFIX}:{category}:{style}:{p_hash}:{size}:{seed_part}"

    def get_result(self, key: str) -> dict[str, Any] | None:
        raw = self._redis.get(key)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def set_result(self, key: str, payload: dict[str, Any]) -> None:
        self._redis.setex(key, self._result_ttl, json.dumps(payload))

    def get_scene(self, key: str) -> bytes | None:
        raw = self._redis.get(key)
        if not raw:
            return None
        try:
            return base64.b64decode(raw)
        except Exception:
            return None

    def set_scene(self, key: str, image_bytes: bytes) -> None:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        self._redis.setex(key, self._scene_ttl, encoded)

