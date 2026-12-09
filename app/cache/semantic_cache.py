"""Two-tier (L1 exact + L2 semantic vector) bounded in-memory cache."""

from dataclasses import dataclass
import time
import numpy as np

from app.config import settings
from app.llm.gemini_client import GeminiClient, gemini_client


@dataclass
class _CacheEntry:
    query: str
    response: str
    embedding: np.ndarray
    created_at: float


class SemanticCache:
    """Fast L1 exact-match + L2 cosine-similarity semantic cache with bounded size."""

    def __init__(
        self,
        llm: GeminiClient = gemini_client,
        threshold: float = settings.semantic_cache_threshold,
        ttl_seconds: int = settings.cache_ttl_seconds,
        max_entries: int = settings.cache_max_entries,
    ) -> None:
        self._llm = llm
        self._threshold = threshold
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._exact: dict[str, tuple[str, float]] = {}
        self._entries: list[_CacheEntry] = []

    @staticmethod
    def _normalize_key(query: str) -> str:
        return " ".join(query.lower().strip().split())

    def _evict_expired_and_overflow(self, now: float) -> None:
        self._entries = [e for e in self._entries if (now - e.created_at) < self._ttl]
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries :]
        expired_keys = [k for k, (_, ts) in self._exact.items() if (now - ts) >= self._ttl]
        for k in expired_keys:
            del self._exact[k]
        while len(self._exact) > self._max_entries:
            oldest_key = next(iter(self._exact))
            del self._exact[oldest_key]

    async def get(self, query: str) -> str | None:
        now = time.monotonic()
        key = self._normalize_key(query)
        if not key:
            return None

        # L1: Exact match (~0.01ms)
        if key in self._exact:
            resp, ts = self._exact[key]
            if (now - ts) < self._ttl:
                return resp
            del self._exact[key]

        # L2: Vector similarity (~2-15ms)
        self._evict_expired_and_overflow(now)
        if not self._entries:
            return None

        q_vec = np.array(await self._llm.embed_text(query), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return None
        q_vec = q_vec / q_norm

        best_score = -1.0
        best_resp: str | None = None
        for entry in self._entries:
            if entry.embedding.shape != q_vec.shape:
                continue
            score = float(np.dot(q_vec, entry.embedding))
            if score > best_score:
                best_score = score
                best_resp = entry.response

        if best_score >= self._threshold:
            return best_resp
        return None

    async def set(self, query: str, response: str) -> None:
        key = self._normalize_key(query)
        if not key or not response or not response.strip():
            return
        now = time.monotonic()
        self._exact[key] = (response, now)

        vec = np.array(await self._llm.embed_text(query), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        self._entries.append(
            _CacheEntry(query=query, response=response, embedding=vec, created_at=now)
        )
        self._evict_expired_and_overflow(now)


semantic_cache = SemanticCache()
