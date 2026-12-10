"""Async Gemini client wrapper with transient-error retries and structured outputs."""

import asyncio
from collections.abc import AsyncGenerator
import hashlib
import math
import os
import re
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import settings

T = TypeVar("T", bound=BaseModel)


class GeminiQuotaError(Exception):
    """A provider quota was exhausted; retry only after the suggested delay."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(1, math.ceil(retry_after))
        super().__init__(
            f"Gemini's request quota is exhausted. Please retry in {self.retry_after} seconds. "
            "If this keeps happening, check your Gemini API quota and billing."
        )


def _is_quota_error(exc: Exception) -> bool:
    return getattr(exc, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(exc).upper()


def _quota_retry_delay(exc: Exception) -> float:
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        error = details.get("error", details)
        if isinstance(error, dict):
            for item in error.get("details", []):
                if isinstance(item, dict) and item.get("@type", "").endswith("RetryInfo"):
                    match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(item.get("retryDelay", "")))
                    if match:
                        return float(match.group(1))
    message = getattr(exc, "message", "") or ""
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", message, re.IGNORECASE)
    return float(match.group(1)) if match else 60.0


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(code in msg for code in ("503", "UNAVAILABLE"))


class GeminiClient:
    """Thin, resilient async wrapper around google.genai.Client."""

    def __init__(self, api_key: str | None = None) -> None:
        raw = api_key or settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self._api_key = raw.strip().strip('"').strip("'")
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key or self._api_key == "your_gemini_api_key_here":
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey "
                    "and add it to your .env file."
                )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        return self._client

    async def _with_retry(self, coro_factory):
        last_exc: Exception | None = None
        for attempt in range(settings.llm_max_retries + 1):
            try:
                return await coro_factory()
            except Exception as exc:
                last_exc = exc
                if _is_quota_error(exc):
                    delay = _quota_retry_delay(exc)
                    if attempt < settings.llm_max_retries and delay <= 2:
                        await asyncio.sleep(delay)
                        continue
                    raise GeminiQuotaError(delay) from exc
                if attempt < settings.llm_max_retries and _is_transient_error(exc):
                    await asyncio.sleep(0.4 * (2**attempt))
                    continue
                raise
        raise last_exc  # pragma: no cover

    async def generate_json(
        self,
        prompt: str,
        schema: type[T],
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Generate a validated Pydantic object using Gemini structured outputs."""
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
            system_instruction=system_instruction,
        )
        response = await self._with_retry(
            lambda: self.client.aio.models.generate_content(
                model=model or settings.fast_model,
                contents=prompt,
                config=config,
            )
        )
        if not response.text:
            raise ValueError("Empty JSON response from Gemini.")
        return schema.model_validate_json(response.text)

    async def generate_text(
        self,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Generate a plain text response asynchronously."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        response = await self._with_retry(
            lambda: self.client.aio.models.generate_content(
                model=model or settings.fast_model,
                contents=prompt,
                config=config,
            )
        )
        return response.text or ""

    async def stream_text(
        self,
        prompt: str,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.3,
    ) -> AsyncGenerator[str, None]:
        """Stream text tokens asynchronously for minimum Time-To-First-Token."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        stream = await self._with_retry(
            lambda: self.client.aio.models.generate_content_stream(
                model=model or settings.fast_model,
                contents=prompt,
                config=config,
            )
        )
        try:
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            if _is_quota_error(exc):
                raise GeminiQuotaError(_quota_retry_delay(exc)) from exc
            raise

    async def embed_text(self, text: str) -> list[float]:
        """Compute an embedding vector via Gemini, falling back to local hashing if unavailable."""
        if not text.strip():
            return self._local_hash_embedding("")
        try:
            res = await self.client.aio.models.embed_content(
                model=settings.embedding_model,
                contents=text,
            )
            if res.embeddings and res.embeddings[0].values:
                return list(res.embeddings[0].values)
        except Exception:
            pass
        return self._local_hash_embedding(text)

    @staticmethod
    def _local_hash_embedding(text: str, dim: int = 128) -> list[float]:
        """Deterministic, zero-latency fallback embedding for offline/test mode."""
        vec = [0.0] * dim
        for token in text.lower().split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


gemini_client = GeminiClient()
