"""1. Document Retrieval Agent: chunked PDF/MD/TXT + hybrid keyword/vector RAG."""

import asyncio
import re
import time
import numpy as np

from app.config import settings
from app.data.seed_data import ENTERPRISE_DOCS
from app.llm.gemini_client import GeminiClient, gemini_client
from app.models import AgentResult
from app.rag.chunker import DocumentChunk, chunk_text
from app.rag.loader import load_directory_chunks


class DocumentRetrievalAgent:
    """Retrieves top-K overlapping document chunks using hybrid semantic + lexical scoring."""

    def __init__(
        self,
        docs_dir: str = settings.docs_dir,
        llm: GeminiClient = gemini_client,
        chunks: list[DocumentChunk] | None = None,
    ) -> None:
        self._docs_dir = docs_dir
        self._llm = llm
        self._chunks: list[DocumentChunk] | None = chunks
        self._chunk_vectors: list[np.ndarray] | None = None

    def _load_chunks(self) -> list[DocumentChunk]:
        if self._chunks is not None:
            return self._chunks
        loaded = load_directory_chunks(
            docs_dir=self._docs_dir,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not loaded:
            # Fallback to in-memory seed docs if docs_dir is empty
            for doc in ENTERPRISE_DOCS:
                loaded.extend(
                    chunk_text(
                        text=doc["content"],
                        source=doc["id"],
                        title=doc["title"],
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                )
        self._chunks = loaded
        return self._chunks

    async def _ensure_indexed(self) -> None:
        if self._chunk_vectors is not None:
            return
        chunks = self._load_chunks()
        if not chunks:
            self._chunk_vectors = []
            return
        raw_vecs = await asyncio.gather(
            *(self._llm.embed_text(f"{c.title} {c.text}") for c in chunks)
        )
        vectors: list[np.ndarray] = []
        for raw in raw_vecs:
            vec = np.array(raw, dtype=np.float32)
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm > 0 else vec)
        self._chunk_vectors = vectors

    @staticmethod
    def _keyword_score(query: str, text: str) -> float:
        q_tokens = set(re.findall(r"\w{2,}", query.lower()))
        t_tokens = set(re.findall(r"\w{2,}", text.lower()))
        if not q_tokens:
            return 0.0
        return len(q_tokens & t_tokens) / len(q_tokens)

    async def retrieve(self, query: str, top_k: int = 3) -> AgentResult:
        t0 = time.perf_counter()
        try:
            await self._ensure_indexed()
            chunks = self._chunks or []
            if not chunks:
                return AgentResult(
                    agent_name="DocumentRetrievalAgent",
                    success=True,
                    content="No enterprise documents indexed.",
                    sources=[],
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )

            q_vec = np.array(await self._llm.embed_text(query), dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm

            scored: list[tuple[float, DocumentChunk]] = []
            for chunk, c_vec in zip(chunks, self._chunk_vectors or []):
                vec_score = float(np.dot(q_vec, c_vec)) if c_vec.shape == q_vec.shape else 0.0
                kw_score = self._keyword_score(query, f"{chunk.title} {chunk.text}")
                hybrid_score = 0.65 * vec_score + 0.35 * kw_score
                scored.append((hybrid_score, chunk))

            scored.sort(key=lambda x: x[0], reverse=True)
            top_chunks = [chunk for _, chunk in scored[:top_k]]

            content = "\n\n".join(
                f"[{c.source}{f' p.{c.page}' if c.page else ''} | chunk {c.chunk_index}] {c.text}"
                for c in top_chunks
            )
            sources = list(dict.fromkeys(c.title for c in top_chunks))
            return AgentResult(
                agent_name="DocumentRetrievalAgent",
                success=True,
                content=content,
                sources=sources,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            return AgentResult(
                agent_name="DocumentRetrievalAgent",
                success=False,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
