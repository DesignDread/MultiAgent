"""Structure-aware overlapping text chunker for enterprise RAG."""

import re
from pydantic import BaseModel


class DocumentChunk(BaseModel):
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    source: str
    title: str
    page: int | None = None
    chunk_index: int
    text: str


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences/paragraphs while preserving natural boundaries."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    # Split on paragraph breaks or sentence endings followed by whitespace
    parts = re.split(r"(?:\n\s*\n|(?<=[.!?])\s+)", normalized)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text(
    text: str,
    source: str,
    title: str,
    page: int | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks respecting sentence/paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    units = _split_sentences(text)
    if not units:
        return []

    chunks: list[DocumentChunk] = []
    current_units: list[str] = []
    current_len = 0
    chunk_idx = 0

    for unit in units:
        # Handle a single oversized sentence/block by slicing cleanly
        if len(unit) > chunk_size:
            if current_units:
                chunk_str = " ".join(current_units)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source}::p{page or 0}::c{chunk_idx}",
                        source=source,
                        title=title,
                        page=page,
                        chunk_index=chunk_idx,
                        text=chunk_str,
                    )
                )
                chunk_idx += 1
                current_units = []
                current_len = 0

            step = chunk_size - chunk_overlap
            for start in range(0, len(unit), step):
                slice_text = unit[start : start + chunk_size].strip()
                if slice_text:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source}::p{page or 0}::c{chunk_idx}",
                            source=source,
                            title=title,
                            page=page,
                            chunk_index=chunk_idx,
                            text=slice_text,
                        )
                    )
                    chunk_idx += 1
            continue

        added_len = len(unit) + (1 if current_units else 0)
        if current_len + added_len > chunk_size and current_units:
            chunk_str = " ".join(current_units)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::p{page or 0}::c{chunk_idx}",
                    source=source,
                    title=title,
                    page=page,
                    chunk_index=chunk_idx,
                    text=chunk_str,
                )
            )
            chunk_idx += 1

            # Retain trailing units up to chunk_overlap characters
            overlap_units: list[str] = []
            overlap_len = 0
            for prev_unit in reversed(current_units):
                if overlap_len + len(prev_unit) + 1 <= chunk_overlap:
                    overlap_units.insert(0, prev_unit)
                    overlap_len += len(prev_unit) + 1
                else:
                    break
            current_units = overlap_units
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1)

        current_units.append(unit)
        current_len += len(unit) + (1 if len(current_units) > 1 else 0)

    if current_units:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}::p{page or 0}::c{chunk_idx}",
                source=source,
                title=title,
                page=page,
                chunk_index=chunk_idx,
                text=" ".join(current_units),
            )
        )

    return chunks
