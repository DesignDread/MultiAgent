"""Document loader for PDF, Markdown, and text files with overlapping chunking."""

from pathlib import Path
from pypdf import PdfReader

from app.config import settings
from app.rag.chunker import DocumentChunk, chunk_text


def load_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """Extract text page-by-page from a PDF and split into overlapping chunks."""
    reader = PdfReader(str(pdf_path))
    chunks: list[DocumentChunk] = []
    title = pdf_path.stem.replace("_", " ").title()

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue
        chunks.extend(
            chunk_text(
                text=raw_text,
                source=pdf_path.name,
                title=f"{title} (p.{page_num})",
                page=page_num,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks


def load_text_chunks(
    file_path: Path,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """Load a .txt or .md file into overlapping chunks."""
    content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return []
    title = file_path.stem.replace("_", " ").title()
    return chunk_text(
        text=content,
        source=file_path.name,
        title=title,
        page=None,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def load_directory_chunks(
    docs_dir: str = settings.docs_dir,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    """Load and chunk all supported documents (.pdf, .md, .txt) in docs_dir."""
    root = Path(docs_dir)
    if not root.exists():
        return []

    all_chunks: list[DocumentChunk] = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            all_chunks.extend(load_pdf_chunks(path, chunk_size, chunk_overlap))
        elif suffix in {".md", ".txt"}:
            all_chunks.extend(load_text_chunks(path, chunk_size, chunk_overlap))
    return all_chunks
