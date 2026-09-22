"""
Splits ingested documents into retrievable chunks. Handles three
modalities: plain text, PDFs (text extracted page-by-page), and images
(passed through untouched -- an image *is* the chunk).
"""
from dataclasses import dataclass, field
from typing import Literal
from io import BytesIO

from pypdf import PdfReader


class ChunkingLimitError(ValueError):
    """The document exceeds a configured ingestion limit (e.g. page count)."""


@dataclass
class Chunk:
    # Always set by chunk_text/chunk_pdf/chunk_image (image chunks get their
    # caption, or a filename-derived description); Optional only for callers
    # that build a Chunk by hand.
    text: str | None
    modality: Literal["text", "image"]
    image_bytes: bytes | None = None
    metadata: dict = field(default_factory=dict)


def chunk_text(text: str, source: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Simple recursive-ish character splitter with overlap, sentence-aware
    where possible so chunks don't cut off mid-idea."""
    chunks: list[Chunk] = []
    start = 0
    n = len(text)
    idx = 0
    while start < n:
        end = min(start + chunk_size, n)
        # try not to cut mid-sentence: extend to the next period within a
        # small lookahead window
        if end < n:
            lookahead = text[end:end + 80]
            period = lookahead.find(". ")
            if period != -1:
                end += period + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(
                text=piece,
                modality="text",
                metadata={"source": source, "chunk_index": idx},
            ))
            idx += 1
        start = max(end - overlap, end) if end == n else end - overlap
        if start <= 0:
            start = end
    return chunks


def chunk_pdf(pdf_bytes: bytes, source: str, max_pages: int | None = None) -> list[Chunk]:
    reader = PdfReader(BytesIO(pdf_bytes))
    if max_pages is not None and len(reader.pages) > max_pages:
        # A 20 MB upload can hold thousands of pages; extracting and embedding
        # all of them is minutes of CPU per request.
        raise ChunkingLimitError(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}")
    chunks: list[Chunk] = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        page_chunks = chunk_text(text, source=source)
        for c in page_chunks:
            c.metadata["page"] = page_num + 1
        chunks.extend(page_chunks)
    return chunks


def chunk_image(image_bytes: bytes, source: str, caption: str | None = None) -> list[Chunk]:
    """An image is a single chunk. An optional caption (alt text, OCR
    output, or a user-provided description) is stored alongside it so
    text-only rerankers/graders still have something to read.

    When no caption is supplied -- the common case, since the upload UI
    doesn't require one -- `text` used to be left as None. That silently
    broke every text-based stage of the pipeline for images: the reranker
    skips candidates with no `text` entirely, the relevance grader saw a
    useless "[image: None]" passage, lexical search had nothing to match
    against, and the embedding fallback (see embed_image) had no
    descriptive text to embed. Falling back to a filename-derived
    description keeps all of those stages working even without a caption.
    """
    text = caption.strip() if caption and caption.strip() else f"Image file named {source}."
    return [Chunk(
        text=text,
        modality="image",
        image_bytes=image_bytes,
        metadata={"source": source, "caption": caption},
    )]
