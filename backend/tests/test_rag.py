"""Unit tests for chunking + reranking logic (no network/model calls needed
for chunking; reranker test uses a tiny in-memory fake to stay fast)."""
import pytest

from app.rag.chunking import ChunkingLimitError, chunk_image, chunk_pdf, chunk_text


def test_chunk_text_splits_long_text():
    text = "Sentence one. " * 200  # long enough to force multiple chunks
    chunks = chunk_text(text, source="unit-test", chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(c.modality == "text" for c in chunks)
    assert all(c.metadata["source"] == "unit-test" for c in chunks)


def test_chunk_text_short_text_single_chunk():
    text = "Just one short sentence."
    chunks = chunk_text(text, source="unit-test")
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_chunk_image_without_caption_still_has_retrievable_text():
    """Regression test: an image chunk with no caption used to get
    text=None, which made the reranker skip it, the grader see a useless
    "[image: None]" passage, and lexical search have nothing to match.
    A filename-derived description keeps every text-based pipeline stage
    working even when the uploader didn't provide a caption."""
    chunks = chunk_image(b"fake-bytes", source="team_photo.jpg")
    assert len(chunks) == 1
    assert chunks[0].text
    assert "team_photo.jpg" in chunks[0].text
    assert chunks[0].metadata["caption"] is None


def test_chunk_image_prefers_explicit_caption():
    chunks = chunk_image(b"fake-bytes", source="team_photo.jpg", caption="Three engineers at a whiteboard")
    assert chunks[0].text == "Three engineers at a whiteboard"


def test_embed_image_fallback_uses_provided_text_not_byte_count():
    """Regression test: without CLIP installed, embed_image used to hash
    "image <n> bytes" -- a string sharing no vocabulary with real queries,
    so images could only ever be retrieved by coincidence. It should now
    embed into the same fallback space as the caller-supplied description,
    matching what embed_text() produces for the same string."""
    from app.rag.embeddings import embed_image, embed_text, _fallback

    description = "Image file named team_photo.jpg."
    vector = _fallback(description)
    assert embed_image(b"not a real image", fallback_text=description) == vector
    # And that fallback space is the same one queries are embedded into.
    assert embed_text(description) == vector


def test_rerank_falls_back_without_text(monkeypatch):
    from app.rag import reranker

    candidates = [{"score": 0.9, "modality": "image"}, {"score": 0.4, "modality": "image"}]
    result = reranker.rerank("some query", candidates, top_k=2)
    assert len(result) == 2


def _blank_pdf(pages):
    from io import BytesIO

    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_over_the_page_limit_is_refused_before_any_text_is_extracted():
    with pytest.raises(ChunkingLimitError):
        chunk_pdf(_blank_pdf(5), source="big.pdf", max_pages=3)


def test_pdf_within_the_page_limit_is_processed():
    assert chunk_pdf(_blank_pdf(3), source="ok.pdf", max_pages=3) == []  # blank pages: no text, but no error
