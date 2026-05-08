from __future__ import annotations

from pathlib import Path

from src.chunker import chunk_pages
from src.embeddings import EmbeddingService
from src.pdf_loader import extract_pdf_pages
from src.text_loader import load_text_source
from src.vector_store import ChromaVectorStore
from src.web_loader import load_web_url


class IngestionService:
    """Central ingestion entry point for all source types."""

    def __init__(self, vector_store: ChromaVectorStore, embedding_service: EmbeddingService) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def ingest_pdf(self, pdf_path: str | Path) -> dict[str, int | str]:
        pages = extract_pdf_pages(pdf_path)
        return self._ingest_pages(pages, source_type="pdf")

    def ingest_url(self, url: str) -> dict[str, int | str]:
        pages = load_web_url(url)
        return self._ingest_pages(pages, source_type="url")

    def ingest_text(self, text: str, source_name: str = "inline_text") -> dict[str, int | str]:
        pages = load_text_source(text, source_name=source_name, source_type="text")
        return self._ingest_pages(pages, source_type="text")

    def _ingest_pages(self, pages: list[dict[str, object]], source_type: str) -> dict[str, int | str]:
        if not pages:
            raise ValueError("No pages/content found to ingest.")

        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError("No chunks were generated from this source.")

        # Batch embeddings to keep ingestion stable for large sources.
        batch_size = 64
        vector_total = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_texts = [str(chunk["text"]) for chunk in batch_chunks]
            batch_vectors = self.embedding_service.embed_texts(batch_texts)
            self.vector_store.add_chunks(chunks=batch_chunks, embeddings=batch_vectors)
            vector_total += len(batch_vectors)

        source_name = str(pages[0].get("source_name", pages[0].get("source", "unknown")))
        return {
            "source_name": source_name,
            "source_type": source_type,
            "pages": len(pages),
            "chunks": len(chunks),
            "vectors": vector_total,
        }
