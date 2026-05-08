from __future__ import annotations

from src.embeddings import EmbeddingService
from src.hybrid_search import HybridSearch
from src.vector_store import ChromaVectorStore


class Retriever:
    """Retrieve top relevant chunks for a user query."""

    def __init__(self, vector_store: ChromaVectorStore, embedding_service: EmbeddingService) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.hybrid = HybridSearch()

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        metadata_filter: dict[str, object] | None = None,
        use_hybrid_search: bool = True,
        candidate_k: int | None = None,
    ) -> list[dict[str, object]]:
        query_embedding = self.embedding_service.embed_query(query)
        first_pass_k = candidate_k if candidate_k is not None else max(top_k * 3, top_k)
        candidates = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=first_pass_k,
            metadata_filter=metadata_filter,
        )

        if not use_hybrid_search:
            return candidates[:top_k]

        return self.hybrid.rank(query=query, chunks=candidates, top_k=top_k)
