from __future__ import annotations

from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generate embeddings for chunks and user queries."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self.model.encode(query, normalize_embeddings=True)
        return vector.tolist()
