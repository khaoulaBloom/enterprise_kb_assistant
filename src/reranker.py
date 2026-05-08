from __future__ import annotations

from sentence_transformers import CrossEncoder


class RerankerService:
    """Re-rank retrieved chunks using a cross-encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, chunks: list[dict[str, object]], top_n: int) -> list[dict[str, object]]:
        if not chunks:
            return []

        model = self._get_model()
        pairs = [(query, str(chunk.get("text", ""))) for chunk in chunks]
        scores = model.predict(pairs)

        ranked = []
        for chunk, score in zip(chunks, scores):
            item = dict(chunk)
            item["rerank_score"] = float(score)
            ranked.append(item)

        ranked.sort(key=lambda item: float(item.get("rerank_score", 0.0)), reverse=True)
        return ranked[:top_n]
