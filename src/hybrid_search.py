from __future__ import annotations

import re


class HybridSearch:
    """Combine semantic similarity with lightweight keyword matching."""

    def __init__(self, semantic_weight: float = 0.7, keyword_weight: float = 0.3) -> None:
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]*", text.lower())

    @staticmethod
    def _semantic_score(distance: object) -> float:
        try:
            d = float(distance)
        except Exception:
            return 0.0

        # Chroma returns distance where lower is better.
        return 1.0 / (1.0 + max(d, 0.0))

    def _keyword_score(self, query: str, chunk_text: str) -> float:
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return 0.0

        c_tokens = set(self._tokenize(chunk_text))
        if not c_tokens:
            return 0.0

        matched = sum(1 for token in q_tokens if token in c_tokens)
        overlap_score = matched / len(set(q_tokens))

        # Extra bonus for numeric and exact-phrase matches.
        number_tokens = [token for token in q_tokens if token.isdigit()]
        number_bonus = 0.12 if number_tokens and any(token in c_tokens for token in number_tokens) else 0.0

        query_phrase = query.strip().lower()
        phrase_bonus = 0.08 if len(query_phrase) > 6 and query_phrase in chunk_text.lower() else 0.0

        return min(overlap_score + number_bonus + phrase_bonus, 1.0)

    def rank(
        self,
        query: str,
        chunks: list[dict[str, object]],
        top_k: int,
    ) -> list[dict[str, object]]:
        if not chunks:
            return []

        scored: list[dict[str, object]] = []
        for chunk in chunks:
            semantic_score = self._semantic_score(chunk.get("distance"))
            keyword_score = self._keyword_score(query, str(chunk.get("text", "")))
            final_score = (self.semantic_weight * semantic_score) + (self.keyword_weight * keyword_score)

            item = dict(chunk)
            item["semantic_score"] = semantic_score
            item["keyword_score"] = keyword_score
            item["hybrid_score"] = final_score
            scored.append(item)

        scored.sort(key=lambda row: float(row.get("hybrid_score", 0.0)), reverse=True)
        return scored[:top_k]
