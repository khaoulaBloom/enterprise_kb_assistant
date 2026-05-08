from __future__ import annotations

import math
from pathlib import Path

from src.embeddings import EmbeddingService
from src.ingestion import IngestionService
from src.llm import LocalLLM
from src.query_rewriter import QueryRewriter
from src.reranker import RerankerService
from src.retriever import Retriever
from src.vector_store import ChromaVectorStore


class PDFQAPipeline:
    """Orchestrates ingestion, retrieval, and answer generation."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama3.1",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        persist_dir: str = "chroma_db",
        collection_name: str = "pdf_chunks",
    ) -> None:
        self.embedding_service = EmbeddingService(model_name=embedding_model)
        self.vector_store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )
        self.ingestion = IngestionService(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )
        self.retriever = Retriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )
        self.llm = LocalLLM(model_name=llm_model)
        self.query_rewriter = QueryRewriter(model_name=llm_model)
        self.reranker = RerankerService(model_name=reranker_model)

    def ingest_pdf(self, pdf_path: str | Path) -> dict[str, int]:
        try:
            stats = self.ingestion.ingest_pdf(pdf_path)
        except Exception as exc:
            raise RuntimeError(f"PDF extraction failed: {exc}") from exc
        return {k: int(v) for k, v in stats.items() if isinstance(v, int)}

    def ingest_url(self, url: str) -> dict[str, int]:
        try:
            stats = self.ingestion.ingest_url(url)
        except Exception as exc:
            raise RuntimeError(f"URL ingestion failed: {exc}") from exc
        return {k: int(v) for k, v in stats.items() if isinstance(v, int)}

    def ingest_text(self, text: str, source_name: str = "uploaded.txt") -> dict[str, int]:
        try:
            stats = self.ingestion.ingest_text(text=text, source_name=source_name)
        except Exception as exc:
            raise RuntimeError(f"Text ingestion failed: {exc}") from exc
        return {k: int(v) for k, v in stats.items() if isinstance(v, int)}

    def ingest_many_pdfs(self, pdf_paths: list[str | Path]) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        try:
            for pdf_path in pdf_paths:
                stats = self.ingestion.ingest_pdf(pdf_path)
                results.append(stats)
        except Exception as exc:
            raise RuntimeError(f"Batch PDF ingestion failed: {exc}") from exc
        return results

    def reset_index(self) -> None:
        self.vector_store.reset_collection()

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.lower().split())

    @staticmethod
    def _fallback_answer_from_context(
        question: str,
        context_sources: list[dict[str, object]],
    ) -> str:
        """Return a deterministic answer when LLM generation is unavailable."""
        if not context_sources:
            return (
                "I could not generate an answer because no relevant context was available. "
                "Try rephrasing your question or selecting a different source filter."
            )

        top = context_sources[0]
        top_text = " ".join(str(top.get("text", "")).split())
        if len(top_text) > 420:
            top_text = f"{top_text[:420].rstrip()}..."

        source_name = str(top.get("source_name", top.get("source", "source"))).strip() or "source"
        source_type = str(top.get("source_type", "")).strip().lower()
        page = top.get("page_number", top.get("page"))

        location = ""
        if source_type == "pdf" and page is not None:
            location = f" (page {page})"
        elif source_type == "url":
            section = str(top.get("section_title", "")).strip()
            if section:
                location = f" ({section})"

        return (
            "I could not reach the local LLM, so I’m answering from the retrieved context.\n\n"
            f"Question: {question}\n"
            f"Best matching source: {source_name}{location}\n\n"
            f"Relevant excerpt: {top_text}"
        )

    def _optimize_context(
        self,
        chunks: list[dict[str, object]],
        max_chunks: int = 3,
    ) -> list[dict[str, object]]:
        """Reduce context noise before sending chunks to the LLM."""
        optimized: list[dict[str, object]] = []
        seen_keys: set[str] = set()
        seen_texts: set[str] = set()

        for chunk in chunks:
            src = str(chunk.get("source_name", chunk.get("source", ""))).strip().lower()
            doc_id = str(chunk.get("document_id", "")).strip().lower()
            chunk_index = str(chunk.get("chunk_index", "")).strip()
            key = f"{src}:{doc_id}:{chunk_index}"
            text = str(chunk.get("text", "")).strip()
            norm = self._normalize_text(text)
            if not text:
                continue

            # Drop exact duplicate chunks by metadata or by normalized text.
            if key in seen_keys or norm in seen_texts:
                continue

            seen_keys.add(key)
            seen_texts.add(norm)
            optimized.append(chunk)
            if len(optimized) >= max_chunks:
                break

        return optimized

    @staticmethod
    def _normalize_rerank_score(value: float) -> float:
        # Cross-encoder outputs can be logits or already-normalized values.
        if 0.0 <= value <= 1.0:
            return value
        clipped = max(-12.0, min(12.0, value))
        return 1.0 / (1.0 + math.exp(-(clipped / 4.5)))

    @staticmethod
    def _chunk_quality_score(chunk: dict[str, object]) -> float:
        signals: list[tuple[str, float]] = []

        if "rerank_score" in chunk:
            try:
                val = float(chunk.get("rerank_score", 0.0))
                signals.append(("rerank", PDFQAPipeline._normalize_rerank_score(val)))
            except Exception:
                pass

        if "hybrid_score" in chunk:
            try:
                signals.append(("hybrid", max(0.0, min(1.0, float(chunk.get("hybrid_score", 0.0))))))
            except Exception:
                pass

        if "semantic_score" in chunk:
            try:
                signals.append(("semantic", max(0.0, min(1.0, float(chunk.get("semantic_score", 0.0))))))
            except Exception:
                pass

        # Distance signal (lower is better) can always contribute as a fallback.
        try:
            distance = float(chunk.get("distance", 1.0))
            signals.append(("distance", max(0.0, min(1.0, 1.0 / (1.0 + max(distance, 0.0))))))
        except Exception:
            pass

        if not signals:
            return 0.0

        # If rerank is present, blend it with other retrieval signals instead of
        # letting one extreme logit collapse confidence to near-zero.
        rerank_vals = [v for k, v in signals if k == "rerank"]
        other_vals = [v for k, v in signals if k != "rerank"]
        if rerank_vals and other_vals:
            rerank_part = sum(rerank_vals) / len(rerank_vals)
            other_part = sum(other_vals) / len(other_vals)
            return max(0.0, min(1.0, (0.45 * rerank_part) + (0.55 * other_part)))

        return max(0.0, min(1.0, sum(v for _, v in signals) / len(signals)))

    def _estimate_confidence(self, chunks: list[dict[str, object]]) -> tuple[str, float]:
        if not chunks:
            return "Low", 0.0

        quality_scores = [self._chunk_quality_score(chunk) for chunk in chunks]
        if not quality_scores:
            return "Low", 0.0

        # Rank-aware weighting (top chunks matter more).
        rank_weights = [0.5, 0.3, 0.2]
        weighted = 0.0
        weight_sum = 0.0
        for idx, score in enumerate(quality_scores[: len(rank_weights)]):
            w = rank_weights[idx]
            weighted += score * w
            weight_sum += w
        avg_quality = (weighted / weight_sum) if weight_sum else (sum(quality_scores) / len(quality_scores))

        source_keys: set[str] = set()
        for chunk in chunks:
            source_name = str(chunk.get("source_name", chunk.get("source", ""))).strip().lower()
            source_type = str(chunk.get("source_type", "")).strip().lower()
            source_keys.add(f"{source_type}:{source_name}")

        # Coverage: more supporting chunks usually means more grounded answer.
        coverage_bonus = 0.08 if len(chunks) >= 3 else (0.04 if len(chunks) == 2 else 0.0)
        # Diversity: slight bonus for corroboration across multiple sources.
        diversity_bonus = 0.03 if len(source_keys) >= 2 else 0.0
        # Consistency: lower spread across top scores implies steadier evidence.
        mean_q = sum(quality_scores) / len(quality_scores)
        variance = sum((x - mean_q) ** 2 for x in quality_scores) / len(quality_scores)
        std_dev = math.sqrt(max(variance, 0.0))
        consistency_bonus = max(0.0, 0.06 - min(std_dev, 0.12))

        confidence_score = max(
            0.0,
            min(1.0, avg_quality + coverage_bonus + diversity_bonus + consistency_bonus),
        )

        if confidence_score >= 0.72:
            level = "High"
        elif confidence_score >= 0.45:
            level = "Medium"
        else:
            level = "Low"

        return level, confidence_score

    def ask(
        self,
        question: str,
        top_k: int = 4,
        generate_answer: bool = True,
        use_reranker: bool = True,
        enable_query_rewrite: bool = False,
        retrieval_k: int = 10,
        metadata_filter: dict[str, object] | None = None,
        use_hybrid_search: bool = True,
        chat_history: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        effective_query = self.query_rewriter.rewrite(clean_question, enabled=enable_query_rewrite)
        rewrote_query = effective_query != clean_question
        first_pass_k = max(top_k, retrieval_k) if use_reranker else top_k

        try:
            sources = self.retriever.retrieve(
                query=effective_query,
                top_k=first_pass_k,
                metadata_filter=metadata_filter,
                use_hybrid_search=use_hybrid_search,
                candidate_k=max(first_pass_k * 3, first_pass_k),
            )
        except Exception as exc:
            raise RuntimeError(f"Retrieval failed: {exc}") from exc

        if use_reranker and sources:
            try:
                sources = self.reranker.rerank(query=effective_query, chunks=sources, top_n=top_k)
            except Exception:
                # Fall back to vector-only retrieval if reranker fails.
                sources = sources[:top_k]

        if not sources:
            return {
                "answer": "I could not find relevant chunks for this question in the indexed PDF.",
                "sources": [],
                "context_sources": [],
                "effective_query": effective_query,
                "original_query": clean_question,
                "rewrote_query": rewrote_query,
                "confidence_level": "Low",
                "confidence_score": 0.0,
            }

        context_sources = self._optimize_context(chunks=sources, max_chunks=min(3, top_k))
        confidence_level, confidence_score = self._estimate_confidence(context_sources)

        if not generate_answer:
            return {
                "answer": "Retrieval-only mode: answer generation skipped.",
                "sources": sources,
                "context_sources": context_sources,
                "effective_query": effective_query,
                "original_query": clean_question,
                "rewrote_query": rewrote_query,
                "confidence_level": confidence_level,
                "confidence_score": confidence_score,
            }

        warning = ""
        answer_mode = "llm"
        try:
            answer = self.llm.answer(
                question=clean_question,
                contexts=context_sources,
                recent_messages=chat_history,
            )
        except Exception as exc:
            # Keep chat usable even when Ollama/model is unavailable.
            answer = self._fallback_answer_from_context(
                question=clean_question,
                context_sources=context_sources,
            )
            warning = f"LLM unavailable, returned context-based fallback answer: {exc}"
            answer_mode = "fallback"
        return {
            "answer": answer,
            "sources": sources,
            "context_sources": context_sources,
            "effective_query": effective_query,
            "original_query": clean_question,
            "rewrote_query": rewrote_query,
            "confidence_level": confidence_level,
            "confidence_score": confidence_score,
            "answer_mode": answer_mode,
            "warning": warning,
        }
