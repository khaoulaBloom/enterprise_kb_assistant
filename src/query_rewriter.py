from __future__ import annotations

import re

from ollama import ResponseError, chat


def _clean_query_text(text: str) -> str:
    cleaned = text.strip().strip('"').strip("'")
    cleaned = re.sub(r"^\s*rewritten question\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _looks_vague(query: str) -> bool:
    tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
    if len(tokens) <= 5:
        return True

    vague_markers = {
        "what", "about", "details", "info", "information", "thing", "things",
        "explain", "summary", "summarize", "benefits", "pricing", "policy",
        "remote", "work", "help", "tell", "more",
    }
    overlap = sum(1 for token in tokens if token in vague_markers)
    return overlap >= max(2, len(tokens) // 2)


def rewrite_query(query: str, model_name: str = "llama3.1", enabled: bool = True) -> str:
    """Rewrite a user query to improve semantic retrieval quality."""
    clean_query = _clean_query_text(query)
    if not enabled or not clean_query:
        return clean_query

    prompt = (
        "Rewrite the following user question to make it better for document retrieval.\n"
        "Rules:\n"
        "1) Keep intent exactly the same.\n"
        "2) Make it specific and retrieval-friendly.\n"
        "3) Keep it one sentence.\n"
        "4) Return only the rewritten question.\n\n"
        f"Question: {clean_query}\n"
        "Rewritten question:"
    )

    try:
        response = chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
    except ResponseError:
        return clean_query
    except Exception:
        return clean_query

    message = response.get("message", {})
    rewritten = _clean_query_text(str(message.get("content", "")))
    if not rewritten:
        return clean_query

    # Guardrail: if the model output is too different or malformed, keep the original.
    if len(rewritten) < 8:
        return clean_query
    return rewritten


class QueryRewriter:
    """Optionally rewrite vague user queries into retrieval-friendly form."""

    def __init__(self, model_name: str = "llama3.1") -> None:
        self.model_name = model_name

    def rewrite(self, query: str, enabled: bool = False) -> str:
        clean_query = _clean_query_text(query)
        if not enabled or not clean_query:
            return clean_query

        # Skip rewrite for already specific/long questions to avoid semantic drift.
        if not _looks_vague(clean_query) and len(clean_query.split()) >= 7:
            return clean_query

        return rewrite_query(clean_query, model_name=self.model_name, enabled=True)
