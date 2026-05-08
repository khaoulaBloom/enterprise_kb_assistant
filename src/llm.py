from __future__ import annotations

from ollama import ResponseError, chat


class LocalLLM:
    """Wrapper for generating answers from retrieved context using Ollama."""

    def __init__(self, model_name: str = "llama3.1") -> None:
        self.model_name = model_name

    def answer(
        self,
        question: str,
        contexts: list[dict[str, object]],
        recent_messages: list[dict[str, object]] | None = None,
    ) -> str:
        if not contexts:
            return "I could not find relevant context in the PDF to answer that."

        context_blocks: list[str] = []
        for item in contexts:
            source_name = str(item.get("source_name", item.get("source", "unknown_source")))
            source_type = str(item.get("source_type", "unknown"))
            page = item.get("page_number", item.get("page", "?"))
            chunk_index = item.get("chunk_index", "?")
            section_title = str(item.get("section_title", "")).strip()
            url = str(item.get("url", "")).strip()
            text = str(item.get("text", "")).strip()
            citation_header = (
                f"[source={source_name} | type={source_type} | page={page} | chunk={chunk_index}"
            )
            if section_title:
                citation_header += f" | section={section_title}"
            if url:
                citation_header += f" | url={url}"
            citation_header += "]"
            context_blocks.append(f"{citation_header}\n{text}")

        context_text = "\n\n".join(context_blocks)
        history_lines: list[str] = []
        for message in list(recent_messages or [])[-6:]:
            role = str(message.get("role", "")).strip().lower()
            if role not in {"user", "assistant"}:
                continue
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            speaker = "User" if role == "user" else "Assistant"
            history_lines.append(f"{speaker}: {content}")
        history_text = "\n".join(history_lines).strip()

        prompt = (
            "You are a helpful assistant answering questions about a PDF. "
            "Use only the provided context. If the answer is not in the context, say so clearly.\n\n"
            + (
                f"Recent conversation (for follow-up understanding):\n{history_text}\n\n"
                if history_text
                else ""
            )
            + f"Question:\n{question}\n\n"
            + f"Context:\n{context_text}\n\n"
            + "Answer in a concise paragraph, then add a `Citations:` line with source-aware entries. "
            + "Citation format examples:\n"
            + "- handbook.pdf — page 3\n"
            + "- pricing_policy.pdf — page 7\n"
            + "- example.com_article — chunk 2\n"
        )

        try:
            response = chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
            )
        except ResponseError as exc:
            raise RuntimeError(
                f"Ollama returned an error: {exc}. Ensure the model exists "
                f"(example: ollama pull {self.model_name})."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Could not connect to Ollama. Make sure Ollama is running (`ollama serve`) "
                f"and model `{self.model_name}` is available."
            ) from exc

        message = response.get("message", {})
        content = str(message.get("content", "")).strip()
        if not content:
            return "The model returned an empty response. Please try again."
        return content
