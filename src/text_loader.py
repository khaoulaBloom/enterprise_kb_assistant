from __future__ import annotations

from src.utils import make_document_id


TextPage = dict[str, object]


def load_text_source(text: str, source_name: str = "inline_text", source_type: str = "text") -> list[TextPage]:
    clean = text.strip()
    if not clean:
        raise ValueError("Text source is empty.")

    doc_id = make_document_id(source_name)
    return [
        {
            "page": 1,
            "page_number": 1,
            "text": clean,
            "source": source_name,
            "source_name": source_name,
            "source_type": source_type,
            "document_id": doc_id,
            "section_title": None,
        }
    ]
