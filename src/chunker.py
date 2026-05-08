from __future__ import annotations


Chunk = dict[str, object]
PageText = dict[str, object]


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Split page text into overlapping chunks while keeping metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap

    global_chunk_index = 0
    for page_item in pages:
        page_number = int(page_item["page"])
        source_name = str(page_item.get("source_name", page_item.get("source", "uploaded.pdf")))
        source_type = str(page_item.get("source_type", "pdf"))
        document_id = str(page_item.get("document_id", source_name.rsplit(".", 1)[0]))
        section_title = page_item.get("section_title")
        source_url = page_item.get("url")
        page_title = page_item.get("page_title")
        text = str(page_item["text"]).strip()
        if not text:
            continue

        start = 0
        chunk_index_on_page = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "id": f"{source_type}-{document_id}-p{page_number}-c{global_chunk_index}",
                        "text": chunk_text,
                        "source_name": source_name,
                        "source_type": source_type,
                        "page_number": page_number,
                        "chunk_index": global_chunk_index,
                        "chunk_index_on_page": chunk_index_on_page,
                        "section_title": section_title,
                        "document_id": document_id,
                        "url": source_url,
                        "page_title": page_title,
                        # Backward-compatible aliases used by current UI/LLM prompt.
                        "page": page_number,
                        "source": source_name,
                    }
                )
                global_chunk_index += 1
                chunk_index_on_page += 1

            if end == len(text):
                break
            start += step

    if not chunks:
        raise ValueError("No text chunks were produced from this PDF.")

    return chunks
