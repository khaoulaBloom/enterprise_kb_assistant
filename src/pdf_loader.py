from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF


PageText = dict[str, object]


def _extract_from_blocks(page: fitz.Page) -> str:
    blocks = page.get_text("blocks")
    parts: list[str] = []
    for block in blocks:
        if len(block) >= 5 and isinstance(block[4], str):
            text = block[4].strip()
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def _extract_from_words(page: fitz.Page) -> str:
    words = page.get_text("words")
    if not words:
        return ""
    return " ".join(str(w[4]) for w in words if len(w) >= 5 and str(w[4]).strip()).strip()


def _extract_from_dict(page: fitz.Page) -> str:
    data = page.get_text("dict")
    blocks = data.get("blocks", []) if isinstance(data, dict) else []
    parts: list[str] = []
    for block in blocks:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(str(span.get("text", "")) for span in spans).strip()
            if line_text:
                parts.append(line_text)
    return "\n".join(parts).strip()


def _try_ocr(page: fitz.Page) -> str:
    try:
        from PIL import Image
        import pytesseract
    except Exception:
        return ""

    try:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        img_bytes = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_bytes))
        return str(pytesseract.image_to_string(image)).strip()
    except Exception:
        return ""


def _extract_page_text(page: fitz.Page, enable_ocr: bool = True) -> str:
    candidates = [
        page.get_text("text").strip(),
        _extract_from_blocks(page),
        _extract_from_words(page),
        _extract_from_dict(page),
    ]

    for value in candidates:
        if value:
            return value

    if enable_ocr:
        return _try_ocr(page)

    return ""


def _extract_with_pypdf(pdf_path: Path) -> list[PageText]:
    """Fallback extractor for PDFs where PyMuPDF returns no usable text."""
    try:
        from pypdf import PdfReader
    except Exception:
        return []

    pages: list[PageText] = []
    try:
        reader = PdfReader(str(pdf_path))
        for index, page in enumerate(reader.pages, start=1):
            text = str(page.extract_text() or "").strip()
            if not text:
                continue
            pages.append(
                {
                    "page": index,
                    "page_number": index,
                    "text": text,
                    "source": pdf_path.name,
                    "source_name": pdf_path.name,
                    "source_type": "pdf",
                    "document_id": pdf_path.stem,
                    "section_title": None,
                }
            )
    except Exception:
        return []

    return pages


def extract_pdf_pages(pdf_path: str | Path) -> list[PageText]:
    """Extract text from a PDF page by page.

    Returns:
        A list of dictionaries with page-level metadata:
        - page: int (1-based page number)
        - text: str (extracted text)
        - source: str (filename)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[PageText] = []
    total_pages = 0

    try:
        with fitz.open(pdf_path) as doc:
            total_pages = int(getattr(doc, "page_count", 0) or 0)
            if getattr(doc, "is_encrypted", False):
                # Attempt blank-password auth to handle lightly protected files.
                try:
                    doc.authenticate("")
                except Exception:
                    pass

            for index, page in enumerate(doc, start=1):
                text = _extract_page_text(page, enable_ocr=True).strip()
                if not text:
                    continue

                pages.append(
                    {
                        "page": index,
                        "page_number": index,
                        "text": text,
                        "source": pdf_path.name,
                        "source_name": pdf_path.name,
                        "source_type": "pdf",
                        "document_id": pdf_path.stem,
                        "section_title": None,
                    }
                )
    except Exception as exc:
        # Keep a soft fallback path below.
        pages = []

    if not pages:
        pages = _extract_with_pypdf(pdf_path)

    if pages:
        return pages

    # Final graceful fallback: ingest a notice chunk instead of failing upload.
    # This keeps the app stable for scanned/image-only PDFs until OCR is available.
    notice = (
        "No extractable text was found in this PDF. "
        "The file may be image-only (scanned), encrypted, or use an unsupported text encoding. "
        "To extract scanned content, install OCR support (Tesseract + pytesseract)."
    )
    pages.append(
        {
            "page": 1,
            "page_number": 1,
            "text": notice,
            "source": pdf_path.name,
            "source_name": pdf_path.name,
            "source_type": "pdf",
            "document_id": pdf_path.stem,
            "section_title": "Extraction Notice",
            "total_pages": max(total_pages, 1),
            "is_extraction_notice": True,
        }
    )

    return pages
