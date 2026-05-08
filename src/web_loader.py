from __future__ import annotations

import re
from html import unescape
from urllib.error import URLError
from urllib.request import Request, urlopen

from src.utils import make_document_id, normalize_whitespace, url_to_source_name


WebPageText = dict[str, object]


def load_web_url(url: str, timeout_sec: int = 15) -> list[WebPageText]:
    target = url.strip()
    if not target:
        raise ValueError("URL is empty.")

    if not (target.startswith("http://") or target.startswith("https://")):
        target = "https://" + target

    html = _fetch_html(target, timeout_sec=timeout_sec)
    title, text = _extract_text(html=html, url=target)

    if not text:
        raise ValueError("No readable text extracted from this URL.")

    source_name = url_to_source_name(target)
    doc_id = make_document_id(source_name)

    return [
        {
            "page": 1,
            "page_number": 1,
            "text": text,
            "source": source_name,
            "source_name": source_name,
            "source_type": "url",
            "document_id": doc_id,
            "section_title": title,
            "url": target,
            "page_title": title,
        }
    ]


def _fetch_html(url: str, timeout_sec: int) -> str:
    fetch_errors: list[str] = []

    # Preferred path for richer HTTP handling.
    try:
        import requests

        response = requests.get(
            url,
            timeout=timeout_sec,
            headers={"User-Agent": "enterprise-kb-assistant/phase2"},
        )
        response.raise_for_status()
        return response.text
    except Exception as exc:
        fetch_errors.append(f"requests: {exc}")

    # Fallback path when optional dependencies are missing.
    try:
        request = Request(
            url,
            headers={"User-Agent": "enterprise-kb-assistant/phase2"},
        )
        with urlopen(request, timeout=timeout_sec) as response:
            raw = response.read()
            encoding = response.headers.get_content_charset() or "utf-8"
            return raw.decode(encoding, errors="replace")
    except (URLError, OSError) as exc:
        fetch_errors.append(f"urllib: {exc}")

    raise ValueError("Failed to fetch URL. " + " | ".join(fetch_errors))


def _extract_text(html: str, url: str) -> tuple[str, str]:
    # Preferred extraction if BeautifulSoup is available.
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = normalize_whitespace(soup.title.get_text()) if soup.title and soup.title.get_text() else url
        text = normalize_whitespace(soup.get_text(" "))
        text = re.sub(r"\s+", " ", text).strip()
        return title, text
    except Exception:
        # Dependency-free fallback extractor.
        cleaned = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", html)
        title_match = re.search(r"(?is)<title[^>]*>(.*?)</title>", cleaned)
        title = normalize_whitespace(unescape(re.sub(r"(?is)<[^>]+>", " ", title_match.group(1)))) if title_match else url
        text = normalize_whitespace(unescape(re.sub(r"(?is)<[^>]+>", " ", cleaned)))
        text = re.sub(r"\s+", " ", text).strip()
        return title, text
