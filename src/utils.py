from __future__ import annotations

import hashlib
import re
from urllib.parse import urlparse


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def make_document_id(source_name: str) -> str:
    base = source_name.rsplit(".", 1)[0].strip().lower()
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base or "document"


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def url_to_source_name(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc or "web"
    path = parsed.path.strip("/") or "home"
    raw = f"{host}/{path}".replace("/", "_")
    raw = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
    return raw[:120]
