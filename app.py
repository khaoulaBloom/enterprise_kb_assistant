from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import base64
from collections import Counter
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path
import time
from urllib.parse import quote_plus

import streamlit as st

from src.pipeline import PDFQAPipeline
from src.utils import make_document_id, url_to_source_name


st.set_page_config(page_title="Enterprise Knowledge Base Assistant", page_icon="📄", layout="wide")

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
GLOBAL_UPLOAD_DIR = DATA_DIR / "uploads"
GLOBAL_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
USER_DATA_ROOT = DATA_DIR / "user_data"
USER_DATA_ROOT.mkdir(parents=True, exist_ok=True)
CHROMA_ROOT_DIR = APP_DIR / "chroma_db_users"
CHROMA_ROOT_DIR.mkdir(parents=True, exist_ok=True)
USERS_DB_PATH = GLOBAL_UPLOAD_DIR / "users.json"
START_EMPTY_EACH_RUN = False
AUTH_SESSION_PARAM = "auth_session"
AUTH_DEFAULT_TTL_SECONDS = 60 * 60 * 12
AUTH_REMEMBER_TTL_SECONDS = 60 * 60 * 24 * 30


def _query_param_scalar(name: str, default: str = "") -> str:
    raw_value = st.query_params.get(name, default)
    if isinstance(raw_value, list):
        if not raw_value:
            return str(default)
        return str(raw_value[0])
    return str(raw_value)


def _b64url_encode(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    padding = "=" * ((4 - (len(raw) % 4)) % 4)
    decoded = base64.urlsafe_b64decode((raw + padding).encode("ascii"))
    return decoded.decode("utf-8")


def _auth_secret_key() -> bytes:
    env_secret = str(os.getenv("APP_AUTH_SECRET", "")).strip()
    if env_secret:
        return env_secret.encode("utf-8")
    fallback = f"{APP_DIR.resolve()}|enterprise_kb_auth"
    return hashlib.sha256(fallback.encode("utf-8")).digest()


def _session_user_email() -> str:
    return str(st.session_state.get("auth_user_email", "") or "").strip().lower()


def _user_scope_key(email: str | None = None) -> str:
    raw = str(email if email is not None else _session_user_email()).strip().lower()
    if not raw:
        return "__guest__"
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug or "__guest__"


def _current_user_root_dir() -> Path:
    root = USER_DATA_ROOT / _user_scope_key()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _current_upload_dir() -> Path:
    path = _current_user_root_dir() / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _current_chroma_dir() -> Path:
    path = CHROMA_ROOT_DIR / _user_scope_key()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _current_registry_path() -> Path:
    return _current_user_root_dir() / "index_registry.json"


def _current_analytics_log_path() -> Path:
    return _current_user_root_dir() / "analytics_logs.json"


def _current_chat_history_path() -> Path:
    return _current_user_root_dir() / "chat_history.json"


def init_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = PDFQAPipeline(persist_dir=str(_current_chroma_dir()))
    if "active_user_scope" not in st.session_state:
        st.session_state.active_user_scope = _user_scope_key()

    if "uploaded_file_name" not in st.session_state:
        st.session_state.uploaded_file_name = ""
    if "uploaded_file_hash" not in st.session_state:
        st.session_state.uploaded_file_hash = ""
    if "uploaded_file_size" not in st.session_state:
        st.session_state.uploaded_file_size = -1
    if "uploaded_document_id" not in st.session_state:
        st.session_state.uploaded_document_id = ""
    if "is_ingested" not in st.session_state:
        st.session_state.is_ingested = False
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "total_sources" not in st.session_state:
        st.session_state.total_sources = 0
    if "indexed_sources" not in st.session_state:
        st.session_state.indexed_sources = []
    if "ingested_pdf_hashes" not in st.session_state:
        st.session_state.ingested_pdf_hashes = set()
    if "ingested_urls" not in st.session_state:
        st.session_state.ingested_urls = set()
    if "ingested_text_hashes" not in st.session_state:
        st.session_state.ingested_text_hashes = set()
    if "registry_loaded" not in st.session_state:
        st.session_state.registry_loaded = False
    if "index_initialized" not in st.session_state:
        st.session_state.index_initialized = False

    if "query_count" not in st.session_state:
        st.session_state.query_count = 0
    if "question_input" not in st.session_state:
        st.session_state.question_input = ""
    if "rerank_enabled" not in st.session_state:
        st.session_state.rerank_enabled = True
    if "rewrite_enabled" not in st.session_state:
        st.session_state.rewrite_enabled = True
    if "hybrid_enabled" not in st.session_state:
        st.session_state.hybrid_enabled = True
    if "search_mode" not in st.session_state:
        st.session_state.search_mode = "smart"
    if "selected_source_key" not in st.session_state:
        st.session_state.selected_source_key = "ALL"
    if "suggested_questions" not in st.session_state:
        st.session_state.suggested_questions = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    if "pending_auto_ask" not in st.session_state:
        st.session_state.pending_auto_ask = False

    if "latest_answer" not in st.session_state:
        st.session_state.latest_answer = ""
    if "latest_sources" not in st.session_state:
        st.session_state.latest_sources = []
    if "latest_confidence_level" not in st.session_state:
        st.session_state.latest_confidence_level = ""
    if "latest_confidence_score" not in st.session_state:
        st.session_state.latest_confidence_score = 0.0
    if "confidence_history" not in st.session_state:
        st.session_state.confidence_history = []
    if "latest_original_query" not in st.session_state:
        st.session_state.latest_original_query = ""
    if "latest_effective_query" not in st.session_state:
        st.session_state.latest_effective_query = ""
    if "latest_rewrote_query" not in st.session_state:
        st.session_state.latest_rewrote_query = False
    if "dashboard_answer_visible" not in st.session_state:
        st.session_state.dashboard_answer_visible = False

    if "upload_notice" not in st.session_state:
        st.session_state.upload_notice = ""
    if "upload_error" not in st.session_state:
        st.session_state.upload_error = ""
    if "upload_page_url_queue" not in st.session_state:
        st.session_state.upload_page_url_queue = []
    if "upload_page_last_failed" not in st.session_state:
        st.session_state.upload_page_last_failed = 0
    if "upload_page_last_indexed" not in st.session_state:
        st.session_state.upload_page_last_indexed = 0
    if "upload_page_last_skipped" not in st.session_state:
        st.session_state.upload_page_last_skipped = 0
    if "upload_page_last_results" not in st.session_state:
        st.session_state.upload_page_last_results = []
    if "upload_widget_nonce" not in st.session_state:
        st.session_state.upload_widget_nonce = 0
    if "upload_chunk_size" not in st.session_state:
        st.session_state.upload_chunk_size = "1000 characters"
    if "upload_chunk_overlap" not in st.session_state:
        st.session_state.upload_chunk_overlap = "200 characters"
    if "upload_doc_type" not in st.session_state:
        st.session_state.upload_doc_type = "Auto Detect"
    if "upload_ocr_enabled" not in st.session_state:
        st.session_state.upload_ocr_enabled = False
    if "analytics_range" not in st.session_state:
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(days=30)
        st.session_state.analytics_range = (start_dt, end_dt)
    if "analytics_source_filter" not in st.session_state:
        st.session_state.analytics_source_filter = "All Sources"
    if "analytics_granularity" not in st.session_state:
        st.session_state.analytics_granularity = "Daily"
    if "analytics_rt_granularity" not in st.session_state:
        st.session_state.analytics_rt_granularity = "Daily"
    if "analytics_logs" not in st.session_state:
        st.session_state.analytics_logs = []
    if "logs" not in st.session_state:
        st.session_state.logs = []
    if "analytics_logs_loaded" not in st.session_state:
        st.session_state.analytics_logs_loaded = False
    if "analytics_last_cleanup_ts" not in st.session_state:
        st.session_state.analytics_last_cleanup_ts = 0.0
    if "settings_app_language" not in st.session_state:
        st.session_state.settings_app_language = "English"
    if "settings_save_chat_history" not in st.session_state:
        st.session_state.settings_save_chat_history = True
    if "settings_auto_sync_sources" not in st.session_state:
        st.session_state.settings_auto_sync_sources = True
    if "settings_dark_mode" not in st.session_state:
        st.session_state.settings_dark_mode = False
    if "settings_notice" not in st.session_state:
        st.session_state.settings_notice = ""
    if "ask_error" not in st.session_state:
        st.session_state.ask_error = ""
    if "url_input" not in st.session_state:
        st.session_state.url_input = ""
    if "activity_items" not in st.session_state:
        st.session_state.activity_items = []
    if "recent_chats" not in st.session_state:
        st.session_state.recent_chats = []
    if "source_usage" not in st.session_state:
        st.session_state.source_usage = {}
    if "active_page" not in st.session_state:
        st.session_state.active_page = "dashboard"
    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "signup"
    if "auth_authenticated" not in st.session_state:
        st.session_state.auth_authenticated = False
    if "auth_user_email" not in st.session_state:
        st.session_state.auth_user_email = ""
    if "auth_user_name" not in st.session_state:
        st.session_state.auth_user_name = ""
    if "auth_session_token" not in st.session_state:
        st.session_state.auth_session_token = ""
    if "auth_error" not in st.session_state:
        st.session_state.auth_error = ""
    if "auth_notice" not in st.session_state:
        st.session_state.auth_notice = ""
    if "pending_chat_id" not in st.session_state:
        st.session_state.pending_chat_id = ""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = []
    if "current_chat_id" not in st.session_state:
        st.session_state.current_chat_id = None
    if "chat_history_loaded" not in st.session_state:
        st.session_state.chat_history_loaded = False
    if "chat_question_input" not in st.session_state:
        st.session_state.chat_question_input = ""
    if "pending_chat_question_clear" not in st.session_state:
        st.session_state.pending_chat_question_clear = False
    if "sources_focus_key" not in st.session_state:
        st.session_state.sources_focus_key = ""
    if "sources_rename_key" not in st.session_state:
        st.session_state.sources_rename_key = ""
    if "sources_rename_input" not in st.session_state:
        st.session_state.sources_rename_input = ""
    if "sources_delete_key" not in st.session_state:
        st.session_state.sources_delete_key = ""
    if "sources_action_notice" not in st.session_state:
        st.session_state.sources_action_notice = ""
    if "sources_action_error" not in st.session_state:
        st.session_state.sources_action_error = ""

    if (
        isinstance(st.session_state.upload_error, str)
        and "URL ingestion dependencies are missing" in st.session_state.upload_error
    ):
        st.session_state.upload_error = ""

    auth_ready = bool(st.session_state.get("auth_authenticated", False)) and bool(_session_user_email())

    if (not START_EMPTY_EACH_RUN) and auth_ready and (not st.session_state.registry_loaded):
        persisted = load_index_registry()
        st.session_state.ingested_pdf_hashes = set(st.session_state.ingested_pdf_hashes).union(
            set(persisted.get("pdf_hashes", []))
        )
        st.session_state.ingested_urls = set(st.session_state.ingested_urls).union(
            set(persisted.get("urls", []))
        )
        st.session_state.ingested_text_hashes = set(st.session_state.ingested_text_hashes).union(
            set(persisted.get("text_hashes", []))
        )
        st.session_state.registry_loaded = True

    if (not START_EMPTY_EACH_RUN) and auth_ready and (not st.session_state.analytics_logs_loaded):
        st.session_state.analytics_logs = load_analytics_logs()
        st.session_state.logs = list(st.session_state.analytics_logs)
        _clean_analytics_logs()
        st.session_state.analytics_logs_loaded = True

    if (not START_EMPTY_EACH_RUN) and auth_ready and (not st.session_state.chat_history_loaded):
        persisted = load_chat_history()
        sessions = list(persisted.get("sessions", [])) if isinstance(persisted, dict) else []
        if sessions:
            st.session_state.chat_sessions = sessions

        loaded_chat_id = ""
        if isinstance(persisted, dict):
            loaded_chat_id = str(persisted.get("current_chat_id", "")).strip()
        if loaded_chat_id:
            st.session_state.current_chat_id = loaded_chat_id

        current_id = str(st.session_state.current_chat_id or "").strip()
        if current_id and st.session_state.chat_sessions:
            for session in st.session_state.chat_sessions:
                if str(session.get("id", "")) == current_id:
                    st.session_state.messages = list(session.get("messages", []))
                    break

        if (not st.session_state.messages) and st.session_state.chat_sessions:
            ordered = sorted(
                list(st.session_state.chat_sessions),
                key=lambda s: str(s.get("updated_at", "")),
                reverse=True,
            )
            latest_nonempty = next((s for s in ordered if list(s.get("messages", []))), None)
            if latest_nonempty is not None:
                st.session_state.current_chat_id = str(latest_nonempty.get("id", "")).strip() or st.session_state.current_chat_id
                st.session_state.messages = list(latest_nonempty.get("messages", []))

        # Re-clean analytics after chat sessions are restored.
        _clean_analytics_logs()
        st.session_state.chat_history_loaded = True


def hash_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _decode_text_bytes(raw: bytes) -> str:
    """Decode text uploads with a few safe fallbacks."""
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "latin-1"):
        try:
            text = raw.decode(encoding)
        except Exception:
            continue
        if text and text.strip():
            return text
    raise ValueError("Could not decode text file. Please upload a UTF-8 or UTF-16 .txt file.")


def _source_exists_in_session(
    *,
    source_type: str,
    document_id: str = "",
    source_url: str = "",
) -> bool:
    stype = source_type.strip().lower()
    did = document_id.strip().lower()
    url = source_url.strip().lower()
    for src in st.session_state.indexed_sources:
        src_type = str(src.get("source_type", "")).strip().lower()
        if src_type != stype:
            continue
        if stype == "url":
            if str(src.get("url", "")).strip().lower() == url and url:
                return True
            continue
        if str(src.get("document_id", "")).strip().lower() == did and did:
            return True
    return False


def load_index_registry() -> dict[str, list[str]]:
    registry_path = _current_registry_path()
    if not registry_path.exists():
        return {"pdf_hashes": [], "urls": [], "text_hashes": []}
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception:
        return {"pdf_hashes": [], "urls": [], "text_hashes": []}

    pdf_hashes = payload.get("pdf_hashes", []) if isinstance(payload, dict) else []
    urls = payload.get("urls", []) if isinstance(payload, dict) else []
    text_hashes = payload.get("text_hashes", []) if isinstance(payload, dict) else []
    return {
        "pdf_hashes": [str(x) for x in pdf_hashes if str(x).strip()],
        "urls": [str(x) for x in urls if str(x).strip()],
        "text_hashes": [str(x) for x in text_hashes if str(x).strip()],
    }


def save_index_registry() -> None:
    payload = {
        "pdf_hashes": sorted(str(x) for x in set(st.session_state.ingested_pdf_hashes) if str(x).strip()),
        "urls": sorted(str(x) for x in set(st.session_state.ingested_urls) if str(x).strip()),
        "text_hashes": sorted(
            str(x) for x in set(st.session_state.ingested_text_hashes) if str(x).strip()
        ),
    }
    _current_registry_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_analytics_logs() -> list[dict[str, object]]:
    analytics_path = _current_analytics_log_path()
    if not analytics_path.exists():
        return []
    try:
        payload = json.loads(analytics_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    logs: list[dict[str, object]] = []
    for item in payload:
        if isinstance(item, dict):
            logs.append(dict(item))
    return logs


def save_analytics_logs() -> None:
    logs = list(st.session_state.analytics_logs)
    _current_analytics_log_path().write_text(json.dumps(logs, indent=2), encoding="utf-8")


def _normalize_chat_message(item: object) -> dict[str, object] | None:
    if not isinstance(item, dict):
        return None
    role = str(item.get("role", "")).strip().lower()
    if role not in {"user", "assistant"}:
        return None

    msg: dict[str, object] = {
        "role": role,
        "content": str(item.get("content", "")).strip(),
        "timestamp": str(item.get("timestamp", "")).strip(),
        "created_at": str(item.get("created_at", "")).strip(),
    }
    if role == "assistant":
        raw_sources = item.get("sources", [])
        if isinstance(raw_sources, list):
            msg["sources"] = [dict(src) for src in raw_sources if isinstance(src, dict)]
        else:
            msg["sources"] = []

    # Preserve optional chat fields used by the UI.
    for key in (
        "status",
        "feedback",
        "confidence_level",
        "confidence_score",
        "original_query",
        "effective_query",
        "rewrote_query",
    ):
        if key in item:
            msg[key] = item.get(key)
    return msg


def load_chat_history() -> dict[str, object]:
    chat_path = _current_chat_history_path()
    if not chat_path.exists():
        return {"sessions": [], "current_chat_id": ""}
    try:
        payload = json.loads(chat_path.read_text(encoding="utf-8"))
    except Exception:
        return {"sessions": [], "current_chat_id": ""}

    raw_sessions: list[object]
    current_chat_id = ""
    if isinstance(payload, dict):
        raw_sessions = list(payload.get("sessions", []))
        current_chat_id = str(payload.get("current_chat_id", "")).strip()
    elif isinstance(payload, list):
        raw_sessions = payload
    else:
        return {"sessions": [], "current_chat_id": ""}

    sessions: list[dict[str, object]] = []
    for item in raw_sessions:
        if not isinstance(item, dict):
            continue
        session_id = str(item.get("id", "")).strip()
        if not session_id:
            continue

        raw_messages = item.get("messages", [])
        messages: list[dict[str, object]] = []
        if isinstance(raw_messages, list):
            for msg in raw_messages:
                normalized = _normalize_chat_message(msg)
                if normalized is not None:
                    messages.append(normalized)

        created_at = str(item.get("created_at", "")).strip()
        updated_at = str(item.get("updated_at", "")).strip() or created_at
        sessions.append(
            {
                "id": session_id,
                "title": str(item.get("title", "New Chat")).strip() or "New Chat",
                "created_at": created_at,
                "updated_at": updated_at,
                "messages": messages,
            }
        )

    selected_session = None
    if current_chat_id:
        selected_session = next((s for s in sessions if str(s.get("id", "")) == current_chat_id), None)
    if selected_session is None:
        current_chat_id = ""

    if sessions:
        ordered = sorted(sessions, key=lambda s: str(s.get("updated_at", "")), reverse=True)
        nonempty = next((s for s in ordered if list(s.get("messages", []))), None)
        # If the saved current chat is empty, prefer latest non-empty chat for startup restore.
        if (not current_chat_id) or (selected_session is not None and not list(selected_session.get("messages", []))):
            current_chat_id = str((nonempty or ordered[0]).get("id", "")).strip()

    return {"sessions": sessions[-300:], "current_chat_id": current_chat_id}


def save_chat_history(force: bool = False) -> None:
    if (not force) and (not bool(st.session_state.get("settings_save_chat_history", True))):
        return
    sessions = list(st.session_state.get("chat_sessions", []))
    payload = {
        "sessions": sessions[-300:],
        "current_chat_id": str(st.session_state.get("current_chat_id") or "").strip(),
    }
    try:
        _current_chat_history_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_users_db() -> dict[str, dict[str, object]]:
    if not USERS_DB_PATH.exists():
        return {}
    try:
        payload = json.loads(USERS_DB_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}

    users: dict[str, dict[str, object]] = {}
    for email, item in payload.items():
        if not isinstance(item, dict):
            continue
        clean_email = str(email).strip().lower()
        if not clean_email:
            continue
        login_count_raw = item.get("login_count", 0)
        failed_attempts_raw = item.get("failed_attempts", 0)
        try:
            login_count = max(0, int(login_count_raw))
        except Exception:
            login_count = 0
        try:
            failed_attempts = max(0, int(failed_attempts_raw))
        except Exception:
            failed_attempts = 0
        users[clean_email] = {
            "user_id": str(item.get("user_id", "")).strip() or f"user_{clean_email}",
            "name": " ".join(str(item.get("name", "")).split()).strip(),
            "salt": str(item.get("salt", "")).strip(),
            "password_hash": str(item.get("password_hash", "")).strip(),
            "created_at": str(item.get("created_at", "")).strip(),
            "updated_at": str(item.get("updated_at", "")).strip(),
            "last_login_at": str(item.get("last_login_at", "")).strip(),
            "last_failed_login_at": str(item.get("last_failed_login_at", "")).strip(),
            "locked_until": str(item.get("locked_until", "")).strip(),
            "failed_attempts": failed_attempts,
            "login_count": login_count,
            "status": str(item.get("status", "active")).strip().lower() or "active",
        }
    return users


def save_users_db(users: dict[str, dict[str, object]]) -> None:
    tmp_path = USERS_DB_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(users, indent=2), encoding="utf-8")
    tmp_path.replace(USERS_DB_PATH)


def _normalize_email(value: str) -> str:
    return str(value or "").strip().lower()


def _is_valid_email(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", str(value or "").strip()))


def _build_auth_session_token(email: str, display_name: str, ttl_seconds: int) -> str:
    normalized_email = _normalize_email(email)
    clean_name = " ".join(str(display_name or "").split()).strip() or "User"
    exp_ts = int(time.time()) + max(60, int(ttl_seconds))
    email_part = _b64url_encode(normalized_email)
    name_part = _b64url_encode(clean_name)
    payload = f"v1|{exp_ts}|{email_part}|{name_part}"
    signature = hmac.new(_auth_secret_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}|{signature}"


def _parse_auth_session_token(token: str) -> tuple[bool, str, str]:
    raw = str(token or "").strip()
    if not raw:
        return False, "", ""
    parts = raw.split("|")
    if len(parts) != 5:
        return False, "", ""
    version, exp_part, email_part, name_part, signature = parts
    if version != "v1":
        return False, "", ""
    payload = f"{version}|{exp_part}|{email_part}|{name_part}"
    expected_signature = hmac.new(_auth_secret_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        return False, "", ""
    try:
        exp_ts = int(exp_part)
    except Exception:
        return False, "", ""
    if exp_ts <= int(time.time()):
        return False, "", ""
    try:
        email = _normalize_email(_b64url_decode(email_part))
        name = " ".join(_b64url_decode(name_part).split()).strip() or "User"
    except Exception:
        return False, "", ""
    if not _is_valid_email(email):
        return False, "", ""
    return True, email, name


def _query_auth_session_token() -> str:
    return _query_param_scalar(AUTH_SESSION_PARAM, "").strip()


def _set_auth_session_token(token: str) -> None:
    clean = str(token or "").strip()
    st.session_state.auth_session_token = clean
    if not clean:
        return
    try:
        st.query_params[AUTH_SESSION_PARAM] = clean
    except Exception:
        pass


def _restore_auth_from_query_token() -> None:
    if bool(st.session_state.get("auth_authenticated", False)) and bool(_session_user_email()):
        existing = str(st.session_state.get("auth_session_token", "")).strip() or _query_auth_session_token()
        if existing:
            valid_existing, _, _ = _parse_auth_session_token(existing)
            if valid_existing:
                st.session_state.auth_session_token = existing
                return

        auto_token = _build_auth_session_token(
            _session_user_email(),
            str(st.session_state.get("auth_user_name", "")).strip() or "User",
            AUTH_DEFAULT_TTL_SECONDS,
        )
        _set_auth_session_token(auto_token)
        return

    token = _query_auth_session_token()
    if not token:
        return
    is_valid, email, token_name = _parse_auth_session_token(token)
    if not is_valid:
        try:
            del st.query_params[AUTH_SESSION_PARAM]
        except Exception:
            pass
        st.session_state.auth_session_token = ""
        return

    users = load_users_db()
    account = users.get(email)
    if account is None:
        return
    if str(account.get("status", "active")).strip().lower() != "active":
        return

    st.session_state.auth_authenticated = True
    st.session_state.auth_user_email = email
    st.session_state.auth_user_name = str(account.get("name", "")).strip() or token_name or "User"
    st.session_state.auth_mode = "signin"
    st.session_state.auth_session_token = token


def app_href(page: str | None = None, **params: object) -> str:
    pairs: list[tuple[str, str]] = []
    if page:
        pairs.append(("page", str(page).strip().lower()))

    for key, value in params.items():
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        pairs.append((str(key).strip(), text))

    token = str(st.session_state.get("auth_session_token", "")).strip() or _query_auth_session_token()
    if token:
        pairs.append((AUTH_SESSION_PARAM, token))

    if not pairs:
        return "?"
    return "?" + "&".join(f"{quote_plus(k)}={quote_plus(v)}" for k, v in pairs)


def _resolve_user_display_name() -> str:
    fallback = "User"
    session_name = " ".join(str(st.session_state.get("auth_user_name", "")).split()).strip()
    email = _session_user_email()
    if not email:
        return session_name or fallback

    users = load_users_db()
    account = users.get(email) if isinstance(users, dict) else None
    account_name = ""
    if isinstance(account, dict):
        account_name = " ".join(str(account.get("name", "")).split()).strip()

    final_name = account_name or session_name or fallback
    if final_name != session_name:
        st.session_state.auth_user_name = final_name
    return final_name


def _logout_current_user() -> None:
    st.session_state.auth_authenticated = False
    st.session_state.auth_user_email = ""
    st.session_state.auth_user_name = ""
    st.session_state.auth_session_token = ""
    st.session_state.active_user_scope = "__guest__"
    st.session_state.active_page = "dashboard"

    # Clear user-scoped runtime state to avoid any cross-user leakage.
    st.session_state.messages = []
    st.session_state.chat_sessions = []
    st.session_state.current_chat_id = None
    st.session_state.chat_history_loaded = False
    st.session_state.indexed_sources = []
    st.session_state.total_sources = 0
    st.session_state.chunk_count = 0
    st.session_state.is_ingested = False
    st.session_state.registry_loaded = False
    st.session_state.ingested_pdf_hashes = set()
    st.session_state.ingested_urls = set()
    st.session_state.ingested_text_hashes = set()
    st.session_state.analytics_logs = []
    st.session_state.logs = []
    st.session_state.analytics_logs_loaded = False
    st.session_state.recent_chats = []
    st.session_state.source_usage = {}
    st.session_state.latest_answer = ""
    st.session_state.latest_sources = []
    st.session_state.latest_confidence_level = ""
    st.session_state.latest_confidence_score = 0.0
    st.session_state.latest_original_query = ""
    st.session_state.latest_effective_query = ""
    st.session_state.latest_rewrote_query = False
    st.session_state.dashboard_answer_visible = False
    st.session_state.auth_mode = "signin"
    st.session_state.auth_notice = "Signed out successfully."

    try:
        st.query_params.clear()
        st.query_params["auth"] = "signin"
    except Exception:
        pass


def render_user_menu(menu_key: str) -> None:
    display_name_full = _resolve_user_display_name()
    tokens = [part for part in display_name_full.split() if part.strip()]
    preferred = tokens[-1] if tokens else display_name_full
    display_name_short = preferred if len(preferred) <= 16 else (preferred[:15].rstrip() + "…")
    trigger_label = f"Hello, {display_name_short}"

    with st.container(key=f"user_menu_wrap_{menu_key}"):
        with st.popover(trigger_label, use_container_width=False):
            if st.button("Log out", key=f"user_logout_{menu_key}", use_container_width=True):
                _logout_current_user()
                st.rerun()


def render_theme_toggle(toggle_key: str) -> None:
    is_dark = bool(st.session_state.get("settings_dark_mode", False))
    label = "☀" if is_dark else "☾"
    help_text = "Switch to light mode" if is_dark else "Switch to dark mode"
    with st.container(key=f"theme_toggle_wrap_{toggle_key}"):
        if st.button(label, key=f"theme_toggle_btn_{toggle_key}", help=help_text, use_container_width=True):
            st.session_state.settings_dark_mode = not is_dark
            st.rerun()


def _hash_password(password: str, salt_hex: str) -> str:
    raw = hashlib.pbkdf2_hmac(
        "sha256",
        str(password).encode("utf-8"),
        bytes.fromhex(salt_hex),
        120000,
    )
    return raw.hex()


def _password_rule_flags(password: str) -> tuple[bool, bool, bool]:
    pw = str(password or "")
    long_enough = len(pw) >= 8
    has_upper_and_lower = bool(re.search(r"[A-Z]", pw)) and bool(re.search(r"[a-z]", pw))
    has_number_or_special = bool(re.search(r"\d", pw)) or bool(re.search(r"[^A-Za-z0-9]", pw))
    return long_enough, has_upper_and_lower, has_number_or_special


def _is_iso_in_future(value: str) -> bool:
    raw = str(value or "").strip()
    if not raw:
        return False
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return False
    now_dt = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
    return dt > now_dt


def create_user_account(full_name: str, email: str, password: str, confirm_password: str) -> tuple[bool, str]:
    name = " ".join(str(full_name or "").split()).strip()
    normalized_email = _normalize_email(email)
    pw = str(password or "")
    confirm = str(confirm_password or "")

    if not name:
        return False, "Please enter your full name."
    if len(name) < 2:
        return False, "Full name must be at least 2 characters."
    if len(name) > 80:
        return False, "Full name is too long."
    if not _is_valid_email(normalized_email):
        return False, "Please enter a valid email address."
    if pw != confirm:
        return False, "Password and confirm password do not match."
    if len(pw) > 256:
        return False, "Password is too long."
    pass_flags = _password_rule_flags(pw)
    if not all(pass_flags):
        return False, "Password must be at least 8 characters and include upper/lowercase plus number or special character."

    users = load_users_db()
    if normalized_email in users:
        return False, "An account already exists for this email. Please sign in."

    salt_hex = secrets.token_hex(16)
    created_ts = now_iso()
    users[normalized_email] = {
        "user_id": f"user_{secrets.token_hex(8)}",
        "name": name,
        "salt": salt_hex,
        "password_hash": _hash_password(pw, salt_hex),
        "created_at": created_ts,
        "updated_at": created_ts,
        "last_login_at": "",
        "last_failed_login_at": "",
        "locked_until": "",
        "failed_attempts": 0,
        "login_count": 0,
        "status": "active",
    }
    save_users_db(users)
    return True, "Account created successfully. Please sign in."


def authenticate_user_account(email: str, password: str) -> tuple[bool, str, str]:
    normalized_email = _normalize_email(email)
    pw = str(password or "")
    if (not _is_valid_email(normalized_email)) or (not pw):
        return False, "", "Invalid email or password."

    users = load_users_db()
    account = users.get(normalized_email)
    if account is None:
        return False, "", "Invalid email or password."

    if str(account.get("status", "active")).strip().lower() != "active":
        return False, "", "This account is inactive. Please contact support."
    if _is_iso_in_future(str(account.get("locked_until", "")).strip()):
        return False, "", "Too many failed attempts. Please wait a few minutes and try again."

    salt_hex = str(account.get("salt", "")).strip()
    expected_hash = str(account.get("password_hash", "")).strip()
    if not salt_hex or not expected_hash:
        return False, "", "This account is corrupted. Please create it again."

    try:
        actual_hash = _hash_password(pw, salt_hex)
    except Exception:
        return False, "", "Could not verify password."

    if not hmac.compare_digest(actual_hash, expected_hash):
        failed_attempts = max(0, int(account.get("failed_attempts", 0))) + 1
        account["failed_attempts"] = failed_attempts
        account["last_failed_login_at"] = now_iso()
        account["updated_at"] = now_iso()
        if failed_attempts >= 5:
            account["locked_until"] = (datetime.now() + timedelta(minutes=15)).isoformat(timespec="seconds")
            account["failed_attempts"] = 0
        users[normalized_email] = account
        save_users_db(users)
        return False, "", "Invalid email or password."

    account["failed_attempts"] = 0
    account["locked_until"] = ""
    account["last_login_at"] = now_iso()
    account["updated_at"] = now_iso()
    account["login_count"] = max(0, int(account.get("login_count", 0))) + 1
    users[normalized_email] = account
    save_users_db(users)
    return True, str(account.get("name", "")).strip() or "User", ""


def _analytics_turn_id(created_at: str, question: str, answer: str) -> str:
    raw = f"{created_at.strip()}::{question.strip()}::{answer.strip()}"
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()


def append_analytics_log(
    *,
    question: str,
    answer: str,
    response_time_s: float,
    sources: list[dict[str, object]],
    status: str,
) -> None:
    created_at = now_iso()
    source_types = [source_badge(str(src.get("source_type", "pdf"))) for src in sources]
    source_names = [
        str(src.get("source_name", src.get("url", "source"))).strip() or "source"
        for src in sources
    ]
    entry = {
        "entry_id": _analytics_turn_id(created_at, question, answer),
        "created_at": created_at,
        "question": question.strip(),
        "answer": answer.strip(),
        "response_time_s": round(max(0.0, float(response_time_s)), 3),
        "sources_used": len(source_names),
        "source_types": source_types,
        "source_names": source_names,
        "status": str(status).strip().lower() or "success",
        "session_id": str(st.session_state.current_chat_id or "").strip(),
    }

    logs = list(st.session_state.analytics_logs)
    logs.append(entry)
    st.session_state.analytics_logs = logs[-4000:]
    st.session_state.logs = list(st.session_state.analytics_logs)
    save_analytics_logs()


def _clean_analytics_logs() -> None:
    """Remove malformed/placeholder/duplicate analytics rows."""
    raw_logs = list(st.session_state.analytics_logs)
    if not raw_logs:
        return
    valid_session_ids = {
        str(s.get("id", "")).strip()
        for s in list(st.session_state.get("chat_sessions", []))
        if isinstance(s, dict) and str(s.get("id", "")).strip()
    }
    enforce_session_scope = len(valid_session_ids) > 0

    placeholder_questions = {
        "no suggestion yet",
        "try asking about your documents!",
        "ask anything about your documents...",
    }
    cleaned: list[dict[str, object]] = []
    seen: set[str] = set()

    for item in raw_logs:
        if not isinstance(item, dict):
            continue
        question = " ".join(str(item.get("question", "")).split()).strip()
        answer = " ".join(str(item.get("answer", "")).split()).strip()
        if not question or not answer:
            continue
        if question.lower() in placeholder_questions:
            continue

        session_id = str(item.get("session_id", "")).strip()
        if enforce_session_scope and session_id not in valid_session_ids:
            continue
        dedupe_key = f"{session_id}|{question.lower()}|{answer.lower()}"
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        normalized = dict(item)
        normalized["question"] = question
        normalized["answer"] = answer
        cleaned.append(normalized)

    if len(cleaned) != len(raw_logs):
        st.session_state.analytics_logs = cleaned[-4000:]
        st.session_state.logs = list(st.session_state.analytics_logs)
        save_analytics_logs()


def _vector_store_count() -> int:
    """Best-effort count of persisted chunks in Chroma."""
    try:
        return int(st.session_state.pipeline.vector_store.count())
    except Exception:
        return 0


def _hydrate_sources_from_vector_store() -> None:
    """
    Rebuild indexed source metadata from persisted vectors when session state is empty.
    This keeps Dashboard and Chat retrieval in sync across reruns/page switches.
    """
    if st.session_state.indexed_sources:
        return

    total = _vector_store_count()
    if total <= 0:
        st.session_state.total_sources = 0
        st.session_state.chunk_count = 0
        st.session_state.is_ingested = False
        return

    try:
        raw = st.session_state.pipeline.vector_store.collection.get(
            limit=total,
            include=["metadatas"],
        )
    except Exception:
        st.session_state.total_sources = 0
        st.session_state.chunk_count = total
        st.session_state.is_ingested = True
        st.session_state.index_initialized = True
        return

    raw_metadatas = raw.get("metadatas", []) if isinstance(raw, dict) else []
    metadatas: list[dict[str, object]] = []
    if isinstance(raw_metadatas, list):
        for item in raw_metadatas:
            if isinstance(item, dict):
                metadatas.append(item)
            elif isinstance(item, list):
                for nested in item:
                    if isinstance(nested, dict):
                        metadatas.append(nested)

    grouped: dict[str, dict[str, object]] = {}
    for md in metadatas:
        source_type = str(md.get("source_type", "pdf")).strip().lower() or "pdf"
        source_name = str(md.get("source_name", md.get("source", "unknown"))).strip() or "unknown"
        url = str(md.get("url", "")).strip()
        document_id = str(md.get("document_id", "")).strip()
        if not document_id:
            document_id = make_document_id(source_name if source_type != "url" else (url or source_name))

        key = f"{source_type}:{document_id}:{url}"
        if key not in grouped:
            grouped[key] = {
                "source_name": source_name,
                "source_type": source_type,
                "chunks": 0,
                "pages": 1,
                "url": url,
                "document_id": document_id,
                "added_at": datetime.now().isoformat(timespec="seconds"),
            }

        grouped[key]["chunks"] = int(grouped[key]["chunks"]) + 1
        try:
            page_number = int(md.get("page_number", md.get("page", 1)) or 1)
        except Exception:
            page_number = 1
        grouped[key]["pages"] = max(int(grouped[key]["pages"]), page_number)

    rebuilt_sources = list(grouped.values())
    st.session_state.indexed_sources = rebuilt_sources
    st.session_state.total_sources = len(rebuilt_sources)
    st.session_state.chunk_count = sum(int(item.get("chunks", 0)) for item in rebuilt_sources)
    st.session_state.is_ingested = bool(rebuilt_sources) or total > 0
    st.session_state.index_initialized = st.session_state.is_ingested


def has_indexed_content() -> bool:
    """Shared truth for query readiness."""
    if st.session_state.indexed_sources:
        st.session_state.is_ingested = True
        return True

    if START_EMPTY_EACH_RUN:
        st.session_state.is_ingested = False
        return False

    if _vector_store_count() > 0:
        _hydrate_sources_from_vector_store()
        return bool(st.session_state.indexed_sources) or _vector_store_count() > 0

    st.session_state.is_ingested = False
    return False


def _safe_dir_size(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _format_bytes(value: int) -> str:
    if value >= 1024**3:
        return f"{value / (1024**3):.1f} GB"
    if value >= 1024**2:
        return f"{value / (1024**2):.1f} MB"
    if value >= 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value} B"


def get_storage_metrics() -> dict[str, str | int | float]:
    # App-level storage = uploaded sources + persisted vector DB files.
    used_bytes = _safe_dir_size(_current_upload_dir()) + _safe_dir_size(_current_chroma_dir())
    limit_gb = float(os.getenv("APP_STORAGE_LIMIT_GB", "5"))
    limit_bytes = max(1, int(limit_gb * (1024**3)))
    percent_value = min(100.0, max(0.0, (used_bytes / limit_bytes) * 100.0))
    if percent_value >= 10:
        percent_label = f"{percent_value:.0f}%"
    elif percent_value >= 1:
        percent_label = f"{percent_value:.1f}%"
    elif percent_value > 0:
        percent_label = f"{percent_value:.2f}%"
    else:
        percent_label = "0%"

    return {
        "used_bytes": used_bytes,
        "used_text": _format_bytes(used_bytes),
        "limit_text": f"{limit_gb:g} GB",
        "percent_value": percent_value,
        "percent_label": percent_label,
    }


def _activate_user_workspace(force: bool = False) -> None:
    """
    Ensure authenticated users are scoped to their own storage/index/chat/analytics.
    New users start clean and never inherit another user's in-memory state.
    """
    scope = _user_scope_key()
    current_scope = str(st.session_state.get("active_user_scope", "")).strip()
    if (not force) and current_scope == scope:
        return

    st.session_state.active_user_scope = scope
    st.session_state.pipeline = PDFQAPipeline(persist_dir=str(_current_chroma_dir()))

    # Reset per-user runtime state before loading persisted user data.
    st.session_state.uploaded_file_name = ""
    st.session_state.uploaded_file_hash = ""
    st.session_state.uploaded_file_size = -1
    st.session_state.uploaded_document_id = ""
    st.session_state.is_ingested = False
    st.session_state.chunk_count = 0
    st.session_state.total_sources = 0
    st.session_state.indexed_sources = []
    st.session_state.ingested_pdf_hashes = set()
    st.session_state.ingested_urls = set()
    st.session_state.ingested_text_hashes = set()
    st.session_state.registry_loaded = False
    st.session_state.index_initialized = False
    st.session_state.analytics_logs = []
    st.session_state.logs = []
    st.session_state.analytics_logs_loaded = False
    st.session_state.activity_items = []
    st.session_state.recent_chats = []
    st.session_state.source_usage = {}
    st.session_state.messages = []
    st.session_state.chat_sessions = []
    st.session_state.current_chat_id = None
    st.session_state.chat_history_loaded = False
    st.session_state.suggested_questions = []
    st.session_state.question_input = ""
    st.session_state.pending_question = ""
    st.session_state.pending_auto_ask = False
    st.session_state.dashboard_answer_visible = False
    st.session_state.latest_answer = ""
    st.session_state.latest_sources = []
    st.session_state.latest_confidence_level = ""
    st.session_state.latest_confidence_score = 0.0
    st.session_state.latest_original_query = ""
    st.session_state.latest_effective_query = ""
    st.session_state.latest_rewrote_query = False
    st.session_state.ask_error = ""

    if START_EMPTY_EACH_RUN:
        return

    persisted_registry = load_index_registry()
    st.session_state.ingested_pdf_hashes = set(persisted_registry.get("pdf_hashes", []))
    st.session_state.ingested_urls = set(persisted_registry.get("urls", []))
    st.session_state.ingested_text_hashes = set(persisted_registry.get("text_hashes", []))
    st.session_state.registry_loaded = True

    st.session_state.analytics_logs = load_analytics_logs()
    st.session_state.logs = list(st.session_state.analytics_logs)
    _clean_analytics_logs()
    st.session_state.analytics_logs_loaded = True

    persisted_chat = load_chat_history()
    sessions = list(persisted_chat.get("sessions", [])) if isinstance(persisted_chat, dict) else []
    if sessions:
        st.session_state.chat_sessions = sessions

    loaded_chat_id = ""
    if isinstance(persisted_chat, dict):
        loaded_chat_id = str(persisted_chat.get("current_chat_id", "")).strip()
    if loaded_chat_id:
        st.session_state.current_chat_id = loaded_chat_id

    current_id = str(st.session_state.current_chat_id or "").strip()
    if current_id and st.session_state.chat_sessions:
        for session in st.session_state.chat_sessions:
            if str(session.get("id", "")) == current_id:
                st.session_state.messages = list(session.get("messages", []))
                break

    st.session_state.chat_history_loaded = True

    _hydrate_sources_from_vector_store()


init_state()
_restore_auth_from_query_token()
if bool(st.session_state.get("auth_authenticated", False)) and bool(_session_user_email()):
    _activate_user_workspace()

# Sync lightweight page routing from URL query param.
page_value = _query_param_scalar("page", str(st.session_state.active_page or "dashboard")).strip().lower()
if page_value not in {"dashboard", "chat", "sources", "upload", "analytics", "settings"}:
    page_value = "dashboard"
st.session_state.active_page = page_value


def now_label() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def format_iso_for_ui(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "-"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return raw
    return dt.strftime("%b %d, %Y • %I:%M %p").replace(" 0", " ")


def relative_time_label(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "just now"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return "just now"

    now_dt = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
    delta = now_dt - dt
    seconds = int(max(0.0, delta.total_seconds()))
    minutes = seconds // 60
    hours = minutes // 60
    days = hours // 24

    if seconds < 60:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    if hours < 24:
        return f"{hours} hour ago" if hours == 1 else f"{hours} hours ago"
    if days < 7:
        return f"{days} day ago" if days == 1 else f"{days} days ago"
    return dt.strftime("%b %d, %Y").replace(" 0", " ")


def new_chat_id() -> str:
    return f"chat_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"


def find_chat_session_index(chat_id: str) -> int:
    for idx, session in enumerate(st.session_state.chat_sessions):
        if str(session.get("id", "")) == chat_id:
            return idx
    return -1


def _chat_title_from_messages(messages: list[dict[str, object]]) -> str:
    for msg in messages:
        if str(msg.get("role", "")).strip().lower() == "user":
            text = str(msg.get("content", "")).strip()
            if text:
                return text[:60] + ("..." if len(text) > 60 else "")
    return "New Chat"


def ensure_current_chat_session() -> None:
    if not isinstance(st.session_state.messages, list):
        st.session_state.messages = []
    if not isinstance(st.session_state.chat_sessions, list):
        st.session_state.chat_sessions = []

    chat_id = str(st.session_state.current_chat_id or "").strip()
    if not chat_id:
        chat_id = new_chat_id()
        st.session_state.current_chat_id = chat_id
        if not bool(st.session_state.get("settings_save_chat_history", True)):
            return
        st.session_state.chat_sessions.append(
            {
                "id": chat_id,
                "title": "New Chat",
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "messages": [],
            }
        )
        save_chat_history()
        return

    if find_chat_session_index(chat_id) == -1:
        if not bool(st.session_state.get("settings_save_chat_history", True)):
            return
        st.session_state.chat_sessions.append(
            {
                "id": chat_id,
                "title": _chat_title_from_messages(st.session_state.messages),
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "messages": list(st.session_state.messages),
            }
        )
        save_chat_history()


def sync_current_chat_session() -> None:
    ensure_current_chat_session()
    if not bool(st.session_state.get("settings_save_chat_history", True)):
        return
    chat_id = str(st.session_state.current_chat_id or "").strip()
    idx = find_chat_session_index(chat_id)
    if idx == -1:
        return
    st.session_state.chat_sessions[idx] = {
        **st.session_state.chat_sessions[idx],
        "title": _chat_title_from_messages(st.session_state.messages),
        "updated_at": now_iso(),
        "messages": list(st.session_state.messages),
    }
    save_chat_history()


def append_chat_message(
    role: str,
    content: str,
    sources: list[dict[str, object]] | None = None,
    extra: dict[str, object] | None = None,
) -> None:
    message: dict[str, object] = {
        "role": role,
        "content": content,
        "timestamp": now_label(),
        "created_at": now_iso(),
    }
    if role == "assistant":
        message["sources"] = list(sources or [])
    if extra:
        message.update(extra)
    st.session_state.messages.append(message)
    sync_current_chat_session()


def hydrate_qa_from_messages() -> None:
    """Restore latest answer/source fields from current chat messages."""
    st.session_state.latest_answer = ""
    st.session_state.latest_sources = []
    st.session_state.latest_confidence_level = ""
    st.session_state.latest_confidence_score = 0.0
    st.session_state.latest_original_query = ""
    st.session_state.latest_effective_query = ""
    st.session_state.latest_rewrote_query = False
    st.session_state.ask_error = ""
    st.session_state.dashboard_answer_visible = False

    last_user = ""
    for message in reversed(st.session_state.messages):
        role = str(message.get("role", "")).strip().lower()
        if role == "assistant" and not st.session_state.latest_answer:
            st.session_state.latest_answer = str(message.get("content", "")).strip()
            st.session_state.latest_sources = list(message.get("sources", []))
            st.session_state.latest_confidence_level = str(message.get("confidence_level", "")).strip()
            try:
                st.session_state.latest_confidence_score = float(message.get("confidence_score", 0.0))
            except Exception:
                st.session_state.latest_confidence_score = 0.0
            st.session_state.latest_original_query = str(message.get("original_query", "")).strip()
            st.session_state.latest_effective_query = str(message.get("effective_query", "")).strip()
            st.session_state.latest_rewrote_query = bool(message.get("rewrote_query", False))
        elif role == "user" and not last_user:
            last_user = str(message.get("content", "")).strip()

        if st.session_state.latest_answer and last_user:
            break

    if last_user:
        st.session_state.question_input = last_user


def open_chat_session(chat_id: str) -> bool:
    chat_id = str(chat_id).strip()
    if not chat_id:
        return False
    idx = find_chat_session_index(chat_id)
    if idx == -1:
        return False
    session = st.session_state.chat_sessions[idx]
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = list(session.get("messages", []))
    hydrate_qa_from_messages()
    save_chat_history()
    return True


def process_pending_open_chat() -> None:
    open_chat_id = _query_param_scalar("open_chat", "").strip()
    if open_chat_id:
        if open_chat_session(open_chat_id):
            try:
                del st.query_params["open_chat"]
            except Exception:
                pass
            st.rerun()
        else:
            st.session_state.ask_error = "Could not open that chat session."
            try:
                del st.query_params["open_chat"]
            except Exception:
                pass

    chat_id = str(st.session_state.pending_chat_id).strip()
    if not chat_id:
        return
    st.session_state.pending_chat_id = ""
    if not open_chat_session(chat_id):
        st.session_state.ask_error = "Could not open that chat session."


def set_latest_assistant_feedback(feedback: str) -> None:
    value = str(feedback).strip().lower()
    if value not in {"like", "dislike"}:
        return
    for idx in range(len(st.session_state.messages) - 1, -1, -1):
        role = str(st.session_state.messages[idx].get("role", "")).strip().lower()
        if role == "assistant":
            st.session_state.messages[idx]["feedback"] = value
            sync_current_chat_session()
            return


def set_chat_message_feedback(message_index: int, feedback: str) -> None:
    value = str(feedback).strip().lower()
    if value not in {"like", "dislike"}:
        return
    if message_index < 0 or message_index >= len(st.session_state.messages):
        return
    role = str(st.session_state.messages[message_index].get("role", "")).strip().lower()
    if role != "assistant":
        return
    st.session_state.messages[message_index]["feedback"] = value
    sync_current_chat_session()


def get_latest_assistant_message() -> dict[str, object] | None:
    for message in reversed(st.session_state.messages):
        if str(message.get("role", "")).strip().lower() == "assistant":
            return message
    return None


def clear_chat_state(reset_messages: bool = True) -> None:
    st.session_state.question_input = ""
    st.session_state.latest_answer = ""
    st.session_state.latest_sources = []
    st.session_state.latest_confidence_level = ""
    st.session_state.latest_confidence_score = 0.0
    st.session_state.latest_original_query = ""
    st.session_state.latest_effective_query = ""
    st.session_state.latest_rewrote_query = False
    st.session_state.dashboard_answer_visible = False
    st.session_state.ask_error = ""
    if reset_messages:
        st.session_state.messages = []
        sync_current_chat_session()


def start_new_chat_session() -> None:
    # Keep a snapshot of current chat before starting a new one.
    sync_current_chat_session()
    st.session_state.current_chat_id = new_chat_id()
    st.session_state.messages = []
    st.session_state.dashboard_answer_visible = False
    if not bool(st.session_state.get("settings_save_chat_history", True)):
        clear_chat_state(reset_messages=False)
        return
    st.session_state.chat_sessions.append(
        {
            "id": st.session_state.current_chat_id,
            "title": "New Chat",
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "messages": [],
        }
    )
    save_chat_history()
    clear_chat_state(reset_messages=False)


def start_new_chat_and_go_to_chat() -> None:
    start_new_chat_session()
    st.session_state.active_page = "chat"
    try:
        st.query_params["page"] = "chat"
    except Exception:
        pass
    st.rerun()


def get_average_accuracy_percent() -> int:
    """Average confidence from real answered queries in this session."""
    raw_scores = st.session_state.get("confidence_history", [])
    valid_scores: list[float] = []
    for score in raw_scores:
        try:
            valid_scores.append(max(0.0, min(1.0, float(score))))
        except Exception:
            continue
    if not valid_scores:
        return 0
    return int(round((sum(valid_scores) / len(valid_scores)) * 100))


def source_badge(source_type: str) -> str:
    key = source_type.lower()
    if key == "pdf":
        return "PDF"
    if key == "url":
        return "URL"
    if key == "text":
        return "TXT"
    return key.upper() or "SRC"


def ui_icon(name: str, size: int = 18, cls: str = "") -> str:
    icons = {
        "home": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M3 10.5L12 3l9 7.5"/>'
            '<path d="M5.5 9.5V20h13V9.5"/>'
            '<path d="M9.5 20v-5h5v5"/>'
            "</svg>"
        ),
        "chat": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M6 5h12a3 3 0 0 1 3 3v7a3 3 0 0 1-3 3h-7l-5 3v-3H6a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3z"/>'
            '<circle cx="9" cy="11.5" r="0.9" fill="currentColor" stroke="none"/>'
            '<circle cx="12" cy="11.5" r="0.9" fill="currentColor" stroke="none"/>'
            '<circle cx="15" cy="11.5" r="0.9" fill="currentColor" stroke="none"/>'
            "</svg>"
        ),
        "file": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M7 3h7l5 5v13H7z"/>'
            '<path d="M14 3v5h5"/>'
            "</svg>"
        ),
        "file_text": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M7 3h7l5 5v13H7z"/>'
            '<path d="M14 3v5h5"/>'
            '<path d="M10 12h6M10 15h6M10 18h4"/>'
            "</svg>"
        ),
        "upload": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 16V7"/>'
            '<path d="M8.5 10.5L12 7l3.5 3.5"/>'
            '<path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>'
            "</svg>"
        ),
        "bar_chart": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M4 20h16"/>'
            '<rect x="6" y="11" width="2.8" height="7" rx="0.6"/>'
            '<rect x="10.6" y="8" width="2.8" height="10" rx="0.6"/>'
            '<rect x="15.2" y="5" width="2.8" height="13" rx="0.6"/>'
            "</svg>"
        ),
        "shield": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 3l7 3v6c0 4.8-2.9 7.8-7 9-4.1-1.2-7-4.2-7-9V6l7-3z"/>'
            '<path d="M9 12.2l2.1 2.1L15.2 10"/>'
            "</svg>"
        ),
        "zap": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M13 2L5 13h6l-1 9 9-12h-6z"/>'
            "</svg>"
        ),
        "lock": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<rect x="5" y="10" width="14" height="10" rx="2"/>'
            '<path d="M8 10V7.6A4 4 0 0 1 12 4a4 4 0 0 1 4 3.6V10"/>'
            "</svg>"
        ),
        "settings": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="2.8"/>'
            '<path d="M12 4v2.2M12 17.8V20M4 12h2.2M17.8 12H20"/>'
            '<path d="M6.35 6.35l1.55 1.55M16.1 16.1l1.55 1.55M17.65 6.35L16.1 7.9M7.9 16.1l-1.55 1.55"/>'
            "</svg>"
        ),
        "trash": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M4 7h16"/>'
            '<path d="M9.5 4h5l1 2h-7z"/>'
            '<path d="M7 7l1 12h8l1-12"/>'
            '<path d="M10 11v5M14 11v5"/>'
            "</svg>"
        ),
        "layers": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 4L3 9l9 5 9-5-9-5z"/>'
            '<path d="M4.8 12.3L12 16.3l7.2-4"/>'
            '<path d="M4.8 15.8L12 19.8l7.2-4"/>'
            "</svg>"
        ),
        "target": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="8"/>'
            '<circle cx="12" cy="12" r="4"/>'
            '<path d="M12 12l7-7"/>'
            '<path d="M16.8 5H19v2.2"/>'
            "</svg>"
        ),
        "bag": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<rect x="4" y="7" width="16" height="13" rx="2"/>'
            '<path d="M9 7V5.6A3 3 0 0 1 12 3a3 3 0 0 1 3 2.6V7"/>'
            '<path d="M4 10h16"/>'
            "</svg>"
        ),
        "activity": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M3 18h18"/>'
            '<path d="M4 14l4-4 3 3 5-7 4 2"/>'
            "</svg>"
        ),
        "check": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="M8 12.3l2.6 2.6L16.5 9"/>'
            "</svg>"
        ),
        "globe": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="12" r="9"/>'
            '<path d="M3 12h18"/>'
            '<path d="M12 3a14 14 0 0 1 0 18"/>'
            '<path d="M12 3a14 14 0 0 0 0 18"/>'
            "</svg>"
        ),
        "spark": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 4l1.6 4.2L18 9.8l-4.4 1.6L12 16l-1.6-4.6L6 9.8l4.4-1.6L12 4z"/>'
            "</svg>"
        ),
        "bulb": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M12 3a7 7 0 0 0-4.5 12.4c.7.6 1.2 1.6 1.3 2.6h6.4c.1-1 .6-2 1.3-2.6A7 7 0 0 0 12 3z"/>'
            '<path d="M9.5 18.5h5M10 21h4"/>'
            "</svg>"
        ),
        "moon": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M14.5 3.5a8 8 0 1 0 6 13.2A8.5 8.5 0 0 1 14.5 3.5z"/>'
            "</svg>"
        ),
        "user": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="8" r="3.2"/>'
            '<path d="M5 19a7 7 0 0 1 14 0"/>'
            "</svg>"
        ),
        "copy": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<rect x="9" y="9" width="10" height="10" rx="2"/>'
            '<path d="M7 15H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h7a2 2 0 0 1 2 2v1"/>'
            "</svg>"
        ),
        "eye": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M2.5 12s3.8-6 9.5-6 9.5 6 9.5 6-3.8 6-9.5 6-9.5-6-9.5-6z"/>'
            '<circle cx="12" cy="12" r="2.7"/>'
            "</svg>"
        ),
        "edit": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M4 20h4.2l9.9-9.9a1.9 1.9 0 0 0 0-2.7l-1.5-1.5a1.9 1.9 0 0 0-2.7 0L4 15.8V20z"/>'
            '<path d="M12.8 7.2l4 4"/>'
            "</svg>"
        ),
        "more": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<circle cx="12" cy="5.2" r="1.3" fill="currentColor" stroke="none"/>'
            '<circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/>'
            '<circle cx="12" cy="18.8" r="1.3" fill="currentColor" stroke="none"/>'
            "</svg>"
        ),
        "thumb_up": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M10 21V10l4-6 1.3.6a2 2 0 0 1 1 2.6L15.4 10H20a2 2 0 0 1 2 2l-1.5 7a2 2 0 0 1-2 2z"/>'
            '<path d="M4 10h4v11H4z"/>'
            "</svg>"
        ),
        "thumb_down": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M10 3v11l4 6 1.3-.6a2 2 0 0 0 1-2.6L15.4 14H20a2 2 0 0 0 2-2l-1.5-7a2 2 0 0 0-2-2z"/>'
            '<path d="M4 3h4v11H4z"/>'
            "</svg>"
        ),
        "book_open": (
            '<svg viewBox="0 0 24 24" aria-hidden="true">'
            '<path d="M3 5.5h6.7A3.3 3.3 0 0 1 13 8.8V20a4 4 0 0 0-3.2-1.6H3z"/>'
            '<path d="M21 5.5h-6.7A3.3 3.3 0 0 0 11 8.8V20a4 4 0 0 1 3.2-1.6H21z"/>'
            '<path d="M12 6v14"/>'
            "</svg>"
        ),
    }
    icon_aliases = {
        "archive": "bag",
        "lightbulb": "bulb",
        "check_circle": "check",
    }
    icon_name = icon_aliases.get(name, name)
    svg = icons.get(icon_name, icons["file"])
    cls_attr = f" {cls}" if cls else ""
    return f'<span class="ui-icon{cls_attr}" style="width:{size}px;height:{size}px;">{svg}</span>'


def source_type_icon_html(source_type: str, cls: str = "source-type-icon", size: int = 16) -> str:
    mapping = {"PDF": "file", "URL": "globe", "TXT": "file_text"}
    return ui_icon(mapping.get(source_type.upper(), "file"), size=size, cls=cls)


def source_key_from_item(item: dict[str, object]) -> str:
    source_name = str(item.get("source_name", item.get("source", ""))).strip().lower()
    source_type = str(item.get("source_type", "")).strip().lower()
    document_id = str(item.get("document_id", "")).strip().lower()
    source_url = str(item.get("url", "")).strip().lower()
    return f"{source_type}:{document_id}:{source_name}:{source_url}"


def source_option_label(item: dict[str, object]) -> str:
    source_name = str(item.get("source_name", "unknown")).strip()
    src_type = source_badge(str(item.get("source_type", "pdf")))
    return f"{src_type} · {source_name}"


def format_source_name_for_ui(source_name: str, source_type: str, max_len: int = 36) -> str:
    """Return compact readable source names for cards/chips."""
    name = source_name.strip()
    stype = source_type.strip().lower()

    if stype == "url":
        name = re.sub(r"^https?://", "", name, flags=re.IGNORECASE)
        name = re.sub(r"^www\.", "", name, flags=re.IGNORECASE)
        name = name.replace("_", " ")
        name = re.sub(r"\s+", " ", name).strip()
    else:
        name = name.replace("_", " ").strip()

    if len(name) <= max_len:
        return name

    if "." in name and stype != "url":
        base, ext = name.rsplit(".", 1)
        suffix = f".{ext}"
        head_len = max(8, max_len - len(suffix) - 3)
        return f"{base[:head_len].rstrip()}...{suffix}"

    return f"{name[: max_len - 3].rstrip()}..."


def source_prompt_label(item: dict[str, object]) -> str:
    """Human-friendly label used in suggested question text."""
    source_name = str(item.get("source_name", "document")).strip()
    source_type = str(item.get("source_type", "pdf")).strip().lower()

    if source_type == "url":
        label = format_source_name_for_ui(source_name, source_type="url", max_len=48)
        # Drop noisy technical tokens in URL-based names.
        label = re.sub(r"\b(en|www|com|org|net|html|php|wiki)\b", " ", label, flags=re.IGNORECASE)
        label = re.sub(r"\s+", " ", label).strip(" -_.")
        return label if len(label) >= 4 else "this article"

    # PDF/TXT: remove extension for better sentence flow.
    base = source_name.rsplit(".", 1)[0]
    base = re.sub(r"\s+", " ", base.replace("_", " ")).strip()
    return base if base else "this document"


def selected_source_filter() -> dict[str, object] | None:
    selected_key = str(st.session_state.selected_source_key).strip()
    if not selected_key or selected_key == "ALL":
        return None

    for src in st.session_state.indexed_sources:
        if source_key_from_item(src) == selected_key:
            src_type = str(src.get("source_type", "pdf")).strip().lower()
            src_doc_id = str(src.get("document_id", "")).strip()
            src_url = str(src.get("url", "")).strip()
            src_name = str(src.get("source_name", "")).strip()

            # URL sources are most reliably filtered by canonical URL.
            if src_type == "url":
                if src_url:
                    return {"url": src_url}
                if src_doc_id:
                    return {"document_id": src_doc_id}
                return {"source_name": src_name}

            # PDF/TXT filters use document_id when available.
            if src_doc_id:
                return {"document_id": src_doc_id}
            return {"source_name": src_name}
    return None


def strip_model_citations(answer: str) -> str:
    clean = answer.strip()
    parts = re.split(r"\n\s*Citations\s*:\s*", clean, maxsplit=1, flags=re.IGNORECASE)
    return parts[0].strip() if parts else clean


def deterministic_citation_lines(sources: list[dict[str, object]]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for src in sources:
        source_name = str(src.get("source_name", src.get("source", "unknown"))).strip() or "unknown"
        source_type = source_badge(str(src.get("source_type", "pdf")))
        page = src.get("page_number", src.get("page", "?"))
        chunk_idx = src.get("chunk_index", "?")
        section_title = str(src.get("section_title", "")).strip()
        page_title = str(src.get("page_title", "")).strip()
        source_url = str(src.get("url", "")).strip()

        if source_type == "PDF":
            line = f"{source_name} — page {page}"
        elif source_type == "URL":
            label = page_title or section_title or source_url or f"chunk {chunk_idx}"
            line = f"{source_name} — {label}"
        else:
            line = f"{source_name} — chunk {chunk_idx}"

        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)
    return lines


def add_or_update_source(
    *,
    source_name: str,
    source_type: str,
    chunks: int,
    pages: int = 1,
    url: str = "",
    document_id: str = "",
) -> dict[str, object]:
    name = source_name.strip()
    stype = source_type.strip().lower()
    did = document_id.strip()
    if not did:
        if stype in {"url", "text"}:
            did = make_document_id(name)
        else:
            did = name.rsplit(".", 1)[0]
    lookup_key = f"{stype}:{did}:{url.strip()}"

    sources = list(st.session_state.indexed_sources)
    existing_idx = None
    for idx, item in enumerate(sources):
        item_key = f"{item.get('source_type','')}:{item.get('document_id','')}:{item.get('url','')}"
        if item_key == lookup_key:
            existing_idx = idx
            break

    payload = {
        "source_name": name,
        "source_type": stype,
        "chunks": int(chunks),
        "pages": int(pages),
        "url": url.strip(),
        "document_id": did,
        "added_at": datetime.now().isoformat(timespec="seconds"),
    }
    if existing_idx is None:
        sources.append(payload)
    else:
        sources[existing_idx] = payload

    st.session_state.indexed_sources = sources
    st.session_state.total_sources = len(sources)
    st.session_state.chunk_count = sum(int(item.get("chunks", 0)) for item in sources)
    st.session_state.is_ingested = bool(sources)
    return payload


def add_activity(title: str, subtitle: str) -> None:
    items = list(st.session_state.activity_items)
    items.insert(
        0,
        {
            "title": title,
            "subtitle": subtitle,
            "time": "just now",
        },
    )
    st.session_state.activity_items = items[:8]


def normalize_indexed_sources_metadata() -> None:
    """Keep source metadata consistent across app versions/sessions."""
    sources = list(st.session_state.indexed_sources)
    if not sources:
        st.session_state.total_sources = 0
        st.session_state.chunk_count = 0
        st.session_state.is_ingested = has_indexed_content()
        return

    changed = False
    normalized: list[dict[str, object]] = []
    for src in sources:
        item = dict(src)
        stype = str(item.get("source_type", "")).strip().lower()
        source_name = str(item.get("source_name", "")).strip()
        source_url = str(item.get("url", "")).strip()

        if stype == "url":
            if source_url and not source_url.startswith(("http://", "https://")):
                item["url"] = f"https://{source_url}"
                changed = True
            if not source_name and source_url:
                item["source_name"] = url_to_source_name(source_url)
                source_name = str(item.get("source_name", "")).strip()
                changed = True
            fixed_id = make_document_id(source_name or source_url or "url_source")
            if str(item.get("document_id", "")).strip() != fixed_id:
                item["document_id"] = fixed_id
                changed = True
        elif stype == "text":
            fixed_id = make_document_id(source_name or "text_source")
            if str(item.get("document_id", "")).strip() != fixed_id:
                item["document_id"] = fixed_id
                changed = True

        normalized.append(item)

    if changed:
        st.session_state.indexed_sources = normalized
        if st.session_state.selected_source_key != "ALL":
            # Ensure dropdown key remains valid after metadata normalization.
            valid_keys = {source_key_from_item(item) for item in normalized}
            if st.session_state.selected_source_key not in valid_keys:
                st.session_state.selected_source_key = "ALL"

    active_sources = st.session_state.indexed_sources if changed else sources
    st.session_state.total_sources = len(active_sources)
    st.session_state.chunk_count = sum(int(item.get("chunks", 0)) for item in active_sources)
    st.session_state.is_ingested = bool(active_sources) or _vector_store_count() > 0


def _source_lookup_by_key(source_key: str) -> dict[str, object] | None:
    key = str(source_key).strip()
    if not key:
        return None
    for src in st.session_state.indexed_sources:
        if source_key_from_item(src) == key:
            return src
    return None


def _where_clause_from_source(src: dict[str, object]) -> dict[str, object]:
    stype = str(src.get("source_type", "")).strip().lower()
    source_name = str(src.get("source_name", src.get("source", ""))).strip()
    document_id = str(src.get("document_id", "")).strip()
    source_url = str(src.get("url", "")).strip()

    clauses: list[dict[str, object]] = []
    if stype:
        clauses.append({"source_type": stype})
    if stype == "url":
        if source_url:
            clauses.append({"url": source_url})
        elif document_id:
            clauses.append({"document_id": document_id})
        elif source_name:
            clauses.append({"source_name": source_name})
    else:
        if document_id:
            clauses.append({"document_id": document_id})
        elif source_name:
            clauses.append({"source_name": source_name})

    if not clauses:
        raise ValueError("Could not build source filter for this row.")
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _refresh_sources_from_index() -> tuple[bool, str]:
    previous = list(st.session_state.indexed_sources)
    st.session_state.indexed_sources = []
    _hydrate_sources_from_vector_store()
    normalize_indexed_sources_metadata()

    if st.session_state.indexed_sources:
        return True, f"Refreshed {len(st.session_state.indexed_sources)} indexed source(s)."

    # Restore the previous in-memory list if Chroma read fails unexpectedly.
    st.session_state.indexed_sources = previous
    st.session_state.total_sources = len(previous)
    st.session_state.chunk_count = sum(int(item.get("chunks", 0)) for item in previous)
    return False, "Could not refresh from the vector index."


def _clear_sources_action_query_params() -> None:
    st.query_params.clear()
    st.query_params["page"] = "sources"
    token = str(st.session_state.get("auth_session_token", "")).strip()
    if token:
        st.query_params[AUTH_SESSION_PARAM] = token


def _rename_source(source_key: str, new_name: str) -> tuple[bool, str]:
    src = _source_lookup_by_key(source_key)
    if src is None:
        return False, "Source not found."

    clean_name = new_name.strip()
    if not clean_name:
        return False, "Source name cannot be empty."

    where_clause = _where_clause_from_source(src)
    collection = st.session_state.pipeline.vector_store.collection
    try:
        raw = collection.get(where=where_clause, include=["metadatas"])
    except Exception as exc:
        return False, f"Could not read source chunks for rename: {exc}"

    ids = [str(x) for x in raw.get("ids", [])] if isinstance(raw, dict) else []
    metadatas = raw.get("metadatas", []) if isinstance(raw, dict) else []
    if not isinstance(metadatas, list):
        metadatas = []

    if ids and metadatas and hasattr(collection, "update"):
        updated_metas: list[dict[str, object]] = []
        for md in metadatas:
            if not isinstance(md, dict):
                updated_metas.append({"source_name": clean_name, "source": clean_name})
                continue
            new_md = dict(md)
            new_md["source_name"] = clean_name
            new_md["source"] = clean_name
            updated_metas.append(new_md)
        try:
            collection.update(ids=ids, metadatas=updated_metas)
        except Exception:
            # Keep UI metadata update even if vector metadata update is not available.
            pass

    updated: list[dict[str, object]] = []
    for item in st.session_state.indexed_sources:
        if source_key_from_item(item) == source_key:
            new_item = dict(item)
            new_item["source_name"] = clean_name
            updated.append(new_item)
        else:
            updated.append(item)
    st.session_state.indexed_sources = updated
    normalize_indexed_sources_metadata()
    return True, f"Source renamed to '{clean_name}'."


def _delete_source(source_key: str) -> tuple[bool, str]:
    src = _source_lookup_by_key(source_key)
    if src is None:
        return False, "Source not found."

    where_clause = _where_clause_from_source(src)
    try:
        st.session_state.pipeline.vector_store.collection.delete(where=where_clause)
    except Exception as exc:
        return False, f"Delete failed: {exc}"

    removed_name = str(src.get("source_name", "source")).strip()
    removed_type = str(src.get("source_type", "")).strip().lower()
    removed_url = str(src.get("url", "")).strip()

    remaining = [item for item in st.session_state.indexed_sources if source_key_from_item(item) != source_key]
    st.session_state.indexed_sources = remaining
    st.session_state.total_sources = len(remaining)
    st.session_state.chunk_count = sum(int(item.get("chunks", 0)) for item in remaining)
    st.session_state.is_ingested = bool(remaining) or _vector_store_count() > 0

    if st.session_state.selected_source_key == source_key:
        st.session_state.selected_source_key = "ALL"
    if st.session_state.sources_focus_key == source_key:
        st.session_state.sources_focus_key = ""
    if st.session_state.sources_rename_key == source_key:
        st.session_state.sources_rename_key = ""
        st.session_state.sources_rename_input = ""

    if removed_type == "url" and removed_url:
        try:
            st.session_state.ingested_urls.discard(removed_url)
            save_index_registry()
        except Exception:
            pass

    add_activity("Source removed", removed_name)
    return True, f"Removed '{removed_name}' from index."


def _extract_topic_terms(max_terms: int = 5) -> list[str]:
    """Infer lightweight topic terms from indexed chunks for dynamic suggestions."""
    try:
        raw = st.session_state.pipeline.vector_store.collection.get(
            limit=80,
            include=["documents"],
        )
    except Exception:
        return []

    docs = raw.get("documents", []) if isinstance(raw, dict) else []
    if not docs:
        return []

    stop_words = {
        "that", "this", "with", "from", "have", "will", "your", "about", "what", "when",
        "where", "which", "their", "there", "would", "could", "should", "into", "while",
        "after", "before", "under", "over", "page", "section", "document", "company",
        "policy", "policies", "source", "https", "http", "www", "com", "org", "pdf", "txt",
        "url", "they", "them", "then", "than",
    }

    counter: Counter[str] = Counter()
    for doc in docs:
        if not isinstance(doc, str):
            continue
        for token in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", doc.lower()):
            if token in stop_words:
                continue
            counter[token] += 1

    return [term for term, _ in counter.most_common(max_terms)]


def _is_same_source(item: dict[str, object], focus: dict[str, str]) -> bool:
    return (
        str(item.get("source_type", "")).strip().lower() == focus.get("source_type", "").strip().lower()
        and str(item.get("document_id", "")).strip().lower() == focus.get("document_id", "").strip().lower()
        and str(item.get("url", "")).strip().lower() == focus.get("url", "").strip().lower()
    )


def refresh_suggested_questions(focus_source: dict[str, str] | None = None) -> None:
    """Build contextual suggestions after source ingestion.

    If focus_source is provided, prioritize questions related to that source.
    """
    sources = list(st.session_state.indexed_sources)
    if not sources:
        st.session_state.suggested_questions = []
        return

    # Keep newest uploads first.
    def _added_at_value(item: dict[str, object]) -> str:
        return str(item.get("added_at", ""))

    sources.sort(key=_added_at_value, reverse=True)

    # Move focused source to the top when provided.
    if focus_source:
        for idx, src in enumerate(sources):
            if _is_same_source(src, focus_source):
                sources.insert(0, sources.pop(idx))
                break

    suggestions: list[str] = []
    iter_sources = sources[:1] if focus_source else sources[:5]
    for src in iter_sources:
        source_base = source_prompt_label(src)
        source_type = str(src.get("source_type", "pdf")).lower()
        lower_name = source_base.lower()

        if source_type == "url":
            suggestions.append(f"Summarize the key points from {source_base}.")
            suggestions.append(f"What are the most important facts in {source_base}?")
        else:
            suggestions.append(f"Summarize the key points in {source_base}.")
            suggestions.append(f"What are the most important facts in {source_base}?")

        if "handbook" in lower_name:
            suggestions.append(f"What does {source_base} say about remote work policy?")
            suggestions.append(f"Summarize employee benefits from {source_base}.")
        if "policy" in lower_name:
            suggestions.append(f"What are the main policy rules in {source_base}?")
        if "pricing" in lower_name:
            suggestions.append(f"What does {source_base} say about pricing and plans?")
        if source_type == "url":
            suggestions.append(f"What are the main takeaways from {source_base}?")

    for topic in _extract_topic_terms(max_terms=5):
        suggestions.append(f"What does the document say about {topic}?")

    deduped: list[str] = []
    seen: set[str] = set()
    for item in suggestions:
        question = item.strip()
        key = question.lower()
        if question and key not in seen:
            seen.add(key)
            deduped.append(question)
        if len(deduped) >= 8:
            break

    st.session_state.suggested_questions = deduped


def reset_qa_for_new_source(focus_source: dict[str, str]) -> None:
    """Clear previous Q&A results and focus retrieval on newly indexed source."""
    start_new_chat_session()
    st.session_state.pending_question = ""
    st.session_state.pending_auto_ask = False
    # Keep behavior predictable: default the source filter to the latest uploaded source.
    st.session_state.selected_source_key = source_key_from_item(focus_source)


def ingest_uploaded_pdf(uploaded_file) -> tuple[bool, str]:
    file_bytes = uploaded_file.getbuffer().tobytes()
    current_hash = hash_bytes(file_bytes)
    doc_id = Path(uploaded_file.name).stem

    if current_hash in st.session_state.ingested_pdf_hashes and _source_exists_in_session(
        source_type="pdf",
        document_id=doc_id,
    ):
        return False, "This PDF is already indexed."

    if uploaded_file.size == 0:
        raise ValueError("Uploaded file is empty. Please upload a valid PDF.")

    if not uploaded_file.name.lower().endswith(".pdf"):
        raise ValueError("Invalid file type. Please upload a PDF file.")

    save_path = _current_upload_dir() / uploaded_file.name
    save_path.write_bytes(file_bytes)

    if not st.session_state.index_initialized:
        st.session_state.pipeline.reset_index()
        st.session_state.index_initialized = True

    with st.spinner("Indexing PDF..."):
        stats = st.session_state.pipeline.ingest_pdf(save_path)

    st.session_state.uploaded_file_name = uploaded_file.name
    st.session_state.uploaded_file_hash = current_hash
    st.session_state.uploaded_file_size = uploaded_file.size
    st.session_state.uploaded_document_id = doc_id
    st.session_state.ingested_pdf_hashes.add(current_hash)
    save_index_registry()
    new_source = add_or_update_source(
        source_name=uploaded_file.name,
        source_type="pdf",
        chunks=int(stats.get("chunks", 0)),
        pages=int(stats.get("pages", 1)),
        document_id=doc_id,
    )
    reset_qa_for_new_source(
        {
            "source_type": str(new_source.get("source_type", "pdf")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
            "source_name": str(new_source.get("source_name", "")),
        }
    )
    refresh_suggested_questions(
        {
            "source_type": str(new_source.get("source_type", "pdf")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
        }
    )
    add_activity("Source indexed successfully", uploaded_file.name)

    return True, (
        f"Indexed '{uploaded_file.name}' "
        f"({stats.get('pages', 0)} pages, {stats.get('chunks', 0)} chunks)."
    )


def ingest_uploaded_text(uploaded_file) -> tuple[bool, str]:
    file_bytes = uploaded_file.getbuffer().tobytes()
    current_hash = hash_bytes(file_bytes)
    doc_id = make_document_id(uploaded_file.name)

    if current_hash in st.session_state.ingested_text_hashes and _source_exists_in_session(
        source_type="text",
        document_id=doc_id,
    ):
        return False, "This text file is already indexed."

    if uploaded_file.size == 0:
        raise ValueError("Uploaded text file is empty.")

    if not uploaded_file.name.lower().endswith(".txt"):
        raise ValueError("Invalid file type. Please upload a .txt file.")

    text_content = _decode_text_bytes(file_bytes)
    save_path = _current_upload_dir() / uploaded_file.name
    save_path.write_bytes(file_bytes)

    if not st.session_state.index_initialized:
        st.session_state.pipeline.reset_index()
        st.session_state.index_initialized = True

    with st.spinner("Indexing text file..."):
        stats = st.session_state.pipeline.ingest_text(text=text_content, source_name=uploaded_file.name)

    st.session_state.ingested_text_hashes.add(current_hash)
    save_index_registry()
    new_source = add_or_update_source(
        source_name=uploaded_file.name,
        source_type="text",
        chunks=int(stats.get("chunks", 0)),
        pages=int(stats.get("pages", 1)),
        document_id=doc_id,
    )
    reset_qa_for_new_source(
        {
            "source_type": str(new_source.get("source_type", "text")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
            "source_name": str(new_source.get("source_name", "")),
        }
    )
    refresh_suggested_questions(
        {
            "source_type": str(new_source.get("source_type", "text")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
        }
    )
    add_activity("Source indexed succfessfully", uploaded_file.name)
    return True, f"Indexed '{uploaded_file.name}' ({stats.get('chunks', 0)} chunks)."


def ingest_url_source(raw_url: str) -> tuple[bool, str]:
    url = raw_url.strip()
    if not url:
        return False, "Please enter a URL."

    normalized = url if url.startswith(("http://", "https://")) else f"https://{url}"
    if normalized in st.session_state.ingested_urls and _source_exists_in_session(
        source_type="url",
        source_url=normalized,
    ):
        return False, "This URL is already indexed."

    if not st.session_state.index_initialized:
        st.session_state.pipeline.reset_index()
        st.session_state.index_initialized = True

    with st.spinner("Indexing URL..."):
        stats = st.session_state.pipeline.ingest_url(normalized)

    source_name = url_to_source_name(normalized)
    document_id = make_document_id(source_name)
    st.session_state.ingested_urls.add(normalized)
    save_index_registry()
    new_source = add_or_update_source(
        source_name=source_name,
        source_type="url",
        chunks=int(stats.get("chunks", 0)),
        pages=int(stats.get("pages", 1)),
        url=normalized,
        document_id=document_id,
    )
    reset_qa_for_new_source(
        {
            "source_type": str(new_source.get("source_type", "url")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
            "source_name": str(new_source.get("source_name", "")),
        }
    )
    refresh_suggested_questions(
        {
            "source_type": str(new_source.get("source_type", "url")),
            "document_id": str(new_source.get("document_id", "")),
            "url": str(new_source.get("url", "")),
        }
    )
    add_activity("Source indexed successfully", source_name)
    return True, f"Indexed URL '{normalized}'."


def ingest_upload_batch(
    uploaded_files: list[object],
    queued_urls: list[str],
) -> tuple[int, int, int, list[tuple[str, str]]]:
    indexed_count = 0
    skipped_count = 0
    failed_count = 0
    results: list[tuple[str, str]] = []

    for file_item in uploaded_files:
        file_name = str(getattr(file_item, "name", "file")).strip() or "file"
        lower_name = file_name.lower()
        try:
            if lower_name.endswith(".pdf"):
                was_indexed, note = ingest_uploaded_pdf(file_item)
            elif lower_name.endswith(".txt"):
                was_indexed, note = ingest_uploaded_text(file_item)
            else:
                failed_count += 1
                results.append(("failed", f"{file_name}: unsupported file type."))
                continue
        except Exception as exc:
            failed_count += 1
            results.append(("failed", f"{file_name}: {exc}"))
            continue

        if was_indexed:
            indexed_count += 1
            results.append(("indexed", note))
        else:
            skipped_count += 1
            results.append(("skipped", note))

    for url in queued_urls:
        clean_url = str(url).strip()
        if not clean_url:
            continue
        try:
            was_indexed, note = ingest_url_source(clean_url)
        except Exception as exc:
            failed_count += 1
            results.append(("failed", f"{clean_url}: {exc}"))
            continue

        if was_indexed:
            indexed_count += 1
            results.append(("indexed", note))
        else:
            skipped_count += 1
            results.append(("skipped", note))

    return indexed_count, skipped_count, failed_count, results


def handle_user_question(question: str) -> None:
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Please enter a question.")
    st.session_state.dashboard_answer_visible = True

    append_chat_message(role="user", content=clean_q, extra={"status": "✓✓"})
    recent_messages = list(st.session_state.messages)[-6:]

    top_k = 5
    retrieval_k = 10
    metadata_filter = selected_source_filter()
    started_at = time.perf_counter()

    try:
        with st.spinner("Searching and generating answer..."):
            result = st.session_state.pipeline.ask(
                question=clean_q,
                top_k=top_k,
                use_reranker=bool(st.session_state.rerank_enabled),
                enable_query_rewrite=bool(st.session_state.rewrite_enabled),
                retrieval_k=retrieval_k,
                metadata_filter=metadata_filter,
                use_hybrid_search=bool(st.session_state.hybrid_enabled),
                chat_history=recent_messages,
            )
    except Exception as exc:
        # Do not leave the chat with only a user bubble when pipeline fails.
        fallback_answer = (
            "I couldn't generate an answer right now. "
            f"Please try again. Technical detail: {exc}"
        )
        st.session_state.latest_answer = fallback_answer
        st.session_state.latest_sources = []
        st.session_state.latest_confidence_level = "Low"
        st.session_state.latest_confidence_score = 0.0
        st.session_state.latest_original_query = clean_q
        st.session_state.latest_effective_query = clean_q
        st.session_state.latest_rewrote_query = False
        append_chat_message(
            role="assistant",
            content=fallback_answer,
            sources=[],
            extra={
                "confidence_level": "Low",
                "confidence_score": 0.0,
                "original_query": clean_q,
                "effective_query": clean_q,
                "rewrote_query": False,
                "response_time_s": round(max(0.0, time.perf_counter() - started_at), 3),
            },
        )
        append_analytics_log(
            question=clean_q,
            answer=fallback_answer,
            response_time_s=round(max(0.0, time.perf_counter() - started_at), 3),
            sources=[],
            status="failed",
        )
        st.session_state.query_count += 1
        add_activity("Question asked", clean_q[:80])
        add_activity("Answer generation failed", str(exc)[:120])
        return

    raw_answer = str(result.get("answer", "")).strip()
    st.session_state.latest_sources = list(result.get("context_sources", result.get("sources", [])))
    st.session_state.latest_confidence_level = str(result.get("confidence_level", "")).strip()
    try:
        st.session_state.latest_confidence_score = float(result.get("confidence_score", 0.0))
    except Exception:
        st.session_state.latest_confidence_score = 0.0
    st.session_state.latest_original_query = str(result.get("original_query", clean_q)).strip()
    st.session_state.latest_effective_query = str(result.get("effective_query", clean_q)).strip()
    st.session_state.latest_rewrote_query = bool(result.get("rewrote_query", False))

    clean_answer = strip_model_citations(raw_answer)
    st.session_state.latest_answer = clean_answer
    append_chat_message(
        role="assistant",
        content=clean_answer,
        sources=st.session_state.latest_sources,
        extra={
            "confidence_level": st.session_state.latest_confidence_level,
            "confidence_score": st.session_state.latest_confidence_score,
            "original_query": st.session_state.latest_original_query,
            "effective_query": st.session_state.latest_effective_query,
            "rewrote_query": st.session_state.latest_rewrote_query,
            "response_time_s": round(max(0.0, time.perf_counter() - started_at), 3),
        },
    )
    append_analytics_log(
        question=clean_q,
        answer=clean_answer,
        response_time_s=round(max(0.0, time.perf_counter() - started_at), 3),
        sources=st.session_state.latest_sources,
        status="success",
    )
    st.session_state.confidence_history.append(st.session_state.latest_confidence_score)

    usage = dict(st.session_state.source_usage)
    seen_keys: set[str] = set()
    for src in st.session_state.latest_sources:
        key = source_key_from_item(src)
        if key in seen_keys:
            continue
        usage[key] = int(usage.get(key, 0)) + 1
        seen_keys.add(key)
    st.session_state.source_usage = usage

    st.session_state.query_count += 1
    add_activity("Question asked", clean_q[:80])
    if st.session_state.latest_answer:
        add_activity("Answer generated", st.session_state.latest_answer[:80])
    warning = str(result.get("warning", "")).strip()
    if warning:
        add_activity("LLM fallback used", warning[:120])


def run_question_flow(question: str) -> None:
    """Backward-compatible wrapper; use handle_user_question() as shared entrypoint."""
    handle_user_question(question)


def process_pending_question_action() -> None:
    """Apply suggestion clicks safely before widget-bound keys are instantiated."""
    pending = str(st.session_state.pending_question).strip()
    if not pending:
        return

    st.session_state.question_input = pending
    st.session_state.pending_question = ""

    should_auto_ask = bool(st.session_state.pending_auto_ask)
    st.session_state.pending_auto_ask = False
    if not should_auto_ask:
        return

    st.session_state.ask_error = ""
    if not has_indexed_content():
        st.session_state.ask_error = "Please add and index at least one source first."
        return

    try:
        handle_user_question(st.session_state.question_input)
    except Exception as exc:
        st.session_state.ask_error = str(exc)


ensure_current_chat_session()
if not START_EMPTY_EACH_RUN:
    _hydrate_sources_from_vector_store()
normalize_indexed_sources_metadata()
if st.session_state.indexed_sources and not st.session_state.suggested_questions:
    refresh_suggested_questions()
process_pending_open_chat()
process_pending_question_action()


def render_answer_panel() -> None:
    show_answer = bool(st.session_state.get("dashboard_answer_visible", False))
    latest_assistant_message = get_latest_assistant_message() if show_answer else None
    if latest_assistant_message:
        st.session_state.latest_answer = str(latest_assistant_message.get("content", "")).strip()
        st.session_state.latest_sources = list(latest_assistant_message.get("sources", []))
        st.session_state.latest_confidence_level = str(
            latest_assistant_message.get("confidence_level", st.session_state.latest_confidence_level)
        ).strip()
        try:
            st.session_state.latest_confidence_score = float(
                latest_assistant_message.get("confidence_score", st.session_state.latest_confidence_score)
            )
        except Exception:
            pass
        st.session_state.latest_original_query = str(
            latest_assistant_message.get("original_query", st.session_state.latest_original_query)
        ).strip()
        st.session_state.latest_effective_query = str(
            latest_assistant_message.get("effective_query", st.session_state.latest_effective_query)
        ).strip()
        st.session_state.latest_rewrote_query = bool(
            latest_assistant_message.get("rewrote_query", st.session_state.latest_rewrote_query)
        )

    with st.container(key="panel_answer", border=True):
        st.markdown(
            f'<div class="row-head"><h4 class="h4">{ui_icon("chat", cls="section-ico")}Answer</h4></div>',
            unsafe_allow_html=True,
        )
        if show_answer and st.session_state.latest_answer:
            top_answer_col, top_conf_col = st.columns([3.2, 1], gap="small")

            with top_answer_col:
                if st.session_state.latest_rewrote_query:
                    original_q = escape(st.session_state.latest_original_query)
                    rewritten_q = escape(st.session_state.latest_effective_query)
                    st.markdown(
                        f"""
<div class="rewrite-info">
  <div class="rewrite-head">✓ Rewritten Query Used</div>
  <div class="rewrite-body">
    <span class="rewrite-label">Original:</span> {original_q}<br/>
    <span class="rewrite-label">Rewritten:</span> {rewritten_q}
  </div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f'<div class="answer-text">{escape(st.session_state.latest_answer)}</div>',
                    unsafe_allow_html=True,
                )

            with top_conf_col:
                level = escape(st.session_state.latest_confidence_level or "Low")
                score = max(0.0, min(1.0, float(st.session_state.latest_confidence_score)))
                score_pct = int(round(score * 100))
                ring_color = "#1fa15c" if score >= 0.8 else ("#f2a92e" if score >= 0.5 else "#d95c90")
                st.markdown(
                    f"""
<div class="confidence-card">
  <div class="confidence-title">Confidence Score</div>
  <div class="confidence-row">
    <div class="confidence-ring" style="background: conic-gradient({ring_color} 0% {score_pct}%, #eef2f8 {score_pct}% 100%);">
      <span>{score_pct}%</span>
    </div>
    <div>
      <div class="confidence-level">{level} Confidence</div>
      <div class="confidence-sub">Answer is supported by retrieved sources.</div>
    </div>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<div class="muted-note">Ask a question to see the answer here.</div>', unsafe_allow_html=True)

        st.markdown(
            f'<div class="row-head" style="margin-top:12px;"><h4 class="h4">{ui_icon("layers", cls="section-ico")}Sources</h4></div>',
            unsafe_allow_html=True,
        )
        if (not show_answer) or (not st.session_state.latest_sources):
            st.markdown('<div class="muted-note">No sources yet.</div>', unsafe_allow_html=True)
        else:
            for source in st.session_state.latest_sources:
                source_name = escape(str(source.get("source_name", source.get("source", "unknown"))))
                page = source.get("page_number", source.get("page", "?"))
                s_type = source_badge(str(source.get("source_type", "pdf")))
                section_title = str(source.get("section_title", "")).strip()
                page_title = str(source.get("page_title", "")).strip()
                source_url = str(source.get("url", "")).strip()
                snippet = escape(str(source.get("text", "")).strip().replace("\n", " "))
                snippet = snippet[:260] + ("..." if len(snippet) > 260 else "")
                if s_type == "PDF":
                    citation_label = f"Page {page}"
                elif s_type == "URL":
                    citation_label = page_title or section_title or source_url or "Web"
                else:
                    citation_label = section_title or "Section"
                st.markdown(
                    f"""
<div class="source-cite">
  <div class="source-cite-head">
    <div class="source-cite-title">{source_name} • {citation_label}</div>
    <span class="page-pill">{s_type}</span>
  </div>
  <div class="source-cite-snippet">{snippet}</div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

        current_feedback = ""
        for message in reversed(st.session_state.messages):
            if str(message.get("role", "")).strip().lower() == "assistant":
                current_feedback = str(message.get("feedback", "")).strip().lower()
                break

        a1, a2, a3 = st.columns([0.35, 0.35, 4.3], gap="small")
        with a1:
            st.markdown('<div class="mini-icon-btn">', unsafe_allow_html=True)
            if st.button("👍", key="answer_like_static", disabled=not (show_answer and bool(st.session_state.latest_answer))):
                set_latest_assistant_feedback("like")
            st.markdown("</div>", unsafe_allow_html=True)
        with a2:
            st.markdown('<div class="mini-icon-btn">', unsafe_allow_html=True)
            if st.button("👎", key="answer_dislike_static", disabled=not (show_answer and bool(st.session_state.latest_answer))):
                set_latest_assistant_feedback("dislike")
            st.markdown("</div>", unsafe_allow_html=True)
        with a3:
            st.markdown('<div class="copy-btn">', unsafe_allow_html=True)
            st.button("📋 Copy Answer", key="copy_answer_static", disabled=not (show_answer and bool(st.session_state.latest_answer)))
            st.markdown("</div>", unsafe_allow_html=True)
        if current_feedback == "like":
            st.markdown('<div class="ok" style="margin-top:8px;">Feedback saved: liked</div>', unsafe_allow_html=True)
        elif current_feedback == "dislike":
            st.markdown('<div class="warn" style="margin-top:8px;">Feedback saved: disliked</div>', unsafe_allow_html=True)


def chat_session_rows(limit: int = 6) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for session in sorted(
        list(st.session_state.chat_sessions),
        key=lambda item: str(item.get("updated_at", "")),
        reverse=True,
    ):
        messages = list(session.get("messages", []))
        if not messages:
            continue
        session_id = str(session.get("id", "")).strip()
        title = str(session.get("title", "")).strip() or "New Chat"
        updated_at = str(session.get("updated_at", "")).strip()
        time_label = relative_time_label(updated_at)

        src_name = "mixed"
        src_type = "CHAT"
        for msg in reversed(messages):
            if str(msg.get("role", "")).strip().lower() != "assistant":
                continue
            srcs = list(msg.get("sources", []))
            if srcs:
                src_name = str(srcs[0].get("source_name", "mixed")).strip() or "mixed"
                src_type = source_badge(str(srcs[0].get("source_type", "chat")))
            break

        rows.append(
            {
                "id": session_id,
                "title": title,
                "source": src_name,
                "source_type": src_type,
                "time": time_label,
                "updated_at": updated_at,
                "messages_count": len(messages),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def recent_chat_rows(limit: int = 6) -> list[dict[str, object]]:
    """Build recent sidebar rows from user messages across all chat sessions."""
    rows: list[dict[str, object]] = []
    sessions = sorted(
        list(st.session_state.chat_sessions),
        key=lambda item: str(item.get("updated_at", "")),
        reverse=True,
    )

    for session in sessions:
        session_id = str(session.get("id", "")).strip()
        if not session_id:
            continue
        session_updated = str(session.get("updated_at", "")).strip()
        messages = list(session.get("messages", []))

        for message in reversed(messages):
            if str(message.get("role", "")).strip().lower() != "user":
                continue
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            created_at = str(message.get("created_at", "")).strip() or session_updated
            rows.append(
                {
                    "id": session_id,
                    "title": content[:60] + ("..." if len(content) > 60 else ""),
                    "time": relative_time_label(created_at),
                    "sort_at": created_at or session_updated,
                }
            )

    rows.sort(key=lambda item: str(item.get("sort_at", "")), reverse=True)
    if rows:
        return rows[:limit]
    return chat_session_rows(limit=limit)


def _conversation_plain_text(messages: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "assistant")).strip().lower()
        label = "User" if role == "user" else "Assistant"
        ts = str(message.get("timestamp", "")).strip()
        content = str(message.get("content", "")).strip()
        lines.append(f"[{ts}] {label}: {content}")
    return "\n\n".join(lines).strip()


def _pdf_text_escape(value: str) -> str:
    text = str(value).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    safe_chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 32 <= code <= 126:
            safe_chars.append(ch)
        elif ch in {"\t"}:
            safe_chars.append(" ")
        else:
            safe_chars.append("?")
    return "".join(safe_chars)


def _conversation_pdf_bytes(messages: list[dict[str, object]]) -> bytes:
    plain_text = _conversation_plain_text(messages) or "No conversation yet."
    lines = [line.strip() for line in plain_text.splitlines() if line.strip()]
    if not lines:
        lines = ["No conversation yet."]

    draw_lines = lines[:70]
    stream_lines = ["BT", "/F1 11 Tf", "50 800 Td", "14 TL", "(Conversation Export) Tj", "T*", "T*"]
    for ln in draw_lines:
        stream_lines.append(f"({_pdf_text_escape(ln[:140])}) Tj")
        stream_lines.append("T*")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >> endobj\n",
        b"4 0 obj << /Length %d >> stream\n%s\nendstream endobj\n" % (len(stream), stream),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode("ascii")
    )
    return bytes(pdf)


def _source_size_bytes(source: dict[str, object]) -> int | None:
    source_type = str(source.get("source_type", "")).strip().lower()
    if source_type not in {"pdf", "text"}:
        return None

    source_name = str(source.get("source_name", "")).strip()
    if not source_name:
        return None

    path = _current_upload_dir() / source_name
    if not path.exists() or not path.is_file():
        return None
    try:
        return int(path.stat().st_size)
    except Exception:
        return None


def _source_size_label(source: dict[str, object]) -> str:
    size_bytes = _source_size_bytes(source)
    if size_bytes is None:
        return "—"
    return _format_bytes(size_bytes)


def _source_updated_label(raw_value: str) -> str:
    raw = str(raw_value or "").strip()
    if not raw:
        return "-"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return raw
    return dt.strftime("%b %d, %Y • %I:%M %p").replace(" 0", " ")


def _source_status_text(source: dict[str, object]) -> str:
    chunks = int(source.get("chunks", 0))
    return "Indexed" if chunks > 0 else "Pending"


def _source_type_stats(sources: list[dict[str, object]]) -> dict[str, int]:
    counts = {"PDF": 0, "URL": 0, "TXT": 0}
    for src in sources:
        key = source_badge(str(src.get("source_type", "pdf")))
        if key in counts:
            counts[key] += 1
    return counts


def _source_last_updated(sources: list[dict[str, object]]) -> tuple[str, str]:
    latest_raw = ""
    for src in sources:
        raw = str(src.get("added_at", "")).strip()
        if raw and raw > latest_raw:
            latest_raw = raw
    if not latest_raw:
        return "-", "-"
    formatted = _source_updated_label(latest_raw)
    if "•" in formatted:
        date_part, time_part = [part.strip() for part in formatted.split("•", 1)]
        return date_part, time_part
    return formatted, "-"


def _backfill_analytics_logs_from_sessions() -> None:
    logs = list(st.session_state.analytics_logs)
    existing_ids = {str(item.get("entry_id", "")).strip() for item in logs}
    existing_fingerprints: set[str] = set()
    for item in logs:
        if not isinstance(item, dict):
            continue
        q = " ".join(str(item.get("question", "")).split()).strip().lower()
        a = " ".join(str(item.get("answer", "")).split()).strip().lower()
        sid = str(item.get("session_id", "")).strip()
        if q and a:
            existing_fingerprints.add(f"{sid}|{q}|{a}")
    added = 0

    for session in list(st.session_state.chat_sessions):
        session_id = str(session.get("id", "")).strip()
        messages = list(session.get("messages", []))
        if not messages:
            continue
        pending_user: dict[str, object] | None = None
        for msg_idx, msg in enumerate(messages):
            role = str(msg.get("role", "")).strip().lower()
            if role == "user":
                pending_user = msg
                continue
            if role != "assistant":
                continue

            question = " ".join(str((pending_user or {}).get("content", "")).split()).strip()
            answer = " ".join(str(msg.get("content", "")).split()).strip()
            if not question or not answer:
                pending_user = None
                continue

            created_at = str(msg.get("created_at", "")).strip() or str(
                (pending_user or {}).get("created_at", "")
            ).strip() or str(session.get("updated_at", "")).strip() or str(session.get("created_at", "")).strip()
            if not created_at:
                created_at = "1970-01-01T00:00:00"
            entry_id = _analytics_turn_id(
                f"{session_id}:{msg_idx}:{created_at}",
                question,
                answer,
            )
            fingerprint = f"{session_id}|{question.lower()}|{answer.lower()}"
            if entry_id in existing_ids:
                pending_user = None
                continue
            if fingerprint in existing_fingerprints:
                pending_user = None
                continue

            sources = list(msg.get("sources", []))
            source_types = [source_badge(str(src.get("source_type", "pdf"))) for src in sources]
            source_names = [
                str(src.get("source_name", src.get("url", "source"))).strip() or "source"
                for src in sources
            ]
            raw_resp = msg.get("response_time_s")
            try:
                response_time_s = float(raw_resp)
            except Exception:
                response_time_s = _estimate_response_seconds(question, answer)

            status = "failed" if (not sources and "couldn't generate an answer" in answer.lower()) else "success"
            logs.append(
                {
                    "entry_id": entry_id,
                    "created_at": created_at,
                    "question": question,
                    "answer": answer,
                    "response_time_s": round(max(0.0, response_time_s), 3),
                    "sources_used": len(source_names),
                    "source_types": source_types,
                    "source_names": source_names,
                    "status": status,
                    "session_id": session_id,
                }
            )
            existing_ids.add(entry_id)
            existing_fingerprints.add(fingerprint)
            added += 1
            pending_user = None

    if added > 0:
        st.session_state.analytics_logs = logs[-4000:]
        st.session_state.logs = list(st.session_state.analytics_logs)
        save_analytics_logs()
        _clean_analytics_logs()


_backfill_analytics_logs_from_sessions()


def _parse_iso_datetime(raw: object) -> datetime | None:
    value = str(raw or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return None


def _estimate_response_seconds(question: str, answer: str) -> float:
    # Deterministic fallback for historical messages without measured latency.
    q_len = len(question.strip())
    a_len = len(answer.strip())
    base = 1.2 + min(3.0, (q_len / 220.0)) + min(2.4, (a_len / 540.0))
    return round(max(0.6, min(8.5, base)), 2)


def _build_analytics_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    logs = list(st.session_state.analytics_logs)
    if not logs:
        return rows

    for entry in logs:
        question = str(entry.get("question", "")).strip()
        answer = str(entry.get("answer", "")).strip()
        if not question and not answer:
            continue

        msg_dt = _parse_iso_datetime(entry.get("created_at")) or datetime.now()
        try:
            response_seconds = float(entry.get("response_time_s", 0.0))
        except Exception:
            response_seconds = _estimate_response_seconds(question, answer)

        src_types = [str(v).strip().upper() for v in list(entry.get("source_types", [])) if str(v).strip()]
        src_names = [str(v).strip() for v in list(entry.get("source_names", [])) if str(v).strip()]

        rows.append(
            {
                "date": msg_dt.date(),
                "datetime": msg_dt,
                "hour": int(msg_dt.hour),
                "weekday": int(msg_dt.weekday()),
                "question": question,
                "answer": answer,
                "response_time_s": max(0.0, response_seconds),
                "source_types": src_types,
                "source_keys": [f"{name.lower()}::{typ.lower()}" for name, typ in zip(src_names, src_types)] or [],
                "source_names": src_names,
                "status": str(entry.get("status", "success")).strip().lower() or "success",
                "session_id": str(entry.get("session_id", "")).strip(),
            }
        )
    return rows


def _source_filter_options() -> list[str]:
    opts = ["All Sources"]
    names: list[str] = []
    for src in list(st.session_state.indexed_sources):
        names.append(str(src.get("source_name", "source")).strip() or "source")
    for row in _build_analytics_rows():
        for nm in list(row.get("source_names", [])):
            clean = str(nm).strip()
            if clean:
                names.append(clean)
    seen: set[str] = set()
    for n in names:
        key = n.strip().lower()
        if key and key not in seen:
            seen.add(key)
            opts.append(n)
    return opts


def _filter_analytics_rows(
    rows: list[dict[str, object]],
    start_date: date,
    end_date: date,
    source_filter: str,
) -> list[dict[str, object]]:
    source_filter_clean = str(source_filter).strip().lower()
    filtered: list[dict[str, object]] = []
    for row in rows:
        row_date = row.get("date")
        if not isinstance(row_date, date):
            continue
        if row_date < start_date or row_date > end_date:
            continue
        if source_filter_clean != "all sources":
            src_names = [str(v).strip().lower() for v in list(row.get("source_names", []))]
            if source_filter_clean not in src_names:
                continue
        filtered.append(row)
    return filtered


def _daterange(start_date: date, end_date: date) -> list[date]:
    if start_date > end_date:
        start_date, end_date = end_date, start_date
    days = (end_date - start_date).days
    return [start_date + timedelta(days=i) for i in range(days + 1)]


def _daily_message_counts(rows: list[dict[str, object]], start_date: date, end_date: date) -> list[tuple[date, int]]:
    counter: Counter[date] = Counter()
    for row in rows:
        row_date = row.get("date")
        if isinstance(row_date, date):
            counter[row_date] += 1
    return [(day, int(counter.get(day, 0))) for day in _daterange(start_date, end_date)]


def _daily_avg_response(rows: list[dict[str, object]], start_date: date, end_date: date) -> list[tuple[date, float]]:
    buckets: dict[date, list[float]] = {}
    for row in rows:
        row_date = row.get("date")
        if not isinstance(row_date, date):
            continue
        val = float(row.get("response_time_s", 0.0))
        buckets.setdefault(row_date, []).append(max(0.0, val))

    points: list[tuple[date, float]] = []
    for day in _daterange(start_date, end_date):
        vals = buckets.get(day, [])
        if vals:
            points.append((day, sum(vals) / len(vals)))
        else:
            points.append((day, 0.0))
    return points


def _format_delta(curr: float, prev: float) -> tuple[str, bool]:
    if prev <= 0:
        if curr <= 0:
            return "0.0%", True
        return "100.0%", True
    diff = ((curr - prev) / prev) * 100.0
    return f"{abs(diff):.1f}%", diff >= 0


def _analytics_summary(filtered_rows: list[dict[str, object]], prev_rows: list[dict[str, object]]) -> dict[str, object]:
    curr_total_messages = len(filtered_rows) * 2
    prev_total_messages = len(prev_rows) * 2

    curr_sessions = len({str(r.get("session_id", "")) for r in filtered_rows if str(r.get("session_id", ""))})
    prev_sessions = len({str(r.get("session_id", "")) for r in prev_rows if str(r.get("session_id", ""))})

    curr_avg_rt = sum(float(r.get("response_time_s", 0.0)) for r in filtered_rows) / max(1, len(filtered_rows))
    prev_avg_rt = sum(float(r.get("response_time_s", 0.0)) for r in prev_rows) / max(1, len(prev_rows))

    curr_sources = len(
        {k for r in filtered_rows for k in list(r.get("source_keys", [])) if str(k).strip()}
    )
    prev_sources = len(
        {k for r in prev_rows for k in list(r.get("source_keys", [])) if str(k).strip()}
    )

    msg_delta, msg_up = _format_delta(float(curr_total_messages), float(prev_total_messages))
    users_delta, users_up = _format_delta(float(curr_sessions), float(prev_sessions))
    rt_delta, rt_up = _format_delta(float(curr_avg_rt), float(prev_avg_rt))
    src_delta, src_up = _format_delta(float(curr_sources), float(prev_sources))

    return {
        "total_messages": curr_total_messages,
        "unique_users": curr_sessions,
        "avg_response_s": curr_avg_rt,
        "sources_used": curr_sources,
        "msg_delta": msg_delta,
        "msg_up": msg_up,
        "users_delta": users_delta,
        "users_up": users_up,
        "rt_delta": rt_delta,
        "rt_up": rt_up,
        "src_delta": src_delta,
        "src_up": src_up,
    }


def _source_type_distribution(rows: list[dict[str, object]]) -> dict[str, int]:
    counts = {"PDF": 0, "TXT": 0, "URL": 0}
    for row in rows:
        for typ in list(row.get("source_types", [])):
            key = str(typ).strip().upper()
            if key in counts:
                counts[key] += 1
    return counts


def _top_sources(rows: list[dict[str, object]], limit: int = 5) -> list[tuple[str, int]]:
    c: Counter[str] = Counter()
    for row in rows:
        for name in list(row.get("source_names", [])):
            clean = str(name).strip()
            if clean:
                c[clean] += 1
    return c.most_common(limit)


def _top_questions(rows: list[dict[str, object]], limit: int = 5) -> list[tuple[str, int]]:
    c: Counter[str] = Counter()
    for row in rows:
        q = str(row.get("question", "")).strip()
        if q:
            c[q] += 1
    return c.most_common(limit)


def _heatmap_cells(rows: list[dict[str, object]]) -> list[list[int]]:
    grid = [[0 for _ in range(24)] for _ in range(7)]
    for row in rows:
        wd = int(row.get("weekday", -1))
        hr = int(row.get("hour", -1))
        if 0 <= wd < 7 and 0 <= hr < 24:
            grid[wd][hr] += 1
    return grid


def _svg_area_chart(
    points: list[float],
    width: int = 880,
    height: int = 220,
    stroke: str = "#f45c9a",
    gradient_id: str = "chartGradient",
    y_max: float | None = None,
) -> str:
    if not points:
        points = [0.0]
    vmax = max(points) if y_max is None else max(y_max, 1.0)
    vmax = max(vmax, 1.0)
    n = len(points)
    pad_x = 24
    pad_y = 16
    inner_w = max(1, width - (pad_x * 2))
    inner_h = max(1, height - (pad_y * 2))
    coords: list[tuple[float, float]] = []
    for idx, val in enumerate(points):
        x = pad_x + ((idx / max(1, n - 1)) * inner_w)
        y = pad_y + (inner_h * (1.0 - (max(0.0, val) / vmax)))
        coords.append((x, y))

    line_path = " ".join(
        f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords)
    )
    area_path = (
        f"M{coords[0][0]:.1f},{height - pad_y:.1f} "
        + " ".join(f"L{x:.1f},{y:.1f}" for x, y in coords)
        + f" L{coords[-1][0]:.1f},{height - pad_y:.1f} Z"
    )
    circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{stroke}" />' for x, y in coords
    )
    grid_lines = "".join(
        f'<line x1="{pad_x}" y1="{pad_y + (inner_h * i / 4):.1f}" x2="{width - pad_x}" y2="{pad_y + (inner_h * i / 4):.1f}" stroke="#f1e8ef" stroke-width="1" />'
        for i in range(5)
    )

    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" preserveAspectRatio="none" aria-hidden="true">
  <defs>
    <linearGradient id="{gradient_id}" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0%" stop-color="{stroke}" stop-opacity="0.35"></stop>
      <stop offset="100%" stop-color="{stroke}" stop-opacity="0.02"></stop>
    </linearGradient>
  </defs>
  {grid_lines}
  <path d="{area_path}" fill="url(#{gradient_id})"></path>
  <path d="{line_path}" stroke="{stroke}" stroke-width="2.2" fill="none"></path>
  {circles}
</svg>
    """


def _analytics_heatmap_html(grid: list[list[int]]) -> str:
    max_val = max((v for row in grid for v in row), default=1)
    rows_html: list[str] = []
    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for wd, row in enumerate(grid):
        cells = []
        for val in row:
            intensity = (val / max_val) if max_val > 0 else 0.0
            alpha = 0.08 + (0.85 * intensity)
            cells.append(f'<span class="hm-cell" style="background: rgba(242, 74, 150, {alpha:.3f});"></span>')
        rows_html.append(
            f'<div class="hm-row"><span class="hm-label">{weekday_labels[wd]}</span><div class="hm-cells">{"".join(cells)}</div></div>'
        )
    return "".join(rows_html)


def _analytics_insights(
    rows: list[dict[str, object]],
    type_counts: dict[str, int],
    avg_response_s: float,
) -> list[str]:
    insights: list[str] = []
    if rows:
        by_hour: Counter[int] = Counter(int(r.get("hour", 0)) for r in rows)
        peak_hour = by_hour.most_common(1)[0][0]
        insights.append(f"Peak usage occurs around {peak_hour:02d}:00.")
    else:
        insights.append("Usage will appear once messages are available.")

    if sum(type_counts.values()) > 0:
        top_type = max(type_counts.items(), key=lambda kv: kv[1])[0]
        insights.append(f"{top_type} sources are used the most in conversations.")

    failures = sum(1 for r in rows if str(r.get("status", "success")).strip().lower() == "failed")
    if failures > 0:
        insights.append(f"{failures} failed response(s) detected in this period.")

    insights.append(f"Average response time is {avg_response_s:.2f}s in the selected range.")
    return insights[:3]


def _auth_req_item(label: str, ok: bool) -> str:
    icon = "✓" if ok else "•"
    cls = "ok" if ok else "pending"
    return f'<div class="auth-req {cls}"><span class="auth-req-ico">{icon}</span><span>{escape(label)}</span></div>'


def render_auth_page() -> None:
    query_auth_mode = _query_param_scalar("auth", str(st.session_state.auth_mode)).strip().lower()
    if query_auth_mode in {"signup", "signin"} and query_auth_mode != st.session_state.auth_mode:
        st.session_state.auth_mode = query_auth_mode

    st.markdown(
        """
<style>
  .st-key-auth_shell {
    max-width: 1180px;
    margin: 34px auto 30px auto;
    padding: 6px 4px 12px;
  }
  .st-key-auth_shell [data-testid="stHorizontalBlock"] {
    align-items: flex-start;
  }
  .st-key-auth_left_panel {
    padding: 8px 14px 0;
  }
  .auth-left-wrap {
    min-height: 0;
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding-top: 8px;
  }
  .auth-left-wrap.signin .auth-scene {
    margin-top: 20px;
    padding-bottom: 24px;
  }
  .auth-left-wrap.signin .auth-scene-wave {
    display: none;
  }
  .auth-left-wrap.signin .auth-feature-row {
    margin-top: 16px;
    position: relative;
    z-index: 7;
  }
  .auth-left-wrap.signin .auth-brand {
    max-width: 720px;
  }
  .auth-left-wrap.signin .auth-art {
    max-width: 580px;
  }
  .auth-left-wrap.signin .auth-art-wrap {
    margin-left: 60px;
  }
  .auth-left-wrap.signin .auth-robot {
    left: -16px;
    top: 242px;
    width: 152px;
    height: 152px;
  }
  .auth-left-wrap.signin .auth-deco-dots.d2 {
    display: none;
  }
  .auth-left-wrap.signin .auth-p {
    max-width: 520px;
  }
  .auth-left-wrap.signin .auth-h1 {
    letter-spacing: -0.018em;
  }
  .auth-brand {
    max-width: 760px;
    width: 100%;
    position: relative;
  }
  .auth-brand-top {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 18px;
  }
  .auth-book-ico {
    width: 52px;
    height: 52px;
    color: #ea4f99;
  }
  .auth-brand-title {
    font-size: 50px;
    font-weight: 850;
    line-height: 0.98;
    color: #13224d;
    letter-spacing: -0.02em;
  }
  .auth-brand-sub {
    font-size: 20px;
    font-weight: 780;
    line-height: 1;
    margin-top: 4px;
    color: #ea4f99;
  }
  .auth-h1 {
    margin: 0;
    font-size: clamp(40px, 2.9vw, 52px);
    line-height: 1.08;
    color: #13224d;
    letter-spacing: -0.022em;
    text-align: center !important;
    white-space: nowrap !important;
    text-wrap: nowrap !important;
    width: max-content;
    max-width: 100%;
    margin-left: auto !important;
    margin-right: auto !important;
  }
  .auth-p {
    margin: 14px auto 0;
    color: #67769c;
    font-size: 18px;
    line-height: 1.5;
    max-width: 560px;
    text-align: center;
  }
  .auth-scene {
    position: relative;
    margin-top: 26px;
    padding-bottom: 200px;
  }
  .auth-scene-wave {
    position: absolute;
    left: -260px;
    right: -220px;
    bottom: -250px;
    height: 340px;
    border-radius: 45% 55% 0 0 / 55% 55% 0 0;
    background: radial-gradient(120% 130% at 30% 40%, rgba(244,121,185,0.14) 0%, rgba(244,121,185,0.10) 40%, rgba(244,121,185,0.06) 65%, rgba(244,121,185,0.02) 100%);
    pointer-events: none;
    z-index: 0;
  }
  .auth-deco-plus,
  .auth-deco-dots {
    position: absolute;
    color: #f3a8cc;
    z-index: 2;
    pointer-events: none;
  }
  .auth-deco-plus {
    font-size: 46px;
    line-height: 1;
    font-weight: 600;
    opacity: 0.9;
  }
  .auth-deco-plus.p1 { top: 10px; right: 66px; }
  .auth-deco-plus.p2 { top: 290px; right: 96px; font-size: 34px; opacity: 0.7; }
  .auth-deco-plus.p3 { top: 430px; right: 35px; font-size: 28px; opacity: 0.65; }
  .auth-deco-dots {
    width: 66px;
    height: 66px;
    display: grid;
    grid-template-columns: repeat(2, 14px);
    grid-auto-rows: 14px;
    gap: 10px;
    opacity: 0.5;
  }
  .auth-deco-dots span {
    display: block;
    width: 11px;
    height: 11px;
    border-radius: 999px;
    background: #f8bfd8;
  }
  .auth-deco-dots.d1 { top: 104px; left: 18px; }
  .auth-deco-dots.d2 { top: 535px; left: 34px; transform: scale(0.8); opacity: 0.45; }
  .auth-robot {
    position: absolute;
    left: -6px;
    top: 250px;
    width: 160px;
    height: 160px;
    border-radius: 50%;
    background: linear-gradient(145deg, #ff61ac 0%, #ea438f 100%);
    box-shadow: 0 16px 30px rgba(233, 70, 149, 0.22);
    z-index: 3;
  }
  .auth-robot::before {
    content: "";
    position: absolute;
    left: 22px;
    right: 22px;
    top: 38px;
    height: 86px;
    border-radius: 42px;
    background: #ffffff;
  }
  .auth-robot::after {
    content: "";
    position: absolute;
    top: -16px;
    left: 44px;
    width: 5px;
    height: 20px;
    border-radius: 6px;
    background: #f4549c;
    box-shadow: 0 -8px 0 2px #f4549c;
  }
  .auth-robot-face {
    position: absolute;
    left: 22px;
    right: 22px;
    top: 38px;
    height: 86px;
    border-radius: 42px;
    z-index: 4;
  }
  .auth-robot-eye {
    position: absolute;
    top: 31px;
    width: 14px;
    height: 22px;
    border-radius: 12px;
    background: #343a69;
  }
  .auth-robot-eye.e1 { left: 38px; }
  .auth-robot-eye.e2 { right: 38px; }
  .auth-robot-mouth {
    position: absolute;
    left: 50%;
    bottom: 20px;
    width: 21px;
    height: 8px;
    border-radius: 10px;
    transform: translateX(-50%);
    background: #f6b7cf;
  }
  .auth-art-wrap {
    position: relative;
    margin-left: 64px;
    z-index: 2;
  }
  .auth-art {
    margin-top: 0;
    border: 1px solid #f1deea;
    border-radius: 28px;
    background: linear-gradient(180deg, rgba(255,255,255,0.97) 0%, rgba(255,247,251,0.95) 100%);
    box-shadow: 0 10px 26px rgba(234, 79, 153, 0.05);
    overflow: hidden;
    max-width: 600px;
  }
  .auth-art-top {
    height: 58px;
    background: linear-gradient(90deg, #ff5aa5 0%, #f44a96 100%);
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 24px;
  }
  .auth-dot {
    width: 12px;
    height: 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.92);
  }
  .auth-art-body {
    padding: 28px 26px 30px;
    position: relative;
    min-height: 336px;
  }
  .auth-bubble {
    display: inline-block;
    background: #fdeaf4;
    border: 1px solid #f8d8e9;
    border-radius: 18px;
    padding: 14px 24px;
    color: #1e2a52;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 26px;
    position: relative;
    z-index: 3;
  }
  .auth-bubble::after {
    content: "";
    position: absolute;
    left: 28px;
    bottom: -10px;
    width: 16px;
    height: 16px;
    background: #fdeaf4;
    border-left: 1px solid #f8d8e9;
    border-bottom: 1px solid #f8d8e9;
    transform: rotate(-35deg);
  }
  .auth-file-grid {
    display: flex;
    align-items: flex-end;
    gap: 16px;
    position: relative;
    z-index: 3;
  }
  .auth-file {
    border: 1px solid #f1dce9;
    border-radius: 14px;
    padding: 12px 12px 14px;
    text-align: center;
    background: #fff;
    font-size: 19px;
    font-weight: 800;
    color: #27325d;
    min-height: 118px;
    width: 30%;
    max-width: 152px;
    display: grid;
    place-items: center;
    box-shadow: 0 6px 14px rgba(50, 54, 90, 0.04);
  }
  .auth-file.pdf .auth-file-ico { color: #ef4f97; }
  .auth-file.txt .auth-file-ico,
  .auth-file.url .auth-file-ico { color: #8a95b3; }
  .auth-file .auth-file-ico {
    width: 34px;
    height: 34px;
    margin-bottom: 8px;
  }
  .auth-file .auth-file-t {
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 0.01em;
  }
  .auth-glow {
    position: absolute;
    right: 86px;
    top: 130px;
    width: 230px;
    height: 230px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(247,153,206,0.24) 0%, rgba(247,153,206,0.16) 42%, rgba(247,153,206,0.04) 78%, rgba(247,153,206,0) 100%);
    z-index: 1;
  }
  .auth-magnifier {
    position: absolute;
    right: -34px;
    bottom: -22px;
    width: 74px;
    height: 74px;
    border: 6px solid #f38cbd;
    border-radius: 50%;
    z-index: 4;
  }
  .auth-magnifier::after {
    content: "";
    position: absolute;
    width: 44px;
    height: 7px;
    border-radius: 8px;
    background: #f38cbd;
    right: -28px;
    bottom: -16px;
    transform: rotate(42deg);
  }
  .st-key-auth_right_card {
    border: 1px solid #ececf2;
    border-radius: 20px;
    padding: 28px 30px 22px;
    background: #fff;
    box-shadow: 0 8px 22px rgba(37, 48, 86, 0.04);
    min-height: 640px;
  }
  .auth-title {
    margin: 0;
    font-size: 48px;
    font-weight: 780;
    line-height: 1.05;
    color: #1a2752;
    letter-spacing: -0.02em;
  }
  .auth-subtitle {
    margin: 10px 0 18px 0;
    color: #7482a6;
    font-size: 16px;
  }
  .auth-switch {
    color: #ea4f99;
    text-decoration: none !important;
    font-weight: 700;
  }
  .auth-field-label {
    display: block;
    margin: 8px 0 6px 0;
    color: #1e2a52;
    font-weight: 760;
    font-size: 17px;
  }
  .st-key-auth_right_card div[data-testid="stTextInput"] [data-baseweb="base-input"] {
    border-radius: 12px !important;
    border: 1px solid #e3e6ef !important;
    min-height: 48px !important;
    background: #fff !important;
    transition: border-color .18s ease, box-shadow .18s ease !important;
  }
  .st-key-auth_right_card div[data-testid="stTextInput"] [data-baseweb="base-input"]:focus-within {
    border-color: #f25aa6 !important;
    box-shadow: 0 0 0 3px rgba(242, 90, 166, 0.14) !important;
  }
  .st-key-auth_right_card div[data-testid="stTextInput"] input {
    font-size: 16px !important;
    color: #243157 !important;
  }
  .st-key-auth_right_card div[data-testid="stTextInput"] input::placeholder {
    color: #8692b1 !important;
  }
  .auth-reqs {
    margin-top: 10px;
    margin-bottom: 12px;
  }
  .auth-req {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 15px;
    margin-bottom: 5px;
  }
  .auth-req.pending {
    color: #7d89ac;
  }
  .auth-req.ok {
    color: #1f8a52;
  }
  .auth-req-ico {
    width: 16px;
    height: 16px;
    border-radius: 999px;
    display: inline-grid;
    place-items: center;
    font-size: 12px;
    background: #ffe4f0;
    color: #e34c95;
    line-height: 1;
  }
  .st-key-auth_submit_wrap div[data-testid="stButton"] > button {
    width: 100% !important;
    min-height: 48px !important;
    border-radius: 10px !important;
    border: 1px solid #f14393 !important;
    background: linear-gradient(90deg, #f83591 0%, #f14d9a 100%) !important;
    color: #fff !important;
    font-size: 17px !important;
    font-weight: 760 !important;
    box-shadow: 0 8px 18px rgba(242, 66, 149, 0.24) !important;
    transition: transform .16s ease, box-shadow .16s ease !important;
  }
  .st-key-auth_submit_wrap div[data-testid="stButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 22px rgba(242, 66, 149, 0.30) !important;
  }
  .auth-or {
    margin: 18px 0 10px;
    color: #8a96b5;
    text-align: center;
    font-size: 14px;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .auth-or::before,
  .auth-or::after {
    content: "";
    flex: 1;
    border-top: 1px solid #e7ebf4;
  }
  .st-key-auth_social_google div[data-testid="stButton"] > button,
  .st-key-auth_social_github div[data-testid="stButton"] > button {
    width: 100% !important;
    min-height: 44px !important;
    border-radius: 10px !important;
    border: 1px solid #e8e8f1 !important;
    background: #fff !important;
    color: #2a355d !important;
    font-size: 16px !important;
    font-weight: 650 !important;
    box-shadow: none !important;
    transition: border-color .16s ease, transform .16s ease !important;
  }
  .st-key-auth_social_google div[data-testid="stButton"] > button:hover,
  .st-key-auth_social_github div[data-testid="stButton"] > button:hover {
    border-color: #f1a9cd !important;
    transform: translateY(-1px);
  }
  .auth-bottom-note {
    margin-top: 12px;
    font-size: 13px;
    color: #7f89a8;
  }
  .auth-remember-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 8px 0 12px;
    gap: 14px;
  }
  .auth-forgot {
    color: #ef3f93;
    text-decoration: none !important;
    font-size: 15px;
    font-weight: 700;
    white-space: nowrap;
  }
  .auth-forgot:visited,
  .auth-forgot:hover,
  .auth-forgot:active {
    color: #ef3f93 !important;
  }
  .st-key-auth_remember_box [data-testid="stCheckbox"] {
    margin-top: 4px;
    margin-bottom: 0;
  }
  .st-key-auth_remember_box [data-testid="stCheckbox"] label p {
    color: #6f7da1 !important;
    font-size: 15px !important;
    font-weight: 600 !important;
  }
  .st-key-auth_remember_box [data-testid="stCheckbox"] input {
    accent-color: #ef4f97;
  }
  .auth-feature-row {
    margin-top: 26px;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 20px;
  }
  .auth-feature {
    display: flex;
    gap: 10px;
    align-items: flex-start;
  }
  .auth-feature-ico {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    border: 1px solid #f2d9e8;
    background: #fff;
    color: #ec4f98;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
  }
  .auth-feature-ico svg {
    width: 18px;
    height: 18px;
  }
  .auth-feature-title {
    margin: 0;
    color: #253056;
    font-size: 16px;
    font-weight: 760;
    line-height: 1.15;
    white-space: nowrap;
  }
  .auth-feature-sub {
    margin: 4px 0 0;
    color: #66739a;
    font-size: 13px;
    line-height: 1.35;
    max-width: 160px;
  }
  @media (max-width: 760px) {
    .st-key-auth_shell {
      max-width: 980px;
      margin-top: 8px;
    }
    .st-key-auth_left_panel {
      padding: 0;
    }
    .auth-left-wrap {
      min-height: 0;
      padding-bottom: 10px;
    }
    .auth-brand-title { font-size: 40px; }
    .auth-brand-sub { font-size: 24px; }
    .auth-h1 { font-size: 44px; white-space: normal; text-align: left; margin-left: 0; margin-right: 0; }
    .auth-p { font-size: 17px; }
    .auth-scene { padding-bottom: 24px; }
    .auth-scene-wave, .auth-robot, .auth-glow, .auth-magnifier, .auth-deco-plus, .auth-deco-dots { display: none; }
    .auth-art-wrap { margin-left: 0; }
    .auth-art { max-width: 100%; border-radius: 20px; }
    .auth-bubble { font-size: 18px; }
    .auth-file { font-size: 16px; min-height: 96px; width: 31%; }
    .auth-file .auth-file-ico { width: 26px; height: 26px; }
    .auth-title { font-size: 40px; }
    .auth-subtitle { font-size: 16px; }
    .auth-feature-row {
      grid-template-columns: 1fr;
      gap: 10px;
      margin-top: 14px;
    }
    .auth-feature-title { font-size: 18px; }
    .auth-feature-sub { font-size: 14px; }
  }
</style>
        """,
        unsafe_allow_html=True,
    )

    mode = str(st.session_state.get("auth_mode", "signup")).strip().lower()
    if mode not in {"signup", "signin"}:
        mode = "signup"
        st.session_state.auth_mode = mode

    if mode == "signin":
        left_title = "Welcome back!"
        left_subtitle = "Sign in to continue managing your knowledge base and get answers smarter."
        left_features = ""
    else:
        left_title = "Create your account"
        left_subtitle = "Join KnowBase Assistant and start exploring your knowledge base."
        left_features = ""

    with st.container(key="auth_shell"):
        left_col, right_col = st.columns([1.03, 1.15], gap="large")

        with left_col:
            with st.container(key="auth_left_panel"):
                st.markdown(
                    f"""
<div class="auth-left-wrap {'signin' if mode == 'signin' else 'signup'}">
  <div class="auth-brand">
    <div class="auth-brand-top">
      <span class="auth-book-ico">{ui_icon("book_open", size=58)}</span>
      <div>
        <div class="auth-brand-title">KnowBase</div>
        <div class="auth-brand-sub">Assistant</div>
      </div>
    </div>
    <div class="auth-h1">{left_title}</div>
    <p class="auth-p">{left_subtitle}</p>
    <div class="auth-scene">
      <div class="auth-scene-wave"></div>
      <div class="auth-deco-dots d1"><span></span><span></span><span></span><span></span></div>
      <div class="auth-deco-dots d2"><span></span><span></span><span></span><span></span></div>
      <div class="auth-deco-plus p1">+</div>
      <div class="auth-deco-plus p2">+</div>
      <div class="auth-deco-plus p3">+</div>
      <div class="auth-robot">
        <div class="auth-robot-face">
          <span class="auth-robot-eye e1"></span>
          <span class="auth-robot-eye e2"></span>
          <span class="auth-robot-mouth"></span>
        </div>
      </div>
      <div class="auth-art-wrap">
        <div class="auth-glow"></div>
        <div class="auth-art">
          <div class="auth-art-top"><span class="auth-dot"></span><span class="auth-dot"></span><span class="auth-dot"></span></div>
          <div class="auth-art-body">
            <div class="auth-bubble">Hello! How can I help you?</div>
            <div class="auth-file-grid">
              <div class="auth-file pdf"><span class="auth-file-ico">{ui_icon("file", size=34)}</span><span class="auth-file-t">PDF</span></div>
              <div class="auth-file txt"><span class="auth-file-ico">{ui_icon("file_text", size=34)}</span><span class="auth-file-t">TXT</span></div>
              <div class="auth-file url"><span class="auth-file-ico">{ui_icon("globe", size=34)}</span><span class="auth-file-t">URL</span></div>
            </div>
            <div class="auth-magnifier"></div>
          </div>
        </div>
      </div>
    </div>
    {left_features}
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

        with right_col:
            with st.container(key="auth_right_card"):
                if st.session_state.auth_error:
                    st.error(st.session_state.auth_error)
                    st.session_state.auth_error = ""
                if st.session_state.auth_notice:
                    st.success(st.session_state.auth_notice)
                    st.session_state.auth_notice = ""

                if mode == "signup":
                    st.markdown('<div class="auth-title">Sign up</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<p class="auth-subtitle">Already have an account? <a class="auth-switch" href="?auth=signin" target="_self">Sign in</a></p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown('<label class="auth-field-label">Full Name</label>', unsafe_allow_html=True)
                    full_name = st.text_input(
                        "Full Name",
                        key="auth_signup_name",
                        label_visibility="collapsed",
                        placeholder="Enter your full name",
                    )
                    st.markdown('<label class="auth-field-label">Email Address</label>', unsafe_allow_html=True)
                    email = st.text_input(
                        "Email Address",
                        key="auth_signup_email",
                        label_visibility="collapsed",
                        placeholder="Enter your email address",
                    )
                    st.markdown('<label class="auth-field-label">Password</label>', unsafe_allow_html=True)
                    password = st.text_input(
                        "Password",
                        key="auth_signup_password",
                        type="password",
                        label_visibility="collapsed",
                        placeholder="Create a password",
                    )
                    st.markdown('<label class="auth-field-label">Confirm Password</label>', unsafe_allow_html=True)
                    confirm_password = st.text_input(
                        "Confirm Password",
                        key="auth_signup_confirm_password",
                        type="password",
                        label_visibility="collapsed",
                        placeholder="Confirm your password",
                    )

                    cond_a, cond_b, cond_c = _password_rule_flags(password)
                    st.markdown(
                        '<div class="auth-reqs">'
                        + _auth_req_item("At least 8 characters", cond_a)
                        + _auth_req_item("Include uppercase and lowercase letters", cond_b)
                        + _auth_req_item("Include a number or special character", cond_c)
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                    with st.container(key="auth_submit_wrap"):
                        submitted = st.button("Create Account", key="auth_signup_submit", use_container_width=True)

                    if submitted:
                        ok, msg = create_user_account(full_name, email, password, confirm_password)
                        if ok:
                            st.session_state.auth_mode = "signin"
                            st.session_state.auth_notice = msg
                            try:
                                st.query_params["auth"] = "signin"
                            except Exception:
                                pass
                        else:
                            st.session_state.auth_error = msg
                        st.rerun()
                else:
                    st.markdown('<div class="auth-title">Log in</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<p class="auth-subtitle">Don\'t have an account? <a class="auth-switch" href="?auth=signup" target="_self">Sign up</a></p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown('<label class="auth-field-label">Email Address</label>', unsafe_allow_html=True)
                    email = st.text_input(
                        "Sign in Email",
                        key="auth_signin_email",
                        label_visibility="collapsed",
                        placeholder="Enter your email address",
                    )
                    st.markdown('<label class="auth-field-label">Password</label>', unsafe_allow_html=True)
                    password = st.text_input(
                        "Sign in Password",
                        key="auth_signin_password",
                        type="password",
                        label_visibility="collapsed",
                        placeholder="Enter your password",
                    )
                    rem_col, forgot_col = st.columns([1, 1], gap="small")
                    with rem_col:
                        with st.container(key="auth_remember_box"):
                            st.checkbox("Remember me", key="auth_remember_me", value=True)
                    with forgot_col:
                        st.markdown(
                            '<div style="text-align:right; margin-top: 12px;"><a class="auth-forgot" href="#" onclick="return false;">Forgot password?</a></div>',
                            unsafe_allow_html=True,
                        )
                    with st.container(key="auth_submit_wrap"):
                        submitted = st.button("Sign In", key="auth_signin_submit", use_container_width=True)
                    if submitted:
                        ok, display_name, msg = authenticate_user_account(email, password)
                        if ok:
                            remember_me = bool(st.session_state.get("auth_remember_me", True))
                            ttl_seconds = AUTH_REMEMBER_TTL_SECONDS if remember_me else AUTH_DEFAULT_TTL_SECONDS
                            session_token = _build_auth_session_token(email, display_name, ttl_seconds)
                            st.session_state.auth_authenticated = True
                            st.session_state.auth_user_email = _normalize_email(email)
                            st.session_state.auth_user_name = display_name
                            st.session_state.auth_session_token = session_token
                            st.session_state.active_user_scope = ""
                            st.session_state.active_page = "dashboard"
                            try:
                                st.query_params["page"] = "dashboard"
                                st.query_params[AUTH_SESSION_PARAM] = session_token
                            except Exception:
                                pass
                            st.rerun()
                        st.session_state.auth_error = msg
                        st.rerun()

                st.markdown(
                    f'<div class="auth-or">{"or continue with" if mode == "signin" else "or sign up with"}</div>',
                    unsafe_allow_html=True,
                )
                g_col, gh_col = st.columns(2, gap="small")
                with g_col:
                    with st.container(key="auth_social_google"):
                        st.button("Google", key="auth_google_btn", use_container_width=True, disabled=True)
                with gh_col:
                    with st.container(key="auth_social_github"):
                        st.button("GitHub", key="auth_github_btn", use_container_width=True, disabled=True)
                if mode == "signin":
                    st.markdown(
                        f'<p class="auth-bottom-note">{ui_icon("lock", size=14)}&nbsp; Secure login powered by industry-standard encryption.</p>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<p class="auth-bottom-note">By signing up, you agree to our <span class="auth-switch">Terms of Service</span>, and <span class="auth-switch">Privacy Policy</span>.</p>',
                        unsafe_allow_html=True,
                    )


st.markdown(
    """
<style>
  :root, html, body {
    color-scheme: light !important;
    font-family: "Inter", "Segoe UI", sans-serif !important;
  }

  [data-testid="stAppViewContainer"] {
    --text-color: #253056 !important;
    --primary-color: #ea5f9a !important;
  }

  html, body, [data-testid="stAppViewContainer"], [data-testid="stAppViewBlockContainer"] {
    color: #253056 !important;
  }

  [data-testid="stMarkdownContainer"],
  [data-testid="stMarkdownContainer"] * {
    opacity: 1 !important;
  }

  [data-testid="stHeader"], #MainMenu, footer {
    visibility: hidden;
    height: 0;
  }

  .stApp {
    background: #f8f9fc;
  }

  [data-testid="stAppViewContainer"],
  [data-testid="stAppViewBlockContainer"],
  .block-container {
    max-width: 100% !important;
    margin: 0 !important;
    padding: 8px 10px 12px !important;
  }

  .st-key-dashboard_shell {
    max-width: 1820px;
    margin: 18px auto 22px auto;
    padding: 12px;
    background: #ffffff;
    border: 1px solid #ececf2;
    border-radius: 14px;
    box-shadow: 0 4px 16px rgba(36, 48, 88, 0.04);
  }

  [data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border: 1px solid #ececf2;
    border-radius: 16px;
    box-shadow: 0 3px 10px rgba(36, 48, 88, 0.04);
    padding: 12px 14px;
  }

  .st-key-left_shell [data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border-radius: 18px;
    padding: 10px 14px 14px;
    position: sticky;
    top: 12px;
  }

  .hero-title-wrap {
    padding-top: 6px;
  }

  .top-actions-wrap {
    padding-top: 6px;
  }

  div[class*="st-key-theme_toggle_wrap_"] .stButton button {
    width: 40px !important;
    min-width: 40px !important;
    max-width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    border-radius: 999px !important;
    border: 1px solid #f2dbe8 !important;
    background: #fff !important;
    color: #6e7aa0 !important;
    font-size: 16px !important;
    font-weight: 760 !important;
    padding: 0 !important;
    box-shadow: 0 1px 0 rgba(45, 57, 93, 0.02) !important;
  }

  div[class*="st-key-theme_toggle_wrap_"] .stButton button:hover {
    border-color: #ecb8d5 !important;
    background: #fff8fc !important;
    color: #253056 !important;
  }

  div[class*="st-key-theme_toggle_wrap_"] .stButton button:focus-visible {
    outline: 0 !important;
    border-color: #ea5f9a !important;
    box-shadow: 0 0 0 3px rgba(234, 95, 154, 0.16) !important;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button {
    min-height: 40px !important;
    height: 40px !important;
    border: 1px solid #ece8f0 !important;
    border-radius: 999px !important;
    background: #ffffff !important;
    color: #2e395d !important;
    font-size: 12px !important;
    font-weight: 760 !important;
    line-height: 1 !important;
    padding: 0 14px 0 10px !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    width: auto !important;
    max-width: 100% !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button::before {
    content: "";
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background:
      radial-gradient(circle at 50% 36%, #cfd5df 0 6px, transparent 7px),
      radial-gradient(ellipse at 50% 74%, #cfd5df 0 9px, transparent 10px),
      #f4f6fa;
    border: 1px solid #eceff4;
    flex: 0 0 auto;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button:hover {
    border-color: #e0d9e8 !important;
    background: #ffffff !important;
    color: #243058 !important;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button:focus-visible {
    outline: 0 !important;
    border-color: #d5cde1 !important;
    box-shadow: 0 0 0 3px rgba(160, 146, 184, 0.18) !important;
  }

  .user-menu-pop {
    padding: 2px 0 8px;
  }

  .user-menu-pop-name {
    color: #253056;
    font-weight: 760;
    font-size: 14px;
    margin-bottom: 2px;
  }

  .user-menu-pop-email {
    color: #7a86a8;
    font-size: 12px;
    margin-bottom: 10px;
  }

  div[class*="st-key-user_menu_wrap_"] .stButton button {
    border-radius: 10px !important;
    min-height: 38px !important;
    border: 1px solid #f2dbe8 !important;
    background: #fff !important;
    color: #2e395d !important;
    font-weight: 700 !important;
  }

  div[class*="st-key-user_menu_wrap_"] .stButton button:hover {
    border-color: #ef8dbf !important;
    color: #ea5f9a !important;
    background: #fff9fc !important;
  }

  /* Dashboard alignment-only refinements */
  .st-key-dashboard_header_row [data-testid="stHorizontalBlock"] {
    align-items: flex-start !important;
  }

  .st-key-dashboard_header_row .hero-title-wrap,
  .st-key-dashboard_header_row .top-actions-wrap {
    padding-top: 0 !important;
    margin-top: 0 !important;
  }

  .st-key-dashboard_stats_row .metric-grid {
    margin-top: 0 !important;
  }

  .st-key-dashboard_stats_row .st-key-panel_top_sources [data-testid="stVerticalBlockBorderWrapper"] {
    margin-top: 0 !important;
  }

  .st-key-dashboard_content_row {
    margin-top: 2px;
  }

  .st-key-sources_header_row [data-testid="stHorizontalBlock"] {
    align-items: flex-start !important;
  }

  .st-key-sources_header_row .hero-title-wrap,
  .st-key-sources_header_row .top-actions-wrap {
    margin-top: 0 !important;
    padding-top: 0 !important;
  }

  .st-key-sources_header_row {
    margin-bottom: 0 !important;
  }

  .st-key-sources_header_row .hero-title-wrap .title {
    margin-bottom: 0 !important;
  }

  .st-key-sources_header_row .hero-title-wrap .subtitle {
    margin-top: 4px !important;
    margin-bottom: 0 !important;
  }

  .st-key-sources_stats_row {
    margin-top: 2px !important;
  }

  .st-key-sources_stats_row [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
  }

  .st-key-sources_right_types [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-sources_right_top_chunks [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-sources_right_storage [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-sources_right_tip [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    padding: 14px 16px !important;
  }

  .st-key-sources_right_top_chunks [data-testid="stVerticalBlockBorderWrapper"] {
    margin-top: 2px;
  }

  .st-key-panel_sources_table {
    margin-top: 12px !important;
  }

  .st-key-panel_sources_table [data-testid="stVerticalBlockBorderWrapper"] {
    padding-top: 10px !important;
  }

  .panel {
    background: #fff;
    border: 1px solid #ececf2;
    border-radius: 18px;
    box-shadow: 0 3px 12px rgba(36, 48, 88, 0.04);
    padding: 16px;
  }

  .brand {
    margin-bottom: 10px;
  }

  .brand-link {
    display: block;
    text-decoration: none !important;
    color: inherit !important;
  }

  .brand-shell {
    display: flex;
    align-items: center;
    gap: 14px;
    background: transparent;
    border: 0;
    border-radius: 0;
    padding: 4px 0 8px 0;
    box-shadow: none;
    margin-bottom: 8px;
  }

  .brand-icon {
    width: 46px;
    height: 46px;
    border-radius: 0;
    display: grid;
    place-items: center;
    background: transparent;
    border: 0;
    color: #ea5f9a;
    font-size: 18px;
  }

  .brand-icon svg {
    width: 44px;
    height: 44px;
  }

  .ui-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    vertical-align: middle;
    line-height: 0;
    color: currentColor;
    flex: 0 0 auto;
  }

  .ui-icon svg {
    width: 100%;
    height: 100%;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.9;
    stroke-linecap: round;
    stroke-linejoin: round;
  }

  .brand-wordmark {
    line-height: 1.05;
  }

  .brand-top {
    margin: 0;
    font-size: 28px;
    line-height: 1;
    font-weight: 800;
    letter-spacing: -0.012em;
    color: #212b4f !important;
  }

  .brand-sub {
    margin-top: 4px;
    font-size: 12px;
    line-height: 1;
    letter-spacing: 0.01em;
    text-transform: none;
    font-weight: 740;
    color: #ea5f9a !important;
  }

  .nav-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 11px;
    border-radius: 12px;
    color: #65708f !important;
    font-size: 13px;
    font-weight: 650;
    border: 1px solid transparent;
    margin-bottom: 3px;
    text-decoration: none !important;
    cursor: pointer;
  }

  .nav-left {
    display: inline-flex;
    align-items: center;
    gap: 10px;
  }

  .nav-ico {
    width: 18px;
    height: 18px;
    color: #7481a3;
  }

  .nav-item.active .nav-ico {
    color: #ea5f9a;
  }

  .soon-pill {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.03em;
    color: #ea5f9a !important;
    background: #ffeef6;
    border: 1px solid #f5d7e6;
    border-radius: 999px;
    padding: 1px 6px;
    line-height: 1.4;
  }

  .nav-item.active {
    background: #fff0f7;
    border-color: #f8d7e7;
    color: #ea5f9a !important;
  }

  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
  }

  .section-title {
    margin: 0;
    font-size: 14px;
    font-weight: 800;
    color: #ea5f9a !important;
  }

  .add-btn {
    border: 1px solid #f6d6e6;
    border-radius: 10px;
    padding: 6px 10px;
    background: #fff0f7;
    color: #de4b8b;
    font-size: 12px;
    font-weight: 700;
  }

  .st-key-panel_sources [data-testid="stPopover"] button {
    border: 1px solid #f2d9e7 !important;
    border-radius: 12px !important;
    background: #fff7fb !important;
    color: #de4b8b !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    padding: 8px 12px !important;
    box-shadow: none !important;
  }

  .st-key-panel_sources [data-testid="stPopover"] button:hover {
    border-color: #ebbcd6 !important;
    background: #fff1f8 !important;
    color: #d74f8f !important;
  }

  div[data-baseweb="popover"] {
    background: transparent !important;
  }

  section[data-testid="stPopoverContent"],
  section[data-testid="stPopoverContent"] > div,
  section[data-testid="stPopoverContent"] [data-testid="stVerticalBlock"],
  section[data-testid="stPopoverContent"] [data-testid="stVerticalBlock"] > div,
  div[data-baseweb="popover"] > div,
  div[data-baseweb="popover"] [data-testid="stVerticalBlock"],
  div[data-baseweb="popover"] [data-testid="stVerticalBlock"] > div {
    background: #fff9fd !important;
    border: 1px solid #f0dce9 !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 28px rgba(54, 28, 66, 0.12) !important;
    color: #2d375b !important;
  }

  section[data-testid="stPopoverContent"] label,
  section[data-testid="stPopoverContent"] p,
  section[data-testid="stPopoverContent"] span,
  section[data-testid="stPopoverContent"] div {
    color: #2d375b !important;
  }

  section[data-testid="stPopoverContent"] [data-testid="stTextInput"] [data-baseweb="base-input"] {
    background: #ffffff !important;
    border: 1px solid #efd8e7 !important;
    border-radius: 12px !important;
  }

  section[data-testid="stPopoverContent"] [data-testid="stFileUploaderDropzone"] {
    background: #ffffff !important;
    border: 1px dashed #efcadf !important;
    border-radius: 12px !important;
  }

  section[data-testid="stPopoverContent"] div[data-testid="stButton"] > button {
    background: #fff2f8 !important;
    color: #de4b8b !important;
    border: 1px solid #f2d6e4 !important;
  }

  .source-card-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    border: 1px solid #f1e2ec;
    border-radius: 12px;
    padding: 10px 12px;
    background: #fff;
    margin-top: 8px;
  }

  .source-card-title {
    margin: 0;
    font-size: 14px;
    line-height: 1.2;
    font-weight: 760;
    color: #2c3658 !important;
    display: block;
    max-width: 100%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .source-card-meta {
    margin-top: 4px;
    font-size: 12px;
    font-weight: 650;
    color: #8d96b0 !important;
  }

  .source-item {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    padding: 10px 0;
    border-top: 1px solid #f6ebf3;
    gap: 8px;
  }

  .source-item:first-of-type {
    border-top: 0;
    padding-top: 2px;
  }

  .source-left {
    display: flex;
    align-items: flex-start;
    gap: 7px;
    min-width: 0;
  }

  .source-card-item .source-left {
    flex: 1;
    min-width: 0;
  }

  .source-card-item .source-left > div {
    flex: 1;
    min-width: 0;
  }

  .source-title {
    margin: 0;
    font-size: 13px;
    font-weight: 700;
    color: #2f395d !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 165px;
  }

  .source-meta {
    margin-top: 2px;
    font-size: 12px;
    color: #8b94ae !important;
    font-weight: 600;
  }

  .pill {
    border-radius: 999px;
    padding: 2px 8px;
    font-size: 10px;
    font-weight: 800;
    background: #ffe7f2;
    color: #d95b93;
    white-space: nowrap;
  }

  .metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 12px;
  }

  .metric-card {
    display: grid;
    grid-template-columns: 44px 1fr;
    gap: 12px;
    align-items: center;
    min-height: 112px;
  }

  .metric-icon {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: #ffeef6;
    border: 1px solid #f9d8e8;
    color: #ea5f9a;
    display: grid;
    place-items: center;
    font-size: 18px;
  }

  .metric-icon .ui-icon {
    width: 20px !important;
    height: 20px !important;
    color: #ea5f9a;
  }

  .metric-label {
    margin: 0;
    font-size: 14px;
    color: #7f8aa9 !important;
    font-weight: 700;
  }

  .metric-value {
    margin: 4px 0 2px;
    font-size: clamp(18px, 1.6vw, 34px);
    line-height: 1.03;
    font-weight: 820;
    color: #273254 !important;
  }

  .metric-sub {
    margin: 0;
    font-size: 13px;
    color: #8f98b3 !important;
    font-weight: 600;
  }

  .title {
    margin: 0;
    font-size: clamp(26px, 2.2vw, 44px) !important;
    line-height: 1.06;
    font-weight: 850;
    letter-spacing: -0.02em;
    color: #212b50 !important;
  }

  .subtitle {
    margin: 6px 0 0;
    font-size: 15px !important;
    font-weight: 620 !important;
    color: #7481a2 !important;
  }

  .section-heading {
    margin: 0 0 16px;
    display: inline-flex;
    align-items: center;
    gap: 14px;
    font-size: 19px !important;
    line-height: 1.2;
    color: #2a3558 !important;
    font-weight: 800 !important;
  }

  .badge-btn button {
    border: 1px solid #f6d5e5 !important;
    border-radius: 12px !important;
    background: #fff4f9 !important;
    color: #de4b8b !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    padding: 8px 12px !important;
  }

  div[data-testid="stButton"] > button {
    border: 1px solid #f6d5e5 !important;
    border-radius: 12px !important;
    background: #fff !important;
    color: #de4b8b !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    padding: 8px 12px !important;
  }

  div[data-testid="stButton"] > button:hover {
    border-color: #efbdd5 !important;
    color: #d74f8f !important;
    background: #ffeef6 !important;
  }

  div[data-testid="stButton"] > button:disabled {
    opacity: 0.7 !important;
    color: #a7afc8 !important;
  }

  .small-btn button {
    border: 1px solid #f2d6e4 !important;
    border-radius: 999px !important;
    background: #fff !important;
    color: #65728f !important;
    font-size: 13px !important;
    font-weight: 750 !important;
    padding: 6px 12px !important;
  }

  .chip-btn button {
    border: 1px solid #f3d8e6 !important;
    border-radius: 999px !important;
    background: #fff5fa !important;
    color: #d95f95 !important;
    font-size: 14px !important;
    font-weight: 760 !important;
    padding: 9px 16px !important;
  }

  .ask-input input {
    border: 0 !important;
    border-radius: 14px !important;
    min-height: 54px !important;
    background: #fff !important;
    color: #2d375b !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding-left: 14px !important;
  }

  div[data-testid="stTextInput"] [data-baseweb="base-input"] {
    background: #fff !important;
    border-radius: 14px !important;
    border: 1px solid #dfe4ef !important;
    box-shadow: none !important;
  }

  div[data-testid="stTextInput"] [data-baseweb="base-input"] > div {
    background: transparent !important;
    box-shadow: none !important;
    border: 0 !important;
  }

  div[data-testid="stTextInput"] [data-baseweb="base-input"]:focus-within {
    border-color: #d7ddea !important;
    box-shadow: 0 0 0 1px #d7ddea !important;
  }

  div[data-testid="stTextInput"] input {
    color: #2d375b !important;
  }

  .send-btn button {
    width: 48px !important;
    height: 48px !important;
    min-height: 48px !important;
    border: 0 !important;
    border-radius: 12px !important;
    background: linear-gradient(180deg, #f489b6 0%, #ec609a 100%) !important;
    color: #fff !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 16px rgba(224, 93, 152, 0.3) !important;
    padding: 0 !important;
  }

  div[data-testid="stButton"] > button[kind="primary"] {
    width: 48px !important;
    height: 48px !important;
    min-height: 48px !important;
    border: 0 !important;
    border-radius: 12px !important;
    background: linear-gradient(180deg, #f489b6 0%, #ec609a 100%) !important;
    color: #fff !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 16px rgba(224, 93, 152, 0.3) !important;
    padding: 0 !important;
  }

  .send-btn div[data-testid="stButton"] {
    display: flex;
    justify-content: flex-end;
  }

  .row-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
  }

  .h4 {
    margin: 0;
    display: inline-flex;
    align-items: center;
    gap: 14px;
    font-size: 20px;
    font-weight: 820;
    color: #2b3659 !important;
  }

  .section-ico {
    width: 20px;
    height: 20px;
    color: #ea5f9a;
    margin-right: 1px;
  }

  .top-icon {
    width: 17px;
    height: 17px;
    color: #2f3a5d;
  }

  .source-type-icon {
    width: 16px;
    height: 16px;
    color: #7985a7;
  }

  .activity-status-icon {
    width: 14px;
    height: 14px;
  }

  .suggest-icon {
    width: 16px;
    height: 16px;
    color: #e9b247;
    margin-right: 6px;
  }

  .view-all {
    color: #e15f98 !important;
    font-size: 12px;
    font-weight: 800;
    white-space: nowrap;
  }

  .view-all-link {
    text-decoration: none !important;
    display: inline-block;
  }

  .top-row {
    margin-bottom: 12px;
    padding-right: 0;
  }

  .top-row:last-child {
    margin-bottom: 0;
  }

  .top-line {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 5px;
    color: #2f3a5d !important;
    font-size: 15px;
    font-weight: 750;
  }

  .top-name {
    min-width: 0;
    flex: 1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .top-pct {
    flex: 0 0 auto;
    font-size: 15px;
    font-weight: 800;
    color: #2f3a5d !important;
  }

  .bar-bg {
    width: calc(100% - 12px);
    margin-right: 12px;
    height: 8px;
    border-radius: 999px;
    background: #f2eff5;
    border: 0;
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #f48ab6 0%, #e95b97 100%);
    max-width: 100%;
  }

  .answer-text {
    color: #2d375b !important;
    font-size: 15px;
    line-height: 1.6;
    font-weight: 600;
    white-space: pre-wrap;
  }

  .source-cite {
    border: 1px solid #efebf1;
    background: #fff;
    border-radius: 12px;
    padding: 10px;
    margin-top: 8px;
  }

  .source-cite-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .source-cite-title {
    font-size: 13px;
    font-weight: 800;
    color: #2f395d !important;
  }

  .source-cite-snippet {
    font-size: 12px;
    margin-top: 4px;
    color: #8b94ae !important;
    line-height: 1.45;
  }

  .page-pill {
    border-radius: 999px;
    padding: 2px 10px;
    background: #ffe7f3;
    color: #dd5d93 !important;
    font-size: 11px;
    font-weight: 800;
    white-space: nowrap;
  }

  .answer-actions {
    margin-top: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .mini-icon-btn button {
    width: 34px !important;
    min-width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    border-radius: 10px !important;
    border: 1px solid #f0d9e7 !important;
    background: #fff !important;
    color: #7d88a8 !important;
    font-size: 15px !important;
    padding: 0 !important;
  }

  .copy-btn button {
    border: 1px solid #f2d6e4 !important;
    border-radius: 12px !important;
    background: #fff6fa !important;
    color: #dd5d93 !important;
    font-size: 13px !important;
    font-weight: 800 !important;
    padding: 7px 14px !important;
  }

  .warn {
    border: 1px solid #f6d6e6;
    background: #fff6fa;
    color: #b85080 !important;
    border-radius: 10px;
    padding: 8px 10px;
    font-size: 13px;
    font-weight: 600;
    margin-top: 8px;
  }

  .ok {
    border: 1px solid #d6efdf;
    background: #f4fdf7;
    color: #2b7b52 !important;
    border-radius: 10px;
    padding: 8px 10px;
    font-size: 13px;
    font-weight: 600;
    margin-top: 8px;
  }

  .muted-note {
    color: #909ab5 !important;
    font-size: 13px;
    font-weight: 600;
  }

  .st-key-phase3_controls [data-testid="stVerticalBlockBorderWrapper"] {
    margin-top: 10px;
    border: 1px solid #eceef5 !important;
    border-radius: 12px !important;
    padding: 8px 10px !important;
    background: #fff !important;
    box-shadow: none !important;
  }

  .st-key-phase3_controls [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    padding: 2px 10px !important;
    display: flex;
    align-items: center;
  }

  .st-key-phase3_controls [data-testid="stHorizontalBlock"] > [data-testid="column"]:not(:last-child) {
    border-right: 1px solid #eceef5;
  }

  .phase3-title {
    margin: 0;
    font-size: 14px;
    font-weight: 780;
    color: #29345a !important;
  }

  .phase3-sub {
    display: none !important;
  }

  .phase3-toggle-wrap [data-testid="stToggle"] {
    margin: 0;
  }

  .phase3-toggle-wrap [data-testid="stWidgetLabel"],
  .phase3-select [data-testid="stWidgetLabel"] {
    display: none;
  }

  .phase3-toggle-wrap [data-baseweb="checkbox"] {
    margin-top: 0 !important;
  }

  .phase3-toggle-wrap [data-baseweb="checkbox"] > label {
    min-height: 22px !important;
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
  }

  .phase3-select [data-baseweb="base-input"],
  .st-key-source_filter_dropdown [data-baseweb="base-input"] {
    min-height: 36px !important;
    border-radius: 10px !important;
    border: 1px solid #dfe4ef !important;
    background: #fff !important;
    box-shadow: none !important;
  }

  .phase3-select [data-baseweb="select"],
  .st-key-source_filter_dropdown [data-baseweb="select"] {
    background: #fff !important;
    border-radius: 10px !important;
  }

  .phase3-select [data-baseweb="popover"],
  .st-key-source_filter_dropdown [data-baseweb="popover"] {
    background: #fff !important;
  }

  .phase3-select input,
  .phase3-select div,
  .phase3-select span,
  .st-key-source_filter_dropdown input,
  .st-key-source_filter_dropdown div,
  .st-key-source_filter_dropdown span {
    color: #2f395d !important;
  }

  .st-key-question_input [data-baseweb="base-input"] {
    border-radius: 12px !important;
    border: 1px solid #dfe4ef !important;
    min-height: 44px !important;
    background: #fff !important;
  }

  .st-key-ask_send_btn button {
    width: 44px !important;
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
    border: 0 !important;
    background: linear-gradient(180deg, #f489b6 0%, #ec609a 100%) !important;
    color: #fff !important;
    font-size: 18px !important;
    font-weight: 800 !important;
    box-shadow: 0 8px 16px rgba(224, 93, 152, 0.3) !important;
    padding: 0 !important;
  }

  .rewrite-info {
    border: 1px solid #d8efdf;
    background: #f5fcf7;
    border-radius: 12px;
    margin-bottom: 10px;
    display: grid;
    grid-template-columns: 160px 1fr;
    overflow: hidden;
  }

  .rewrite-head {
    border-right: 1px solid #d8efdf;
    padding: 10px 12px;
    font-size: 14px;
    color: #1e9159 !important;
    font-weight: 800;
  }

  .rewrite-body {
    padding: 10px 12px;
    color: #2f395d !important;
    font-size: 14px;
    line-height: 1.5;
  }

  .rewrite-label {
    color: #2e9660 !important;
    font-weight: 760;
  }

  .confidence-card {
    border: 1px solid #e8eaf2;
    background: #fff;
    border-radius: 12px;
    padding: 10px;
    min-height: 106px;
  }

  .confidence-title {
    font-size: 14px;
    font-weight: 780;
    color: #2e395d !important;
    margin-bottom: 8px;
  }

  .confidence-row {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .confidence-ring {
    width: 62px;
    height: 62px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
  }

  .confidence-ring span {
    width: 50px;
    height: 50px;
    border-radius: 50%;
    background: #fff;
    display: grid;
    place-items: center;
    font-size: 18px;
    font-weight: 820;
    color: #273254 !important;
  }

  .confidence-level {
    font-size: 13px;
    font-weight: 780;
    color: #1f9059 !important;
  }

  .confidence-sub {
    margin-top: 4px;
    font-size: 12px;
    color: #7d87a8 !important;
    line-height: 1.35;
  }

  .stFileUploader > div {
    border: 1px dashed #f0cedf !important;
    border-radius: 12px !important;
    background: #fff8fc !important;
  }

  [data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #f0cedf !important;
    border-radius: 12px !important;
    background: #fff8fc !important;
  }

  [data-testid="stFileUploaderDropzone"] button {
    background: #ffffff !important;
    color: #2d375b !important;
    border: 1px solid #f0cedf !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: none !important;
  }

  [data-testid="stFileUploaderDropzone"] button:hover {
    background: #fff4f9 !important;
    color: #d74f8f !important;
    border-color: #efbdd5 !important;
  }

  [data-testid="stFileUploaderDropzoneInstructions"],
  [data-testid="stFileUploaderDropzoneInstructions"] span,
  [data-testid="stFileUploaderFileName"] {
    color: #7d88a8 !important;
  }

  [data-testid="stFileUploaderDropzone"] small,
  [data-testid="stFileUploaderDropzone"] p,
  [data-testid="stFileUploaderDropzone"] span {
    color: #7d88a8 !important;
  }

  .st-key-panel_ask [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_top_sources [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_activity [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_recent_chats_right [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_answer [data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #f0dfe9 !important;
    border-radius: 18px !important;
  }

  /* Keep right rail cards perfectly aligned with each other */
  .st-key-panel_top_sources [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_activity [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_recent_chats_right [data-testid="stVerticalBlockBorderWrapper"] {
    width: 100% !important;
    box-sizing: border-box !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
  }

  /* Keep left sidebar cards on one clean vertical line */
  .st-key-panel_sources [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-panel_storage [data-testid="stVerticalBlockBorderWrapper"] {
    width: 100% !important;
    box-sizing: border-box !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
  }

  .activity-item {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    border-top: 1px solid #f6ebf3;
    padding: 11px 0;
  }

  .activity-item:first-of-type {
    border-top: 0;
    padding-top: 2px;
  }

  .activity-left {
    display: flex;
    gap: 8px;
    min-width: 0;
  }

  .activity-icon {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-size: 12px;
    border: 1px solid #f2dbe8;
    background: #fff1f7;
    color: #ea5f9a;
    flex: 0 0 auto;
  }

  .activity-icon.green {
    border-color: #d7efdf;
    background: #effbf3;
    color: #36a56e;
  }

  .activity-title {
    margin: 0;
    font-size: 14px;
    font-weight: 750;
    color: #2f395d !important;
  }

  .activity-sub {
    margin-top: 2px;
    font-size: 12px;
    color: #8b94ae !important;
    font-weight: 650;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 210px;
  }

  .activity-time {
    font-size: 12px;
    color: #8b94ae !important;
    font-weight: 700;
    white-space: nowrap;
  }

  .chat-thread-wrap {
    display: flex;
    flex-direction: column;
    gap: 20px;
    min-height: 560px;
    padding: 6px 0;
  }

  .chat-row {
    display: flex;
    align-items: flex-start;
    gap: 14px;
  }

  .chat-row.user {
    justify-content: flex-end;
  }

  .chat-avatar {
    width: 44px;
    height: 44px;
    border-radius: 999px;
    border: 1px solid #f2dce9;
    background: #fff3f9;
    color: #e75a98;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
  }

  .chat-bubble {
    max-width: 74%;
    border-radius: 16px;
    border: 1px solid #e9ecf4;
    background: #fff;
    color: #2c365d !important;
    padding: 12px 16px;
    box-shadow: 0 2px 10px rgba(37, 50, 90, 0.045);
  }

  .chat-bubble.user {
    background: #fff7fb;
    border-color: #f2d7e5;
  }

  .chat-msg-text {
    margin: 0;
    font-size: 14px;
    line-height: 1.62;
    color: #2c365d !important;
    font-weight: 560;
  }

  .chat-msg-meta {
    margin-top: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #8b95b2 !important;
    font-size: 12px;
    font-weight: 620;
  }

  .chat-source-chips {
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }

  .chat-source-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid #e8eaf2;
    border-radius: 10px;
    padding: 5px 11px;
    font-size: 11.5px;
    font-weight: 620;
    color: #3c4769 !important;
    background: #fcfdff;
  }

  .st-key-panel_chat_thread .stButton > button {
    min-height: 44px !important;
    min-width: 44px !important;
    border-radius: 12px !important;
    border: 1px solid #e7deea !important;
    background: #ffffff !important;
    color: #2f3960 !important;
    font-size: 20px !important;
    box-shadow: none !important;
    margin-top: 2px !important;
  }

  .st-key-panel_chat_thread .stButton > button:hover {
    border-color: #e9cfe1 !important;
    background: #fff7fb !important;
  }

  .chat-controls-row {
    margin-top: 10px;
    border-top: 1px solid #f2e7ee;
    padding-top: 12px;
  }

  .st-key-chat_controls_row [data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #f1cadf !important;
    border-radius: 12px !important;
    padding: 8px 10px !important;
    background: #fff !important;
    box-shadow: none !important;
  }

  .st-key-chat_controls_row [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    padding: 2px 10px !important;
    display: flex;
    align-items: center;
  }

  .st-key-chat_controls_row [data-testid="stHorizontalBlock"] > [data-testid="column"]:not(:last-child) {
    border-right: 1px solid #eceef5;
  }

  .chat-control-title {
    margin: 0;
    color: #2b3659 !important;
    font-size: 14px;
    font-weight: 780;
    line-height: 1.2;
  }

  .chat-control-sub {
    display: none !important;
  }

  .st-key-chat_question_input [data-baseweb="base-input"] {
    border-radius: 12px !important;
    border: 1px solid #dfe4ef !important;
    min-height: 44px !important;
    background: #fff !important;
  }

  .st-key-chat_send_btn button {
    width: 44px !important;
    height: 44px !important;
    min-height: 44px !important;
    border-radius: 12px !important;
    border: 0 !important;
    background: linear-gradient(180deg, #f489b6 0%, #ec609a 100%) !important;
    color: #fff !important;
    font-size: 18px !important;
    font-weight: 800 !important;
    box-shadow: 0 8px 16px rgba(224, 93, 152, 0.3) !important;
    padding: 0 !important;
  }

  .st-key-chat_controls_row [data-baseweb="base-input"] {
    min-height: 34px !important;
    border-radius: 10px !important;
    border: 1px solid #dfe4ef !important;
    background: #fff !important;
    box-shadow: none !important;
  }

  .st-key-panel_chat_compose [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    padding: 10px 12px !important;
  }

  .st-key-chat_controls_row [data-baseweb="select"] {
    background: #fff !important;
    border-radius: 10px !important;
  }

  .st-key-open_chat_btn button {
    justify-content: flex-start !important;
    border: 1px solid #f1dbe8 !important;
    border-radius: 12px !important;
    background: #fff !important;
    color: #2f395d !important;
    font-weight: 700 !important;
    min-height: 38px !important;
  }

  .st-key-open_chat_btn button:hover {
    background: #fff5fa !important;
    border-color: #efbfd6 !important;
    color: #d84f90 !important;
  }

  .chat-list-demo {
    margin-top: 2px;
    max-height: 390px;
    overflow-y: auto;
    padding-right: 4px;
  }

  .chat-list-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 10px;
    border-radius: 12px;
    border: 1px solid transparent;
    margin-bottom: 5px;
    background: #fff;
    text-decoration: none !important;
  }

  .chat-list-item.active {
    background: #fff0f7;
    border-color: #f2d8e6;
    box-shadow: inset 3px 0 0 #ea5f9a;
  }

  .chat-list-icon {
    width: 20px;
    height: 20px;
    border-radius: 999px;
    border: 1px solid #f2dbe8;
    background: #fff4f9;
    color: #d85a92;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
    margin-top: 1px;
  }

  .chat-list-title {
    margin: 0;
    display: block;
    font-size: 14px;
    font-weight: 740;
    color: #2d375c !important;
    line-height: 1.25;
  }

  .chat-list-time {
    margin-top: 3px;
    display: block;
    font-size: 12px;
    font-weight: 650;
    color: #8b95b2 !important;
  }

  .chat-empty-card {
    margin-top: 8px;
    border: 1px solid #f2dfe9;
    border-radius: 14px;
    background: #fff9fc;
    min-height: 210px;
    display: grid;
    place-items: center;
    text-align: center;
    padding: 18px 14px;
  }

  .chat-empty-icon {
    width: 50px;
    height: 50px;
    border-radius: 999px;
    border: 1px solid #e3dceb;
    background: #fff;
    color: #8f99b4;
    display: grid;
    place-items: center;
    margin: 0 auto 12px;
  }

  .chat-empty-title {
    margin: 0;
    font-size: 26px;
    line-height: 1.15;
    color: #aeb7cb !important;
    font-weight: 650;
  }

  .chat-empty-sub {
    margin-top: 8px;
    font-size: 22px;
    line-height: 1.25;
    color: #8f99b4 !important;
    font-weight: 600;
  }

  .chat-center-empty {
    min-height: 560px;
    display: grid;
    place-items: center;
    text-align: center;
    padding: 20px 12px 26px;
  }

  .chat-empty-hero-ico {
    width: 92px;
    height: 92px;
    margin: 0 auto 16px;
    border-radius: 24px;
    background: radial-gradient(circle at 30% 30%, #ff9bc5 0%, #ef5f9c 100%);
    box-shadow: 0 16px 26px rgba(234, 95, 154, 0.25);
    color: #fff;
    display: grid;
    place-items: center;
  }

  .chat-empty-hero-title {
    margin: 0;
    color: #1f2951 !important;
    font-size: clamp(36px, 3vw, 52px);
    line-height: 1.08;
    font-weight: 850;
    letter-spacing: -0.02em;
  }

  .chat-empty-hero-sub {
    margin: 12px auto 0;
    max-width: 520px;
    color: #7782a3 !important;
    font-size: clamp(20px, 1.55vw, 30px);
    line-height: 1.35;
    font-weight: 560;
  }

  .chat-empty-pill {
    margin-top: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 46px;
    padding: 0 22px;
    border: 1px solid #f2dbe8;
    border-radius: 12px;
    background: #fff6fb;
    color: #556185 !important;
    font-size: 17px;
    font-weight: 680;
  }

  .st-key-chat_right_card [data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #f0dfe9 !important;
    border-radius: 16px !important;
  }

  .chat-side-title {
    margin: 0 0 10px;
    font-size: 17px;
    font-weight: 820;
    line-height: 1.2;
    color: #1f2a4d !important;
  }

  .chat-action-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 2px;
  }

  .chat-action-ico {
    width: 20px;
    height: 20px;
    color: #2f395d;
    flex: 0 0 auto;
  }

  .chat-action-ico-danger {
    color: #ef4f93;
  }

  .st-key-chat_right_card_actions [data-testid="stButton"] > button,
  .st-key-chat_right_card_actions [data-testid="stDownloadButton"] > button {
    width: 100% !important;
    min-height: 36px !important;
    height: 36px !important;
    border: 0 !important;
    background: transparent !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    justify-content: flex-start !important;
    padding: 0 !important;
    font-size: 17px !important;
    font-weight: 690 !important;
    letter-spacing: 0 !important;
  }

  .st-key-chat_right_card_actions [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    display: flex;
    align-items: center;
  }

  .st-key-clear_conv_btn button {
    color: #ef4f93 !important;
  }

  .st-key-copy_conv_btn button,
  .st-key-export_pdf_btn button {
    color: #2c365b !important;
  }

  .st-key-clear_conv_btn button:hover,
  .st-key-copy_conv_btn button:hover,
  .st-key-export_pdf_btn button:hover {
    background: transparent !important;
  }

  .st-key-chat_right_card_tip [data-testid="stVerticalBlockBorderWrapper"] {
    background: #fffcf5 !important;
    border-color: #f4e5c7 !important;
  }

  .chat-tip-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 10px;
  }

  .chat-tip-ico {
    width: 18px;
    height: 18px;
    color: #f0ad2b;
  }

  .chat-tip-title {
    margin: 0;
    font-size: 18px;
    font-weight: 800;
    color: #1f2a4d !important;
    line-height: 1.2;
  }

  .chat-tip-text {
    margin: 0;
    font-size: 14px;
    font-weight: 620;
    line-height: 1.55;
    color: #2b3556 !important;
    max-width: 280px;
  }

  .st-key-panel_chat_thread [data-testid="stVerticalBlockBorderWrapper"] {
    border: 0 !important;
    box-shadow: none !important;
    background: transparent !important;
    padding: 0 6px 8px !important;
  }

  .sources-toolbar [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    display: flex;
    align-items: center;
  }

  .sources-table-wrap {
    margin-top: 12px;
    border: 1px solid #f0e3ec;
    border-radius: 14px;
    overflow: hidden;
    background: #fff;
  }

  .sources-table-head,
  .sources-table-row {
    display: grid;
    grid-template-columns: 2.25fr 0.9fr 0.8fr 0.9fr 0.95fr 1.2fr 0.62fr;
    gap: 12px;
    align-items: center;
    padding: 12px 16px;
  }

  .sources-table-head {
    background: #fffafd;
    border-bottom: 1px solid #f2e7ef;
    font-size: 12px;
    font-weight: 760;
    color: #7f8aad !important;
  }

  .sources-table-row {
    border-bottom: 1px solid #f6edf3;
    min-height: 64px;
  }

  .sources-table-row:last-child {
    border-bottom: 0;
  }

  .src-name-main {
    font-size: 14px;
    font-weight: 760;
    color: #2f395d !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .src-name-sub {
    margin-top: 2px;
    font-size: 12px;
    font-weight: 630;
    color: #8d97b2 !important;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 800;
    border: 1px solid #d6efdf;
    color: #23915c !important;
    background: #effaf3;
  }

  .source-side-list {
    margin-top: 2px;
  }

  .source-side-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 0;
    border-top: 1px solid #f5edf3;
  }

  .source-side-row:first-child {
    border-top: 0;
    padding-top: 2px;
  }

  .source-side-name {
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: 14px;
    font-weight: 720;
    color: #2f395d !important;
  }

  .source-side-val {
    font-size: 14px;
    font-weight: 780;
    color: #6f7aa0 !important;
    white-space: nowrap;
  }

  .type-donut-wrap {
    display: flex;
    align-items: center;
    gap: 18px;
    margin-top: 4px;
  }

  .type-donut {
    width: 86px;
    height: 86px;
    border-radius: 50%;
    position: relative;
    flex: 0 0 auto;
  }

  .type-donut::after {
    content: "";
    position: absolute;
    inset: 11px;
    border-radius: 50%;
    background: #fff;
  }

  .type-legend {
    display: flex;
    flex-direction: column;
    gap: 10px;
    width: 100%;
  }

  .type-legend-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .type-legend-left {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }

  .type-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex: 0 0 auto;
  }

  .type-label {
    font-size: 14px;
    font-weight: 760;
    color: #2f395d !important;
  }

  .type-val {
    font-size: 14px;
    font-weight: 780;
    color: #7a85a6 !important;
    white-space: nowrap;
  }

  .source-top-list {
    margin-top: 10px;
  }

  .source-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 0;
  }

  .source-top-name {
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: 15px;
    font-weight: 740;
    color: #2f395d !important;
  }

  .source-top-val {
    font-size: 15px;
    font-weight: 800;
    color: #7a85a6 !important;
  }

  .storage-meter {
    margin-top: 8px;
    width: calc(100% - 2px);
    height: 10px;
    border-radius: 999px;
    background: #f2eff5;
    overflow: hidden;
  }

  .storage-meter-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #f48ab6 0%, #ea5f9a 100%);
  }

  .storage-upgrade-card {
    margin-top: 12px;
    border: 1px solid #f2e4ec;
    border-radius: 12px;
    background: #fff7fc;
    padding: 12px 14px;
  }

  .storage-upgrade-title {
    font-size: 17px;
    font-weight: 800;
    color: #2e395d !important;
  }

  .storage-upgrade-sub {
    margin-top: 4px;
    font-size: 13px;
    font-weight: 640;
    color: #8a94b1 !important;
    line-height: 1.4;
  }

  .storage-upgrade-link {
    margin-top: 8px;
    font-size: 17px;
    font-weight: 800;
    color: #ea5f9a !important;
  }

  .storage-card {
    margin-top: 2px;
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .st-key-panel_storage [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    padding: 14px 16px !important;
  }

  .st-key-panel_storage .section-head h4 {
    font-size: 15px !important;
    font-weight: 800 !important;
    color: #6f7ca1 !important;
    letter-spacing: 0.01em;
  }

  .storage-donut {
    --storage-fill: 0%;
    width: 72px;
    height: 72px;
    border-radius: 50%;
    background: conic-gradient(#ef5b9b var(--storage-fill), #f4dde9 var(--storage-fill) 100%);
    padding: 6px;
    flex: 0 0 auto;
    box-shadow: 0 4px 12px rgba(234, 95, 154, 0.15);
  }

  .storage-donut-inner {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    background: #ffffff;
    display: grid;
    place-items: center;
    font-size: 13px;
    font-weight: 820;
    color: #2f3a61;
    letter-spacing: -0.01em;
  }

  .storage-meta {
    min-width: 0;
  }

  .storage-meta-usage {
    margin: 0;
    font-size: 13px;
    font-weight: 800;
    color: #2f3a61 !important;
    line-height: 1.08;
  }

  .storage-meta-link {
    margin-top: 5px;
    font-size: 12px;
    font-weight: 760;
  }

  .source-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .source-action-link {
    width: 22px;
    height: 22px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 6px;
    color: #7a86a9 !important;
    text-decoration: none !important;
    transition: background-color .14s ease, color .14s ease;
  }

  .source-action-link .ui-icon {
    width: 15px !important;
    height: 15px !important;
  }

  .source-action-link:hover {
    background: #fff5fa;
    color: #e85f9a !important;
  }

  .st-key-upload_header_row [data-testid="stHorizontalBlock"] {
    align-items: flex-start !important;
  }

  .st-key-upload_header_row .hero-title-wrap,
  .st-key-upload_header_row .top-actions-wrap {
    margin-top: 0 !important;
    padding-top: 0 !important;
  }

  .upload-section-title {
    margin: 0 0 10px;
    font-size: 22px;
    font-weight: 820;
    color: #1f2a50 !important;
  }

  .upload-drop-sub {
    margin-top: -2px;
    margin-bottom: 12px;
    font-size: 14px;
    color: #7a85a7 !important;
    font-weight: 620;
  }

  .st-key-upload_dropzone_panel [data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #f2d9e7 !important;
    border-radius: 16px !important;
    background: #fffafd !important;
    padding: 14px 14px 12px !important;
  }

  .st-key-upload_dropzone_panel [data-testid="stFileUploader"] {
    margin-top: 0 !important;
  }

  .st-key-upload_dropzone_panel [data-testid="stFileUploaderDropzone"] {
    min-height: 220px !important;
    border-radius: 14px !important;
    border: 1px dashed #f1b8d5 !important;
    background: #fff8fc !important;
    display: grid !important;
    place-items: center !important;
    padding: 18px !important;
  }

  .st-key-upload_dropzone_panel [data-testid="stFileUploaderDropzone"] button {
    border-radius: 10px !important;
    border: 1px solid #f4b9d7 !important;
    color: #df4f90 !important;
    background: #fff !important;
    font-weight: 800 !important;
  }

  .st-key-upload_dropzone_panel [data-testid="stFileUploaderDropzone"] button:hover {
    background: #fff2f8 !important;
    border-color: #ec9fc4 !important;
    color: #d94b89 !important;
  }

  .st-key-upload_url_panel [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-upload_options_panel [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-upload_queue_panel [data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #f0dfe9 !important;
    border-radius: 14px !important;
  }

  .st-key-upload_options_panel [data-baseweb="base-input"] {
    min-height: 38px !important;
    border-radius: 10px !important;
  }

  .upload-queue-card {
    border: 1px solid #f2e3ed;
    background: #fff;
    border-radius: 12px;
    padding: 10px 12px;
    margin-top: 8px;
  }

  .upload-queue-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .upload-queue-name {
    min-width: 0;
    font-size: 13px;
    font-weight: 740;
    color: #2f395d !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .upload-queue-meta {
    margin-top: 3px;
    font-size: 12px;
    color: #8b95b0 !important;
    font-weight: 620;
  }

  .upload-status-line {
    margin-top: 8px;
    font-size: 13px;
    font-weight: 650;
    color: #6f7ba0 !important;
    border-top: 1px solid #f4e9f0;
    padding-top: 8px;
  }

  .upload-summary-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 4px;
  }

  .upload-summary-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 14px;
    font-weight: 680;
    color: #2f395d !important;
  }

  .upload-summary-label {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }

  .upload-sum-ico {
    width: 18px;
    height: 18px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid transparent;
    flex: 0 0 auto;
  }

  .upload-sum-ico .ui-icon {
    width: 12px !important;
    height: 12px !important;
  }

  .upload-sum-ico.pink {
    color: #f34f9a !important;
    border-color: #f8c6df;
    background: #fff0f7;
  }

  .upload-sum-ico.blue {
    color: #4f83ff !important;
    border-color: #cfe0ff;
    background: #eff5ff;
  }

  .upload-sum-ico.orange {
    color: #f28a3e !important;
    border-color: #ffdcbc;
    background: #fff6ec;
  }

  .upload-sum-ico.green {
    color: #2db56f !important;
    border-color: #cdeedb;
    background: #effbf4;
  }

  .upload-sum-ico.red {
    color: #ef5e76 !important;
    border-color: #ffd3dc;
    background: #fff1f4;
  }

  .upload-summary-row .val {
    color: #6f7aa0 !important;
    font-weight: 780;
    white-space: nowrap;
  }

  .upload-mini-list {
    margin-top: 2px;
  }

  .upload-mini-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    border-top: 1px solid #f5edf3;
    padding: 9px 0;
  }

  .upload-mini-item:first-child {
    border-top: 0;
    padding-top: 2px;
  }

  .upload-mini-name {
    min-width: 0;
    font-size: 13px;
    font-weight: 720;
    color: #2f395d !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .upload-mini-name.with-icon {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .upload-mini-name.with-icon .ui-icon {
    width: 15px !important;
    height: 15px !important;
  }

  .upload-mini-name.with-icon.icon-pdf .ui-icon {
    color: #ff4f99 !important;
  }

  .upload-mini-name.with-icon.icon-txt .ui-icon {
    color: #46b66f !important;
  }

  .upload-mini-name.with-icon.icon-url .ui-icon {
    color: #4f83ff !important;
  }

  .upload-mini-name.with-icon.icon-bag .ui-icon {
    color: #ef62a0 !important;
  }

  .upload-mini-time {
    font-size: 12px;
    color: #8e99b4 !important;
    white-space: nowrap;
    font-weight: 700;
  }

  .upload-empty-ico {
    width: 52px;
    height: 52px;
    border-radius: 999px;
    border: 1px solid #e8dde8;
    background: #fff;
    color: #a6b0c8;
    display: grid;
    place-items: center;
    margin: 0 auto 12px;
  }

  .st-key-analytics_header_row [data-testid="stHorizontalBlock"] {
    align-items: flex-start !important;
  }

  .st-key-analytics_toolbar [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    display: flex;
    align-items: center;
  }

  .st-key-analytics_toolbar [data-testid="stHorizontalBlock"] {
    align-items: flex-end !important;
  }

  .analytics-filter-label {
    font-size: 12px;
    color: #8e98b4 !important;
    font-weight: 700;
    margin-bottom: 6px;
  }

  .st-key-analytics_toolbar [data-baseweb="base-input"],
  .st-key-analytics_toolbar [data-baseweb="select"] {
    border-radius: 12px !important;
    min-height: 40px !important;
  }

  .analytics-metric-card {
    border: 1px solid #ece3ec;
    border-radius: 14px;
    background: #fff;
    padding: 14px 16px;
    display: grid;
    grid-template-columns: 56px 1fr;
    gap: 12px;
    min-height: 108px;
  }

  .analytics-metric-ico {
    width: 56px;
    height: 56px;
    border-radius: 50%;
    border: 1px solid #f6ddea;
    background: #fff2f8;
    color: #ef5a99;
    display: grid;
    place-items: center;
  }

  .analytics-metric-ico .ui-icon {
    width: 26px !important;
    height: 26px !important;
  }

  .analytics-metric-title {
    margin: 0;
    font-size: 14px;
    color: #7280a3 !important;
    font-weight: 760;
  }

  .analytics-metric-value {
    margin: 4px 0 0;
    font-size: 35px;
    line-height: 1;
    color: #1f2b55 !important;
    font-weight: 820;
    letter-spacing: -0.02em;
  }

  .analytics-metric-sub {
    margin-top: 6px;
    font-size: 13px;
    font-weight: 720;
    color: #7a86aa !important;
  }

  .analytics-metric-sub.up {
    color: #7a86aa !important;
  }

  .analytics-metric-sub.down-good {
    color: #1f9f63 !important;
  }

  .analytics-card-title {
    margin: 0;
    font-size: 30px;
    line-height: 1.1;
    font-weight: 820;
    color: #1f2b55 !important;
  }

  .analytics-card-sub {
    margin-top: 8px;
    font-size: 14px;
    color: #7482a6 !important;
    font-weight: 650;
  }

  .analytics-chart-card,
  .analytics-side-card {
    border: 1px solid #ece3ec;
    border-radius: 14px;
    background: #fff;
    padding: 14px 16px;
    overflow: hidden;
  }

  .st-key-analytics_usage_chart {
    margin-top: 0 !important;
  }

  .st-key-analytics_source_types {
    margin-top: 8px !important;
  }

  .st-key-analytics_top_sources,
  .st-key-analytics_heatmap {
    margin-top: 14px !important;
  }

  .st-key-analytics_lower_row {
    margin-top: 14px !important;
  }

  .st-key-analytics_right_rail {
    padding-left: 4px;
  }

  .st-key-analytics_usage_chart .analytics-chart-card {
    min-height: 418px;
  }

  .analytics-card-short {
    min-height: 306px;
  }

  .analytics-card-top-questions {
    min-height: 0;
  }

  .analytics-table.analytics-table-questions {
    margin-top: 10px;
    padding: 0 2px;
  }

  .analytics-table.analytics-table-questions .analytics-table-row {
    padding: 12px 0;
    border-top-color: #f2e8f0;
  }

  .analytics-table.analytics-table-questions .analytics-table-row:first-child {
    padding-top: 6px;
  }

  .analytics-card-medium {
    min-height: 326px;
  }

  .analytics-card-insights {
    min-height: 326px;
  }

  .analytics-side-card.top-sources {
    min-height: 272px;
  }

  .analytics-side-card.heatmap {
    min-height: 350px;
  }

  .analytics-chart-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 8px;
  }

  .analytics-chart-title {
    margin: 0;
    font-size: 18px;
    color: #24315a !important;
    font-weight: 800;
  }

  .analytics-subhead {
    font-size: 12px;
    color: #8f9bb8 !important;
    font-weight: 760;
    white-space: nowrap;
  }

  .analytics-xlabels {
    margin-top: 4px;
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    color: #8090b1 !important;
    font-weight: 700;
  }

  .analytics-donut-wrap {
    display: flex;
    align-items: center;
    gap: 16px;
    margin-top: 8px;
  }

  .analytics-donut {
    width: 128px;
    height: 128px;
    border-radius: 50%;
    position: relative;
    flex: 0 0 auto;
  }

  .analytics-donut::after {
    content: "";
    position: absolute;
    inset: 18px;
    border-radius: 50%;
    background: #fff;
  }

  .analytics-donut-legend {
    display: flex;
    flex-direction: column;
    gap: 11px;
    width: 100%;
  }

  .analytics-donut-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 15px;
    font-weight: 720;
    color: #2d395f !important;
  }

  .analytics-donut-left {
    display: inline-flex;
    align-items: center;
    gap: 10px;
  }

  .analytics-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    flex: 0 0 auto;
  }

  .analytics-table {
    margin-top: 6px;
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
    padding: 0 6px;
  }

  .analytics-table-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    border-top: 1px solid #f4ecf3;
    padding: 10px 0;
    min-width: 0;
  }

  .analytics-table-row:first-child {
    border-top: 0;
    padding-top: 2px;
  }

  .analytics-table-name {
    flex: 1 1 auto;
    display: block;
    min-width: 0;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: break-word;
    line-height: 1.35;
    padding-right: 8px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    font-size: 14px;
    color: #28355c !important;
    font-weight: 720;
  }

  .analytics-table-val {
    font-size: 14px;
    color: #7380a3 !important;
    font-weight: 780;
    white-space: nowrap;
    flex: 0 0 auto;
    min-width: 20px;
    text-align: right;
  }

  .analytics-insight-item {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    border-top: 1px solid #f4ecf3;
    padding: 12px 0;
    min-width: 0;
  }

  .analytics-insight-item:first-child {
    border-top: 0;
    padding-top: 2px;
  }

  .analytics-insight-ico {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    background: #eff7f2;
    color: #2fa66a;
    border: 1px solid #d4ebdd;
    flex: 0 0 auto;
  }

  .analytics-insight-ico.blue {
    color: #4f83ff;
    background: #eef4ff;
    border-color: #d6e3ff;
  }

  .analytics-insight-ico.purple {
    color: #9a68d8;
    background: #f5effd;
    border-color: #e6d9fa;
  }

  .analytics-insight-text {
    min-width: 0;
    overflow-wrap: anywhere;
    word-break: break-word;
    font-size: 14px;
    line-height: 1.45;
    color: #60709a !important;
    font-weight: 650;
  }

  .analytics-heat-wrap {
    margin-top: 8px;
  }

  .hm-row {
    display: grid;
    grid-template-columns: 30px 1fr;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
  }

  .hm-label {
    font-size: 12px;
    color: #8b97b5 !important;
    font-weight: 680;
  }

  .hm-cells {
    display: grid;
    grid-template-columns: repeat(24, minmax(0, 1fr));
    gap: 4px;
  }

  .hm-cell {
    display: block;
    height: 16px;
    border-radius: 3px;
    border: 1px solid #f3e4ee;
  }

  .hm-hours {
    margin-top: 8px;
    margin-left: 38px;
    display: flex;
    justify-content: space-between;
    color: #8d9ab7 !important;
    font-size: 12px;
    font-weight: 700;
  }

  .hm-scale {
    margin-top: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    color: #8996b3 !important;
    font-size: 12px;
    font-weight: 700;
  }

  .hm-bar {
    flex: 1;
    height: 11px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(242,74,150,0.1) 0%, rgba(242,74,150,0.9) 100%);
    border: 1px solid #f2d9e8;
  }

  .settings-card-head {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
  }

  .settings-card-icon {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    border: 1px solid #f7ddea;
    background: #fff2f8;
    color: #ea5f9a;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
  }

  .settings-card-title {
    margin: 0;
    font-size: 21px;
    line-height: 1;
    color: #202d58 !important;
    font-weight: 820;
    letter-spacing: -0.01em;
  }

  .settings-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 4px 2px;
  }

  .settings-row + .settings-row {
    border-top: 1px solid #f2ebf2;
    padding-top: 16px;
    margin-top: 12px;
  }

  .settings-row-title {
    margin: 0;
    color: #23305a !important;
    font-size: 17px;
    font-weight: 800;
    line-height: 1.2;
  }

  .settings-row-sub {
    margin-top: 5px;
    color: #707ea2 !important;
    font-size: 14px;
    font-weight: 640;
    line-height: 1.4;
  }

  .st-key-settings_dark_btn button {
    border: 1px solid #e9e2ee !important;
    border-radius: 16px !important;
    background: #fff !important;
    color: #26335b !important;
    font-size: 15px !important;
    font-weight: 760 !important;
    min-height: 46px !important;
    padding: 0 14px !important;
  }

  .st-key-settings_clear_all_btn button {
    border: 1px solid #f4d4e5 !important;
    border-radius: 14px !important;
    background: #fff !important;
    color: #ea5f9a !important;
    font-size: 15px !important;
    font-weight: 780 !important;
    min-height: 46px !important;
    padding: 0 22px !important;
  }

  .st-key-settings_card_general [data-baseweb="base-input"],
  .st-key-settings_card_general [data-baseweb="select"],
  .st-key-settings_card_general [data-baseweb="popover"] {
    border-radius: 12px !important;
    min-height: 42px !important;
  }

  .st-key-settings_card_chat,
  .st-key-settings_card_data,
  .st-key-settings_card_about {
    margin-top: 6px !important;
  }

  .st-key-settings_card_chat [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-settings_card_data [data-testid="stVerticalBlockBorderWrapper"],
  .st-key-settings_card_about [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    border-color: #ebe4ef !important;
    padding: 18px 18px 16px !important;
    box-shadow: 0 2px 8px rgba(36, 48, 88, 0.03) !important;
    background: #ffffff !important;
  }

  @media (max-width: 1200px) {
    .metric-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .st-key-phase3_controls [data-testid="stHorizontalBlock"] {
      flex-wrap: wrap;
    }

    .chat-msg-text {
      font-size: 14px;
    }

    .chat-msg-meta,
    .chat-source-chip {
      font-size: 11px;
    }

    .st-key-upload_dropzone_panel [data-testid="stFileUploaderDropzone"] {
      min-height: 170px !important;
    }
  }
</style>
    """,
    unsafe_allow_html=True,
)

if bool(st.session_state.settings_dark_mode):
    st.markdown(
        """
<style>
  :root, html, body {
    color-scheme: dark !important;
  }

  .stApp {
    background: #0e1420 !important;
  }

  .st-key-dashboard_shell {
    background: #111a2a !important;
    border-color: #25324b !important;
    box-shadow: none !important;
  }

  [data-testid="stVerticalBlockBorderWrapper"] {
    background: #141f31 !important;
    border-color: #2a3955 !important;
    box-shadow: none !important;
  }

  .st-key-left_shell [data-testid="stVerticalBlockBorderWrapper"] {
    background: #101828 !important;
    border-color: #27354f !important;
  }

  .title, .h4, .section-title, .brand-top,
  .settings-row-title, .analytics-chart-title,
  .analytics-metric-value, .analytics-table-name,
  .chat-msg-text, .source-title, .upload-queue-name {
    color: #eaf0ff !important;
  }

  .subtitle, .muted-note, .source-meta, .brand-sub,
  .settings-row-sub, .analytics-metric-title,
  .analytics-metric-sub, .analytics-table-val,
  .analytics-insight-text, .chat-msg-meta, .upload-mini-time {
    color: #a8b4d2 !important;
  }

  .nav-item {
    color: #a8b4d2 !important;
  }

  .nav-ico {
    color: #8fa0c4 !important;
  }

  .nav-item.active {
    background: #2a1f33 !important;
    border-color: #50344f !important;
    color: #ff86be !important;
  }

  .nav-item.active .nav-ico {
    color: #ff86be !important;
  }

  [data-baseweb="base-input"],
  [data-baseweb="select"],
  [data-baseweb="popover"] {
    background: #111b2d !important;
    border-color: #2b3a56 !important;
    color: #eaf0ff !important;
  }

  input, textarea, [data-baseweb="select"] * {
    color: #eaf0ff !important;
  }

  .settings-card-icon, .analytics-metric-ico {
    background: #2a2438 !important;
    border-color: #4c3955 !important;
    color: #ff76b5 !important;
  }

  .storage-donut {
    background: conic-gradient(#ef5b9b var(--storage-fill), #2f3f5d var(--storage-fill) 100%) !important;
  }

  .storage-donut-inner {
    background: #172338 !important;
    color: #f2f6ff !important;
  }

  .storage-meta-usage {
    color: #eaf0ff !important;
  }

  .st-key-panel_chat_thread .stButton > button {
    background: #172338 !important;
    border-color: #324362 !important;
    color: #eaf0ff !important;
  }

  .st-key-panel_chat_thread .stButton > button:hover {
    background: #1e2c45 !important;
    border-color: #3b4f73 !important;
  }

  .st-key-chat_right_card_tip [data-testid="stVerticalBlockBorderWrapper"] {
    background: #182335 !important;
    border-color: #334560 !important;
  }

  .chat-tip-title,
  .chat-side-title {
    color: #eaf0ff !important;
  }

  .chat-tip-text {
    color: #b8c4df !important;
  }

  .chat-action-ico {
    color: #c3d0ec !important;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button {
    background: #111b2d !important;
    border-color: #30415f !important;
    color: #eaf0ff !important;
  }

  div[class*="st-key-user_menu_wrap_"] [data-testid="stPopover"] > button::before {
    background:
      radial-gradient(circle at 50% 36%, #9ca8bf 0 6px, transparent 7px),
      radial-gradient(ellipse at 50% 74%, #9ca8bf 0 9px, transparent 10px),
      #1d2a42;
    border-color: #344766;
  }

  .hm-cell {
    border-color: #31415f !important;
  }

  .hm-bar {
    border-color: #4c5f86 !important;
    background: linear-gradient(90deg, rgba(242,74,150,0.25) 0%, rgba(242,74,150,0.95) 100%) !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
<style>
  .stApp {
    background: #f5f7fb !important;
  }

  .st-key-dashboard_shell {
    background: #ffffff !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )

if not bool(st.session_state.get("auth_authenticated", False)):
    render_auth_page()
    st.stop()

user_display_name = _resolve_user_display_name()

with st.container(key="dashboard_shell"):
    left_col, right_col = st.columns([1.18, 4.82], gap="small")

    with left_col:
        with st.container(key="left_shell", border=True):
            st.markdown(
                f"""
<div class="brand">
  <a class="brand-link" href="{app_href(page='dashboard')}" target="_self">
  <div class="brand-shell">
  <div class="brand-icon">
    <svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M7 13h18.5c5.6 0 10.2 4.6 10.2 10.2v29.3c-2.5-2.2-5.9-3.6-9.6-3.6H7V13z" stroke="#EA5F9A" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M57 13H38.5c-5.6 0-10.2 4.6-10.2 10.2v29.3c2.5-2.2 5.9-3.6 9.6-3.6H57V13z" stroke="#EA5F9A" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M32 13v36" stroke="#EA5F9A" stroke-width="3.2" stroke-linecap="round"/>
    </svg>
  </div>
  <div class="brand-wordmark">
    <div class="brand-top">KnowBase</div>
    <div class="brand-sub">Assistant</div>
  </div>
</div>
  </a>
</div>

<a class="nav-item {'active' if st.session_state.active_page == 'dashboard' else ''}" href="{app_href(page='dashboard')}" target="_self"><span class="nav-left">{ui_icon("home", cls="nav-ico")}Dashboard</span></a>
<a class="nav-item {'active' if st.session_state.active_page == 'chat' else ''}" href="{app_href(page='chat')}" target="_self"><span class="nav-left">{ui_icon("chat", cls="nav-ico")}Chat</span></a>
<a class="nav-item {'active' if st.session_state.active_page == 'sources' else ''}" href="{app_href(page='sources')}" target="_self"><span class="nav-left">{ui_icon("file", cls="nav-ico")}Sources</span></a>
<a class="nav-item {'active' if st.session_state.active_page == 'upload' else ''}" href="{app_href(page='upload')}" target="_self"><span class="nav-left">{ui_icon("upload", cls="nav-ico")}Upload</span></a>
<a class="nav-item {'active' if st.session_state.active_page == 'analytics' else ''}" href="{app_href(page='analytics')}" target="_self"><span class="nav-left">{ui_icon("bar_chart", cls="nav-ico")}Analytics</span></a>
<a class="nav-item {'active' if st.session_state.active_page == 'settings' else ''}" href="{app_href(page='settings')}" target="_self"><span class="nav-left">{ui_icon("settings", cls="nav-ico")}Settings</span></a>
                """,
                unsafe_allow_html=True,
            )

            with st.container(key="panel_sources", border=True):
                if st.session_state.active_page in {"chat", "sources", "upload", "analytics"}:
                    sh_l, sh_r = st.columns([2.2, 1], gap="small")
                    with sh_l:
                        st.markdown(
                            '<h4 class="section-title" style="margin-top:8px;">Recent Chats</h4>',
                            unsafe_allow_html=True,
                        )
                    with sh_r:
                        st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                        if st.button("+ New Chat", key="left_new_chat"):
                            start_new_chat_and_go_to_chat()
                        st.markdown("</div>", unsafe_allow_html=True)

                    left_chat_rows = recent_chat_rows(limit=50)
                    if not left_chat_rows:
                        st.markdown(
                            f"""
<div class="chat-empty-card">
  <div>
    <div class="chat-empty-icon">{ui_icon("chat", size=24)}</div>
    <div class="chat-empty-title">No recent chats yet.</div>
    <div class="chat-empty-sub">Start a new conversation!</div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        active_chat_id = str(st.session_state.current_chat_id or "").strip()
                        active_row_marked = False
                        st.markdown('<div class="chat-list-demo">', unsafe_allow_html=True)
                        for row in left_chat_rows:
                            row_id_raw = str(row.get("id", ""))
                            row_id = escape(row_id_raw)
                            row_title = escape(str(row.get("title", "New Chat")))
                            row_time = escape(str(row.get("time", "just now")))
                            is_active = False
                            if row_id_raw == active_chat_id and not active_row_marked:
                                is_active = True
                                active_row_marked = True
                            st.markdown(
                                f"""
<a class="chat-list-item {'active' if is_active else ''}" href="{app_href(page='chat', open_chat=row_id_raw)}" target="_self">
  <span class="chat-list-icon">{ui_icon("chat", size=12)}</span>
  <span>
    <span class="chat-list-title">{row_title}</span>
    <span class="chat-list-time">{row_time}</span>
  </span>
</a>
                                """,
                                unsafe_allow_html=True,
                            )
                        st.markdown("</div>", unsafe_allow_html=True)
                    latest_chat_id = ""
                    for session in sorted(
                        list(st.session_state.chat_sessions),
                        key=lambda item: str(item.get("updated_at", "")),
                        reverse=True,
                    ):
                        session_id = str(session.get("id", "")).strip()
                        if not session_id:
                            continue
                        if list(session.get("messages", [])):
                            latest_chat_id = session_id
                            break
                        if not latest_chat_id:
                            latest_chat_id = session_id
                    view_all_href = app_href(page="chat")
                    if latest_chat_id:
                        view_all_href = app_href(page="chat", open_chat=latest_chat_id)
                    st.markdown(
                        f'<a class="view-all view-all-link" style="margin-top:10px;" href="{view_all_href}" target="_self">View all chats →</a>',
                        unsafe_allow_html=True,
                    )
                else:
                    sh_l, sh_r = st.columns([2.2, 1], gap="small")
                    with sh_l:
                        st.markdown(
                            '<h4 class="section-title" style="margin-top:8px;">Knowledge Sources</h4>',
                            unsafe_allow_html=True,
                        )
                    with sh_r:
                        st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                        with st.popover("+ Add New", use_container_width=True):
                            upload_candidate = st.file_uploader(
                                "Upload PDF/TXT",
                                type=["pdf", "txt"],
                                accept_multiple_files=False,
                                key="sidebar_source_uploader",
                            )
                            if st.button("Index file", key="sidebar_index_file_btn", use_container_width=True):
                                try:
                                    if upload_candidate is None:
                                        st.session_state.upload_error = "Please choose a PDF or TXT file first."
                                    else:
                                        fname = upload_candidate.name.lower()
                                        if fname.endswith(".pdf"):
                                            _, notice = ingest_uploaded_pdf(upload_candidate)
                                            st.session_state.upload_notice = notice
                                        elif fname.endswith(".txt"):
                                            _, notice = ingest_uploaded_text(upload_candidate)
                                            st.session_state.upload_notice = notice
                                        else:
                                            st.session_state.upload_error = "Unsupported file type."
                                except Exception as exc:
                                    st.session_state.upload_error = str(exc)
                                st.rerun()

                            url_value = st.text_input(
                                "Add URL source",
                                key="sidebar_url_input",
                                placeholder="https://example.com",
                            )
                            if st.button("Ingest URL", key="sidebar_ingest_url_btn", use_container_width=True):
                                try:
                                    _, notice = ingest_url_source(url_value)
                                    st.session_state.upload_notice = notice
                                except Exception as exc:
                                    st.session_state.upload_error = str(exc)
                                st.rerun()
                        st.markdown("</div>", unsafe_allow_html=True)

                    if st.session_state.upload_error:
                        st.markdown(f'<div class="warn">{escape(st.session_state.upload_error)}</div>', unsafe_allow_html=True)
                        st.session_state.upload_error = ""
                    elif st.session_state.upload_notice:
                        st.markdown(f'<div class="ok">{escape(st.session_state.upload_notice)}</div>', unsafe_allow_html=True)
                        st.session_state.upload_notice = ""

                    indexed = list(st.session_state.indexed_sources)
                    if not indexed:
                        st.markdown('<div class="muted-note">No sources indexed yet.</div>', unsafe_allow_html=True)
                    else:
                        for src in indexed[:6]:
                            src_type = source_badge(str(src.get("source_type", "pdf")))
                            src_name = format_source_name_for_ui(
                                str(src.get("source_name", "unknown")),
                                str(src.get("source_type", "pdf")),
                                max_len=28,
                            )
                            chunks = int(src.get("chunks", 0))
                            st.markdown(
                                f"""
<div class="source-card-item">
  <div class="source-left">
    <span>{source_type_icon_html(src_type, size=16)}</span>
    <div>
      <div class="source-title">{escape(src_name)}</div>
      <div class="source-meta">{chunks} chunks</div>
    </div>
  </div>
  <span class="pill">{src_type}</span>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                    st.markdown(
                        f'<a class="view-all view-all-link" style="margin-top:10px;" href="{app_href(page="sources")}" target="_self">View all sources →</a>',
                        unsafe_allow_html=True,
                    )

            with st.container(key="panel_storage", border=True):
                storage = get_storage_metrics()
                st.markdown(
                    f"""
<div class="section-head"><h4 style="margin:0;font-size:14px;color:#7985a5;">Storage Used</h4></div>
<div class="storage-card">
  <div class="storage-donut" style="--storage-fill:{float(storage['percent_value']):.2f}%;">
    <div class="storage-donut-inner">{storage['percent_label']}</div>
  </div>
  <div class="storage-meta">
    <p class="storage-meta-usage">{storage['used_text']} / {storage['limit_text']}</p>
    <a class="view-all view-all-link storage-meta-link" href="{app_href(page='sources')}" target="_self">Manage Storage</a>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

    with right_col:
        if st.session_state.active_page == "chat":
            top_l, top_r = st.columns([3.6, 1.4], gap="small", vertical_alignment="center")
            with top_l:
                st.markdown(
                    """
<div class="hero-title-wrap">
<h1 class="title">Chat</h1>
<p class="subtitle">Continue the conversation or ask follow-up questions.</p>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            with top_r:
                st.markdown('<div class="top-actions-wrap">', unsafe_allow_html=True)
                n1, n2, n3 = st.columns([1.2, 0.38, 0.95], gap="small", vertical_alignment="center")
                with n1:
                    st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                    if st.button("+ New Chat", key="chat_page_new_chat"):
                        start_new_chat_and_go_to_chat()
                    st.markdown("</div>", unsafe_allow_html=True)
                with n2:
                    render_theme_toggle("chat_header")
                with n3:
                    render_user_menu("chat_header")
                st.markdown("</div>", unsafe_allow_html=True)

            thread_col, rail_col = st.columns([3.25, 1.1], gap="small")
            live_messages = list(st.session_state.messages)
            is_empty_chat = len(live_messages) == 0
            with thread_col:
                with st.container(key="panel_chat_thread", border=True):
                    if is_empty_chat:
                        st.markdown(
                            f"""
<div class="chat-center-empty">
  <div>
    <div class="chat-empty-hero-ico">{ui_icon("chat", size=46)}</div>
    <h3 class="chat-empty-hero-title">Start a conversation</h3>
    <p class="chat-empty-hero-sub">Ask anything about your documents and get accurate answers with sources.</p>
    <div class="chat-empty-pill">Try asking about your documents!</div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown('<div class="chat-thread-wrap">', unsafe_allow_html=True)
                        for msg_idx, msg in enumerate(live_messages):
                            role = str(msg.get("role", "")).strip().lower()
                            content = escape(str(msg.get("content", "")).strip())
                            ts = escape(str(msg.get("timestamp", "")))
                            if role == "user":
                                status = escape(str(msg.get("status", "✓✓")))
                                st.markdown(
                                    f"""
<div class="chat-row user">
  <div class="chat-bubble user">
    <p class="chat-msg-text">{content}</p>
    <div class="chat-msg-meta"><span></span><span>{ts} &nbsp; {status}</span></div>
  </div>
  <div class="chat-avatar">{ui_icon("user", size=16)}</div>
</div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                chips: list[str] = []
                                for src in list(msg.get("sources", []))[:2]:
                                    src_type = source_badge(str(src.get("source_type", "pdf")))
                                    src_name = escape(
                                        format_source_name_for_ui(
                                            str(src.get("source_name", "source")),
                                            str(src.get("source_type", "pdf")),
                                            max_len=24,
                                        )
                                    )
                                    page = src.get("page_number", src.get("page", "?"))
                                    label = f"{src_name} • Page {page}" if src_type == "PDF" else src_name
                                    chips.append(
                                        f'<span class="chat-source-chip">{source_type_icon_html(src_type, size=14)} {label}</span>'
                                    )
                                chips_html = f'<div class="chat-source-chips">{"".join(chips)}</div>' if chips else ""
                                st.markdown(
                                    f"""
<div class="chat-row">
  <div class="chat-avatar">{ui_icon("book_open", size=16)}</div>
  <div class="chat-bubble">
    <p class="chat-msg-text">{content}</p>
    {chips_html}
    <div class="chat-msg-meta"><span></span><span>{ts}</span></div>
  </div>
</div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                fb = str(msg.get("feedback", "")).strip().lower()
                                fb_like_key = f"chat_msg_like_{msg_idx}"
                                fb_dislike_key = f"chat_msg_dislike_{msg_idx}"
                                a_col, b_col, _ = st.columns([0.055, 0.055, 0.89], gap="medium")
                                with a_col:
                                    like_label = "👍" if fb != "like" else "✅"
                                    if st.button(like_label, key=fb_like_key, help="Like this answer"):
                                        set_chat_message_feedback(msg_idx, "like")
                                        st.rerun()
                                with b_col:
                                    dislike_label = "👎" if fb != "dislike" else "✅"
                                    if st.button(dislike_label, key=fb_dislike_key, help="Dislike this answer"):
                                        set_chat_message_feedback(msg_idx, "dislike")
                                        st.rerun()
                                st.markdown("<div style='height:2px;'></div>", unsafe_allow_html=True)
                        st.markdown("</div>", unsafe_allow_html=True)

                with st.container(key="panel_chat_compose", border=True):
                    if st.session_state.pending_chat_question_clear:
                        st.session_state.chat_question_input = ""
                        st.session_state.pending_chat_question_clear = False

                    q_col, send_col = st.columns([9.1, 0.9], gap="small")
                    with q_col:
                        st.text_input(
                            "Chat question",
                            key="chat_question_input",
                            label_visibility="collapsed",
                            placeholder="Ask anything about your documents...",
                        )
                    with send_col:
                        send_clicked = st.button("➤", key="chat_send_btn", type="primary")

                    source_options: list[tuple[str, str]] = [("All Sources", "ALL")]
                    for src in st.session_state.indexed_sources:
                        source_options.append((source_option_label(src), source_key_from_item(src)))
                    option_labels = [label for label, _ in source_options]
                    option_keys = [key for _, key in source_options]
                    if st.session_state.selected_source_key not in set(option_keys):
                        st.session_state.selected_source_key = "ALL"
                    selected_index = option_keys.index(st.session_state.selected_source_key)

                    with st.container(key="chat_controls_row"):
                        c1, c2, c3, c4 = st.columns([1, 1, 1.35, 1], gap="small")
                        with c1:
                            t, sw = st.columns([4.6, 1], gap="small")
                            with t:
                                st.markdown('<div class="chat-control-title">Rewrite Query ⓘ</div>', unsafe_allow_html=True)
                            with sw:
                                st.toggle("Rewrite Query", key="rewrite_enabled", label_visibility="collapsed")
                            st.markdown('<div class="chat-control-sub">Improve query with AI</div>', unsafe_allow_html=True)
                        with c2:
                            t, sw = st.columns([4.6, 1], gap="small")
                            with t:
                                st.markdown('<div class="chat-control-title">Hybrid Search ⓘ</div>', unsafe_allow_html=True)
                            with sw:
                                st.toggle("Hybrid Search", key="hybrid_enabled", label_visibility="collapsed")
                            st.markdown('<div class="chat-control-sub">Combine semantic + keyword</div>', unsafe_allow_html=True)
                        with c3:
                            st.markdown('<div class="chat-control-title">Filter by Source ⓘ</div>', unsafe_allow_html=True)
                            chosen_label = st.selectbox(
                                "Source filter",
                                options=option_labels,
                                index=selected_index,
                                key="chat_source_filter_dropdown",
                                label_visibility="collapsed",
                            )
                            st.markdown('<div class="chat-control-sub">Limit retrieval to specific source</div>', unsafe_allow_html=True)
                            st.session_state.selected_source_key = option_keys[option_labels.index(chosen_label)]
                        with c4:
                            t, sw = st.columns([4.6, 1], gap="small")
                            with t:
                                st.markdown('<div class="chat-control-title">Rerank Results ⓘ</div>', unsafe_allow_html=True)
                            with sw:
                                st.toggle("Rerank Results", key="rerank_enabled", label_visibility="collapsed")
                            st.markdown('<div class="chat-control-sub">Improve result relevance</div>', unsafe_allow_html=True)

                    if send_clicked:
                        st.session_state.ask_error = ""
                        if not has_indexed_content():
                            st.session_state.ask_error = "Please add and index at least one source first."
                        elif not st.session_state.chat_question_input.strip():
                            st.session_state.ask_error = "Please enter a question."
                        else:
                            try:
                                st.session_state.question_input = st.session_state.chat_question_input.strip()
                                handle_user_question(st.session_state.chat_question_input.strip())
                                st.session_state.pending_chat_question_clear = True
                                st.rerun()
                            except Exception as exc:
                                st.session_state.ask_error = str(exc)

                    if st.session_state.ask_error:
                        st.markdown(f'<div class="warn">{escape(st.session_state.ask_error)}</div>', unsafe_allow_html=True)

            with rail_col:
                latest_assistant = get_latest_assistant_message()
                with st.container(key="chat_right_card_sources", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Sources for this answer</h4></div>', unsafe_allow_html=True)
                    latest_sources = list((latest_assistant or {}).get("sources", []))
                    if not latest_sources:
                        st.markdown(
                            f"""
<div style="display:grid;place-items:center;text-align:center;min-height:150px;">
  <div>
    <div style="margin:0 auto 10px;color:#9ca6c0;">{ui_icon("file", size=34)}</div>
    <div class="muted-note">No sources yet.</div>
    <div class="muted-note" style="margin-top:4px;">Sources will appear here once you ask a question.</div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        for src in latest_sources[:3]:
                            src_name = escape(str(src.get("source_name", "unknown")))
                            src_type = source_badge(str(src.get("source_type", "pdf")))
                            page = src.get("page_number", src.get("page", "?"))
                            line = f"Page {page}" if src_type == "PDF" else src_type
                            st.markdown(
                                f"""
<div class="source-item">
  <div class="source-left">
    <span>{source_type_icon_html(src_type, size=15)}</span>
    <div>
      <div class="source-title">{src_name}</div>
      <div class="source-meta">{escape(line)}</div>
    </div>
  </div>
  <span class="pill">{src_type}</span>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                        st.markdown(
                            f'<a class="view-all view-all-link" style="margin-top:8px;" href="{app_href(page="sources")}" target="_self">View all sources ({len(latest_sources)}) →</a>',
                            unsafe_allow_html=True,
                        )

                current_session = {}
                current_idx = find_chat_session_index(str(st.session_state.current_chat_id or ""))
                if current_idx >= 0:
                    current_session = dict(st.session_state.chat_sessions[current_idx])
                all_messages = list(current_session.get("messages", st.session_state.messages))
                sources_used_count = sum(
                    len(list(message.get("sources", [])))
                    for message in all_messages
                    if str(message.get("role", "")).strip().lower() == "assistant"
                )
                created_at = format_iso_for_ui(str(current_session.get("created_at", "")))
                updated_at = format_iso_for_ui(str(current_session.get("updated_at", "")))

                with st.container(key="chat_right_card_details", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Chat Details</h4></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="muted-note"><b>Created</b><br>{escape(created_at or "-")}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="muted-note" style="margin-top:6px;"><b>Messages</b><br>{len(all_messages)}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="muted-note" style="margin-top:6px;"><b>Sources used</b><br>{sources_used_count}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="muted-note" style="margin-top:6px;"><b>Last updated</b><br>{escape(updated_at or "-")}</div>', unsafe_allow_html=True)

                with st.container(key="chat_right_card_actions", border=True):
                    st.markdown('<h4 class="chat-side-title">Conversation Actions</h4>', unsafe_allow_html=True)
                    i1, b1 = st.columns([0.12, 0.88], gap="small")
                    with i1:
                        st.markdown(f'<div class="chat-action-row"><span class="chat-action-ico chat-action-ico-danger">{ui_icon("trash", size=16)}</span></div>', unsafe_allow_html=True)
                    with b1:
                        if st.button("Clear conversation", key="clear_conv_btn", use_container_width=True):
                            st.session_state.messages = []
                            clear_chat_state(reset_messages=False)
                            sync_current_chat_session()
                            st.rerun()
                    conversation_text = _conversation_plain_text(all_messages)
                    conversation_pdf = _conversation_pdf_bytes(all_messages)
                    i2, b2 = st.columns([0.12, 0.88], gap="small")
                    with i2:
                        st.markdown(f'<div class="chat-action-row"><span class="chat-action-ico">{ui_icon("copy", size=16)}</span></div>', unsafe_allow_html=True)
                    with b2:
                        st.download_button(
                            "Copy conversation",
                            data=conversation_text or "No conversation yet.",
                            file_name="conversation.txt",
                            mime="text/plain",
                            key="copy_conv_btn",
                            use_container_width=True,
                        )
                    i3, b3 = st.columns([0.12, 0.88], gap="small")
                    with i3:
                        st.markdown(f'<div class="chat-action-row"><span class="chat-action-ico">{ui_icon("file", size=16)}</span></div>', unsafe_allow_html=True)
                    with b3:
                        st.download_button(
                            "Export as PDF",
                            data=conversation_pdf,
                            file_name="conversation.pdf",
                            mime="application/pdf",
                            key="export_pdf_btn",
                            use_container_width=True,
                        )

                with st.container(key="chat_right_card_tip", border=True):
                    st.markdown(
                        f'<div class="chat-tip-head"><span class="chat-tip-ico">{ui_icon("bulb", size=16)}</span><h4 class="chat-tip-title">Tip</h4></div><p class="chat-tip-text">You can ask follow-up questions to get more specific answers.</p>',
                        unsafe_allow_html=True,
                    )
            st.stop()

        if st.session_state.active_page == "sources":
            with st.container(key="sources_header_row"):
                top_l, top_r = st.columns([3.6, 1.4], gap="small", vertical_alignment="top")
                with top_l:
                    st.markdown(
                        """
<div class="hero-title-wrap">
<h1 class="title">Sources</h1>
<p class="subtitle">Manage and review all your indexed sources.</p>
</div>
                        """,
                        unsafe_allow_html=True,
                    )
                with top_r:
                    st.markdown('<div class="top-actions-wrap">', unsafe_allow_html=True)
                    n1, n2, n3 = st.columns([1.35, 0.38, 0.95], gap="small", vertical_alignment="center")
                    with n1:
                        st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                        with st.popover("+ Upload Source", use_container_width=True):
                            upload_candidate = st.file_uploader(
                                "Upload PDF/TXT",
                                type=["pdf", "txt"],
                                accept_multiple_files=False,
                                key="sources_page_uploader",
                            )
                            if st.button("Index file", key="sources_page_index_file_btn", use_container_width=True):
                                try:
                                    if upload_candidate is None:
                                        st.session_state.upload_error = "Please choose a PDF or TXT file first."
                                    else:
                                        fname = upload_candidate.name.lower()
                                        if fname.endswith(".pdf"):
                                            _, notice = ingest_uploaded_pdf(upload_candidate)
                                            st.session_state.upload_notice = notice
                                        elif fname.endswith(".txt"):
                                            _, notice = ingest_uploaded_text(upload_candidate)
                                            st.session_state.upload_notice = notice
                                        else:
                                            st.session_state.upload_error = "Unsupported file type."
                                except Exception as exc:
                                    st.session_state.upload_error = str(exc)
                                st.rerun()

                            url_value = st.text_input(
                                "Add URL source",
                                key="sources_page_url_input",
                                placeholder="https://example.com",
                            )
                            if st.button("Ingest URL", key="sources_page_ingest_url_btn", use_container_width=True):
                                try:
                                    _, notice = ingest_url_source(url_value)
                                    st.session_state.upload_notice = notice
                                except Exception as exc:
                                    st.session_state.upload_error = str(exc)
                                st.rerun()
                        st.markdown("</div>", unsafe_allow_html=True)
                    with n2:
                        render_theme_toggle("sources_header")
                    with n3:
                        render_user_menu("sources_header")
                    st.markdown("</div>", unsafe_allow_html=True)

            # Row-action links are routed via query params to keep the exact table look.
            source_action = _query_param_scalar("source_action", "").strip().lower()
            source_key_param = _query_param_scalar("source_key", "").strip()
            if source_action and source_key_param:
                if source_action == "view":
                    src = _source_lookup_by_key(source_key_param)
                    if src is None:
                        st.session_state.sources_action_error = "Source not found."
                    else:
                        st.session_state.sources_focus_key = source_key_param
                        st.session_state.selected_source_key = source_key_param
                        st.session_state.sources_action_notice = (
                            f"Focused source: {str(src.get('source_name', 'source')).strip()}."
                        )
                elif source_action == "rename":
                    src = _source_lookup_by_key(source_key_param)
                    if src is None:
                        st.session_state.sources_action_error = "Source not found."
                    else:
                        st.session_state.sources_rename_key = source_key_param
                        st.session_state.sources_rename_input = str(src.get("source_name", "")).strip()
                        st.session_state.sources_delete_key = ""
                elif source_action == "menu":
                    src = _source_lookup_by_key(source_key_param)
                    if src is None:
                        st.session_state.sources_action_error = "Source not found."
                    else:
                        st.session_state.sources_delete_key = source_key_param
                        st.session_state.sources_rename_key = ""
                _clear_sources_action_query_params()
                st.rerun()

            if st.session_state.upload_error:
                st.markdown(f'<div class="warn">{escape(st.session_state.upload_error)}</div>', unsafe_allow_html=True)
                st.session_state.upload_error = ""
            elif st.session_state.upload_notice:
                st.markdown(f'<div class="ok">{escape(st.session_state.upload_notice)}</div>', unsafe_allow_html=True)
                st.session_state.upload_notice = ""
            if st.session_state.sources_action_error:
                st.markdown(f'<div class="warn">{escape(st.session_state.sources_action_error)}</div>', unsafe_allow_html=True)
                st.session_state.sources_action_error = ""
            elif st.session_state.sources_action_notice:
                st.markdown(f'<div class="ok">{escape(st.session_state.sources_action_notice)}</div>', unsafe_allow_html=True)
                st.session_state.sources_action_notice = ""

            all_sources = list(st.session_state.indexed_sources)
            sorted_sources = sorted(
                all_sources,
                key=lambda s: str(s.get("added_at", "")),
                reverse=True,
            )
            total_chunks = sum(int(s.get("chunks", 0)) for s in sorted_sources)
            known_size_bytes = sum(_source_size_bytes(s) or 0 for s in sorted_sources)
            last_date, last_time = _source_last_updated(sorted_sources)

            source_type_counts = _source_type_stats(sorted_sources)

            stats_col, _stats_spacer = st.columns([4, 1.1], gap="small", vertical_alignment="top")
            with stats_col:
                with st.container(key="sources_stats_row"):
                    c1, c2, c3, c4 = st.columns(4, gap="small")
                    with c1:
                        st.markdown(
                            f"""
<div class="metric-card panel">
  <div class="metric-icon">{ui_icon("file", size=20)}</div>
  <div>
    <p class="metric-label">Total Sources</p>
    <p class="metric-value">{len(sorted_sources):,}</p>
    <p class="metric-sub">Across all formats</p>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(
                            f"""
<div class="metric-card panel">
  <div class="metric-icon">{ui_icon("layers", size=20)}</div>
  <div>
    <p class="metric-label">Total Chunks</p>
    <p class="metric-value">{total_chunks:,}</p>
    <p class="metric-sub">Indexed successfully</p>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c3:
                        st.markdown(
                            f"""
<div class="metric-card panel">
  <div class="metric-icon">{ui_icon("bag", size=20)}</div>
  <div>
    <p class="metric-label">Total Size</p>
    <p class="metric-value">{_format_bytes(known_size_bytes) if known_size_bytes > 0 else get_storage_metrics().get("used_text", "0 B")}</p>
    <p class="metric-sub">Storage used</p>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c4:
                        st.markdown(
                            f"""
<div class="metric-card panel">
  <div class="metric-icon">{ui_icon("activity", size=20)}</div>
  <div>
    <p class="metric-label">Last Updated</p>
    <p class="metric-value" style="font-size:26px;">{escape(last_date)}</p>
    <p class="metric-sub">{escape(last_time)}</p>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )

            search_col, rail_col = st.columns([4, 1.1], gap="small", vertical_alignment="top")
            with search_col:
                with st.container(key="panel_sources_table", border=True):
                    tb1, tb2, tb3, tb4, tb5 = st.columns([3, 1.4, 1.4, 0.45, 0.45], gap="small")
                    with tb1:
                        search_query = st.text_input(
                            "Search sources",
                            key="sources_search_query",
                            label_visibility="collapsed",
                            placeholder="Search sources...",
                        ).strip()
                    with tb2:
                        type_choice = st.selectbox(
                            "Type filter",
                            ["All Types", "PDF", "URL", "TXT"],
                            key="sources_type_filter",
                            label_visibility="collapsed",
                        )
                    with tb3:
                        status_choice = st.selectbox(
                            "Status filter",
                            ["All Status", "Indexed", "Pending"],
                            key="sources_status_filter",
                            label_visibility="collapsed",
                        )
                    with tb4:
                        if st.button("↻", key="sources_refresh_btn", help="Refresh source list", use_container_width=True):
                            ok, msg = _refresh_sources_from_index()
                            if ok:
                                st.session_state.sources_action_notice = msg
                            else:
                                st.session_state.sources_action_error = msg
                            st.rerun()
                    with tb5:
                        if st.button("×", key="sources_clear_filters_btn", help="Clear filters", use_container_width=True):
                            st.session_state.sources_search_query = ""
                            st.session_state.sources_type_filter = "All Types"
                            st.session_state.sources_status_filter = "All Status"
                            st.rerun()

                    filtered_sources: list[dict[str, object]] = []
                    for src in sorted_sources:
                        src_type = source_badge(str(src.get("source_type", "pdf")))
                        src_name_raw = str(src.get("source_name", "unknown"))
                        src_name = format_source_name_for_ui(
                            src_name_raw,
                            str(src.get("source_type", "pdf")),
                            max_len=42,
                        )
                        src_status = _source_status_text(src)
                        if type_choice != "All Types" and src_type != type_choice:
                            continue
                        if status_choice != "All Status" and src_status != status_choice:
                            continue
                        if search_query:
                            haystack = " ".join(
                                [
                                    src_name_raw.lower(),
                                    src_name.lower(),
                                    str(src.get("document_id", "")).lower(),
                                    str(src.get("url", "")).lower(),
                                ]
                            )
                            if search_query.lower() not in haystack:
                                continue
                        filtered_sources.append(src)

                    if st.session_state.sources_rename_key:
                        rename_src = _source_lookup_by_key(st.session_state.sources_rename_key)
                        if rename_src is not None:
                            st.markdown(
                                f'<div class="muted-note" style="margin:8px 0 6px;"><b>Rename source</b>: {escape(str(rename_src.get("source_name", "source")))}</div>',
                                unsafe_allow_html=True,
                            )
                            rr1, rr2, rr3 = st.columns([2.2, 0.6, 0.6], gap="small")
                            with rr1:
                                st.text_input(
                                    "New source name",
                                    key="sources_rename_input",
                                    label_visibility="collapsed",
                                    placeholder="Enter new name...",
                                )
                            with rr2:
                                if st.button("Save", key="sources_rename_save_btn", use_container_width=True):
                                    ok, msg = _rename_source(
                                        st.session_state.sources_rename_key,
                                        st.session_state.sources_rename_input,
                                    )
                                    if ok:
                                        st.session_state.sources_action_notice = msg
                                        st.session_state.sources_rename_key = ""
                                        st.session_state.sources_rename_input = ""
                                    else:
                                        st.session_state.sources_action_error = msg
                                    st.rerun()
                            with rr3:
                                if st.button("Cancel", key="sources_rename_cancel_btn", use_container_width=True):
                                    st.session_state.sources_rename_key = ""
                                    st.session_state.sources_rename_input = ""
                                    st.rerun()

                    if st.session_state.sources_delete_key:
                        delete_src = _source_lookup_by_key(st.session_state.sources_delete_key)
                        if delete_src is not None:
                            st.markdown(
                                f'<div class="warn" style="margin-top:8px;">Delete source: <b>{escape(str(delete_src.get("source_name", "source")))}</b> ? This removes it from the index.</div>',
                                unsafe_allow_html=True,
                            )
                            dd1, dd2, _ = st.columns([0.7, 0.7, 4.0], gap="small")
                            with dd1:
                                if st.button("Confirm Delete", key="sources_delete_confirm_btn", use_container_width=True):
                                    ok, msg = _delete_source(st.session_state.sources_delete_key)
                                    if ok:
                                        st.session_state.sources_action_notice = msg
                                        st.session_state.sources_delete_key = ""
                                    else:
                                        st.session_state.sources_action_error = msg
                                    st.rerun()
                            with dd2:
                                if st.button("Cancel", key="sources_delete_cancel_btn", use_container_width=True):
                                    st.session_state.sources_delete_key = ""
                                    st.rerun()

                    st.markdown(
                        """
<div class="sources-table-wrap">
  <div class="sources-table-head">
    <div>Source Name</div>
    <div>Type</div>
    <div>Chunks</div>
    <div>Size</div>
    <div>Status</div>
    <div>Last Updated</div>
    <div>Actions</div>
  </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if not filtered_sources:
                        st.markdown(
                            """
<div class="sources-table-row" style="grid-template-columns: 1fr; text-align:center;">
  <div class="muted-note" style="padding:8px 0;">No sources match the current filters.</div>
</div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        for idx, src in enumerate(filtered_sources[:24]):
                            source_key = source_key_from_item(src)
                            view_href = app_href(page="sources", source_action="view", source_key=source_key)
                            rename_href = app_href(page="sources", source_action="rename", source_key=source_key)
                            menu_href = app_href(page="sources", source_action="menu", source_key=source_key)
                            src_type = source_badge(str(src.get("source_type", "pdf")))
                            src_name = format_source_name_for_ui(
                                str(src.get("source_name", "unknown")),
                                str(src.get("source_type", "pdf")),
                                max_len=42,
                            )
                            sub_label = {
                                "PDF": "PDF Document",
                                "URL": "Website",
                                "TXT": "Text File",
                            }.get(src_type, "Source")
                            chunks = int(src.get("chunks", 0))
                            size_label = _source_size_label(src)
                            status_text = _source_status_text(src)
                            updated_label = _source_updated_label(str(src.get("added_at", "")))
                            st.markdown(
                                f"""
<div class="sources-table-row">
  <div>
    <div class="src-name-main">{source_type_icon_html(src_type, size=15)} {escape(src_name)}</div>
    <div class="src-name-sub">{escape(sub_label)}</div>
  </div>
  <div><span class="pill">{src_type}</span></div>
  <div class="src-name-sub" style="font-size:13px;">{chunks}</div>
  <div class="src-name-sub" style="font-size:13px;">{escape(size_label)}</div>
  <div><span class="status-pill">{escape(status_text)}</span></div>
  <div class="src-name-sub" style="font-size:12px;">{escape(updated_label)}</div>
  <div>
    <div class="source-actions">
      <a class="source-action-link" href="{view_href}" target="_self" title="View source">{ui_icon("eye", size=15)}</a>
      <a class="source-action-link" href="{rename_href}" target="_self" title="Rename source">{ui_icon("edit", size=15)}</a>
      <a class="source-action-link" href="{menu_href}" target="_self" title="More actions">{ui_icon("more", size=15)}</a>
    </div>
  </div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                        st.markdown("</div>", unsafe_allow_html=True)

                    st.markdown(
                        f'<div class="muted-note" style="margin-top:10px;">Showing {min(len(filtered_sources), 24)} of {len(filtered_sources)} sources</div>',
                        unsafe_allow_html=True,
                    )

            with rail_col:
                with st.container(key="sources_right_types", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Source Types</h4></div>', unsafe_allow_html=True)
                    total_types_real = int(sum(source_type_counts.values()))
                    safe_total = max(1, total_types_real)
                    pdf_count = int(source_type_counts.get("PDF", 0))
                    url_count = int(source_type_counts.get("URL", 0))
                    txt_count = int(source_type_counts.get("TXT", 0))
                    pdf_pct = int(round((pdf_count / safe_total) * 100))
                    url_pct = int(round((url_count / safe_total) * 100))
                    txt_pct = max(0, 100 - pdf_pct - url_pct) if total_types_real > 0 else 0
                    if total_types_real > 0:
                        p1 = pdf_pct
                        p2 = pdf_pct + url_pct
                        donut_bg = (
                            f"conic-gradient(#ef6aa6 0 {p1}%, #4c8ef7 {p1}% {p2}%, #33c97d {p2}% 100%)"
                        )
                    else:
                        donut_bg = "conic-gradient(#f1edf4 0 100%)"
                    st.markdown(
                        f"""
<div class="type-donut-wrap">
  <div class="type-donut" style="background:{donut_bg};"></div>
  <div class="type-legend">
    <div class="type-legend-row">
      <div class="type-legend-left"><span class="type-dot" style="background:#ef6aa6;"></span><span class="type-label">PDF</span></div>
      <span class="type-val">{pdf_count} ({pdf_pct}%)</span>
    </div>
    <div class="type-legend-row">
      <div class="type-legend-left"><span class="type-dot" style="background:#4c8ef7;"></span><span class="type-label">URL</span></div>
      <span class="type-val">{url_count} ({url_pct}%)</span>
    </div>
    <div class="type-legend-row">
      <div class="type-legend-left"><span class="type-dot" style="background:#33c97d;"></span><span class="type-label">TXT</span></div>
      <span class="type-val">{txt_count} ({txt_pct}%)</span>
    </div>
  </div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.container(key="sources_right_top_chunks", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Top Sources by Chunks</h4></div>', unsafe_allow_html=True)
                    top_by_chunks = sorted(sorted_sources, key=lambda s: int(s.get("chunks", 0)), reverse=True)[:5]
                    if not top_by_chunks:
                        st.markdown('<div class="muted-note">No indexed sources yet.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="source-top-list">', unsafe_allow_html=True)
                        for src in top_by_chunks:
                            name = format_source_name_for_ui(
                                str(src.get("source_name", "unknown")),
                                str(src.get("source_type", "pdf")),
                                max_len=22,
                            )
                            chunks = int(src.get("chunks", 0))
                            st.markdown(
                                f"""
<div class="source-top-row">
  <div class="source-top-name">{escape(name)}</div>
  <div class="source-top-val">{chunks}</div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                        st.markdown(
                            f'</div><a class="view-all view-all-link" style="margin-top:6px;" href="{app_href(page="sources")}" target="_self">View all sources →</a>',
                            unsafe_allow_html=True,
                        )

                with st.container(key="sources_right_tip", border=True):
                    st.markdown(
                        '<div class="row-head"><h4 class="h4">💡 Tips</h4></div><div class="muted-note">Keep your sources updated for the best results.</div>',
                        unsafe_allow_html=True,
                    )
            st.stop()

        if st.session_state.active_page == "upload":
            with st.container(key="upload_header_row"):
                top_l, top_r = st.columns([3.6, 1.4], gap="small", vertical_alignment="top")
                with top_l:
                    st.markdown(
                        """
<div class="hero-title-wrap">
<h1 class="title">Upload</h1>
<p class="subtitle">Upload and index your documents and sources.</p>
</div>
                        """,
                        unsafe_allow_html=True,
                    )
                with top_r:
                    st.markdown('<div class="top-actions-wrap">', unsafe_allow_html=True)
                    n1, n2, n3 = st.columns([1.35, 0.38, 0.95], gap="small", vertical_alignment="center")
                    with n1:
                        st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                        if st.button("+ New Chat", key="upload_page_new_chat"):
                            start_new_chat_and_go_to_chat()
                        st.markdown("</div>", unsafe_allow_html=True)
                    with n2:
                        render_theme_toggle("upload_header")
                    with n3:
                        render_user_menu("upload_header")
                    st.markdown("</div>", unsafe_allow_html=True)

            if st.session_state.upload_error:
                st.markdown(f'<div class="warn">{escape(st.session_state.upload_error)}</div>', unsafe_allow_html=True)
                st.session_state.upload_error = ""
            elif st.session_state.upload_notice:
                st.markdown(f'<div class="ok">{escape(st.session_state.upload_notice)}</div>', unsafe_allow_html=True)
                st.session_state.upload_notice = ""

            uploader_key = f"upload_page_files_{int(st.session_state.upload_widget_nonce)}"
            staged_files: list[object] = []

            main_col, rail_col = st.columns([3.25, 1.1], gap="small", vertical_alignment="top")
            with main_col:
                with st.container(key="upload_dropzone_panel", border=True):
                    st.markdown('<h3 class="upload-section-title">Drop Files</h3>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="upload-drop-sub">Drag & drop files here or browse to upload multiple sources.</div>',
                        unsafe_allow_html=True,
                    )
                    staged_files = list(
                        st.file_uploader(
                            "Upload files",
                            type=["pdf", "txt"],
                            accept_multiple_files=True,
                            key=uploader_key,
                            label_visibility="collapsed",
                        )
                        or []
                    )

                with st.container(key="upload_url_panel", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Upload from URL</h4></div>', unsafe_allow_html=True)
                    with st.form("upload_page_url_form", clear_on_submit=True):
                        url_col, add_col = st.columns([4.6, 1.2], gap="small", vertical_alignment="bottom")
                        with url_col:
                            input_url = st.text_input(
                                "URL input",
                                key="upload_page_url_input",
                                label_visibility="collapsed",
                                placeholder="https://example.com/document",
                            ).strip()
                        with add_col:
                            add_url_clicked = st.form_submit_button(
                                "Add URL",
                                use_container_width=True,
                            )

                    if add_url_clicked:
                        if not input_url:
                            st.session_state.upload_error = "Please enter a URL before adding."
                        else:
                            normalized_url = (
                                input_url
                                if input_url.startswith(("http://", "https://"))
                                else f"https://{input_url}"
                            )
                            queue_now = list(st.session_state.upload_page_url_queue)
                            if normalized_url in queue_now:
                                st.session_state.upload_error = "This URL is already in the queue."
                            else:
                                queue_now.append(normalized_url)
                                st.session_state.upload_page_url_queue = queue_now
                                st.session_state.upload_notice = "URL added to queue."
                        st.rerun()

                    if st.session_state.upload_page_url_queue:
                        st.markdown('<div class="muted-note" style="margin-top:8px;">Queued URLs</div>', unsafe_allow_html=True)
                        for idx, queued_url in enumerate(list(st.session_state.upload_page_url_queue)):
                            row_l, row_r = st.columns([5.6, 0.8], gap="small", vertical_alignment="center")
                            with row_l:
                                st.markdown(
                                    f'<div class="upload-queue-meta" style="margin-top:0;">{escape(queued_url)}</div>',
                                    unsafe_allow_html=True,
                                )
                            with row_r:
                                if st.button("✕", key=f"upload_remove_url_{idx}", help="Remove URL from queue"):
                                    updated = list(st.session_state.upload_page_url_queue)
                                    if 0 <= idx < len(updated):
                                        updated.pop(idx)
                                        st.session_state.upload_page_url_queue = updated
                                    st.rerun()

                with st.container(key="upload_options_panel", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Upload Options</h4></div>', unsafe_allow_html=True)
                    o1, o2, o3, o4 = st.columns(4, gap="small")
                    with o1:
                        st.selectbox(
                            "Chunk Size",
                            ["1000 characters", "1500 characters", "2000 characters"],
                            key="upload_chunk_size",
                        )
                    with o2:
                        st.selectbox(
                            "Chunk Overlap",
                            ["200 characters", "300 characters", "400 characters"],
                            key="upload_chunk_overlap",
                        )
                    with o3:
                        st.selectbox(
                            "Document Type",
                            ["Auto Detect", "Policy", "Report", "General"],
                            key="upload_doc_type",
                        )
                    with o4:
                        st.toggle("OCR (for scanned PDFs)", key="upload_ocr_enabled")

                    if st.button("Start Upload & Index", key="upload_page_start_btn", use_container_width=True):
                        queued_urls = list(st.session_state.upload_page_url_queue)
                        if not staged_files and not queued_urls:
                            st.session_state.upload_error = "Please add at least one file or URL to start indexing."
                            st.rerun()

                        indexed, skipped, failed, batch_results = ingest_upload_batch(staged_files, queued_urls)
                        st.session_state.upload_page_last_indexed = indexed
                        st.session_state.upload_page_last_skipped = skipped
                        st.session_state.upload_page_last_failed = failed
                        st.session_state.upload_page_last_results = batch_results[-12:]
                        st.session_state.upload_page_url_queue = []
                        st.session_state.upload_widget_nonce = int(st.session_state.upload_widget_nonce) + 1

                        if indexed > 0:
                            extra = f", {skipped} skipped" if skipped > 0 else ""
                            tail = f", {failed} failed" if failed > 0 else ""
                            st.session_state.upload_notice = f"Indexed {indexed} source(s){extra}{tail}."
                        elif skipped > 0 and failed == 0:
                            st.session_state.upload_notice = "Nothing new to index. All items were already indexed."
                        else:
                            st.session_state.upload_error = "Could not index your upload batch. Check failed items below."
                        st.rerun()

                with st.container(key="upload_queue_panel", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Upload Queue</h4></div>', unsafe_allow_html=True)
                    queue_urls = list(st.session_state.upload_page_url_queue)
                    has_queue = bool(staged_files or queue_urls)

                    if not has_queue:
                        st.markdown(
                            f"""
<div class="chat-empty-card" style="min-height:150px;">
  <div>
    <div class="upload-empty-ico">{ui_icon("bag", size=22)}</div>
    <div class="chat-empty-sub" style="font-size:16px;">No files in queue.</div>
    <div class="muted-note" style="margin-top:8px;">Upload files or add URLs to start indexing.</div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        for file_item in staged_files:
                            file_name = str(getattr(file_item, "name", "file")).strip() or "file"
                            file_size = int(getattr(file_item, "size", 0))
                            src_badge = "PDF" if file_name.lower().endswith(".pdf") else "TXT"
                            st.markdown(
                                f"""
<div class="upload-queue-card">
  <div class="upload-queue-row">
    <div style="min-width:0;">
      <div class="upload-queue-name">{escape(file_name)}</div>
      <div class="upload-queue-meta">Type: {src_badge} · Size: {_format_bytes(file_size)}</div>
    </div>
    <span class="pill">{src_badge}</span>
  </div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                        for queued_url in queue_urls:
                            st.markdown(
                                f"""
<div class="upload-queue-card">
  <div class="upload-queue-row">
    <div style="min-width:0;">
      <div class="upload-queue-name">{escape(queued_url)}</div>
      <div class="upload-queue-meta">Type: URL · Web source</div>
    </div>
    <span class="pill">URL</span>
  </div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )

                    last_indexed = int(st.session_state.upload_page_last_indexed)
                    last_skipped = int(st.session_state.upload_page_last_skipped)
                    last_failed = int(st.session_state.upload_page_last_failed)
                    st.markdown(
                        f'<div class="upload-status-line">Last run: indexed {last_indexed}, skipped {last_skipped}, failed {last_failed}.</div>',
                        unsafe_allow_html=True,
                    )
                    for status, note in list(st.session_state.upload_page_last_results)[-6:]:
                        klass = "ok" if status == "indexed" else ("warn" if status == "failed" else "muted-note")
                        st.markdown(
                            f'<div class="{klass}" style="margin-top:6px;">{escape(str(note))}</div>',
                            unsafe_allow_html=True,
                        )

            with rail_col:
                indexed_sources = list(st.session_state.indexed_sources)
                sorted_sources = sorted(
                    indexed_sources,
                    key=lambda item: str(item.get("added_at", "")),
                    reverse=True,
                )
                file_sources = [
                    src for src in sorted_sources if str(src.get("source_type", "")).strip().lower() in {"pdf", "text"}
                ]
                url_sources = [
                    src for src in sorted_sources if str(src.get("source_type", "")).strip().lower() == "url"
                ]
                total_size = sum((_source_size_bytes(src) or 0) for src in file_sources)

                with st.container(key="upload_right_summary", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Upload Summary</h4></div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
<div class="upload-summary-list">
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico pink">{ui_icon("file", size=12)}</span>Files Uploaded</span><span class="val">{len(file_sources)}</span></div>
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico blue">{ui_icon("globe", size=12)}</span>URLs Added</span><span class="val">{len(url_sources)}</span></div>
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico pink">{ui_icon("layers", size=12)}</span>Total Documents</span><span class="val">{len(sorted_sources)}</span></div>
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico orange">{ui_icon("bag", size=12)}</span>Total Size</span><span class="val">{_format_bytes(total_size)}</span></div>
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico green">{ui_icon("check", size=12)}</span>Indexed Successfully</span><span class="val">{len(sorted_sources)}</span></div>
  <div class="upload-summary-row"><span class="upload-summary-label"><span class="upload-sum-ico red">{ui_icon("target", size=12)}</span>Failed (last run)</span><span class="val">{int(st.session_state.upload_page_last_failed)}</span></div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.container(key="upload_right_formats", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Supported Formats</h4></div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
<div class="upload-mini-list">
  <div class="upload-mini-item"><span class="upload-mini-name with-icon icon-pdf">{ui_icon("file", size=14)} PDF (.pdf)</span></div>
  <div class="upload-mini-item"><span class="upload-mini-name with-icon icon-txt">{ui_icon("file_text", size=14)} Text (.txt)</span></div>
  <div class="upload-mini-item"><span class="upload-mini-name with-icon icon-url">{ui_icon("globe", size=14)} URLs (web pages)</span></div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.container(key="upload_right_tips", border=True):
                    st.markdown(
                        f'<div class="row-head"><h4 class="h4">{ui_icon("bulb", cls="suggest-icon", size=16)}Upload Tips</h4></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        """
<div class="muted-note">• PDF and TXT are indexed directly.</div>
<div class="muted-note" style="margin-top:6px;">• Add URLs first, then click Start Upload & Index.</div>
<div class="muted-note" style="margin-top:6px;">• Duplicate sources are skipped automatically.</div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.container(key="upload_right_recent", border=True):
                    st.markdown('<div class="row-head"><h4 class="h4">Recent Uploads</h4></div>', unsafe_allow_html=True)
                    if not sorted_sources:
                        st.markdown(
                            '<div class="muted-note">No recent uploads yet. Indexed sources will appear here.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown('<div class="upload-mini-list">', unsafe_allow_html=True)
                        for src in sorted_sources[:5]:
                            src_name = format_source_name_for_ui(
                                str(src.get("source_name", "source")),
                                str(src.get("source_type", "pdf")),
                                max_len=28,
                            )
                            added_at = format_iso_for_ui(str(src.get("added_at", "")))
                            src_type_badge = source_badge(str(src.get("source_type", "pdf")))
                            icon_name = "file" if src_type_badge == "PDF" else ("file_text" if src_type_badge == "TXT" else "globe")
                            icon_cls = "icon-pdf" if src_type_badge == "PDF" else ("icon-txt" if src_type_badge == "TXT" else "icon-url")
                            st.markdown(
                                f"""
<div class="upload-mini-item">
  <span class="upload-mini-name with-icon {icon_cls}">{ui_icon(icon_name, size=14)} {escape(src_name)}</span>
  <span class="upload-mini-time">{escape(added_at)}</span>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
                        st.markdown("</div>", unsafe_allow_html=True)
            st.stop()

        if st.session_state.active_page == "settings":
            st.markdown(
                """
<style>
  .st-key-panel_sources { display: none !important; }
</style>
                """,
                unsafe_allow_html=True,
            )

            top_l, top_r = st.columns([3.75, 1.25], gap="small", vertical_alignment="center")
            with top_l:
                st.markdown(
                    """
<div class="hero-title-wrap">
<h1 class="title">Settings</h1>
<p class="subtitle">Customize your experience and manage your preferences.</p>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            with top_r:
                a1, a2 = st.columns([1.1, 1.2], gap="small", vertical_alignment="center")
                with a1:
                    st.markdown('<div class="st-key-settings_dark_btn">', unsafe_allow_html=True)
                    dark_label = "☾  Dark Mode" if not bool(st.session_state.settings_dark_mode) else "☀  Light Mode"
                    if st.button(dark_label, key="settings_dark_mode_btn", use_container_width=True):
                        st.session_state.settings_dark_mode = not bool(st.session_state.settings_dark_mode)
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)
                with a2:
                    render_user_menu("settings_header")

            if st.session_state.settings_notice:
                st.markdown(f'<div class="ok">{escape(st.session_state.settings_notice)}</div>', unsafe_allow_html=True)
                st.session_state.settings_notice = ""

            with st.container(key="settings_card_chat", border=True):
                st.markdown(
                    f"""
<div class="settings-card-head">
  <div class="settings-card-icon">{ui_icon("chat", size=22)}</div>
  <h4 class="h4">Chat</h4>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns([5.2, 1], gap="small", vertical_alignment="center")
                with c1:
                    st.markdown(
                        """
<p class="settings-row-title">Save chat history</p>
<p class="settings-row-sub">Keep a history of your conversations.</p>
                        """,
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.toggle("Save chat history", key="settings_save_chat_history", label_visibility="collapsed")

                c3, c4 = st.columns([5.2, 1], gap="small", vertical_alignment="center")
                with c3:
                    st.markdown(
                        """
<p class="settings-row-title">Clear all conversations</p>
<p class="settings-row-sub">This will permanently delete all your conversations.</p>
                        """,
                        unsafe_allow_html=True,
                    )
                with c4:
                    st.markdown('<div class="st-key-settings_clear_all_btn">', unsafe_allow_html=True)
                    if st.button("Clear", key="settings_clear_all_btn", use_container_width=True):
                        st.session_state.chat_sessions = []
                        st.session_state.messages = []
                        st.session_state.pending_chat_id = ""
                        st.session_state.current_chat_id = None
                        save_chat_history(force=True)
                        clear_chat_state(reset_messages=False)
                        st.session_state.settings_notice = "All conversations were cleared."
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

            with st.container(key="settings_card_data", border=True):
                st.markdown(
                    f"""
<div class="settings-card-head">
  <div class="settings-card-icon">{ui_icon("layers", size=22)}</div>
  <h4 class="h4">Data & Sources</h4>
</div>
                    """,
                    unsafe_allow_html=True,
                )
                d1, d2 = st.columns([5.2, 1], gap="small", vertical_alignment="center")
                with d1:
                    st.markdown(
                        """
<p class="settings-row-title">Auto-sync sources</p>
<p class="settings-row-sub">Automatically sync and update your sources.</p>
                        """,
                        unsafe_allow_html=True,
                    )
                with d2:
                    st.toggle("Auto-sync sources", key="settings_auto_sync_sources", label_visibility="collapsed")

            with st.container(key="settings_card_about", border=True):
                st.markdown(
                    f"""
<div class="settings-card-head">
  <div class="settings-card-icon">{ui_icon("check", size=22)}</div>
  <h4 class="h4">About</h4>
</div>
<p class="settings-row-title">KnowBase Assistant</p>
<p class="settings-row-sub">Version 1.0.0</p>
                    """,
                    unsafe_allow_html=True,
                )
            st.stop()

        if st.session_state.active_page == "analytics":
            # Keep analytics view fresh without user interaction.
            st.markdown('<meta http-equiv="refresh" content="300">', unsafe_allow_html=True)
            now_ts = time.time()
            last_cleanup = float(st.session_state.get("analytics_last_cleanup_ts", 0.0) or 0.0)
            if (now_ts - last_cleanup) >= 300.0:
                # Refresh + clean persisted analytics every 5 minutes.
                st.session_state.analytics_logs = load_analytics_logs()
                st.session_state.logs = list(st.session_state.analytics_logs)
                _clean_analytics_logs()
                st.session_state.analytics_last_cleanup_ts = now_ts
            all_rows = _build_analytics_rows()

            with st.container(key="analytics_header_row"):
                top_l, top_r = st.columns([3.5, 1.5], gap="small", vertical_alignment="top")
                with top_l:
                    st.markdown(
                        """
<div class="hero-title-wrap">
<h1 class="title">Analytics</h1>
<p class="subtitle">Track usage, performance, and insights about your knowledge base.</p>
</div>
                        """,
                        unsafe_allow_html=True,
                    )
                with top_r:
                    st.markdown('<div class="top-actions-wrap">', unsafe_allow_html=True)
                    n1, n2, n3 = st.columns([1.35, 0.38, 0.95], gap="small", vertical_alignment="center")
                    with n1:
                        st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                        if st.button("+ New Chat", key="analytics_new_chat"):
                            start_new_chat_and_go_to_chat()
                        st.markdown("</div>", unsafe_allow_html=True)
                    with n2:
                        render_theme_toggle("analytics_header")
                    with n3:
                        render_user_menu("analytics_header")
                    st.markdown("</div>", unsafe_allow_html=True)

            with st.container(key="analytics_toolbar"):
                f1, f2, _, f4 = st.columns([1.45, 0.95, 2.2, 1.1], gap="small", vertical_alignment="bottom")
                with f1:
                    st.markdown('<div class="analytics-filter-label">Date Range</div>', unsafe_allow_html=True)
                    selected_range = st.date_input(
                        "Analytics range",
                        value=st.session_state.analytics_range,
                        key="analytics_range",
                        label_visibility="collapsed",
                    )

                if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
                    start_date = selected_range[0]
                    end_date = selected_range[1]
                elif isinstance(selected_range, date):
                    start_date = selected_range
                    end_date = selected_range
                else:
                    end_date = datetime.now().date()
                    start_date = end_date - timedelta(days=30)
                if start_date > end_date:
                    start_date, end_date = end_date, start_date

                source_opts = _source_filter_options()
                current_source = str(st.session_state.analytics_source_filter).strip()
                if current_source not in source_opts:
                    st.session_state.analytics_source_filter = "All Sources"

                with f2:
                    st.markdown('<div class="analytics-filter-label">Source Filter</div>', unsafe_allow_html=True)
                    st.selectbox(
                        "Source filter",
                        options=source_opts,
                        key="analytics_source_filter",
                        label_visibility="collapsed",
                    )

                current_rows = _filter_analytics_rows(
                    all_rows,
                    start_date,
                    end_date,
                    str(st.session_state.analytics_source_filter),
                )
                period_days = max(1, (end_date - start_date).days + 1)
                prev_end = start_date - timedelta(days=1)
                prev_start = prev_end - timedelta(days=period_days - 1)
                prev_rows = _filter_analytics_rows(
                    all_rows,
                    prev_start,
                    prev_end,
                    str(st.session_state.analytics_source_filter),
                )

                export_lines = ["date,question,answer,response_time_s,sources_used,source_types,source_names,status,session_id"]
                for row in current_rows:
                    row_date = str(row.get("date", ""))
                    q = str(row.get("question", "")).replace('"', "'").replace("\n", " ").strip()
                    a = str(row.get("answer", "")).replace('"', "'").replace("\n", " ").strip()
                    rt = f"{float(row.get('response_time_s', 0.0)):.3f}"
                    src_count = int(len(list(row.get("source_names", []))))
                    src_types = "|".join(str(v) for v in list(row.get("source_types", [])))
                    src_names = "|".join(str(v).replace(",", " ") for v in list(row.get("source_names", [])))
                    status = str(row.get("status", "success"))
                    session_id = str(row.get("session_id", ""))
                    export_lines.append(
                        f'{row_date},"{q}","{a}",{rt},{src_count},"{src_types}","{src_names}","{status}","{session_id}"'
                    )
                export_csv = "\n".join(export_lines)

                with f4:
                    st.markdown('<div class="analytics-filter-label">&nbsp;</div>', unsafe_allow_html=True)
                    st.download_button(
                        "↓ Export Report",
                        data=export_csv,
                        file_name="analytics_report.csv",
                        mime="text/csv",
                        key="analytics_export_btn",
                        use_container_width=True,
                    )

            summary = _analytics_summary(current_rows, prev_rows)
            total_messages = int(summary.get("total_messages", 0))
            unique_users = int(summary.get("unique_users", 0))
            avg_response_s = float(summary.get("avg_response_s", 0.0))
            sources_used = int(summary.get("sources_used", 0))

            def _aggregate_series(
                series_dates: list[date], series_vals: list[float], mode: str, kind: str
            ) -> tuple[list[date], list[float]]:
                if str(mode).strip().lower() != "weekly":
                    return series_dates, series_vals
                buckets: dict[date, list[float]] = {}
                for d, v in zip(series_dates, series_vals):
                    week_start = d - timedelta(days=d.weekday())
                    buckets.setdefault(week_start, []).append(float(v))
                agg_dates = sorted(buckets.keys())
                agg_vals: list[float] = []
                for d in agg_dates:
                    values = buckets[d]
                    if kind == "sum":
                        agg_vals.append(float(sum(values)))
                    else:
                        agg_vals.append(float(sum(values) / max(1, len(values))))
                return agg_dates, agg_vals

            def _tick_labels(days: list[date], slots: int = 7) -> list[str]:
                if not days:
                    return []

                def _fmt(d: date) -> str:
                    return d.strftime("%b %d").replace(" 0", " ")

                if len(days) <= slots:
                    return [_fmt(d) for d in days]
                labels: list[str] = []
                for i in range(slots):
                    idx = int(round((i / max(1, slots - 1)) * (len(days) - 1)))
                    labels.append(_fmt(days[idx]))
                return labels

            usage_points = _daily_message_counts(current_rows, start_date, end_date)
            usage_dates = [d for d, _ in usage_points]
            usage_vals = [float(v * 2) for _, v in usage_points]
            usage_dates, usage_vals = _aggregate_series(
                list(usage_dates),
                list(usage_vals),
                str(st.session_state.analytics_granularity),
                "sum",
            )
            usage_svg = _svg_area_chart(
                usage_vals,
                width=910,
                height=256,
                stroke="#f45b9a",
                gradient_id="analyticsUsageGradient",
                y_max=max(12.0, max(usage_vals) + 6 if usage_vals else 12.0),
            )
            usage_ticks = _tick_labels(usage_dates, slots=7)

            rt_points = _daily_avg_response(current_rows, start_date, end_date)
            rt_dates = [d for d, _ in rt_points]
            rt_vals = [float(v) for _, v in rt_points]
            rt_dates, rt_vals = _aggregate_series(
                list(rt_dates),
                list(rt_vals),
                str(st.session_state.analytics_granularity),
                "avg",
            )
            rt_svg = _svg_area_chart(
                rt_vals,
                width=520,
                height=230,
                stroke="#f45b9a",
                gradient_id="analyticsRespGradient",
                y_max=max(3.2, max(rt_vals) + 0.8 if rt_vals else 3.2),
            )
            rt_ticks = _tick_labels(rt_dates, slots=5)

            type_counts = _source_type_distribution(current_rows)
            raw_total_types = int(sum(type_counts.values()))
            total_types = max(1, raw_total_types)
            pdf_val = int(type_counts.get("PDF", 0))
            txt_val = int(type_counts.get("TXT", 0))
            url_val = int(type_counts.get("URL", 0))
            if raw_total_types > 0:
                pdf_pct = int(round((pdf_val / total_types) * 100))
                txt_pct = int(round((txt_val / total_types) * 100))
                url_pct = max(0, 100 - pdf_pct - txt_pct)
                donut_bg = (
                    f"conic-gradient(#f45b9a 0 {pdf_pct}%, "
                    f"#4f83ff {pdf_pct}% {pdf_pct + txt_pct}%, "
                    f"#2db56f {pdf_pct + txt_pct}% 100%)"
                )
            else:
                pdf_pct = 0
                txt_pct = 0
                url_pct = 0
                donut_bg = "conic-gradient(#edf1f8 0 100%)"

            top_sources_rows = _top_sources(current_rows, limit=5)
            top_questions_rows = _top_questions(current_rows, limit=5)
            heat_grid = _heatmap_cells(current_rows)
            heat_html = _analytics_heatmap_html(heat_grid)
            insights = _analytics_insights(current_rows, type_counts, avg_response_s)

            metric_cols = st.columns(4, gap="small")
            metric_specs = [
                ("chat", "Total Messages", f"{total_messages}", summary.get("msg_delta", "0.0%"), "↑", "up"),
                ("user", "Unique Users", f"{unique_users}", summary.get("users_delta", "0.0%"), "↑", "up"),
                (
                    "target",
                    "Avg. Response Time",
                    f"{avg_response_s:.2f}s",
                    summary.get("rt_delta", "0.0%"),
                    "↓" if bool(summary.get("rt_up", False)) is False else "↑",
                    "down-good" if bool(summary.get("rt_up", False)) is False else "up",
                ),
                ("file", "Sources Used", f"{sources_used}", summary.get("src_delta", "0.0%"), "↑", "up"),
            ]
            for col, (icon_name, label, value, delta_text, trend_arrow, trend_class) in zip(metric_cols, metric_specs):
                with col:
                    st.markdown(
                        f"""
<div class="analytics-metric-card">
  <div class="analytics-metric-ico">{ui_icon(icon_name, size=24)}</div>
  <div>
    <p class="analytics-metric-title">{label}</p>
    <p class="analytics-metric-value">{value}</p>
    <p class="analytics-metric-sub {trend_class}">{trend_arrow} {delta_text} vs last {period_days} days</p>
  </div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

            left_main, right_main = st.columns([3.55, 1.15], gap="medium", vertical_alignment="top")

            with left_main:
                with st.container(key="analytics_usage_chart", border=False):
                    g_left, g_right = st.columns([5.0, 1.0], gap="small", vertical_alignment="center")
                    with g_right:
                        st.selectbox(
                            "Usage Granularity",
                            ["Daily", "Weekly"],
                            key="analytics_granularity",
                            label_visibility="collapsed",
                        )
                    st.markdown(
                        f"""
<div class="analytics-chart-card">
  <div class="analytics-chart-head">
    <h4 class="analytics-chart-title">Messages Over Time</h4>
    <span class="analytics-subhead"></span>
  </div>
  {usage_svg}
  <div class="analytics-xlabels">{"".join(f"<span>{escape(lbl)}</span>" for lbl in usage_ticks)}</div>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.container(key="analytics_lower_row"):
                    q_col, r_col, i_col = st.columns([1.35, 1.3, 1.2], gap="medium", vertical_alignment="top")

                    with q_col:
                        if not top_questions_rows:
                            top_questions_html = '<div class="muted-note">No question activity in this range.</div>'
                        else:
                            top_questions_rows_html: list[str] = []
                            for question, count in top_questions_rows:
                                q_label = " ".join(str(question).split())
                                top_questions_rows_html.append(
                                    f'<div class="analytics-table-row"><span class="analytics-table-name">{escape(q_label)}</span><span class="analytics-table-val">{int(count)}</span></div>'
                                )
                            top_questions_html = "".join(top_questions_rows_html)

                        st.markdown(
                            f"""
<div class="analytics-chart-card analytics-card-short analytics-card-top-questions">
  <div class="analytics-chart-head">
    <h4 class="analytics-chart-title">Top Questions</h4>
    <span class="muted-note">Messages</span>
  </div>
  <div class="analytics-table analytics-table-questions">{top_questions_html}</div>
  <a class="view-all view-all-link" style="margin-top:10px;" href="{app_href(page='chat')}" target="_self">View all questions →</a>
</div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with r_col:
                        st.markdown(
                            f"""
<div class="analytics-chart-card analytics-card-short">
  <div class="analytics-chart-head">
    <h4 class="analytics-chart-title">Response Time (seconds)</h4>
    <span class="analytics-subhead"></span>
  </div>
  {rt_svg}
  <div class="analytics-xlabels">{"".join(f"<span>{escape(lbl)}</span>" for lbl in rt_ticks)}</div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with i_col:
                        icon_classes = ["", "blue", "purple"]
                        icon_names = ["activity", "bar_chart", "target"]
                        insight_rows: list[str] = []
                        for idx, insight in enumerate(insights):
                            icon_class = icon_classes[idx] if idx < len(icon_classes) else ""
                            icon_name = icon_names[idx] if idx < len(icon_names) else "spark"
                            insight_rows.append(
                                f'<div class="analytics-insight-item"><span class="analytics-insight-ico {icon_class}">{ui_icon(icon_name, size=16)}</span><div class="analytics-insight-text">{escape(insight)}</div></div>'
                            )
                        st.markdown(
                            f"""
<div class="analytics-chart-card analytics-card-insights">
  <div class="analytics-chart-head"><h4 class="analytics-chart-title">Insights</h4></div>
  {''.join(insight_rows)}
</div>
                            """,
                            unsafe_allow_html=True,
                        )

            with right_main:
                with st.container(key="analytics_right_rail"):
                    with st.container(key="analytics_source_types", border=False):
                        st.markdown(
                            f"""
<div class="analytics-side-card">
  <div class="analytics-chart-head"><h4 class="analytics-chart-title">Messages by Source Type</h4></div>
  <div class="analytics-donut-wrap">
    <div class="analytics-donut" style="background:{donut_bg};"></div>
    <div class="analytics-donut-legend">
      <div class="analytics-donut-row"><span class="analytics-donut-left"><span class="analytics-dot" style="background:#f45b9a;"></span>PDF</span><span>{pdf_val} ({pdf_pct}%)</span></div>
      <div class="analytics-donut-row"><span class="analytics-donut-left"><span class="analytics-dot" style="background:#4f83ff;"></span>TXT</span><span>{txt_val} ({txt_pct}%)</span></div>
      <div class="analytics-donut-row"><span class="analytics-donut-left"><span class="analytics-dot" style="background:#2db56f;"></span>URL</span><span>{url_val} ({url_pct}%)</span></div>
    </div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with st.container(key="analytics_top_sources", border=False):
                        if not top_sources_rows:
                            top_sources_html = '<div class="muted-note">No sources used in this range.</div>'
                            top_sources_link = ""
                        else:
                            top_sources_rows_html: list[str] = []
                            for name, count in top_sources_rows:
                                label = format_source_name_for_ui(name, "pdf", max_len=64)
                                label = " ".join(str(label).split())
                                top_sources_rows_html.append(
                                    f'<div class="analytics-table-row"><span class="analytics-table-name">{escape(label)}</span><span class="analytics-table-val">{int(count)}</span></div>'
                                )
                            top_sources_html = "".join(top_sources_rows_html)
                            top_sources_link = f'<a class="view-all view-all-link" style="margin-top:8px;" href="{app_href(page="sources")}" target="_self">View all sources →</a>'

                        st.markdown(
                            f"""
<div class="analytics-side-card top-sources">
  <div class="analytics-chart-head"><h4 class="analytics-chart-title">Top Sources by Messages</h4></div>
  <div class="analytics-table">{top_sources_html}</div>
  {top_sources_link}
</div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with st.container(key="analytics_heatmap", border=False):
                        st.markdown(
                            f"""
<div class="analytics-side-card heatmap">
  <div class="analytics-chart-head"><h4 class="analytics-chart-title">User Activity Heatmap</h4></div>
  <div class="analytics-heat-wrap">
    {heat_html}
    <div class="hm-hours"><span>12 AM</span><span>6 AM</span><span>12 PM</span><span>6 PM</span><span>11 PM</span></div>
    <div class="hm-scale"><span>Low Activity</span><span class="hm-bar"></span><span>High Activity</span></div>
  </div>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
            st.stop()

        avg_conf = 0.0
        if st.session_state.confidence_history:
            avg_conf = sum(float(x) for x in st.session_state.confidence_history) / max(
                1, len(st.session_state.confidence_history)
            )
        avg_conf_pct = int(round(max(0.0, min(1.0, avg_conf)) * 100))

        with st.container(key="dashboard_header_row"):
            top_l, top_r = st.columns([3.6, 1.4], gap="small", vertical_alignment="center")
            with top_l:
                welcome_name = " ".join(str(user_display_name or "User").split()).strip() or "User"
                st.markdown(
                    f"""
<div class="hero-title-wrap">
<h1 class="title">Welcome back, {escape(welcome_name)} 👋</h1>
<p class="subtitle">Ask anything about your document and get accurate answers with sources.</p>
</div>
                    """,
                    unsafe_allow_html=True,
                )
            with top_r:
                st.markdown('<div class="top-actions-wrap">', unsafe_allow_html=True)
                n1, n2, n3 = st.columns([1.2, 0.38, 0.95], gap="small", vertical_alignment="center")
                with n1:
                    st.markdown('<div class="badge-btn">', unsafe_allow_html=True)
                    if st.button("+ New Chat", key="new_chat"):
                        start_new_chat_and_go_to_chat()
                    st.markdown("</div>", unsafe_allow_html=True)
                with n2:
                    render_theme_toggle("dashboard_header")
                with n3:
                    render_user_menu("dashboard_header")
                st.markdown("</div>", unsafe_allow_html=True)

        with st.container(key="dashboard_stats_row"):
            stats_col, top_col = st.columns([3.6, 1.4], gap="small")
            with stats_col:
                st.markdown(
                    f"""
<div class="metric-grid">
  <div class="metric-card panel">
    <div class="metric-icon">{ui_icon("file", size=20)}</div>
    <div>
      <p class="metric-label">Total Sources</p>
      <p class="metric-value">{st.session_state.total_sources}</p>
      <p class="metric-sub">Across all formats</p>
    </div>
  </div>
  <div class="metric-card panel">
    <div class="metric-icon">{ui_icon("layers", size=20)}</div>
    <div>
      <p class="metric-label">Total Chunks</p>
      <p class="metric-value">{st.session_state.chunk_count:,}</p>
      <p class="metric-sub">Indexed successfully</p>
    </div>
  </div>
  <div class="metric-card panel">
    <div class="metric-icon">{ui_icon("chat", size=20)}</div>
    <div>
      <p class="metric-label">Total Queries</p>
      <p class="metric-value">{st.session_state.query_count}</p>
      <p class="metric-sub">This session</p>
    </div>
  </div>
  <div class="metric-card panel">
    <div class="metric-icon">{ui_icon("target", size=20)}</div>
    <div>
      <p class="metric-label">Avg. Accuracy</p>
      <p class="metric-value">{avg_conf_pct}%</p>
      <p class="metric-sub">Retrieval accuracy</p>
    </div>
  </div>
</div>
                    """,
                    unsafe_allow_html=True,
                )

            with top_col:
                with st.container(key="panel_top_sources", border=True):
                    st.markdown(
                        f'<div class="row-head"><h4 class="h4">{ui_icon("archive", cls="top-icon")}Top Sources</h4><a class="view-all view-all-link" href="{app_href(page="sources")}" target="_self">View all</a></div>',
                        unsafe_allow_html=True,
                    )

                    usage = dict(st.session_state.source_usage)
                    if not usage:
                        st.markdown(
                            '<div class="muted-note">No source usage yet. Ask questions to populate this panel.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        rows = sorted(usage.items(), key=lambda kv: int(kv[1]), reverse=True)[:4]
                        total = max(1, sum(int(v) for _, v in rows))
                        source_by_key = {source_key_from_item(src): src for src in st.session_state.indexed_sources}
                        for key, count in rows:
                            src = source_by_key.get(str(key), {})
                            src_name = format_source_name_for_ui(
                                str(src.get("source_name", "unknown")),
                                str(src.get("source_type", "pdf")),
                                max_len=26,
                            )
                            pct = int(round((int(count) / total) * 100))
                            stype = source_badge(str(src.get("source_type", "pdf")))
                            st.markdown(
                                f"""
<div class="top-row">
  <div class="top-line">
    <span class="top-name">{source_type_icon_html(stype, size=16)} {escape(src_name)}</span>
    <span class="top-pct">{pct}%</span>
  </div>
  <div class="bar-bg"><div class="bar-fill" style="width:{pct}%"></div></div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )
        with st.container(key="dashboard_content_row"):
            main_left, main_right = st.columns([3.6, 1.4], gap="small")

            with main_left:
                with st.container(key="panel_ask", border=True):
                    st.markdown(
                        f'<div class="row-head"><h4 class="h4">{ui_icon("chat", cls="section-ico")}Ask a Question</h4></div>',
                        unsafe_allow_html=True,
                    )

                    q_col, send_col = st.columns([9.1, 0.9], gap="small")
                    with q_col:
                        st.text_input(
                            "Ask one question",
                            key="question_input",
                            label_visibility="collapsed",
                            placeholder="Ask anything about your documents...",
                        )
                    with send_col:
                        send_clicked = st.button("➤", key="ask_send_btn", type="primary")

                    source_options: list[tuple[str, str]] = [("All Sources", "ALL")]
                    for src in st.session_state.indexed_sources:
                        source_options.append((source_option_label(src), source_key_from_item(src)))
                    valid_keys = {key for _, key in source_options}
                    if st.session_state.selected_source_key not in valid_keys:
                        st.session_state.selected_source_key = "ALL"
                    option_labels = [label for label, _ in source_options]
                    option_keys = [key for _, key in source_options]
                    selected_index = option_keys.index(st.session_state.selected_source_key)

                    with st.container(key="phase3_controls", border=True):
                        pc1, pc2, pc3, pc4 = st.columns([1, 1, 1.35, 1], gap="small")
                        with pc1:
                            tcol, swcol = st.columns([4.3, 1], gap="small")
                            with tcol:
                                st.markdown('<div class="phase3-title">Rewrite Query ⓘ</div>', unsafe_allow_html=True)
                            with swcol:
                                st.toggle("Rewrite Query", key="rewrite_enabled", label_visibility="collapsed")
                        with pc2:
                            tcol, swcol = st.columns([4.3, 1], gap="small")
                            with tcol:
                                st.markdown('<div class="phase3-title">Hybrid Search ⓘ</div>', unsafe_allow_html=True)
                            with swcol:
                                st.toggle("Hybrid Search", key="hybrid_enabled", label_visibility="collapsed")
                        with pc3:
                            st.markdown('<div class="phase3-title">Filter by Source ⓘ</div>', unsafe_allow_html=True)
                            chosen_label = st.selectbox(
                                "Source filter",
                                options=option_labels,
                                index=selected_index,
                                key="source_filter_dropdown",
                                label_visibility="collapsed",
                            )
                            st.session_state.selected_source_key = option_keys[option_labels.index(chosen_label)]
                        with pc4:
                            tcol, swcol = st.columns([4.3, 1], gap="small")
                            with tcol:
                                st.markdown('<div class="phase3-title">Rerank Results ⓘ</div>', unsafe_allow_html=True)
                            with swcol:
                                st.toggle("Rerank Results", key="rerank_enabled", label_visibility="collapsed")

                    st.markdown(
                        f'<div class="row-head" style="margin-top:14px;"><h4 class="h4" style="font-size:17px;">{ui_icon("lightbulb", cls="suggest-icon")}Suggested Questions</h4></div>',
                        unsafe_allow_html=True,
                    )
                    suggestions = list(st.session_state.suggested_questions)[:3]
                    sq1, sq2, sq3 = st.columns(3, gap="small")
                    for idx, col in enumerate([sq1, sq2, sq3]):
                        with col:
                            q = suggestions[idx] if idx < len(suggestions) else "No suggestion yet"
                            disabled = idx >= len(suggestions)
                            st.markdown('<div class="chip-btn">', unsafe_allow_html=True)
                            if st.button(f"{q} ➜", key=f"suggestion_btn_{idx}", disabled=disabled, use_container_width=True):
                                st.session_state.pending_question = q
                                st.session_state.pending_auto_ask = True
                                st.rerun()
                            st.markdown("</div>", unsafe_allow_html=True)

                    if send_clicked:
                        st.session_state.ask_error = ""
                        if not has_indexed_content():
                            st.session_state.ask_error = "Please add and index at least one source first."
                        elif not st.session_state.question_input.strip():
                            st.session_state.ask_error = "Please enter a question."
                        else:
                            try:
                                handle_user_question(st.session_state.question_input.strip())
                                st.rerun()
                            except Exception as exc:
                                st.session_state.ask_error = str(exc)

                    if st.session_state.ask_error:
                        st.markdown(f'<div class="warn">{escape(st.session_state.ask_error)}</div>', unsafe_allow_html=True)

                    render_answer_panel()

            with main_right:
                with st.container(key="panel_activity", border=True):
                    st.markdown(
                        f'<div class="row-head"><h4 class="h4">{ui_icon("activity", cls="top-icon")}Recent Activity</h4><a class="view-all view-all-link" href="{app_href(page="analytics")}" target="_self">View all</a></div>',
                        unsafe_allow_html=True,
                    )
                    activities = list(st.session_state.activity_items)[:4]
                    if not activities:
                        st.markdown('<div class="muted-note">No activity yet.</div>', unsafe_allow_html=True)
                    else:
                        for item in activities:
                            title = escape(str(item.get("title", "")))
                            subtitle = escape(str(item.get("subtitle", "")))
                            time_text = escape(str(item.get("time", "just now")))
                            icon_name = "check_circle" if "Answer generated" in title else ("globe" if "indexed" in title.lower() else "chat")
                            icon_cls = " green" if "generated" in title.lower() or "indexed" in title.lower() else ""
                            st.markdown(
                                f"""
<div class="activity-item">
  <div class="activity-left">
    <div class="activity-icon{icon_cls}">{ui_icon(icon_name, cls="activity-status-icon", size=14)}</div>
    <div>
      <div class="activity-title">{title}</div>
      <div class="activity-sub">{subtitle}</div>
    </div>
  </div>
  <div class="activity-time">{time_text}</div>
</div>
                                """,
                                unsafe_allow_html=True,
                            )

            with st.container(key="panel_recent_chats_right", border=True):
                st.markdown(
                    f'<div class="row-head"><h4 class="h4">{ui_icon("chat", cls="top-icon")}Recent Chats</h4><a class="view-all view-all-link" href="{app_href(page="chat")}" target="_self">View all</a></div>',
                    unsafe_allow_html=True,
                )
                rows = chat_session_rows(limit=4)
                if not rows:
                    st.markdown('<div class="muted-note">No recent chats yet.</div>', unsafe_allow_html=True)
                else:
                    for row in rows:
                        title = escape(str(row.get("title", "New Chat")))
                        source = escape(str(row.get("source", "")))
                        time_text = escape(str(row.get("time", "just now")))
                        badge = escape(str(row.get("source_type", "CHAT")))
                        st.markdown(
                            f"""
<div class="activity-item">
  <div class="activity-left">
    <div class="activity-icon">{ui_icon("chat", cls="activity-status-icon", size=14)}</div>
    <div>
      <div class="activity-title">{title}</div>
      <div class="activity-sub">{source} • {time_text}</div>
    </div>
  </div>
  <span class="pill">{badge}</span>
</div>
                            """,
                            unsafe_allow_html=True,
                        )
