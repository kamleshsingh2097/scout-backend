"""
Centralized configuration loader reading from .env.
Every module imports settings from here instead of calling os.getenv() directly.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

ALLOWED_PORTALS: tuple[str, ...] = ("client", "public", "admin")


def _get_list(env_name: str, default: str) -> list[str]:
    raw_value = os.getenv(env_name, default)
    return [item.strip() for item in raw_value.split(",") if item.strip()]


class Settings:
    # LLM settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    MAX_OUTPUT_TOKENS: int = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))
    # Auto-generated starter questions (rebuilt after a sync that changes a portal's docs)
    SUGGESTIONS_ENABLED: bool = os.getenv("SUGGESTIONS_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    SUGGESTIONS_COUNT: int = max(1, int(os.getenv("SUGGESTIONS_COUNT", "5")))
    SUGGESTIONS_MAX_PAGES: int = max(5, int(os.getenv("SUGGESTIONS_MAX_PAGES", "60")))
    LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    # Backup model used automatically when the primary model errors or times out.
    # Leave empty (or equal to GEMINI_MODEL) to disable fallback.
    FALLBACK_MODEL: str = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash").strip()

    # Phase 2 OpenAI-compatible settings (inactive when LLM_PROVIDER=gemini)
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

    # Embeddings & retrieval
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    RETRIEVAL_MODE: str = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    CANDIDATES: int = int(os.getenv("CANDIDATES", "20"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))
    VECTOR_WEIGHT: float = float(os.getenv("VECTOR_WEIGHT", "1.0"))
    BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "1.0"))
    REFUSAL_DISTANCE: float = float(os.getenv("REFUSAL_DISTANCE", "1.4"))
    BM25_MIN_SCORE: float = float(os.getenv("BM25_MIN_SCORE", "3.0"))
    CHUNK_WORDS: int = int(os.getenv("CHUNK_WORDS", "160"))
    # --- Chat context: TOKEN BUDGET + ROLLING SUMMARY (tune per model) ---
    MODEL_CONTEXT_WINDOW: int = int(os.getenv("MODEL_CONTEXT_WINDOW", "32000"))
    RESERVED_FOR_OUTPUT: int = int(os.getenv("RESERVED_FOR_OUTPUT", "1500"))
    HISTORY_BUDGET: int = int(os.getenv("HISTORY_BUDGET", "4000"))
    SUMMARY_MAX_TOKENS: int = int(os.getenv("SUMMARY_MAX_TOKENS", "400"))
    MIN_RECENT_MESSAGES: int = max(1, int(os.getenv("MIN_RECENT_MESSAGES", "4")))
    MAX_INPUT_TOKENS: int = int(os.getenv("MAX_INPUT_TOKENS", "4000"))
    # Room kept free for retrieved doc chunks and tool declarations inside the window
    OVERHEAD_RESERVE_TOKENS: int = int(os.getenv("OVERHEAD_RESERVE_TOKENS", "3500"))
    # Search retries (original query -> query + last topic -> keyword-only query)
    MAX_SEARCH_ATTEMPTS: int = max(1, int(os.getenv("MAX_SEARCH_ATTEMPTS", "3")))

    # Paths
    DOCUSAURUS_DIR: Path = Path(os.getenv("DOCUSAURUS_DIR", str(BASE_DIR / "docusaurus"))).resolve()
    INDEXES_DIR: Path = Path(os.getenv("INDEXES_DIR", str(BASE_DIR / "data" / "indexes"))).resolve()
    SESSIONS_DIR: Path = Path(os.getenv("SESSIONS_DIR", str(BASE_DIR / "data" / "sessions"))).resolve()
    LOGS_DIR: Path = Path(os.getenv("LOGS_DIR", str(BASE_DIR / "logs"))).resolve()
    AUTO_SYNC: bool = os.getenv("AUTO_SYNC", "true").strip().lower() in ("1", "true", "yes")

    # Strict per-portal keys
    PORTAL_KEYS: dict[str, str] = {
        "client": os.getenv("PORTAL_KEY_CLIENT", ""),
        "public": os.getenv("PORTAL_KEY_PUBLIC", ""),
        "admin": os.getenv("PORTAL_KEY_ADMIN", ""),
    }
    SYNC_ADMIN_KEY: str = os.getenv("SYNC_ADMIN_KEY", "")

    # Which folder under docusaurus/docs/ holds each portal's documentation
    # (falls back to the old layout docs/<portal>/ when the folder below does not exist)
    PORTAL_DOC_FOLDERS: dict[str, str] = {
        "client": os.getenv("DOCS_FOLDER_CLIENT", "client-documentation").strip().strip("/"),
        "public": os.getenv("DOCS_FOLDER_PUBLIC", "govcon360-system-documentation").strip().strip("/"),
        "admin": os.getenv("DOCS_FOLDER_ADMIN", "admin-documentation").strip().strip("/"),
    }

    # Per-portal Docusaurus base URLs for citation links.
    # Empty = use the portal's docs folder name, e.g. /client-documentation
    PORTAL_BASE_URLS: dict[str, str] = {
        "client": os.getenv("BASE_URL_CLIENT", "").strip().rstrip("/"),
        "public": os.getenv("BASE_URL_PUBLIC", "").strip().rstrip("/"),
        "admin": os.getenv("BASE_URL_ADMIN", "").strip().rstrip("/"),
    }

    # Network & guardrails
    CORS_ORIGINS: list[str] = _get_list(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:3001,http://localhost:3002,http://127.0.0.1:3000",
    )
    RATE_LIMIT_REQUESTS: int = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
    RATE_LIMIT_WINDOW_SECONDS: int = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    # Only trust X-Forwarded-For when running behind a proxy that sets/overwrites it.
    TRUST_PROXY: bool = os.getenv("TRUST_PROXY", "false").strip().lower() in ("1", "true", "yes")
    MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))


settings = Settings()