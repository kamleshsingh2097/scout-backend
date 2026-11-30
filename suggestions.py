"""
Auto-generated starter questions for each portal, rebuilt whenever its docs change.

Flow (runs after a sync, once per portal whose docs changed):
  1. Build a small digest of every page: title, section headings, first ~55 words (no model call).
  2. Send all digests of ONE portal to the LLM in a single request and ask for a short description
     plus a handful of starter questions.
  3. Keep only the questions that the portal's own search can actually answer
     (uses the local embedding/BM25 search, no extra LLM calls).
  4. Save the result next to the portal's index: data/indexes/<portal>/suggestions.json
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from typing import Any

from config import settings
from logger_config import get_logger

logger = get_logger(__name__)

INTRO_WORDS = 55
MAX_HEADINGS = 6
MAX_QUESTION_CHARS = 90
MAX_DESCRIPTION_CHARS = 120

SYSTEM_INSTRUCTION = (
    "You write starter questions for a documentation chatbot. "
    "You are given a digest of the pages of ONE documentation portal. "
    "Use ONLY what the digest says. Never invent features, names or numbers. "
    "Reply with a single JSON object and nothing else."
)


# ---------------------------------------------------------------------------
# 1. Page digests (mechanical, no model call)
# ---------------------------------------------------------------------------

def _plain(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)           # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)        # links -> label
    text = re.sub(r"<[^>]+>", " ", text)                         # html/jsx tags
    text = re.sub(r"[`*_>#|]+", " ", text)                       # markdown marks
    return re.sub(r"\s+", " ", text).strip()


def build_page_digests(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One digest per page: title, up to 6 section headings, first ~55 words. Duplicate titles collapse."""
    pages: dict[str, dict[str, Any]] = {}
    for record in records:  # records are stored in document/chunk order
        doc = record["document"]
        page = pages.setdefault(
            doc,
            {
                "document": doc,
                "title": record.get("title", doc),
                "category": record.get("category", ""),
                "headings": [],
                "intro": "",
            },
        )
        section = (record.get("section") or "").split(" > ")[-1].strip()
        if section and section not in page["headings"] and len(page["headings"]) < MAX_HEADINGS:
            page["headings"].append(_plain(section))
        if not page["intro"]:
            words = _plain(record.get("text", "")).split()
            page["intro"] = " ".join(words[:INTRO_WORDS])

    digests: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for page in pages.values():
        key = page["title"].strip().lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        digests.append(page)
    return _limit_pages(digests, settings.SUGGESTIONS_MAX_PAGES)


def _limit_pages(digests: list[dict[str, Any]], max_pages: int) -> list[dict[str, Any]]:
    """
    Large portals (many sections, e.g. developer docs) would make the request big. Keep at most
    `max_pages`, taking pages round-robin from each top-level section so every area is represented.
    """
    if len(digests) <= max_pages:
        return digests
    groups: dict[str, list[dict[str, Any]]] = {}
    for digest in digests:
        top = (digest.get("category") or "").split("/")[0] or "(root)"
        groups.setdefault(top, []).append(digest)
    picked: list[dict[str, Any]] = []
    while len(picked) < max_pages and any(groups.values()):
        for pages_in_group in groups.values():
            if pages_in_group and len(picked) < max_pages:
                picked.append(pages_in_group.pop(0))
    return picked


def build_prompt(portal_id: str, digests: list[dict[str, Any]], wanted: int) -> str:
    lines = [f"Portal: {portal_id}", "", "Pages:"]
    for digest in digests:
        lines.append(f"- Title: {digest['title']}")
        if digest["headings"]:
            lines.append(f"  Sections: {'; '.join(digest['headings'])}")
        if digest["intro"]:
            lines.append(f"  Starts with: {digest['intro']}")
    lines += [
        "",
        "Return JSON exactly like:",
        '{"description": "...", "questions": ["...", "..."]}',
        "",
        "Rules:",
        "- description: a short lowercase phrase, at most 12 words, no trailing period, "
        "saying what this portal's docs cover (it is shown after 'Ask me anything about the portal docs -').",
        f"- questions: {wanted} different questions a real user would type, each under 70 characters, "
        "like 'How do I ...?' or 'What is ...?'.",
        "- Every question must be answerable from one of the pages above.",
        "- Spread the questions over different pages. Do not repeat a question.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Parsing and validation of the model output
# ---------------------------------------------------------------------------

def parse_model_output(text: str) -> tuple[str, list[str]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("model reply contained no JSON object")
    data = json.loads(cleaned[start:end + 1])

    description = str(data.get("description", "")).strip().rstrip(".")
    description = " ".join(description.split())[:MAX_DESCRIPTION_CHARS]
    if len(description) > 1 and description[0].isupper() and description[1].islower():
        description = description[0].lower() + description[1:]

    questions: list[str] = []
    seen: set[str] = set()
    for item in data.get("questions", []):
        question = " ".join(str(item).split())
        key = question.lower()
        if 8 <= len(question) <= MAX_QUESTION_CHARS and key not in seen:
            seen.add(key)
            questions.append(question)
    return description, questions


def keep_answerable(store, questions: list[str], limit: int) -> list[str]:
    """Drop questions the portal's own search cannot answer (local search only, no LLM call)."""
    kept: list[str] = []
    for question in questions:
        try:
            found = store.filter_relevant(store.search(question, k=settings.TOP_K))
        except Exception:
            logger.exception("[%s] Search check failed for %r", store.portal_id, question)
            continue
        if found:
            kept.append(question)
        else:
            logger.info("[%s] Dropped unanswerable suggestion: %s", store.portal_id, question)
        if len(kept) >= limit:
            break
    return kept


# ---------------------------------------------------------------------------
# 3. Storage + refresh after sync
# ---------------------------------------------------------------------------

def docs_fingerprint(manifest: dict[str, dict[str, Any]]) -> str:
    material = json.dumps(
        sorted((name, info.get("hash", "")) for name, info in manifest.items()), ensure_ascii=False
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class SuggestionService:
    def __init__(self, registry, llm_client) -> None:
        self.registry = registry
        self.llm_client = llm_client
        self._lock = threading.Lock()

    def _path(self, portal_id: str):
        return self.registry.get_store(portal_id).storage_dir / "suggestions.json"

    def load(self, portal_id: str) -> dict[str, Any] | None:
        path = self._path(portal_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("[%s] Could not read %s", portal_id, path)
            return None

    def _save(self, portal_id: str, payload: dict[str, Any]) -> None:
        path = self._path(portal_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def refresh_portal(self, portal_id: str) -> str:
        """Returns: generated | unchanged | skipped | failed"""
        if not settings.SUGGESTIONS_ENABLED:
            return "skipped"

        store = self.registry.get_store(portal_id)
        path = self._path(portal_id)

        if not store.manifest:  # no docs (anymore): nothing to suggest
            path.unlink(missing_ok=True)
            return "skipped"

        fingerprint = docs_fingerprint(store.manifest)
        existing = self.load(portal_id)
        if existing and existing.get("fingerprint") == fingerprint:
            return "unchanged"

        digests = build_page_digests(store.records)
        if not digests:
            return "skipped"

        wanted = settings.SUGGESTIONS_COUNT + 2  # a little extra: some get dropped by the search check
        try:
            text, model = self.llm_client.generate_json_sync(
                prompt=build_prompt(portal_id, digests, wanted),
                system_instruction=SYSTEM_INSTRUCTION,
                portal_id=portal_id,
            )
            description, candidates = parse_model_output(text)
            questions = keep_answerable(store, candidates, settings.SUGGESTIONS_COUNT)
            if not questions:
                raise ValueError("no generated question passed the search check")
        except Exception:
            logger.exception("[%s] Suggestion generation failed; keeping previous suggestions", portal_id)
            return "failed"

        self._save(portal_id, {
            "portal_id": portal_id,
            "description": description,
            "questions": questions,
            "fingerprint": fingerprint,
            "model": model,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        logger.info("[%s] Saved %d suggested questions", portal_id, len(questions))
        return "generated"

    def refresh(self, portal_ids) -> dict[str, str]:
        """Regenerate suggestions for portals whose docs changed since the last generation."""
        results: dict[str, str] = {}
        with self._lock:
            for portal_id in portal_ids:
                try:
                    results[portal_id] = self.refresh_portal(portal_id)
                except Exception:
                    logger.exception("[%s] Suggestion refresh crashed", portal_id)
                    results[portal_id] = "failed"
        return results
