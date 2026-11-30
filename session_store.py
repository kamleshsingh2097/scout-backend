"""
Persistent chat sessions (JSON file), isolated per portal.

Layout of data/sessions/sessions.json:
    { "<portal_id>": { "<session_id>": { ...session... } } }

Only PII-masked text is ever stored here.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chat_utils import build_rolling_chat_summary
from context_manager import messages_from_turns, new_message
from config import ALLOWED_PORTALS, settings
from logger_config import get_logger

logger = get_logger(__name__)

TITLE_MAX_CHARS = 40


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SessionStore:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory or settings.SESSIONS_DIR)
        self.path = self.directory / "sessions.json"
        self._lock = threading.RLock()

    # -- file helpers -------------------------------------------------------
    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {portal: {} for portal in ALLOWED_PORTALS}
        try:
            raw = self.path.read_text(encoding="utf-8").strip()
            data = json.loads(raw) if raw else {}
        except (OSError, json.JSONDecodeError):
            backup = self.path.with_name(f"sessions.corrupt-{int(time.time())}.json")
            logger.exception("Could not read %s; moving it to %s", self.path, backup.name)
            try:
                os.replace(self.path, backup)
            except OSError:
                pass
            data = {}
        for portal in ALLOWED_PORTALS:
            data.setdefault(portal, {})
        return data

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic swap: a crash never leaves a half-written file

    # -- public API ---------------------------------------------------------
    def get(self, portal_id: str, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._read().get(portal_id, {}).get(session_id)

    def list(self, portal_id: str) -> list[dict[str, Any]]:
        with self._lock:
            sessions = self._read().get(portal_id, {})
        items = [
            {
                "session_id": s["session_id"],
                "title": s.get("title") or "New chat",
                "chat_summary": s.get("chat_summary", ""),
                "total_tokens": s.get("total_tokens", 0),
                "turn_count": len(s.get("turns", [])),
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
            }
            for s in sessions.values()
            if s.get("turns")
        ]
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def append_turn(
        self,
        portal_id: str,
        session_id: str,
        turn: dict[str, Any],
        user_tokens: int = 0,
        assistant_tokens: int = 0,
        state: dict[str, Any] | None = None,
        estimated: bool = False,
    ) -> dict[str, Any]:
        """
        Save one question/answer turn. The FULL message list is kept (with a token_count per message,
        counted once, here); the summary fields only control what is sent to the model.
        """
        with self._lock:
            data = self._read()
            sessions = data.setdefault(portal_id, {})
            session = sessions.get(session_id)
            now = _now()

            if session is None:
                title = " ".join(str(turn.get("question", "")).split())
                if len(title) > TITLE_MAX_CHARS:
                    title = title[: TITLE_MAX_CHARS - 3] + "..."
                session = {
                    "session_id": session_id,
                    "portal_id": portal_id,
                    "title": title or "New chat",
                    "chat_summary": "",
                    "total_tokens": 0,
                    "created_at": now,
                    "updated_at": now,
                    "turns": [],
                }
                sessions[session_id] = session

            # Sessions saved before token budgets existed get their message list built once, here
            if "messages" not in session:
                session["messages"] = messages_from_turns(session["turns"])
            session.setdefault("summary", "")
            session.setdefault("summary_tokens", 0)
            session.setdefault("summarized_up_to", 0)
            session.setdefault("state", {})

            turn = dict(turn)
            turn["turn_id"] = len(session["turns"]) + 1
            turn["timestamp"] = now
            session["turns"].append(turn)

            next_id = (session["messages"][-1]["id"] if session["messages"] else 0) + 1
            session["messages"].append(
                new_message(next_id, "user", str(turn.get("question", "")), user_tokens, now, estimated)
            )
            session["messages"].append(
                new_message(next_id + 1, "assistant", str(turn.get("answer", "")), assistant_tokens, now, estimated)
            )
            if state is not None:
                session["state"] = state

            session["total_tokens"] += int(turn.get("usage", {}).get("total_tokens", 0) or 0)
            session["updated_at"] = now
            session["chat_summary"] = build_rolling_chat_summary(session["turns"])

            self._write(data)
            return session

    def set_summary(
        self, portal_id: str, session_id: str, summary: str, summary_tokens: int, upto_message_id: int
    ) -> bool:
        """Save a new rolling summary. Only moves forward, so a late or duplicate run can never undo newer work."""
        with self._lock:
            data = self._read()
            session = data.get(portal_id, {}).get(session_id)
            if not session or upto_message_id <= int(session.get("summarized_up_to", 0) or 0):
                return False
            session["summary"] = summary
            session["summary_tokens"] = int(summary_tokens)
            session["summarized_up_to"] = int(upto_message_id)
            self._write(data)
            return True

    def delete(self, portal_id: str, session_id: str) -> bool:
        with self._lock:
            data = self._read()
            if session_id not in data.get(portal_id, {}):
                return False
            del data[portal_id][session_id]
            self._write(data)
            return True
