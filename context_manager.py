"""
Chat context management: TOKEN BUDGET + ROLLING SUMMARY.

Every conversation keeps its FULL message list in storage (never deleted for context reasons),
but each LLM request only receives a curated slice:

    1. system prompt                        (sent separately by the LLM client)
    2. "Summary of earlier conversation"    (rolling summary of messages that no longer fit)
    3. exact values the user gave           (structured state, not left to the summary)
    4. recent messages, newest -> oldest until HISTORY_BUDGET is reached, then chronological
    5. the new user message

After answering, a background task folds the messages that fell out of the budget into the
summary (always keeping MIN_RECENT_MESSAGES verbatim), so users never wait for it.
"""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Any

from config import settings
from logger_config import get_logger

logger = get_logger(__name__)

TRUNCATION_NOTE = " ...[truncated]"
MAX_STATE_VALUES = 10


# ---------------------------------------------------------------------------
# Token counting (provider API, with a conservative estimate only as a fallback)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Fallback only (used when the provider's counting API is unavailable): ~3 characters per token."""
    return math.ceil(len(text) / 3) if text else 0


class TokenCounter:
    """Counts tokens with the provider's own counting API; each message is counted ONCE, when saved."""

    def __init__(self, llm_client, timeout_seconds: float = 5.0) -> None:
        self.llm_client = llm_client
        self.timeout_seconds = timeout_seconds
        self._system_cache: dict[str, int] = {}
        self._warned = False

    async def count(self, text: str) -> int:
        if not text:
            return 0
        try:
            return int(await asyncio.wait_for(self.llm_client.count_tokens(text), self.timeout_seconds))
        except Exception as exc:
            if not self._warned:
                logger.warning("Token counting API unavailable (%s); using estimates", type(exc).__name__)
                self._warned = True
            return estimate_tokens(text)

    async def system_tokens(self, portal_id: str, system_text: str) -> int:
        """System prompt size, measured once per portal and cached."""
        if portal_id not in self._system_cache:
            self._system_cache[portal_id] = await self.count(system_text)
        return self._system_cache[portal_id]


class MessageTooLong(ValueError):
    pass


def check_input_size(question_tokens: int) -> None:
    if question_tokens > settings.MAX_INPUT_TOKENS:
        raise MessageTooLong(
            f"Your message is too long ({question_tokens:,} tokens; the limit is "
            f"{settings.MAX_INPUT_TOKENS:,}). Please shorten it and try again."
        )


def validate_budget() -> list[str]:
    """Startup sanity check of the configured budget; returns (and logs) any problems."""
    limit = settings.MODEL_CONTEXT_WINDOW - settings.RESERVED_FOR_OUTPUT
    worst_case = (
        1000  # system prompt, rough
        + settings.SUMMARY_MAX_TOKENS
        + settings.HISTORY_BUDGET
        + settings.MAX_INPUT_TOKENS
        + settings.OVERHEAD_RESERVE_TOKENS
    )
    problems: list[str] = []
    if worst_case > limit:
        problems.append(
            f"Worst-case prompt (~{worst_case:,} tokens) exceeds MODEL_CONTEXT_WINDOW - "
            f"RESERVED_FOR_OUTPUT ({limit:,}). Lower HISTORY_BUDGET / MAX_INPUT_TOKENS or raise the window."
        )
    if settings.MIN_RECENT_MESSAGES < 1:
        problems.append("MIN_RECENT_MESSAGES must be at least 1.")
    for problem in problems:
        logger.warning("Context budget: %s", problem)
    return problems


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def new_message(
    msg_id: int, role: str, content: str, token_count: int, timestamp: str, estimated: bool = False
) -> dict[str, Any]:
    message = {
        "id": msg_id,
        "role": role,
        "content": content,
        "token_count": int(token_count),
        "timestamp": timestamp,
    }
    if estimated:
        message["estimated"] = True
    return message


def messages_from_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the message list for sessions saved before token budgets existed (counts are estimates)."""
    messages: list[dict[str, Any]] = []
    for turn in turns:
        for role, content in (("user", turn.get("question", "")), ("assistant", turn.get("answer", ""))):
            if content:
                messages.append(new_message(
                    len(messages) + 1, role, content, estimate_tokens(content),
                    turn.get("timestamp", ""), estimated=True,
                ))
    return messages


def messages_from_history(history: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Messages for stateless clients that send their own history (counts are estimates)."""
    return [
        new_message(i, h.get("role", "user"), h.get("content", ""), estimate_tokens(h.get("content", "")), "", True)
        for i, h in enumerate(history, start=1)
        if h.get("content")
    ]


def ensure_messages(session: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not session:
        return []
    if "messages" in session:
        return session["messages"]
    return messages_from_turns(session.get("turns", []))


def per_message_cap() -> int:
    """No single history message may take more than half of the history budget."""
    return max(200, settings.HISTORY_BUDGET // 2)


def cap_message(message: dict[str, Any], cap: int) -> dict[str, Any]:
    """Truncate one oversized message so it can never blow the budget on its own."""
    tokens = message["token_count"]
    if tokens <= cap:
        return message
    keep_chars = max(1, int(len(message["content"]) * cap / tokens))
    capped = dict(message)
    capped["content"] = message["content"][:keep_chars].rstrip() + TRUNCATION_NOTE
    capped["token_count"] = cap
    return capped


def select_recent(
    messages: list[dict[str, Any]],
    summarized_up_to: int,
    history_budget: int,
    min_recent: int,
    cap: int,
) -> tuple[list[dict[str, Any]], int]:
    """
    Walk newest -> oldest over the messages NOT yet in the summary, adding them until the budget is
    reached (the last `min_recent` messages are always kept), then return them in chronological order.
    """
    pending = [m for m in messages if m["id"] > summarized_up_to]
    chosen: list[dict[str, Any]] = []
    used = 0
    for message in reversed(pending):
        capped = cap_message(message, cap)
        if len(chosen) < min_recent or used + capped["token_count"] <= history_budget:
            chosen.append(capped)
            used += capped["token_count"]
        else:
            break
    chosen.reverse()
    return chosen, used


def plan_summarization(
    messages: list[dict[str, Any]],
    summarized_up_to: int,
    history_budget: int,
    min_recent: int,
    cap: int,
) -> list[dict[str, Any]]:
    """
    Messages to fold into the summary: only when the unsummarized history exceeds the budget, and only
    the OLDEST ones that fall outside the recent window (so the latest messages stay verbatim).
    """
    pending = [m for m in messages if m["id"] > summarized_up_to]
    if sum(m["token_count"] for m in pending) <= history_budget:
        return []
    recent, _ = select_recent(messages, summarized_up_to, history_budget, min_recent, cap)
    if not recent:
        return []
    first_recent_id = recent[0]["id"]
    return [m for m in pending if m["id"] < first_recent_id]


def messages_to_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in messages
    )


# ---------------------------------------------------------------------------
# Structured state: exact values are stored verbatim, never left to the summary alone
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z'-]{1,30})", re.IGNORECASE)
_CODE_RE = re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]+(?:-[A-Z0-9]+)+\b")
_HASH_ID_RE = re.compile(r"(?<![\w&])#\d{3,}\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_NAICS_RE = re.compile(r"\bNAICS(?:\s+code)?\s*:?\s*\d{2,6}\b", re.IGNORECASE)
_DATE_RES = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}(?:, \d{4})?\b"
    ),
)
_AMOUNT_RE = re.compile(r"(?:[$€£₹]|\b(?:USD|INR|EUR)\s)\s?\d[\d,]*(?:\.\d+)?")


def _merge(existing: list[str], found: list[str]) -> list[str]:
    merged = [v for v in existing if v not in found] + found
    return merged[-MAX_STATE_VALUES:]


def update_state(state: dict[str, Any] | None, user_text: str) -> dict[str, Any]:
    """Pull exact values (name, ids, dates, amounts) out of the user's (PII-masked) text."""
    state = {
        "name": (state or {}).get("name", ""),
        "identifiers": list((state or {}).get("identifiers", [])),
        "dates": list((state or {}).get("dates", [])),
        "amounts": list((state or {}).get("amounts", [])),
    }
    name = _NAME_RE.search(user_text)
    if name:
        state["name"] = name.group(1).capitalize()

    ids: list[str] = []
    for pattern in (_CODE_RE, _HASH_ID_RE, _UUID_RE, _NAICS_RE):
        ids += [m.group(0) for m in pattern.finditer(user_text)]
    state["identifiers"] = _merge(state["identifiers"], list(dict.fromkeys(ids)))

    dates: list[str] = []
    for pattern in _DATE_RES:
        dates += [m.group(0) for m in pattern.finditer(user_text)]
    state["dates"] = _merge(state["dates"], list(dict.fromkeys(dates)))

    amounts = [m.group(0).strip() for m in _AMOUNT_RE.finditer(user_text)]
    state["amounts"] = _merge(state["amounts"], list(dict.fromkeys(amounts)))
    return state


def format_state(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    lines = []
    if state.get("name"):
        lines.append(f"- Name: {state['name']}")
    for key, label in (("identifiers", "Identifiers / codes"), ("dates", "Dates"), ("amounts", "Amounts")):
        if state.get(key):
            lines.append(f"- {label}: {', '.join(state[key])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------

@dataclass
class ContextBuild:
    history: list[dict[str, str]]
    history_tokens: int
    trimmed_messages: int
    summary: str
    summary_tokens: int
    state_text: str
    state_tokens: int
    system_tokens: int
    question_tokens: int
    total_estimate: int
    limit: int
    needs_summary: bool


def build_context(
    *,
    messages: list[dict[str, Any]],
    summarized_up_to: int,
    summary: str,
    summary_tokens: int,
    state: dict[str, Any] | None,
    system_tokens: int,
    question_tokens: int,
) -> ContextBuild:
    cap = per_message_cap()
    recent, used = select_recent(
        messages, summarized_up_to, settings.HISTORY_BUDGET, settings.MIN_RECENT_MESSAGES, cap
    )

    state_text = format_state(state)
    state_tokens = estimate_tokens(state_text)
    limit = settings.MODEL_CONTEXT_WINDOW - settings.RESERVED_FOR_OUTPUT
    fixed = system_tokens + summary_tokens + state_tokens + question_tokens + settings.OVERHEAD_RESERVE_TOKENS

    # Hard guarantee: the whole prompt stays below WINDOW - RESERVED_FOR_OUTPUT
    trimmed = 0
    while len(recent) > 1 and fixed + used > limit:
        used -= recent.pop(0)["token_count"]
        trimmed += 1
    if trimmed:
        logger.warning("Context budget exceeded; dropped %d oldest history message(s) from this prompt", trimmed)

    needs_summary = bool(
        plan_summarization(messages, summarized_up_to, settings.HISTORY_BUDGET, settings.MIN_RECENT_MESSAGES, cap)
    )
    return ContextBuild(
        history=[{"role": m["role"], "content": m["content"]} for m in recent],
        history_tokens=used,
        trimmed_messages=trimmed,
        summary=summary,
        summary_tokens=summary_tokens,
        state_text=state_text,
        state_tokens=state_tokens,
        system_tokens=system_tokens,
        question_tokens=question_tokens,
        total_estimate=fixed + used,
        limit=limit,
        needs_summary=needs_summary,
    )


# ---------------------------------------------------------------------------
# Background summarization
# ---------------------------------------------------------------------------

class ConversationSummarizer:
    """Folds messages that fell out of the budget into the session's rolling summary (async, off the reply path)."""

    def __init__(self, store, llm_client, counter: TokenCounter) -> None:
        self.store = store
        self.llm_client = llm_client
        self.counter = counter
        self._running: set[tuple[str, str]] = set()
        self._again: set[tuple[str, str]] = set()
        self._tasks: set[asyncio.Task] = set()

    def schedule(self, portal_id: str, session_id: str) -> None:
        key = (portal_id, session_id)
        if key in self._running:
            self._again.add(key)  # run once more when the current pass finishes
            return
        task = asyncio.create_task(self._run(key))
        self._tasks.add(task)  # keep a reference so the task is not garbage-collected mid-run
        task.add_done_callback(self._tasks.discard)

    async def _run(self, key: tuple[str, str]) -> None:
        self._running.add(key)
        try:
            while True:
                self._again.discard(key)
                await self.summarize_once(*key)
                if key not in self._again:
                    break
        except Exception:
            logger.exception("[%s] Summarization of session %s failed", *key)
        finally:
            self._running.discard(key)

    async def summarize_once(self, portal_id: str, session_id: str) -> bool:
        session = self.store.get(portal_id, session_id)
        if not session:
            return False
        messages = ensure_messages(session)
        upto = int(session.get("summarized_up_to", 0) or 0)
        to_fold = plan_summarization(
            messages, upto, settings.HISTORY_BUDGET, settings.MIN_RECENT_MESSAGES, per_message_cap()
        )
        if not to_fold:
            return False

        max_words = max(50, int(settings.SUMMARY_MAX_TOKENS * 0.75))
        summary = await self.llm_client.summarize(
            existing_summary=session.get("summary", ""),
            messages_text=messages_to_text(to_fold),
            max_words=max_words,
            portal_id=portal_id,
        )
        tokens = await self.counter.count(summary)

        if tokens > settings.SUMMARY_MAX_TOKENS:  # the summary itself grew too big: re-compress it
            logger.info("[%s] Summary has %d tokens (> %d); re-compressing", portal_id, tokens, settings.SUMMARY_MAX_TOKENS)
            summary = await self.llm_client.summarize(
                existing_summary=summary,
                messages_text="",
                max_words=max(50, int(max_words * 0.7)),
                portal_id=portal_id,
            )
            tokens = await self.counter.count(summary)

        saved = self.store.set_summary(portal_id, session_id, summary, tokens, to_fold[-1]["id"])
        logger.info(
            "[%s] Session %s: folded %d messages into the summary (%d tokens, up to message %d, saved=%s)",
            portal_id, session_id, len(to_fold), tokens, to_fold[-1]["id"], saved,
        )
        return saved
