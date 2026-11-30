"""
Lightweight, LLM-free chat helpers:
  - normalize_query():       expands chat shorthand ("plz", "ur", "thx") without touching technical terms
  - small_talk_reply():      instant answers for greetings / thanks / "what can you do" (no search, no LLM call)
  - build_retry_queries():   rewrites a failed search query for the retry loop
  - build_rolling_chat_summary(): short summary of recent turns for long sessions
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Query cleanup
# ---------------------------------------------------------------------------

# Shorthand is only expanded when it stands alone as a word, never inside
# paths, URLs, e-mails or identifiers (e.g. "/u/profile", "user@x.com").
_BOUNDARY_BEFORE = r"(?<![\w/.\-@#:])"
_BOUNDARY_AFTER = r"(?![\w/.\-@#:])"

_SHORTHAND: list[tuple[re.Pattern[str], str]] = [
    (re.compile(f"{_BOUNDARY_BEFORE}{word}{_BOUNDARY_AFTER}"), full)
    for word, full in (
        ("u", "you"),
        ("ur", "your"),
        ("r", "are"),
        ("plz", "please"),
        ("pls", "please"),
        ("thx", "thanks"),
    )
]


def normalize_query(text: str) -> str:
    """Expand lowercase chat shorthand. Case, punctuation and technical terms are preserved."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    for pattern, replacement in _SHORTHAND:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _match_form(text: str) -> str:
    """Aggressive normalization used ONLY for small-talk matching."""
    expanded = normalize_query(text).lower()
    expanded = re.sub(r"[^\w\s]", " ", expanded)
    return re.sub(r"\s+", " ", expanded).strip()


# ---------------------------------------------------------------------------
# Small talk (exact-phrase matching, so real questions are never intercepted)
# ---------------------------------------------------------------------------

_GREETINGS = {
    "hi", "hello", "hey", "hola", "namaste", "good morning", "good afternoon",
    "good evening", "hi there", "hello there", "hey there", "how are you",
    "whats up", "what s up", "how are you doing",
}
_GREETING_PREFIXES = ("hi ", "hello ", "hey ")
_GREETING_FILLER = {"", "there", "bot", "assistant", "team"}

_THANKS = {
    "thanks", "thank you", "thank you so much", "thanks a lot", "many thanks",
    "appreciate it", "thanks so much", "ok thanks", "okay thanks", "great thanks",
}

_CAPABILITY = {
    "what can you do", "what do you do", "who are you", "what are you",
    "how does this work", "how to use", "how do i use this", "what can this bot do",
    "tell me what you do", "what are your features", "what can you help with",
    "how can you help", "how can you help me",
}

_HELP = {
    "help", "can you help", "can you help me", "could you help",
    "could you help me", "i need help", "i have a question", "help me",
    "i want to find", "i need to find", "look for something",
}

_NAME_RE = re.compile(r"^(?:my name is|call me)\s+([a-z]+)$")


def small_talk_reply(question: str, portal_id: str) -> str | None:
    """Return an instant reply for pure small talk, otherwise None."""
    text = _match_form(question)
    if not text or len(text.split()) > 8:
        return None

    portal = portal_id.upper()

    for prefix in _GREETING_PREFIXES:
        if text.startswith(prefix):
            remainder = text[len(prefix):].strip()
            if remainder in _GREETING_FILLER:
                return _greeting(portal)
            text = remainder
            break

    name_match = _NAME_RE.match(text)
    if name_match:
        name = name_match.group(1).capitalize()
        return (
            f"Hello {name}! I'm the documentation assistant for the {portal} portal. "
            "Ask me anything about how to use it."
        )

    if text in _GREETINGS:
        return _greeting(portal)

    if text in _THANKS or (text.startswith("thank you") and len(text.split()) <= 4):
        return "You're welcome! Let me know if you need anything else from the documentation."

    if text in _CAPABILITY:
        return (
            f"I'm the documentation assistant for the **{portal}** portal. I can:\n\n"
            "- **Answer questions** using only this portal's documentation.\n"
            "- **Walk you through tasks** with step-by-step instructions that use the exact button and field names.\n"
            "- **Link you to the source pages** so you can read more.\n"
            "- **Protect sensitive details** such as e-mail addresses, phone numbers and SSNs, "
            "which are masked before anything is searched or stored.\n\n"
            "What would you like to know?"
        )

    if text in _HELP:
        return (
            "Happy to help. Tell me what you're trying to do or which feature you're looking for, "
            f"and I'll search the {portal} portal documentation."
        )

    return None


def _greeting(portal: str) -> str:
    return (
        f"Hello! I'm the documentation assistant for the {portal} portal. "
        "What would you like to know?"
    )


# ---------------------------------------------------------------------------
# Retry-query rewriting
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for",
    "and", "or", "do", "does", "did", "can", "could", "should", "would", "how", "what",
    "where", "when", "why", "which", "who", "i", "me", "my", "we", "you", "your", "it",
    "this", "that", "there", "please", "about", "with", "from", "at", "as", "by", "tell",
    "show", "explain", "need", "want", "know",
}


def _keywords_only(query: str) -> str:
    words = query.split()
    kept = [w for w in words if w.lower().strip("?.,!:;\"'()") not in _STOPWORDS]
    if kept and len(kept) < len(words):
        return " ".join(kept)
    if len(words) > 2:
        return " ".join(words[: len(words) // 2 + 1])
    return query


def build_retry_queries(query: str, last_topic: str, max_attempts: int) -> list[str]:
    """
    Ordered, de-duplicated list of search queries to try:
      1. the query as given
      2. query + the previous matched topic (helps terse follow-ups)
      3. keywords only (drops filler words)
    """
    candidates = [query.strip()]
    topic = (last_topic or "").strip()
    if topic and topic.lower() not in query.lower():
        candidates.append(f"{query.strip()} {topic}")
    candidates.append(_keywords_only(query.strip()))

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.lower()
        if candidate and key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique[: max(1, max_attempts)]


# ---------------------------------------------------------------------------
# Rolling summary
# ---------------------------------------------------------------------------

def build_rolling_chat_summary(turns: list[dict[str, Any]], last_n: int = 5) -> str:
    """One bullet per recent turn: the (masked) question and the first line of the answer."""
    points: list[str] = []
    for turn in turns[-last_n:]:
        question = str(turn.get("question", "")).strip()
        answer_lines = [ln.strip() for ln in str(turn.get("answer", "")).splitlines() if ln.strip()]
        short_answer = answer_lines[0] if answer_lines else ""
        if len(short_answer) > 140:
            short_answer = short_answer[:137] + "..."
        if len(question) > 120:
            question = question[:117] + "..."
        points.append(f"- User asked '{question}' -> Answered: {short_answer}")
    return "\n".join(points)
