"""
GovCon Regex PII Masking.
Runs on every user query and conversation history turn BEFORE logging, retrieval, or LLM calls.
"""

from __future__ import annotations

import re

# Ordered from most specific to most general to prevent partial overlaps
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    # 1. SSN (e.g., 123-45-6789)
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    # 2. Email address
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # 3. Phone number (US & international formats)
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    # 4. UEI (Unique Entity Identifier: 12 alphanumeric characters, usually labeled)
    (
        "uei",
        re.compile(r"(?i)\b(UEI(?:\s*(?:number|code|id))?\s*[:#=-]?\s*)([A-Z0-9]{12})\b"),
        r"\1[REDACTED_UEI]",
    ),
    # 5. CAGE Code (5 alphanumeric characters, labeled)
    (
        "cage",
        re.compile(r"(?i)\b(CAGE(?:\s*(?:code|number|id))?\s*[:#=-]?\s*)([A-Z0-9]{5})\b"),
        r"\1[REDACTED_CAGE]",
    ),
    # 6. Primary NAICS Code (6-digit code, labeled)
    (
        "naics",
        re.compile(r"(?i)\b((?:Primary\s+)?NAICS(?:\s*(?:code|number))?\s*[:#=-]?\s*)(\d{6})\b"),
        r"\1[REDACTED_NAICS]",
    ),
    # 7. Client Name (contextual label followed by proper-noun name)
    (
        "client_name",
        re.compile(
            r"(?i)\b(Client\s*Name\s*[:=-]\s*)([A-Z][A-Za-z0-9&.,' -]{1,60}?)(?=[,.;\n]|$)"
        ),
        r"\1[REDACTED_CLIENT_NAME]",
    ),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """
    Replace sensitive GovCon PII in `text` with safe placeholders.
    Returns (masked_text, list_of_redacted_categories).
    """
    if not text:
        return text, []

    masked_text = text
    redacted_types: list[str] = []

    for label, pattern, replacement in _PII_PATTERNS:
        updated_text, match_count = pattern.subn(replacement, masked_text)
        if match_count > 0:
            masked_text = updated_text
            redacted_types.append(label)

    return masked_text, redacted_types


def mask_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Apply PII masking to every turn in the conversation history."""
    cleaned_history: list[dict[str, str]] = []
    for turn in history:
        masked_content, _ = mask_pii(turn.get("content", ""))
        cleaned_history.append({
            "role": turn.get("role", "user"),
            "content": masked_content,
        })
    return cleaned_history