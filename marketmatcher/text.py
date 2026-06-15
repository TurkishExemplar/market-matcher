"""Text normalization and the lexical signals the matcher leans on."""

from __future__ import annotations

import re
from typing import Optional

_NUM_RE = re.compile(r"\d+")
_CAP_RE = re.compile(r"[A-Z][A-Za-z0-9&.'-]{2,}")
# Capitalized words that are sentence scaffolding or dates, not entities.
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
_CAP_STOP = {"will", "who", "would", "should", "does", "are", "the", "what", "when", "which"} | _MONTHS

# Direction words signal which way a threshold market resolves.
UP_WORDS = {
    "above", "over", "exceed", "exceeds", "exceeding", "higher", "more",
    "greater", "least", "reach", "reaches", "surpass", "surpasses", "hit",
}
DOWN_WORDS = {
    "below", "under", "lower", "less", "fewer", "most", "fall", "falls",
    "drop", "drops", "dip", "dips",
}


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> set[str]:
    return set(normalize(text).split())


def numbers(text: str) -> set[str]:
    return set(_NUM_RE.findall(normalize(text)))


def thresholds(nums: set[str]) -> set[str]:
    """Drop year-like numbers so a shared deadline doesn't mask differing thresholds."""
    return {n for n in nums if not (len(n) == 4 and 1900 <= int(n) <= 2999)}


def entities(text: str) -> set[str]:
    """Proper-noun-ish tokens (read off the original casing, before normalization)."""
    return {t.lower() for t in _CAP_RE.findall(text)} - _CAP_STOP


def direction(toks: set[str]) -> Optional[str]:
    """'up', 'down', or None if a market's threshold direction is ambiguous."""
    up, down = bool(toks & UP_WORDS), bool(toks & DOWN_WORDS)
    if up and not down:
        return "up"
    if down and not up:
        return "down"
    return None
