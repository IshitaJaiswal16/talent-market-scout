"""Deterministic relevance filter: keeps postings whose TITLE matches a planned title variant."""
import re

SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "entry", "level"}
# Dropped unless the user's own titles ask for them (a "Manager" is not a plain "Engineer").
EXCLUDE_WORDS = {"intern", "internship", "trainee", "apprentice", "director", "vp", "head", "supervisor", "manager"}
STOP_WORDS = {"and", "of", "the", "a", "for", "in"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", (text or "").lower())


def _stem(token: str) -> str:
    return token[:5]  # crude on purpose: engineer/engineering, analyst/analytics both match


def is_relevant(title: str, variants: list[str]) -> bool:
    title_words = set(_tokens(title))
    title_stems = {_stem(t) for t in title_words}
    wanted_words = {w for v in variants for w in _tokens(v)}
    if (title_words & EXCLUDE_WORDS) - wanted_words:
        return False
    for v in variants:
        need = {_stem(t) for t in _tokens(v) if t not in STOP_WORDS and t not in SENIORITY_WORDS}
        if need and need <= title_stems:
            return True
    return False


def filter_relevant(postings: list[dict], variants: list[str]) -> list[dict]:
    return [p for p in postings if is_relevant(p.get("title", ""), variants)]