"""Utilities for transliterating Hindi words written in Latin script to Devanagari.

The module uses hindi-xlit for candidate generation and relies on a few heuristics
plus english word frequency checks (wordfreq) to avoid touching genuine English
words. Only tokens that look like Roman-script words and are unlikely to be English
are transliterated.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List

from hindi_xlit import HindiTransliterator
from wordfreq import zipf_frequency

TRANSLITERATOR = HindiTransliterator()
ROMAN_WORD_RE = re.compile(r"^[A-Za-z']+$")
TOKEN_RE = re.compile(r"\w+|\s+|[^\w\s]", re.UNICODE)

# English stopwords that often look like short Hindi syllables—skip them.
SKIP_WORDS = {
    "in",
    "on",
    "an",
    "be",
    "is",
    "it",
    "at",
    "as",
    "us",
    "am",
    "by",
    "to",
    "do",
    "go",
    "so",
    "no",
}

# High-frequency Hindi function words when written in Latin script.
FORCE_TRANSLITERATE = {
    "hai",
    "hain",
    "ho",
    "hun",
    "hoon",
    "tha",
    "thi",
    "thay",
    "raha",
    "rahe",
    "rahi",
    "se",
    "ke",
    "ka",
    "ki",
    "ko",
    "mai",
    "main",
    "mein",
    "tum",
    "hum",
    "mera",
    "meri",
    "mere",
    "tera",
    "teri",
    "tere",
    "unka",
    "unki",
    "unke",
    "unko",
    "aap",
    "kya",
    "kyun",
    "kyon",
    "kyu",
    "haan",
    "nahin",
    "nahi",
    "nahin",
    "bhai",
    "behna",
    "dost",
    "sab",
    "mat",
    "ab",
    "bas",
    "aur",
    "par",
    "lekin",
}


@lru_cache(maxsize=2048)
def _transliterate_word(lower_word: str) -> str | None:
    candidates: List[str] = TRANSLITERATOR.transliterate(lower_word)
    return candidates[0] if candidates else None


def _should_transliterate(word: str) -> bool:
    if not word or word in SKIP_WORDS:
        return False
    if not ROMAN_WORD_RE.fullmatch(word):
        return False

    # Avoid acronyms such as AI, GDP, etc.
    if word.isupper() and len(word) <= 4:
        return False

    lower = word.lower()

    if lower in FORCE_TRANSLITERATE:
        return True

    # Short words are ambiguous; require explicit allow-list to avoid "be", "to", etc.
    if len(lower) <= 2:
        return False

    frequency = zipf_frequency(lower, "en")
    if frequency >= 4.0:
        return False

    candidate = _transliterate_word(lower)
    return bool(candidate)


def transliterate_mixed_text(text: str) -> str:
    """Transliterate only the Hindi words written in Roman script inside `text`."""
    tokens = TOKEN_RE.findall(text)
    converted: List[str] = []

    for token in tokens:
        if _should_transliterate(token):
            transliterated = _transliterate_word(token.lower())
            if transliterated:
                converted.append(transliterated)
                continue

        converted.append(token)

    return "".join(converted)
