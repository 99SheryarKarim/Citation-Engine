"""Shared, dependency-free text utilities: tokenisation, light stemming and sentence segmentation.

Everything here is deterministic so that the offline embedding, extractive generation and
grounding components produce reproducible results.
"""

from __future__ import annotations

import re
from functools import lru_cache

WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just me more most my
    myself no nor not now of off on once only or other our ours ourselves out over own same she should so
    some such than that the their theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why will with would you your yours
    yourself yourselves also may might must shall cannot does s t etc e g i.e eg ie""".split()
)

_VOWELS = set("aeiouy")


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (unicode aware, apostrophes kept inside words)."""
    return [m.group(0).lower().replace("\u2019", "'") for m in WORD_RE.finditer(text)]


@lru_cache(maxsize=131072)
def stem(token: str) -> str:
    """A compact, Porter-inspired suffix stripper (step 1a/1b + final -e/-ly).

    It is intentionally conservative: it only needs to be *consistent* between queries and
    documents, not linguistically perfect.
    """
    t = token
    if len(t) <= 3 or not t.isalpha():
        return t
    if t.endswith("'s"):
        t = t[:-2]
    if t.endswith("sses"):
        t = t[:-2]
    elif t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    for suffix in ("ingly", "edly", "ing", "ed"):
        if t.endswith(suffix):
            base = t[: -len(suffix)]
            if len(base) >= 3 and _VOWELS & set(base):
                t = base
                if t.endswith(("at", "bl", "iz")):  # Porter step 1b: replicat(ed) -> replicate
                    t += "e"
                elif len(t) > 3 and t[-1] == t[-2] and t[-1] not in "lsz":
                    t = t[:-1]
            break
    # derivational suffixes: -ation / -tion / -sion and -ate (election ~ elect, replication ~ replicate)
    if t.endswith("ation") and len(t) - 5 >= 3:
        t = t[:-5]
    elif t.endswith(("tion", "sion")) and len(t) - 3 >= 4:
        t = t[:-3]
    elif t.endswith("ate") and len(t) - 3 >= 3:
        t = t[:-3]
    if t.endswith("ly") and len(t) > 5:
        t = t[:-2]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    return t


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def stems(text: str) -> list[str]:
    return [stem(t) for t in content_tokens(text)]


_SENT_BREAK = re.compile(
    r"(?<=[.!?])[\"'\u201d)\]]*\s+(?=[\"'\u201c(\[]?[A-Z0-9#*\-])"  # terminal punctuation + capital/number
    r"|\n[ \t]*\n"  # blank line
    r"|\n(?=[ \t]*(?:[-*\u2022+]\s|\d+[.)]\s|#{1,6}\s))"  # newline before a list item / heading
)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences in ``text`` (exact offsets, trimmed)."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in _SENT_BREAK.finditer(text):
        s, e = _trim(text, cursor, m.start())
        if e > s:
            spans.append((s, e))
        cursor = m.end()
    s, e = _trim(text, cursor, len(text))
    if e > s:
        spans.append((s, e))
    # A heading line directly followed by text on the next line is its own "sentence": markdown
    # headings, or (PDF/TXT) a short line without terminal punctuation followed by a capitalised line.
    out: list[tuple[int, int]] = []
    for s, e in spans:
        cursor = s
        nl = text.find("\n", cursor, e)
        while nl != -1:
            line = text[cursor:nl].strip()
            nxt = text[nl + 1 : e].lstrip()
            is_heading = line.startswith("#") or (
                0 < len(line) <= 60 and line[-1] not in ".!?:;,-" and nxt[:1].isupper()
            )
            if is_heading:
                out.append(_trim(text, cursor, nl))
                cursor = nl + 1
            nl = text.find("\n", nl + 1, e)
        rest = _trim(text, cursor, e)
        if rest[1] > rest[0]:
            out.append(rest)
    return out


_MD_INLINE = re.compile(r"(\*\*|__|`|^\s*(?:[-*\u2022+]|\d+[.)])\s+|^#{1,6}\s+)", re.MULTILINE)


def clean_inline(text: str) -> str:
    """Collapse whitespace and strip light markdown markup for display in generated answers."""
    return re.sub(r"\s+", " ", _MD_INLINE.sub("", text)).strip()
