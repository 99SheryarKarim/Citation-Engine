"""Recursive, structure-aware chunking with exact character offsets.

Algorithm
---------
1. The document is cut at section-heading offsets (hard boundaries; chunks never straddle sections).
2. Each section is recursively split into *units* no longer than ``chunk_size`` using a separator
   hierarchy: blank line (paragraph) -> newline -> sentence end -> whitespace -> hard character cut.
3. Units are greedily packed into chunks of at most ``chunk_size`` characters. A chunk is always a
   contiguous slice ``text[char_start:char_end]`` of the source, so citations map to exact offsets.
4. Overlap: the next chunk starts at the earliest trailing unit of the previous chunk that lies
   within ``chunk_overlap`` characters of its end (unit-aligned overlap, never mid-sentence when
   avoidable), provided the new chunk can still make forward progress.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from .parsers import ParsedDocument

SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n[ \t]*\n"),  # paragraphs
    re.compile(r"\n"),  # lines
    re.compile(r"(?<=[.!?;:])\s+"),  # sentences / clauses
    re.compile(r"\s+"),  # words
)


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    section_title: str
    token_count: int


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


class RecursiveChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        if chunk_size < 20:
            raise ValueError("chunk_size must be >= 20 characters")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # -- step 2 ---------------------------------------------------------------------------------
    def split_units(self, text: str, start: int, end: int, level: int = 0) -> list[tuple[int, int]]:
        s, e = _trim(text, start, end)
        if s >= e:
            return []
        if e - s <= self.chunk_size:
            return [(s, e)]
        if level >= len(SEPARATORS):  # hard cut as a last resort
            out = []
            for i in range(s, e, self.chunk_size):
                a, b = _trim(text, i, min(i + self.chunk_size, e))
                if b > a:
                    out.append((a, b))
            return out
        units: list[tuple[int, int]] = []
        cursor = s
        for m in SEPARATORS[level].finditer(text, s, e):
            units.extend(self.split_units(text, cursor, m.start(), level + 1))
            cursor = m.end()
        units.extend(self.split_units(text, cursor, e, level + 1))
        return units

    # -- steps 1, 3, 4 --------------------------------------------------------------------------
    def chunk_text(self, text: str, section_starts: list[int] | None = None) -> list[tuple[int, int]]:
        boundaries = sorted({0, len(text), *[s for s in (section_starts or []) if 0 < s < len(text)]})
        units: list[tuple[int, int]] = []
        hard: set[int] = set()
        for a, b in zip(boundaries, boundaries[1:]):
            seg = self.split_units(text, a, b)
            if seg:
                hard.add(len(units))
                units.extend(seg)

        spans: list[tuple[int, int]] = []
        i, n = 0, len(units)
        size, overlap = self.chunk_size, self.chunk_overlap
        while i < n:
            start = units[i][0]
            j = i
            while j + 1 < n and (j + 1) not in hard and units[j + 1][1] - start <= size:
                j += 1
            end = units[j][1]
            spans.append((start, end))
            if j + 1 >= n:
                break
            nxt = j + 1
            if overlap > 0 and (j + 1) not in hard:
                for k in range(i + 1, j + 1):
                    if end - units[k][0] <= overlap and units[j + 1][1] - units[k][0] <= size:
                        nxt = k
                        break
            i = nxt
        return spans

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        text = doc.text
        sections = sorted(doc.sections, key=lambda s: s.start)
        sec_starts = [s.start for s in sections]
        pages = sorted(doc.pages, key=lambda p: p.start) or []
        page_starts = [p.start for p in pages]

        def page_at(pos: int) -> int:
            if not pages:
                return 1
            idx = max(0, bisect.bisect_right(page_starts, pos) - 1)
            return pages[idx].number

        def section_at(pos: int) -> str:
            idx = bisect.bisect_right(sec_starts, pos) - 1
            return sections[idx].title if idx >= 0 else ""

        chunks: list[Chunk] = []
        for idx, (s, e) in enumerate(self.chunk_text(text, sec_starts)):
            body = text[s:e]
            chunks.append(
                Chunk(
                    index=idx,
                    text=body,
                    char_start=s,
                    char_end=e,
                    page_start=page_at(s),
                    page_end=page_at(e - 1),
                    section_title=section_at(s),
                    token_count=len(body.split()),
                )
            )
        return chunks
