"""File parsers that turn PDF / Markdown / plain text into a single normalised text string plus
page spans and section headings, all expressed as exact character offsets into that string."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}


class UnsupportedFileType(ValueError):
    pass


@dataclass(frozen=True)
class PageSpan:
    number: int  # 1-based
    start: int
    end: int


@dataclass(frozen=True)
class Section:
    title: str
    start: int  # offset of the heading line
    level: int = 1


@dataclass
class ParsedDocument:
    text: str
    title: str
    mime_type: str
    pages: list[PageSpan] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)

    @property
    def num_pages(self) -> int:
        return len(self.pages)


# ----------------------------------------------------------------------------------------------
def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


_MD_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_SETEXT = re.compile(r"^(=+|-+)[ \t]*$")
_NUMBERED_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|(?:chapter|section|part)\s+\w+[.:]?)\s+\S.*$", re.I)


def _line_offsets(text: str) -> list[tuple[int, str]]:
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, line))
        pos += len(line) + 1
    return out


def markdown_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    in_fence = False
    lines = _line_offsets(text)
    for i, (pos, line) in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _MD_HEADING.match(stripped)
        if m:
            sections.append(Section(m.group(2).strip(), pos, len(m.group(1))))
            continue
        if stripped and i + 1 < len(lines) and _SETEXT.match(lines[i + 1][1].strip() or "x"):
            if len(stripped) <= 120 and not stripped.startswith(("-", "*", ">")):
                level = 1 if lines[i + 1][1].strip().startswith("=") else 2
                sections.append(Section(stripped, pos, level))
    return sections


def _is_title_case(words: list[str]) -> bool:
    significant = [w for w in words if len(w) > 3]
    if not significant:
        return bool(words) and all(w[:1].isupper() for w in words)
    return sum(w[:1].isupper() for w in significant) / len(significant) >= 0.75


def heuristic_sections(text: str) -> list[Section]:
    """Detect headings in unstructured text (PDF extractions, .txt files)."""
    sections: list[Section] = []
    lines = _line_offsets(text)
    for i, (pos, line) in enumerate(lines):
        s = line.strip()
        if not s or len(s) > 90:
            continue
        prev_blank = i == 0 or not lines[i - 1][1].strip()
        nxt = lines[i + 1][1].strip() if i + 1 < len(lines) else ""
        if nxt and _SETEXT.match(nxt) and len(nxt) >= 3:
            sections.append(Section(s, pos, 1 if nxt.startswith("=") else 2))
            continue
        following = next((ln.strip() for _, ln in lines[i + 1 : i + 3] if ln.strip()), "")
        if s[-1] in ".,;!?" or _SETEXT.match(s):
            continue
        words = s.split()
        letters = [c for c in s if c.isalpha()]
        is_heading = False
        numbered = bool(_NUMBERED_HEADING.match(s))
        if numbered and len(words) <= 12 and (prev_blank or (len(words) <= 10 and _is_title_case(words[1:]))):
            # PDF extraction often drops blank lines, so a title-cased numbered line is enough.
            is_heading = True
        elif len(letters) >= 3 and s.upper() == s and len(words) <= 10 and prev_blank:
            is_heading = True
        elif prev_blank and following and len(words) <= 8 and _is_title_case(words) and not s.endswith(":"):
            is_heading = True
        if is_heading:
            level = s.split()[0].rstrip(".").count(".") + 1 if numbered and s[0].isdigit() else 1
            sections.append(Section(s.lstrip("#").strip(), pos, min(level, 6)))
    return sections


def _title_from(sections: list[Section], text: str, filename: str) -> str:
    first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    if first and len(first) <= 120 and (not sections or text.find(first) < sections[0].start):
        return first.lstrip("#").strip()
    for sec in sections:
        if sec.level == 1:
            return sec.title[:200]
    if sections:
        return sections[0].title[:200]
    first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    if 0 < len(first) <= 100:
        return first
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename


# ----------------------------------------------------------------------------------------------
def parse_markdown(data: bytes, filename: str) -> ParsedDocument:
    text = _normalise(_decode(data))
    sections = markdown_sections(text)
    return ParsedDocument(text, _title_from(sections, text, filename), "text/markdown", [PageSpan(1, 0, len(text))], sections)


def parse_text(data: bytes, filename: str) -> ParsedDocument:
    text = _normalise(_decode(data))
    sections = heuristic_sections(text)
    return ParsedDocument(text, _title_from(sections, text, filename), "text/plain", [PageSpan(1, 0, len(text))], sections)


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    from pypdf import PdfReader  # imported lazily: only needed for PDFs
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        raw_pages = [(page.extract_text() or "") for page in reader.pages]
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc

    parts: list[str] = []
    pages: list[PageSpan] = []
    pos = 0
    for number, raw in enumerate(raw_pages, start=1):
        page_text = _normalise(raw)
        if parts:
            parts.append("\n\n")
            pos += 2
        start = pos
        parts.append(page_text)
        pos += len(page_text)
        pages.append(PageSpan(number, start, pos))
    text = "".join(parts)
    sections = heuristic_sections(text)
    meta_title = None
    try:
        meta_title = (reader.metadata.title if reader.metadata else None) or None
    except Exception:  # pragma: no cover - malformed metadata
        meta_title = None
    title = str(meta_title).strip() if meta_title else _title_from(sections, text, filename)
    return ParsedDocument(text, title, "application/pdf", pages, sections)


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if ext == ".pdf":
        return parse_pdf(data, filename)
    if ext in (".md", ".markdown"):
        return parse_markdown(data, filename)
    return parse_text(data, filename)
