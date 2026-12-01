"""A tiny, dependency-free PDF writer used to build the bundled sample PDF and test fixtures.

It produces valid PDF 1.4 files with one Helvetica text stream per page. It is *not* intended
for general document production.
"""

from __future__ import annotations

import textwrap


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def paginate(paragraphs: list[str], width: int = 88, lines_per_page: int = 46) -> list[list[str]]:
    """Wrap paragraphs to ``width`` and break them into pages. Paragraphs are separated by a blank line.

    A paragraph starting with ``"\\f"`` forces a page break before it.
    """
    pages: list[list[str]] = [[]]
    for para in paragraphs:
        if para.startswith("\f"):
            if pages[-1]:
                pages.append([])
            para = para[1:]
        wrapped = textwrap.wrap(para, width=width) or [""]
        if len(pages[-1]) + len(wrapped) + 1 > lines_per_page and pages[-1]:
            pages.append([])
        if pages[-1]:
            pages[-1].append("")
        pages[-1].extend(wrapped)
    return [p for p in pages if p]


def build_pdf(pages: list[list[str]]) -> bytes:
    """Build a PDF where ``pages[i]`` is the list of text lines on page ``i + 1``."""
    if not pages:
        pages = [[""]]
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>").encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    }
    for pid, lines in zip(page_ids, pages):
        ops = ["BT", "/F1 11 Tf", "14 TL", "72 750 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1", errors="replace")
        objects[pid] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {pid + 1} 0 R >>"
        ).encode()
        objects[pid + 1] = f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for oid in sorted(objects):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n".encode() + objects[oid] + b"\nendobj\n"
    xref_at = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for oid in range(1, size):
        out += f"{offsets[oid]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)
