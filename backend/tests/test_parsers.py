import pytest

from app.ingestion import UnsupportedFileType, parse_document
from tests.conftest import MARKDOWN_DOC, TEXT_DOC


def test_markdown_sections_and_title():
    doc = parse_document("solar.md", MARKDOWN_DOC)
    assert doc.title == "Solar Panel Handbook"
    assert [s.title for s in doc.sections] == ["Solar Panel Handbook", "Efficiency", "Maintenance"]
    assert [s.level for s in doc.sections] == [1, 2, 2]
    for s in doc.sections:
        assert doc.text[s.start :].lstrip("#").strip().startswith(s.title)
    assert doc.num_pages == 1 and doc.mime_type == "text/markdown"


def test_markdown_ignores_headings_inside_code_fences():
    doc = parse_document("x.md", b"# Real\n\n```\n# not a heading\n```\n\ntext")
    assert [s.title for s in doc.sections] == ["Real"]


def test_text_heuristic_headings():
    doc = parse_document("bees.txt", TEXT_DOC)
    assert doc.title == "Bee Keeping Basics"
    assert [s.title for s in doc.sections] == ["Bee Keeping Basics", "Colony Structure", "Harvesting Honey"]


def test_pdf_pages_offsets_and_sections(pdf_bytes):
    doc = parse_document("volcano.pdf", pdf_bytes)
    assert doc.num_pages == 3
    assert [p.number for p in doc.pages] == [1, 2, 3]
    assert "Strombolian" in doc.text[doc.pages[1].start : doc.pages[1].end]
    assert "Seismometers" in doc.text[doc.pages[2].start : doc.pages[2].end]
    titles = [s.title for s in doc.sections]
    assert {"1. Formation", "2. Eruption Types", "3. Monitoring"} <= set(titles)


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileType):
        parse_document("image.png", b"\x89PNG")


def test_invalid_pdf_raises_value_error():
    with pytest.raises(ValueError):
        parse_document("broken.pdf", b"this is not a pdf")


def test_text_decoding_fallback_cp1252():
    doc = parse_document("legacy.txt", "Caf\xe9 menu".encode("cp1252"))
    assert doc.text == "Caf\u00e9 menu"
