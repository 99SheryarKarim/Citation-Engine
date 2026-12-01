import pytest

from app.ingestion import PageSpan, ParsedDocument, RecursiveChunker, Section, parse_document
from tests.conftest import MARKDOWN_DOC


def _doc(text, sections=(), pages=None):
    return ParsedDocument(text, "t", "text/plain", pages or [PageSpan(1, 0, len(text))], list(sections))


def _paragraphs(n=30):
    return "\n\n".join(
        f"Paragraph {i} explains topic {i}. It has a second sentence with detail {i}. And a third remark." for i in range(n)
    )


@pytest.mark.parametrize("size,overlap", [(200, 0), (200, 50), (500, 100), (1000, 150)])
def test_chunks_respect_size_and_exact_offsets(size, overlap):
    text = _paragraphs()
    chunks = RecursiveChunker(size, overlap).chunk(_doc(text))
    assert chunks
    for c in chunks:
        assert len(c.text) <= size
        assert text[c.char_start : c.char_end] == c.text
        assert c.text == c.text.strip()
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_full_coverage_of_non_whitespace_text():
    text = _paragraphs(20)
    chunks = RecursiveChunker(250, 40).chunk(_doc(text))
    covered = set()
    for c in chunks:
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


def test_overlap_between_consecutive_chunks():
    text = _paragraphs(20)
    chunks = RecursiveChunker(300, 120).chunk(_doc(text))
    overlaps = [a.char_end - b.char_start for a, b in zip(chunks, chunks[1:])]
    assert any(o > 0 for o in overlaps)
    assert all(o <= 120 for o in overlaps)
    assert all(b.char_start > a.char_start for a, b in zip(chunks, chunks[1:])), "chunks must make progress"


def test_no_overlap_when_disabled():
    chunks = RecursiveChunker(300, 0).chunk(_doc(_paragraphs(20)))
    assert all(b.char_start >= a.char_end for a, b in zip(chunks, chunks[1:]))


def test_long_unbroken_text_is_hard_cut():
    text = "x" * 1050
    chunks = RecursiveChunker(400, 0).chunk(_doc(text))
    assert [len(c.text) for c in chunks] == [400, 400, 250]


def test_sentences_split_before_words():
    sentence = "This sentence is about forty characters. "
    text = sentence * 20  # one paragraph of ~820 chars
    chunks = RecursiveChunker(200, 0).chunk(_doc(text))
    assert all(c.text.endswith(".") for c in chunks)


def test_section_boundaries_are_hard_and_titles_preserved():
    doc = parse_document("solar.md", MARKDOWN_DOC)
    chunks = RecursiveChunker(2000, 100).chunk(doc)
    titles = [c.section_title for c in chunks]
    assert titles == ["Solar Panel Handbook", "Efficiency", "Maintenance"]
    assert chunks[1].text.startswith("## Efficiency")
    for a, b in zip(chunks, chunks[1:]):
        assert a.char_end <= b.char_start, "no overlap across section boundaries"


def test_page_numbers_preserved_across_pages():
    page1 = "Alpha sentence one. " * 10
    page2 = "Beta sentence two. " * 10
    text = page1.strip() + "\n\n" + page2.strip()
    p1_end = len(page1.strip())
    pages = [PageSpan(1, 0, p1_end), PageSpan(2, p1_end + 2, len(text))]
    chunks = RecursiveChunker(150, 30).chunk(_doc(text, pages=pages))
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
    for c in chunks:
        assert c.page_start <= c.page_end
        if "Beta" not in c.text:
            assert c.page_end == 1
        if "Alpha" not in c.text:
            assert c.page_start == 2


def test_text_before_first_section_has_empty_title():
    text = "Preamble text here.\n\n# Heading\n\nBody."
    chunks = RecursiveChunker(25, 0).chunk(_doc(text, sections=[Section("Heading", text.index("# Heading"))]))
    assert chunks[0].section_title == ""
    assert chunks[-1].section_title == "Heading"


def test_empty_document_yields_no_chunks():
    assert RecursiveChunker(100, 10).chunk(_doc("   \n\n  ")) == []


@pytest.mark.parametrize("size,overlap", [(10, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        RecursiveChunker(size, overlap)
