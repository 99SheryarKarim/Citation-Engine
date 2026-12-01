from dataclasses import dataclass

from app.llm.grounding import compute_grounding, normalise_citation_layout, renumber_citations


@dataclass
class FakeChunk:
    text: str
    char_start: int = 0


def test_normalise_layout():
    assert normalise_citation_layout("Claim one [1, 3]. Claim two.[2]") == "Claim one [1][3]. Claim two [2]."
    assert normalise_citation_layout("A fact. [1][2] Next.") == "A fact [1][2]. Next."


def test_renumber_by_first_appearance_and_drop_invalid():
    text, order, invalid = renumber_citations("Alpha [3]. Beta [1][3]. Gamma [9].", num_sources=4)
    assert text == "Alpha [1]. Beta [2][1]. Gamma."
    assert order == [3, 1]
    assert invalid == [9]


def test_renumber_collapses_repeats():
    text, order, _ = renumber_citations("X [2][2] y.", 2)
    assert text == "X [1] y." and order == [2]


def test_grounding_supported_vs_unsupported():
    chunk = FakeChunk("The queen can lay up to 2,000 eggs per day. Workers forage for nectar.", char_start=100)
    report = compute_grounding(
        "The queen lays up to 2,000 eggs per day [1]. Drones pilot spacecraft to Mars without fuel.", {1: chunk}
    )
    first, second = report.sentences
    assert first.label == "supported" and first.citations == [1] and first.support >= 0.7
    assert second.support == 0.0 and second.label == "unsupported" and second.citations == []
    assert report.citation_coverage == 0.5
    assert 0.3 < report.score < 0.7
    # highlight points at the exact supporting sentence, in document offsets
    (start, end), = report.highlights[1]
    assert chunk.text[start - 100 : end - 100] == "The queen can lay up to 2,000 eggs per day."


def test_grounding_wrong_citation_scores_low():
    c1 = FakeChunk("Honey is harvested when frames are capped with wax.")
    c2 = FakeChunk("Solar panels lose efficiency at high temperatures.")
    report = compute_grounding("Honey is harvested when frames are capped with wax [2].", {1: c1, 2: c2})
    assert report.score < 0.4


def test_grounding_ignores_short_fragments():
    report = compute_grounding("In short: [1]", {1: FakeChunk("Some text.")})
    assert report.score is None and report.sentences == []
