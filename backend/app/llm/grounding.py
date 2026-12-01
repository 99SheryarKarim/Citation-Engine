"""Citation post-processing and the faithfulness / grounding score.

Grounding score
---------------
The answer is split into sentences. For a sentence s with content-stem set T(s) that cites the set
of chunks C(s), its support is

    support(s) = max_{c in C(s)}  |T(s) & T(c)| / |T(s)|        (0 if s cites nothing)

i.e. the fraction of the sentence's content terms that are attested in at least one cited chunk.
The answer-level grounding score is the mean support over all sentences with >= 3 content terms,
and citation coverage is the fraction of such sentences carrying at least one valid citation.
This is a lexical, reference-free proxy for faithfulness: cheap, deterministic and interpretable,
though it cannot detect contradictions phrased with the same vocabulary (see the technical report).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..text import sentence_spans, stems

_GROUP = re.compile(r"\[(\s*\d+\s*(?:[,;]\s*\d+\s*)+)\]")
_SINGLE = re.compile(r"\[(\d+)\]")
_TRAILING = re.compile(r"([.!?])((?:\s*\[\d+\])+)")


def normalise_citation_layout(text: str) -> str:
    """``[1, 2]`` -> ``[1][2]`` and ``"claim. [1]"`` -> ``"claim [1]."``."""
    text = _GROUP.sub(lambda m: "".join(f"[{n.strip()}]" for n in re.split(r"[,;]", m.group(1))), text)
    text = _TRAILING.sub(lambda m: " " + "".join(f"[{n}]" for n in _SINGLE.findall(m.group(2))) + m.group(1), text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def renumber_citations(text: str, num_sources: int) -> tuple[str, list[int], list[int]]:
    """Renumber citations by order of first appearance.

    Returns ``(text, order, invalid)`` where ``order[d-1]`` is the 1-based *source* index shown as
    display number ``d`` and ``invalid`` lists out-of-range citation numbers that were removed.
    """
    order: list[int] = []
    invalid: list[int] = []

    def repl(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if not 1 <= n <= num_sources:
            invalid.append(n)
            return ""
        if n not in order:
            order.append(n)
        return f"[{order.index(n) + 1}]"

    out = _SINGLE.sub(repl, text)
    out = re.sub(r"(\[\d+\])(?:\1)+", r"\1", out)  # [1][1] -> [1]
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out, order, invalid


@dataclass
class SentenceGrounding:
    text: str
    citations: list[int]
    support: float
    label: str  # supported | partial | unsupported


@dataclass
class GroundingReport:
    score: float | None
    citation_coverage: float | None
    sentences: list[SentenceGrounding] = field(default_factory=list)
    highlights: dict[int, list[tuple[int, int]]] = field(default_factory=dict)  # display no. -> doc offsets
    citation_support: dict[int, float] = field(default_factory=dict)


def _label(support: float) -> str:
    return "supported" if support >= 0.7 else "partial" if support >= 0.4 else "unsupported"


def compute_grounding(answer: str, cited: Mapping[int, object]) -> GroundingReport:
    """``cited`` maps display citation number -> chunk object (needs .text and .char_start)."""
    chunk_sentences: dict[int, list[tuple[int, int, set[str]]]] = {}
    chunk_terms: dict[int, set[str]] = {}
    for num, chunk in cited.items():
        sents = [(s, e, set(stems(chunk.text[s:e]))) for s, e in sentence_spans(chunk.text)]
        chunk_sentences[num] = sents
        chunk_terms[num] = set().union(*(t for _, _, t in sents)) if sents else set()

    report = GroundingReport(score=None, citation_coverage=None)
    supports: list[float] = []
    covered = 0
    for s, e in sentence_spans(answer):
        raw = answer[s:e]
        nums = [int(n) for n in _SINGLE.findall(raw)]
        nums = list(dict.fromkeys(n for n in nums if n in cited))
        claim_text = _SINGLE.sub("", raw)
        claim = set(stems(claim_text))
        if len(claim) < 3:
            continue
        best = 0.0
        for n in nums:
            overlap = claim & chunk_terms[n]
            support = len(overlap) / len(claim)
            best = max(best, support)
            report.citation_support[n] = max(report.citation_support.get(n, 0.0), support)
            # evidence: best-matching chunk sentence (+ a second one if it adds matched terms)
            ranked = sorted(
                chunk_sentences[n],
                key=lambda t: (-len(claim & t[2]), -len(claim & t[2]) / (len(claim | t[2]) or 1), t[0]),
            )
            if ranked and claim & ranked[0][2]:
                spans = [ranked[0]]
                if len(ranked) > 1 and (claim & ranked[1][2]) - ranked[0][2]:
                    spans.append(ranked[1])
                base = cited[n].char_start
                for a, b, _ in spans:
                    span = (base + a, base + b)
                    if span not in report.highlights.setdefault(n, []):
                        report.highlights[n].append(span)
        if nums:
            covered += 1
        supports.append(best)
        report.sentences.append(SentenceGrounding(clean(claim_text), nums, round(best, 4), _label(best)))

    if supports:
        report.score = round(sum(supports) / len(supports), 4)
        report.citation_coverage = round(covered / len(supports), 4)
    for n in report.highlights:
        report.highlights[n].sort()
    return report


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
