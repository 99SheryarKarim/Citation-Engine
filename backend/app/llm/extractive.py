"""Deterministic, offline extractive answerer.

Selects the sentences from the retrieved chunks that best cover the (IDF-weighted) question terms,
lightly favouring higher-ranked chunks, and emits them with inline citations. It never invents
text, so it is grounded by construction; it abstains when no sentence covers enough of the question.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from ..text import clean_inline, sentence_spans, stem, stems

ANAPHOR = re.compile(r"^\s*(?:this|these|that|those|it|they|such|this process|the latter|the former)\b", re.I)

# Words that frame a question ("how long ...", "what does X mean") rather than carry its topic.
QUESTION_FRAME = frozenset(stem(w) for w in "long much many often mean means meaning happen happens explain describe tell kind type".split())


def _is_heading(sentence: str) -> bool:
    """Heading lines (markdown '#', or short lines without terminal punctuation) are not answers."""
    s = sentence.strip()
    return s.startswith("#") or (len(s) <= 80 and s[-1:] not in ".!?:;\"')\u201d")


class ExtractiveAnswerer:
    def __init__(
        self, max_sentences: int = 3, min_coverage: float = 0.3, max_per_chunk: int = 2, section_weight: float = 0.3
    ):
        self.section_weight = section_weight
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage
        self.max_per_chunk = max_per_chunk

    def answer(self, question: str, chunks: Sequence) -> str | None:
        q_terms = set(stems(question)) - QUESTION_FRAME or set(stems(question))
        if not q_terms or not chunks:
            return None

        candidates = []  # (chunk_idx, start, end, terms, length, raw)
        spans_by_chunk = {}
        for ci, chunk in enumerate(chunks):
            spans_by_chunk[ci] = sentence_spans(chunk.text)
            section_terms = set(stems(getattr(chunk, "section_title", "") or ""))
            for s, e in spans_by_chunk[ci]:
                raw = chunk.text[s:e]
                if _is_heading(raw):
                    continue
                terms = stems(raw)
                if len(terms) < 4:
                    continue
                candidates.append((ci, s, e, set(terms), len(terms), raw, section_terms))
        if not candidates:
            return None

        n = len(candidates)
        idf = {}
        for t in q_terms:
            df = sum(1 for c in candidates if t in c[3])
            idf[t] = math.log((n + 1) / (df + 0.5)) + 0.1
        total = sum(idf.values())

        scored = []
        for ci, s, e, terms, length, raw, section_terms in candidates:
            matched = q_terms & terms
            if not matched:
                continue
            coverage = sum(idf[t] for t in matched) / total
            density = len(matched) / math.sqrt(length)
            # The section heading is a strong topical signal ("Leader Election" for "how is a leader elected?").
            section = sum(idf[t] for t in q_terms & section_terms) / total
            score = coverage * (1.0 / (1.0 + 0.12 * ci)) + 0.05 * density + self.section_weight * section
            scored.append((score, coverage, ci, s, e, terms, raw))
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], x[2], x[3]))
        best_score, best_cov = scored[0][0], max(x[1] for x in scored)
        if best_cov < self.min_coverage:
            return None

        chosen: list[tuple] = []
        per_chunk: dict[int, int] = {}
        for item in scored:
            score, coverage, ci, s, e, terms, raw = item
            if len(chosen) >= self.max_sentences:
                break
            if coverage < self.min_coverage or score < 0.55 * best_score:
                continue
            if per_chunk.get(ci, 0) >= self.max_per_chunk:
                continue
            if any(len(terms & c[5]) / (len(terms | c[5]) or 1) > 0.6 for c in chosen):
                continue  # near-duplicate (e.g. the same sentence in an overlapping chunk)
            chosen.append(item)
            per_chunk[ci] = per_chunk.get(ci, 0) + 1

        chosen.sort(key=lambda x: (x[2], x[3]))
        parts: list[str] = []
        used: set[tuple[int, int]] = set()
        for _, _, ci, s, e, _, raw in chosen:
            sentences = [(s, raw)]
            # Light coreference repair: a sentence opening with an anaphor ("This process ...") is
            # preceded by the sentence it refers back to, from the same chunk.
            if ANAPHOR.match(raw):
                spans = spans_by_chunk[ci]
                idx = next((i for i, sp in enumerate(spans) if sp[0] == s), 0)
                if idx > 0 and not chunks[ci].text[spans[idx - 1][0]:].lstrip().startswith("#"):
                    ps, pe = spans[idx - 1]
                    sentences.insert(0, (ps, chunks[ci].text[ps:pe]))
            for start, text in sentences:
                if (ci, start) in used or len(stems(text)) < 3:
                    continue
                used.add((ci, start))
                body = clean_inline(text)
                punct = body[-1] if body[-1:] in ".!?" else "."
                parts.append(f"{body.rstrip('.!?:;, ')} [{ci + 1}]{punct}")
        return " ".join(parts) if parts else None
