"""Answer generation orchestrator: LLM (OpenAI-compatible) or extractive fallback, then citation
validation/renumbering and grounding analysis."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..config import Settings
from .extractive import ExtractiveAnswerer
from .grounding import GroundingReport, compute_grounding, normalise_citation_layout, renumber_citations
from .prompts import INSUFFICIENT, build_messages
from .providers import LLMError, OpenAICompatibleProvider

ABSTAIN_MESSAGE = "I couldn't find an answer to that question in the indexed documents."


@dataclass
class Citation:
    number: int
    chunk: object  # RetrievedChunk
    highlights: list[tuple[int, int]]
    support: float | None


@dataclass
class GeneratedAnswer:
    answer: str
    citations: list[Citation]
    grounding: GroundingReport
    provider: str
    model: str
    abstained: bool
    fallback_reason: str | None = None
    invalid_citations: list[int] = field(default_factory=list)
    generation_ms: float = 0.0


class AnswerGenerator:
    def __init__(self, settings: Settings, provider: OpenAICompatibleProvider | None = None):
        self.settings = settings
        self.extractive = ExtractiveAnswerer(
            max_sentences=settings.max_answer_sentences, min_coverage=settings.extractive_min_coverage
        )
        if provider is None and settings.openai_api_key:
            provider = OpenAICompatibleProvider(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model=settings.openai_model,
                timeout_s=settings.openai_timeout_s,
                temperature=settings.llm_temperature,
            )
        self.provider = provider

    def generate(self, question: str, chunks: Sequence, mode: str | None = None) -> GeneratedAnswer:
        t0 = time.perf_counter()
        requested = mode or self.settings.llm_mode
        if requested == "auto":
            requested = "openai" if self.provider else "extractive"
        fallback_reason = None
        provider_name, model = "extractive", "extractive-v1"
        raw: str | None

        if not chunks:
            return self._abstain(provider_name, model, None, t0)

        if requested == "openai" and self.provider is None:
            fallback_reason = "OPENAI_API_KEY is not configured; used the offline extractive generator"
            requested = "extractive"

        if requested == "openai":
            system, user = build_messages(question, chunks, self.settings.max_answer_sentences)
            try:
                raw = self.provider.complete(system, user)
                provider_name, model = "openai-compatible", self.provider.model
            except LLMError as exc:
                fallback_reason = f"{exc}; used the offline extractive generator"
                raw = self.extractive.answer(question, chunks)
        else:
            raw = self.extractive.answer(question, chunks)

        if raw is None or not raw.strip() or INSUFFICIENT in raw:
            return self._abstain(provider_name, model, fallback_reason, t0)

        text = normalise_citation_layout(raw)
        text, order, invalid = renumber_citations(text, len(chunks))
        cited = {d: chunks[src - 1] for d, src in enumerate(order, start=1)}
        report = compute_grounding(text, cited)
        citations = [
            Citation(d, chunk, report.highlights.get(d, []), report.citation_support.get(d)) for d, chunk in cited.items()
        ]
        return GeneratedAnswer(
            answer=text,
            citations=citations,
            grounding=report,
            provider=provider_name,
            model=model,
            abstained=False,
            fallback_reason=fallback_reason,
            invalid_citations=invalid,
            generation_ms=(time.perf_counter() - t0) * 1000,
        )

    @staticmethod
    def _abstain(provider: str, model: str, reason: str | None, t0: float) -> GeneratedAnswer:
        return GeneratedAnswer(
            answer=ABSTAIN_MESSAGE,
            citations=[],
            grounding=GroundingReport(score=None, citation_coverage=None),
            provider=provider,
            model=model,
            abstained=True,
            fallback_reason=reason,
            generation_ms=(time.perf_counter() - t0) * 1000,
        )
