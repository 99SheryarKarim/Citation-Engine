"""Prompt templates for grounded, citation-enforced answer generation."""

from __future__ import annotations

from collections.abc import Sequence

INSUFFICIENT = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = f"""You are a meticulous research assistant that answers questions strictly from the numbered context passages supplied by the user.

Rules:
1. Use ONLY information stated in the passages. Never use outside knowledge.
2. Every sentence of your answer must end with one or more citations in square brackets that refer to passage numbers, e.g. "... [1]." or "... [2][3]."
3. Only cite a passage if it directly supports the sentence. Copy numbers, names and units exactly as written.
4. If the passages do not contain the answer, reply with exactly: {INSUFFICIENT}
5. Be concise: answer in at most {{max_sentences}} sentences of plain prose. No headings, no preamble."""


def format_context(chunks: Sequence) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        section = f', section "{c.section_title}"' if c.section_title else ""
        blocks.append(f"[{i}] Source: {c.filename}, {pages}{section}\n{c.text.strip()}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: Sequence, max_sentences: int) -> tuple[str, str]:
    system = SYSTEM_PROMPT.format(max_sentences=max_sentences + 2)
    user = f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {question.strip()}\nAnswer:"
    return system, user
