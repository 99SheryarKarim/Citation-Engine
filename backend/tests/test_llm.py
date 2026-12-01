import json
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.llm import ABSTAIN_MESSAGE, AnswerGenerator, ExtractiveAnswerer, OpenAICompatibleProvider


@dataclass
class FakeChunk:
    text: str
    chunk_id: int = 1
    document_id: int = 1
    filename: str = "bees.txt"
    document_title: str = "Bees"
    section_title: str = "Colony"
    page_start: int = 1
    page_end: int = 1
    char_start: int = 0
    char_end: int = 0


CHUNKS = [
    FakeChunk("The queen can lay up to 2,000 eggs per day during spring. She mates only once.", chunk_id=11),
    FakeChunk("Honey is harvested when 80 percent of cells are capped. Smoke calms the bees.", chunk_id=12),
]


def settings(**kw):
    return Settings(llm_mode=kw.pop("llm_mode", "extractive"), openai_api_key=kw.pop("openai_api_key", None), **kw)


def test_extractive_is_deterministic_and_cited():
    a = ExtractiveAnswerer().answer("How many eggs does the queen lay per day?", CHUNKS)
    b = ExtractiveAnswerer().answer("How many eggs does the queen lay per day?", CHUNKS)
    assert a == b
    assert "2,000 eggs" in a and "[1]" in a


def test_extractive_abstains_when_irrelevant():
    assert ExtractiveAnswerer().answer("What is the capital of France?", CHUNKS) is None
    assert ExtractiveAnswerer().answer("anything", []) is None


def test_generator_extractive_end_to_end():
    out = AnswerGenerator(settings()).generate("When is honey harvested?", CHUNKS)
    assert not out.abstained and out.provider == "extractive"
    assert out.citations[0].number == 1 and out.citations[0].chunk.chunk_id == 12  # renumbered from [2]
    assert "[1]" in out.answer and "[2]" not in out.answer
    assert out.grounding.score == 1.0


def test_generator_abstains_without_context():
    out = AnswerGenerator(settings()).generate("Anything?", [])
    assert out.abstained and out.answer == ABSTAIN_MESSAGE and out.citations == []


def _provider(handler):
    return OpenAICompatibleProvider("sk-test", "https://llm.example/v1", "test-model", transport=httpx.MockTransport(handler))


def test_openai_provider_request_and_citation_postprocessing():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        content = "The queen lays up to 2,000 eggs per day. [1] Honey is harvested at 80 percent capping [2, 7]."
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    gen = AnswerGenerator(settings(llm_mode="openai"), provider=_provider(handler))
    out = gen.generate("Tell me about the colony", CHUNKS)
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "test-model" and seen["body"]["temperature"] == 0.0
    assert "[1] Source: bees.txt" in seen["body"]["messages"][1]["content"]
    assert out.provider == "openai-compatible" and out.model == "test-model"
    assert out.answer == "The queen lays up to 2,000 eggs per day [1]. Honey is harvested at 80 percent capping [2]."
    assert out.invalid_citations == [7]
    assert out.grounding.citation_coverage == 1.0


def test_openai_insufficient_context_abstains():
    gen = AnswerGenerator(
        settings(llm_mode="openai"),
        provider=_provider(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "INSUFFICIENT_CONTEXT"}}]})),
    )
    out = gen.generate("Unrelated?", CHUNKS)
    assert out.abstained and out.provider == "openai-compatible"


def test_openai_failure_falls_back_to_extractive():
    gen = AnswerGenerator(settings(llm_mode="openai"), provider=_provider(lambda r: httpx.Response(503)))
    out = gen.generate("How many eggs does the queen lay?", CHUNKS)
    assert out.provider == "extractive" and not out.abstained
    assert "HTTP 503" in out.fallback_reason


def test_openai_mode_without_key_falls_back():
    out = AnswerGenerator(settings(llm_mode="openai")).generate("How many eggs does the queen lay?", CHUNKS)
    assert out.provider == "extractive" and "OPENAI_API_KEY" in out.fallback_reason


def test_auto_mode_selects_provider_from_key():
    assert Settings(llm_mode="auto", openai_api_key=None).effective_llm_mode == "extractive"
    assert Settings(llm_mode="auto", openai_api_key="sk-x").effective_llm_mode == "openai"


def test_extractive_restores_antecedent_for_anaphoric_sentence():
    chunk = FakeChunk(
        "When water becomes too warm, corals expel their algae and turn white. "
        "This process is known as coral bleaching. Reefs cover one percent of the seabed."
    )
    answer = ExtractiveAnswerer().answer("What is coral bleaching?", [chunk])
    assert answer.startswith("When water becomes too warm, corals expel their algae and turn white [1].")
    assert "This process is known as coral bleaching [1]." in answer
