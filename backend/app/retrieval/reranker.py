"""Optional second-stage re-ranking of fused candidates with a cross-encoder."""

from __future__ import annotations


class CrossEncoderReranker:  # pragma: no cover - optional heavy dependency
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        self.name = f"cross-encoder:{model_name}"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]
