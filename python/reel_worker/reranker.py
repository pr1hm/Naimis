from __future__ import annotations

from typing import Any

from reel_worker.schemas import RerankScore


class CrossEncoderReranker:
    def __init__(self, model_id: str, device: str, trust_remote_code: bool = False) -> None:
        self.model_id = model_id
        self.device = "cuda" if device == "cuda" else "cpu"
        self.trust_remote_code = trust_remote_code
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            self.model_id,
            device=self.device,
            trust_remote_code=self.trust_remote_code,
        )

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[RerankScore]:
        if not candidates:
            return []
        self.load()
        pairs = [(query, str(c.get("text", ""))) for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)
        scored = [
            RerankScore(doc_id=str(c["doc_id"]), score=float(s))
            for c, s in zip(candidates, scores)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


def smoke_rerank(query: str, candidates: list[dict[str, Any]], top_k: int) -> list[RerankScore]:
    q_tokens = {t.strip(".,!?:;").lower() for t in query.split() if len(t.strip()) >= 2}
    scored: list[RerankScore] = []
    for c in candidates:
        txt = str(c.get("text", "")).lower()
        overlap = sum(1.0 for tok in q_tokens if tok in txt)
        scored.append(RerankScore(doc_id=str(c["doc_id"]), score=overlap))
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:top_k]
