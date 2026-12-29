from __future__ import annotations

from typing import Any


class TextEmbedder:
    def __init__(
        self,
        model_id: str,
        device: str,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        trust_remote_code: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = "cuda" if device == "cuda" else "cpu"
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.trust_remote_code = trust_remote_code
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            self.model_id,
            device=self.device,
            trust_remote_code=self.trust_remote_code,
        )

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.load()
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        vecs = self._model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def encode_query(self, query: str) -> list[float]:
        self.load()
        vecs = self._model.encode(
            [f"{self.query_prefix}{query}"], normalize_embeddings=True, show_progress_bar=False
        )
        return vecs[0].tolist()
