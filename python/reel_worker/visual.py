from __future__ import annotations

from typing import Any


class VisualEncoder:
    def __init__(self, model_id: str, device: str, trust_remote_code: bool = False) -> None:
        self.model_id = model_id
        self.device = "cuda" if device == "cuda" else "cpu"
        self.trust_remote_code = trust_remote_code
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=self.trust_remote_code
        )
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            trust_remote_code=self.trust_remote_code,
        ).to(self.device)
        self._model.eval()

    def encode_images(self, images: list[Any], batch_size: int = 16) -> list[list[float]]:
        if not images:
            return []
        self.load()
        import torch
        import torch.nn.functional as F

        out: list[list[float]] = []
        bs = batch_size
        i = 0
        while i < len(images):
            batch = images[i : i + bs]
            try:
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                with torch.inference_mode():
                    feats = self._model.get_image_features(**inputs)
                    feats = F.normalize(feats.float(), p=2, dim=-1)
                out.extend(feats.cpu().tolist())
                i += bs
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and bs > 1:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                else:
                    raise
        return out

    def encode_text(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.load()
        import torch
        import torch.nn.functional as F

        inputs = self._processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            feats = self._model.get_text_features(**inputs)
            feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats.cpu().tolist()
