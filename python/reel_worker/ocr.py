from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class OcrDetection:
    text: str
    normalized_text: str
    timestamp_ms: int
    frame_id: str
    bbox: Optional[list[float]]
    confidence: Optional[float]


class OcrEngine:
    def __init__(self) -> None:
        self._engine: Any = None
        self.backend_name = "rapidocr_onnxruntime"

    def load(self) -> None:
        if self._engine is not None:
            return
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def detect_frames(self, frames: list[Any]) -> list[OcrDetection]:
        if not frames:
            return []
        self.load()
        import numpy as np

        detections: list[OcrDetection] = []
        for cf in frames:
            arr = np.asarray(cf.image.convert("RGB"))
            res, _ = self._engine(arr)
            if not res:
                continue
            for item in res:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if not txt:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                bbox = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
                detections.append(
                    OcrDetection(
                        text=txt,
                        normalized_text=txt.lower(),
                        timestamp_ms=cf.timestamp_ms,
                        frame_id=cf.frame_id,
                        bbox=bbox,
                        confidence=score,
                    )
                )
        return detections
