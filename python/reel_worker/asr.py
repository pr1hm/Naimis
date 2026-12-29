from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class AsrSegment:
    start_ms: int
    end_ms: int
    text: str
    confidence: Optional[float]


@dataclass
class AsrResult:
    segments: list[AsrSegment]
    language: Optional[str]
    model_id: str
    device_used: str
    precision: str
    skipped_reason: Optional[str] = None


class AsrEngine:
    def __init__(self, model_id: str, device: str) -> None:
        self.model_id = model_id
        self.device = "cuda" if device == "cuda" else "cpu"
        self.precision = "float16" if self.device == "cuda" else "int8"
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_id,
            device=self.device,
            compute_type=self.precision,
        )

    def transcribe(self, audio_wav_path: Optional[Path], duration_ms: int) -> AsrResult:
        if audio_wav_path is None or not audio_wav_path.exists():
            return AsrResult(
                segments=[],
                language=None,
                model_id=self.model_id,
                device_used=self.device,
                precision=self.precision,
                skipped_reason="no_audio_stream",
            )

        self.load()
        segs_iter, info = self._model.transcribe(
            str(audio_wav_path),
            vad_filter=True,
            beam_size=3,
        )
        segments: list[AsrSegment] = []
        for s in segs_iter:
            txt = s.text.strip()
            if not txt:
                continue
            start_ms = max(0, int(round(s.start * 1000.0)))
            end_ms = min(duration_ms, max(start_ms, int(round(s.end * 1000.0))))
            conf = float(s.avg_logprob) if getattr(s, "avg_logprob", None) is not None else None
            segments.append(AsrSegment(start_ms=start_ms, end_ms=end_ms, text=txt, confidence=conf))

        return AsrResult(
            segments=segments,
            language=getattr(info, "language", None),
            model_id=self.model_id,
            device_used=self.device,
            precision=self.precision,
        )
