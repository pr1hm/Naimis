from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class CandidateFrame:
    frame_id: str
    timestamp_ms: int
    width: int
    height: int
    image: Any  # PIL.Image.Image when Pillow/PyAV available
    change_score: float = 0.0


@dataclass
class DecodeResult:
    candidates: list[CandidateFrame]
    audio_wav_path: Optional[Path]
    total_decoded_frames: int
    truncated: bool
    omissions: list[str]
    audio_decode_ms: float = 0.0
    visual_decode_ms: float = 0.0


def decode_candidates_and_audio(
    media_path: Path,
    scratch_dir: Path,
    duration_ms: int,
    has_audio: bool,
    target_fps: float = 2.0,
    max_candidates: int = 240,
    ffmpeg_path: str = "ffmpeg",
) -> DecodeResult:
    """Decode candidate frames in a single pass via PyAV with bounded memory, and demux 16kHz mono WAV if audio exists."""
    import time
    import av
    import numpy as np

    audio_wav_path: Optional[Path] = None
    t_aud = time.monotonic()
    if has_audio:
        wav_out = scratch_dir / "audio_16k.wav"
        cmd = [
            ffmpeg_path,
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and wav_out.exists() and wav_out.stat().st_size > 44:
            audio_wav_path = wav_out
    audio_decode_ms = (time.monotonic() - t_aud) * 1000.0 if has_audio else 0.0

    t_vis = time.monotonic()
    candidates: list[CandidateFrame] = []
    omissions: list[str] = []
    total_decoded = 0
    step_ms = max(100, int(1000.0 / target_fps))
    next_sample_ms = 0
    prev_thumb: Optional[np.ndarray] = None
    last_frame: Optional[CandidateFrame] = None

    with av.open(str(media_path)) as container:
        vstream = next((s for s in container.streams if s.type == "video"), None)
        if vstream is None:
            return DecodeResult([], audio_wav_path, 0, False, ["no video stream"])
        vstream.thread_type = "AUTO"
        time_base = float(vstream.time_base) if vstream.time_base else 1e-3

        for frame in container.decode(vstream):
            total_decoded += 1
            pts_ms = int(round(frame.pts * time_base * 1000.0)) if frame.pts is not None else int(
                (total_decoded - 1) * (1000.0 / 30.0)
            )
            pts_ms = max(0, min(pts_ms, max(duration_ms, pts_ms)))

            img = frame.to_image()
            thumb = np.asarray(img.resize((64, 64)).convert("L"), dtype=np.float32)
            diff = float(np.mean(np.abs(thumb - prev_thumb))) / 255.0 if prev_thumb is not None else 1.0

            is_uniform_tick = pts_ms >= next_sample_ms
            is_high_change = diff >= 0.18

            cf = CandidateFrame(
                frame_id=f"f_{pts_ms:06d}_{len(candidates):03d}",
                timestamp_ms=pts_ms,
                width=img.width,
                height=img.height,
                image=img,
                change_score=diff,
            )
            last_frame = cf

            if (is_uniform_tick or is_high_change) and len(candidates) < max_candidates:
                candidates.append(cf)
                prev_thumb = thumb
                if is_uniform_tick:
                    next_sample_ms = pts_ms + step_ms

    # Preserve end frame if not already close to the last candidate
    if last_frame is not None and (
        not candidates or (last_frame.timestamp_ms - candidates[-1].timestamp_ms) > 300
    ):
        if len(candidates) < max_candidates:
            candidates.append(last_frame)
        elif candidates:
            candidates[-1] = last_frame

    truncated = total_decoded > max_candidates and len(candidates) >= max_candidates
    if truncated:
        omissions.append(f"candidate frames capped at {max_candidates}")

    return DecodeResult(
        candidates=candidates,
        audio_wav_path=audio_wav_path,
        total_decoded_frames=total_decoded,
        truncated=truncated,
        omissions=omissions,
        audio_decode_ms=audio_decode_ms,
        visual_decode_ms=(time.monotonic() - t_vis) * 1000.0,
    )
