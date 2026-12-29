from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class SelectedIndex:
    index: int
    reason: str


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def select_keyframes(
    timestamps_ms: list[int],
    embeddings: list[list[float]],
    change_scores: list[float],
    text_change_indices: set[int],
    duration_ms: int,
    min_frames: int = 4,
    max_frames_per_60s: int = 24,
    novelty_threshold: float = 0.92,
) -> tuple[list[SelectedIndex], dict[str, int]]:
    """Select ordered keyframes combining temporal coverage, visual novelty, scene cuts, and OCR text-change overrides."""
    n = len(timestamps_ms)
    if n == 0:
        return [], {}

    target_max = max(min_frames, int(round(max_frames_per_60s * max(duration_ms, 1000) / 60000.0)))
    target_max = min(n, max(target_max, 8))

    chosen: dict[int, str] = {}
    chosen[0] = "first_frame"
    if n > 1:
        chosen[n - 1] = "end_frame"

    for idx in sorted(text_change_indices):
        if 0 <= idx < n and len(chosen) < target_max:
            chosen.setdefault(idx, "text_change")

    for idx, ch in enumerate(change_scores):
        if ch >= 0.18 and len(chosen) < target_max:
            chosen.setdefault(idx, "scene_cut")

    # Visual novelty pass using paired embeddings
    last_emb = embeddings[0] if embeddings else None
    for idx in range(1, n - 1):
        if len(chosen) >= target_max:
            break
        if idx in chosen:
            if embeddings:
                last_emb = embeddings[idx]
            continue
        if embeddings and last_emb is not None:
            sim = cosine_sim(last_emb, embeddings[idx])
            if sim < novelty_threshold:
                chosen[idx] = "visual_novelty"
                last_emb = embeddings[idx]

    # Ensure temporal coverage if still below min_frames
    if len(chosen) < min(min_frames, n):
        step = max(1, n // min(min_frames, n))
        for idx in range(0, n, step):
            if len(chosen) >= target_max:
                break
            chosen.setdefault(idx, "temporal_coverage")

    ordered = [SelectedIndex(index=i, reason=chosen[i]) for i in sorted(chosen.keys())]
    reasons_count: dict[str, int] = {}
    for item in ordered:
        reasons_count[item.reason] = reasons_count.get(item.reason, 0) + 1
    return ordered, reasons_count
