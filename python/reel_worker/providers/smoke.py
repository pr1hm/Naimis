from __future__ import annotations

import hashlib
import math
from typing import Optional

from reel_worker.schemas import (
    Certainty,
    ClaimKind,
    CoverageReport,
    EmbeddingRecord,
    Entity,
    EntityType,
    Evidence,
    KeyTakeaway,
    Modality,
    ModalityState,
    ModalityStatuses,
    ModelVersions,
    Recommendation,
    Segment,
    VideoMetrics,
    VideoRecord,
    VideoStatus,
)

SMOKE_TEXT_MODEL = "smoke-text-v1"
SMOKE_VISUAL_MODEL = "smoke-visual-v1"
SMOKE_DIM = 32


def deterministic_smoke_embedding(text: str, dim: int = SMOKE_DIM) -> list[float]:
    """Create a deterministic normalized bag-of-tokens embedding for smoke testing."""
    vec = [0.0] * dim
    tokens = [t.strip(".,!?:;\"'()[]{}").lower() for t in text.split() if t.strip()]
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def run_smoke_analysis(
    video_id: str,
    duration_ms: int,
    source_url: Optional[str],
    platform: Optional[str],
    source_id: Optional[str],
    title: Optional[str],
    content_hash: Optional[str],
    has_audio: bool,
) -> VideoRecord:
    dur = max(1000, duration_ms)
    mid = dur // 2

    ev_ocr = Evidence(
        id="ev_smoke_ocr_1",
        modality=Modality.OCR,
        start_ms=0,
        end_ms=mid,
        text="DJI Mic Mini | Green Jacket & Beige Trousers",
        confidence=0.99,
        language="en",
        frame_id="f_000000_000",
    )
    ev_list = [ev_ocr]
    speech_state = ModalityState.SKIPPED
    seg_transcript = ""
    takeaway_evs = ["ev_smoke_ocr_1"]

    if has_audio:
        speech_state = ModalityState.OK
        ev_speech = Evidence(
            id="ev_smoke_speech_1",
            modality=Modality.SPEECH,
            start_ms=0,
            end_ms=dur,
            text="Synthetic smoke transcript: compact wireless microphone DJI Mic Mini and green jacket outfit.",
            confidence=0.95,
            language="en",
        )
        ev_list.append(ev_speech)
        seg_transcript = ev_speech.text
        takeaway_evs.append("ev_smoke_speech_1")

    summary = (
        "[SYNTHETIC SMOKE OUTPUT] Demonstration reel featuring DJI Mic Mini wireless microphone "
        "and a green jacket with beige trousers."
    )

    entities = [
        Entity(
            type=EntityType.PRODUCT,
            name="DJI Mic Mini",
            certainty=Certainty.OBSERVED,
            aliases=["DJI Mic"],
            evidence_ids=["ev_smoke_ocr_1"],
        ),
        Entity(
            type=EntityType.GARMENT,
            name="green jacket",
            certainty=Certainty.OBSERVED,
            aliases=[],
            evidence_ids=["ev_smoke_ocr_1"],
        ),
        Entity(
            type=EntityType.GARMENT,
            name="beige trousers",
            certainty=Certainty.OBSERVED,
            aliases=[],
            evidence_ids=["ev_smoke_ocr_1"],
        ),
    ]

    segments = [
        Segment(
            segment_id="seg_1",
            start_ms=0,
            end_ms=dur,
            transcript=seg_transcript,
            ocr_text=["DJI Mic Mini", "Green Jacket & Beige Trousers"],
            visual_description="[SYNTHETIC SMOKE] Presenter wearing a green jacket and beige trousers holding DJI Mic Mini.",
            frame_ids=["f_000000_000"],
            evidence_ids=takeaway_evs,
        )
    ]

    takeaways = [
        KeyTakeaway(
            text="Synthetic smoke fixture demonstrates product and outfit retrieval.",
            kind=ClaimKind.OBSERVED_FACT,
            evidence_ids=takeaway_evs,
            uncalibrated_confidence=None,
        )
    ]

    recs = [
        Recommendation(
            item="DJI Mic Mini",
            stance="recommended",
            kind=ClaimKind.CREATOR_CLAIM,
            reason="Synthetic smoke recommendation",
            evidence_ids=takeaway_evs,
        )
    ]

    embeddings = [
        EmbeddingRecord(
            target_id="summary",
            target_type="summary",
            space="text",
            model_version=SMOKE_TEXT_MODEL,
            vector=deterministic_smoke_embedding(summary),
        ),
        EmbeddingRecord(
            target_id="f_000000_000",
            target_type="frame",
            space="visual",
            model_version=SMOKE_VISUAL_MODEL,
            start_ms=0,
            end_ms=mid,
            vector=deterministic_smoke_embedding("green jacket beige trousers DJI Mic Mini"),
        ),
    ]

    return VideoRecord(
        video_id=video_id,
        source_url=source_url,
        platform=platform,
        source_id=source_id,
        title=title,
        content_hash=content_hash,
        duration_ms=dur,
        status=VideoStatus.COMPLETE,
        language="en" if has_audio else None,
        modality_statuses=ModalityStatuses(
            speech=speech_state,
            ocr=ModalityState.OK,
            visual=ModalityState.OK,
            fusion=ModalityState.OK,
            text_embedding=ModalityState.OK,
            visual_embedding=ModalityState.OK,
        ),
        summary=summary,
        topics=["audio equipment", "outfit"],
        key_takeaways=takeaways,
        entities=entities,
        segments=segments,
        instructions=[],
        recommendations=recs,
        evidence=ev_list,
        uncertainties=[],
        coverage=CoverageReport(
            candidate_frames=2,
            selected_frames=1,
            ocr_frames_scanned=1,
            selection_reasons={"first_frame": 1},
            truncated=False,
            omissions=[],
        ),
        model_versions=ModelVersions(
            profile="smoke",
            synthetic=True,
            asr_model="smoke-asr" if has_audio else None,
            visual_encoder=SMOKE_VISUAL_MODEL,
            ocr_backend="smoke-ocr",
            vlm_model="smoke-vlm",
            text_embedding_model=SMOKE_TEXT_MODEL,
            text_embedding_dim=SMOKE_DIM,
            visual_embedding_dim=SMOKE_DIM,
        ),
        metrics=VideoMetrics(
            stage_durations_ms={"smoke_analysis": 1.0},
            device_used="cpu",
            precision="synthetic",
        ),
        embeddings=embeddings,
    )
