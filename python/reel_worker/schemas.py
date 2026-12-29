from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = 1
WORKER_PROTOCOL_VERSION = 1


class VideoStatus(str, Enum):
    QUEUED = "queued"
    AWAITING_MEDIA = "awaiting_media"
    PROCESSING = "processing"
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ModalityState(str, Enum):
    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class ModalityStatuses(BaseModel):
    speech: ModalityState = ModalityState.UNAVAILABLE
    ocr: ModalityState = ModalityState.UNAVAILABLE
    visual: ModalityState = ModalityState.UNAVAILABLE
    fusion: ModalityState = ModalityState.UNAVAILABLE
    text_embedding: ModalityState = ModalityState.UNAVAILABLE
    visual_embedding: ModalityState = ModalityState.UNAVAILABLE


class Certainty(str, Enum):
    OBSERVED = "observed"
    STATED = "stated"
    INFERRED = "inferred"
    UNKNOWN = "unknown"


class EntityType(str, Enum):
    PRODUCT = "product"
    BRAND = "brand"
    MODEL = "model"
    PLACE = "place"
    LANDMARK = "landmark"
    PERSON = "person"
    OUTFIT = "outfit"
    GARMENT = "garment"
    COLOR = "color"
    GAME = "game"
    MEDIA_TITLE = "media_title"
    TECHNIQUE = "technique"
    TOOL = "tool"
    TECHNOLOGY = "technology"
    ACTIVITY = "activity"
    CONCEPT = "concept"


class EntityAttribute(BaseModel):
    key: str
    value: str
    certainty: Certainty
    evidence_ids: list[str] = Field(default_factory=list)


class Entity(BaseModel):
    type: EntityType
    name: str
    certainty: Certainty
    aliases: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    attributes: list[EntityAttribute] = Field(default_factory=list)


class ClaimKind(str, Enum):
    OBSERVED_FACT = "observed_fact"
    CREATOR_CLAIM = "creator_claim"
    LITERAL_TEXT = "literal_text"
    INFERENCE = "inference"
    UNCERTAIN = "uncertain"


class KeyTakeaway(BaseModel):
    text: str
    kind: ClaimKind
    evidence_ids: list[str] = Field(default_factory=list)
    uncalibrated_confidence: Optional[float] = None


class InstructionStep(BaseModel):
    step_number: int
    text: str
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    item: str
    stance: str
    kind: ClaimKind
    reason: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)


class Segment(BaseModel):
    segment_id: str
    start_ms: int
    end_ms: int
    transcript: str = ""
    ocr_text: list[str] = Field(default_factory=list)
    visual_description: str = ""
    frame_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class Modality(str, Enum):
    SPEECH = "speech"
    OCR = "ocr"
    VISUAL = "visual"
    METADATA = "metadata"
    AUDIO_EVENT = "audio_event"


class Evidence(BaseModel):
    id: str
    modality: Modality
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    text: str
    bbox: Optional[list[float]] = None
    confidence: Optional[float] = None
    language: Optional[str] = None
    frame_id: Optional[str] = None


class Uncertainty(BaseModel):
    field: str
    reason: str
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None


class CoverageReport(BaseModel):
    candidate_frames: int = 0
    selected_frames: int = 0
    ocr_frames_scanned: int = 0
    selection_reasons: dict[str, int] = Field(default_factory=dict)
    truncated: bool = False
    omissions: list[str] = Field(default_factory=list)


class ModelVersions(BaseModel):
    profile: str = "smoke"
    synthetic: bool = False
    asr_model: Optional[str] = None
    visual_encoder: Optional[str] = None
    ocr_backend: Optional[str] = None
    vlm_model: Optional[str] = None
    text_embedding_model: Optional[str] = None
    text_embedding_dim: Optional[int] = None
    visual_embedding_dim: Optional[int] = None


class VideoMetrics(BaseModel):
    stage_durations_ms: dict[str, float] = Field(default_factory=dict)
    cold_model_load_ms: Optional[float] = None
    total_wall_ms: float = 0.0
    peak_rss_mb: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    device_used: str = "cpu"
    precision: Optional[str] = None
    retries: int = 0


class EmbeddingRecord(BaseModel):
    target_id: str
    target_type: str
    space: Literal["text", "visual"]
    model_version: str
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    vector: list[float]


class VideoRecord(BaseModel):
    video_id: str
    schema_version: int = SCHEMA_VERSION
    source_url: Optional[str] = None
    platform: Optional[str] = None
    source_id: Optional[str] = None
    title: Optional[str] = None
    content_hash: Optional[str] = None
    duration_ms: int
    status: VideoStatus
    status_reason: Optional[str] = None
    language: Optional[str] = None
    modality_statuses: ModalityStatuses = Field(default_factory=ModalityStatuses)
    summary: str = ""
    topics: list[str] = Field(default_factory=list)
    key_takeaways: list[KeyTakeaway] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    instructions: list[InstructionStep] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    uncertainties: list[Uncertainty] = Field(default_factory=list)
    coverage: CoverageReport = Field(default_factory=CoverageReport)
    model_versions: ModelVersions = Field(default_factory=ModelVersions)
    metrics: VideoMetrics = Field(default_factory=VideoMetrics)
    embeddings: list[EmbeddingRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence_refs(self) -> "VideoRecord":
        ev_ids = {ev.id for ev in self.evidence}
        for seg in self.segments:
            for ref in seg.evidence_ids:
                if ref not in ev_ids:
                    raise ValueError(f"segment {seg.segment_id} references missing evidence '{ref}'")
        for ent in self.entities:
            for ref in ent.evidence_ids:
                if ref not in ev_ids:
                    raise ValueError(f"entity {ent.name} references missing evidence '{ref}'")
            for attr in ent.attributes:
                for ref in attr.evidence_ids:
                    if ref not in ev_ids:
                        raise ValueError(f"entity attr {ent.name}.{attr.key} references missing evidence '{ref}'")
        for kt in self.key_takeaways:
            for ref in kt.evidence_ids:
                if ref not in ev_ids:
                    raise ValueError(f"key_takeaway references missing evidence '{ref}'")
        for inst in self.instructions:
            for ref in inst.evidence_ids:
                if ref not in ev_ids:
                    raise ValueError(f"instruction references missing evidence '{ref}'")
        for rec in self.recommendations:
            for ref in rec.evidence_ids:
                if ref not in ev_ids:
                    raise ValueError(f"recommendation references missing evidence '{ref}'")
        return self


class QueryEmbeddingsResult(BaseModel):
    text_embedding: Optional[list[float]] = None
    text_model: Optional[str] = None
    visual_embedding: Optional[list[float]] = None
    visual_model: Optional[str] = None


class RerankScore(BaseModel):
    doc_id: str
    score: float


class GeneratedAnswerResult(BaseModel):
    status: str
    answer: str
    cited_ids: list[str] = Field(default_factory=list)
    model_id: Optional[str] = None
    synthetic: bool = False
    generation_ms: Optional[float] = None
    cold_start_ms: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    peak_vram_mb: Optional[float] = None


class AcquiredMediaResult(BaseModel):
    local_path: str
    sha256_hex: str
    size_bytes: int
    title: Optional[str] = None
    source_id: Optional[str] = None
    acquisition_ms: Optional[float] = None


class WorkerResponse(BaseModel):
    protocol_version: int = WORKER_PROTOCOL_VERSION
    request_id: str
    ok: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    acquired_media: Optional[AcquiredMediaResult] = None
    video_record: Optional[VideoRecord] = None
    query_embeddings: Optional[QueryEmbeddingsResult] = None
    rerank_scores: Optional[list[RerankScore]] = None
    generated_answer: Optional[GeneratedAnswerResult] = None
    capabilities: Optional[dict[str, Any]] = None
