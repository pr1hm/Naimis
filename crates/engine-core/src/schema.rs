use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::error::{EngineError, Result};

pub const SCHEMA_VERSION: u32 = 1;
pub const WORKER_PROTOCOL_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoStatus {
    Queued,
    Acquiring,
    AwaitingMedia,
    Processing,
    Complete,
    Partial,
    Failed,
    Interrupted,
    UnsupportedMedia,
}

impl std::fmt::Display for VideoStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Queued => "queued",
            Self::Acquiring => "acquiring",
            Self::AwaitingMedia => "awaiting_media",
            Self::Processing => "processing",
            Self::Complete => "complete",
            Self::Partial => "partial",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
            Self::UnsupportedMedia => "unsupported_media",
        };
        write!(f, "{s}")
    }
}

pub mod error_codes {
    pub const AUTHORIZATION_REQUIRED: &str = "authorization_required";
    pub const SOURCE_UNAVAILABLE: &str = "source_unavailable";
    pub const RATE_LIMITED: &str = "rate_limited";
    pub const ACQUISITION_FAILED: &str = "acquisition_failed";
    pub const INVALID_MEDIA: &str = "invalid_media";
    pub const UNSUPPORTED_MEDIA_TYPE: &str = "unsupported_media_type";
    pub const INFERENCE_FAILED: &str = "inference_failed";
    pub const GPU_OUT_OF_MEMORY: &str = "gpu_out_of_memory";
    pub const INDEXING_FAILED: &str = "indexing_failed";
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModalityState {
    Ok,
    Skipped,
    Failed,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ModalityStatuses {
    pub speech: ModalityState,
    pub ocr: ModalityState,
    pub visual: ModalityState,
    pub fusion: ModalityState,
    pub text_embedding: ModalityState,
    pub visual_embedding: ModalityState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Certainty {
    Observed,
    Stated,
    Inferred,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityType {
    Product,
    Brand,
    Model,
    Place,
    Landmark,
    Person,
    Outfit,
    Garment,
    Color,
    Game,
    MediaTitle,
    Technique,
    Tool,
    Technology,
    Activity,
    Concept,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityAttribute {
    pub key: String,
    pub value: String,
    pub certainty: Certainty,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    #[serde(rename = "type")]
    pub entity_type: EntityType,
    pub name: String,
    pub certainty: Certainty,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub attributes: Vec<EntityAttribute>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimKind {
    ObservedFact,
    CreatorClaim,
    LiteralText,
    Inference,
    Uncertain,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyTakeaway {
    pub text: String,
    pub kind: ClaimKind,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub uncalibrated_confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionStep {
    pub step_number: u32,
    pub text: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recommendation {
    pub item: String,
    pub stance: String,
    pub kind: ClaimKind,
    pub reason: Option<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    pub segment_id: String,
    pub start_ms: u64,
    pub end_ms: u64,
    #[serde(default)]
    pub transcript: String,
    #[serde(default)]
    pub ocr_text: Vec<String>,
    #[serde(default)]
    pub visual_description: String,
    #[serde(default)]
    pub frame_ids: Vec<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Speech,
    Ocr,
    Visual,
    Metadata,
    AudioEvent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence {
    pub id: String,
    pub modality: Modality,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub text: String,
    #[serde(default)]
    pub bbox: Option<[f32; 4]>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub frame_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Uncertainty {
    pub field: String,
    pub reason: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CoverageReport {
    pub candidate_frames: u32,
    pub selected_frames: u32,
    pub ocr_frames_scanned: u32,
    pub selection_reasons: HashMap<String, u32>,
    pub truncated: bool,
    pub omissions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ModelVersions {
    pub profile: String,
    pub synthetic: bool,
    pub asr_model: Option<String>,
    pub visual_encoder: Option<String>,
    pub ocr_backend: Option<String>,
    pub vlm_model: Option<String>,
    pub text_embedding_model: Option<String>,
    pub text_embedding_dim: Option<usize>,
    pub visual_embedding_dim: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VideoMetrics {
    pub stage_durations_ms: HashMap<String, f64>,
    pub cold_model_load_ms: Option<f64>,
    pub total_wall_ms: f64,
    pub peak_rss_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub device_used: String,
    pub precision: Option<String>,
    pub retries: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRecord {
    pub target_id: String,
    pub target_type: String, // "summary", "segment", "entity", "claim", "frame"
    pub space: String,       // "text" or "visual"
    pub model_version: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoRecord {
    pub video_id: String,
    pub schema_version: u32,
    pub source_url: Option<String>,
    pub platform: Option<String>,
    pub source_id: Option<String>,
    pub title: Option<String>,
    pub content_hash: Option<String>,
    pub duration_ms: u64,
    pub status: VideoStatus,
    #[serde(default)]
    pub status_reason: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub modality_statuses: ModalityStatuses,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub topics: Vec<String>,
    #[serde(default)]
    pub key_takeaways: Vec<KeyTakeaway>,
    #[serde(default)]
    pub entities: Vec<Entity>,
    #[serde(default)]
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub instructions: Vec<InstructionStep>,
    #[serde(default)]
    pub recommendations: Vec<Recommendation>,
    #[serde(default)]
    pub evidence: Vec<Evidence>,
    #[serde(default)]
    pub uncertainties: Vec<Uncertainty>,
    #[serde(default)]
    pub coverage: CoverageReport,
    #[serde(default)]
    pub model_versions: ModelVersions,
    #[serde(default)]
    pub metrics: VideoMetrics,
    #[serde(default)]
    pub embeddings: Vec<EmbeddingRecord>,
}

impl VideoRecord {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(EngineError::SchemaValidation(format!(
                "unsupported schema_version {}, expected {SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        if self.video_id.trim().is_empty() {
            return Err(EngineError::SchemaValidation(
                "video_id must not be empty".to_string(),
            ));
        }

        let mut evidence_ids = HashSet::new();
        for ev in &self.evidence {
            if !evidence_ids.insert(ev.id.as_str()) {
                return Err(EngineError::SchemaValidation(format!(
                    "duplicate evidence id: {}",
                    ev.id
                )));
            }
            if ev.modality != Modality::Metadata {
                validate_interval(ev.start_ms, ev.end_ms, self.duration_ms, &ev.id)?;
            }
        }

        for seg in &self.segments {
            if seg.start_ms > seg.end_ms {
                return Err(EngineError::SchemaValidation(format!(
                    "segment {} has start_ms > end_ms",
                    seg.segment_id
                )));
            }
            if self.duration_ms > 0 && seg.end_ms > self.duration_ms {
                return Err(EngineError::SchemaValidation(format!(
                    "segment {} end_ms {} exceeds duration_ms {}",
                    seg.segment_id, seg.end_ms, self.duration_ms
                )));
            }
            check_evidence_refs(&seg.evidence_ids, &evidence_ids, &seg.segment_id)?;
        }

        for ent in &self.entities {
            check_evidence_refs(&ent.evidence_ids, &evidence_ids, &ent.name)?;
            for attr in &ent.attributes {
                check_evidence_refs(&attr.evidence_ids, &evidence_ids, &ent.name)?;
            }
        }

        for kt in &self.key_takeaways {
            check_evidence_refs(&kt.evidence_ids, &evidence_ids, "key_takeaway")?;
        }

        for inst in &self.instructions {
            validate_interval(inst.start_ms, inst.end_ms, self.duration_ms, "instruction")?;
            check_evidence_refs(&inst.evidence_ids, &evidence_ids, "instruction")?;
        }

        for rec in &self.recommendations {
            check_evidence_refs(&rec.evidence_ids, &evidence_ids, &rec.item)?;
        }

        Ok(())
    }
}

fn validate_interval(
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    duration_ms: u64,
    ctx: &str,
) -> Result<()> {
    match (start_ms, end_ms) {
        (Some(s), Some(e)) => {
            if s > e {
                return Err(EngineError::SchemaValidation(format!(
                    "{ctx}: start_ms ({s}) > end_ms ({e})"
                )));
            }
            if duration_ms > 0 && e > duration_ms {
                return Err(EngineError::SchemaValidation(format!(
                    "{ctx}: end_ms ({e}) > duration_ms ({duration_ms})"
                )));
            }
        }
        (Some(s), None) if duration_ms > 0 && s > duration_ms => {
            return Err(EngineError::SchemaValidation(format!(
                "{ctx}: start_ms ({s}) > duration_ms ({duration_ms})"
            )));
        }
        _ => {}
    }
    Ok(())
}

fn check_evidence_refs(refs: &[String], valid: &HashSet<&str>, ctx: &str) -> Result<()> {
    for r in refs {
        if !valid.contains(r.as_str()) {
            return Err(EngineError::SchemaValidation(format!(
                "{ctx} references missing evidence_id '{r}'"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerOp {
    Ping,
    Init {
        profile: String,
        device: String,
        model_registry_path: String,
        model_cache_dir: Option<String>,
        hosted_endpoint: Option<String>,
        hosted_model: Option<String>,
    },
    AcquireMedia {
        source_url: String,
        scratch_dir: String,
        provider: String,
        max_bytes: u64,
        max_duration_sec: u64,
        authorization_basis: String,
    },
    Analyze {
        video_id: String,
        media_path: String,
        scratch_dir: String,
        duration_ms: u64,
        source_url: Option<String>,
        platform: Option<String>,
        source_id: Option<String>,
        title: Option<String>,
        content_hash: Option<String>,
        has_audio: bool,
    },
    EmbedQuery {
        query: String,
        spaces: Vec<String>,
    },
    Rerank {
        query: String,
        candidates: Vec<RerankCandidate>,
        top_k: usize,
    },
    GenerateAnswer {
        query: String,
        context_items: Vec<ContextCitationInput>,
        #[serde(default)]
        conversation_history: Vec<ChatTurn>,
        max_new_tokens: usize,
        intent: String,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankCandidate {
    pub doc_id: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankScore {
    pub doc_id: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextCitationInput {
    pub citation_id: String,
    pub video_id: String,
    pub source_url: Option<String>,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub modality: String,
    pub certainty: String,
    pub excerpt: String,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedAnswerResult {
    pub status: String,
    pub answer: String,
    #[serde(default)]
    pub cited_ids: Vec<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub synthetic: bool,
    #[serde(default)]
    pub generation_ms: Option<f64>,
    #[serde(default)]
    pub cold_start_ms: Option<f64>,
    #[serde(default)]
    pub peak_rss_mb: Option<f64>,
    #[serde(default)]
    pub peak_vram_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub protocol_version: u32,
    pub request_id: String,
    #[serde(flatten)]
    pub op: WorkerOp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryEmbeddingsResult {
    pub text_embedding: Option<Vec<f32>>,
    pub text_model: Option<String>,
    pub visual_embedding: Option<Vec<f32>>,
    pub visual_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcquiredMediaResult {
    pub local_path: String,
    pub sha256_hex: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub acquisition_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub protocol_version: u32,
    pub request_id: String,
    pub ok: bool,
    #[serde(default)]
    pub error_code: Option<String>,
    #[serde(default)]
    pub error_message: Option<String>,
    #[serde(default)]
    pub acquired_media: Option<AcquiredMediaResult>,
    #[serde(default)]
    pub video_record: Option<VideoRecord>,
    #[serde(default)]
    pub query_embeddings: Option<QueryEmbeddingsResult>,
    #[serde(default)]
    pub rerank_scores: Option<Vec<RerankScore>>,
    #[serde(default)]
    pub generated_answer: Option<GeneratedAnswerResult>,
    #[serde(default)]
    pub capabilities: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_roundtrip_and_validation() {
        let rec = VideoRecord {
            video_id: "vid1".to_string(),
            schema_version: SCHEMA_VERSION,
            source_url: Some("https://www.instagram.com/reel/EXAMPLE/".to_string()),
            platform: Some("instagram".to_string()),
            source_id: Some("EXAMPLE".to_string()),
            title: None,
            content_hash: Some("abc".to_string()),
            duration_ms: 60000,
            status: VideoStatus::Complete,
            status_reason: None,
            language: Some("en".to_string()),
            modality_statuses: ModalityStatuses::default(),
            summary: "Test summary".to_string(),
            topics: vec!["audio".to_string()],
            key_takeaways: vec![KeyTakeaway {
                text: "Recommended".to_string(),
                kind: ClaimKind::CreatorClaim,
                evidence_ids: vec!["ev1".to_string()],
                uncalibrated_confidence: Some(0.8),
            }],
            entities: vec![Entity {
                entity_type: EntityType::Product,
                name: "DJI Mic Mini".to_string(),
                certainty: Certainty::Observed,
                aliases: vec![],
                evidence_ids: vec!["ev1".to_string()],
                attributes: vec![],
            }],
            segments: vec![Segment {
                segment_id: "s1".to_string(),
                start_ms: 1000,
                end_ms: 5000,
                transcript: "hello".to_string(),
                ocr_text: vec!["DJI".to_string()],
                visual_description: "mic".to_string(),
                frame_ids: vec!["f1".to_string()],
                evidence_ids: vec!["ev1".to_string()],
            }],
            instructions: vec![],
            recommendations: vec![],
            evidence: vec![Evidence {
                id: "ev1".to_string(),
                modality: Modality::Ocr,
                start_ms: Some(1000),
                end_ms: Some(2000),
                text: "DJI Mic Mini".to_string(),
                bbox: None,
                confidence: Some(0.95),
                language: Some("en".to_string()),
                frame_id: Some("f1".to_string()),
            }],
            uncertainties: vec![],
            coverage: CoverageReport::default(),
            model_versions: ModelVersions::default(),
            metrics: VideoMetrics::default(),
            embeddings: vec![],
        };
        rec.validate().expect("valid record");
        let json = serde_json::to_string(&rec).expect("serialize");
        let parsed: VideoRecord = serde_json::from_str(&json).expect("deserialize");
        parsed.validate().expect("valid after roundtrip");
    }

    #[test]
    fn schema_rejects_missing_evidence_ref() {
        let rec = VideoRecord {
            video_id: "vid1".to_string(),
            schema_version: SCHEMA_VERSION,
            source_url: None,
            platform: None,
            source_id: None,
            title: None,
            content_hash: None,
            duration_ms: 10000,
            status: VideoStatus::Complete,
            status_reason: None,
            language: None,
            modality_statuses: ModalityStatuses::default(),
            summary: String::new(),
            topics: vec![],
            key_takeaways: vec![],
            entities: vec![Entity {
                entity_type: EntityType::Product,
                name: "Mic".to_string(),
                certainty: Certainty::Observed,
                aliases: vec![],
                evidence_ids: vec!["missing_ev".to_string()],
                attributes: vec![],
            }],
            segments: vec![],
            instructions: vec![],
            recommendations: vec![],
            evidence: vec![],
            uncertainties: vec![],
            coverage: CoverageReport::default(),
            model_versions: ModelVersions::default(),
            metrics: VideoMetrics::default(),
            embeddings: vec![],
        };
        assert!(rec.validate().is_err());
    }
}
