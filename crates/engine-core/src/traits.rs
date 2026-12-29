use crate::error::Result;
use crate::schema::{
    ChatTurn, ContextCitationInput, GeneratedAnswerResult, QueryEmbeddingsResult, RerankCandidate,
    RerankScore, VideoRecord,
};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ProbeMetadata {
    pub duration_ms: u64,
    pub has_video: bool,
    pub has_audio: bool,
    pub codec_name: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

pub trait MediaProber {
    fn probe(&self, path: &Path) -> Result<ProbeMetadata>;
}

pub trait WorkerClient {
    fn ping(&mut self) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
    fn analyze(
        &mut self,
        video_id: &str,
        media_path: &Path,
        scratch_dir: &Path,
        duration_ms: u64,
        source_url: Option<&str>,
        platform: Option<&str>,
        source_id: Option<&str>,
        title: Option<&str>,
        content_hash: Option<&str>,
        has_audio: bool,
    ) -> Result<VideoRecord>;
    fn embed_query(&mut self, query: &str, spaces: &[String]) -> Result<QueryEmbeddingsResult>;
    fn rerank(
        &mut self,
        query: &str,
        candidates: &[RerankCandidate],
        top_k: usize,
    ) -> Result<Vec<RerankScore>>;
    fn generate_answer(
        &mut self,
        query: &str,
        context_items: &[ContextCitationInput],
        conversation_history: &[ChatTurn],
        max_new_tokens: usize,
        intent: &str,
    ) -> Result<GeneratedAnswerResult>;
    fn shutdown(&mut self) -> Result<()>;
}
