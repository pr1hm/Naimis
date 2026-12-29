use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use engine_core::traits::WorkerClient;
use engine_core::{ChatTurn, EngineConfig, QueryEmbeddingsResult, Result};
use engine_retrieval::candidates::{
    fetch_allowed_videos, fetch_entity_candidates, fetch_fts_candidates, fetch_vector_candidates,
};
use engine_retrieval::citations::{validate_citations, ValidatedSource};
use engine_retrieval::context::build_context_packet;
use engine_retrieval::fusion::fuse_candidates_rrf;
use engine_retrieval::query_plan::plan_query;
use engine_retrieval::rerank::{apply_rerank_scores, build_rerank_inputs};
use engine_store::SqliteStore;

#[derive(Debug, Clone)]
pub struct AskOptions {
    pub query: String,
    pub tenant_id: String,
    pub top_k: usize,
    pub lexical_only: bool,
    pub use_rerank: bool,
    pub max_context_chunks: usize,
    pub max_chars_budget: usize,
    pub max_new_tokens: usize,
    pub conversation_history: Vec<ChatTurn>,
}

impl Default for AskOptions {
    fn default() -> Self {
        Self {
            query: String::new(),
            tenant_id: "local-test".to_string(),
            top_k: 8,
            lexical_only: false,
            use_rerank: true,
            max_context_chunks: 8,
            max_chars_budget: 6000,
            max_new_tokens: 700,
            conversation_history: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AskCoverage {
    pub indexed_videos: usize,
    pub retrieved_videos: usize,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AskMetrics {
    pub retrieval_ms: Option<f64>,
    pub rerank_ms: Option<f64>,
    pub generation_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub cold_start_ms: Option<f64>,
    pub peak_rss_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub synthetic: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AskResponse {
    pub status: String,
    pub answer: String,
    pub sources: Vec<ValidatedSource>,
    pub coverage: AskCoverage,
    pub metrics: AskMetrics,
}

#[derive(Default)]
pub struct AskService {
    query_emb_cache: HashMap<String, QueryEmbeddingsResult>,
    cached_generation: u64,
}

impl AskService {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_caches(&mut self) {
        self.query_emb_cache.clear();
    }

    pub fn ask(
        &mut self,
        store: &SqliteStore,
        cfg: &EngineConfig,
        worker: Option<&mut dyn WorkerClient>,
        opts: &AskOptions,
    ) -> Result<AskResponse> {
        let t_total = Instant::now();
        let gen = store.get_index_generation();
        if gen != self.cached_generation {
            self.cached_generation = gen;
        }

        let (indexed_videos, unresolved_videos) = store.count_tenant_videos(&opts.tenant_id)?;
        let mut limitations = Vec::new();
        if unresolved_videos > 0 {
            limitations.push(format!(
                "{unresolved_videos} source(s) are unresolved/awaiting_media and excluded from answers"
            ));
        }

        if indexed_videos == 0 {
            return Ok(AskResponse {
                status: "insufficient_evidence".to_string(),
                answer: "No indexed videos are available for this tenant yet. Ingest authorized media before asking questions.".to_string(),
                sources: vec![],
                coverage: AskCoverage {
                    indexed_videos: 0,
                    retrieved_videos: 0,
                    limitations,
                },
                metrics: AskMetrics {
                    retrieval_ms: Some(0.0),
                    rerank_ms: None,
                    generation_ms: None,
                    total_ms: Some(t_total.elapsed().as_secs_f64() * 1000.0),
                    cold_start_ms: None,
                    peak_rss_mb: None,
                    peak_vram_mb: None,
                    synthetic: false,
                },
            });
        }

        let t_ret = Instant::now();
        let plan = plan_query(&opts.query, opts.top_k);
        let conn = store.connection();
        let allowed = fetch_allowed_videos(conn, &opts.tenant_id)?;

        let fts_cands = fetch_fts_candidates(
            conn,
            &opts.tenant_id,
            &plan.original_query,
            &allowed,
            plan.per_channel_limit,
        )?;
        let (entity_cands, entity_boosts) = fetch_entity_candidates(
            conn,
            &opts.tenant_id,
            &plan.original_query,
            &plan.exact_tokens,
            &allowed,
        )?;

        let mut worker_opt = worker;
        let mut text_vec_cands = Vec::new();
        let mut visual_vec_cands = Vec::new();

        if !opts.lexical_only {
            let cache_key = format!(
                "{}:{}:{}",
                cfg.recipe_fingerprint(),
                opts.tenant_id,
                plan.normalized_query
            );
            let q_emb_opt = if let Some(cached) = self.query_emb_cache.get(&cache_key) {
                Some(cached.clone())
            } else if let Some(w) = worker_opt.as_deref_mut() {
                let spaces = vec!["text".to_string(), "visual".to_string()];
                if let Ok(res) = w.embed_query(&plan.original_query, &spaces) {
                    if self.query_emb_cache.len() > 256 {
                        self.query_emb_cache.clear();
                    }
                    self.query_emb_cache.insert(cache_key, res.clone());
                    Some(res)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(qe) = q_emb_opt {
                let (tv, vv, used_vec) = fetch_vector_candidates(
                    conn,
                    &opts.tenant_id,
                    &qe,
                    &allowed,
                    plan.per_channel_limit,
                )?;
                text_vec_cands = tv;
                visual_vec_cands = vv;
                if !used_vec {
                    limitations.push("No compatible vector embeddings matched query encoder; used lexical/entity channels".to_string());
                }
            } else {
                limitations
                    .push("Query encoder unavailable; used lexical/entity channels".to_string());
            }
        } else {
            limitations.push("Lexical-only mode enabled (--lexical-only)".to_string());
        }

        let mut fused = fuse_candidates_rrf(
            &plan,
            cfg,
            &fts_cands,
            &text_vec_cands,
            &visual_vec_cands,
            &entity_cands,
            &entity_boosts,
        );
        let retrieval_ms = t_ret.elapsed().as_secs_f64() * 1000.0;

        let mut rerank_ms = None;
        if opts.use_rerank && fused.len() > 1 {
            if let Some(w) = worker_opt.as_deref_mut() {
                let t_rr = Instant::now();
                let rr_inputs = build_rerank_inputs(&fused, 20);
                if let Ok(scores) = w.rerank(&plan.original_query, &rr_inputs, opts.top_k.max(8)) {
                    apply_rerank_scores(&mut fused, &scores);
                    rerank_ms = Some(t_rr.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }

        let packet =
            build_context_packet(conn, &fused, opts.max_context_chunks, opts.max_chars_budget)?;
        let retrieved_videos: HashSet<&str> = packet.iter().map(|c| c.video_id.as_str()).collect();
        let retrieved_video_count = retrieved_videos.len();

        if packet.is_empty() {
            return Ok(AskResponse {
                status: "insufficient_evidence".to_string(),
                answer: "No matching evidence was found in your indexed reels for this question."
                    .to_string(),
                sources: vec![],
                coverage: AskCoverage {
                    indexed_videos,
                    retrieved_videos: 0,
                    limitations,
                },
                metrics: AskMetrics {
                    retrieval_ms: Some(retrieval_ms),
                    rerank_ms,
                    generation_ms: None,
                    total_ms: Some(t_total.elapsed().as_secs_f64() * 1000.0),
                    cold_start_ms: None,
                    peak_rss_mb: None,
                    peak_vram_mb: None,
                    synthetic: false,
                },
            });
        }

        if let Some(w) = worker_opt {
            match w.generate_answer(
                &plan.original_query,
                &packet,
                &opts.conversation_history,
                opts.max_new_tokens,
                plan.intent.as_str(),
            ) {
                Ok(gen_res) => {
                    let validated =
                        validate_citations(&gen_res.answer, &gen_res.cited_ids, &packet);
                    let status = if !validated.invalid_citations_removed.is_empty()
                        && validated.valid_sources.is_empty()
                    {
                        limitations.push(
                            "Model citations could not be verified against context".to_string(),
                        );
                        "partial".to_string()
                    } else {
                        gen_res.status
                    };
                    return Ok(AskResponse {
                        status,
                        answer: validated.sanitized_answer,
                        sources: validated.valid_sources,
                        coverage: AskCoverage {
                            indexed_videos,
                            retrieved_videos: retrieved_video_count,
                            limitations,
                        },
                        metrics: AskMetrics {
                            retrieval_ms: Some(retrieval_ms),
                            rerank_ms,
                            generation_ms: gen_res.generation_ms,
                            total_ms: Some(t_total.elapsed().as_secs_f64() * 1000.0),
                            cold_start_ms: gen_res.cold_start_ms,
                            peak_rss_mb: gen_res.peak_rss_mb,
                            peak_vram_mb: gen_res.peak_vram_mb,
                            synthetic: gen_res.synthetic,
                        },
                    });
                }
                Err(e) => {
                    limitations.push(format!(
                        "Answer generator unavailable ({e}); returning evidence-only summary"
                    ));
                }
            }
        } else {
            limitations.push(
                "Answer generator worker not available; returning evidence-only summary"
                    .to_string(),
            );
        }

        // Evidence-only fallback when generator is unavailable
        let mut fallback_lines = Vec::new();
        let mut cited = Vec::new();
        for c in packet.iter().take(5) {
            fallback_lines.push(format!("- {} [{}]", c.excerpt, c.citation_id));
            cited.push(c.citation_id.clone());
        }
        let raw = format!(
            "Evidence-only matches (answer generation unavailable):\n{}",
            fallback_lines.join("\n")
        );
        let validated = validate_citations(&raw, &cited, &packet);

        Ok(AskResponse {
            status: "partial".to_string(),
            answer: validated.sanitized_answer,
            sources: validated.valid_sources,
            coverage: AskCoverage {
                indexed_videos,
                retrieved_videos: retrieved_video_count,
                limitations,
            },
            metrics: AskMetrics {
                retrieval_ms: Some(retrieval_ms),
                rerank_ms,
                generation_ms: None,
                total_ms: Some(t_total.elapsed().as_secs_f64() * 1000.0),
                cold_start_ms: None,
                peak_rss_mb: None,
                peak_vram_mb: None,
                synthetic: false,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        Certainty, CoverageReport, Entity, EntityType, Evidence, Modality, ModalityStatuses,
        ModelVersions, Segment, VideoMetrics, VideoRecord, VideoStatus, SCHEMA_VERSION,
    };

    fn make_record(vid: &str, url: &str, product: &str, text: &str) -> VideoRecord {
        VideoRecord {
            video_id: vid.to_string(),
            schema_version: SCHEMA_VERSION,
            source_url: Some(url.to_string()),
            platform: Some("instagram".to_string()),
            source_id: Some(vid.to_string()),
            title: None,
            content_hash: Some(format!("hash_{vid}")),
            duration_ms: 20000,
            status: VideoStatus::Complete,
            status_reason: None,
            language: Some("en".to_string()),
            modality_statuses: ModalityStatuses::default(),
            summary: format!("Review of {product}"),
            topics: vec!["audio".to_string()],
            key_takeaways: vec![],
            entities: vec![Entity {
                entity_type: EntityType::Product,
                name: product.to_string(),
                certainty: Certainty::Observed,
                aliases: vec![],
                evidence_ids: vec!["ev1".to_string()],
                attributes: vec![],
            }],
            segments: vec![Segment {
                segment_id: "s1".to_string(),
                start_ms: 1000,
                end_ms: 5000,
                transcript: text.to_string(),
                ocr_text: vec![product.to_string()],
                visual_description: format!("Close-up of {product}"),
                frame_ids: vec!["f1".to_string()],
                evidence_ids: vec!["ev1".to_string()],
            }],
            instructions: vec![],
            recommendations: vec![],
            evidence: vec![Evidence {
                id: "ev1".to_string(),
                modality: Modality::Ocr,
                start_ms: Some(1000),
                end_ms: Some(5000),
                text: product.to_string(),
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
        }
    }

    #[test]
    fn ask_handles_empty_and_unresolved_corpus() {
        let store = SqliteStore::open_in_memory().unwrap();
        store
            .upsert_source(
                "src_unres",
                Some("https://www.instagram.com/reel/UNRES/"),
                Some("instagram"),
                Some("UNRES"),
                None,
            )
            .unwrap();
        store
            .record_job_status(
                "t1",
                "src_unres",
                "v1:smoke:cpu",
                VideoStatus::AwaitingMedia,
                Some("awaiting_media"),
                Some("no manifest"),
                false,
            )
            .unwrap();

        let cfg = EngineConfig::default();
        let mut svc = AskService::new();
        let opts = AskOptions {
            query: "What microphone did I save?".to_string(),
            tenant_id: "t1".to_string(),
            ..AskOptions::default()
        };
        let resp = svc.ask(&store, &cfg, None, &opts).unwrap();
        assert_eq!(resp.status, "insufficient_evidence");
        assert_eq!(resp.coverage.indexed_videos, 0);
        assert!(!resp.coverage.limitations.is_empty());
    }

    #[test]
    fn ask_respects_tenant_isolation_and_compares_reels() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .upsert_source(
                "s1",
                Some("https://www.instagram.com/reel/A/"),
                Some("instagram"),
                Some("A"),
                None,
            )
            .unwrap();
        store
            .upsert_source(
                "s2",
                Some("https://www.instagram.com/reel/B/"),
                Some("instagram"),
                Some("B"),
                None,
            )
            .unwrap();

        let r1 = make_record(
            "v1",
            "https://www.instagram.com/reel/A/",
            "DJI Mic Mini",
            "Compact wireless mic",
        );
        let r2 = make_record(
            "v2",
            "https://www.instagram.com/reel/B/",
            "WH-1000XM5",
            "Noise cancelling headphones",
        );
        store.commit_video_record("t1", "s1", "fp", &r1).unwrap();
        store.commit_video_record("t1", "s2", "fp", &r2).unwrap();

        let cfg = EngineConfig::default();
        let mut svc = AskService::new();

        // Tenant t2 must see 0 indexed videos
        let resp_t2 = svc
            .ask(
                &store,
                &cfg,
                None,
                &AskOptions {
                    query: "DJI Mic Mini".to_string(),
                    tenant_id: "t2".to_string(),
                    lexical_only: true,
                    ..AskOptions::default()
                },
            )
            .unwrap();
        assert_eq!(resp_t2.status, "insufficient_evidence");

        // Tenant t1 lexical-only evidence fallback
        let resp_t1 = svc
            .ask(
                &store,
                &cfg,
                None,
                &AskOptions {
                    query: "Compare DJI Mic Mini and WH-1000XM5".to_string(),
                    tenant_id: "t1".to_string(),
                    lexical_only: true,
                    ..AskOptions::default()
                },
            )
            .unwrap();
        assert_eq!(resp_t1.status, "partial");
        assert_eq!(resp_t1.coverage.retrieved_videos, 2);
        assert!(!resp_t1.sources.is_empty());
    }

    #[test]
    fn ask_retrieves_local_video_by_filename_without_source_url() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .upsert_source(
                "src_local",
                None,
                Some("local"),
                Some("Aarush_Fashion.mp4"),
                Some("Aarush_Fashion.mp4"),
            )
            .unwrap();
        let mut rec = make_record("v_local", "", "Linen Jacket", "Summer outfit review");
        rec.source_url = None;
        rec.platform = Some("local".to_string());
        rec.title = Some("Aarush_Fashion.mp4".to_string());
        store
            .commit_video_record("t1", "src_local", "fp", &rec)
            .unwrap();

        let cfg = EngineConfig::default();
        let mut svc = AskService::new();
        let resp = svc
            .ask(
                &store,
                &cfg,
                None,
                &AskOptions {
                    query: "Aarush_Fashion.mp4".to_string(),
                    tenant_id: "t1".to_string(),
                    lexical_only: true,
                    ..AskOptions::default()
                },
            )
            .unwrap();
        assert_eq!(resp.status, "partial");
        assert!(!resp.sources.is_empty());
        assert_eq!(
            resp.sources[0].filename.as_deref(),
            Some("Aarush_Fashion.mp4")
        );
        assert!(resp.sources[0].source_url.is_none());
    }
}
