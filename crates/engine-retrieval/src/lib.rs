pub mod candidates;
pub mod citations;
pub mod context;
pub mod evaluate;
pub mod fusion;
pub mod query_plan;
pub mod rerank;

use rusqlite::params;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

use engine_core::{EngineConfig, EngineError, QueryEmbeddingsResult, Result};
use engine_store::{le_bytes_to_f32_vec, SqliteStore};

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub video_id: String,
    pub source_url: Option<String>,
    pub title: Option<String>,
    pub score: f64,
    pub matched_modalities: Vec<String>,
    pub matched_snippet: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub matched_entities: Vec<String>,
    pub rank_explanation: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub tenant_id: String,
    pub lexical_only_fallback: bool,
    pub hits: Vec<SearchHit>,
}

pub fn sanitize_fts_query(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '.')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| format!("\"{}\"", s.replace('"', "")))
        .collect();
    if tokens.is_empty() {
        String::new()
    } else {
        tokens.join(" OR ")
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

struct CandidateSignal {
    video_id: String,
    modality: String,
    snippet: String,
    start_ms: Option<u64>,
    end_ms: Option<u64>,
    score: f64,
}

pub fn hybrid_search(
    store: &SqliteStore,
    cfg: &EngineConfig,
    query: &str,
    tenant_id: &str,
    top_k: usize,
    query_embs: Option<&QueryEmbeddingsResult>,
) -> Result<SearchResponse> {
    let conn = store.connection();

    // 1. Tenant-scoped allowed videos
    let mut allowed_videos: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT v.video_id, src.source_url, src.title
                 FROM saves s
                 JOIN videos v ON v.video_id = s.video_id
                 LEFT JOIN sources src ON src.canonical_source_id = v.canonical_source_id
                 WHERE s.tenant_id = ?1",
            )
            .map_err(|e| EngineError::Retrieval(format!("tenant videos query: {e}")))?;
        let rows = stmt
            .query_map(params![tenant_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(|e| EngineError::Retrieval(format!("tenant videos map: {e}")))?;
        for r in rows {
            let (vid, surl, title) = r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
            allowed_videos.insert(vid, (surl, title));
        }
    }

    if allowed_videos.is_empty() {
        return Ok(SearchResponse {
            query: query.to_string(),
            tenant_id: tenant_id.to_string(),
            lexical_only_fallback: query_embs.is_none(),
            hits: vec![],
        });
    }

    // 2. FTS5 lexical candidates
    let mut fts_signals: Vec<CandidateSignal> = Vec::new();
    let fts_q = sanitize_fts_query(query);
    if !fts_q.is_empty() {
        let mut stmt = conn
            .prepare(
                "SELECT video_id, doc_type, start_ms, end_ms, content, bm25(fts_documents) AS rank
                 FROM fts_documents
                 WHERE tenant_id = ?1 AND fts_documents MATCH ?2
                 ORDER BY rank ASC
                 LIMIT 100",
            )
            .map_err(|e| EngineError::Retrieval(format!("fts prepare: {e}")))?;
        let rows = stmt
            .query_map(params![tenant_id, fts_q], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                    r.get::<_, Option<i64>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, f64>(5)?,
                ))
            })
            .map_err(|e| EngineError::Retrieval(format!("fts query: {e}")))?;
        for r in rows {
            let (vid, dtype, sm, em, content, bm25_score) =
                r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
            if allowed_videos.contains_key(&vid) {
                fts_signals.push(CandidateSignal {
                    video_id: vid,
                    modality: format!("fts:{dtype}"),
                    snippet: content,
                    start_ms: sm.map(|v| v.max(0) as u64),
                    end_ms: em.map(|v| v.max(0) as u64),
                    score: -bm25_score,
                });
            }
        }
    }

    // 3. Entity & exact ID matches (tenant-scoped)
    let mut entity_boosts: HashMap<String, Vec<String>> = HashMap::new();
    let q_low = query.trim().to_ascii_lowercase();
    let q_tokens: Vec<String> = q_low
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .filter(|t| t.len() >= 2)
        .map(|s| s.to_string())
        .collect();
    {
        let mut stmt = conn
            .prepare(
                "SELECT e.video_id, e.name, e.normalized_name
                 FROM entities e
                 JOIN saves s ON s.video_id = e.video_id
                 WHERE s.tenant_id = ?1",
            )
            .map_err(|e| EngineError::Retrieval(format!("entity query: {e}")))?;
        let rows = stmt
            .query_map(params![tenant_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })
            .map_err(|e| EngineError::Retrieval(format!("entity map: {e}")))?;
        for r in rows {
            let (vid, name, norm) = r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
            let matched = q_low.contains(&norm)
                || norm.contains(&q_low)
                || q_tokens.iter().any(|t| norm.contains(t.as_str()));
            if matched {
                entity_boosts.entry(vid).or_default().push(name);
            }
        }
    }

    // 4. Vector search (text + visual spaces with strict dimension & model_version validation)
    let mut text_vec_signals: Vec<CandidateSignal> = Vec::new();
    let mut visual_vec_signals: Vec<CandidateSignal> = Vec::new();
    let mut used_vector = false;

    if let Some(qe) = query_embs {
        let mut stmt = conn
            .prepare(
                "SELECT emb.video_id, emb.target_id, emb.target_type, emb.space, emb.model_version, emb.dim, emb.start_ms, emb.end_ms, emb.vector_blob
                 FROM embeddings emb
                 JOIN saves s ON s.video_id = emb.video_id
                 WHERE s.tenant_id = ?1",
            )
            .map_err(|e| EngineError::Retrieval(format!("embeddings query: {e}")))?;

        let rows = stmt
            .query_map(params![tenant_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, Option<i64>>(6)?,
                    r.get::<_, Option<i64>>(7)?,
                    r.get::<_, Vec<u8>>(8)?,
                ))
            })
            .map_err(|e| EngineError::Retrieval(format!("embeddings map: {e}")))?;

        for r in rows {
            let (vid, target_id, target_type, space, model_ver, dim, sm, em, blob) =
                r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
            let vec = le_bytes_to_f32_vec(&blob)?;
            if vec.len() != dim as usize {
                continue;
            }
            if space == "text" {
                if let (Some(q_vec), Some(q_model)) = (&qe.text_embedding, &qe.text_model) {
                    if q_vec.len() == vec.len() && q_model == &model_ver {
                        used_vector = true;
                        let sim = cosine_similarity(q_vec, &vec);
                        text_vec_signals.push(CandidateSignal {
                            video_id: vid,
                            modality: format!("text_vec:{target_type}"),
                            snippet: format!("{target_type}:{target_id}"),
                            start_ms: sm.map(|v| v.max(0) as u64),
                            end_ms: em.map(|v| v.max(0) as u64),
                            score: sim,
                        });
                    }
                }
            } else if space == "visual" {
                if let (Some(q_vec), Some(q_model)) = (&qe.visual_embedding, &qe.visual_model) {
                    if q_vec.len() == vec.len() && q_model == &model_ver {
                        used_vector = true;
                        let sim = cosine_similarity(q_vec, &vec);
                        visual_vec_signals.push(CandidateSignal {
                            video_id: vid,
                            modality: format!("visual_vec:{target_type}"),
                            snippet: format!("frame:{target_id}"),
                            start_ms: sm.map(|v| v.max(0) as u64),
                            end_ms: em.map(|v| v.max(0) as u64),
                            score: sim,
                        });
                    }
                }
            }
        }
    }

    text_vec_signals.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    visual_vec_signals.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 5. Reciprocal Rank Fusion grouped by video_id
    let rrf_k = cfg.rrf_k;
    let mut video_scores: HashMap<String, f64> = HashMap::new();
    let mut video_modalities: HashMap<String, HashSet<String>> = HashMap::new();
    let mut video_best_snippet: HashMap<String, (f64, String, Option<u64>, Option<u64>)> =
        HashMap::new();
    let mut video_expl: HashMap<String, HashMap<String, f64>> = HashMap::new();

    let mut apply_list = |channel: &str, list: &[CandidateSignal]| {
        let mut seen_video = HashSet::new();
        let mut rank = 0usize;
        for sig in list {
            video_modalities
                .entry(sig.video_id.clone())
                .or_default()
                .insert(sig.modality.clone());

            let entry = video_best_snippet.entry(sig.video_id.clone()).or_insert((
                f64::NEG_INFINITY,
                sig.snippet.clone(),
                sig.start_ms,
                sig.end_ms,
            ));
            if sig.score > entry.0 && !sig.snippet.is_empty() {
                *entry = (sig.score, sig.snippet.clone(), sig.start_ms, sig.end_ms);
            }

            if seen_video.insert(sig.video_id.clone()) {
                rank += 1;
                let rrf = 1.0 / (rrf_k + rank as f64);
                *video_scores.entry(sig.video_id.clone()).or_insert(0.0) += rrf;
                video_expl
                    .entry(sig.video_id.clone())
                    .or_default()
                    .insert(format!("rrf_{channel}"), rrf);
            }
        }
    };

    apply_list("fts", &fts_signals);
    apply_list("text_vec", &text_vec_signals);
    apply_list("visual_vec", &visual_vec_signals);

    // Apply entity & exact ID boosts
    for (vid, matched_ents) in &entity_boosts {
        let boost = cfg.entity_boost;
        *video_scores.entry(vid.clone()).or_insert(0.0) += boost;
        video_expl
            .entry(vid.clone())
            .or_default()
            .insert("entity_boost".to_string(), boost);
        video_modalities
            .entry(vid.clone())
            .or_default()
            .insert("entity".to_string());
        video_best_snippet.entry(vid.clone()).or_insert((
            boost,
            format!("Entity: {}", matched_ents.join(", ")),
            None,
            None,
        ));
    }

    let mut hits: Vec<SearchHit> = video_scores
        .into_iter()
        .filter_map(|(vid, score)| {
            let (source_url, title) = allowed_videos.get(&vid)?.clone();
            let mut mods: Vec<String> = video_modalities
                .remove(&vid)
                .unwrap_or_default()
                .into_iter()
                .collect();
            mods.sort();
            let (_, snippet, start_ms, end_ms) =
                video_best_snippet
                    .remove(&vid)
                    .unwrap_or((0.0, String::new(), None, None));
            let matched_entities = entity_boosts.remove(&vid).unwrap_or_default();
            let rank_explanation = video_expl.remove(&vid).unwrap_or_default();
            Some(SearchHit {
                video_id: vid,
                source_url,
                title,
                score,
                matched_modalities: mods,
                matched_snippet: snippet,
                start_ms,
                end_ms,
                matched_entities,
                rank_explanation,
            })
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits.truncate(top_k);

    Ok(SearchResponse {
        query: query.to_string(),
        tenant_id: tenant_id.to_string(),
        lexical_only_fallback: !used_vector,
        hits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        Certainty, CoverageReport, EmbeddingRecord, Entity, EntityType, Evidence, Modality,
        ModalityStatuses, ModelVersions, VideoMetrics, VideoRecord, VideoStatus, SCHEMA_VERSION,
    };

    #[test]
    fn fts_sanitization_handles_punctuation() {
        let q = sanitize_fts_query("DJI-Mic (Mini): \"v2\" OR NOT?");
        assert!(!q.is_empty());
        assert!(q.contains("\"DJI-Mic\""));
    }

    #[test]
    fn hybrid_search_respects_tenant_and_vector_dim() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .upsert_source(
                "s1",
                Some("https://www.instagram.com/reel/R1/"),
                Some("instagram"),
                Some("R1"),
                None,
            )
            .unwrap();

        let rec = VideoRecord {
            video_id: "v1".to_string(),
            schema_version: SCHEMA_VERSION,
            source_url: Some("https://www.instagram.com/reel/R1/".to_string()),
            platform: Some("instagram".to_string()),
            source_id: Some("R1".to_string()),
            title: None,
            content_hash: None,
            duration_ms: 20000,
            status: VideoStatus::Complete,
            status_reason: None,
            language: Some("en".to_string()),
            modality_statuses: ModalityStatuses::default(),
            summary: "Green jacket and beige trousers outfit".to_string(),
            topics: vec!["outfit".to_string()],
            key_takeaways: vec![],
            entities: vec![Entity {
                entity_type: EntityType::Garment,
                name: "Green jacket".to_string(),
                certainty: Certainty::Observed,
                aliases: vec![],
                evidence_ids: vec!["ev1".to_string()],
                attributes: vec![],
            }],
            segments: vec![],
            instructions: vec![],
            recommendations: vec![],
            evidence: vec![Evidence {
                id: "ev1".to_string(),
                modality: Modality::Ocr,
                start_ms: Some(1000),
                end_ms: Some(3000),
                text: "Green jacket".to_string(),
                bbox: None,
                confidence: Some(0.9),
                language: None,
                frame_id: None,
            }],
            uncertainties: vec![],
            coverage: CoverageReport::default(),
            model_versions: ModelVersions::default(),
            metrics: VideoMetrics::default(),
            embeddings: vec![EmbeddingRecord {
                target_id: "sum".to_string(),
                target_type: "summary".to_string(),
                space: "text".to_string(),
                model_version: "m1".to_string(),
                start_ms: None,
                end_ms: None,
                vector: vec![1.0, 0.0, 0.0],
            }],
        };
        store.commit_video_record("t1", "s1", "fp", &rec).unwrap();

        let cfg = EngineConfig::default();
        let qe = QueryEmbeddingsResult {
            text_embedding: Some(vec![1.0, 0.0, 0.0]),
            text_model: Some("m1".to_string()),
            visual_embedding: None,
            visual_model: None,
        };

        let res_t1 = hybrid_search(&store, &cfg, "green jacket", "t1", 5, Some(&qe)).unwrap();
        assert_eq!(res_t1.hits.len(), 1);
        assert!(!res_t1.lexical_only_fallback);

        let res_t2 = hybrid_search(&store, &cfg, "green jacket", "t2", 5, Some(&qe)).unwrap();
        assert_eq!(res_t2.hits.len(), 0);
    }
}
