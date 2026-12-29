use rusqlite::{params, Connection};
use std::collections::HashMap;

use engine_core::{EngineError, QueryEmbeddingsResult, Result};
use engine_store::le_bytes_to_f32_vec;

use crate::{cosine_similarity, sanitize_fts_query};

pub type AllowedVideosMap = HashMap<String, (Option<String>, Option<String>)>;

#[derive(Debug, Clone)]
pub struct RetrievedCandidate {
    pub doc_id: String,
    pub video_id: String,
    pub source_url: Option<String>,
    pub title: Option<String>,
    pub modality: String,
    pub certainty: String,
    pub snippet: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub evidence_ids: Vec<String>,
    pub channel: String,
    pub raw_score: f64,
}

pub fn fetch_allowed_videos(conn: &Connection, tenant_id: &str) -> Result<AllowedVideosMap> {
    let mut map = HashMap::new();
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
        map.insert(vid, (surl, title));
    }
    Ok(map)
}

pub fn fetch_fts_candidates(
    conn: &Connection,
    tenant_id: &str,
    query: &str,
    allowed_videos: &AllowedVideosMap,
    limit: usize,
) -> Result<Vec<RetrievedCandidate>> {
    let mut out = Vec::new();
    let fts_q = sanitize_fts_query(query);
    if fts_q.is_empty() {
        return Ok(out);
    }

    let mut stmt = conn
        .prepare(
            "SELECT video_id, doc_type, source_ref, start_ms, end_ms, content, bm25(fts_documents) AS rank
             FROM fts_documents
             WHERE tenant_id = ?1 AND fts_documents MATCH ?2
             ORDER BY rank ASC
             LIMIT ?3",
        )
        .map_err(|e| EngineError::Retrieval(format!("fts prepare: {e}")))?;
    let rows = stmt
        .query_map(params![tenant_id, fts_q, limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<i64>>(3)?,
                r.get::<_, Option<i64>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, f64>(6)?,
            ))
        })
        .map_err(|e| EngineError::Retrieval(format!("fts query: {e}")))?;

    for r in rows {
        let (vid, dtype, sref, sm, em, content, bm25_score) =
            r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
        if let Some((surl, title)) = allowed_videos.get(&vid) {
            let ev_ids = if dtype == "speech" || dtype == "ocr" || dtype == "visual" {
                vec![sref.clone()]
            } else {
                vec![]
            };
            out.push(RetrievedCandidate {
                doc_id: format!("fts:{vid}:{dtype}:{sref}"),
                video_id: vid,
                source_url: surl.clone(),
                title: title.clone(),
                modality: dtype.clone(),
                certainty: "observed".to_string(),
                snippet: content,
                start_ms: sm.map(|v| v.max(0) as u64),
                end_ms: em.map(|v| v.max(0) as u64),
                evidence_ids: ev_ids,
                channel: format!("fts:{dtype}"),
                raw_score: -bm25_score,
            });
        }
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
pub fn fetch_entity_candidates(
    conn: &Connection,
    tenant_id: &str,
    query: &str,
    exact_tokens: &[String],
    allowed_videos: &AllowedVideosMap,
) -> Result<(Vec<RetrievedCandidate>, HashMap<String, Vec<String>>)> {
    let mut out = Vec::new();
    let mut entity_boosts: HashMap<String, Vec<String>> = HashMap::new();

    let q_low = query.trim().to_ascii_lowercase();
    let q_tokens: Vec<String> = q_low
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .filter(|t| t.len() >= 2)
        .map(|s| s.to_string())
        .collect();
    let exact_low: Vec<String> = exact_tokens
        .iter()
        .map(|t| t.to_ascii_lowercase())
        .collect();

    let mut stmt = conn
        .prepare(
            "SELECT e.video_id, e.entity_type, e.name, e.normalized_name, e.certainty, e.aliases_json, e.evidence_ids_json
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
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
            ))
        })
        .map_err(|e| EngineError::Retrieval(format!("entity map: {e}")))?;

    for r in rows {
        let (vid, etype, name, norm, cert, aliases_json, ev_json) =
            r.map_err(|e| EngineError::Retrieval(e.to_string()))?;
        let aliases: Vec<String> = serde_json::from_str(&aliases_json).unwrap_or_default();
        let ev_ids: Vec<String> = serde_json::from_str(&ev_json).unwrap_or_default();

        let exact_match = q_low.contains(&norm)
            || exact_low.iter().any(|et| norm.contains(et.as_str()))
            || aliases
                .iter()
                .any(|a| q_low.contains(&a.to_ascii_lowercase()));
        let token_match = q_tokens.iter().any(|t| norm.contains(t.as_str()));

        if exact_match || token_match {
            entity_boosts
                .entry(vid.clone())
                .or_default()
                .push(name.clone());
            if let Some((surl, title)) = allowed_videos.get(&vid) {
                out.push(RetrievedCandidate {
                    doc_id: format!("entity:{vid}:{norm}"),
                    video_id: vid,
                    source_url: surl.clone(),
                    title: title.clone(),
                    modality: "entity".to_string(),
                    certainty: cert,
                    snippet: format!("[{etype}] {name}"),
                    start_ms: None,
                    end_ms: None,
                    evidence_ids: ev_ids,
                    channel: "entity".to_string(),
                    raw_score: if exact_match { 2.0 } else { 1.0 },
                });
            }
        }
    }

    Ok((out, entity_boosts))
}

pub fn fetch_vector_candidates(
    conn: &Connection,
    tenant_id: &str,
    query_embs: &QueryEmbeddingsResult,
    allowed_videos: &AllowedVideosMap,
    limit: usize,
) -> Result<(Vec<RetrievedCandidate>, Vec<RetrievedCandidate>, bool)> {
    let mut text_sigs = Vec::new();
    let mut visual_sigs = Vec::new();
    let mut used_vector = false;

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
        let Some((surl, title)) = allowed_videos.get(&vid) else {
            continue;
        };

        if space == "text" {
            if let (Some(q_vec), Some(q_model)) =
                (&query_embs.text_embedding, &query_embs.text_model)
            {
                if q_vec.len() == vec.len() && q_model == &model_ver {
                    used_vector = true;
                    let sim = cosine_similarity(q_vec, &vec);
                    text_sigs.push(RetrievedCandidate {
                        doc_id: format!("text_vec:{vid}:{target_id}"),
                        video_id: vid,
                        source_url: surl.clone(),
                        title: title.clone(),
                        modality: target_type.clone(),
                        certainty: "inferred".to_string(),
                        snippet: format!("{target_type}:{target_id}"),
                        start_ms: sm.map(|v| v.max(0) as u64),
                        end_ms: em.map(|v| v.max(0) as u64),
                        evidence_ids: vec![],
                        channel: format!("text_vec:{target_type}"),
                        raw_score: sim,
                    });
                }
            }
        } else if space == "visual" {
            if let (Some(q_vec), Some(q_model)) =
                (&query_embs.visual_embedding, &query_embs.visual_model)
            {
                if q_vec.len() == vec.len() && q_model == &model_ver {
                    used_vector = true;
                    let sim = cosine_similarity(q_vec, &vec);
                    visual_sigs.push(RetrievedCandidate {
                        doc_id: format!("visual_vec:{vid}:{target_id}"),
                        video_id: vid,
                        source_url: surl.clone(),
                        title: title.clone(),
                        modality: "visual".to_string(),
                        certainty: "inferred".to_string(),
                        snippet: format!("visual_frame:{target_id}"),
                        start_ms: sm.map(|v| v.max(0) as u64),
                        end_ms: em.map(|v| v.max(0) as u64),
                        evidence_ids: vec![],
                        channel: "visual_vec:frame".to_string(),
                        raw_score: sim,
                    });
                }
            }
        }
    }

    text_sigs.sort_by(|a, b| {
        b.raw_score
            .partial_cmp(&a.raw_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    visual_sigs.sort_by(|a, b| {
        b.raw_score
            .partial_cmp(&a.raw_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    text_sigs.truncate(limit);
    visual_sigs.truncate(limit);

    Ok((text_sigs, visual_sigs, used_vector))
}

/// Enrich a visual hit or segment hit with actual stored evidence in its time interval (batched per hit).
pub fn fetch_interval_observations(
    conn: &Connection,
    video_id: &str,
    start_ms: Option<u64>,
    end_ms: Option<u64>,
) -> Result<(String, Vec<String>)> {
    let s = start_ms.unwrap_or(0) as i64;
    let e = end_ms.unwrap_or(i64::MAX as u64) as i64;

    let mut stmt = conn
        .prepare(
            "SELECT evidence_id, modality, text
             FROM evidence
             WHERE video_id = ?1
               AND (start_ms IS NULL OR (start_ms <= ?3 AND COALESCE(end_ms, start_ms) >= ?2))
             ORDER BY COALESCE(start_ms, 0) ASC
             LIMIT 6",
        )
        .map_err(|err| EngineError::Retrieval(format!("interval obs prepare: {err}")))?;

    let rows = stmt
        .query_map(params![video_id, s, e], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })
        .map_err(|err| EngineError::Retrieval(format!("interval obs query: {err}")))?;

    let mut texts = Vec::new();
    let mut ev_ids = Vec::new();
    for r in rows {
        let (eid, modality, text) = r.map_err(|err| EngineError::Retrieval(err.to_string()))?;
        ev_ids.push(eid);
        texts.push(format!("[{modality}] {text}"));
    }
    Ok((texts.join(" | "), ev_ids))
}
