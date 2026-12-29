use std::collections::{HashMap, HashSet};

use engine_core::EngineConfig;

use crate::candidates::RetrievedCandidate;
use crate::query_plan::QueryPlan;

#[derive(Debug, Clone)]
pub struct FusedCandidate {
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
    pub rrf_score: f64,
    pub matched_modalities: Vec<String>,
    pub matched_entities: Vec<String>,
    pub rank_explanation: HashMap<String, f64>,
}

pub fn fuse_candidates_rrf(
    plan: &QueryPlan,
    cfg: &EngineConfig,
    fts_cands: &[RetrievedCandidate],
    text_vec_cands: &[RetrievedCandidate],
    visual_vec_cands: &[RetrievedCandidate],
    entity_cands: &[RetrievedCandidate],
    entity_boosts: &HashMap<String, Vec<String>>,
) -> Vec<FusedCandidate> {
    let rrf_k = cfg.rrf_k;
    let mut by_group: HashMap<String, FusedCandidate> = HashMap::new();

    let mut apply_channel = |channel_name: &str, weight: f64, list: &[RetrievedCandidate]| {
        let mut seen_group = HashSet::new();
        let mut rank = 0usize;
        for c in list {
            let group_key = format!(
                "{}:{}:{}",
                c.video_id,
                c.start_ms.unwrap_or(0) / 5000,
                c.modality
            );
            if !seen_group.insert(group_key.clone()) {
                continue;
            }
            rank += 1;
            let contrib = weight / (rrf_k + rank as f64);

            let entry = by_group.entry(group_key).or_insert_with(|| FusedCandidate {
                doc_id: c.doc_id.clone(),
                video_id: c.video_id.clone(),
                source_url: c.source_url.clone(),
                title: c.title.clone(),
                modality: c.modality.clone(),
                certainty: c.certainty.clone(),
                snippet: c.snippet.clone(),
                start_ms: c.start_ms,
                end_ms: c.end_ms,
                evidence_ids: c.evidence_ids.clone(),
                rrf_score: 0.0,
                matched_modalities: vec![],
                matched_entities: entity_boosts.get(&c.video_id).cloned().unwrap_or_default(),
                rank_explanation: HashMap::new(),
            });

            entry.rrf_score += contrib;
            *entry
                .rank_explanation
                .entry(format!("rrf_{channel_name}"))
                .or_insert(0.0) += contrib;
            if !entry.matched_modalities.contains(&c.channel) {
                entry.matched_modalities.push(c.channel.clone());
            }
            for eid in &c.evidence_ids {
                if !entry.evidence_ids.contains(eid) {
                    entry.evidence_ids.push(eid.clone());
                }
            }
            if (entry.snippet.starts_with("visual_frame:") || entry.snippet.starts_with("summary:"))
                && !c.snippet.is_empty()
                && !c.snippet.starts_with("visual_frame:")
            {
                entry.snippet = c.snippet.clone();
            }
        }
    };

    apply_channel("fts", 1.0, fts_cands);
    apply_channel("text_vec", 1.0, text_vec_cands);
    apply_channel("visual_vec", 0.9, visual_vec_cands);
    apply_channel("entity", 1.2, entity_cands);

    for fc in by_group.values_mut() {
        if !fc.matched_entities.is_empty() {
            let boost = cfg.entity_boost;
            fc.rrf_score += boost;
            fc.rank_explanation
                .insert("entity_boost".to_string(), boost);
        }
    }

    let mut fused: Vec<FusedCandidate> = by_group.into_values().collect();
    fused.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Enforce video-level diversity when comparative or aggregation intent
    if plan.is_broad_or_compare && fused.len() > 2 {
        let mut diversified = Vec::with_capacity(fused.len());
        let mut per_video_count: HashMap<String, usize> = HashMap::new();
        let mut deferred = Vec::new();
        for fc in fused {
            let cnt = per_video_count.entry(fc.video_id.clone()).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                diversified.push(fc);
            } else {
                deferred.push(fc);
            }
        }
        diversified.extend(deferred);
        return diversified;
    }

    fused
}
