use std::collections::HashMap;

use engine_core::{RerankCandidate, RerankScore};

use crate::fusion::FusedCandidate;

pub fn build_rerank_inputs(fused: &[FusedCandidate], max_items: usize) -> Vec<RerankCandidate> {
    fused
        .iter()
        .take(max_items)
        .map(|fc| RerankCandidate {
            doc_id: fc.doc_id.clone(),
            text: fc.snippet.clone(),
        })
        .collect()
}

pub fn apply_rerank_scores(fused: &mut [FusedCandidate], scores: &[RerankScore]) {
    let score_map: HashMap<&str, f64> = scores
        .iter()
        .map(|s| (s.doc_id.as_str(), s.score))
        .collect();
    for fc in fused.iter_mut() {
        if let Some(&rs) = score_map.get(fc.doc_id.as_str()) {
            fc.rank_explanation.insert("rerank_score".to_string(), rs);
            // Blend normalized/bounded rerank signal while keeping RRF provenance
            fc.rrf_score = rs + fc.rrf_score * 0.1;
        }
    }
    fused.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}
