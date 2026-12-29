use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

use engine_core::{EngineConfig, EngineError, QueryEmbeddingsResult, Result};
use engine_ingest::canonicalize_source_url;
use engine_store::SqliteStore;

use crate::hybrid_search;

#[derive(Debug, Clone, Deserialize)]
pub struct EvaluationRow {
    pub query_id: String,
    pub query: String,
    #[serde(default)]
    pub relevant_source_urls: Vec<String>,
    #[serde(default)]
    pub expected_entities: Vec<String>,
    #[serde(default)]
    pub expected_time_ranges_ms: Vec<[u64; 2]>,
    #[serde(default = "default_category")]
    pub category: String,
}

fn default_category() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct EvaluationReport {
    pub total_queries: usize,
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub mrr: f64,
    pub entity_match_rate: f64,
    pub timestamp_overlap_rate: f64,
    pub by_category: HashMap<String, CategoryMetrics>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryMetrics {
    pub count: usize,
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub mrr: f64,
}

pub fn load_evaluation_file(path: &Path) -> Result<Vec<EvaluationRow>> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        EngineError::InputParse(format!(
            "failed to read evaluation file {}: {e}",
            path.display()
        ))
    })?;
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let row: EvaluationRow = serde_json::from_str(trimmed).map_err(|e| {
            EngineError::InputParse(format!("evaluation line {}: invalid JSON: {e}", idx + 1))
        })?;
        rows.push(row);
    }
    Ok(rows)
}

pub fn run_evaluation<F>(
    store: &SqliteStore,
    cfg: &EngineConfig,
    rows: &[EvaluationRow],
    tenant_id: &str,
    mut embed_fn: F,
) -> Result<EvaluationReport>
where
    F: FnMut(&str) -> Option<QueryEmbeddingsResult>,
{
    let total = rows.len();
    if total == 0 {
        return Ok(EvaluationReport {
            total_queries: 0,
            recall_at_1: 0.0,
            recall_at_5: 0.0,
            recall_at_10: 0.0,
            mrr: 0.0,
            entity_match_rate: 0.0,
            timestamp_overlap_rate: 0.0,
            by_category: HashMap::new(),
        });
    }

    let mut r1 = 0usize;
    let mut r5 = 0usize;
    let mut r10 = 0usize;
    let mut mrr_sum = 0.0f64;
    let mut ent_hits = 0usize;
    let mut ent_total = 0usize;
    let mut ts_hits = 0usize;
    let mut ts_total = 0usize;

    let mut cat_acc: HashMap<String, (usize, usize, usize, f64)> = HashMap::new();
    let tolerance_ms = 2000u64;

    for row in rows {
        let qe = embed_fn(&row.query);
        let resp = hybrid_search(store, cfg, &row.query, tenant_id, 10, qe.as_ref())?;

        let rel_set: HashSet<String> = row
            .relevant_source_urls
            .iter()
            .map(|u| {
                canonicalize_source_url(u)
                    .map(|(c, _, _)| c)
                    .unwrap_or_else(|_| u.clone())
            })
            .collect();

        let mut first_rel_rank: Option<usize> = None;
        for (idx, hit) in resp.hits.iter().enumerate() {
            let hit_url = hit
                .source_url
                .as_deref()
                .and_then(|u| canonicalize_source_url(u).ok().map(|(c, _, _)| c))
                .unwrap_or_default();
            if rel_set.contains(&hit_url) || rel_set.contains(&hit.video_id) {
                first_rel_rank = Some(idx + 1);
                break;
            }
        }

        let hit1 = first_rel_rank.is_some_and(|r| r <= 1);
        let hit5 = first_rel_rank.is_some_and(|r| r <= 5);
        let hit10 = first_rel_rank.is_some_and(|r| r <= 10);
        let rr = first_rel_rank.map(|r| 1.0 / r as f64).unwrap_or(0.0);

        if hit1 {
            r1 += 1;
        }
        if hit5 {
            r5 += 1;
        }
        if hit10 {
            r10 += 1;
        }
        mrr_sum += rr;

        let ce = cat_acc
            .entry(row.category.clone())
            .or_insert((0, 0, 0, 0.0));
        ce.0 += 1;
        if hit1 {
            ce.1 += 1;
        }
        if hit5 {
            ce.2 += 1;
        }
        ce.3 += rr;

        if !row.expected_entities.is_empty() {
            ent_total += 1;
            let all_hit_entities: HashSet<String> = resp
                .hits
                .iter()
                .flat_map(|h| h.matched_entities.iter().map(|e| e.to_ascii_lowercase()))
                .collect();
            let found = row
                .expected_entities
                .iter()
                .any(|exp| all_hit_entities.contains(&exp.to_ascii_lowercase()));
            if found {
                ent_hits += 1;
            }
        }

        if !row.expected_time_ranges_ms.is_empty() {
            ts_total += 1;
            let overlaps = resp.hits.iter().any(|h| {
                if let (Some(hs), Some(he)) = (h.start_ms, h.end_ms) {
                    row.expected_time_ranges_ms.iter().any(|[es, ee]| {
                        hs <= ee.saturating_add(tolerance_ms)
                            && he.saturating_add(tolerance_ms) >= *es
                    })
                } else {
                    false
                }
            });
            if overlaps {
                ts_hits += 1;
            }
        }
    }

    let by_category = cat_acc
        .into_iter()
        .map(|(cat, (cnt, c1, c5, cmrr))| {
            (
                cat,
                CategoryMetrics {
                    count: cnt,
                    recall_at_1: c1 as f64 / cnt as f64,
                    recall_at_5: c5 as f64 / cnt as f64,
                    mrr: cmrr / cnt as f64,
                },
            )
        })
        .collect();

    Ok(EvaluationReport {
        total_queries: total,
        recall_at_1: r1 as f64 / total as f64,
        recall_at_5: r5 as f64 / total as f64,
        recall_at_10: r10 as f64 / total as f64,
        mrr: mrr_sum / total as f64,
        entity_match_rate: if ent_total > 0 {
            ent_hits as f64 / ent_total as f64
        } else {
            0.0
        },
        timestamp_overlap_rate: if ts_total > 0 {
            ts_hits as f64 / ts_total as f64
        } else {
            0.0
        },
        by_category,
    })
}
