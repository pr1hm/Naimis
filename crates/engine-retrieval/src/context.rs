use rusqlite::Connection;
use std::collections::HashSet;

use engine_core::{ContextCitationInput, Result};

use crate::candidates::fetch_interval_observations;
use crate::fusion::FusedCandidate;

pub fn build_context_packet(
    conn: &Connection,
    fused: &[FusedCandidate],
    max_chunks: usize,
    max_chars_budget: usize,
) -> Result<Vec<ContextCitationInput>> {
    let mut packet = Vec::new();
    let mut seen_excerpts = HashSet::new();
    let mut total_chars = 0usize;

    for fc in fused {
        if packet.len() >= max_chunks {
            break;
        }

        let mut excerpt = fc.snippet.clone();
        let mut ev_ids = fc.evidence_ids.clone();
        let mut certainty = fc.certainty.clone();

        // If visual hit has no text observation yet, fetch interval observations from stored evidence
        if (excerpt.starts_with("visual_frame:") || ev_ids.is_empty()) && fc.start_ms.is_some() {
            let (obs_text, obs_evs) =
                fetch_interval_observations(conn, &fc.video_id, fc.start_ms, fc.end_ms)?;
            if !obs_text.is_empty() {
                excerpt = format!("{excerpt} — {obs_text}");
                for eid in obs_evs {
                    if !ev_ids.contains(&eid) {
                        ev_ids.push(eid);
                    }
                }
            } else {
                certainty = "inferred".to_string();
            }
        }

        let dedup_key = format!(
            "{}:{}:{}",
            fc.video_id,
            fc.start_ms.unwrap_or(0),
            excerpt.chars().take(80).collect::<String>()
        );
        if !seen_excerpts.insert(dedup_key) {
            continue;
        }

        if total_chars + excerpt.len() > max_chars_budget && !packet.is_empty() {
            break;
        }
        total_chars += excerpt.len();

        let cid = format!("S{}", packet.len() + 1);
        packet.push(ContextCitationInput {
            citation_id: cid,
            video_id: fc.video_id.clone(),
            source_url: fc.source_url.clone(),
            filename: fc.title.clone(),
            start_ms: fc.start_ms,
            end_ms: fc.end_ms,
            modality: fc.modality.clone(),
            certainty,
            excerpt,
            evidence_ids: ev_ids,
        });
    }

    Ok(packet)
}
