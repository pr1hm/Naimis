use std::collections::{HashMap, HashSet};

use engine_core::ContextCitationInput;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ValidatedSource {
    pub citation_id: String,
    pub video_id: String,
    pub source_url: Option<String>,
    pub filename: Option<String>,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub excerpt: String,
    pub modality: String,
    pub certainty: String,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CitationValidationResult {
    pub sanitized_answer: String,
    pub valid_sources: Vec<ValidatedSource>,
    pub invalid_citations_removed: Vec<String>,
}

pub fn extract_bracket_citations(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 2 < bytes.len() && bytes[i + 1] == b'S' {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j < bytes.len() && bytes[j] == b']' {
                let cid = String::from_utf8_lossy(&bytes[i + 1..j]).into_owned();
                if !found.contains(&cid) {
                    found.push(cid);
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    found
}

pub fn validate_citations(
    raw_answer: &str,
    model_cited_ids: &[String],
    packet: &[ContextCitationInput],
) -> CitationValidationResult {
    let allowed: HashMap<&str, &ContextCitationInput> =
        packet.iter().map(|c| (c.citation_id.as_str(), c)).collect();

    let in_text = extract_bracket_citations(raw_answer);
    let mut all_refs = in_text.clone();
    for c in model_cited_ids {
        if !all_refs.contains(c) {
            all_refs.push(c.clone());
        }
    }

    let mut invalid = Vec::new();
    let mut sanitized = raw_answer.to_string();
    let mut used_ids = HashSet::new();
    let mut valid_sources = Vec::new();

    for cid in &all_refs {
        if let Some(ctx) = allowed.get(cid.as_str()) {
            if used_ids.insert(cid.clone()) {
                valid_sources.push(ValidatedSource {
                    citation_id: ctx.citation_id.clone(),
                    video_id: ctx.video_id.clone(),
                    source_url: ctx.source_url.clone(),
                    filename: ctx.filename.clone(),
                    start_ms: ctx.start_ms,
                    end_ms: ctx.end_ms,
                    excerpt: ctx.excerpt.clone(),
                    modality: ctx.modality.clone(),
                    certainty: ctx.certainty.clone(),
                    evidence_ids: ctx.evidence_ids.clone(),
                });
            }
        } else {
            invalid.push(cid.clone());
            sanitized = sanitized.replace(&format!("[{cid}]"), "");
        }
    }

    CitationValidationResult {
        sanitized_answer: sanitized.trim().to_string(),
        valid_sources,
        invalid_citations_removed: invalid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_invalid_citations_and_preserves_valid() {
        let packet = vec![ContextCitationInput {
            citation_id: "S1".to_string(),
            video_id: "vid_1".to_string(),
            source_url: Some("https://www.instagram.com/reel/EX/".to_string()),
            filename: None,
            start_ms: Some(1000),
            end_ms: Some(4000),
            modality: "ocr".to_string(),
            certainty: "observed".to_string(),
            excerpt: "DJI Mic Mini".to_string(),
            evidence_ids: vec!["ev1".to_string()],
        }];

        let res = validate_citations(
            "You saved the DJI Mic Mini [S1] and another item [S99].",
            &["S1".to_string(), "S99".to_string()],
            &packet,
        );
        assert_eq!(res.invalid_citations_removed, vec!["S99"]);
        assert!(!res.sanitized_answer.contains("[S99]"));
        assert!(res.sanitized_answer.contains("[S1]"));
        assert_eq!(res.valid_sources.len(), 1);
        assert_eq!(
            res.valid_sources[0].source_url.as_deref(),
            Some("https://www.instagram.com/reel/EX/")
        );
    }
}
