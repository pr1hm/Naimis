use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use url::Url;

use engine_core::{EngineError, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputKind {
    Url {
        canonical_url: String,
        original_url: String,
        platform: Option<String>,
        source_id: Option<String>,
    },
    LocalPath {
        resolved_path: PathBuf,
        canonical_key: String,
    },
    Malformed {
        reason: String,
    },
}

#[derive(Debug, Clone)]
pub struct InputEntry {
    pub line_number: usize,
    pub raw: String,
    pub canonical_source_id: String,
    pub kind: InputKind,
}

#[derive(Debug, Clone)]
pub struct ParsedInputList {
    pub entries: Vec<InputEntry>,
    pub duplicate_count: usize,
}

const TRACKING_PARAMS: &[&str] = &[
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "igsh",
    "igshid",
    "fbclid",
    "si",
];

pub fn canonicalize_source_url(
    raw: &str,
) -> std::result::Result<(String, Option<String>, Option<String>), String> {
    let mut url = Url::parse(raw).map_err(|e| format!("invalid URL: {e}"))?;
    if url.scheme() != "https" && url.scheme() != "http" {
        return Err(format!("unsupported URL scheme '{}'", url.scheme()));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("credential-bearing URLs are forbidden".to_string());
    }

    let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
    let platform = if host.contains("instagram.com") {
        Some("instagram".to_string())
    } else {
        None
    };

    let source_id = extract_reel_id(&url);

    let pairs: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(k, _)| {
            let kl = k.to_ascii_lowercase();
            !TRACKING_PARAMS.contains(&kl.as_str()) && !kl.starts_with("utm_")
        })
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();

    if pairs.is_empty() {
        url.set_query(None);
    } else {
        let mut qp = url.query_pairs_mut();
        qp.clear();
        for (k, v) in pairs {
            qp.append_pair(&k, &v);
        }
    }
    url.set_fragment(None);

    Ok((url.to_string(), platform, source_id))
}

fn extract_reel_id(url: &Url) -> Option<String> {
    let segments: Vec<&str> = url.path_segments()?.filter(|s| !s.is_empty()).collect();
    if segments.len() >= 2
        && (segments[0] == "reel" || segments[0] == "reels" || segments[0] == "p")
    {
        Some(segments[1].to_string())
    } else {
        None
    }
}

pub fn canonical_source_id(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    format!(
        "src_{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]
    )
}

pub fn parse_input_list(path: &Path) -> Result<ParsedInputList> {
    let bytes = std::fs::read(path).map_err(|e| {
        EngineError::InputParse(format!("failed to read input list {}: {e}", path.display()))
    })?;
    let text = String::from_utf8(bytes).map_err(|e| {
        EngineError::InputParse(format!(
            "input list {} is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    Ok(parse_input_str(&text, base_dir))
}

pub fn parse_input_str(text: &str, base_dir: &Path) -> ParsedInputList {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut duplicate_count = 0usize;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_number = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let (kind, dedup_key) = if trimmed.contains("://") {
            match canonicalize_source_url(trimmed) {
                Ok((canonical_url, platform, source_id)) => {
                    let key = canonical_url.clone();
                    (
                        InputKind::Url {
                            canonical_url,
                            original_url: trimmed.to_string(),
                            platform,
                            source_id,
                        },
                        key,
                    )
                }
                Err(reason) => (
                    InputKind::Malformed { reason },
                    format!("malformed:{line_number}:{trimmed}"),
                ),
            }
        } else if trimmed.starts_with("javascript:")
            || trimmed.starts_with("data:")
            || trimmed.starts_with("file:")
        {
            (
                InputKind::Malformed {
                    reason: "unsafe or disallowed URI scheme".to_string(),
                },
                format!("malformed:{line_number}:{trimmed}"),
            )
        } else {
            let p = Path::new(trimmed);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else {
                base_dir.join(p)
            };
            let normalized = resolved.canonicalize().unwrap_or_else(|_| resolved.clone());
            let key = format!("file:{}", normalized.to_string_lossy());
            (
                InputKind::LocalPath {
                    resolved_path: resolved,
                    canonical_key: key.clone(),
                },
                key,
            )
        };

        if !seen.insert(dedup_key.clone()) {
            duplicate_count += 1;
            continue;
        }

        entries.push(InputEntry {
            line_number,
            raw: trimmed.to_string(),
            canonical_source_id: canonical_source_id(&dedup_key),
            kind,
        });
    }

    ParsedInputList {
        entries,
        duplicate_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bom_crlf_comments_duplicates() {
        let content = "\u{FEFF}# comment\r\n\r\n  https://www.instagram.com/reel/ABC/?utm_source=ig_web_copy_link&igsh=xyz  \r\nhttps://www.instagram.com/reel/ABC/\r\nlocal_clip.mp4\r\n";
        let base = Path::new("/tmp/inputs");
        let parsed = parse_input_str(content, base);
        assert_eq!(parsed.duplicate_count, 1);
        assert_eq!(parsed.entries.len(), 2);
        match &parsed.entries[0].kind {
            InputKind::Url {
                canonical_url,
                platform,
                source_id,
                ..
            } => {
                assert_eq!(canonical_url, "https://www.instagram.com/reel/ABC/");
                assert_eq!(platform.as_deref(), Some("instagram"));
                assert_eq!(source_id.as_deref(), Some("ABC"));
            }
            _ => panic!("expected URL"),
        }
        match &parsed.entries[1].kind {
            InputKind::LocalPath { resolved_path, .. } => {
                assert_eq!(resolved_path, &base.join("local_clip.mp4"));
            }
            _ => panic!("expected LocalPath"),
        }
    }

    #[test]
    fn parses_spaces_unicode_and_duplicate_local_paths() {
        let content = "\n  videos/Creator ｜ Men’s Fashion_ABC.mp4  \nvideos/Creator ｜ Men’s Fashion_ABC.mp4\n/abs/path/with spaces/clip.mov\n";
        let base = Path::new("/dataset");
        let parsed = parse_input_str(content, base);
        assert_eq!(parsed.duplicate_count, 1);
        assert_eq!(parsed.entries.len(), 2);
        match &parsed.entries[0].kind {
            InputKind::LocalPath { resolved_path, .. } => {
                assert_eq!(
                    resolved_path,
                    &base.join("videos/Creator ｜ Men’s Fashion_ABC.mp4")
                );
            }
            _ => panic!("expected LocalPath"),
        }
    }
}
