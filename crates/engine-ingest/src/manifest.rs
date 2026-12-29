use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine_core::{EngineError, Result};

use crate::input::canonicalize_source_url;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawManifestRow {
    pub source_url: String,
    #[serde(default)]
    pub local_path: Option<String>,
    #[serde(default)]
    pub media_url: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
}

#[derive(Debug, Clone)]
pub enum ManifestTarget {
    LocalPath(PathBuf),
    MediaUrl(String),
}

#[derive(Debug, Clone)]
pub struct ManifestEntry {
    pub canonical_source_url: String,
    pub target: ManifestTarget,
    pub source_id: Option<String>,
    pub title: Option<String>,
}

/// Typed future adapter model for official messaging webhook attachments.
/// Not wired to any live Meta webhook endpoint in this batch CLI milestone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagingAttachment {
    pub attachment_url: String,
    pub sender_scoped_id: String,
    pub message_id: String,
    pub video_id: String,
    #[serde(default)]
    pub title: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SourceManifest {
    entries: HashMap<String, ManifestEntry>,
}

impl SourceManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            EngineError::Manifest(format!("failed to read manifest {}: {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        Self::parse_str(&text, base_dir)
    }

    pub fn parse_str(text: &str, base_dir: &Path) -> Result<Self> {
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        let mut entries = HashMap::new();

        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let row: RawManifestRow = serde_json::from_str(trimmed).map_err(|e| {
                EngineError::Manifest(format!("manifest line {line_no}: invalid JSON: {e}"))
            })?;

            let (canonical_source_url, _, _) = canonicalize_source_url(&row.source_url)
                .map_err(|e| EngineError::Manifest(format!("manifest line {line_no}: {e}")))?;

            let target = match (row.local_path, row.media_url) {
                (Some(lp), None) => {
                    let p = Path::new(&lp);
                    let resolved = if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        base_dir.join(p)
                    };
                    ManifestTarget::LocalPath(resolved)
                }
                (None, Some(mu)) => ManifestTarget::MediaUrl(mu),
                (Some(_), Some(_)) => {
                    return Err(EngineError::Manifest(format!(
                        "manifest line {line_no}: specify only one of local_path or media_url"
                    )));
                }
                (None, None) => {
                    return Err(EngineError::Manifest(format!(
                        "manifest line {line_no}: must specify either local_path or media_url"
                    )));
                }
            };

            if entries.contains_key(&canonical_source_url) {
                return Err(EngineError::Manifest(format!(
                    "manifest line {line_no}: duplicate source_url '{canonical_source_url}'"
                )));
            }

            entries.insert(
                canonical_source_url.clone(),
                ManifestEntry {
                    canonical_source_url,
                    target,
                    source_id: row.source_id,
                    title: row.title,
                },
            );
        }

        Ok(Self { entries })
    }

    pub fn get(&self, canonical_source_url: &str) -> Option<&ManifestEntry> {
        self.entries.get(canonical_source_url)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_rejects_both_targets_and_duplicates() {
        let bad_both = r#"{"source_url":"https://www.instagram.com/reel/EX/","local_path":"a.mp4","media_url":"https://authorized-media.example/a.mp4"}"#;
        assert!(SourceManifest::parse_str(bad_both, Path::new(".")).is_err());

        let dup = "{\"source_url\":\"https://www.instagram.com/reel/EX/\",\"local_path\":\"a.mp4\"}\n{\"source_url\":\"https://www.instagram.com/reel/EX/?igsh=123\",\"local_path\":\"b.mp4\"}";
        assert!(SourceManifest::parse_str(dup, Path::new(".")).is_err());
    }

    #[test]
    fn manifest_resolves_relative_path() {
        let ok = r#"{"source_url":"https://www.instagram.com/reel/EX/","local_path":"media/example.mp4","source_id":"ex","title":null}"#;
        let m = SourceManifest::parse_str(ok, Path::new("/data/dir")).unwrap();
        let entry = m.get("https://www.instagram.com/reel/EX/").unwrap();
        match &entry.target {
            ManifestTarget::LocalPath(p) => {
                assert_eq!(p, &PathBuf::from("/data/dir/media/example.mp4"))
            }
            _ => panic!("expected LocalPath"),
        }
    }
}
