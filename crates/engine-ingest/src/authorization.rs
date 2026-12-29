use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

use engine_core::{EngineError, Result};

use crate::input::canonicalize_source_url;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawAuthorizationRow {
    pub source_url: String,
    pub permission: String,
    pub basis: String,
    #[serde(default)]
    pub granted_by: Option<String>,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AuthorizationRecord {
    pub canonical_source_url: String,
    pub basis: String,
    pub granted_by: Option<String>,
    pub expires_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default)]
pub struct AuthorizationRegistry {
    records: HashMap<String, AuthorizationRecord>,
}

impl AuthorizationRegistry {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            EngineError::Config(format!(
                "failed to read authorization file {}: {e}",
                path.display()
            ))
        })?;
        Self::parse_str(&text)
    }

    pub fn parse_str(text: &str) -> Result<Self> {
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        let mut records = HashMap::new();

        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let row: RawAuthorizationRow = serde_json::from_str(trimmed).map_err(|e| {
                EngineError::Config(format!("authorization line {line_no}: invalid JSON: {e}"))
            })?;

            let (canonical_source_url, _, _) = canonicalize_source_url(&row.source_url)
                .map_err(|e| EngineError::Config(format!("authorization line {line_no}: {e}")))?;

            if row.basis.trim().is_empty() {
                return Err(EngineError::Config(format!(
                    "authorization line {line_no}: non-empty documented 'basis' is required"
                )));
            }

            let expires_at = if let Some(exp) = &row.expires_at {
                let dt = DateTime::parse_from_rfc3339(exp)
                    .map_err(|e| {
                        EngineError::Config(format!(
                            "authorization line {line_no}: invalid RFC3339 expires_at '{exp}': {e}"
                        ))
                    })?
                    .with_timezone(&Utc);
                Some(dt)
            } else {
                None
            };

            if records.contains_key(&canonical_source_url) {
                return Err(EngineError::Config(format!(
                    "authorization line {line_no}: duplicate source_url '{canonical_source_url}'"
                )));
            }

            if row.permission.trim().eq_ignore_ascii_case("authorized") {
                records.insert(
                    canonical_source_url.clone(),
                    AuthorizationRecord {
                        canonical_source_url,
                        basis: row.basis.trim().to_string(),
                        granted_by: row.granted_by,
                        expires_at,
                    },
                );
            }
        }

        Ok(Self { records })
    }

    pub fn verify(
        &self,
        canonical_source_url: &str,
    ) -> std::result::Result<&AuthorizationRecord, String> {
        let Some(rec) = self.records.get(canonical_source_url) else {
            return Err(format!(
                "source '{canonical_source_url}' is not listed as authorized in authorization file"
            ));
        };
        if let Some(exp) = rec.expires_at {
            if Utc::now() > exp {
                return Err(format!(
                    "authorization for '{canonical_source_url}' expired at {exp}"
                ));
            }
        }
        Ok(rec)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_authorization_basis_and_expiry() {
        let ok = r#"{"source_url":"https://www.instagram.com/reel/EX/?igsh=1","permission":"authorized","basis":"creator_written_consent","granted_by":"creator"}"#;
        let reg = AuthorizationRegistry::parse_str(ok).unwrap();
        assert!(reg.verify("https://www.instagram.com/reel/EX/").is_ok());
        assert!(reg.verify("https://www.instagram.com/reel/OTHER/").is_err());

        let empty_basis = r#"{"source_url":"https://www.instagram.com/reel/EX/","permission":"authorized","basis":"   "}"#;
        assert!(AuthorizationRegistry::parse_str(empty_basis).is_err());
    }
}
