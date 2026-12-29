use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use engine_core::{EngineConfig, EngineError, Result};

use crate::url_safety::{resolve_and_validate_host, validate_https_url};

pub struct TempMediaGuard {
    path: PathBuf,
    owned: bool,
}

impl TempMediaGuard {
    pub fn new_owned(path: PathBuf) -> Self {
        Self { path, owned: true }
    }

    pub fn borrowed(path: PathBuf) -> Self {
        Self { path, owned: false }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMediaGuard {
    fn drop(&mut self) {
        if self.owned && self.path.exists() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub struct FetchedMedia {
    pub guard: TempMediaGuard,
    pub sha256_hex: String,
    pub size_bytes: u64,
    pub content_type: Option<String>,
}

pub fn is_git_lfs_pointer(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let mut buf = [0u8; 64];
    let n = file.read(&mut buf)?;
    let head = String::from_utf8_lossy(&buf[..n]);
    Ok(head
        .trim_start_matches('\u{FEFF}')
        .starts_with("version https://git-lfs.github.com/spec/v1"))
}

pub fn hash_file_sha256(path: &Path, max_bytes: u64) -> Result<(String, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > max_bytes {
            return Err(EngineError::MediaValidation(format!(
                "local media exceeds max_bytes limit ({total} > {max_bytes})"
            )));
        }
        hasher.update(&buf[..n]);
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

#[derive(Clone)]
struct PinnedResolver {
    expected_host: String,
    pinned_addrs: Vec<SocketAddr>,
}

impl ureq::Resolver for PinnedResolver {
    fn resolve(&self, netloc: &str) -> std::io::Result<Vec<SocketAddr>> {
        let host = netloc.split(':').next().unwrap_or(netloc);
        if host.eq_ignore_ascii_case(&self.expected_host) {
            Ok(self.pinned_addrs.clone())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "unexpected host resolution",
            ))
        }
    }
}

pub fn fetch_https_media(
    media_url: &str,
    dest_dir: &Path,
    cfg: &EngineConfig,
) -> Result<(FetchedMedia, u32)> {
    std::fs::create_dir_all(dest_dir)?;
    let mut current_url = validate_https_url(media_url, &cfg.allowed_hosts)?;
    let mut redirects = 0usize;
    let mut retries = 0u32;

    loop {
        let host = current_url
            .host_str()
            .ok_or_else(|| EngineError::UnsafeUrl("missing host".to_string()))?
            .to_string();
        let pinned_addrs = resolve_and_validate_host(&current_url)?;

        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(Duration::from_secs(cfg.connect_timeout_sec))
            .timeout_read(Duration::from_secs(cfg.read_timeout_sec))
            .resolver(PinnedResolver {
                expected_host: host.clone(),
                pinned_addrs,
            })
            .build();

        let resp = match agent.get(current_url.as_str()).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                if (300..400).contains(&code) {
                    if redirects >= cfg.max_redirects {
                        return Err(EngineError::Fetch(format!(
                            "exceeded max_redirects ({})",
                            cfg.max_redirects
                        )));
                    }
                    let loc = r.header("Location").ok_or_else(|| {
                        EngineError::Fetch(format!("redirect {code} missing Location header"))
                    })?;
                    let next = current_url.join(loc).map_err(|e| {
                        EngineError::UnsafeUrl(format!("invalid redirect URL: {e}"))
                    })?;
                    current_url = validate_https_url(next.as_str(), &cfg.allowed_hosts)?;
                    redirects += 1;
                    continue;
                }
                if code == 401 || code == 403 {
                    return Err(EngineError::Fetch(format!(
                        "access denied (HTTP {code}) from host '{host}'"
                    )));
                }
                if (code == 429 || (500..600).contains(&code)) && retries < cfg.max_retries {
                    let wait_secs = r
                        .header("Retry-After")
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(1 << retries)
                        .min(15);
                    retries += 1;
                    std::thread::sleep(Duration::from_secs(wait_secs));
                    continue;
                }
                return Err(EngineError::Fetch(format!(
                    "HTTP {code} from host '{host}'"
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                if retries < cfg.max_retries {
                    retries += 1;
                    std::thread::sleep(Duration::from_secs(1 << (retries - 1)));
                    continue;
                }
                return Err(EngineError::Fetch(format!(
                    "network transport error from host '{host}': {t}"
                )));
            }
        };

        let content_type = resp.header("Content-Type").map(|s| s.to_string());
        if let Some(ct) = &content_type {
            let ct_low = ct.to_ascii_lowercase();
            if !(ct_low.starts_with("video/") || ct_low.starts_with("application/octet-stream")) {
                return Err(EngineError::MediaValidation(format!(
                    "unexpected Content-Type '{ct}'"
                )));
            }
        }

        if let Some(len_str) = resp.header("Content-Length") {
            if let Ok(len) = len_str.parse::<u64>() {
                if len > cfg.max_bytes {
                    return Err(EngineError::MediaValidation(format!(
                        "Content-Length {len} exceeds max_bytes {}",
                        cfg.max_bytes
                    )));
                }
            }
        }

        let tmp_path = dest_dir.join(format!("media_{}.bin", uuid::Uuid::new_v4()));
        let guard = TempMediaGuard::new_owned(tmp_path.clone());
        let mut out = std::fs::File::create(&tmp_path)?;
        let mut reader = resp.into_reader();
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total = 0u64;

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| EngineError::Fetch(format!("stream read error from '{host}': {e}")))?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > cfg.max_bytes {
                return Err(EngineError::MediaValidation(format!(
                    "downloaded media exceeds max_bytes ({total} > {})",
                    cfg.max_bytes
                )));
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        out.flush()?;

        let sha256_hex = format!("{:x}", hasher.finalize());
        return Ok((
            FetchedMedia {
                guard,
                sha256_hex,
                size_bytes: total,
                content_type,
            },
            retries,
        ));
    }
}

pub fn cleanup_abandoned_scratch(scratch_root: &Path) {
    if !scratch_root.exists() {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(scratch_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let _ = std::fs::remove_dir_all(&p);
            } else {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn detects_git_lfs_pointer_files() {
        let dir = tempfile::tempdir().unwrap();
        let lfs_path = dir.path().join("pointer.mp4");
        let mut f = std::fs::File::create(&lfs_path).unwrap();
        writeln!(f, "version https://git-lfs.github.com/spec/v1").unwrap();
        writeln!(f, "oid sha256:1234567890abcdef").unwrap();
        writeln!(f, "size 102400").unwrap();
        assert!(is_git_lfs_pointer(&lfs_path).unwrap());

        let real_path = dir.path().join("real.mp4");
        std::fs::write(&real_path, b"\x00\x00\x00\x18ftypmp42").unwrap();
        assert!(!is_git_lfs_pointer(&real_path).unwrap());
    }
}
