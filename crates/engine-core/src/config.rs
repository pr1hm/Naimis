use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::error::{EngineError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    #[default]
    Local,
    Smoke,
    Hosted,
}

impl std::str::FromStr for Profile {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" => Ok(Self::Local),
            "smoke" => Ok(Self::Smoke),
            "hosted" => Ok(Self::Hosted),
            other => Err(EngineError::Config(format!("unknown profile: {other}"))),
        }
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local => write!(f, "local"),
            Self::Smoke => write!(f, "smoke"),
            Self::Hosted => write!(f, "hosted"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DeviceMode {
    #[default]
    Auto,
    Cuda,
    Cpu,
}

impl std::str::FromStr for DeviceMode {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            other => Err(EngineError::Config(format!("unknown device mode: {other}"))),
        }
    }
}

impl std::fmt::Display for DeviceMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cuda => write!(f, "cuda"),
            Self::Cpu => write!(f, "cpu"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum InstagramProviderMode {
    #[default]
    Disabled,
    AuthorizedExtractor,
}

impl std::str::FromStr for InstagramProviderMode {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "disabled" => Ok(Self::Disabled),
            "authorized-extractor" | "authorized_extractor" => Ok(Self::AuthorizedExtractor),
            other => Err(EngineError::Config(format!(
                "unknown instagram provider mode: {other}"
            ))),
        }
    }
}

impl std::fmt::Display for InstagramProviderMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => write!(f, "disabled"),
            Self::AuthorizedExtractor => write!(f, "authorized-extractor"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub profile: Profile,
    pub device: DeviceMode,
    pub tenant_id: String,
    pub max_bytes: u64,
    pub max_duration_sec: u64,
    pub allowed_hosts: Vec<String>,
    pub connect_timeout_sec: u64,
    pub read_timeout_sec: u64,
    pub max_redirects: usize,
    pub max_retries: u32,
    pub worker_timeout_sec: u64,
    pub rrf_k: f64,
    pub entity_boost: f64,
    pub exact_id_boost: f64,
    pub model_registry_path: PathBuf,
    pub model_cache_dir: Option<PathBuf>,
    pub python_executable: Option<PathBuf>,
    pub ffmpeg_path: PathBuf,
    pub ffprobe_path: PathBuf,
    pub hosted_endpoint: Option<String>,
    pub hosted_model: Option<String>,
    pub instagram_provider: InstagramProviderMode,
    pub authorization_file: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            profile: Profile::Local,
            device: DeviceMode::Auto,
            tenant_id: "local-test".to_string(),
            max_bytes: 150 * 1024 * 1024,
            max_duration_sec: 180,
            allowed_hosts: vec![
                "cdninstagram.com".to_string(),
                "fbcdn.net".to_string(),
                "authorized-media.example".to_string(),
            ],
            connect_timeout_sec: 10,
            read_timeout_sec: 60,
            max_redirects: 3,
            max_retries: 2,
            worker_timeout_sec: 300,
            rrf_k: 60.0,
            entity_boost: 0.25,
            exact_id_boost: 0.50,
            model_registry_path: PathBuf::from("configs/model-registry.toml"),
            model_cache_dir: None,
            python_executable: None,
            ffmpeg_path: PathBuf::from("ffmpeg"),
            ffprobe_path: PathBuf::from("ffprobe"),
            hosted_endpoint: None,
            hosted_model: None,
            instagram_provider: InstagramProviderMode::Disabled,
            authorization_file: None,
        }
    }
}

impl EngineConfig {
    pub fn load(config_path: Option<&Path>) -> Result<Self> {
        let mut cfg = Self::default();
        let default_toml = Path::new("configs/default.toml");
        if let Some(path) = config_path {
            let text = std::fs::read_to_string(path).map_err(|e| {
                EngineError::Config(format!("failed to read config {}: {e}", path.display()))
            })?;
            let parsed: Self = toml::from_str(&text).map_err(|e| {
                EngineError::Config(format!("invalid TOML {}: {e}", path.display()))
            })?;
            cfg = parsed;
        } else if default_toml.exists() {
            let text = std::fs::read_to_string(default_toml)
                .map_err(|e| EngineError::Config(format!("failed to read default config: {e}")))?;
            cfg = toml::from_str(&text)
                .map_err(|e| EngineError::Config(format!("invalid default.toml: {e}")))?;
        }
        cfg.apply_env()?;
        Ok(cfg)
    }

    pub fn apply_env(&mut self) -> Result<()> {
        if let Ok(v) = std::env::var("REEL_ENGINE_PROFILE") {
            self.profile = v.parse()?;
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_DEVICE") {
            self.device = v.parse()?;
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_TENANT_ID") {
            if !v.trim().is_empty() {
                self.tenant_id = v;
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_MAX_BYTES") {
            self.max_bytes = v
                .parse()
                .map_err(|_| EngineError::Config(format!("invalid REEL_ENGINE_MAX_BYTES: {v}")))?;
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_MAX_DURATION_SEC") {
            self.max_duration_sec = v.parse().map_err(|_| {
                EngineError::Config(format!("invalid REEL_ENGINE_MAX_DURATION_SEC: {v}"))
            })?;
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_PYTHON") {
            if !v.trim().is_empty() {
                self.python_executable = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_FFMPEG") {
            if !v.trim().is_empty() {
                self.ffmpeg_path = PathBuf::from(v);
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_FFPROBE") {
            if !v.trim().is_empty() {
                self.ffprobe_path = PathBuf::from(v);
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_MODEL_CACHE") {
            if !v.trim().is_empty() {
                self.model_cache_dir = Some(PathBuf::from(v));
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_HOSTED_ENDPOINT") {
            if !v.trim().is_empty() {
                self.hosted_endpoint = Some(v);
            }
        }
        if let Ok(v) = std::env::var("REEL_ENGINE_HOSTED_MODEL") {
            if !v.trim().is_empty() {
                self.hosted_model = Some(v);
            }
        }
        Ok(())
    }

    pub fn recipe_fingerprint(&self) -> String {
        format!("v1:{}:{}", self.profile, self.device)
    }
}
