use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Command;

use engine_core::traits::{MediaProber, ProbeMetadata};
use engine_core::{EngineError, Result};

#[derive(Debug, Clone)]
pub struct FfmpegMediaProber {
    pub ffprobe_path: PathBuf,
    pub max_duration_sec: u64,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

impl FfmpegMediaProber {
    pub fn new(ffprobe_path: PathBuf, max_duration_sec: u64) -> Self {
        Self {
            ffprobe_path,
            max_duration_sec,
        }
    }

    pub fn version(&self) -> Result<String> {
        let out = Command::new(&self.ffprobe_path)
            .arg("-version")
            .output()
            .map_err(|e| {
                EngineError::MediaTool(format!(
                    "failed to execute ffprobe at {}: {e}",
                    self.ffprobe_path.display()
                ))
            })?;
        if !out.status.success() {
            return Err(EngineError::MediaTool(
                "ffprobe -version failed".to_string(),
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        Ok(text.lines().next().unwrap_or("ffprobe").to_string())
    }
}

impl MediaProber for FfmpegMediaProber {
    fn probe(&self, path: &Path) -> Result<ProbeMetadata> {
        if !path.exists() {
            return Err(EngineError::MediaValidation(format!(
                "media file does not exist: {}",
                path.display()
            )));
        }

        let out = Command::new(&self.ffprobe_path)
            .args([
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "-i",
            ])
            .arg(path)
            .output()
            .map_err(|e| {
                EngineError::MediaTool(format!("failed to run ffprobe on {}: {e}", path.display()))
            })?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(EngineError::MediaValidation(format!(
                "ffprobe rejected media {}: {}",
                path.display(),
                stderr.trim()
            )));
        }

        let parsed: FfprobeOutput = serde_json::from_slice(&out.stdout).map_err(|e| {
            EngineError::MediaValidation(format!("invalid ffprobe JSON output: {e}"))
        })?;

        let mut has_video = false;
        let mut has_audio = false;
        let mut codec_name = None;
        let mut width = None;
        let mut height = None;
        let mut stream_duration_sec: Option<f64> = None;

        for s in &parsed.streams {
            match s.codec_type.as_deref() {
                Some("video") => {
                    has_video = true;
                    if codec_name.is_none() {
                        codec_name = s.codec_name.clone();
                    }
                    if width.is_none() {
                        width = s.width;
                    }
                    if height.is_none() {
                        height = s.height;
                    }
                    if stream_duration_sec.is_none() {
                        stream_duration_sec =
                            s.duration.as_deref().and_then(|d| d.parse::<f64>().ok());
                    }
                }
                Some("audio") => {
                    has_audio = true;
                }
                _ => {}
            }
        }

        if !has_video {
            return Err(EngineError::MediaValidation(format!(
                "media {} contains no video stream",
                path.display()
            )));
        }

        let format_duration_sec = parsed
            .format
            .and_then(|f| f.duration)
            .and_then(|d| d.parse::<f64>().ok());

        let dur_sec = format_duration_sec.or(stream_duration_sec).ok_or_else(|| {
            EngineError::MediaValidation(format!(
                "could not determine duration for {}",
                path.display()
            ))
        })?;

        if !dur_sec.is_finite() || dur_sec <= 0.0 {
            return Err(EngineError::MediaValidation(format!(
                "invalid non-positive duration {dur_sec} for {}",
                path.display()
            )));
        }

        if dur_sec > self.max_duration_sec as f64 {
            return Err(EngineError::MediaValidation(format!(
                "video duration {:.2}s exceeds max_duration_sec {}s",
                dur_sec, self.max_duration_sec
            )));
        }

        let duration_ms = (dur_sec * 1000.0).round() as u64;

        Ok(ProbeMetadata {
            duration_ms,
            has_video,
            has_audio,
            codec_name,
            width,
            height,
        })
    }
}
