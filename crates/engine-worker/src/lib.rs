use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use engine_core::traits::WorkerClient;
use engine_core::{
    AcquiredMediaResult, ChatTurn, ContextCitationInput, EngineConfig, EngineError,
    GeneratedAnswerResult, QueryEmbeddingsResult, RerankCandidate, RerankScore, Result,
    VideoRecord, WorkerOp, WorkerRequest, WorkerResponse, WORKER_PROTOCOL_VERSION,
};

const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
const MAX_STDERR_LINES: usize = 200;

pub struct SubprocessWorker {
    python_exe: PathBuf,
    python_dir: PathBuf,
    cfg: EngineConfig,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    rx: Option<mpsc::Receiver<std::result::Result<String, String>>>,
    stderr_buf: Arc<Mutex<VecDeque<String>>>,
    _stdout_thread: Option<JoinHandle<()>>,
    _stderr_thread: Option<JoinHandle<()>>,
    initialized: bool,
}

impl SubprocessWorker {
    pub fn spawn(python_exe: PathBuf, python_dir: PathBuf, cfg: EngineConfig) -> Result<Self> {
        let mut w = Self {
            python_exe,
            python_dir,
            cfg,
            child: None,
            stdin: None,
            rx: None,
            stderr_buf: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES))),
            _stdout_thread: None,
            _stderr_thread: None,
            initialized: false,
        };
        w.start_process()?;
        Ok(w)
    }

    fn start_process(&mut self) -> Result<()> {
        self.kill_process();
        if let Ok(mut buf) = self.stderr_buf.lock() {
            buf.clear();
        }

        let mut cmd = Command::new(&self.python_exe);
        cmd.arg("-u")
            .arg("-m")
            .arg("reel_worker")
            .env("PYTHONPATH", &self.python_dir)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            EngineError::WorkerExecution(format!(
                "failed to spawn Python worker {}: {e}",
                self.python_exe.display()
            ))
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| EngineError::WorkerExecution("missing worker stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| EngineError::WorkerExecution("missing worker stdout".to_string()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| EngineError::WorkerExecution("missing worker stderr".to_string()))?;

        let (tx, rx) = mpsc::channel();
        let stdout_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Err("worker stdout EOF".to_string()));
                        break;
                    }
                    Ok(n) => {
                        if n > MAX_RESPONSE_BYTES {
                            let _ = tx.send(Err("worker response exceeded max size".to_string()));
                            break;
                        }
                        let trimmed = line.trim_end_matches(&['\r', '\n'][..]).to_string();
                        if !trimmed.is_empty() && tx.send(Ok(trimmed)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("worker stdout read error: {e}")));
                        break;
                    }
                }
            }
        });

        let stderr_buf = Arc::clone(&self.stderr_buf);
        let stderr_thread = thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(std::result::Result::ok) {
                if let Ok(mut buf) = stderr_buf.lock() {
                    if buf.len() >= MAX_STDERR_LINES {
                        buf.pop_front();
                    }
                    buf.push_back(line);
                }
            }
        });

        self.child = Some(child);
        self.stdin = Some(stdin);
        self.rx = Some(rx);
        self._stdout_thread = Some(stdout_thread);
        self._stderr_thread = Some(stderr_thread);
        self.initialized = false;
        Ok(())
    }

    pub fn recent_stderr(&self) -> String {
        self.stderr_buf
            .lock()
            .map(|b| b.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default()
    }

    pub fn ensure_initialized(&mut self) -> Result<Option<serde_json::Value>> {
        if self.initialized {
            return Ok(None);
        }
        let op = WorkerOp::Init {
            profile: self.cfg.profile.to_string(),
            device: self.cfg.device.to_string(),
            model_registry_path: self.cfg.model_registry_path.to_string_lossy().into_owned(),
            model_cache_dir: self
                .cfg
                .model_cache_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            hosted_endpoint: self.cfg.hosted_endpoint.clone(),
            hosted_model: self.cfg.hosted_model.clone(),
        };
        let resp = self.send_raw(op, false)?;
        self.initialized = true;
        Ok(resp.capabilities)
    }

    fn send_raw(&mut self, op: WorkerOp, allow_restart: bool) -> Result<WorkerResponse> {
        let req_id = uuid::Uuid::new_v4().to_string();
        let req = WorkerRequest {
            protocol_version: WORKER_PROTOCOL_VERSION,
            request_id: req_id.clone(),
            op: op.clone(),
        };
        let payload = serde_json::to_string(&req)
            .map_err(|e| EngineError::WorkerProtocol(format!("serialize request: {e}")))?;

        let write_res = if let Some(stdin) = self.stdin.as_mut() {
            writeln!(stdin, "{payload}").and_then(|_| stdin.flush())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "worker stdin closed",
            ))
        };

        if let Err(e) = write_res {
            if allow_restart {
                tracing::warn!("worker write failed ({e}), restarting worker once");
                self.start_process()?;
                self.ensure_initialized()?;
                return self.send_raw(op, false);
            }
            return Err(EngineError::WorkerExecution(format!(
                "failed to write to worker: {e}\nstderr:\n{}",
                self.recent_stderr()
            )));
        }

        let timeout = Duration::from_secs(self.cfg.worker_timeout_sec);
        let rx = self
            .rx
            .as_ref()
            .ok_or_else(|| EngineError::WorkerExecution("missing worker receiver".to_string()))?;

        let line = match rx.recv_timeout(timeout) {
            Ok(Ok(l)) => l,
            Ok(Err(err_msg)) => {
                if allow_restart {
                    tracing::warn!("worker crashed ({err_msg}), restarting worker once");
                    self.start_process()?;
                    self.ensure_initialized()?;
                    return self.send_raw(op, false);
                }
                return Err(EngineError::WorkerExecution(format!(
                    "{err_msg}\nstderr:\n{}",
                    self.recent_stderr()
                )));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.kill_process();
                return Err(EngineError::WorkerExecution(format!(
                    "worker timed out after {}s\nstderr:\n{}",
                    self.cfg.worker_timeout_sec,
                    self.recent_stderr()
                )));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(EngineError::WorkerExecution(format!(
                    "worker channel disconnected\nstderr:\n{}",
                    self.recent_stderr()
                )));
            }
        };

        let resp: WorkerResponse = serde_json::from_str(&line).map_err(|e| {
            EngineError::WorkerProtocol(format!(
                "invalid JSON from worker: {e}\nline: {line}\nstderr:\n{}",
                self.recent_stderr()
            ))
        })?;

        if resp.protocol_version != WORKER_PROTOCOL_VERSION {
            return Err(EngineError::WorkerProtocol(format!(
                "protocol version mismatch: got {}, expected {WORKER_PROTOCOL_VERSION}",
                resp.protocol_version
            )));
        }
        if resp.request_id != req_id {
            return Err(EngineError::WorkerProtocol(format!(
                "request_id mismatch: got {}, expected {req_id}",
                resp.request_id
            )));
        }
        if !resp.ok {
            let code = resp
                .error_code
                .unwrap_or_else(|| "worker_error".to_string());
            let msg = resp
                .error_message
                .unwrap_or_else(|| "unknown worker error".to_string());
            return Err(EngineError::WorkerExecution(format!("[{code}] {msg}")));
        }

        Ok(resp)
    }

    fn kill_process(&mut self) {
        self.stdin = None;
        self.rx = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for SubprocessWorker {
    fn drop(&mut self) {
        if self.stdin.is_some() {
            let _ = self.send_raw(WorkerOp::Shutdown, false);
        }
        self.kill_process();
    }
}

impl WorkerClient for SubprocessWorker {
    fn ping(&mut self) -> Result<()> {
        self.send_raw(WorkerOp::Ping, true)?;
        Ok(())
    }

    fn acquire_media(
        &mut self,
        source_url: &str,
        scratch_dir: &Path,
        provider: &str,
        max_bytes: u64,
        max_duration_sec: u64,
        authorization_basis: &str,
    ) -> Result<AcquiredMediaResult> {
        let op = WorkerOp::AcquireMedia {
            source_url: source_url.to_string(),
            scratch_dir: scratch_dir.to_string_lossy().into_owned(),
            provider: provider.to_string(),
            max_bytes,
            max_duration_sec,
            authorization_basis: authorization_basis.to_string(),
        };
        let resp = self.send_raw(op, true)?;
        resp.acquired_media.ok_or_else(|| {
            EngineError::WorkerProtocol("acquire_media response missing acquired_media".to_string())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze(
        &mut self,
        video_id: &str,
        media_path: &Path,
        scratch_dir: &Path,
        duration_ms: u64,
        source_url: Option<&str>,
        platform: Option<&str>,
        source_id: Option<&str>,
        title: Option<&str>,
        content_hash: Option<&str>,
        has_audio: bool,
    ) -> Result<VideoRecord> {
        self.ensure_initialized()?;
        let op = WorkerOp::Analyze {
            video_id: video_id.to_string(),
            media_path: media_path.to_string_lossy().into_owned(),
            scratch_dir: scratch_dir.to_string_lossy().into_owned(),
            duration_ms,
            source_url: source_url.map(|s| s.to_string()),
            platform: platform.map(|s| s.to_string()),
            source_id: source_id.map(|s| s.to_string()),
            title: title.map(|s| s.to_string()),
            content_hash: content_hash.map(|s| s.to_string()),
            has_audio,
        };
        let resp = self.send_raw(op, true)?;
        let record = resp.video_record.ok_or_else(|| {
            EngineError::WorkerProtocol("analyze response missing video_record".to_string())
        })?;
        record.validate()?;
        Ok(record)
    }

    fn embed_query(&mut self, query: &str, spaces: &[String]) -> Result<QueryEmbeddingsResult> {
        self.ensure_initialized()?;
        let op = WorkerOp::EmbedQuery {
            query: query.to_string(),
            spaces: spaces.to_vec(),
        };
        let resp = self.send_raw(op, true)?;
        resp.query_embeddings.ok_or_else(|| {
            EngineError::WorkerProtocol("embed_query response missing query_embeddings".to_string())
        })
    }

    fn rerank(
        &mut self,
        query: &str,
        candidates: &[RerankCandidate],
        top_k: usize,
    ) -> Result<Vec<RerankScore>> {
        self.ensure_initialized()?;
        let op = WorkerOp::Rerank {
            query: query.to_string(),
            candidates: candidates.to_vec(),
            top_k,
        };
        let resp = self.send_raw(op, true)?;
        resp.rerank_scores.ok_or_else(|| {
            EngineError::WorkerProtocol("rerank response missing rerank_scores".to_string())
        })
    }

    fn generate_answer(
        &mut self,
        query: &str,
        context_items: &[ContextCitationInput],
        conversation_history: &[ChatTurn],
        max_new_tokens: usize,
        intent: &str,
    ) -> Result<GeneratedAnswerResult> {
        self.ensure_initialized()?;
        let op = WorkerOp::GenerateAnswer {
            query: query.to_string(),
            context_items: context_items.to_vec(),
            conversation_history: conversation_history.to_vec(),
            max_new_tokens,
            intent: intent.to_string(),
        };
        let resp = self.send_raw(op, true)?;
        resp.generated_answer.ok_or_else(|| {
            EngineError::WorkerProtocol(
                "generate_answer response missing generated_answer".to_string(),
            )
        })
    }

    fn shutdown(&mut self) -> Result<()> {
        if self.stdin.is_some() {
            let _ = self.send_raw(WorkerOp::Shutdown, false);
        }
        self.kill_process();
        Ok(())
    }
}
