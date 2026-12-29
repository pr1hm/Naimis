use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use engine_core::traits::{MediaProber, WorkerClient};
use engine_core::{DeviceMode, EngineConfig, EngineError, ExitCode, Profile, Result, VideoStatus};
use engine_ingest::fetch::cleanup_abandoned_scratch;
use engine_ingest::manifest::ManifestTarget;
use engine_ingest::{
    fetch_https_media, hash_file_sha256, parse_input_list, InputKind, SourceManifest,
    TempMediaGuard,
};
use engine_media::FfmpegMediaProber;
use engine_retrieval::evaluate::{load_evaluation_file, run_evaluation};
use engine_retrieval::hybrid_search;
use engine_store::export::export_snapshot_and_reports;
use engine_store::SqliteStore;
use engine_worker::SubprocessWorker;

#[derive(Parser)]
#[command(name = "reel-engine", version, about = "Reel Memory Engine CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Doctor {
        #[arg(long)]
        profile: Option<Profile>,
        #[arg(long)]
        device: Option<DeviceMode>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Ingest {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        profile: Option<Profile>,
        #[arg(long)]
        device: Option<DeviceMode>,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        retry_failed: bool,
        #[arg(long)]
        force_reprocess: bool,
        #[arg(long)]
        max_duration_sec: Option<u64>,
        #[arg(long)]
        max_bytes: Option<u64>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        fail_fast: bool,
    },
    Search {
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        profile: Option<Profile>,
        #[arg(long)]
        device: Option<DeviceMode>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Inspect {
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        video_id: String,
    },
    Stats {
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Evaluate {
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        ground_truth: PathBuf,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        profile: Option<Profile>,
        #[arg(long)]
        device: Option<DeviceMode>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Export {
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        tenant_id: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
    },
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let interrupted = Arc::new(AtomicBool::new(false));
    let int_flag = Arc::clone(&interrupted);
    let _ = ctrlc::set_handler(move || {
        int_flag.store(true, Ordering::SeqCst);
    });

    let cli = Cli::parse();
    let code = match run_cli(cli, &interrupted) {
        Ok(c) => c,
        Err(EngineError::Interrupted) => {
            eprintln!("Interrupted by user.");
            ExitCode::Interrupted
        }
        Err(e) => {
            eprintln!("Fatal error: {e}");
            ExitCode::FatalError
        }
    };
    std::process::exit(code.as_i32());
}

fn resolve_python_dir() -> PathBuf {
    if let Ok(p) = std::env::var("REEL_ENGINE_PYTHON_DIR") {
        return PathBuf::from(p);
    }
    let cwd_py = PathBuf::from("python");
    if cwd_py.exists() {
        return cwd_py;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            let candidate = root.join("python");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    cwd_py
}

fn resolve_python_exe(cfg: &EngineConfig) -> PathBuf {
    if let Some(p) = &cfg.python_executable {
        return p.clone();
    }
    if let Ok(p) = std::env::var("REEL_ENGINE_PYTHON") {
        return PathBuf::from(p);
    }
    PathBuf::from("python")
}

fn run_cli(cli: Cli, interrupted: &AtomicBool) -> Result<ExitCode> {
    match cli.command {
        Commands::Doctor {
            profile,
            device,
            config,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(p) = profile {
                cfg.profile = p;
            }
            if let Some(d) = device {
                cfg.device = d;
            }

            let prober = FfmpegMediaProber::new(cfg.ffprobe_path.clone(), cfg.max_duration_sec);
            let ffprobe_ver = prober
                .version()
                .unwrap_or_else(|e| format!("missing ({e})"));

            let python_exe = resolve_python_exe(&cfg);
            let python_dir = resolve_python_dir();
            let mut worker = SubprocessWorker::spawn(python_exe.clone(), python_dir, cfg.clone())?;
            worker.ping()?;
            let caps = worker.ensure_initialized()?;
            worker.shutdown()?;

            let report = serde_json::json!({
                "status": "ok",
                "profile": cfg.profile.to_string(),
                "device": cfg.device.to_string(),
                "ffprobe": ffprobe_ver,
                "python": python_exe.to_string_lossy(),
                "worker_capabilities": caps,
            });
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            Ok(ExitCode::Success)
        }
        Commands::Ingest {
            input,
            manifest,
            output_dir,
            profile,
            device,
            resume,
            limit,
            retry_failed,
            force_reprocess,
            max_duration_sec,
            max_bytes,
            config,
            tenant_id,
            fail_fast,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(p) = profile {
                cfg.profile = p;
            }
            if let Some(d) = device {
                cfg.device = d;
            }
            if let Some(t) = tenant_id {
                cfg.tenant_id = t;
            }
            if let Some(md) = max_duration_sec {
                cfg.max_duration_sec = md;
            }
            if let Some(mb) = max_bytes {
                cfg.max_bytes = mb;
            }

            let parsed_list = parse_input_list(&input)?;
            let loaded_manifest = if let Some(mpath) = manifest.as_deref() {
                Some(SourceManifest::load(mpath)?)
            } else {
                None
            };

            let mut store = SqliteStore::open(&output_dir)?;
            let repaired = store.repair_stale_jobs()?;
            if repaired > 0 {
                tracing::info!("repaired {repaired} stale processing jobs to interrupted");
            }

            let scratch_root = output_dir.join(".scratch");
            cleanup_abandoned_scratch(&scratch_root);
            std::fs::create_dir_all(&scratch_root)?;

            let prober = FfmpegMediaProber::new(cfg.ffprobe_path.clone(), cfg.max_duration_sec);
            let python_exe = resolve_python_exe(&cfg);
            let python_dir = resolve_python_dir();
            let mut worker: Option<SubprocessWorker> = None;

            let recipe_fp = cfg.recipe_fingerprint();
            let mut attempts_count = 0usize;
            let mut skipped_count = 0usize;
            let mut completed_count = 0usize;
            let mut partial_or_failed_count = 0usize;

            for entry in &parsed_list.entries {
                if interrupted.load(Ordering::SeqCst) {
                    cleanup_abandoned_scratch(&scratch_root);
                    return Err(EngineError::Interrupted);
                }
                if let Some(lim) = limit {
                    if attempts_count >= lim {
                        break;
                    }
                }

                let (source_url, platform, source_id, title) = match &entry.kind {
                    InputKind::Url {
                        canonical_url,
                        platform,
                        source_id,
                        ..
                    } => (
                        Some(canonical_url.clone()),
                        platform.clone(),
                        source_id.clone(),
                        None,
                    ),
                    InputKind::LocalPath { .. } => (
                        None::<String>,
                        Some("local".to_string()),
                        None::<String>,
                        None::<String>,
                    ),
                    InputKind::Malformed { .. } => (
                        None::<String>,
                        None::<String>,
                        None::<String>,
                        None::<String>,
                    ),
                };

                store.upsert_source(
                    &entry.canonical_source_id,
                    source_url.as_deref(),
                    platform.as_deref(),
                    source_id.as_deref(),
                    title.as_deref(),
                )?;

                let decision = store.check_job_decision(
                    &cfg.tenant_id,
                    &entry.canonical_source_id,
                    &recipe_fp,
                    resume,
                    retry_failed,
                    force_reprocess,
                )?;
                if decision.skip {
                    skipped_count += 1;
                    continue;
                }

                attempts_count += 1;
                store.record_job_status(
                    &cfg.tenant_id,
                    &entry.canonical_source_id,
                    &recipe_fp,
                    VideoStatus::Processing,
                    None,
                    None,
                    true,
                )?;

                let item_scratch = scratch_root.join(&entry.canonical_source_id);
                std::fs::create_dir_all(&item_scratch)?;
                let item_start = Instant::now();

                let res = process_single_entry(
                    entry,
                    loaded_manifest.as_ref(),
                    &cfg,
                    &prober,
                    &mut worker,
                    &python_exe,
                    &python_dir,
                    &item_scratch,
                );

                // Clean job-owned scratch immediately
                let _ = std::fs::remove_dir_all(&item_scratch);

                match res {
                    Ok(mut record) => {
                        record.metrics.total_wall_ms = item_start.elapsed().as_secs_f64() * 1000.0;
                        store.commit_video_record(
                            &cfg.tenant_id,
                            &entry.canonical_source_id,
                            &recipe_fp,
                            &record,
                        )?;
                        if record.status == VideoStatus::Complete {
                            completed_count += 1;
                        } else {
                            partial_or_failed_count += 1;
                        }
                    }
                    Err(ItemOutcome::AwaitingMedia(msg)) => {
                        store.record_job_status(
                            &cfg.tenant_id,
                            &entry.canonical_source_id,
                            &recipe_fp,
                            VideoStatus::AwaitingMedia,
                            Some("awaiting_media"),
                            Some(&msg),
                            false,
                        )?;
                        partial_or_failed_count += 1;
                        tracing::warn!("awaiting_media for {}: {msg}", entry.canonical_source_id);
                        if fail_fast {
                            break;
                        }
                    }
                    Err(ItemOutcome::Failed(code, msg)) => {
                        store.record_job_status(
                            &cfg.tenant_id,
                            &entry.canonical_source_id,
                            &recipe_fp,
                            VideoStatus::Failed,
                            Some(&code),
                            Some(&msg),
                            false,
                        )?;
                        partial_or_failed_count += 1;
                        tracing::error!("failed {}: [{code}] {msg}", entry.canonical_source_id);
                        if fail_fast {
                            break;
                        }
                    }
                }
            }

            if let Some(mut w) = worker {
                let _ = w.shutdown();
            }
            cleanup_abandoned_scratch(&scratch_root);

            let summary = serde_json::json!({
                "tenant_id": cfg.tenant_id,
                "attempted": attempts_count,
                "completed": completed_count,
                "skipped": skipped_count,
                "partial_or_failed": partial_or_failed_count,
                "duplicates_in_input": parsed_list.duplicate_count,
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());

            if partial_or_failed_count > 0 {
                Ok(ExitCode::PartialOrFailed)
            } else {
                Ok(ExitCode::Success)
            }
        }
        Commands::Search {
            output_dir,
            query,
            top_k,
            tenant_id,
            profile,
            device,
            config,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(p) = profile {
                cfg.profile = p;
            }
            if let Some(d) = device {
                cfg.device = d;
            }
            if let Some(t) = tenant_id {
                cfg.tenant_id = t;
            }

            let store = SqliteStore::open(&output_dir)?;
            // Search must NOT load the VLM; only query encoders if worker is available
            let python_exe = resolve_python_exe(&cfg);
            let python_dir = resolve_python_dir();
            let query_embs = match SubprocessWorker::spawn(python_exe, python_dir, cfg.clone()) {
                Ok(mut w) => {
                    let spaces = vec!["text".to_string(), "visual".to_string()];
                    let res = w.embed_query(&query, &spaces).ok();
                    let _ = w.shutdown();
                    res
                }
                Err(_) => None,
            };

            let resp = hybrid_search(
                &store,
                &cfg,
                &query,
                &cfg.tenant_id,
                top_k,
                query_embs.as_ref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&resp).unwrap());
            Ok(ExitCode::Success)
        }
        Commands::Inspect {
            output_dir,
            video_id,
        } => {
            let store = SqliteStore::open(&output_dir)?;
            match store.get_video(&video_id)? {
                Some(rec) => {
                    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
                    Ok(ExitCode::Success)
                }
                None => {
                    eprintln!("video_id '{video_id}' not found");
                    Ok(ExitCode::FatalError)
                }
            }
        }
        Commands::Stats {
            output_dir,
            tenant_id,
            config,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(t) = tenant_id {
                cfg.tenant_id = t;
            }
            let store = SqliteStore::open(&output_dir)?;
            let stats = store.get_stats(Some(&cfg.tenant_id))?;
            println!("{}", serde_json::to_string_pretty(&stats).unwrap());
            Ok(ExitCode::Success)
        }
        Commands::Evaluate {
            output_dir,
            ground_truth,
            tenant_id,
            profile,
            device,
            config,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(p) = profile {
                cfg.profile = p;
            }
            if let Some(d) = device {
                cfg.device = d;
            }
            if let Some(t) = tenant_id {
                cfg.tenant_id = t;
            }
            let store = SqliteStore::open(&output_dir)?;
            let rows = load_evaluation_file(&ground_truth)?;

            let python_exe = resolve_python_exe(&cfg);
            let python_dir = resolve_python_dir();
            let mut worker = SubprocessWorker::spawn(python_exe, python_dir, cfg.clone()).ok();

            let report = run_evaluation(&store, &cfg, &rows, &cfg.tenant_id, |q| {
                let w = worker.as_mut()?;
                let spaces = vec!["text".to_string(), "visual".to_string()];
                w.embed_query(q, &spaces).ok()
            })?;

            if let Some(mut w) = worker {
                let _ = w.shutdown();
            }

            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            Ok(ExitCode::Success)
        }
        Commands::Export {
            output_dir,
            tenant_id,
            config,
        } => {
            let mut cfg = EngineConfig::load(config.as_deref())?;
            if let Some(t) = tenant_id {
                cfg.tenant_id = t;
            }
            let store = SqliteStore::open(&output_dir)?;
            let summary = export_snapshot_and_reports(&store, &output_dir, Some(&cfg.tenant_id))?;
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(ExitCode::Success)
        }
    }
}

enum ItemOutcome {
    AwaitingMedia(String),
    Failed(String, String),
}

#[allow(clippy::too_many_arguments)]
fn process_single_entry(
    entry: &engine_ingest::InputEntry,
    manifest: Option<&SourceManifest>,
    cfg: &EngineConfig,
    prober: &FfmpegMediaProber,
    worker: &mut Option<SubprocessWorker>,
    python_exe: &Path,
    python_dir: &Path,
    item_scratch: &Path,
) -> std::result::Result<engine_core::VideoRecord, ItemOutcome> {
    let (media_guard, content_hash, source_url, platform, source_id, title, mut retries) =
        match &entry.kind {
            InputKind::Malformed { reason } => {
                return Err(ItemOutcome::Failed(
                    "malformed_input".to_string(),
                    reason.clone(),
                ));
            }
            InputKind::LocalPath { resolved_path, .. } => {
                if !resolved_path.exists() {
                    return Err(ItemOutcome::Failed(
                        "missing_local_file".to_string(),
                        format!("local media not found: {}", resolved_path.display()),
                    ));
                }
                let (hash, _) = hash_file_sha256(resolved_path, cfg.max_bytes).map_err(|e| {
                    ItemOutcome::Failed("media_validation".to_string(), e.to_string())
                })?;
                (
                    TempMediaGuard::borrowed(resolved_path.clone()),
                    hash,
                    None,
                    Some("local".to_string()),
                    None,
                    None,
                    0u32,
                )
            }
            InputKind::Url {
                canonical_url,
                platform,
                source_id,
                ..
            } => {
                if let Some(m) = manifest.and_then(|m| m.get(canonical_url)) {
                    match &m.target {
                        ManifestTarget::LocalPath(lp) => {
                            if !lp.exists() {
                                return Err(ItemOutcome::AwaitingMedia(format!(
                                    "manifest local_path not found: {}",
                                    lp.display()
                                )));
                            }
                            let (hash, _) = hash_file_sha256(lp, cfg.max_bytes).map_err(|e| {
                                ItemOutcome::Failed("media_validation".to_string(), e.to_string())
                            })?;
                            (
                                TempMediaGuard::borrowed(lp.clone()),
                                hash,
                                Some(canonical_url.clone()),
                                platform.clone(),
                                m.source_id.clone().or_else(|| source_id.clone()),
                                m.title.clone(),
                                0u32,
                            )
                        }
                        ManifestTarget::MediaUrl(mu) => {
                            let (fetched, r) =
                                fetch_https_media(mu, item_scratch, cfg).map_err(|e| {
                                    ItemOutcome::Failed("fetch_error".to_string(), e.to_string())
                                })?;
                            (
                                fetched.guard,
                                fetched.sha256_hex,
                                Some(canonical_url.clone()),
                                platform.clone(),
                                m.source_id.clone().or_else(|| source_id.clone()),
                                m.title.clone(),
                                r,
                            )
                        }
                    }
                } else {
                    // Check if the URL itself is an authorized direct media URL (non-instagram permalink)
                    if platform.as_deref() == Some("instagram") {
                        return Err(ItemOutcome::AwaitingMedia(format!(
                            "unresolved Instagram permalink '{canonical_url}': provide a manifest mapping to authorized local_path or media_url"
                        )));
                    }
                    let (fetched, r) = fetch_https_media(canonical_url, item_scratch, cfg)
                        .map_err(|e| {
                            ItemOutcome::Failed("fetch_error".to_string(), e.to_string())
                        })?;
                    (
                        fetched.guard,
                        fetched.sha256_hex,
                        Some(canonical_url.clone()),
                        platform.clone(),
                        source_id.clone(),
                        None,
                        r,
                    )
                }
            }
        };

    let probe = prober
        .probe(media_guard.path())
        .map_err(|e| ItemOutcome::Failed("probe_error".to_string(), e.to_string()))?;

    if worker.is_none() {
        let w = SubprocessWorker::spawn(
            python_exe.to_path_buf(),
            python_dir.to_path_buf(),
            cfg.clone(),
        )
        .map_err(|e| ItemOutcome::Failed("worker_spawn".to_string(), e.to_string()))?;
        *worker = Some(w);
    }

    let w = worker.as_mut().unwrap();
    let video_id = format!(
        "vid_{}",
        entry.canonical_source_id.trim_start_matches("src_")
    );
    let mut record = w
        .analyze(
            &video_id,
            media_guard.path(),
            item_scratch,
            probe.duration_ms,
            source_url.as_deref(),
            platform.as_deref(),
            source_id.as_deref(),
            title.as_deref(),
            Some(&content_hash),
            probe.has_audio,
        )
        .map_err(|e| ItemOutcome::Failed("worker_analyze".to_string(), e.to_string()))?;

    retries += record.metrics.retries;
    record.metrics.retries = retries;
    Ok(record)
}
