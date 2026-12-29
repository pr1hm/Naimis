# Architecture

## Workspace Crates (Rust)

- `engine-core`: Versioned JSON schemas (`VideoRecord`, `WorkerRequest`, `WorkerResponse`), `EngineConfig` (precedence: CLI > env > TOML > defaults), typed `EngineError` and `ExitCode` (`0`, `1`, `2`, `130`), and core traits.
- `engine-ingest`: UTF-8 input list parser (BOM, CRLF, `#` comments, deduplication, relative path resolution), JSONL `SourceManifest` adapter, HTTPS-only `url_safety` (host allowlist, IPv4/IPv6 private/metadata/CGNAT rejection, connection-time DNS pinning, redirect validation), streaming SHA-256 + `max_bytes` fetch, and RAII `TempMediaGuard`.
- `engine-media`: Non-shell `ffprobe` wrapper validating video streams, audio presence, duration (`max_duration_sec`), and decoder protocols (`-protocol_whitelist file`).
- `engine-worker`: Long-lived Python subprocess over stdin/stdout JSONL (`protocol_version = 1`), bounded stderr drain, timeouts, crash recovery, and clean shutdown.
- `engine-store`: SQLite (`reel_engine.sqlite3`) with WAL, FTS5, migrations, tenant-scoped `saves`, idempotent job state machine (`queued`, `awaiting_media`, `processing`, `complete`, `partial`, `failed`, `interrupted`), and atomic `export` (`VACUUM INTO` snapshot + `results.jsonl`, `metrics.csv`, `benchmark.json`, `errors.jsonl`, `report.md`).
- `engine-retrieval`: Tenant-filtered hybrid retrieval combining FTS5 BM25, normalized entity/ID boosts, text embeddings, and paired visual embeddings via Reciprocal Rank Fusion (`k=60`), plus `evaluate` (Recall@1/5/10, MRR, entity match, timestamp overlap).
- `engine-cli`: `clap`-based `reel-engine` binary with `Ctrl+C` interruption handling.

## Python Inference Worker (`python/reel_worker`)

- `decoding.py`: Single-pass PyAV candidate frame sampling (2fps + scene-change, soft max 240) + FFmpeg 16kHz mono WAV demux.
- `asr.py`: `faster-whisper` with VAD + timestamps; skipped cleanly when no audio stream exists.
- `visual.py`: `google/siglip-base-patch16-224` image & paired text encoder with adaptive OOM batch shrink.
- `ocr.py`: CPU `rapidocr_onnxruntime` with bounding boxes and confidence.
- `sampling.py`: Ordered keyframe selection combining first/end frames, OCR text-change overrides, scene cuts, and visual novelty.
- `providers/local_vlm.py`: `Qwen/Qwen2.5-VL-3B-Instruct` (CUDA-required, no silent CPU fallback) with prompt-injection sanitization and 1 bounded JSON repair.
- `providers/hosted_vlm.py`: Opt-in external OpenAI-compatible endpoint via env vars (`REEL_ENGINE_HOSTED_API_KEY`).
- `providers/smoke.py`: Deterministic synthetic fixture provider (`synthetic = true`) for CI and wiring verification.
