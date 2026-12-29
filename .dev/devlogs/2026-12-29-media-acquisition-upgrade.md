# 2026-12-29 — Media Acquisition & Runtime Integration Upgrade

Implemented the modular media acquisition layer, authorization registry, retry/export ZIP improvements, and source-aware bootstrap fingerprinting:
- **Python Acquisition (`python/reel_worker/acquisition/`)**: `MediaAcquisitionProvider` interface with `LocalMediaProvider`, `DirectMediaProvider`, and opt-in `InstagramAuthorizedProvider` (`yt-dlp` adapter, disabled by default, requires documented `authorization.jsonl` basis, detects `/p/` image/carousel posts as `unsupported_media_type`).
- **Rust Integration (`engine-core`, `engine-ingest`, `engine-worker`, `engine-store`, `engine-cli`)**: Added `acquiring` / `unsupported_media` statuses, categorized error codes, `--instagram-provider`, `--authorization-file`, `--retry-failed` retrying `awaiting_media`, and `reel_engine_export.zip` in `export/`.
- **Granular Bootstrap Fingerprints (`scripts/bootstrap.py`)**: Separated `rust_source_fingerprint`, `python_deps_fingerprint`, and `torch_cuda_fingerprint` so Rust/acquisition edits rebuild without reinstalling PyTorch/CUDA.
