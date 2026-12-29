# 2026-12-29 — Local Media Processing & Benchmarking Upgrade

Transitioned Naimis to pure local-media ingestion for the two-repository molab testing milestone:
- **Removed Remote Instagram Acquisition**: Removed `yt-dlp`, `python/reel_worker/acquisition/`, `AuthorizationRegistry`, `--instagram-provider`, `--authorization-file`, and `AcquireMedia` worker ops. Updated `bootstrap.py` to uninstall `yt-dlp` from existing `.runtime/venv` without rebuilding the environment.
- **Hardened Local Ingestion**: Added Git LFS pointer detection (`lfs_object_missing`), preserved original filenames in `title` / `source_id` / `fts_documents` / `AskResponse.sources` when `source_url` is absent, and kept local files strictly read-only.
- **Granular Benchmarking**: Recorded `local_validation`, `sha256`, `audio_decode`, `visual_decode`, `indexing`, and `rtf` (`total_wall_ms / duration_ms`) in `metrics.csv` and `VideoMetrics`.
