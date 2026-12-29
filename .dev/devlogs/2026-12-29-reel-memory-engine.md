# 2026-12-29 — Reel Memory Engine v0.1.0

Hey there! Grab a coffee—we just built the **Reel Memory Engine** from an empty repository up to a full multi-crate Rust + Python ML inference CLI.

## What We Built
- **Rust Workspace (`7 crates`)**: `engine-core` (schemas, config, errors), `engine-ingest` (UTF-8 input lists, JSONL manifest adapter, SSRF-hardened HTTPS fetcher with connection-time DNS pinning and RAII temp cleanup), `engine-media` (`ffprobe` container/duration validation), `engine-worker` (JSONL subprocess supervisor), `engine-store` (SQLite + FTS5 + WAL + atomic `VACUUM INTO` export), `engine-retrieval` (tenant-isolated hybrid RRF search + Recall@K/MRR evaluation), and `engine-cli` (`reel-engine`).
- **Python Worker (`python/reel_worker`)**: Single-pass PyAV frame decoding + FFmpeg 16kHz audio demux, `faster-whisper` ASR, `SigLIP` visual/text embeddings, `RapidOCR` CPU OCR, ordered keyframe selection with text-change overrides, `Qwen2.5-VL-3B-Instruct` local VLM provider (CUDA-required, no silent CPU fallback), opt-in hosted VLM provider, and a deterministic `smoke` provider.
- **Portable Scripts & CI**: `scripts/bootstrap.py`, `scripts/run.py`, `scripts/generate_fixture.py`, and `.github/workflows/ci.yml` for Linux & Windows.
