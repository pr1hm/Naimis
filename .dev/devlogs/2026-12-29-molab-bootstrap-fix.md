# 2026-12-29 — molab Bootstrap Compatibility Fix

Fixed `scripts/bootstrap.py` for molab (Linux x86_64, Python 3.13.11 base, missing Cargo/Rust, potential Blackwell GPU):
- **Python 3.12 Isolation**: `python/pyproject.toml` now requires `>=3.11,<3.13` with `python/constraints-local.txt` pinning verified ML versions (`av`, `numpy`, `onnxruntime`, `rapidocr-onnxruntime`, `ctranslate2`, `faster-whisper`, `transformers`, `accelerate`, `sentence-transformers`, `qwen-vl-utils`). `bootstrap.py` provisions `uv` in `.runtime/tools-venv`, installs Python 3.12 into `.runtime/python`, and recreates any incompatible `.runtime/venv` without touching the notebook's base Python.
- **GPU & Blackwell Wheel Selection**: Replaced hardcoded `cu124` with `nvidia-smi` compute-capability & driver detection (`cu128` + `torch==2.7.0` for Blackwell / SM >= 10.0, `cu126` / `cu124` for older GPUs), followed by a real CUDA tensor operation and independent `ctranslate2` CUDA check.
- **User-space Rust**: Downloads official `rustup-init` into `.runtime/tmp` and installs `cargo`/`rustc` into `.runtime/cargo` without `sudo`.
- **Project-local Caches & Idempotency**: Uses `.runtime/cache/{pip,uv,huggingface,torch}` and SHA-256 `fingerprint` checks in `.runtime/runtime.json`.
