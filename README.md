# Reel Memory Engine

A modular Rust + Python CLI that turns authorized short-form videos into searchable, evidence-grounded personal knowledge stored in SQLite + FTS5.

## Quick Start (Smoke Mode — No GPU or Model Downloads Required)

```bash
python scripts/bootstrap.py --profile smoke --device cpu
python scripts/generate_fixture.py
python scripts/run.py doctor --profile smoke --device cpu
python scripts/run.py ingest --input examples/urls.txt --manifest examples/media-manifest.example.jsonl --output-dir results --profile smoke --device cpu --resume
python scripts/run.py search --output-dir results --query "green jacket and beige trousers" --top-k 10 --profile smoke --device cpu
python scripts/run.py ask --output-dir results --query "What was that black microphone?" --profile smoke --device cpu --top-k 8
python scripts/run.py ask --output-dir results --query "Compare the microphones I saved" --profile smoke --device cpu --top-k 8 --json
python scripts/run.py reindex --output-dir results --profile smoke --device cpu --resume
python scripts/run.py stats --output-dir results
python scripts/run.py evaluate --output-dir results --ground-truth examples/evaluation.example.jsonl --profile smoke --device cpu
python scripts/run.py export --output-dir results
```

Interactive warm local Q&A REPL (no exposed ports):

```bash
python scripts/run.py chat --output-dir results --profile local --device auto
```

## Real Local GPU Mode (Linux / molab / NVIDIA GPU)

`scripts/bootstrap.py` automatically provisions an isolated Python 3.12 runtime via `uv` (never modifying your base Python 3.13+ notebook environment), installs Rust in user-space (`.runtime/cargo`) if `cargo` is missing, detects GPU compute capability (selecting CUDA 12.8 PyTorch wheels for Blackwell GPUs), and verifies real CUDA tensor execution plus CTranslate2 CUDA compatibility.

```bash
python scripts/bootstrap.py --profile local --device cuda
python scripts/run.py doctor --profile local --device cuda
python scripts/run.py ingest --input /path/urls.txt --manifest /path/media.jsonl --output-dir /path/results --profile local --device cuda --resume --retry-failed
```

Optional authorized Instagram acquisition (disabled by default; requires explicit `--authorization-file` JSONL with documented permission basis):

```bash
python scripts/run.py ingest --input /path/urls.txt --output-dir /path/results --profile local --device cuda --instagram-provider authorized-extractor --authorization-file examples/authorization.example.jsonl --resume --retry-failed
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Schema & Evidence Grounding](docs/SCHEMA.md)
- [Source Access & Safety](docs/SOURCE_ACCESS.md)
- [molab / marimo Notebook Guide](docs/MOLAB.md)
- [Benchmarking & Evaluation](docs/BENCHMARKING.md)
- [Features Index](READMEs/FEATURES.md)

## Future Production Migration

Official Meta messaging webhook ingestion, multi-tenant Postgres + vector service migration, user identity, and deletion workflows are planned as subsequent milestones and are intentionally excluded from this batch CLI.
