# molab / marimo Notebook Guide

## Ephemeral Scratch & Re-Bootstrap

In molab/marimo sessions, base Python (e.g., 3.13.11) is left untouched and local scratch storage may be cleared when a session ends. `scripts/bootstrap.py` automatically:
1. Provisions `uv` in `.runtime/tools-venv` and installs an isolated **Python 3.12** interpreter into `.runtime/python` (or recreates incompatible `.runtime/venv` environments).
2. Provisions official Rust (`cargo`/`rustc`) into `.runtime/cargo` via `rustup-init` without `sudo` if missing.
3. Detects NVIDIA GPU compute capability (selecting `cu128` PyTorch wheels for Blackwell GPUs, `cu126`/`cu124` for older GPUs) and pins ML dependencies via `python/constraints-local.txt`.
4. Verifies a real CUDA tensor operation and checks `ctranslate2` CUDA device count independently, recording all versions in `.runtime/runtime.json`.

The standalone `molab_bootstrap.py` clones the public GitHub repo into `.reel-runtime/repo`, runs repository bootstrap/doctor, processes the input list (e.g., `reels.txt`, passed via `--input`, never hardcoded) with `--resume`, and exports `reel-results/` plus ZIP. Unresolved reel permalinks remain `awaiting_media` with no unauthorized scraping.

## Two-Repository Local Dataset Workflow

In molab/marimo sessions, clone the `naimis` repository alongside your local video dataset repository. Generate `local-videos.txt` (one local video path per line) and process into `reel-results-local` so previous Instagram acquisition databases remain untouched:

```python
import subprocess, sys

# Run only when explicitly triggered (button / manual cell)
subprocess.run(
    [
        sys.executable,
        "scripts/run.py",
        "ingest",
        "--input",
        "local-videos.txt",
        "--output-dir",
        "reel-results-local",
        "--profile",
        "local",
        "--device",
        "cuda",
        "--resume",
        "--retry-failed",
    ],
    check=False,
)
```

## Interactive marimo Question Cell (No Ports, No Re-Ingestion)

Editing a question never downloads or reprocesses media. One-shot `ask --json` pays cold model-load cost per invocation; for warm multi-turn sessions on ordinary machines, use `python scripts/run.py chat --output-dir reel-results --profile local --device auto` in a terminal.

```python
import json, subprocess, sys
import marimo as mo

question = mo.ui.text(label="Ask your saved reels", full_width=True)
submit = mo.ui.run_button(label="Ask")
mo.hstack([question, submit])
```

```python
mo.stop(not submit.value or not question.value.strip())

proc = subprocess.run(
    [
        sys.executable,
        "scripts/run.py",
        "ask",
        "--output-dir",
        "reel-results",
        "--query",
        question.value.strip(),
        "--profile",
        "local",
        "--device",
        "auto",
        "--top-k",
        "8",
        "--json",
    ],
    capture_output=True,
    text=True,
    check=False,
)
result = json.loads(proc.stdout)
mo.md(f"**Status:** `{result['status']}`\n\n{result['answer']}")
```

## Persisting Results

```bash
python scripts/run.py export --output-dir reel-results
```

Exports are written to `reel-results/export/` (`reel_engine.snapshot.sqlite3`, `results.jsonl`, `metrics.csv`, `benchmark.json`, `errors.jsonl`, `report.md`, and `reel_engine_export.zip`). Keep private source lists and corpora out of public repos.
