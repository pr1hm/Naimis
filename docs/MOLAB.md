# molab / marimo Notebook Guide

## Ephemeral Scratch & Re-Bootstrap

In molab/marimo sessions, local scratch storage may be cleared when a session ends. Always bootstrap into the project-scoped `.runtime/` directory without modifying the base Python environment.

The standalone `molab_bootstrap.py` clones the public GitHub repo into `.reel-runtime/repo`, runs repository bootstrap/doctor, processes the input list (e.g., `reels.txt`, passed via `--input`, never hardcoded) with `--resume`, and exports `reel-results/` plus ZIP. Unresolved reel permalinks remain `awaiting_media` with no unauthorized scraping.

## Manual Ingestion Cell (Separate from Q&A)

```python
import subprocess, sys

# Run only when explicitly triggered (button / manual cell)
subprocess.run(
    [
        sys.executable,
        "scripts/run.py",
        "ingest",
        "--input",
        "reels.txt",
        "--manifest",
        "media.jsonl",
        "--output-dir",
        "reel-results",
        "--profile",
        "local",
        "--device",
        "auto",
        "--resume",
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

Download or copy `reel-results/export/` (`reel_engine.snapshot.sqlite3`, `results.jsonl`, `metrics.csv`, `benchmark.json`, `errors.jsonl`, `report.md`). Keep private source lists and corpora out of public repos.
