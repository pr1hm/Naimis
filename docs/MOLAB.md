# molab / marimo Notebook Guide

## Ephemeral Scratch & Re-Bootstrap

In molab/marimo sessions, local scratch storage may be cleared when a session ends. Always bootstrap into the project-scoped `.runtime/` directory without modifying the base Python environment:

```bash
python scripts/bootstrap.py --profile local --device cuda
python scripts/run.py doctor --profile local --device cuda
```

## Persisting Results

Export a self-contained, credential-free snapshot before ending your notebook session:

```bash
python scripts/run.py export --output-dir /path/results
```

Download or copy `/path/results/export/` (`reel_engine.snapshot.sqlite3`, `results.jsonl`, `metrics.csv`, `benchmark.json`, `errors.jsonl`, `report.md`).
