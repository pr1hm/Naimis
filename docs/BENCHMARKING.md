# Benchmarking & Evaluation

## Methodology

- Cold model load time (`cold_model_load_ms`) is tracked separately from warm per-video stage durations.
- GPU stages synchronize CUDA (`torch.cuda.synchronize()`) before reading `time.monotonic()` so async kernel launches are measured accurately.
- Unavailable metrics (e.g., VRAM on CPU) are recorded as `null`/`NA`, never zero.
- Smoke mode (`--profile smoke`) validates wiring and schema only; never report smoke timings as real AI benchmarks.

## Running Evaluation

```bash
python scripts/run.py evaluate --output-dir results --ground-truth examples/evaluation.example.jsonl
```

Reports `Recall@1`, `Recall@5`, `Recall@10`, `MRR`, `entity_match_rate`, `timestamp_overlap_rate`, and per-category breakdowns.
