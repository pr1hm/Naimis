# Schema & Evidence Grounding (`schema_version = 1`)

Every `VideoRecord` persisted in `reel_engine.sqlite3` and exported to `results.jsonl` enforces:
- `video_id`, `schema_version`, `duration_ms`, `status`, `modality_statuses`
- `evidence[]`: Grounded atomic observations (`speech`, `ocr`, `visual`, `metadata`, `audio_event`) with timestamps (`start_ms`, `end_ms`), `bbox`, `confidence`, `language`, and `frame_id`.
- `entities[]`: Typed (`product`, `brand`, `model`, `place`, `landmark`, `person`, `outfit`, `garment`, `color`, `game`, `media_title`, `technique`, `tool`, `technology`, `activity`, `concept`), `certainty` (`observed`, `stated`, `inferred`, `unknown`), and `evidence_ids`.
- `key_takeaways[]`, `recommendations[]`, `instructions[]`, `segments[]`: Every item must reference valid `evidence_ids` in `evidence[]` and valid intervals within `duration_ms`.
- `model_versions`: Records exact model IDs, dimensions, and `synthetic: bool`.
- `coverage` & `metrics`: Frame counts, selection reasons, omissions/truncation, stage durations, cold load time, RSS/VRAM, and device/precision.
