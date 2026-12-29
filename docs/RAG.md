# Grounded RAG & Migration v2

## Additive Migration (`v1 -> v2`)

`engine-store` applies `MIGRATION_V2` transactionally and idempotently on existing `reel_engine.sqlite3` databases without deleting existing tables or requiring raw media reprocessing:
- `retrieval_documents`: Materialized projection of `video_overview`, `entity_fact`, `segment_fused` (merging short adjacent segments up to ~15s while preserving union of `evidence_ids`), and `segment_ocr` (preserving exact product codes).
- `index_meta`: Tracks `index_generation` for cache invalidation.

Run `python scripts/run.py reindex --output-dir reel-results --profile local --device auto --resume` to populate `retrieval_documents` for existing v1 databases from stored evidence. Visual embeddings missing after raw media deletion are explicitly reported and never silently fabricated.

## RAG Pipeline (`engine-retrieval` + `engine-rag`)

1. `query_plan`: Deterministic intent classification (`entity_lookup`, `visual_memory`, `procedural`, `comparative`, `aggregation`, `concept_search`) and exact model-code extraction.
2. `candidates`: Tenant-scoped batched queries across FTS5, entities, text embeddings, and paired visual frame embeddings.
3. `fusion`: Weighted RRF (`k=60`) with segment/modality grouping and video-level diversity for comparative/aggregation queries.
4. `rerank`: Optional single-batch cross-encoder (`BAAI/bge-reranker-v2-m3` in `local` mode, deterministic overlap in `smoke` mode).
5. `context` & `citations`: Bounded `[S1]`, `[S2]` evidence packet with interval observation enrichment for visual hits; Rust validates every citation ID against the packet and resolves `source_url` and timestamps from trusted DB rows.
6. `generate_answer`: `Qwen/Qwen2.5-3B-Instruct` (`local`), opt-in OpenAI-compatible endpoint (`hosted`), or deterministic `smoke-rag-v1` (`smoke`), with `--lexical-only` and evidence-only `partial` fallback.
