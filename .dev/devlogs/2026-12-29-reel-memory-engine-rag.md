# 2026-12-29 — Grounded RAG (`ask`, `chat`, `reindex`)

We just upgraded Reel Memory Engine from hybrid search to a full grounded RAG system without breaking any existing v1 databases or source-safety guarantees!

## What Changed
- **Additive v2 Migration (`engine-store`)**: Added `retrieval_documents` and `index_meta` (`index_generation`), plus `reindex_tenant` to rebuild retrieval projections from stored evidence without redownloading raw media.
- **Modular Retrieval (`engine-retrieval`)**: Split into `query_plan`, `candidates`, `fusion`, `rerank`, `context`, and `citations` with `[S#]` validation against trusted DB rows.
- **`engine-rag` (`AskService`)**: Orchestrates tenant-scoped retrieval, optional single-batch reranking, bounded context assembly, answer generation, evidence-only fallback, and `AskResponse` JSON output.
- **Python Worker (`reel_worker`)**: Added `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`), `LocalTextAnswerProvider` (`Qwen/Qwen2.5-3B-Instruct`), `HostedAnswerProvider`, and `run_smoke_answer`.
- **CLI (`reel-engine`)**: Added `ask` (human + `--json`), `chat` (persistent warm REPL with `/reset`, `/exit`), and `reindex`.
