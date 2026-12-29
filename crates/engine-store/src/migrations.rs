use rusqlite::Connection;

use engine_core::{EngineError, Result};

pub const MIGRATION_V1: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    canonical_source_id TEXT PRIMARY KEY,
    source_url TEXT,
    platform TEXT,
    source_id TEXT,
    title TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    canonical_source_id TEXT NOT NULL,
    recipe_fingerprint TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    error_code TEXT,
    error_message TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(tenant_id, canonical_source_id),
    FOREIGN KEY(canonical_source_id) REFERENCES sources(canonical_source_id)
);

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    canonical_source_id TEXT NOT NULL,
    content_hash TEXT,
    recipe_fingerprint TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    status TEXT NOT NULL,
    status_reason TEXT,
    language TEXT,
    summary TEXT NOT NULL,
    record_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(canonical_source_id) REFERENCES sources(canonical_source_id)
);

CREATE TABLE IF NOT EXISTS saves (
    tenant_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    canonical_source_id TEXT NOT NULL,
    saved_at TEXT NOT NULL,
    PRIMARY KEY(tenant_id, video_id),
    FOREIGN KEY(video_id) REFERENCES videos(video_id)
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    transcript TEXT NOT NULL,
    ocr_text_json TEXT NOT NULL,
    visual_description TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    UNIQUE(video_id, segment_id),
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    modality TEXT NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    text TEXT NOT NULL,
    confidence REAL,
    language TEXT,
    frame_id TEXT,
    UNIQUE(video_id, evidence_id),
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    certainty TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    claim_type TEXT NOT NULL,
    text TEXT NOT NULL,
    kind TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    target_type TEXT NOT NULL,
    space TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dim INTEGER NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    vector_blob BLOB NOT NULL,
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_embeddings_video_space ON embeddings(video_id, space);
CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities(normalized_name);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(tenant_id, status);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_documents USING fts5(
    video_id UNINDEXED,
    tenant_id UNINDEXED,
    doc_type UNINDEXED,
    source_ref UNINDEXED,
    start_ms UNINDEXED,
    end_ms UNINDEXED,
    content
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    profile TEXT NOT NULL,
    device TEXT NOT NULL,
    metrics_json TEXT NOT NULL
);
"#;

pub const MIGRATION_V2: &str = r#"
CREATE TABLE IF NOT EXISTS retrieval_documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    parent_segment_id TEXT,
    document_kind TEXT NOT NULL,
    modality TEXT NOT NULL,
    content TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    start_ms INTEGER,
    end_ms INTEGER,
    evidence_ids_json TEXT NOT NULL,
    source_url TEXT,
    certainty TEXT NOT NULL DEFAULT 'observed',
    index_version INTEGER NOT NULL DEFAULT 1,
    model_version TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ret_docs_tenant_video ON retrieval_documents(tenant_id, video_id);
CREATE INDEX IF NOT EXISTS idx_ret_docs_tenant_kind ON retrieval_documents(tenant_id, document_kind);
CREATE INDEX IF NOT EXISTS idx_ret_docs_tenant_mod ON retrieval_documents(tenant_id, modality);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT OR IGNORE INTO index_meta(key, value) VALUES ('index_generation', '1');
"#;

pub fn apply_migrations(conn: &Connection) -> Result<()> {
    conn.execute_batch("PRAGMA foreign_keys = ON;")
        .map_err(|e| EngineError::Database(format!("pragma foreign_keys failed: {e}")))?;
    let _ = conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;");

    let applied: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations')",
            [],
            |r| r.get(0),
        )
        .map_err(|e| EngineError::Database(format!("check migrations table: {e}")))?;

    let mut current_ver: i64 = 0;
    if applied {
        current_ver = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |r| r.get(0),
            )
            .map_err(|e| EngineError::Database(format!("read schema version: {e}")))?;
    }

    if current_ver < 1 {
        conn.execute_batch(MIGRATION_V1)
            .map_err(|e| EngineError::Database(format!("apply migration v1: {e}")))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (1, datetime('now'))",
            [],
        )
        .map_err(|e| EngineError::Database(format!("record migration v1: {e}")))?;
    }

    if current_ver < 2 {
        conn.execute_batch(MIGRATION_V2)
            .map_err(|e| EngineError::Database(format!("apply migration v2: {e}")))?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (2, datetime('now'))",
            [],
        )
        .map_err(|e| EngineError::Database(format!("record migration v2: {e}")))?;
    }

    Ok(())
}
