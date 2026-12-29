pub mod export;
pub mod migrations;

use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine_core::{EngineError, Result, VideoRecord, VideoStatus};

pub const DB_FILENAME: &str = "reel_engine.sqlite3";

pub struct SqliteStore {
    conn: Connection,
    db_path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreStats {
    pub db_path: String,
    pub total_jobs: u64,
    pub status_counts: HashMap<String, u64>,
    pub total_videos: u64,
    pub total_evidence: u64,
    pub total_entities: u64,
    pub total_segments: u64,
    pub total_embeddings: u64,
}

#[derive(Debug, Clone)]
pub struct JobDecision {
    pub skip: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievalDocumentRow {
    pub doc_id: String,
    pub tenant_id: String,
    pub video_id: String,
    pub parent_segment_id: Option<String>,
    pub document_kind: String,
    pub modality: String,
    pub content: String,
    pub normalized_text: String,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub evidence_ids: Vec<String>,
    pub source_url: Option<String>,
    pub certainty: String,
    pub model_version: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReindexSummary {
    pub tenant_id: String,
    pub videos_reindexed: usize,
    pub retrieval_docs_written: usize,
    pub missing_visual_embeddings_videos: Vec<String>,
    pub index_generation: u64,
}

impl SqliteStore {
    pub fn open(output_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(output_dir)?;
        let db_path = output_dir.join(DB_FILENAME);
        let conn = Connection::open(&db_path).map_err(|e| {
            EngineError::Database(format!("failed to open {}: {e}", db_path.display()))
        })?;
        migrations::apply_migrations(&conn)?;
        Ok(Self { conn, db_path })
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()
            .map_err(|e| EngineError::Database(format!("failed to open in-memory db: {e}")))?;
        migrations::apply_migrations(&conn)?;
        Ok(Self {
            conn,
            db_path: PathBuf::from(":memory:"),
        })
    }

    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn repair_stale_jobs(&self) -> Result<usize> {
        let changed = self
            .conn
            .execute(
                "UPDATE jobs SET status = 'interrupted', error_message = COALESCE(error_message, 'repaired stale processing/acquiring job on startup'), updated_at = datetime('now') WHERE status IN ('processing', 'acquiring')",
                [],
            )
            .map_err(|e| EngineError::Database(format!("repair stale jobs: {e}")))?;
        Ok(changed)
    }

    pub fn upsert_source(
        &self,
        canonical_source_id: &str,
        source_url: Option<&str>,
        platform: Option<&str>,
        source_id: Option<&str>,
        title: Option<&str>,
    ) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO sources (canonical_source_id, source_url, platform, source_id, title, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, datetime('now'))
                 ON CONFLICT(canonical_source_id) DO UPDATE SET
                   source_url = COALESCE(excluded.source_url, sources.source_url),
                   platform = COALESCE(excluded.platform, sources.platform),
                   source_id = COALESCE(excluded.source_id, sources.source_id),
                   title = COALESCE(excluded.title, sources.title)",
                params![canonical_source_id, source_url, platform, source_id, title],
            )
            .map_err(|e| EngineError::Database(format!("upsert source: {e}")))?;
        Ok(())
    }

    pub fn check_job_decision(
        &self,
        tenant_id: &str,
        canonical_source_id: &str,
        recipe_fingerprint: &str,
        resume: bool,
        retry_failed: bool,
        force_reprocess: bool,
    ) -> Result<JobDecision> {
        if force_reprocess {
            return Ok(JobDecision {
                skip: false,
                reason: "force_reprocess".to_string(),
            });
        }

        let row: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT status, recipe_fingerprint FROM jobs WHERE tenant_id = ?1 AND canonical_source_id = ?2",
                params![tenant_id, canonical_source_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(|e| EngineError::Database(format!("check job status: {e}")))?;

        match row {
            None => Ok(JobDecision {
                skip: false,
                reason: "new".to_string(),
            }),
            Some((status, fp)) => match status.as_str() {
                "complete" if resume && fp == recipe_fingerprint => Ok(JobDecision {
                    skip: true,
                    reason: "already_complete_compatible".to_string(),
                }),
                "complete" if !resume => Ok(JobDecision {
                    skip: false,
                    reason: "reprocess_no_resume".to_string(),
                }),
                "complete" => Ok(JobDecision {
                    skip: false,
                    reason: "recipe_fingerprint_changed".to_string(),
                }),
                "failed" | "awaiting_media" if resume && !retry_failed => Ok(JobDecision {
                    skip: true,
                    reason: format!("skip_{status}_without_retry_failed"),
                }),
                "unsupported_media" if !force_reprocess => Ok(JobDecision {
                    skip: true,
                    reason: "skip_unsupported_media".to_string(),
                }),
                _ => Ok(JobDecision {
                    skip: false,
                    reason: format!("resume_from_{status}"),
                }),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_job_status(
        &self,
        tenant_id: &str,
        canonical_source_id: &str,
        recipe_fingerprint: &str,
        status: VideoStatus,
        error_code: Option<&str>,
        error_message: Option<&str>,
        increment_attempts: bool,
    ) -> Result<()> {
        let job_id = format!("{tenant_id}:{canonical_source_id}");
        let status_str = status.to_string();
        let inc = if increment_attempts { 1i64 } else { 0i64 };
        self.conn
            .execute(
                "INSERT INTO jobs (job_id, tenant_id, canonical_source_id, recipe_fingerprint, status, attempts, error_code, error_message, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, datetime('now'))
                 ON CONFLICT(tenant_id, canonical_source_id) DO UPDATE SET
                   recipe_fingerprint = excluded.recipe_fingerprint,
                   status = excluded.status,
                   attempts = jobs.attempts + ?6,
                   error_code = excluded.error_code,
                   error_message = excluded.error_message,
                   updated_at = datetime('now')",
                params![
                    job_id,
                    tenant_id,
                    canonical_source_id,
                    recipe_fingerprint,
                    status_str,
                    inc,
                    error_code,
                    error_message
                ],
            )
            .map_err(|e| EngineError::Database(format!("record job status: {e}")))?;
        Ok(())
    }

    pub fn commit_video_record(
        &mut self,
        tenant_id: &str,
        canonical_source_id: &str,
        recipe_fingerprint: &str,
        record: &VideoRecord,
    ) -> Result<()> {
        record.validate()?;
        let record_json = serde_json::to_string(record)
            .map_err(|e| EngineError::Database(format!("serialize record: {e}")))?;

        let tx = self
            .conn
            .transaction()
            .map_err(|e| EngineError::Database(format!("begin tx: {e}")))?;

        let status_str = record.status.to_string();
        tx.execute(
            "INSERT INTO videos (video_id, canonical_source_id, content_hash, recipe_fingerprint, schema_version, duration_ms, status, status_reason, language, summary, record_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, datetime('now'))
             ON CONFLICT(video_id) DO UPDATE SET
               content_hash = excluded.content_hash,
               recipe_fingerprint = excluded.recipe_fingerprint,
               schema_version = excluded.schema_version,
               duration_ms = excluded.duration_ms,
               status = excluded.status,
               status_reason = excluded.status_reason,
               language = excluded.language,
               summary = excluded.summary,
               record_json = excluded.record_json,
               updated_at = datetime('now')",
            params![
                record.video_id,
                canonical_source_id,
                record.content_hash,
                recipe_fingerprint,
                record.schema_version,
                record.duration_ms as i64,
                status_str,
                record.status_reason,
                record.language,
                record.summary,
                record_json
            ],
        )
        .map_err(|e| EngineError::Database(format!("upsert video: {e}")))?;

        tx.execute(
            "INSERT INTO saves (tenant_id, video_id, canonical_source_id, saved_at)
             VALUES (?1, ?2, ?3, datetime('now'))
             ON CONFLICT(tenant_id, video_id) DO UPDATE SET saved_at = datetime('now')",
            params![tenant_id, record.video_id, canonical_source_id],
        )
        .map_err(|e| EngineError::Database(format!("upsert save: {e}")))?;

        // Clear prior derived rows for idempotency on reprocess
        tx.execute(
            "DELETE FROM segments WHERE video_id = ?1",
            params![record.video_id],
        )
        .map_err(|e| EngineError::Database(format!("clear segments: {e}")))?;
        tx.execute(
            "DELETE FROM evidence WHERE video_id = ?1",
            params![record.video_id],
        )
        .map_err(|e| EngineError::Database(format!("clear evidence: {e}")))?;
        tx.execute(
            "DELETE FROM entities WHERE video_id = ?1",
            params![record.video_id],
        )
        .map_err(|e| EngineError::Database(format!("clear entities: {e}")))?;
        tx.execute(
            "DELETE FROM claims WHERE video_id = ?1",
            params![record.video_id],
        )
        .map_err(|e| EngineError::Database(format!("clear claims: {e}")))?;
        tx.execute(
            "DELETE FROM embeddings WHERE video_id = ?1",
            params![record.video_id],
        )
        .map_err(|e| EngineError::Database(format!("clear embeddings: {e}")))?;
        tx.execute(
            "DELETE FROM fts_documents WHERE video_id = ?1 AND tenant_id = ?2",
            params![record.video_id, tenant_id],
        )
        .map_err(|e| EngineError::Database(format!("clear fts: {e}")))?;
        tx.execute(
            "DELETE FROM retrieval_documents WHERE video_id = ?1 AND tenant_id = ?2",
            params![record.video_id, tenant_id],
        )
        .map_err(|e| EngineError::Database(format!("clear retrieval_documents: {e}")))?;

        for seg in &record.segments {
            let ocr_json = serde_json::to_string(&seg.ocr_text).unwrap_or_else(|_| "[]".into());
            let ev_json = serde_json::to_string(&seg.evidence_ids).unwrap_or_else(|_| "[]".into());
            tx.execute(
                "INSERT INTO segments (video_id, segment_id, start_ms, end_ms, transcript, ocr_text_json, visual_description, evidence_ids_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    record.video_id,
                    seg.segment_id,
                    seg.start_ms as i64,
                    seg.end_ms as i64,
                    seg.transcript,
                    ocr_json,
                    seg.visual_description,
                    ev_json
                ],
            )
            .map_err(|e| EngineError::Database(format!("insert segment: {e}")))?;

            let seg_content = format!(
                "{} {} {}",
                seg.transcript,
                seg.ocr_text.join(" "),
                seg.visual_description
            );
            if !seg_content.trim().is_empty() {
                tx.execute(
                    "INSERT INTO fts_documents (video_id, tenant_id, doc_type, source_ref, start_ms, end_ms, content)
                     VALUES (?1, ?2, 'segment', ?3, ?4, ?5, ?6)",
                    params![
                        record.video_id,
                        tenant_id,
                        seg.segment_id,
                        seg.start_ms as i64,
                        seg.end_ms as i64,
                        seg_content
                    ],
                )
                .map_err(|e| EngineError::Database(format!("insert fts segment: {e}")))?;
            }
        }

        for ev in &record.evidence {
            let mod_str = serde_json::to_value(ev.modality)
                .ok()
                .and_then(|v| v.as_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown".to_string());
            tx.execute(
                "INSERT INTO evidence (video_id, evidence_id, modality, start_ms, end_ms, text, confidence, language, frame_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    record.video_id,
                    ev.id,
                    mod_str,
                    ev.start_ms.map(|v| v as i64),
                    ev.end_ms.map(|v| v as i64),
                    ev.text,
                    ev.confidence,
                    ev.language,
                    ev.frame_id
                ],
            )
            .map_err(|e| EngineError::Database(format!("insert evidence: {e}")))?;

            if !ev.text.trim().is_empty() {
                tx.execute(
                    "INSERT INTO fts_documents (video_id, tenant_id, doc_type, source_ref, start_ms, end_ms, content)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![
                        record.video_id,
                        tenant_id,
                        mod_str,
                        ev.id,
                        ev.start_ms.map(|v| v as i64),
                        ev.end_ms.map(|v| v as i64),
                        ev.text
                    ],
                )
                .map_err(|e| EngineError::Database(format!("insert fts evidence: {e}")))?;
            }
        }

        for ent in &record.entities {
            let etype = serde_json::to_value(ent.entity_type)
                .ok()
                .and_then(|v| v.as_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "concept".to_string());
            let cert = serde_json::to_value(ent.certainty)
                .ok()
                .and_then(|v| v.as_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown".to_string());
            let norm = ent.name.trim().to_ascii_lowercase();
            let aliases_json = serde_json::to_string(&ent.aliases).unwrap_or_else(|_| "[]".into());
            let ev_json = serde_json::to_string(&ent.evidence_ids).unwrap_or_else(|_| "[]".into());

            tx.execute(
                "INSERT INTO entities (video_id, entity_type, name, normalized_name, certainty, aliases_json, evidence_ids_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![record.video_id, etype, ent.name, norm, cert, aliases_json, ev_json],
            )
            .map_err(|e| EngineError::Database(format!("insert entity: {e}")))?;

            let ent_content = format!("{} {}", ent.name, ent.aliases.join(" "));
            tx.execute(
                "INSERT INTO fts_documents (video_id, tenant_id, doc_type, source_ref, start_ms, end_ms, content)
                 VALUES (?1, ?2, 'entity', ?3, NULL, NULL, ?4)",
                params![record.video_id, tenant_id, ent.name, ent_content],
            )
            .map_err(|e| EngineError::Database(format!("insert fts entity: {e}")))?;
        }

        for kt in &record.key_takeaways {
            let kind = serde_json::to_value(kt.kind)
                .ok()
                .and_then(|v| v.as_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "uncertain".to_string());
            let ev_json = serde_json::to_string(&kt.evidence_ids).unwrap_or_else(|_| "[]".into());
            tx.execute(
                "INSERT INTO claims (video_id, claim_type, text, kind, evidence_ids_json)
                 VALUES (?1, 'key_takeaway', ?2, ?3, ?4)",
                params![record.video_id, kt.text, kind, ev_json],
            )
            .map_err(|e| EngineError::Database(format!("insert claim: {e}")))?;
        }

        if !record.summary.trim().is_empty() || record.title.is_some() {
            let sum_text = format!(
                "{} {} {}",
                record.title.as_deref().unwrap_or(""),
                record.summary,
                record.topics.join(" ")
            );
            tx.execute(
                "INSERT INTO fts_documents (video_id, tenant_id, doc_type, source_ref, start_ms, end_ms, content)
                 VALUES (?1, ?2, 'summary', 'summary', NULL, NULL, ?3)",
                params![record.video_id, tenant_id, sum_text.trim()],
            )
            .map_err(|e| EngineError::Database(format!("insert fts summary: {e}")))?;
        }

        for emb in &record.embeddings {
            let blob = f32_slice_to_le_bytes(&emb.vector);
            tx.execute(
                "INSERT INTO embeddings (video_id, target_id, target_type, space, model_version, dim, start_ms, end_ms, vector_blob)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    record.video_id,
                    emb.target_id,
                    emb.target_type,
                    emb.space,
                    emb.model_version,
                    emb.vector.len() as i64,
                    emb.start_ms.map(|v| v as i64),
                    emb.end_ms.map(|v| v as i64),
                    blob
                ],
            )
            .map_err(|e| EngineError::Database(format!("insert embedding: {e}")))?;
        }

        let job_id = format!("{tenant_id}:{canonical_source_id}");
        tx.execute(
            "INSERT INTO jobs (job_id, tenant_id, canonical_source_id, recipe_fingerprint, status, attempts, error_code, error_message, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, NULL, ?6, datetime('now'))
             ON CONFLICT(tenant_id, canonical_source_id) DO UPDATE SET
               recipe_fingerprint = excluded.recipe_fingerprint,
               status = excluded.status,
               error_code = NULL,
               error_message = excluded.error_message,
               updated_at = datetime('now')",
            params![
                job_id,
                tenant_id,
                canonical_source_id,
                recipe_fingerprint,
                status_str,
                record.status_reason
            ],
        )
        .map_err(|e| EngineError::Database(format!("update job on commit: {e}")))?;

        let ret_docs = build_retrieval_documents(tenant_id, record);
        insert_retrieval_documents_tx(&tx, &ret_docs)?;
        bump_index_generation_tx(&tx)?;

        tx.commit()
            .map_err(|e| EngineError::Database(format!("commit tx: {e}")))?;
        Ok(())
    }

    pub fn get_video(&self, video_id: &str) -> Result<Option<VideoRecord>> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT record_json FROM videos WHERE video_id = ?1",
                params![video_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| EngineError::Database(format!("get_video: {e}")))?;

        match json {
            Some(j) => {
                let rec: VideoRecord = serde_json::from_str(&j)
                    .map_err(|e| EngineError::Database(format!("parse record_json: {e}")))?;
                Ok(Some(rec))
            }
            None => Ok(None),
        }
    }

    pub fn list_videos(&self, tenant_id: Option<&str>) -> Result<Vec<VideoRecord>> {
        let mut out = Vec::new();
        if let Some(tid) = tenant_id {
            let mut stmt = self
                .conn
                .prepare(
                    "SELECT v.record_json FROM videos v
                     JOIN saves s ON s.video_id = v.video_id
                     WHERE s.tenant_id = ?1
                     ORDER BY v.updated_at ASC",
                )
                .map_err(|e| EngineError::Database(format!("list_videos prepare: {e}")))?;
            let rows = stmt
                .query_map(params![tid], |r| r.get::<_, String>(0))
                .map_err(|e| EngineError::Database(format!("list_videos query: {e}")))?;
            for row in rows {
                let j = row.map_err(|e| EngineError::Database(format!("row: {e}")))?;
                let rec: VideoRecord = serde_json::from_str(&j)
                    .map_err(|e| EngineError::Database(format!("parse record: {e}")))?;
                out.push(rec);
            }
        } else {
            let mut stmt = self
                .conn
                .prepare("SELECT record_json FROM videos ORDER BY updated_at ASC")
                .map_err(|e| EngineError::Database(format!("list_videos prepare: {e}")))?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))
                .map_err(|e| EngineError::Database(format!("list_videos query: {e}")))?;
            for row in rows {
                let j = row.map_err(|e| EngineError::Database(format!("row: {e}")))?;
                let rec: VideoRecord = serde_json::from_str(&j)
                    .map_err(|e| EngineError::Database(format!("parse record: {e}")))?;
                out.push(rec);
            }
        }
        Ok(out)
    }

    pub fn get_stats(&self, tenant_id: Option<&str>) -> Result<StoreStats> {
        let mut status_counts = HashMap::new();
        let mut total_jobs = 0u64;

        let mut stmt = if tenant_id.is_some() {
            self.conn
                .prepare("SELECT status, COUNT(*) FROM jobs WHERE tenant_id = ?1 GROUP BY status")
        } else {
            self.conn
                .prepare("SELECT status, COUNT(*) FROM jobs GROUP BY status")
        }
        .map_err(|e| EngineError::Database(format!("stats jobs: {e}")))?;

        let mut rows = if let Some(tid) = tenant_id {
            stmt.query(params![tid])
        } else {
            stmt.query([])
        }
        .map_err(|e| EngineError::Database(format!("stats query: {e}")))?;

        while let Some(r) = rows
            .next()
            .map_err(|e| EngineError::Database(format!("stats row: {e}")))?
        {
            let status: String = r.get(0).map_err(|e| EngineError::Database(e.to_string()))?;
            let count: i64 = r.get(1).map_err(|e| EngineError::Database(e.to_string()))?;
            let c = count.max(0) as u64;
            total_jobs += c;
            status_counts.insert(status, c);
        }

        let count_table = |sql: &str| -> Result<u64> {
            let c: i64 = self
                .conn
                .query_row(sql, [], |r| r.get(0))
                .map_err(|e| EngineError::Database(format!("count query: {e}")))?;
            Ok(c.max(0) as u64)
        };

        Ok(StoreStats {
            db_path: self.db_path.to_string_lossy().into_owned(),
            total_jobs,
            status_counts,
            total_videos: count_table("SELECT COUNT(*) FROM videos")?,
            total_evidence: count_table("SELECT COUNT(*) FROM evidence")?,
            total_entities: count_table("SELECT COUNT(*) FROM entities")?,
            total_segments: count_table("SELECT COUNT(*) FROM segments")?,
            total_embeddings: count_table("SELECT COUNT(*) FROM embeddings")?,
        })
    }

    pub fn record_benchmark_run(
        &self,
        run_id: &str,
        profile: &str,
        device: &str,
        metrics: &serde_json::Value,
    ) -> Result<()> {
        let json = serde_json::to_string(metrics).unwrap_or_else(|_| "{}".into());
        self.conn
            .execute(
                "INSERT OR REPLACE INTO benchmark_runs (run_id, created_at, profile, device, metrics_json)
                 VALUES (?1, datetime('now'), ?2, ?3, ?4)",
                params![run_id, profile, device, json],
            )
            .map_err(|e| EngineError::Database(format!("record benchmark run: {e}")))?;
        Ok(())
    }

    pub fn get_index_generation(&self) -> u64 {
        self.conn
            .query_row(
                "SELECT value FROM index_meta WHERE key = 'index_generation'",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1)
    }

    pub fn count_tenant_videos(&self, tenant_id: &str) -> Result<(usize, usize)> {
        let indexed: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM saves s JOIN videos v ON v.video_id = s.video_id WHERE s.tenant_id = ?1 AND v.status IN ('complete', 'partial')",
                params![tenant_id],
                |r| r.get(0),
            )
            .map_err(|e| EngineError::Database(format!("count indexed: {e}")))?;
        let unresolved: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE tenant_id = ?1 AND status IN ('awaiting_media', 'failed', 'interrupted', 'queued')",
                params![tenant_id],
                |r| r.get(0),
            )
            .map_err(|e| EngineError::Database(format!("count unresolved: {e}")))?;
        Ok((indexed.max(0) as usize, unresolved.max(0) as usize))
    }

    pub fn reindex_tenant(&mut self, tenant_id: &str) -> Result<ReindexSummary> {
        let videos = self.list_videos(Some(tenant_id))?;
        let mut missing_visual = Vec::new();
        let mut total_docs = 0usize;

        let tx = self
            .conn
            .transaction()
            .map_err(|e| EngineError::Database(format!("begin reindex tx: {e}")))?;

        for rec in &videos {
            let has_visual: bool = tx
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM embeddings WHERE video_id = ?1 AND space = 'visual')",
                    params![rec.video_id],
                    |r| r.get(0),
                )
                .unwrap_or(false);
            if !has_visual {
                missing_visual.push(rec.video_id.clone());
            }

            tx.execute(
                "DELETE FROM retrieval_documents WHERE video_id = ?1 AND tenant_id = ?2",
                params![rec.video_id, tenant_id],
            )
            .map_err(|e| EngineError::Database(format!("clear retrieval_documents: {e}")))?;

            let docs = build_retrieval_documents(tenant_id, rec);
            total_docs += docs.len();
            insert_retrieval_documents_tx(&tx, &docs)?;
        }

        bump_index_generation_tx(&tx)?;
        tx.commit()
            .map_err(|e| EngineError::Database(format!("commit reindex tx: {e}")))?;

        Ok(ReindexSummary {
            tenant_id: tenant_id.to_string(),
            videos_reindexed: videos.len(),
            retrieval_docs_written: total_docs,
            missing_visual_embeddings_videos: missing_visual,
            index_generation: self.get_index_generation(),
        })
    }
}

pub fn normalize_search_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

pub fn build_retrieval_documents(
    tenant_id: &str,
    record: &VideoRecord,
) -> Vec<RetrievalDocumentRow> {
    let mut docs = Vec::new();
    let model_ver = record.model_versions.text_embedding_model.clone();

    if !record.summary.trim().is_empty() {
        let content = if record.topics.is_empty() {
            record.summary.clone()
        } else {
            format!("{} (Topics: {})", record.summary, record.topics.join(", "))
        };
        docs.push(RetrievalDocumentRow {
            doc_id: format!("{tenant_id}:{}:video_overview:summary", record.video_id),
            tenant_id: tenant_id.to_string(),
            video_id: record.video_id.clone(),
            parent_segment_id: None,
            document_kind: "video_overview".to_string(),
            modality: "summary".to_string(),
            normalized_text: normalize_search_text(&content),
            content,
            start_ms: None,
            end_ms: None,
            evidence_ids: vec![],
            source_url: record.source_url.clone(),
            certainty: "inferred".to_string(),
            model_version: model_ver.clone(),
        });
    }

    for (idx, ent) in record.entities.iter().enumerate() {
        let etype = serde_json::to_value(ent.entity_type)
            .ok()
            .and_then(|v| v.as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| "concept".to_string());
        let cert = serde_json::to_value(ent.certainty)
            .ok()
            .and_then(|v| v.as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| "unknown".to_string());
        let alias_str = if ent.aliases.is_empty() {
            String::new()
        } else {
            format!(" (aliases: {})", ent.aliases.join(", "))
        };
        let content = format!("[{etype}] {}{alias_str}", ent.name);
        docs.push(RetrievalDocumentRow {
            doc_id: format!("{tenant_id}:{}:entity_fact:{idx}", record.video_id),
            tenant_id: tenant_id.to_string(),
            video_id: record.video_id.clone(),
            parent_segment_id: None,
            document_kind: "entity_fact".to_string(),
            modality: "entity".to_string(),
            normalized_text: normalize_search_text(&content),
            content,
            start_ms: None,
            end_ms: None,
            evidence_ids: ent.evidence_ids.clone(),
            source_url: record.source_url.clone(),
            certainty: cert,
            model_version: model_ver.clone(),
        });
    }

    // Merge short adjacent segments (~< 5s or < 40 words) up to ~15s while keeping exact evidence_ids
    let mut merged_idx = 0usize;
    let mut i = 0usize;
    while i < record.segments.len() {
        let first = &record.segments[i];
        let start_ms = first.start_ms;
        let mut end_ms = first.end_ms;
        let mut transcripts = Vec::new();
        let mut visual_descs = Vec::new();
        let mut ocr_items = Vec::new();
        let mut ev_ids = Vec::new();

        let mut j = i;
        while j < record.segments.len() {
            let s = &record.segments[j];
            if j > i && (s.end_ms.saturating_sub(start_ms) > 15_000) {
                break;
            }
            end_ms = end_ms.max(s.end_ms);
            if !s.transcript.trim().is_empty() {
                transcripts.push(s.transcript.trim().to_string());
            }
            if !s.visual_description.trim().is_empty() {
                visual_descs.push(s.visual_description.trim().to_string());
            }
            for o in &s.ocr_text {
                if !o.trim().is_empty() && !ocr_items.contains(o) {
                    ocr_items.push(o.clone());
                }
            }
            for eid in &s.evidence_ids {
                if !ev_ids.contains(eid) {
                    ev_ids.push(eid.clone());
                }
            }
            j += 1;
            let word_count: usize = transcripts
                .iter()
                .map(|t| t.split_whitespace().count())
                .sum();
            if end_ms.saturating_sub(start_ms) >= 5_000 && word_count >= 40 {
                break;
            }
        }

        let mut parts = Vec::new();
        if !transcripts.is_empty() {
            parts.push(format!("Speech: {}", transcripts.join(" ")));
        }
        if !ocr_items.is_empty() {
            parts.push(format!("OCR: {}", ocr_items.join(" | ")));
        }
        if !visual_descs.is_empty() {
            parts.push(format!("Visual: {}", visual_descs.join("; ")));
        }
        let fused = parts.join(" ");
        if !fused.trim().is_empty() {
            docs.push(RetrievalDocumentRow {
                doc_id: format!(
                    "{tenant_id}:{}:segment_fused:m{merged_idx}",
                    record.video_id
                ),
                tenant_id: tenant_id.to_string(),
                video_id: record.video_id.clone(),
                parent_segment_id: Some(first.segment_id.clone()),
                document_kind: "segment_fused".to_string(),
                modality: "fused".to_string(),
                normalized_text: normalize_search_text(&fused),
                content: fused,
                start_ms: Some(start_ms),
                end_ms: Some(end_ms),
                evidence_ids: ev_ids.clone(),
                source_url: record.source_url.clone(),
                certainty: "observed".to_string(),
                model_version: model_ver.clone(),
            });
        }

        if !ocr_items.is_empty() {
            let ocr_content = ocr_items.join(" | ");
            docs.push(RetrievalDocumentRow {
                doc_id: format!("{tenant_id}:{}:segment_ocr:m{merged_idx}", record.video_id),
                tenant_id: tenant_id.to_string(),
                video_id: record.video_id.clone(),
                parent_segment_id: Some(first.segment_id.clone()),
                document_kind: "segment_ocr".to_string(),
                modality: "ocr".to_string(),
                normalized_text: normalize_search_text(&ocr_content),
                content: ocr_content,
                start_ms: Some(start_ms),
                end_ms: Some(end_ms),
                evidence_ids: ev_ids,
                source_url: record.source_url.clone(),
                certainty: "observed".to_string(),
                model_version: model_ver.clone(),
            });
        }

        merged_idx += 1;
        i = j;
    }

    docs
}

fn insert_retrieval_documents_tx(
    tx: &rusqlite::Transaction<'_>,
    docs: &[RetrievalDocumentRow],
) -> Result<()> {
    let mut stmt = tx
        .prepare(
            "INSERT OR REPLACE INTO retrieval_documents (
                doc_id, tenant_id, video_id, parent_segment_id, document_kind, modality,
                content, normalized_text, start_ms, end_ms, evidence_ids_json, source_url,
                certainty, index_version, model_version, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, 1, ?14, datetime('now'))",
        )
        .map_err(|e| EngineError::Database(format!("prepare retrieval_doc insert: {e}")))?;

    for d in docs {
        let ev_json = serde_json::to_string(&d.evidence_ids).unwrap_or_else(|_| "[]".into());
        stmt.execute(params![
            d.doc_id,
            d.tenant_id,
            d.video_id,
            d.parent_segment_id,
            d.document_kind,
            d.modality,
            d.content,
            d.normalized_text,
            d.start_ms.map(|v| v as i64),
            d.end_ms.map(|v| v as i64),
            ev_json,
            d.source_url,
            d.certainty,
            d.model_version,
        ])
        .map_err(|e| EngineError::Database(format!("insert retrieval_doc: {e}")))?;
    }
    Ok(())
}

fn bump_index_generation_tx(tx: &rusqlite::Transaction<'_>) -> Result<()> {
    tx.execute(
        "INSERT INTO index_meta(key, value) VALUES ('index_generation', '2')
         ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)",
        [],
    )
    .map_err(|e| EngineError::Database(format!("bump index_generation: {e}")))?;
    Ok(())
}

pub fn f32_slice_to_le_bytes(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn le_bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(EngineError::Database(format!(
            "invalid embedding blob length {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        CoverageReport, EmbeddingRecord, ModalityStatuses, ModelVersions, VideoMetrics,
        SCHEMA_VERSION,
    };

    #[test]
    fn store_commit_resume_and_tenant_isolation() {
        let mut store = SqliteStore::open_in_memory().unwrap();
        store
            .upsert_source(
                "src_1",
                Some("https://www.instagram.com/reel/1/"),
                Some("instagram"),
                Some("1"),
                None,
            )
            .unwrap();

        let rec = VideoRecord {
            video_id: "vid_1".to_string(),
            schema_version: SCHEMA_VERSION,
            source_url: Some("https://www.instagram.com/reel/1/".to_string()),
            platform: Some("instagram".to_string()),
            source_id: Some("1".to_string()),
            title: None,
            content_hash: Some("hash1".to_string()),
            duration_ms: 15000,
            status: VideoStatus::Complete,
            status_reason: None,
            language: Some("en".to_string()),
            modality_statuses: ModalityStatuses::default(),
            summary: "Green jacket review".to_string(),
            topics: vec!["fashion".to_string()],
            key_takeaways: vec![],
            entities: vec![],
            segments: vec![],
            instructions: vec![],
            recommendations: vec![],
            evidence: vec![],
            uncertainties: vec![],
            coverage: CoverageReport::default(),
            model_versions: ModelVersions::default(),
            metrics: VideoMetrics::default(),
            embeddings: vec![EmbeddingRecord {
                target_id: "summary".to_string(),
                target_type: "summary".to_string(),
                space: "text".to_string(),
                model_version: "smoke-v1".to_string(),
                start_ms: None,
                end_ms: None,
                vector: vec![0.1, 0.2, 0.3, 0.4],
            }],
        };

        store
            .commit_video_record("tenant_a", "src_1", "v1:smoke:cpu", &rec)
            .unwrap();

        let d_skip = store
            .check_job_decision("tenant_a", "src_1", "v1:smoke:cpu", true, false, false)
            .unwrap();
        assert!(d_skip.skip);

        let d_other_tenant = store
            .check_job_decision("tenant_b", "src_1", "v1:smoke:cpu", true, false, false)
            .unwrap();
        assert!(!d_other_tenant.skip);

        assert_eq!(store.list_videos(Some("tenant_a")).unwrap().len(), 1);
        assert_eq!(store.list_videos(Some("tenant_b")).unwrap().len(), 0);
    }

    #[test]
    fn retry_failed_retries_awaiting_media_and_export_creates_zip() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteStore::open(dir.path()).unwrap();
        store
            .upsert_source(
                "src_aw",
                Some("https://www.instagram.com/reel/AW/"),
                Some("instagram"),
                Some("AW"),
                None,
            )
            .unwrap();
        store
            .record_job_status(
                "t1",
                "src_aw",
                "v1:local:cuda",
                VideoStatus::AwaitingMedia,
                Some("authorization_required"),
                Some("awaiting"),
                true,
            )
            .unwrap();

        let skip_without_retry = store
            .check_job_decision("t1", "src_aw", "v1:local:cuda", true, false, false)
            .unwrap();
        assert!(skip_without_retry.skip);

        let retry_with_flag = store
            .check_job_decision("t1", "src_aw", "v1:local:cuda", true, true, false)
            .unwrap();
        assert!(!retry_with_flag.skip);

        let summary =
            crate::export::export_snapshot_and_reports(&store, dir.path(), Some("t1")).unwrap();
        assert!(Path::new(&summary.snapshot_db).exists());
        assert!(Path::new(&summary.export_zip).exists());
    }
}
