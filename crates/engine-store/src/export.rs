use serde::Serialize;
use std::io::Write;
use std::path::Path;

use engine_core::{EngineError, Result};

use crate::SqliteStore;

#[derive(Debug, Serialize)]
pub struct ExportSummary {
    pub export_dir: String,
    pub snapshot_db: String,
    pub results_jsonl: String,
    pub metrics_csv: String,
    pub benchmark_json: String,
    pub errors_jsonl: String,
    pub report_md: String,
    pub export_zip: String,
    pub exported_videos: usize,
    pub exported_errors: usize,
}

fn atomic_write(path: &Path, content: &str) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(content.as_bytes())?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| {
        EngineError::Io(std::io::Error::other(format!(
            "atomic persist {}: {e}",
            path.display()
        )))
    })?;
    Ok(())
}

pub fn export_snapshot_and_reports(
    store: &SqliteStore,
    output_dir: &Path,
    tenant_id: Option<&str>,
) -> Result<ExportSummary> {
    let export_dir = output_dir.join("export");
    std::fs::create_dir_all(&export_dir)?;

    // WAL checkpoint before snapshot
    let _ = store
        .connection()
        .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");

    let snapshot_db = export_dir.join("reel_engine.snapshot.sqlite3");
    if snapshot_db.exists() {
        let _ = std::fs::remove_file(&snapshot_db);
    }
    let escaped = snapshot_db.to_string_lossy().replace('\'', "''");
    store
        .connection()
        .execute_batch(&format!("VACUUM INTO '{escaped}';"))
        .map_err(|e| EngineError::Database(format!("snapshot VACUUM INTO failed: {e}")))?;

    let videos = store.list_videos(tenant_id)?;
    let mut results_buf = String::new();
    let mut metrics_buf = String::from(
        "video_id,status,duration_ms,total_wall_ms,rtf,cold_model_load_ms,local_validation_ms,sha256_ms,indexing_ms,device_used,candidate_frames,selected_frames,entities_count,evidence_count\n",
    );
    let mut wall_times: Vec<f64> = Vec::new();
    let mut rtf_values: Vec<f64> = Vec::new();

    for v in &videos {
        // Strip heavy raw embeddings from results.jsonl to keep it concise & portable
        let mut slim = v.clone();
        slim.embeddings.clear();
        let line = serde_json::to_string(&slim)
            .map_err(|e| EngineError::Database(format!("serialize export row: {e}")))?;
        results_buf.push_str(&line);
        results_buf.push('\n');

        let cold_str = v
            .metrics
            .cold_model_load_ms
            .map(|c| format!("{c:.2}"))
            .unwrap_or_else(|| "NA".to_string());
        let rtf = if v.duration_ms > 0 && v.metrics.total_wall_ms > 0.0 {
            Some(v.metrics.total_wall_ms / (v.duration_ms as f64))
        } else {
            None
        };
        let rtf_str = rtf
            .map(|r| format!("{r:.4}"))
            .unwrap_or_else(|| "NA".to_string());
        let fmt_stage = |k: &str| -> String {
            v.metrics
                .stage_durations_ms
                .get(k)
                .map(|x| format!("{x:.2}"))
                .unwrap_or_else(|| "NA".to_string())
        };
        metrics_buf.push_str(&format!(
            "{},{},{},{:.2},{},{},{},{},{},{},{},{},{},{}\n",
            v.video_id,
            v.status,
            v.duration_ms,
            v.metrics.total_wall_ms,
            rtf_str,
            cold_str,
            fmt_stage("local_validation"),
            fmt_stage("sha256"),
            fmt_stage("indexing"),
            v.metrics.device_used,
            v.coverage.candidate_frames,
            v.coverage.selected_frames,
            v.entities.len(),
            v.evidence.len()
        ));

        if v.metrics.total_wall_ms > 0.0 {
            wall_times.push(v.metrics.total_wall_ms);
            if let Some(r) = rtf {
                rtf_values.push(r);
            }
        }
    }

    let mut errors_buf = String::new();
    let mut error_count = 0usize;
    let mut stmt = store
        .connection()
        .prepare(
            "SELECT j.job_id, j.tenant_id, j.canonical_source_id, j.status, j.attempts, j.error_code, j.error_message, j.updated_at, s.source_url
             FROM jobs j
             LEFT JOIN sources s ON s.canonical_source_id = j.canonical_source_id
             WHERE j.status IN ('awaiting_media', 'failed', 'interrupted', 'unsupported_media')
             ORDER BY j.updated_at DESC",
        )
        .map_err(|e| EngineError::Database(format!("query errors: {e}")))?;
    let rows = stmt
        .query_map([], |r| {
            Ok(serde_json::json!({
                "job_id": r.get::<_, String>(0)?,
                "tenant_id": r.get::<_, String>(1)?,
                "canonical_source_id": r.get::<_, String>(2)?,
                "status": r.get::<_, String>(3)?,
                "attempts": r.get::<_, i64>(4)?,
                "error_code": r.get::<_, Option<String>>(5)?,
                "error_message": r.get::<_, Option<String>>(6)?,
                "updated_at": r.get::<_, String>(7)?,
                "source_url": r.get::<_, Option<String>>(8)?,
            }))
        })
        .map_err(|e| EngineError::Database(format!("map errors: {e}")))?;
    for row in rows {
        let obj = row.map_err(|e| EngineError::Database(e.to_string()))?;
        errors_buf.push_str(&obj.to_string());
        errors_buf.push('\n');
        error_count += 1;
    }

    wall_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    rtf_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let percentile = |sorted: &[f64], p: f64| -> Option<f64> {
        if sorted.is_empty() {
            return None;
        }
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        Some(sorted[idx.min(sorted.len() - 1)])
    };

    let stats = store.get_stats(tenant_id)?;
    let benchmark_val = serde_json::json!({
        "sample_count": videos.len(),
        "error_count": error_count,
        "status_counts": stats.status_counts,
        "wall_ms_median": percentile(&wall_times, 0.50),
        "wall_ms_p90": percentile(&wall_times, 0.90),
        "wall_ms_p95": percentile(&wall_times, 0.95),
        "rtf_median": percentile(&rtf_values, 0.50),
        "rtf_p90": percentile(&rtf_values, 0.90),
    });
    let benchmark_json_str =
        serde_json::to_string_pretty(&benchmark_val).unwrap_or_else(|_| "{}".to_string());

    let mut report_md = String::from("# Reel Memory Engine — Export Report\n\n");
    report_md.push_str(&format!("- Exported videos: {}\n", videos.len()));
    report_md.push_str(&format!(
        "- Pending/Failed/Awaiting jobs: {}\n",
        error_count
    ));
    report_md.push_str(&format!(
        "- Total evidence items: {}\n",
        stats.total_evidence
    ));
    report_md.push_str(&format!("- Total entities: {}\n\n", stats.total_entities));
    report_md.push_str("## Videos\n\n");
    for v in &videos {
        report_md.push_str(&format!(
            "- **{}** (`{}` | {} ms | synthetic={}): {}\n",
            v.video_id, v.status, v.duration_ms, v.model_versions.synthetic, v.summary
        ));
    }

    let results_path = export_dir.join("results.jsonl");
    let metrics_path = export_dir.join("metrics.csv");
    let benchmark_path = export_dir.join("benchmark.json");
    let errors_path = export_dir.join("errors.jsonl");
    let report_path = export_dir.join("report.md");

    atomic_write(&results_path, &results_buf)?;
    atomic_write(&metrics_path, &metrics_buf)?;
    atomic_write(&benchmark_path, &benchmark_json_str)?;
    atomic_write(&errors_path, &errors_buf)?;
    atomic_write(&report_path, &report_md)?;

    let export_zip = export_dir.join("reel_engine_export.zip");
    {
        let zip_file = std::fs::File::create(&export_zip)?;
        let mut zip = zip::ZipWriter::new(zip_file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for p in [
            &snapshot_db,
            &results_path,
            &metrics_path,
            &benchmark_path,
            &errors_path,
            &report_path,
        ] {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                zip.start_file(name, opts)
                    .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
                let bytes = std::fs::read(p)?;
                zip.write_all(&bytes)?;
            }
        }
        zip.finish()
            .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
    }

    Ok(ExportSummary {
        export_dir: export_dir.to_string_lossy().into_owned(),
        snapshot_db: snapshot_db.to_string_lossy().into_owned(),
        results_jsonl: results_path.to_string_lossy().into_owned(),
        metrics_csv: metrics_path.to_string_lossy().into_owned(),
        benchmark_json: benchmark_path.to_string_lossy().into_owned(),
        errors_jsonl: errors_path.to_string_lossy().into_owned(),
        report_md: report_path.to_string_lossy().into_owned(),
        export_zip: export_zip.to_string_lossy().into_owned(),
        exported_videos: videos.len(),
        exported_errors: error_count,
    })
}
