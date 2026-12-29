# Source Access & Safety

## Authorized Ingestion Only

- Public Instagram permalinks are treated as identifiers, **never** scraped via private endpoints, cookies, or third-party downloaders.
- Remote video downloading is disabled in this local testing milestone; supply authorized local video files directly in `local-videos.txt` or via `--manifest path/to/media.jsonl` (mapping `source_url` -> `local_path`).
- Git LFS pointer files (`version https://git-lfs.github.com/spec/v1`) are detected prior to decoding and reported as `lfs_object_missing`.
- Unresolved permalinks receive `awaiting_media` status (`remote_download_disabled`) without halting other items.

## Network & Media Guards

- HTTPS only; credential-bearing URLs and non-allowlisted hosts are rejected.
- DNS resolution is verified at connection time and pinned; private, loopback, link-local, CGNAT, and cloud metadata IPs (IPv4 and IPv6) are blocked.
- Every HTTP redirect is re-validated against the allowlist and IP rules (max 3 redirects).
- Streaming downloads compute SHA-256 on the fly and abort immediately if `max_bytes` (default 150 MB) is exceeded.
- `ffprobe` validates container streams and `max_duration_sec` (default 180s).
- Job-owned temporary files are deleted via RAII (`TempMediaGuard`); local input originals are never deleted.
