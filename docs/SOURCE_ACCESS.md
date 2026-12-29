# Source Access & Safety

## Authorized Ingestion Only

- Public Instagram permalinks are treated as identifiers, **never** scraped via private endpoints, cookies, or third-party downloaders.
- Use `--manifest path/to/media.jsonl` to map permalinks to authorized `local_path` or `media_url` (one target per row; relative paths resolved relative to the manifest file).
- Optional `--instagram-provider authorized-extractor` (disabled by default) requires `--authorization-file path/to/authorization.jsonl` where every permitted `source_url` includes a non-empty `permission: "authorized"` and documented `basis`. Static-image or multi-item `/p/` posts are explicitly marked `unsupported_media` (`unsupported_media_type`).
- Unresolved Instagram permalinks receive `awaiting_media` status and an actionable message without halting other items.

## Network & Media Guards

- HTTPS only; credential-bearing URLs and non-allowlisted hosts are rejected.
- DNS resolution is verified at connection time and pinned; private, loopback, link-local, CGNAT, and cloud metadata IPs (IPv4 and IPv6) are blocked.
- Every HTTP redirect is re-validated against the allowlist and IP rules (max 3 redirects).
- Streaming downloads compute SHA-256 on the fly and abort immediately if `max_bytes` (default 150 MB) is exceeded.
- `ffprobe` validates container streams and `max_duration_sec` (default 180s).
- Job-owned temporary files are deleted via RAII (`TempMediaGuard`); local input originals are never deleted.
