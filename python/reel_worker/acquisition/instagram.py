from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from reel_worker.acquisition.base import AcquisitionResult, MediaAcquisitionProvider
from reel_worker.acquisition.errors import AcquisitionError
from reel_worker.acquisition.metadata import classify_instagram_url, normalize_source_url


class InstagramAuthorizedProvider(MediaAcquisitionProvider):
    """Optional yt-dlp adapter for explicitly authorized Instagram URLs.

    Disabled by default; never bypasses authentication, private accounts,
    access controls, platform rate limits, or CAPTCHAs.
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._owned_files: list[Path] = []

    def supports(self, source: str) -> bool:
        parsed = urlparse(source)
        host = (parsed.hostname or "").lower()
        return parsed.scheme == "https" and "instagram.com" in host

    def resolve(self, source: str, authorization: Optional[str] = None) -> dict[str, Any]:
        if not self.enabled:
            raise AcquisitionError(
                "authorization_required",
                "Instagram acquisition provider is disabled; enable --instagram-provider authorized-extractor with --authorization-file",
            )
        if not authorization or not authorization.strip():
            raise AcquisitionError(
                "authorization_required",
                "Documented authorization basis is required before acquiring Instagram media",
            )
        clean_url = normalize_source_url(source)
        kind, shortcode = classify_instagram_url(clean_url)
        return {"canonical_url": clean_url, "kind": kind, "shortcode": shortcode, "basis": authorization}

    def acquire(
        self,
        source: str,
        temporary_directory: Path,
        max_bytes: int = 150 * 1024 * 1024,
        max_duration_sec: int = 180,
        authorization: Optional[str] = None,
    ) -> AcquisitionResult:
        t0 = time.monotonic()
        meta = self.resolve(source, authorization)
        clean_url = meta["canonical_url"]
        temporary_directory.mkdir(parents=True, exist_ok=True)

        try:
            import yt_dlp
        except ImportError as exc:
            raise AcquisitionError(
                "acquisition_failed",
                "yt-dlp is not installed in the worker environment",
            ) from exc

        out_tmpl = str(temporary_directory / "%(id)s.%(ext)s")
        ydl_opts: dict[str, Any] = {
            "outtmpl": out_tmpl,
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "max_filesize": max_bytes,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 1,
            "socket_timeout": 30,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(clean_url, download=False)
                if info is None:
                    raise AcquisitionError("source_unavailable", f"no metadata returned for {clean_url}")

                # Detect carousel / multi-item / static-image /p/ posts
                if "entries" in info and info["entries"] is not None:
                    entries = list(info["entries"])
                    video_entries = [e for e in entries if e and e.get("vcodec") not in (None, "none")]
                    if not video_entries:
                        raise AcquisitionError(
                            "unsupported_media_type",
                            f"Instagram post {clean_url} contains only non-video/static media",
                        )
                    if len(entries) > 1:
                        raise AcquisitionError(
                            "unsupported_media_type",
                            f"Instagram carousel post {clean_url} with multiple items is unsupported in video-only milestone",
                        )

                vcodec = info.get("vcodec")
                ext = str(info.get("ext") or "").lower()
                if vcodec == "none" or ext in ("jpg", "jpeg", "png", "webp"):
                    raise AcquisitionError(
                        "unsupported_media_type",
                        f"Instagram item {clean_url} is a static image or non-video post",
                    )

                dur = info.get("duration")
                if dur is not None and float(dur) > max_duration_sec:
                    raise AcquisitionError(
                        "invalid_media",
                        f"video duration {dur}s exceeds max_duration_sec {max_duration_sec}s",
                    )

                info_dl = ydl.extract_info(clean_url, download=True)
                filename = Path(ydl.prepare_filename(info_dl))
                mp4_candidate = filename.with_suffix(".mp4")
                final_path = mp4_candidate if mp4_candidate.exists() else filename
                if not final_path.exists():
                    raise AcquisitionError("acquisition_failed", f"downloaded file missing at {final_path}")
                self._owned_files.append(final_path)

                sha, size = self.validate(final_path, max_bytes)
                return AcquisitionResult(
                    local_path=final_path,
                    sha256_hex=sha,
                    size_bytes=size,
                    title=info_dl.get("title"),
                    source_id=info_dl.get("id") or meta.get("shortcode"),
                    acquisition_ms=(time.monotonic() - t0) * 1000.0,
                    owned_temp=True,
                )
        except AcquisitionError:
            self.cleanup()
            raise
        except Exception as exc:
            self.cleanup()
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg or "too many requests" in msg:
                raise AcquisitionError("rate_limited", f"platform rate limit for {clean_url}: {exc}") from exc
            if "401" in msg or "403" in msg or "login" in msg or "private" in msg:
                raise AcquisitionError("source_unavailable", f"access restricted or private for {clean_url}: {exc}") from exc
            if "404" in msg or "not available" in msg or "unavailable" in msg:
                raise AcquisitionError("source_unavailable", f"source unavailable for {clean_url}: {exc}") from exc
            raise AcquisitionError("acquisition_failed", f"acquisition failed for {clean_url}: {exc}") from exc

    def validate(self, media_path: Path, max_bytes: int) -> tuple[str, int]:
        h = hashlib.sha256()
        total = 0
        with media_path.open("rb") as f:
            while chunk := f.read(65536):
                total += len(chunk)
                if total > max_bytes:
                    raise AcquisitionError("invalid_media", f"media exceeds max_bytes ({total} > {max_bytes})")
                h.update(chunk)
        return h.hexdigest(), total

    def cleanup(self) -> None:
        for p in self._owned_files:
            if p.exists():
                p.unlink(missing_ok=True)
        self._owned_files.clear()
