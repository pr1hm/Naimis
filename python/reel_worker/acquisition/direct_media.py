from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from reel_worker.acquisition.base import AcquisitionResult, MediaAcquisitionProvider
from reel_worker.acquisition.errors import AcquisitionError


class DirectMediaProvider(MediaAcquisitionProvider):
    def __init__(self) -> None:
        self._owned_files: list[Path] = []

    def supports(self, source: str) -> bool:
        parsed = urlparse(source)
        return parsed.scheme == "https" and "instagram.com" not in (parsed.hostname or "").lower()

    def resolve(self, source: str, authorization: Optional[str] = None) -> dict[str, Any]:
        parsed = urlparse(source)
        if parsed.scheme != "https":
            raise AcquisitionError("authorization_required", "only HTTPS direct media URLs are allowed")
        return {"url": source}

    def acquire(
        self,
        source: str,
        temporary_directory: Path,
        max_bytes: int = 150 * 1024 * 1024,
        max_duration_sec: int = 180,
        authorization: Optional[str] = None,
    ) -> AcquisitionResult:
        t0 = time.monotonic()
        self.resolve(source, authorization)
        temporary_directory.mkdir(parents=True, exist_ok=True)
        dest = temporary_directory / "direct_media.mp4"
        self._owned_files.append(dest)

        h = hashlib.sha256()
        total = 0
        try:
            with urllib.request.urlopen(source, timeout=30) as resp, dest.open("wb") as out:
                while chunk := resp.read(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise AcquisitionError("invalid_media", f"media exceeds max_bytes ({total} > {max_bytes})")
                    h.update(chunk)
                    out.write(chunk)
        except AcquisitionError:
            self.cleanup()
            raise
        except Exception as exc:
            self.cleanup()
            raise AcquisitionError("acquisition_failed", f"direct media download failed: {exc}") from exc

        return AcquisitionResult(
            local_path=dest,
            sha256_hex=h.hexdigest(),
            size_bytes=total,
            acquisition_ms=(time.monotonic() - t0) * 1000.0,
            owned_temp=True,
        )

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
