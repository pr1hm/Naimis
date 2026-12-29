from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Optional

from reel_worker.acquisition.base import AcquisitionResult, MediaAcquisitionProvider
from reel_worker.acquisition.errors import AcquisitionError


class LocalMediaProvider(MediaAcquisitionProvider):
    def supports(self, source: str) -> bool:
        return "://" not in source

    def resolve(self, source: str, authorization: Optional[str] = None) -> dict[str, Any]:
        p = Path(source)
        if not p.exists() or not p.is_file():
            raise AcquisitionError("source_unavailable", f"local file not found: {p}")
        return {"path": str(p)}

    def acquire(
        self,
        source: str,
        temporary_directory: Path,
        max_bytes: int = 150 * 1024 * 1024,
        max_duration_sec: int = 180,
        authorization: Optional[str] = None,
    ) -> AcquisitionResult:
        t0 = time.monotonic()
        p = Path(source)
        if not p.exists() or not p.is_file():
            raise AcquisitionError("source_unavailable", f"local file not found: {p}")
        sha, size = self.validate(p, max_bytes)
        return AcquisitionResult(
            local_path=p,
            sha256_hex=sha,
            size_bytes=size,
            acquisition_ms=(time.monotonic() - t0) * 1000.0,
            owned_temp=False,
        )

    def validate(self, media_path: Path, max_bytes: int) -> tuple[str, int]:
        h = hashlib.sha256()
        total = 0
        with media_path.open("rb") as f:
            while chunk := f.read(65536):
                total += len(chunk)
                if total > max_bytes:
                    raise AcquisitionError("invalid_media", f"local file exceeds max_bytes ({total} > {max_bytes})")
                h.update(chunk)
        return h.hexdigest(), total

    def cleanup(self) -> None:
        # Never delete original user-provided local files.
        return None
