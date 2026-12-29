from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class AcquisitionResult:
    local_path: Path
    sha256_hex: str
    size_bytes: int
    title: Optional[str] = None
    source_id: Optional[str] = None
    acquisition_ms: Optional[float] = None
    owned_temp: bool = True


class MediaAcquisitionProvider(ABC):
    @abstractmethod
    def supports(self, source: str) -> bool:
        """Return True if this provider can handle the given source identifier."""

    @abstractmethod
    def resolve(self, source: str, authorization: Optional[str] = None) -> dict[str, Any]:
        """Resolve source metadata and verify authorization before downloading."""

    @abstractmethod
    def acquire(
        self,
        source: str,
        temporary_directory: Path,
        max_bytes: int = 150 * 1024 * 1024,
        max_duration_sec: int = 180,
        authorization: Optional[str] = None,
    ) -> AcquisitionResult:
        """Acquire the authorized media into temporary_directory."""

    @abstractmethod
    def validate(self, media_path: Path, max_bytes: int) -> tuple[str, int]:
        """Validate acquired file and return (sha256_hex, size_bytes)."""

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up any provider-owned temporary artifacts."""
