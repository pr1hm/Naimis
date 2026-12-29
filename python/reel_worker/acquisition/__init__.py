"""Modular media acquisition layer for Reel Memory Engine."""

from reel_worker.acquisition.base import AcquisitionResult, MediaAcquisitionProvider
from reel_worker.acquisition.direct_media import DirectMediaProvider
from reel_worker.acquisition.errors import AcquisitionError
from reel_worker.acquisition.instagram import InstagramAuthorizedProvider
from reel_worker.acquisition.local_media import LocalMediaProvider
from reel_worker.acquisition.metadata import classify_instagram_url, normalize_source_url

__all__ = [
    "AcquisitionError",
    "AcquisitionResult",
    "DirectMediaProvider",
    "InstagramAuthorizedProvider",
    "LocalMediaProvider",
    "MediaAcquisitionProvider",
    "classify_instagram_url",
    "normalize_source_url",
]
