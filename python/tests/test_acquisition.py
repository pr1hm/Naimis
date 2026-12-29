from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from reel_worker.acquisition import (
    AcquisitionError,
    DirectMediaProvider,
    InstagramAuthorizedProvider,
    LocalMediaProvider,
    classify_instagram_url,
    normalize_source_url,
)


def test_instagram_url_normalization_and_classification() -> None:
    clean = normalize_source_url("https://www.instagram.com/reel/ABC123/?utm_source=ig_web&igsh=xyz")
    assert clean == "https://www.instagram.com/reel/ABC123/"
    kind, code = classify_instagram_url(clean)
    assert kind == "reel"
    assert code == "ABC123"

    pkind, pcode = classify_instagram_url("https://www.instagram.com/p/POST1/")
    assert pkind == "post"
    assert pcode == "POST1"


def test_instagram_provider_requires_enable_and_authorization() -> None:
    disabled = InstagramAuthorizedProvider(enabled=False)
    assert disabled.supports("https://www.instagram.com/reel/ABC123/")
    with pytest.raises(AcquisitionError) as exc:
        disabled.resolve("https://www.instagram.com/reel/ABC123/", authorization="owned")
    assert exc.value.code == "authorization_required"

    enabled = InstagramAuthorizedProvider(enabled=True)
    with pytest.raises(AcquisitionError) as exc2:
        enabled.resolve("https://www.instagram.com/reel/ABC123/", authorization="   ")
    assert exc2.value.code == "authorization_required"


def test_local_media_provider_preserves_original(tmp_path: Path) -> None:
    sample = tmp_path / "clip.mp4"
    sample.write_bytes(b"fake-mp4-bytes")
    prov = LocalMediaProvider()
    assert prov.supports(str(sample))
    res = prov.acquire(str(sample), tmp_path / "scratch")
    assert res.size_bytes == len(b"fake-mp4-bytes")
    prov.cleanup()
    assert sample.exists()  # original must never be deleted


def test_direct_media_provider_mocked_and_cleanup(tmp_path: Path) -> None:
    prov = DirectMediaProvider()
    url = "https://authorized-media.example/video.mp4"
    assert prov.supports(url)

    class FakeResp(io.BytesIO):
        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with patch("urllib.request.urlopen", return_value=FakeResp(b"mp4-payload")):
        res = prov.acquire(url, tmp_path / "scratch")
        assert res.local_path.exists()
        assert res.size_bytes == len(b"mp4-payload")
    prov.cleanup()
    assert not res.local_path.exists()


def test_instagram_unsupported_post_and_failure_via_mock_ytdlp(tmp_path: Path) -> None:
    class FakeYdl:
        def __init__(self, opts: dict) -> None:
            self.opts = opts

        def __enter__(self) -> "FakeYdl":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> dict:
            if "IMAGE" in url:
                return {"id": "IMG1", "ext": "jpg", "vcodec": "none"}
            if "CAROUSEL" in url:
                return {"id": "CAR1", "entries": [{"vcodec": "h264"}, {"vcodec": "h264"}]}
            raise RuntimeError("HTTP Error 429: Too Many Requests")

    fake_mod = types.SimpleNamespace(YoutubeDL=FakeYdl)
    prov = InstagramAuthorizedProvider(enabled=True)
    with patch.dict(sys.modules, {"yt_dlp": fake_mod}):
        with pytest.raises(AcquisitionError) as img_exc:
            prov.acquire("https://www.instagram.com/p/IMAGE/", tmp_path, authorization="owned")
        assert img_exc.value.code == "unsupported_media_type"

        with pytest.raises(AcquisitionError) as car_exc:
            prov.acquire("https://www.instagram.com/p/CAROUSEL/", tmp_path, authorization="owned")
        assert car_exc.value.code == "unsupported_media_type"

        with pytest.raises(AcquisitionError) as rate_exc:
            prov.acquire("https://www.instagram.com/reel/RATE/", tmp_path, authorization="owned")
        assert rate_exc.value.code == "rate_limited"
