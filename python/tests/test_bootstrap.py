from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

BOOTSTRAP_PATH = Path(__file__).resolve().parents[2] / "scripts" / "bootstrap.py"
SPEC = importlib.util.spec_from_file_location("bootstrap", BOOTSTRAP_PATH)
assert SPEC and SPEC.loader
bootstrap = importlib.util.module_from_spec(SPEC)
sys.modules["bootstrap"] = bootstrap
SPEC.loader.exec_module(bootstrap)


def test_python_version_compatibility_policy() -> None:
    assert bootstrap.is_supported_py((3, 12, 8))
    assert bootstrap.is_supported_py((3, 11, 9))
    assert not bootstrap.is_supported_py((3, 13, 11))
    assert not bootstrap.is_supported_py((3, 14, 0))
    assert not bootstrap.is_supported_py((3, 10, 14))


def test_blackwell_and_cuda_wheel_selection() -> None:
    blackwell = bootstrap.select_pytorch_cuda_plan(
        {
            "present": True,
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
            "compute_capability": "12.0",
            "driver_version": "570.86.16",
        }
    )
    assert blackwell["cuda_backend"] == "cu128"
    assert blackwell["is_blackwell"] is True
    assert "cu128" in (blackwell["index_url"] or "")
    assert any(p.startswith("torch==2.7") for p in blackwell["packages"])

    ada = bootstrap.select_pytorch_cuda_plan(
        {
            "present": True,
            "gpu_name": "NVIDIA RTX 4090",
            "compute_capability": "8.9",
            "driver_version": "550.54.14",
        }
    )
    assert ada["cuda_backend"] == "cu124"
    assert ada["is_blackwell"] is False

    no_gpu = bootstrap.select_pytorch_cuda_plan({"present": False})
    assert no_gpu["cuda_backend"] == "cpu"
    assert no_gpu["index_url"] is None


def test_cuda_verification_fails_when_requested_without_cuda() -> None:
    with pytest.raises(RuntimeError, match="CUDA"):
        bootstrap.verify_ml_runtime(Path(sys.executable), profile="local", device="cuda")
