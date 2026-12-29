from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DeviceCapabilities:
    requested_device: str
    resolved_device: str
    cuda_available: bool
    cuda_verified: bool
    gpu_name: Optional[str] = None
    precision: str = "fp32"
    diagnostic: Optional[str] = None


def detect_device(requested_device: str, require_cuda_for_vlm: bool = False) -> DeviceCapabilities:
    req = requested_device.lower().strip()
    if req == "cpu":
        return DeviceCapabilities(
            requested_device=req,
            resolved_device="cpu",
            cuda_available=False,
            cuda_verified=False,
            precision="fp32",
            diagnostic="cpu explicitly requested",
        )

    cuda_ok = False
    gpu_name: Optional[str] = None
    diag: Optional[str] = None

    try:
        import torch

        if torch.cuda.is_available():
            x = torch.zeros((2, 2), device="cuda")
            y = (x + 1.0).sum().item()
            if y == 4.0:
                cuda_ok = True
                gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        diag = f"CUDA probe failed: {exc}"

    if req == "cuda":
        if not cuda_ok:
            raise RuntimeError(
                f"device='cuda' requested but CUDA verification failed ({diag or 'no CUDA device'})"
            )
        return DeviceCapabilities(
            requested_device=req,
            resolved_device="cuda",
            cuda_available=True,
            cuda_verified=True,
            gpu_name=gpu_name,
            precision="bf16",
        )

    # auto
    if cuda_ok:
        return DeviceCapabilities(
            requested_device=req,
            resolved_device="cuda",
            cuda_available=True,
            cuda_verified=True,
            gpu_name=gpu_name,
            precision="bf16",
        )

    if require_cuda_for_vlm:
        diag = diag or "no verified CUDA GPU; GPU-required VLM will not run on CPU silently"

    return DeviceCapabilities(
        requested_device=req,
        resolved_device="cpu",
        cuda_available=False,
        cuda_verified=False,
        precision="fp32",
        diagnostic=diag,
    )
