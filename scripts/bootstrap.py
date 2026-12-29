#!/usr/bin/env python3
"""Portable stdlib bootstrap for Reel Memory Engine."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / ".runtime"
VENV_DIR = RUNTIME_DIR / "venv"
RUNTIME_JSON = RUNTIME_DIR / "runtime.json"


def venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def release_binary_path() -> Path:
    name = "reel-engine.exe" if sys.platform == "win32" else "reel-engine"
    return REPO_ROOT / "target" / "release" / name


def probe_system() -> dict:
    disk = shutil.disk_usage(REPO_ROOT)
    fts5_ok = False
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(c)")
        fts5_ok = True
        conn.close()
    except Exception:
        fts5_ok = False

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "free_disk_gb": round(disk.free / (1024**3), 2),
        "git": shutil.which("git"),
        "cargo": shutil.which("cargo"),
        "rustc": shutil.which("rustc"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "nvidia_smi": shutil.which("nvidia-smi"),
        "sqlite_fts5": fts5_ok,
    }


def run_checked(cmd: list[str], cwd: Path = REPO_ROOT) -> None:
    print(f"+ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def ensure_venv() -> Path:
    py = venv_python(VENV_DIR)
    if not py.exists():
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        run_checked([sys.executable, "-m", "venv", str(VENV_DIR)])
    return py


def install_python_deps(py: Path, profile: str, device: str) -> None:
    run_checked([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    if profile == "local" and device in ("auto", "cuda") and shutil.which("nvidia-smi"):
        # Install official PyTorch CUDA wheel when NVIDIA GPU is present
        run_checked([
            str(py),
            "-m",
            "pip",
            "install",
            "torch",
            "torchvision",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ])
    extra = profile if profile in ("smoke", "local", "hosted") else "smoke"
    run_checked([str(py), "-m", "pip", "install", "-e", f"{REPO_ROOT / 'python'}[{extra}]"])


def build_rust_release() -> Path:
    cargo = shutil.which("cargo")
    if not cargo:
        raise RuntimeError(
            "cargo not found. Install Rust via official rustup (https://rustup.rs/) in user-space."
        )
    lock_file = REPO_ROOT / "Cargo.lock"
    cmd = [cargo, "build", "--release"]
    if lock_file.exists():
        cmd.append("--locked")
    run_checked(cmd)
    bin_path = release_binary_path()
    if not bin_path.exists():
        raise RuntimeError(f"expected release binary at {bin_path} after build")
    return bin_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap Reel Memory Engine")
    parser.add_argument("--profile", choices=["smoke", "local", "hosted"], default="smoke")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--force", action="store_true", help="Reinstall deps even if runtime.json matches")
    args = parser.parse_args()

    probes = probe_system()
    print("System probes:", json.dumps(probes, indent=2))

    if not probes["ffmpeg"] or not probes["ffprobe"]:
        print("ERROR: ffmpeg and ffprobe must be on PATH.", file=sys.stderr)
        return 1

    if RUNTIME_JSON.exists() and not args.force:
        try:
            existing = json.loads(RUNTIME_JSON.read_text(encoding="utf-8"))
            if (
                existing.get("profile") == args.profile
                and existing.get("device") == args.device
                and Path(existing.get("binary", "")).exists()
                and Path(existing.get("python", "")).exists()
            ):
                print(f"Runtime already bootstrapped for {args.profile}/{args.device}. Use --force to rebuild.")
                return 0
        except Exception:
            pass

    py = ensure_venv()
    install_python_deps(py, args.profile, args.device)
    bin_path = build_rust_release()

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    runtime_cfg = {
        "profile": args.profile,
        "device": args.device,
        "binary": str(bin_path),
        "python": str(py),
        "python_dir": str(REPO_ROOT / "python"),
        "ffmpeg": probes["ffmpeg"],
        "ffprobe": probes["ffprobe"],
        "probes": probes,
    }
    RUNTIME_JSON.write_text(json.dumps(runtime_cfg, indent=2), encoding="utf-8")
    print(f"Bootstrap complete. Wrote {RUNTIME_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
