#!/usr/bin/env python3
"""Launcher forwarding CLI arguments to the compiled reel-engine binary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_JSON = REPO_ROOT / ".runtime" / "runtime.json"


def resolve_runtime() -> tuple[Path, Path, str, str]:
    bin_name = "reel-engine.exe" if sys.platform == "win32" else "reel-engine"
    default_bin = REPO_ROOT / "target" / "release" / bin_name
    default_py = (
        REPO_ROOT / ".runtime" / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    )

    binary = default_bin
    python_exe = default_py if default_py.exists() else Path(sys.executable)
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    ffprobe = shutil.which("ffprobe") or "ffprobe"

    if RUNTIME_JSON.exists():
        try:
            data = json.loads(RUNTIME_JSON.read_text(encoding="utf-8"))
            if data.get("binary") and Path(data["binary"]).exists():
                binary = Path(data["binary"])
            if data.get("python") and Path(data["python"]).exists():
                python_exe = Path(data["python"])
            if data.get("ffmpeg"):
                ffmpeg = data["ffmpeg"]
            if data.get("ffprobe"):
                ffprobe = data["ffprobe"]
        except Exception:
            pass

    return binary, python_exe, ffmpeg, ffprobe


def main() -> int:
    binary, python_exe, ffmpeg, ffprobe = resolve_runtime()
    if not binary.exists():
        print(
            f"Error: release binary not found at {binary}. Run 'python scripts/bootstrap.py --profile smoke --device cpu' first.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    env["REEL_ENGINE_PYTHON"] = str(python_exe)
    env["REEL_ENGINE_PYTHON_DIR"] = str(REPO_ROOT / "python")
    env["REEL_ENGINE_FFMPEG"] = ffmpeg
    env["REEL_ENGINE_FFPROBE"] = ffprobe
    env["HF_HOME"] = str(REPO_ROOT / ".runtime" / "cache" / "huggingface")
    env["TORCH_HOME"] = str(REPO_ROOT / ".runtime" / "cache" / "torch")

    proc = subprocess.run([str(binary), *sys.argv[1:]], env=env, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
