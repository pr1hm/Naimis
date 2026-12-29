#!/usr/bin/env python3
"""Portable stdlib bootstrap for Reel Memory Engine (molab/Linux/Windows compatible)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import stat
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / ".runtime"
VENV_DIR = RUNTIME_DIR / "venv"
TOOLS_VENV_DIR = RUNTIME_DIR / "tools-venv"
UV_PYTHON_DIR = RUNTIME_DIR / "python"
CARGO_HOME_DIR = RUNTIME_DIR / "cargo"
RUSTUP_HOME_DIR = RUNTIME_DIR / "rustup"
CACHE_DIR = RUNTIME_DIR / "cache"
TMP_DIR = RUNTIME_DIR / "tmp"
RUNTIME_JSON = RUNTIME_DIR / "runtime.json"

SUPPORTED_PY_MINORS = {(3, 12), (3, 11)}
PREFERRED_PY_MINOR = (3, 12)


def venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def venv_bin(venv_dir: Path, name: str) -> Path:
    exe = f"{name}.exe" if sys.platform == "win32" else name
    sub = "Scripts" if sys.platform == "win32" else "bin"
    return venv_dir / sub / exe


def release_binary_path() -> Path:
    name = "reel-engine.exe" if sys.platform == "win32" else "reel-engine"
    return REPO_ROOT / "target" / "release" / name


def project_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = os.environ.copy()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    UV_PYTHON_DIR.mkdir(parents=True, exist_ok=True)

    env["PIP_CACHE_DIR"] = str(CACHE_DIR / "pip")
    env["UV_CACHE_DIR"] = str(CACHE_DIR / "uv")
    env["UV_PYTHON_INSTALL_DIR"] = str(UV_PYTHON_DIR)
    env["HF_HOME"] = str(CACHE_DIR / "huggingface")
    env["TORCH_HOME"] = str(CACHE_DIR / "torch")
    env["TMPDIR"] = str(TMP_DIR)

    cargo_bin = CARGO_HOME_DIR / "bin"
    if cargo_bin.exists():
        env["CARGO_HOME"] = str(CARGO_HOME_DIR)
        env["RUSTUP_HOME"] = str(RUSTUP_HOME_DIR)
        env["PATH"] = f"{cargo_bin}{os.pathsep}{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def run_checked(cmd: list[str], cwd: Path = REPO_ROOT, env: Optional[dict[str, str]] = None) -> None:
    print(f"+ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), env=env or project_env(), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def probe_python_version(py_exe: str | Path) -> Optional[tuple[int, int, int]]:
    try:
        proc = subprocess.run(
            [str(py_exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        parts = proc.stdout.strip().split(".")
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except Exception:
        return None


def is_supported_py(ver: Optional[tuple[int, int, int]]) -> bool:
    return ver is not None and (ver[0], ver[1]) in SUPPORTED_PY_MINORS


def select_pytorch_cuda_plan(gpu_info: dict[str, Any]) -> dict[str, Any]:
    """Select verified PyTorch CUDA wheel index based on GPU compute capability & driver."""
    if not gpu_info.get("present"):
        return {"cuda_backend": "cpu", "index_url": None, "packages": ["torch==2.6.0", "torchvision==0.21.0"]}

    cc_str = str(gpu_info.get("compute_capability") or "0.0")
    name_low = str(gpu_info.get("gpu_name") or "").lower()
    driver_str = str(gpu_info.get("driver_version") or "0")

    try:
        major_cc = int(cc_str.split(".")[0])
    except ValueError:
        major_cc = 0
    try:
        driver_major = int(driver_str.split(".")[0])
    except ValueError:
        driver_major = 0

    is_blackwell = major_cc >= 10 or any(
        tok in name_low for tok in ("blackwell", "rtx pro 6000", "b100", "b200", "5090", "5080", "5070")
    )

    if is_blackwell or driver_major >= 570:
        return {
            "cuda_backend": "cu128",
            "index_url": "https://download.pytorch.org/whl/cu128",
            "packages": ["torch==2.7.0", "torchvision==0.22.0"],
            "is_blackwell": is_blackwell,
        }
    if driver_major >= 560 or major_cc >= 9:
        return {
            "cuda_backend": "cu126",
            "index_url": "https://download.pytorch.org/whl/cu126",
            "packages": ["torch==2.6.0", "torchvision==0.21.0"],
            "is_blackwell": False,
        }
    return {
        "cuda_backend": "cu124",
        "index_url": "https://download.pytorch.org/whl/cu124",
        "packages": ["torch==2.5.1", "torchvision==0.20.1"],
        "is_blackwell": False,
    }


def detect_nvidia_gpu() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": False, "nvidia_smi": None}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"present": False, "nvidia_smi": smi, "error": proc.stderr.strip()}
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return {
            "present": True,
            "nvidia_smi": smi,
            "gpu_name": parts[0] if len(parts) > 0 else None,
            "compute_capability": parts[1] if len(parts) > 1 else None,
            "driver_version": parts[2] if len(parts) > 2 else None,
        }
    except Exception as exc:
        return {"present": False, "nvidia_smi": smi, "error": str(exc)}


def probe_system() -> dict[str, Any]:
    free_gb: Optional[float] = None
    try:
        disk = shutil.disk_usage(REPO_ROOT)
        if disk.free > 0:
            free_gb = round(disk.free / (1024**3), 2)
    except Exception:
        free_gb = None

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
        "host_python": platform.python_version(),
        "free_disk_gb_advisory": free_gb,
        "git": shutil.which("git"),
        "cargo": shutil.which("cargo"),
        "rustc": shutil.which("rustc"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "gpu": detect_nvidia_gpu(),
        "sqlite_fts5": fts5_ok,
    }


def ensure_uv() -> Path:
    system_uv = shutil.which("uv")
    if system_uv:
        return Path(system_uv)

    uv_in_tools = venv_bin(TOOLS_VENV_DIR, "uv")
    if uv_in_tools.exists():
        return uv_in_tools

    print("Provisioning uv in isolated .runtime/tools-venv (base Python untouched)...")
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    run_checked([sys.executable, "-m", "venv", str(TOOLS_VENV_DIR)])
    tools_py = venv_python(TOOLS_VENV_DIR)
    run_checked([str(tools_py), "-m", "pip", "install", "--quiet", "uv>=0.5,<0.8"])
    if not uv_in_tools.exists():
        raise RuntimeError(f"uv executable not found at {uv_in_tools} after install")
    return uv_in_tools


def find_or_provision_python(uv_exe: Path) -> tuple[str, str]:
    """Return (python_executable_or_spec, version_string) for Python 3.12 (preferred) or 3.11."""
    env = project_env()
    for target_ver in ("3.12", "3.11"):
        proc = subprocess.run(
            [str(uv_exe), "python", "find", target_ver],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            cand = proc.stdout.strip().splitlines()[0]
            ver = probe_python_version(cand)
            if is_supported_py(ver):
                return cand, f"{ver[0]}.{ver[1]}.{ver[2]}"

    print("No compatible Python 3.12/3.11 found; provisioning Python 3.12 in user-space via uv...")
    run_checked([str(uv_exe), "python", "install", "3.12"], env=env)
    proc = subprocess.run(
        [str(uv_exe), "python", "find", "3.12"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError("Failed to locate Python 3.12 after `uv python install 3.12`")
    cand = proc.stdout.strip().splitlines()[0]
    ver = probe_python_version(cand)
    if not is_supported_py(ver):
        raise RuntimeError(f"Provisioned Python {cand} has unsupported version {ver}")
    return cand, f"{ver[0]}.{ver[1]}.{ver[2]}"


def ensure_compatible_venv(uv_exe: Path) -> tuple[Path, str]:
    py = venv_python(VENV_DIR)
    if py.exists():
        ver = probe_python_version(py)
        if is_supported_py(ver):
            return py, f"{ver[0]}.{ver[1]}.{ver[2]}"
        print(
            f"Detected incompatible existing venv Python {ver} at {VENV_DIR}; "
            "safely recreating project-owned .runtime/venv..."
        )
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    py_src, ver_str = find_or_provision_python(uv_exe)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    run_checked([str(uv_exe), "venv", "--python", py_src, "--seed", str(VENV_DIR)])
    if not py.exists():
        raise RuntimeError(f"Expected venv python at {py}")
    return py, ver_str


def ensure_rust_toolchain() -> tuple[str, str, dict[str, str]]:
    """Detect cargo/rustc or provision official Rust in project-local .runtime/cargo via rustup-init."""
    env = project_env()
    cargo = shutil.which("cargo", path=env.get("PATH"))
    rustc = shutil.which("rustc", path=env.get("PATH"))

    if not cargo or not rustc:
        home_cargo = Path.home() / ".cargo" / "bin"
        if home_cargo.exists():
            env["PATH"] = f"{home_cargo}{os.pathsep}{env.get('PATH', '')}"
            cargo = shutil.which("cargo", path=env.get("PATH"))
            rustc = shutil.which("rustc", path=env.get("PATH"))

    if not cargo or not rustc:
        print("Rust/Cargo not found; provisioning official Rust toolchain in .runtime/cargo via rustup-init...")
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        CARGO_HOME_DIR.mkdir(parents=True, exist_ok=True)
        RUSTUP_HOME_DIR.mkdir(parents=True, exist_ok=True)

        arch = platform.machine().lower()
        if sys.platform == "win32":
            target = "x86_64-pc-windows-msvc"
            init_name = "rustup-init.exe"
        elif arch in ("aarch64", "arm64"):
            target = "aarch64-unknown-linux-gnu"
            init_name = "rustup-init"
        else:
            target = "x86_64-unknown-linux-gnu"
            init_name = "rustup-init"

        url = f"https://static.rust-lang.org/rustup/dist/{target}/{init_name}"
        init_path = TMP_DIR / init_name
        print(f"Downloading {url} -> {init_path}")
        urllib.request.urlretrieve(url, init_path)
        if not init_path.exists() or init_path.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded rustup-init from {url} looks invalid")
        if sys.platform != "win32":
            init_path.chmod(init_path.stat().st_mode | stat.S_IXUSR)

        rust_env = env.copy()
        rust_env["CARGO_HOME"] = str(CARGO_HOME_DIR)
        rust_env["RUSTUP_HOME"] = str(RUSTUP_HOME_DIR)
        run_checked(
            [str(init_path), "-y", "--no-modify-path", "--default-toolchain", "stable"],
            env=rust_env,
        )
        env = project_env()
        cargo = shutil.which("cargo", path=env.get("PATH"))
        rustc = shutil.which("rustc", path=env.get("PATH"))

    if not cargo or not rustc:
        raise RuntimeError("cargo/rustc still unavailable after rustup provisioning")

    rustc_ver = subprocess.run([rustc, "--version"], capture_output=True, text=True, env=env, check=True).stdout.strip()
    cargo_ver = subprocess.run([cargo, "--version"], capture_output=True, text=True, env=env, check=True).stdout.strip()
    print(f"Verified Rust: {rustc_ver} | {cargo_ver}")
    return rustc_ver, cargo_ver, env


def install_python_deps(
    uv_exe: Path,
    py: Path,
    profile: str,
    device: str,
    cuda_plan: dict[str, Any],
    install_torch: bool = True,
) -> None:
    env = project_env()
    extra = profile if profile in ("smoke", "local", "hosted") else "smoke"
    constraints = REPO_ROOT / "python" / "constraints-local.txt"

    if profile in ("local", "hosted") and install_torch:
        torch_pkgs = cuda_plan["packages"]
        torch_cmd = [str(uv_exe), "pip", "install", "--python", str(py), *torch_pkgs]
        if cuda_plan.get("index_url") and device in ("auto", "cuda"):
            torch_cmd.extend(["--index-url", cuda_plan["index_url"]])
        run_checked(torch_cmd, env=env)

    cmd = [str(uv_exe), "pip", "install", "--python", str(py)]
    if profile in ("local", "hosted") and constraints.exists():
        cmd.extend(["-c", str(constraints)])
    cmd.extend(["-e", f"{REPO_ROOT / 'python'}[{extra}]"])
    run_checked(cmd, env=env)
    # Remove deprecated yt-dlp from existing venv without rebuilding environment
    subprocess.run(
        [str(uv_exe), "pip", "uninstall", "--python", str(py), "yt-dlp"],
        env=env,
        capture_output=True,
        check=False,
    )


def verify_ml_runtime(py: Path, profile: str, device: str) -> dict[str, Any]:
    """Verify installed package versions, real CUDA tensor op, and CTranslate2 CUDA/cuDNN independently."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    probe_script = TMP_DIR / "verify_ml_runtime.py"
    probe_script.write_text(
        """
import importlib.metadata, json, sys

pkgs = [
    "pydantic", "torch", "torchvision", "transformers", "accelerate",
    "sentence-transformers", "faster-whisper", "ctranslate2",
    "onnxruntime", "rapidocr-onnxruntime", "av", "qwen-vl-utils",
]
versions = {}
for p in pkgs:
    try:
        versions[p] = importlib.metadata.version(p)
    except Exception:
        versions[p] = None

cuda_ok = False
cuda_err = None
gpu_name = None
try:
    import torch
    if torch.cuda.is_available():
        x = torch.zeros((2, 2), device="cuda")
        y = (x + 1.0).sum().item()
        if y == 4.0:
            cuda_ok = True
            gpu_name = torch.cuda.get_device_name(0)
except Exception as exc:
    cuda_err = str(exc)

ct2_cuda_count = 0
ct2_err = None
try:
    import ctranslate2
    ct2_cuda_count = ctranslate2.get_cuda_device_count()
except Exception as exc:
    ct2_err = str(exc)

print(json.dumps({
    "versions": versions,
    "torch_cuda_verified": cuda_ok,
    "torch_cuda_error": cuda_err,
    "torch_gpu_name": gpu_name,
    "ctranslate2_cuda_count": ct2_cuda_count,
    "ctranslate2_error": ct2_err,
}))
""",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run([str(py), str(probe_script)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ML runtime verification failed: {proc.stderr}")
        info = json.loads(proc.stdout.strip())
    finally:
        if probe_script.exists():
            probe_script.unlink()

    if profile == "local" and device == "cuda" and not info.get("torch_cuda_verified"):
        raise RuntimeError(
            f"device='cuda' requested, but real CUDA tensor verification failed: {info.get('torch_cuda_error')}"
        )
    return info


def build_rust_release(env: dict[str, str]) -> Path:
    cargo = shutil.which("cargo", path=env.get("PATH"))
    if not cargo:
        raise RuntimeError("cargo not found in PATH")
    lock_file = REPO_ROOT / "Cargo.lock"
    cmd = [cargo, "build", "--release"]
    if lock_file.exists():
        cmd.append("--locked")
    run_checked(cmd, env=env)
    bin_path = release_binary_path()
    if not bin_path.exists():
        raise RuntimeError(f"expected release binary at {bin_path}")
    return bin_path


def compute_rust_fingerprint() -> str:
    h = hashlib.sha256()
    for p in (REPO_ROOT / "Cargo.toml", REPO_ROOT / "Cargo.lock"):
        if p.exists():
            h.update(p.read_bytes())
    crates_dir = REPO_ROOT / "crates"
    if crates_dir.exists():
        for src in sorted(crates_dir.rglob("*")):
            if src.is_file() and src.suffix in (".rs", ".toml"):
                h.update(str(src.relative_to(REPO_ROOT)).encode("utf-8"))
                h.update(src.read_bytes())
    return h.hexdigest()[:16]


def compute_python_deps_fingerprint(profile: str) -> str:
    h = hashlib.sha256()
    h.update(profile.encode("utf-8"))
    for p in (REPO_ROOT / "python" / "pyproject.toml", REPO_ROOT / "python" / "constraints-local.txt"):
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_torch_fingerprint(profile: str, device: str, py_ver: str, cuda_plan: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"{profile}:{device}:{py_ver}:{cuda_plan['cuda_backend']}:{','.join(cuda_plan['packages'])}".encode("utf-8"))
    return h.hexdigest()[:16]


def get_git_commit() -> Optional[str]:
    git = shutil.which("git")
    if not git:
        return None
    try:
        proc = subprocess.run([git, "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap Reel Memory Engine")
    parser.add_argument("--profile", choices=["smoke", "local", "hosted"], default="smoke")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--force", action="store_true", help="Force reinstall/rebuild")
    args = parser.parse_args()

    probes = probe_system()
    print("System probes:", json.dumps(probes, indent=2))

    if not probes["ffmpeg"] or not probes["ffprobe"]:
        print("ERROR: ffmpeg and ffprobe must be on PATH.", file=sys.stderr)
        return 1

    gpu_info = probes["gpu"]
    if args.device == "cuda" and not gpu_info.get("present"):
        print("ERROR: --device cuda requested, but no NVIDIA GPU detected by nvidia-smi.", file=sys.stderr)
        return 1

    cuda_plan = select_pytorch_cuda_plan(gpu_info) if args.device != "cpu" else select_pytorch_cuda_plan({"present": False})

    uv_exe = ensure_uv()
    py, py_ver = ensure_compatible_venv(uv_exe)

    rust_fp = compute_rust_fingerprint()
    py_fp = compute_python_deps_fingerprint(args.profile)
    torch_fp = compute_torch_fingerprint(args.profile, args.device, py_ver, cuda_plan)
    combined_fp = f"{rust_fp}:{py_fp}:{torch_fp}"

    existing: dict[str, Any] = {}
    if RUNTIME_JSON.exists() and not args.force:
        try:
            existing = json.loads(RUNTIME_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    bin_exists = Path(existing.get("binary", "")).exists()
    py_valid = Path(existing.get("python", "")).exists() and is_supported_py(probe_python_version(existing["python"]))

    if existing.get("fingerprint") == combined_fp and bin_exists and py_valid:
        print(f"Runtime already bootstrapped and verified ({args.profile}/{args.device}, Python {py_ver}). Use --force to rebuild.")
        return 0

    need_rust = args.force or not bin_exists or existing.get("rust_source_fingerprint") != rust_fp
    need_py = args.force or not py_valid or existing.get("python_deps_fingerprint") != py_fp or existing.get("torch_cuda_fingerprint") != torch_fp
    need_torch = args.force or not py_valid or existing.get("torch_cuda_fingerprint") != torch_fp

    rustc_ver, cargo_ver, rust_env = ensure_rust_toolchain()
    if need_py:
        install_python_deps(uv_exe, py, args.profile, args.device, cuda_plan, install_torch=need_torch)
    ml_info = verify_ml_runtime(py, args.profile, args.device)
    bin_path = build_rust_release(rust_env) if need_rust else Path(existing["binary"])

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    runtime_cfg = {
        "fingerprint": combined_fp,
        "git_commit": get_git_commit(),
        "rust_source_fingerprint": rust_fp,
        "python_deps_fingerprint": py_fp,
        "torch_cuda_fingerprint": torch_fp,
        "profile": args.profile,
        "device": args.device,
        "python": str(py),
        "python_version": py_ver,
        "python_dir": str(REPO_ROOT / "python"),
        "binary": str(bin_path),
        "ffmpeg": probes["ffmpeg"],
        "ffprobe": probes["ffprobe"],
        "rustc_version": rustc_ver,
        "cargo_version": cargo_ver,
        "cargo_home": str(CARGO_HOME_DIR) if CARGO_HOME_DIR.exists() else None,
        "gpu": gpu_info,
        "cuda_backend": cuda_plan["cuda_backend"],
        "ml_verification": ml_info,
        "probes": probes,
    }
    RUNTIME_JSON.write_text(json.dumps(runtime_cfg, indent=2), encoding="utf-8")
    print(f"Bootstrap complete. Wrote {RUNTIME_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
