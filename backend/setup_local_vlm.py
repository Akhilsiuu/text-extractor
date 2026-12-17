"""Download the local Qwen3-VL runtime and weights. No API key is used."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MATH_OCR_MODELS_DIR", str(ROOT / "models"))).resolve()
LLAMA_DIR = MODELS_DIR / "llama.cpp"
LLAMA_TAG = "b13412"
LLAMA_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
HF = "https://huggingface.co/Qwen/Qwen3-VL-{size}-Instruct-GGUF/resolve/main"

# Model weights and vision projector for each size. The size is picked from the
# GPU's memory unless --model is given.
MODELS = {
    "2b": ("Qwen3VL-2B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"),
    "4b": ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"),
    # 8-bit (8.7 GB): closest to the full model. On an 8 GB GPU part of it runs
    # on the CPU, so it is slower; 8b-q4 (5 GB) fits fully on 8 GB.
    "8b": ("Qwen3VL-8B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"),
    "8b-q4": ("Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the local OCR runtime and model.")
    parser.add_argument("--model", choices=["auto", *MODELS], default="auto",
                        help="Model size (default: pick from GPU memory)")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)

    vram_gb, compute_cap = _gpu_info()
    size = args.model if args.model != "auto" else _size_for_vram(vram_gb)
    if vram_gb:
        print(f"GPU memory: {vram_gb:.1f} GB, compute capability {compute_cap or '?'} -> Qwen3-VL-{size.upper()}")
    else:
        print(f"No NVIDIA GPU found -> Qwen3-VL-{size.upper()} on the CPU (slow)")

    if not _has_llama_binary():
        cuda = _nvidia_present()
        if cuda:
            # RTX 50-series (compute capability 12.x) needs the CUDA 13 build and a
            # recent NVIDIA driver (580 or newer); older GPUs use the CUDA 12.4 build.
            cuda_tag = "13.5" if (compute_cap or 0) >= 12.0 else "12.4"
            print(f"Using the CUDA {cuda_tag} build of llama.cpp")
            _download_and_extract(f"{LLAMA_BASE}/llama-{LLAMA_TAG}-bin-win-cuda-{cuda_tag}-x64.zip", "llama-cuda.zip")
            _download_and_extract(f"{LLAMA_BASE}/cudart-llama-bin-win-cuda-{cuda_tag}-x64.zip", "cudart.zip")
        else:
            _download_and_extract(f"{LLAMA_BASE}/llama-{LLAMA_TAG}-bin-win-cpu-x64.zip", "llama-cpu.zip")
        if not _has_llama_binary():
            print("llama-server.exe was not found after extracting the runtime.", file=sys.stderr)
            return 1

    base = HF.format(size=size.split("-")[0].upper())
    for name in MODELS[size]:
        url = f"{base}/{name}"
        dest = MODELS_DIR / name
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            print(f"Already present: {name}")
            continue
        _download_file(url, dest)

    print(f"Local Qwen3-VL-{size.upper()} files are ready.")
    return 0


def _gpu_info() -> tuple[float, float | None]:
    """Return (GPU memory in GB, compute capability) of the first NVIDIA GPU, or (0, None)."""
    if not _nvidia_present():
        return 0.0, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip().splitlines()
        mem, cap = [part.strip() for part in out[0].split(",")]
        return float(mem) / 1024, float(cap)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0, None


def _size_for_vram(vram_gb: float) -> str:
    if vram_gb >= 7.5:
        return "8b"
    if vram_gb >= 3.5:
        return "4b"
    return "2b"


def _has_llama_binary() -> bool:
    return any(LLAMA_DIR.rglob("llama-server.exe")) or any(LLAMA_DIR.rglob("llama-mtmd-cli.exe"))


def _nvidia_present() -> bool:
    return shutil.which("nvidia-smi") is not None


def _download_and_extract(url: str, zip_name: str) -> None:
    zip_path = MODELS_DIR / zip_name
    _download_file(url, zip_path)
    print(f"Extracting {zip_name}...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(LLAMA_DIR)
    zip_path.unlink(missing_ok=True)


def _download_file(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name}...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            _download_once(url, tmp)
            tmp.replace(dest)
            return
        except (requests.RequestException, OSError, RuntimeError) as exc:
            last_error = exc
            wait = min(20, 2 ** attempt)
            print(f"\nDownload interrupted ({exc}). Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Could not download {dest.name}: {last_error}")


def _download_once(url: str, tmp: Path) -> None:
    headers = {"User-Agent": "math-notes-local-ocr"}
    existing = tmp.stat().st_size if tmp.is_file() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"
    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as response:
        if response.status_code not in {200, 206}:
            raise RuntimeError(f"Download failed ({response.status_code}) for {tmp.name}.")
        mode = "ab" if response.status_code == 206 and existing else "wb"
        if mode == "wb":
            existing = 0
        total = response.headers.get("Content-Length")
        total_n = int(total) + existing if total and response.status_code == 206 else (int(total) if total else 0)
        done = existing
        with open(tmp, mode) as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total_n:
                    pct = done * 100 / total_n
                    print(f"\r  {done / 1_000_000:.1f} / {total_n / 1_000_000:.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()
        if total_n and done < total_n:
            raise RuntimeError(f"Download ended early for {tmp.name}.")


if __name__ == "__main__":
    raise SystemExit(main())
