"""Download the local Qwen3-VL runtime and weights. No API key is used."""

from __future__ import annotations

import os
import shutil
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
HF_BASE = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main"

FILES = {
    "Qwen3VL-2B-Instruct-Q8_0.gguf": f"{HF_BASE}/Qwen3VL-2B-Instruct-Q8_0.gguf",
    "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf": f"{HF_BASE}/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
}


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)

    if not _has_llama_binary():
        cuda = _nvidia_present()
        if cuda:
            _download_and_extract(f"{LLAMA_BASE}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip", "llama-cuda.zip")
            _download_and_extract(f"{LLAMA_BASE}/cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart.zip")
        else:
            _download_and_extract(f"{LLAMA_BASE}/llama-{LLAMA_TAG}-bin-win-cpu-x64.zip", "llama-cpu.zip")
        if not _has_llama_binary():
            print("llama-server.exe was not found after extracting the runtime.", file=sys.stderr)
            return 1

    for name, url in FILES.items():
        dest = MODELS_DIR / name
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            print(f"Already present: {name}")
            continue
        _download_file(url, dest)

    print("Local Qwen3-VL files are ready.")
    return 0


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
