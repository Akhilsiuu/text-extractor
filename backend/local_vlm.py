"""Local vision-language OCR using Qwen3-VL through llama.cpp. No cloud API."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MATH_OCR_MODELS_DIR", str(ROOT / "models"))).resolve()
LLAMA_DIR = MODELS_DIR / "llama.cpp"
LLM_CANDIDATES = (
    "Qwen3VL-2B-Instruct-Q8_0.gguf",
    "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
)
MMPROJ_CANDIDATES = (
    "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
    "mmproj-Qwen3VL-2B-Instruct-F16.gguf",
)
SERVER_HOST = "127.0.0.1"
SERVER_PORT = int(os.environ.get("MATH_OCR_VLM_PORT", "8765"))

PAGE_PROMPT = (
    "Transcribe the handwritten math notes in this image into LaTeX. "
    "Return only the transcription. Do not write a LaTeX document, preamble, "
    "markdown fence, or commentary. "
    "Use $$...$$ for display equations and $...$ for inline math. "
    "Keep headings as plain text lines. "
    "Copy each heading and equation once, from top to bottom. "
    "Use the same variables and limits that are written on the page. "
    "Stop when the page ends. "
    "If the image has no readable math, return an empty string."
)

_lock = threading.Lock()
_server_proc: subprocess.Popen[str] | None = None
_ready = False
_error: str | None = None
_cuda_cached: bool | None = None


def model_paths() -> dict[str, Path]:
    return {
        "llm": _first_existing(LLM_CANDIDATES),
        "mmproj": _first_existing(MMPROJ_CANDIDATES),
        "server": _find_binary("llama-server.exe") or _find_binary("llama-server"),
        "cli": _find_binary("llama-mtmd-cli.exe") or _find_binary("llama-mtmd-cli"),
    }


def _first_existing(names: tuple[str, ...]) -> Path:
    for name in names:
        path = MODELS_DIR / name
        if path.is_file():
            return path
    return MODELS_DIR / names[0]


def status() -> dict[str, Any]:
    paths = model_paths()
    files_ready = bool(paths["llm"] and paths["llm"].is_file() and paths["mmproj"] and paths["mmproj"].is_file())
    runtime_ready = bool(paths["server"] or paths["cli"])
    return {
        "engine": "qwen3-vl-2b",
        "ready": _ready,
        "files_ready": files_ready,
        "runtime_ready": runtime_ready,
        "error": _error,
        "device": "cuda" if _cuda_available() else "cpu",
    }


def available() -> bool:
    info = status()
    return bool(info["files_ready"] and info["runtime_ready"])


def recognize_image(image: Image.Image) -> str:
    if not available():
        raise RuntimeError(
            "Local Qwen3-VL files are missing. Run: python backend\\setup_local_vlm.py"
        )
    pages = _split_notebook_spread(image)
    chunks: list[str] = []
    for page in pages:
        text = _transcribe(page)
        if text.strip():
            chunks.append(text.strip())
    return "\n\n".join(chunks).strip()


def _transcribe(image: Image.Image) -> str:
    _ensure_server()
    png = _png_bytes(image)
    payload = {
        "temperature": 0,
        "top_k": 1,
        "top_p": 1,
        "seed": 1,
        "max_tokens": 1400,
        "repeat_penalty": 1.05,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")
                        },
                    },
                    {"type": "text", "text": PAGE_PROMPT},
                ],
            }
        ],
    }
    url = f"http://{SERVER_HOST}:{SERVER_PORT}/v1/chat/completions"
    try:
        response = requests.post(url, json=payload, timeout=180)
    except requests.RequestException as exc:
        raise RuntimeError(f"Local vision model request failed: {exc}") from exc
    if response.status_code >= 400:
        raise RuntimeError(f"Local vision model request failed ({response.status_code}).")
    try:
        data = response.json()
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Local vision model returned an unexpected response.") from exc
    return _clean_transcription(text or "")


def _ensure_server() -> None:
    global _server_proc, _ready, _error
    with _lock:
        if _server_healthy():
            _ready = True
            _error = None
            return
        paths = model_paths()
        server = paths["server"]
        if server is None:
            raise RuntimeError("llama-server was not found. Run: python backend\\setup_local_vlm.py")
        if _port_open():
            # Another process owns the port but did not answer as our server.
            raise RuntimeError(f"Port {SERVER_PORT} is busy, so the local vision model could not start.")

        ngl = "99" if _cuda_available() else "0"
        command = [
            str(server),
            "-m",
            str(paths["llm"]),
            "--mmproj",
            str(paths["mmproj"]),
            "-ngl",
            ngl,
            "-c",
            "4096",
            "-np",
            "1",
            "--host",
            SERVER_HOST,
            "--port",
            str(SERVER_PORT),
            "--no-ui",
        ]
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        log_path = MODELS_DIR / "llama-server.log"
        try:
            log_handle = open(log_path, "ab")
            _server_proc = subprocess.Popen(
                command,
                cwd=str(server.parent),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            _ready = False
            _error = str(exc)[:300]
            raise RuntimeError(f"Could not start the local vision model: {_error}") from exc

        deadline = time.time() + 120
        while time.time() < deadline:
            if _server_proc.poll() is not None:
                _ready = False
                _error = "The local vision model exited while starting."
                raise RuntimeError(_error)
            if _server_healthy():
                _ready = True
                _error = None
                return
            time.sleep(0.5)

        _ready = False
        _error = "The local vision model took too long to start."
        raise RuntimeError(_error)


def _server_healthy() -> bool:
    try:
        response = requests.get(f"http://{SERVER_HOST}:{SERVER_PORT}/health", timeout=1.5)
        return response.status_code < 500
    except requests.RequestException:
        return False


def _port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((SERVER_HOST, SERVER_PORT)) == 0


def _find_binary(name: str) -> Path | None:
    candidates = [
        LLAMA_DIR / name,
        LLAMA_DIR / "bin" / name,
    ]
    if LLAMA_DIR.is_dir():
        candidates.extend(LLAMA_DIR.rglob(name))
    for path in candidates:
        if path.is_file():
            return path
    return None


def _cuda_available() -> bool:
    global _cuda_cached
    if _cuda_cached is not None:
        return _cuda_cached
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        _cuda_cached = result.returncode == 0 and "GPU" in (result.stdout or "")
    except (OSError, subprocess.SubprocessError):
        _cuda_cached = False
    return _cuda_cached


def _split_notebook_spread(image: Image.Image) -> list[Image.Image]:
    width, height = image.size
    if width < int(height * 1.25):
        return [image]
    mid = width // 2
    overlap = max(12, width // 40)
    left = image.crop((0, 0, min(width, mid + overlap), height))
    right = image.crop((max(0, mid - overlap), 0, width, height))
    return [left, right]


def _png_bytes(image: Image.Image) -> bytes:
    prepared = image.convert("RGB")
    max_side = 1800
    width, height = prepared.size
    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        prepared = prepared.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    prepared.save(buf, format="PNG")
    return buf.getvalue()


def _clean_transcription(text: str) -> str:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    cleaned = cleaned.replace("```latex", "").replace("```tex", "").replace("```", "")
    lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped.startswith("\\documentclass") or stripped.startswith("\\usepackage"):
            continue
        if stripped.startswith("\\setlength") or stripped.startswith("\\renewcommand"):
            continue
        if stripped in {"\\begin{document}", "\\end{document}", "\\bigskip", "\\noindent"}:
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines).strip()
    return _drop_repeated_tail(cleaned)


def _drop_repeated_tail(text: str) -> str:
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    if len(blocks) < 4:
        return text.strip()
    kept: list[str] = []
    seen: dict[str, int] = {}
    for block in blocks:
        key = " ".join(block.split())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 2:
            break
        kept.append(block)
    return "\n\n".join(kept).strip()
