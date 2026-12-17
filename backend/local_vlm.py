"""Local vision-language OCR using Qwen3-VL through llama.cpp. No cloud API."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

try:
    from page_clean import find_lines
except ImportError:
    from backend.page_clean import find_lines

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("MATH_OCR_MODELS_DIR", str(ROOT / "models"))).resolve()
LLAMA_DIR = MODELS_DIR / "llama.cpp"
# Model sets, best first. The first set whose weights and vision projector are
# both on disk is used. MATH_OCR_VLM_MODEL=2b or 4b forces one set.
MODEL_SETS = (
    (
        "qwen3-vl-8b",
        ("Qwen3VL-8B-Instruct-Q8_0.gguf", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
        ("mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-8B-Instruct-F16.gguf"),
    ),
    (
        "qwen3-vl-4b",
        ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "Qwen3VL-4B-Instruct-Q8_0.gguf"),
        ("mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-4B-Instruct-F16.gguf"),
    ),
    (
        "qwen3-vl-2b",
        ("Qwen3VL-2B-Instruct-Q8_0.gguf", "Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
        ("mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-2B-Instruct-F16.gguf"),
    ),
)
SERVER_HOST = "127.0.0.1"
SERVER_PORT = int(os.environ.get("MATH_OCR_VLM_PORT", "8765"))
# Set MATH_OCR_VLM_URL (e.g. http://office-pc:8765) to use a model server that
# runs on another computer (see backend/serve_vlm.py) instead of starting one here.
REMOTE_URL = os.environ.get("MATH_OCR_VLM_URL", "").strip().rstrip("/")
BASE_URL = REMOTE_URL or f"http://{SERVER_HOST}:{SERVER_PORT}"
API_KEY = os.environ.get("MATH_OCR_VLM_KEY", "").strip()

PAGE_PROMPT = (
    "Transcribe the handwritten math notes in this image into LaTeX, exactly as written. "
    "Return only the transcription. Do not write a LaTeX document, preamble, "
    "markdown fence, or commentary. "
    "This is a copy task, not a math task: do not solve, simplify, correct, complete "
    "or continue anything, and never add a step, term or equation that is not written. "
    "If a line is unfinished on the page, leave it unfinished. "
    "Skip crossed-out writing, stray dots and smudges. "
    "Use $$...$$ for display equations, one per written line, and $...$ for inline math. "
    "Keep headings and question numbers as plain text lines, for example: 2) Curl $r$. "
    "Copy each heading and equation once, from top to bottom; "
    "short notes written to the side come after the main column. "
    "Unit vectors i, j, k written with a bar or hat can look like T, J or K: "
    "write them as \\bar{i}, \\bar{j}, \\bar{k} (or \\hat{i} if a hat is drawn). "
    "Write cos, sin, tan, log, ln and lim as \\cos, \\sin, \\tan, \\log, \\ln, \\lim. "
    "A determinant drawn with vertical bars is \\begin{vmatrix} ... \\end{vmatrix}. "
    "Use the same variables and limits that are written on the page. "
    "A handwritten lambda is written \\lambda; do not read it as \\xi, \\zeta, t, s or 2\\pi, "
    "and keep the same variable letter in every equation. "
    "Do not use itemize, enumerate or \\item. "
    "Stop when the page ends. "
    "If the image has no readable math, return an empty string."
)

LINE_PROMPT = (
    "This image is one handwritten line cut from a page of math notes. "
    "Transcribe only what is visible in this image into LaTeX, exactly as written. "
    "Return just that one line: no explanation, no markdown, and nothing that is not visible. "
    "Do not solve, simplify or continue it. "
    "If the line is a heading or label, such as 2) Curl r, return it as plain text "
    "with any math in $...$, for example: 2) Curl $r$. "
    "Otherwise return the bare LaTeX with no $ signs. "
    "Skip crossed-out marks and stray dots. "
    "Unit vectors i, j, k written with a bar or hat can look like T, J or K: "
    "write them as \\bar{i}, \\bar{j}, \\bar{k}. "
    "Write cos, sin, tan, log, ln and lim as \\cos, \\sin, \\tan, \\log, \\ln, \\lim. "
    "A determinant drawn with vertical bars is \\begin{vmatrix} ... \\end{vmatrix}."
)
REVIEW_PROMPT = (
    "The image is a page of handwritten math notes. Below it is a draft LaTeX "
    "transcription that may contain reading mistakes. Check every line of the draft "
    "against the image and return the corrected transcription.\n"
    "Rules:\n"
    "- Keep the same lines in the same order. Do not add, remove, solve, simplify or "
    "continue anything.\n"
    "- Fix symbols the draft misread, by looking at the image.\n"
    "- Where the handwriting is ambiguous, use consistent, standard textbook notation: "
    "a function's argument matches the variable it depends on (for example A(\\lambda) "
    "and B(\\lambda) when integrated with d\\lambda; f(x) inside an integral in dx), "
    "the differential matches the integration variable, the same variable keeps the same "
    "letter on every line, and a transform is written with its usual subscript "
    "(F_c for a cosine transform, F_s for a sine transform).\n"
    "- Keep accents exactly as written: a bar stays \\bar, a hat stays \\hat.\n"
    "- If something is crossed out on the page, leave it out.\n"
    "- Headings stay plain text lines; each equation stays in its own $$...$$ block.\n"
    "Return only the corrected transcription, with no commentary."
)
MAX_LINES = 60
PAGE_MAX_TOKENS = 1400
LINE_PAD = 14
# Lines are enlarged to about this height: the model reads small handwriting far better.
LINE_TARGET_HEIGHT = 200
LINE_MAX_TOKENS = 220
# How many earlier lines to show the model as context for the next line.
CONTEXT_LINES = 8

_lock = threading.Lock()
_server_proc: subprocess.Popen[str] | None = None
_ready = False
_error: str | None = None
_cuda_cached: bool | None = None


def model_paths() -> dict[str, Any]:
    name, llm, mmproj = _pick_model_set()
    return {
        "name": name,
        "llm": llm,
        "mmproj": mmproj,
        "server": _find_binary("llama-server.exe") or _find_binary("llama-server"),
        "cli": _find_binary("llama-mtmd-cli.exe") or _find_binary("llama-mtmd-cli"),
    }


def _pick_model_set() -> tuple[str, Path, Path]:
    forced = os.environ.get("MATH_OCR_VLM_MODEL", "").strip().lower()
    sets = [s for s in MODEL_SETS if not forced or s[0].endswith(forced)] or list(MODEL_SETS)
    for name, llms, projs in sets:
        llm, proj = _first_existing(llms), _first_existing(projs)
        if llm.is_file() and proj.is_file():
            return name, llm, proj
    # Nothing complete on disk: report the smallest set, which setup downloads.
    name, llms, projs = MODEL_SETS[-1]
    return name, _first_existing(llms), _first_existing(projs)


def _first_existing(names: tuple[str, ...]) -> Path:
    for name in names:
        path = MODELS_DIR / name
        if path.is_file():
            return path
    return MODELS_DIR / names[0]


def status() -> dict[str, Any]:
    if REMOTE_URL:
        reachable = _server_healthy()
        return {
            "engine": _remote_model_name() if reachable else "qwen3-vl",
            "ready": reachable,
            "files_ready": reachable,
            "runtime_ready": reachable,
            "error": None if reachable else f"The model server at {REMOTE_URL} is not reachable.",
            "device": "remote",
        }
    paths = model_paths()
    files_ready = bool(paths["llm"] and paths["llm"].is_file() and paths["mmproj"] and paths["mmproj"].is_file())
    runtime_ready = bool(paths["server"] or paths["cli"])
    return {
        "engine": paths["name"],
        "ready": _ready,
        "files_ready": files_ready,
        "runtime_ready": runtime_ready,
        "error": _error,
        "device": "cuda" if _cuda_available() else "cpu",
    }


def available() -> bool:
    info = status()
    return bool(info["files_ready"] and info["runtime_ready"])


def recognize_image(image: Image.Image, tidy: bool = True) -> str:
    if not available():
        raise RuntimeError(
            "Local Qwen3-VL files are missing. Run: python backend\\setup_local_vlm.py"
        )
    pages = _split_notebook_spread(image)
    chunks: list[str] = []
    for page in pages:
        text = _read_page(page)
        if tidy and text.strip():
            text = _review(page, text)
        if text.strip():
            chunks.append(text.strip())
    return "\n\n".join(chunks).strip()


def _read_page(page: Image.Image) -> str:
    """Read the whole page, and re-read it line by line if the model ran away.

    A full-page read keeps context (the same r in "Curl r" and in "dr/dt"),
    so it is the most accurate when it works. Its failure mode is writing far
    more than the page holds, such as solving the problem; that is detected by
    comparing against the number of written lines found on the page.
    """
    boxes = find_lines(page)
    if not boxes or len(boxes) > MAX_LINES:
        return _transcribe(page)
    budget = min(PAGE_MAX_TOKENS, 110 * len(boxes) + 200)
    text = _transcribe(page, max_tokens=budget)
    if not _ran_away(text, len(boxes)):
        return text
    return _transcribe_lines(page, boxes) or text


def _ran_away(text: str, line_count: int) -> bool:
    return _count_blocks(text) > int(line_count * 1.5) + 2


def _count_blocks(text: str) -> int:
    """Count display equations plus non-empty text lines outside them."""
    text = text or ""
    displays = re.findall(r"\$\$.*?\$\$", text, flags=re.DOTALL)
    rest = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.DOTALL)
    return len(displays) + sum(1 for line in rest.splitlines() if line.strip())


def _review(page: Image.Image, draft: str) -> str:
    """Second pass: the model checks its draft against the image and fixes notation.

    Kept only if it has about the same number of lines, so a review that
    drops or invents lines falls back to the draft.
    """
    budget = min(PAGE_MAX_TOKENS, len(draft) // 2 + 300)
    try:
        revised = _transcribe(page, prompt=REVIEW_PROMPT + "\n\nDraft:\n" + draft, max_tokens=budget)
    except RuntimeError:
        return draft
    before, after = _count_blocks(draft), _count_blocks(revised)
    if not revised.strip() or after > before + max(1, before // 4) or after < before - max(1, before // 4):
        return draft
    return revised


def _transcribe_lines(page: Image.Image, boxes: list | None = None) -> str | None:
    """Read a page one written line at a time.

    A small vision model shown a whole page tends to keep writing after the
    last real line (it "solves" the problem). Shown one line, with a short
    token budget, it can only copy what is there. Returns None when the page
    cannot be split into lines, so the caller can read it whole.
    """
    boxes = boxes if boxes is not None else find_lines(page)
    if not boxes or len(boxes) > MAX_LINES:
        return None
    out: list[str] = []
    for x0, y0, x1, y1 in boxes:
        crop = page.crop(
            (
                max(0, x0 - LINE_PAD),
                max(0, y0 - LINE_PAD),
                min(page.width, x1 + LINE_PAD),
                min(page.height, y1 + LINE_PAD),
            )
        )
        if crop.height < LINE_TARGET_HEIGHT:
            factor = min(LINE_TARGET_HEIGHT / crop.height, 1800 / crop.width)
            if factor > 1.0:
                crop = crop.resize(
                    (int(crop.width * factor), int(crop.height * factor)), Image.Resampling.LANCZOS
                )
        line = _format_line(
            _transcribe(crop, prompt=_line_prompt(out), max_tokens=LINE_MAX_TOKENS)
        )
        if line:
            out.append(line)
    return "\n\n".join(out)


def _line_prompt(previous: list[str]) -> str:
    """Add the lines read so far, so letters that look alike are read consistently."""
    if not previous:
        return LINE_PROMPT
    context = "\n".join(" ".join(p.replace("$$", "").split()) for p in previous[-CONTEXT_LINES:])
    return (
        LINE_PROMPT
        + "\n\nFor reference only, the lines above this one on the same page were read as:\n"
        + context
        + "\nDo not repeat those lines. Read the new image; where a handwritten letter is "
        "ambiguous, prefer the variable names already used above (for example r and dr, "
        "not \\tau, \\gamma, du or dl). Use t, not \\theta, if t is the variable above."
    )


def _format_line(text: str) -> str:
    """Turn one line of model output into a text line or a $$...$$ display block."""
    text = text.strip()
    if not text:
        return ""
    if "\\begin" not in text:
        # One line was asked for; anything after the first line is invented.
        text = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    for start, end in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)")):
        if text.startswith(start) and text.endswith(end) and len(text) > len(start) + len(end):
            return f"$$\n{_tidy_math(text[len(start) : -len(end)])}\n$$"
    if text.startswith("$") and text.endswith("$") and text.count("$") == 2:
        return f"$$\n{_tidy_math(text[1:-1])}\n$$"
    if "$" in text:
        return text  # a heading or sentence with inline math
    return f"$$\n{_tidy_math(text)}\n$$"


_FUNCTION_NAMES = re.compile(r"(?<![\\a-zA-Z])(sinh|cosh|tanh|sin|cos|tan|cot|sec|csc|log|ln|exp|lim)(?![a-zA-Z])")
_UNICODE_MATH = {"·": r" \cdot ", "∫": r"\int ", "×": r" \times ", "∇": r"\nabla ", "∂": r"\partial ",
                 "−": "-", "≤": r" \leq ", "≥": r" \geq ", "≠": r" \neq ", "→": r" \to ", "π": r"\pi ",
                 "θ": r"\theta ", "λ": r"\lambda ", "α": r"\alpha ", "β": r"\beta ", "²": "^2", "³": "^3"}


def _tidy_math(text: str) -> str:
    """Write function names and Unicode symbols the way LaTeX expects."""
    for char, latex in _UNICODE_MATH.items():
        text = text.replace(char, latex)
    text = _FUNCTION_NAMES.sub(r"\\\1", text)
    return re.sub(r"[ ]{2,}", " ", text).strip()


def _transcribe(image: Image.Image, prompt: str = PAGE_PROMPT, max_tokens: int = PAGE_MAX_TOKENS) -> str:
    _ensure_server()
    png = _png_bytes(image)
    payload = {
        "temperature": 0,
        "top_k": 1,
        "top_p": 1,
        "seed": 1,
        "max_tokens": max_tokens,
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
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    url = f"{BASE_URL}/v1/chat/completions"
    try:
        response = requests.post(url, json=payload, timeout=300, headers=_headers())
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


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


def _remote_model_name() -> str:
    for name in _served_model_files():
        for set_name, llms, _projs in MODEL_SETS:
            if Path(name).name in llms:
                return set_name
    return "qwen3-vl"


def _served_model_files() -> list[str]:
    try:
        data = requests.get(f"{BASE_URL}/v1/models", timeout=3, headers=_headers()).json()
    except (requests.RequestException, ValueError):
        return []
    names = [m.get("model") or m.get("name") or "" for m in data.get("models", []) or []]
    names += [m.get("id", "") for m in data.get("data", []) or []]
    return [n.replace("\\", "/") for n in names if n]


def _ensure_server() -> None:
    global _server_proc, _ready, _error
    if REMOTE_URL:
        if _server_healthy():
            _ready, _error = True, None
            return
        _ready = False
        _error = f"The model server at {REMOTE_URL} is not reachable. Is serve_vlm.py running there?"
        raise RuntimeError(_error)
    with _lock:
        paths = model_paths()
        if _server_healthy():
            if _server_model_matches(paths["llm"]):
                _ready = True
                _error = None
                return
            # A server from an earlier run still has another model loaded.
            _stop_stale_server()
        server = paths["server"]
        if server is None:
            raise RuntimeError("llama-server was not found. Run: python backend\\setup_local_vlm.py")
        if _port_open():
            # Another process owns the port but did not answer as our server.
            raise RuntimeError(f"Port {SERVER_PORT} is busy, so the local vision model could not start.")

        # Try the whole model on the GPU first; if it does not fit in VRAM, let
        # llama.cpp measure free memory and keep the rest of the model on the CPU.
        layer_options = ["99", "auto"] if _cuda_available() else ["0"]
        last_error = None
        for ngl in layer_options:
            try:
                _start_server(server, paths, ngl)
                return
            except RuntimeError as exc:
                last_error = exc
        raise last_error  # type: ignore[misc]


def _start_server(server: Path, paths: dict[str, Any], ngl: str) -> None:
    global _server_proc, _ready, _error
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
    _server_proc.kill()
    raise RuntimeError(_error)


def _server_model_matches(llm: Path) -> bool:
    return any(Path(n).name == llm.name for n in _served_model_files())


def _stop_stale_server() -> None:
    """Stop a llama-server from this app's models folder that holds the wrong model."""
    global _server_proc
    if _server_proc is not None and _server_proc.poll() is None:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _server_proc.kill()
        _server_proc = None
        return
    try:
        import psutil
    except ImportError:
        return
    for conn in psutil.net_connections(kind="tcp"):
        if conn.laddr and conn.laddr.port == SERVER_PORT and conn.status == psutil.CONN_LISTEN and conn.pid:
            try:
                proc = psutil.Process(conn.pid)
                if Path(proc.exe()).resolve().is_relative_to(LLAMA_DIR.resolve()):
                    proc.terminate()
                    proc.wait(timeout=15)
            except (psutil.Error, OSError, ValueError):
                pass
    deadline = time.time() + 10
    while time.time() < deadline and _port_open():
        time.sleep(0.3)


def _server_healthy() -> bool:
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=3 if REMOTE_URL else 1.5, headers=_headers())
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
    cleaned = _unwrap_text_blocks(cleaned)
    return _drop_repeated_tail(cleaned)


_TEXT_ONLY_BLOCK = re.compile(r"\$\$\s*\\(?:text|mathrm|textbf)\{([^{}$]*)\}\s*\$\$")


def _unwrap_text_blocks(text: str) -> str:
    """A heading wrapped as $$ \\text{Sin F.T} $$ becomes a plain text line."""
    return _TEXT_ONLY_BLOCK.sub(lambda m: m.group(1).strip(), text)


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
