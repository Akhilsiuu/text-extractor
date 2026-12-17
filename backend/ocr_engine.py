"""Math OCR: local Pix2Text, with optional Gemini / GPT-4o when keys exist."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
from typing import Any

import requests
from PIL import Image, ImageOps, ImageFilter, ImageEnhance

VISION_PROMPT = (
    "Transcribe the handwritten math notes in this image into LaTeX. "
    "Return only the LaTeX source, with no markdown fences and no commentary. "
    "Use $$...$$ for display equations and $...$ for inline math. "
    "Keep short headings or prose as plain text lines. "
    "If the image has no readable math, return an empty string."
)

_p2t = None
_p2t_error: str | None = None
_p2t_lock = threading.Lock()
_local_ready = False


def vision_availability() -> dict[str, bool]:
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "openai": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
    }


def local_status() -> dict[str, Any]:
    return {
        "engine": "pix2text",
        "ready": _local_ready,
        "error": _p2t_error,
        "importable": _pix2text_importable(),
    }


def _pix2text_importable() -> bool:
    try:
        import pix2text  # noqa: F401

        return True
    except Exception:
        return False


def _load_pix2text():
    global _p2t, _p2t_error, _local_ready
    with _p2t_lock:
        if _p2t is not None:
            return _p2t
        try:
            from pix2text import Pix2Text

            device = os.environ.get("MATH_OCR_DEVICE", "cpu")
            if device not in {"cpu", "cuda", "gpu"}:
                device = "cpu"
            _p2t = Pix2Text.from_config(enable_table=False, device=device)
            _p2t_error = None
            _local_ready = True
            return _p2t
        except Exception as exc:
            _p2t = None
            _local_ready = False
            _p2t_error = _safe_error(exc)
            raise RuntimeError(
                "Local Pix2Text OCR could not start. "
                "The first run downloads model files; check network access and disk space. "
                f"Details: {_p2t_error}"
            ) from exc


def preprocess_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    elif image.mode == "L":
        image = image.convert("RGB")

    max_side = 2000
    w, h = image.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    image = ImageOps.autocontrast(image, cutoff=1)
    image = ImageEnhance.Contrast(image).enhance(1.15)
    image = image.filter(ImageFilter.SHARPEN)
    return image


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def recognize(image: Image.Image, engine: str = "auto") -> dict[str, Any]:
    engine = (engine or "auto").strip().lower()
    if engine not in {"auto", "local", "gemini", "openai"}:
        raise ValueError("Unknown OCR engine.")

    available = vision_availability()
    chosen = engine
    if engine == "auto":
        if available["gemini"]:
            chosen = "gemini"
        elif available["openai"]:
            chosen = "openai"
        else:
            chosen = "local"

    if chosen == "gemini":
        if not available["gemini"]:
            raise RuntimeError("Gemini OCR was requested, but GEMINI_API_KEY is not set.")
        latex = _gemini_ocr(image)
        return _result(latex, "gemini")
    if chosen == "openai":
        if not available["openai"]:
            raise RuntimeError("GPT-4o OCR was requested, but OPENAI_API_KEY is not set.")
        latex = _openai_ocr(image)
        return _result(latex, "openai")

    latex = _local_ocr(image)
    return _result(latex, "pix2text")


def _result(latex: str, engine: str) -> dict[str, Any]:
    cleaned = _normalize_latex(latex)
    return {
        "latex": cleaned,
        "engine": engine,
        "empty": not bool(cleaned.strip()),
    }


def _local_ocr(image: Image.Image) -> str:
    p2t = _load_pix2text()
    prepared = preprocess_image(image)

    text = ""
    errors: list[str] = []

    # Handwritten notes are often a single displayed equation. Try formula OCR first,
    # then fall back to mixed text-and-formula recognition for fuller pages.
    try:
        formula = p2t.recognize_formula(prepared)
        formula_text = _coerce_latex(formula)
        if formula_text.strip():
            text = _wrap_display(formula_text)
    except Exception as exc:
        errors.append(_safe_error(exc))

    mixed_text = ""
    try:
        mixed = p2t.recognize_text_formula(prepared, resized_shape=768, return_text=True)
        mixed_text = _coerce_latex(mixed)
    except Exception as exc:
        errors.append(_safe_error(exc))

    if mixed_text.strip() and _looks_richer(mixed_text, text):
        text = mixed_text

    if not text.strip() and errors:
        raise RuntimeError("Local OCR failed: " + " | ".join(errors[:2]))
    return text


def _looks_richer(candidate: str, current: str) -> bool:
    cand = (candidate or "").strip()
    cur = (current or "").strip()
    if not cand:
        return False
    if not cur:
        return True
    # Prefer mixed output when it recovered surrounding prose as well as math.
    return len(cand) > len(cur) + 24 and any(ch.isalpha() for ch in cand)


def _gemini_ocr(image: Image.Image) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    png = image_to_png_bytes(preprocess_image(image))
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": VISION_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": base64.b64encode(png).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    response = requests.post(
        url,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        json=payload,
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Gemini OCR request failed ({response.status_code}).")
    data = response.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini returned an unexpected response.") from exc
    return text


def _openai_ocr(image: Image.Image) -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    png = image_to_png_bytes(preprocess_image(image))
    b64 = base64.b64encode(png).decode("ascii")
    payload = {
        "model": "gpt-4o",
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ],
    }
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        json=payload,
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"OpenAI OCR request failed ({response.status_code}).")
    data = response.json()
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("OpenAI returned an unexpected response.") from exc
    return text or ""


def _coerce_latex(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "text" in value:
            kind = str(value.get("type", "")).lower()
            text = str(value.get("text") or "")
            if kind in {"isolated", "embedding", "formula", "isolated_formula"}:
                return _wrap_display(text) if kind != "embedding" else f"${text.strip('$')}$"
            return text
        if "latex" in value:
            return str(value.get("latex") or "")
        return ""
    if isinstance(value, (list, tuple)):
        chunks = [_coerce_latex(item) for item in value]
        return "\n\n".join(chunk for chunk in chunks if chunk and str(chunk).strip())
    if hasattr(value, "to_markdown"):
        try:
            return str(value.to_markdown())
        except Exception:
            return str(value)
    return str(value)


def _wrap_display(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    if stripped.startswith("$$") or stripped.startswith("\\["):
        return stripped
    return f"$$\n{stripped.strip('$')}\n$$"


def _normalize_latex(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:latex|tex)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_error(exc: Exception) -> str:
    message = str(exc) or exc.__class__.__name__
    message = re.sub(r"(key|token|authorization)[=: ]+\S+", r"\1=<redacted>", message, flags=re.I)
    return message[:400]
