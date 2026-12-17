"""Math OCR: local Qwen3-VL page transcription, with Pix2Text fallback."""

from __future__ import annotations

import base64
import io
import os
import random
import re
import threading
import time
from typing import Any

import requests
from PIL import Image, ImageOps, ImageFilter, ImageEnhance

try:
    from local_vlm import available as vlm_available
    from local_vlm import recognize_image as vlm_recognize
    from local_vlm import status as vlm_status
    from page_clean import clean_page
except ImportError:
    from backend.local_vlm import available as vlm_available
    from backend.local_vlm import recognize_image as vlm_recognize
    from backend.local_vlm import status as vlm_status
    from backend.page_clean import clean_page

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


def _cloud_allowed() -> bool:
    return os.environ.get("MATH_OCR_ALLOW_CLOUD", "").strip() in {"1", "true", "yes"}


def vision_availability() -> dict[str, bool]:
    if not _cloud_allowed():
        return {"gemini": False, "openai": False}
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "openai": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
    }


def local_status() -> dict[str, Any]:
    vlm = vlm_status()
    return {
        "engine": "qwen3-vl" if vlm.get("files_ready") and vlm.get("runtime_ready") else "pix2text",
        "ready": _local_ready or bool(vlm.get("ready")),
        "error": _p2t_error or vlm.get("error"),
        "importable": _pix2text_importable(),
        "vlm": vlm,
        "pix2text_ready": _local_ready,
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


def recognize(image: Image.Image, engine: str = "auto", tidy: bool = True) -> dict[str, Any]:
    engine = (engine or "auto").strip().lower()
    if engine not in {"auto", "local", "vlm", "pix2text", "gemini", "openai"}:
        raise ValueError("Unknown OCR engine.")

    available = vision_availability()
    chosen = engine
    if engine in {"auto", "local"}:
        chosen = "vlm" if vlm_available() else "pix2text"

    if chosen == "gemini":
        if not available["gemini"]:
            raise RuntimeError("Cloud OCR is disabled. This app reads notes with the local vision model.")
        latex = _gemini_ocr(image)
        return _result(latex, "gemini")
    if chosen == "openai":
        if not available["openai"]:
            raise RuntimeError("Cloud OCR is disabled. This app reads notes with the local vision model.")
        latex = _openai_ocr(image)
        return _result(latex, "openai")
    # Local engines read a cleaned scan: paper only, flat lighting, and no
    # show-through from the back of the sheet (which they would transcribe).
    image = clean_page(image)
    if chosen == "vlm":
        try:
            # The cleaned page is already a flat black-on-white scan; sharpening it
            # again would bring back faint show-through.
            latex = fix_symbol_lookalikes(vlm_recognize(image, tidy=tidy))
            result = _result(latex, vlm_status()["engine"])
            # Formula OCR only helps on a single cropped equation; on a full page it
            # takes over a minute and is never picked, so skip it there.
            formula = ""
            if _could_be_single_formula(image, result["latex"]):
                formula = _single_formula_fallback(image)
            if formula and _prefer_formula_ocr(image, result["latex"], formula):
                picked = _result(formula, "pix2text")
                picked["warning"] = "A single equation was read with local formula OCR."
                return picked
            if result["empty"]:
                fallback = _result(_local_ocr(image), "pix2text")
                if not fallback["empty"]:
                    fallback["warning"] = (
                        "The local vision model found no text, so Pix2Text was used instead."
                    )
                    return fallback
            return result
        except RuntimeError as exc:
            latex = _local_ocr(image)
            result = _result(latex, "pix2text")
            result["warning"] = (
                "The local vision model could not finish, so Pix2Text was used instead. "
                + _safe_error(exc)
            )
            return result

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

    # Full notebook pages need layout-aware mixed OCR. A single cropped equation
    # still benefits from formula-only recognition.
    mixed_text = ""
    try:
        mixed = p2t.recognize_text_formula(prepared, resized_shape=1280, return_text=True)
        mixed_text = _coerce_latex(mixed)
    except Exception as exc:
        errors.append(_safe_error(exc))

    formula_text = ""
    try:
        formula = p2t.recognize_formula(prepared)
        formula_text = _wrap_display(_coerce_latex(formula))
    except Exception as exc:
        errors.append(_safe_error(exc))

    if mixed_text.strip() and (not formula_text.strip() or _looks_richer(mixed_text, formula_text)):
        text = mixed_text
    else:
        text = formula_text or mixed_text

    if not text.strip() and errors:
        raise RuntimeError("Local OCR failed: " + " | ".join(errors[:2]))
    return text


def _single_formula_fallback(image: Image.Image) -> str:
    width, height = image.size
    # A wide notebook spread is a full page, not one cropped equation.
    if width >= 900 and width > int(height * 1.25):
        return ""
    try:
        p2t = _load_pix2text()
        formula = _wrap_display(_coerce_latex(p2t.recognize_formula(preprocess_image(image))))
    except Exception:
        return ""
    if _ocr_score(formula) < 3:
        return ""
    return formula


def _could_be_single_formula(image: Image.Image, vlm_latex: str) -> bool:
    width, height = image.size
    if width * height <= 700_000:
        return True
    vlm_blocks = [block for block in (vlm_latex or "").split("$$") if block.strip()]
    return len(vlm_blocks) <= 2


def _prefer_formula_ocr(image: Image.Image, vlm_latex: str, formula: str) -> bool:
    if not formula.strip():
        return False
    width, height = image.size
    # Small images are usually one cropped equation, where formula OCR is stronger.
    if width * height <= 700_000:
        return True
    vlm_blocks = [block for block in (vlm_latex or "").split("$$") if block.strip()]
    return len(vlm_blocks) <= 2 and _ocr_score(formula) >= _ocr_score(vlm_latex)


def _ocr_score(text: str) -> int:
    value = (text or "").strip()
    if not value:
        return -1
    score = value.count("\\")
    if value.count("{") != value.count("}"):
        score -= 6
    if re.search(r"[\u4e00-\u9fff]", value):
        score -= 20
    for token in ("\\frac", "\\int", "\\lim", "\\sin", "\\cos", "\\sum"):
        score += 2 * value.count(token)
    blocks = [block.strip() for block in value.split("\n\n") if block.strip()]
    if len(blocks) != len(set(blocks)):
        score -= 8
    return score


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
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    response = _gemini_post(url, key, payload)
    data = response.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini returned an unexpected response.") from exc
    return text


def _gemini_post(url: str, key: str, payload: dict[str, Any]) -> requests.Response:
    last_error = "Gemini OCR request failed."
    for attempt in range(4):
        response = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            json=payload,
            timeout=90,
        )
        if response.status_code < 400:
            return response
        last_error = _gemini_error_message(response)
        if response.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
            raise RuntimeError(last_error)
        time.sleep((2 ** attempt) + random.uniform(0, 0.4))
    raise RuntimeError(last_error)


def _gemini_error_message(response: requests.Response) -> str:
    detail = ""
    try:
        detail = str(response.json().get("error", {}).get("message") or "")
    except Exception:
        detail = ""
    detail = re.sub(r"(key|token|authorization)[=: ]+\S+", r"\1=<redacted>", detail, flags=re.I)
    if response.status_code == 503:
        return "Gemini is temporarily overloaded (503). Retry in a moment."
    if detail:
        return f"Gemini OCR request failed ({response.status_code}): {detail[:180]}"
    return f"Gemini OCR request failed ({response.status_code})."


def _is_transient_gemini_error(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ("503", "429", "overloaded", "unavailable", "timeout"))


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
    cleaned = re.sub(
        r"\\begin\{(equation\*?|align\*?|displaymath)\}([\s\S]*?)\\end\{\1\}",
        lambda match: "$$\n" + match.group(2).strip() + "\n$$",
        cleaned,
    )
    cleaned = re.sub(r"\\begin\{(center|flushleft|flushright)\}", "", cleaned)
    cleaned = re.sub(r"\\end\{(center|flushleft|flushright)\}", "", cleaned)
    cleaned = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\(begin|end)\{(itemize|enumerate|description)\}[ \t]*\n?", "", cleaned)
    cleaned = re.sub(r"(?m)^[ \t]*\\item(\[[^\]]*\])?[ \t]*", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# Small local vision models often misread a handwritten lambda as xi, zeta or
# omega, and inside a formula as a plain letter (t, s) or even "2\pi".
_ALWAYS_LAMBDA = ("xi", "zeta")
_LAMBDA_IF_PRESENT = ("omega",)
_MATH_BLOCK = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$")


def fix_symbol_lookalikes(text: str) -> str:
    """Rewrite common lambda misreads so the page uses one transform variable."""
    if not text or os.environ.get("MATH_OCR_FIX_LAMBDA", "1").strip() in {"0", "false", "no"}:
        return text or ""
    out = text.replace("\u03be", "\\lambda ").replace("\u03b6", "\\lambda ").replace("\u03bb", "\\lambda ")
    for name in _ALWAYS_LAMBDA:
        out = re.sub(r"\\" + name + r"(?![a-zA-Z])", r"\\lambda", out)
    if "\\lambda" not in out:
        return out
    for name in _LAMBDA_IF_PRESENT:
        out = re.sub(r"\\" + name + r"(?![a-zA-Z])", r"\\lambda", out)
    return _MATH_BLOCK.sub(lambda m: _fix_lambda_block(m.group(0)), out)


def _fix_lambda_block(block: str) -> str:
    # e^{-i2\pi x} where the page means e^{-i\lambda x}
    block = re.sub(
        r"e\^\{\s*([+-]?)\s*i\s*2\s*\\pi\s*x\s*\}",
        lambda m: "e^{" + m.group(1) + "i\\lambda x}",
        block,
    )
    # \sin tx dt  /  \cos sx d\lambda: a lone letter standing in for lambda.
    trig = re.search(r"\\(?:sin|cos)\s*([a-wyz])\s*x", block)
    if not trig:
        return block
    var = trig.group(1)
    block = re.sub(r"(\\(?:sin|cos))\s*" + var + r"\s*x", r"\1\\lambda x", block)
    # Only rename the integration variable when the integral is over that letter.
    if re.search(r"d\s*" + var + r"(?![a-zA-Z])", block):
        block = re.sub(r"(?<![a-zA-Z\\])d\s*" + var + r"(?![a-zA-Z])", r"d\\lambda", block)
        block = re.sub(r"(?<=[a-zA-Z0-9])d" + var + r"(?![a-zA-Z])", r"\\,d\\lambda", block)
        block = re.sub(r"\(\s*" + var + r"\s*\)", r"(\\lambda)", block)
    return block


def _safe_error(exc: Exception) -> str:
    message = str(exc) or exc.__class__.__name__
    message = re.sub(r"(key|token|authorization)[=: ]+\S+", r"\1=<redacted>", message, flags=re.I)
    return message[:400]
