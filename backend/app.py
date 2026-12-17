"""Flask API and static host for the Math Notes app."""

from __future__ import annotations

import io
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from ocr_engine import local_status, recognize, vision_availability
from pdf_export import MAX_LATEX_CHARS, export_pdf

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")
FRONTEND_DIST = (BASE_DIR.parent / "frontend" / "dist").resolve()
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_SIDE = 8000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["JSON_SORT_KEYS"] = False


@app.after_request
def _security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(RequestEntityTooLarge)
def _too_large(_error):
    return jsonify({"error": "The image is larger than 8 MB. Please upload a smaller photo."}), 413


@app.get("/api/health")
def health():
    vision = vision_availability()
    local = local_status()
    return jsonify(
        {
            "ok": True,
            "local": local,
            "vision": vision,
            "default_engine": "local",
        }
    )


@app.post("/api/ocr")
def ocr():
    if "image" not in request.files:
        return jsonify({"error": "Choose a photo of your math notes to scan."}), 400

    upload = request.files["image"]
    if not upload or not upload.filename:
        return jsonify({"error": "Choose a photo of your math notes to scan."}), 400

    engine = (request.form.get("engine") or "auto").strip().lower()
    tidy = (request.form.get("tidy") or "1").strip().lower() not in {"0", "false", "no", "off"}
    try:
        image = _read_image(upload)
        result = recognize(image, engine=engine, tidy=tidy)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc), "ocr_failed": True}), 503
    except Exception:
        return jsonify({"error": "OCR failed while reading this image. Try a clearer photo."}), 500

    if result["empty"]:
        return jsonify(
            {
                "latex": "",
                "engine": result["engine"],
                "empty": True,
                "warning": result.get("warning")
                or "No readable math was found. Try a sharper, well-lit photo, or type the LaTeX yourself.",
            }
        )

    return jsonify(result)


@app.post("/api/export-pdf")
def export():
    payload = request.get_json(silent=True) or {}
    latex = payload.get("latex", "")
    title = payload.get("title", "Math notes")
    if not isinstance(latex, str) or not isinstance(title, str):
        return jsonify({"error": "PDF export needs LaTeX text."}), 400
    if len(latex) > MAX_LATEX_CHARS:
        return jsonify({"error": "The LaTeX source is too long to export."}), 400
    try:
        pdf_bytes = export_pdf(latex, title=title)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Could not build the PDF. Check the LaTeX and try again."}), 500

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="math-notes.pdf",
    )


@app.get("/", defaults={"path": ""})
@app.get("/<path:path>")
def spa(path: str):
    if path.startswith("api/"):
        return jsonify({"error": "Not found."}), 404
    if not FRONTEND_DIST.is_dir():
        return (
            jsonify(
                {
                    "error": "Frontend build not found. Run npm install && npm run build in the frontend folder."
                }
            ),
            503,
        )

    if path:
        requested = (FRONTEND_DIST / path).resolve()
        if FRONTEND_DIST not in requested.parents and requested != FRONTEND_DIST:
            return jsonify({"error": "Not found."}), 404
        if requested.is_file():
            return send_from_directory(FRONTEND_DIST, path)

    index = FRONTEND_DIST / "index.html"
    if not index.is_file():
        return jsonify({"error": "Frontend build is incomplete."}), 503
    return send_from_directory(FRONTEND_DIST, "index.html")


def _read_image(upload) -> Image.Image:
    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("The image is larger than 8 MB. Please upload a smaller photo.")

    try:
        probe = Image.open(io.BytesIO(raw))
        probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("That file is not a readable image. Upload a PNG, JPEG, WEBP, or GIF.") from exc

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("That file is not a readable image. Upload a PNG, JPEG, WEBP, or GIF.") from exc

    if (image.format or "").upper() not in ALLOWED_FORMATS:
        raise ValueError("Unsupported image type. Upload a PNG, JPEG, WEBP, or GIF.")
    if image.width > MAX_IMAGE_SIDE or image.height > MAX_IMAGE_SIDE:
        raise ValueError("The image dimensions are too large. Please upload a smaller photo.")
    if image.width < 8 or image.height < 8:
        raise ValueError("The image is too small to read.")
    return image.convert("RGB")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
