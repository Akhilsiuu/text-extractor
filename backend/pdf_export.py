"""Render edited LaTeX notes to a clean PDF without a TeX installation."""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

MAX_LATEX_CHARS = 50_000
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 18 * mm


def export_pdf(latex: str, title: str = "Math notes") -> bytes:
    source = (latex or "").strip()
    if not source:
        raise ValueError("Add or extract some LaTeX before exporting a PDF.")
    if len(source) > MAX_LATEX_CHARS:
        raise ValueError("The LaTeX source is too long to export.")

    safe_title = _sanitize_title(title)
    blocks = split_blocks(source)
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setTitle(safe_title)
    pdf.setAuthor("Math Notes")

    y = _draw_header(pdf, safe_title)
    content_width = PAGE_WIDTH - 2 * MARGIN

    for block in blocks:
        if block["kind"] == "text":
            y = _draw_text_block(pdf, block["content"], y, content_width)
        else:
            y = _draw_math_block(pdf, block["content"], y, content_width, block["kind"] == "display")

    pdf.save()
    return buffer.getvalue()


def split_blocks(source: str) -> list[dict[str, str]]:
    pattern = re.compile(
        r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$(.+?)\$|\\\((.+?)\\\)",
        re.DOTALL,
    )
    blocks: list[dict[str, str]] = []
    cursor = 0
    for match in pattern.finditer(source):
        if match.start() > cursor:
            text = source[cursor : match.start()].strip()
            if text:
                blocks.append({"kind": "text", "content": text})
        display = match.group(1) if match.group(1) is not None else match.group(2)
        inline = match.group(3) if match.group(3) is not None else match.group(4)
        if display is not None:
            blocks.append({"kind": "display", "content": display.strip()})
        elif inline is not None:
            blocks.append({"kind": "inline", "content": inline.strip()})
        cursor = match.end()
    tail = source[cursor:].strip()
    if tail:
        # Bare LaTeX with no delimiters is treated as display math when it looks mathematical.
        if _looks_like_math(tail) and not blocks:
            blocks.append({"kind": "display", "content": tail})
        else:
            blocks.append({"kind": "text", "content": tail})
    if not blocks:
        blocks.append({"kind": "text", "content": source})
    return blocks


def _looks_like_math(text: str) -> bool:
    return bool(re.search(r"\\[a-zA-Z]+|[_^=]|\\frac|\\sqrt", text))


def _sanitize_title(title: str) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", title or "").strip()
    cleaned = re.sub(r"[^\w \-.,()]+", "", cleaned, flags=re.UNICODE)
    return (cleaned or "Math notes")[:80]


def _draw_header(pdf: canvas.Canvas, title: str) -> float:
    pdf.setFillColorRGB(0.12, 0.18, 0.28)
    pdf.rect(0, PAGE_HEIGHT - 28 * mm, PAGE_WIDTH, 28 * mm, fill=1, stroke=0)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Times-Bold", 16)
    pdf.drawString(MARGIN, PAGE_HEIGHT - 14 * mm, title)
    pdf.setFont("Times-Roman", 9)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pdf.drawRightString(PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 14 * mm, stamp)
    pdf.setFillColorRGB(0.12, 0.18, 0.28)
    return PAGE_HEIGHT - 38 * mm


def _ensure_space(pdf: canvas.Canvas, y: float, needed: float) -> float:
    if y - needed < MARGIN:
        pdf.showPage()
        pdf.setFillColorRGB(0.12, 0.18, 0.28)
        return PAGE_HEIGHT - MARGIN
    return y


def _draw_text_block(pdf: canvas.Canvas, text: str, y: float, content_width: float) -> float:
    pdf.setFont("Times-Roman", 12)
    pdf.setFillColorRGB(0.12, 0.16, 0.22)
    for paragraph in text.splitlines() or [text]:
        line = paragraph.strip()
        if not line:
            y -= 6
            continue
        wrapped = _wrap_text(pdf, line, "Times-Roman", 12, content_width)
        for piece in wrapped:
            y = _ensure_space(pdf, y, 16)
            pdf.drawString(MARGIN, y, piece)
            y -= 16
        y -= 4
    return y - 4


def _wrap_text(pdf: canvas.Canvas, text: str, font: str, size: int, width: float) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if pdf.stringWidth(trial, font, size) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_math_block(
    pdf: canvas.Canvas, latex: str, y: float, content_width: float, display: bool
) -> float:
    png = _render_math_png(latex, display=display)
    image = PILImage.open(io.BytesIO(png))
    img_w, img_h = image.size
    max_w = content_width
    scale = min(1.0, max_w / img_w)
    draw_w = img_w * scale
    draw_h = img_h * scale
    y = _ensure_space(pdf, y, draw_h + 10)
    x = MARGIN + ((content_width - draw_w) / 2 if display else 0)
    pdf.drawImage(ImageReader(io.BytesIO(png)), x, y - draw_h, width=draw_w, height=draw_h, mask="auto")
    return y - draw_h - 12


def _render_math_png(latex: str, display: bool) -> bytes:
    expr = (latex or "").strip()
    if not expr:
        expr = r"\,"
    wrapped = f"${expr}$"
    fig = plt.figure(figsize=(8.2 if display else 6.0, 0.7), dpi=200)
    fig.patch.set_facecolor("white")
    try:
        fig.text(0.01, 0.5, wrapped, fontsize=18 if display else 14, color="#1c2838", va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.12)
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        plt.close(fig)
        return _render_fallback_png(expr)


def _render_fallback_png(latex: str) -> bytes:
    fig = plt.figure(figsize=(8.2, 0.6), dpi=160)
    fig.patch.set_facecolor("white")
    fig.text(0.01, 0.5, latex, fontsize=11, family="monospace", color="#1c2838", va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white", pad_inches=0.1)
    plt.close(fig)
    return buf.getvalue()
