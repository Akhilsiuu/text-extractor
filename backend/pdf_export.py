"""Render edited LaTeX notes to a clean PDF without a TeX installation.

Layout model:
- The source is split into display equations ($$...$$ or \\[...\\]) and text.
- Each text line is a paragraph. Inline math ($...$ or \\(...\\)) flows inside
  the sentence on the text baseline, at the same point size as the text.
- Display equations are centred. Rows of aligned environments are split on
  ``\\\\`` and lined up on their first ``&``.
- Math is typeset with Matplotlib mathtext in the STIX (Times-like) font so it
  matches the Times body text, rendered at 300 dpi and placed at its true size.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

MAX_LATEX_CHARS = 50_000
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_X = 22 * mm
MARGIN_TOP = 20 * mm
MARGIN_BOTTOM = 20 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

INK_HEX = "#1c2838"
INK = (28 / 255, 40 / 255, 56 / 255)
MUTED = (0.42, 0.46, 0.52)
RULE = (0.80, 0.82, 0.86)

BODY_FONT = "Times-Roman"
BODY_SIZE = 12
BODY_LEADING = 17
HEADING_FONT = "Times-Bold"
HEADING_SIZE = 14.5
CODE_FONT = "Courier"
CODE_SIZE = 10
INLINE_MATH_SIZE = 12
DISPLAY_MATH_SIZE = 14
MATH_DPI = 300
PARAGRAPH_GAP = 5
DISPLAY_GAP = 9
ALIGN_ROW_GAP = 6

# Times-Roman metrics as a fraction of the font size.
TEXT_ASCENT = 0.70
TEXT_DESCENT = 0.22

DISPLAY_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
INLINE_RE = re.compile(r"\$(.+?)\$|\\\((.+?)\\\)", re.DOTALL)
ENV_RE = re.compile(
    r"\\begin\{(aligned|align\*?|gathered|gather\*?|split|eqnarray\*?|multline\*?|equation\*?)\}"
    r"|\\end\{(aligned|align\*?|gathered|gather\*?|split|eqnarray\*?|multline\*?|equation\*?)\}"
)

MATRIX_RE = re.compile(
    r"(?:\\left\s*(?P<ldelim>\\\||\||\(|\[|\\\{|\\lbrace|\.)\s*)?"
    r"\\begin\{(?P<env>[pbvBV]?matrix|array|smallmatrix)\}(?:\{[^{}]*\})?"
    r"(?P<body>.*?)"
    r"\\end\{(?P=env)\}"
    r"(?:\s*\\right\s*(?:\\\||\||\)|\]|\\\}|\\rbrace|\.))?",
    re.DOTALL,
)
_ENV_DELIMS = {"matrix": "", "smallmatrix": "", "array": "", "pmatrix": "(", "bmatrix": "[",
               "Bmatrix": "{", "vmatrix": "|", "Vmatrix": "||"}
_LEFT_DELIMS = {"(": "(", "[": "[", "|": "|", r"\|": "||", r"\{": "{", r"\lbrace": "{", ".": ""}
MATRIX_COL_GAP = 16
MATRIX_ROW_GAP = 7
MATRIX_DELIM_GAP = 6


# --------------------------------------------------------------------------- public API


def export_pdf(latex: str, title: str = "Math notes") -> bytes:
    source = (latex or "").strip()
    if not source:
        raise ValueError("Add or extract some LaTeX before exporting a PDF.")
    if len(source) > MAX_LATEX_CHARS:
        raise ValueError("The LaTeX source is too long to export.")

    safe_title = _sanitize_title(title)
    buffer = io.BytesIO()
    pdf = _NumberedCanvas(buffer, pagesize=A4)
    pdf.setTitle(safe_title)
    pdf.setAuthor("Math Notes")

    writer = _Writer(pdf)
    writer.header(safe_title)
    for block in split_blocks(source):
        if block["kind"] == "display":
            writer.display(block["content"])
        elif block["kind"] == "heading":
            writer.heading(block["content"])
        else:
            writer.paragraph(block["content"])

    pdf.save()
    return buffer.getvalue()


def split_blocks(source: str) -> list[dict[str, str]]:
    """Split notes into display equations, headings and text paragraphs (one per line)."""
    blocks: list[dict[str, str]] = []
    cursor = 0
    for match in DISPLAY_RE.finditer(source):
        _split_text(source[cursor : match.start()], blocks)
        content = (match.group(1) if match.group(1) is not None else match.group(2)).strip()
        if content:
            blocks.append({"kind": "display", "content": content})
        cursor = match.end()
    _split_text(source[cursor:], blocks)
    if not blocks:
        blocks.append({"kind": "text", "content": source})
    return blocks


# --------------------------------------------------------------------------- parsing helpers


def _split_text(text: str, blocks: list[dict[str, str]]) -> None:
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if blocks and blocks[-1]["kind"] != "gap":
                blocks.append({"kind": "gap", "content": ""})
            continue
        if "$" not in line and "\\(" not in line and _looks_like_bare_math(line):
            blocks.append({"kind": "display", "content": line})
        elif _is_heading(line):
            blocks.append({"kind": "heading", "content": _heading_text(line)})
        else:
            blocks.append({"kind": "text", "content": line})


def _looks_like_bare_math(line: str) -> bool:
    if re.match(r"\\(section|subsection|textbf|emph|textit|text)\b", line):
        return False
    return bool(re.search(r"\\(frac|sqrt|int|sum|prod|lim|begin|left|cdot|times|infty|partial)\b|[_^]\{?", line))


HEADING_MACRO = re.compile(r"^\\(?:section|subsection|subsubsection|textbf)\*?\{(.+)\}$")


def _is_heading(line: str) -> bool:
    if HEADING_MACRO.match(line) or line.startswith("#"):
        return True
    if "$" in line or "\\" in line:
        return False
    words = line.split()
    return (
        len(words) <= 6
        and len(line) <= 50
        and line[0].isupper()
        and not re.search(r"[.,;?!=]$", line)
    )


def _heading_text(line: str) -> str:
    macro = HEADING_MACRO.match(line)
    if macro:
        line = macro.group(1)
    return _clean_text(line.lstrip("#").strip())


def _clean_text(text: str) -> str:
    text = re.sub(r"\\(?:textbf|emph|textit|text|mathrm|underline)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\([%&_#{}$])", r"\1", text)
    text = text.replace("~", " ").replace("``", "\u201c").replace("''", "\u201d")
    text = text.replace("---", "\u2014").replace("--", "\u2013")
    return text


def _normalize_math(expr: str) -> str:
    """Map common LaTeX that mathtext does not know onto forms it does."""
    expr = re.sub(r"\\(?:label|tag)\*?\{[^{}]*\}|\\(?:nonumber|notag|displaystyle|textstyle|limits|nolimits)\b", "", expr)
    expr = re.sub(r"\\[dt]frac\b", r"\\frac", expr)
    expr = re.sub(r"\\operatorname\*?\{([^{}]*)\}", r"\\mathrm{\1}", expr)
    expr = re.sub(r"\\(?:text|textrm|mbox)\{([^{}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", expr)
    expr = re.sub(r"\\textbf\{([^{}]*)\}", r"\\mathbf{\1}", expr)
    expr = expr.replace(r"\le ", r"\leq ").replace(r"\ge ", r"\geq ")
    expr = re.sub(r"\\le\b(?!ft|q)", r"\\leq", expr)
    expr = re.sub(r"\\ge\b(?!q)", r"\\geq", expr)
    expr = re.sub(r"'+", lambda m: "^{" + r"\prime" * len(m.group(0)) + "}", expr)
    expr = expr.replace(r"\dots", r"\ldots").replace(r"\lbrace", r"\{").replace(r"\rbrace", r"\}")
    expr = re.sub(r"\s+", " ", expr).strip()
    return expr or r"\,"


def _display_rows(content: str) -> list[list[str]]:
    """Split a display equation into rows; each row is [whole] or [lhs, rhs] split at '&'."""
    body = ENV_RE.sub("", content)
    rows = []
    for row in re.split(r"\\\\(?:\[[^\]]*\])?", body):
        row = row.strip()
        if not row:
            continue
        if "&" in row:
            lhs, rhs = row.split("&", 1)
            rows.append([lhs.strip(), rhs.replace("&", " ").strip()])
        else:
            rows.append([row])
    return rows or [[content]]


# --------------------------------------------------------------------------- math rendering


@dataclass(frozen=True)
class _Math:
    png: bytes
    width: float  # points, advance width of the formula
    height: float  # points, including depth
    depth: float  # points below the baseline
    pad: float  # transparent margin around the formula in the image, points

    def draw(self, pdf: canvas.Canvas, x: float, baseline: float, scale: float = 1.0) -> None:
        pdf.drawImage(
            ImageReader(io.BytesIO(self.png)),
            x - self.pad * scale,
            baseline - (self.depth + self.pad) * scale,
            width=(self.width + 2 * self.pad) * scale,
            height=(self.height + 2 * self.pad) * scale,
            mask="auto",
        )


MATH_PAD = 3.0
_PARSER = mathtext.MathTextParser("path")


def _display_style(expr: str) -> str:
    """Use \\dfrac for top-level fractions so display equations are full size."""
    out, depth, i = [], 0, 0
    while i < len(expr):
        ch = expr[i]
        if ch == "\\" and expr.startswith(r"\frac", i) and depth == 0:
            out.append(r"\dfrac")
            i += 5
            continue
        if ch == "\\" and i + 1 < len(expr):
            out.append(expr[i : i + 2])
            i += 2
            continue
        depth += ch == "{"
        depth -= ch == "}"
        out.append(ch)
        i += 1
    return "".join(out)


@lru_cache(maxsize=512)
def _render_math(expr: str, size: float, display: bool = False) -> _Math | None:
    from matplotlib.figure import Figure

    expr = _normalize_math(expr)
    if display:
        expr = _display_style(expr)
    text = f"${expr}$"
    prop = FontProperties(family="serif", size=size, math_fontfamily="stix")
    try:
        width, height, depth, _glyphs, _rects = _PARSER.parse(text, dpi=72, prop=prop)
    except Exception:
        return None
    # Pad the canvas: mathtext's measured width can cut off the last superscript.
    pad = MATH_PAD
    fig = Figure(figsize=((width + 2 * pad) / 72, (height + 2 * pad) / 72))
    fig.text(
        pad / (width + 2 * pad),
        (depth + pad) / (height + 2 * pad),
        text,
        fontproperties=prop,
        color=INK_HEX,
    )
    buf = io.BytesIO()
    try:
        fig.savefig(buf, dpi=MATH_DPI, format="png", transparent=True)
    except Exception:
        return None
    return _Math(png=buf.getvalue(), width=float(width), height=float(height), depth=float(depth), pad=pad)


# --------------------------------------------------------------------------- page writer


@dataclass
class _Item:
    kind: str  # "word", "math" or "code"
    text: str = ""
    math: _Math | None = None
    space_before: bool = True

    def width(self, pdf: canvas.Canvas) -> float:
        if self.kind == "math":
            return self.math.width
        font, size = (CODE_FONT, CODE_SIZE) if self.kind == "code" else (BODY_FONT, BODY_SIZE)
        return pdf.stringWidth(self.text, font, size)

    def ascent(self) -> float:
        if self.kind == "math":
            return self.math.height - self.math.depth
        return BODY_SIZE * TEXT_ASCENT

    def descent(self) -> float:
        if self.kind == "math":
            return self.math.depth
        return BODY_SIZE * TEXT_DESCENT


class _Writer:
    def __init__(self, pdf: canvas.Canvas):
        self.pdf = pdf
        self.y = PAGE_HEIGHT - MARGIN_TOP
        self.at_top = True

    # -- page handling

    def _ensure(self, needed: float) -> None:
        if self.y - needed < MARGIN_BOTTOM:
            self.pdf.showPage()
            self.y = PAGE_HEIGHT - MARGIN_TOP
            self.at_top = True

    def _gap(self, amount: float) -> None:
        if not self.at_top:
            self.y -= amount

    # -- blocks

    def header(self, title: str) -> None:
        pdf = self.pdf
        pdf.setFillColorRGB(*INK)
        pdf.setFont(HEADING_FONT, 22)
        pdf.drawString(MARGIN_X, self.y - 22, title)
        pdf.setFillColorRGB(*MUTED)
        pdf.setFont(BODY_FONT, 10)
        stamp = datetime.now(timezone.utc).strftime("%d %B %Y").lstrip("0")
        pdf.drawRightString(PAGE_WIDTH - MARGIN_X, self.y - 22, stamp)
        self.y -= 32
        pdf.setStrokeColorRGB(*RULE)
        pdf.setLineWidth(0.8)
        pdf.line(MARGIN_X, self.y, PAGE_WIDTH - MARGIN_X, self.y)
        self.y -= 18
        self.at_top = True

    def heading(self, text: str) -> None:
        self._gap(12)
        self._ensure(HEADING_SIZE + 24)
        self.pdf.setFillColorRGB(*INK)
        self.pdf.setFont(HEADING_FONT, HEADING_SIZE)
        self.y -= HEADING_SIZE * TEXT_ASCENT
        self.pdf.drawString(MARGIN_X, self.y, text)
        self.y -= HEADING_SIZE * TEXT_DESCENT + 6
        self.at_top = False

    def paragraph(self, text: str) -> None:
        if not text:
            self._gap(6)
            return
        items = self._tokenize(text)
        lines = self._break_lines(items)
        self._gap(PARAGRAPH_GAP)
        for line in lines:
            self._draw_line(line)
        self.at_top = False

    def display(self, content: str) -> None:
        if MATRIX_RE.search(content) and self._display_with_matrix(content):
            return
        rows = []
        for cells in _display_rows(content):
            rows.append([self._display_cell(cell) for cell in cells])

        lhs_w = max((r[0][1] for r in rows if len(r) == 2), default=0.0)
        rhs_w = max((r[1][1] for r in rows if len(r) == 2), default=0.0)
        aligned_w = lhs_w + rhs_w
        self._gap(DISPLAY_GAP)
        for i, row in enumerate(rows):
            if i:
                self.y -= ALIGN_ROW_GAP
            if len(row) == 2:
                total = aligned_w
                scale = min(1.0, CONTENT_WIDTH / total) if total else 1.0
                left = MARGIN_X + (CONTENT_WIDTH - total * scale) / 2
                col = left + lhs_w * scale
                lhs, rhs = row
                self._draw_display_row(
                    [(lhs, col - lhs[1] * scale), (rhs, col)], scale
                )
            else:
                cell = row[0]
                scale = min(1.0, CONTENT_WIDTH / cell[1]) if cell[1] else 1.0
                x = MARGIN_X + (CONTENT_WIDTH - cell[1] * scale) / 2
                self._draw_display_row([(cell, x)], scale)
        self.y -= DISPLAY_GAP
        self.at_top = False

    # -- matrices

    def _display_with_matrix(self, content: str) -> bool:
        """Lay out a display equation that contains matrices or determinants.

        mathtext cannot typeset matrices, so each cell is typeset on its own and
        placed on a grid, with the delimiters drawn as lines and curves. The
        surrounding math (e.g. "\\nabla \\times r =") is centred on the matrix.
        Returns False when any piece fails to typeset, to use the plain path.
        """
        pieces = []  # ("math", _Math) or ("matrix", layout dict)
        cursor = 0
        for match in MATRIX_RE.finditer(content):
            if not self._add_math_piece(pieces, content[cursor : match.start()]):
                return False
            layout = self._matrix_layout(match)
            if layout is None:
                return False
            pieces.append(("matrix", layout))
            cursor = match.end()
        if not self._add_math_piece(pieces, content[cursor:]):
            return False

        axis = DISPLAY_MATH_SIZE * 0.25  # height of the maths axis above the baseline
        width = 0.0
        top = bottom = 0.0  # relative to the axis
        for kind, item in pieces:
            if kind == "math":
                width += item.width
                top = max(top, item.height - item.depth - axis)
                bottom = min(bottom, -item.depth - axis)
            else:
                width += item["width"]
                top = max(top, item["height"] / 2)
                bottom = min(bottom, -item["height"] / 2)
        scale = min(1.0, CONTENT_WIDTH / width) if width else 1.0

        self._gap(DISPLAY_GAP)
        self._ensure((top - bottom) * scale + 4)
        axis_y = self.y - top * scale
        x = MARGIN_X + (CONTENT_WIDTH - width * scale) / 2
        for kind, item in pieces:
            if kind == "math":
                item.draw(self.pdf, x, axis_y - axis * scale, scale)
                x += item.width * scale
            else:
                self._draw_matrix(item, x, axis_y, scale)
                x += item["width"] * scale
        self.y = axis_y + bottom * scale - DISPLAY_GAP
        self.at_top = False
        return True

    def _add_math_piece(self, pieces: list, latex: str) -> bool:
        latex = latex.strip()
        if not latex:
            return True
        math = _render_math(latex, DISPLAY_MATH_SIZE, True)
        if math is None:
            math = _render_math("{}" + latex, DISPLAY_MATH_SIZE, True)
        if math is None:
            return False
        pieces.append(("math", math))
        return True

    def _matrix_layout(self, match: re.Match) -> dict | None:
        env = match.group("env")
        delim = _ENV_DELIMS.get(env, "")
        if match.group("ldelim"):
            delim = _LEFT_DELIMS.get(match.group("ldelim").replace(" ", ""), delim)
        rows = []
        for raw_row in re.split(r"\\\\(?:\[[^\]]*\])?", match.group("body")):
            raw_row = raw_row.replace(r"\hline", "").strip()
            if not raw_row:
                continue
            cells = []
            for raw_cell in raw_row.split("&"):
                raw_cell = raw_cell.strip()
                if not raw_cell:
                    cells.append(None)
                    continue
                math = _render_math(raw_cell, DISPLAY_MATH_SIZE, True)
                if math is None:
                    return None
                cells.append(math)
            rows.append(cells)
        if not rows:
            return None
        cols = max(len(r) for r in rows)
        col_w = [0.0] * cols
        row_a = [DISPLAY_MATH_SIZE * 0.7] * len(rows)
        row_d = [DISPLAY_MATH_SIZE * 0.2] * len(rows)
        for r, cells in enumerate(rows):
            for c, cell in enumerate(cells):
                if cell is None:
                    continue
                col_w[c] = max(col_w[c], cell.width)
                row_a[r] = max(row_a[r], cell.height - cell.depth)
                row_d[r] = max(row_d[r], cell.depth)
        grid_w = sum(col_w) + MATRIX_COL_GAP * (cols - 1)
        grid_h = sum(row_a) + sum(row_d) + MATRIX_ROW_GAP * (len(rows) - 1)
        side = (MATRIX_DELIM_GAP + 3) if delim else 2
        return {
            "rows": rows, "col_w": col_w, "row_a": row_a, "row_d": row_d,
            "grid_w": grid_w, "height": grid_h + 6, "width": grid_w + 2 * side + 4,
            "side": side, "delim": delim,
        }

    def _draw_matrix(self, m: dict, x: float, axis_y: float, scale: float) -> None:
        pdf = self.pdf
        top = axis_y + m["height"] / 2 * scale
        bottom = axis_y - m["height"] / 2 * scale
        left = x + 2 * scale
        right = x + (m["width"] - 2) * scale
        pdf.setStrokeColorRGB(*INK)
        pdf.setLineWidth(0.9 * scale)
        self._draw_delimiter(m["delim"], left, top, bottom, scale, opening=True)
        self._draw_delimiter(m["delim"], right, top, bottom, scale, opening=False)

        y = top - 3 * scale
        for r, cells in enumerate(m["rows"]):
            baseline = y - m["row_a"][r] * scale
            cx = x + (m["side"] + 2) * scale
            for c, width in enumerate(m["col_w"]):
                cell = cells[c] if c < len(cells) else None
                if cell is not None:
                    cell.draw(pdf, cx + (width - cell.width) / 2 * scale, baseline, scale)
                cx += (width + MATRIX_COL_GAP) * scale
            y = baseline - (m["row_d"][r] + MATRIX_ROW_GAP) * scale

    def _draw_delimiter(self, delim: str, x: float, top: float, bottom: float, scale: float, opening: bool) -> None:
        pdf = self.pdf
        if not delim:
            return
        sign = 1 if opening else -1
        if delim in ("|", "||"):
            pdf.line(x, top, x, bottom)
            if delim == "||":
                pdf.line(x + 2.5 * sign * scale, top, x + 2.5 * sign * scale, bottom)
        elif delim == "[":
            arm = 4 * scale * sign
            pdf.lines([(x + arm, top, x, top), (x, top, x, bottom), (x, bottom, x + arm, bottom)])
        elif delim == "(":
            bulge = 5 * scale * sign
            pdf.bezier(x + bulge, top, x - bulge * 0.2, top - (top - bottom) * 0.25,
                       x - bulge * 0.2, bottom + (top - bottom) * 0.25, x + bulge, bottom)
        elif delim == "{":
            mid = (top + bottom) / 2
            arm = 4 * scale * sign
            pdf.bezier(x + arm, top, x, top, x + arm * 0.5, mid, x - arm * 0.2, mid)
            pdf.bezier(x - arm * 0.2, mid, x + arm * 0.5, mid, x, bottom, x + arm, bottom)

    # -- display helpers

    def _display_cell(self, latex: str):
        """Return (math_or_None, width, ascent, descent, source)."""
        if not latex:
            return (None, 0.0, 0.0, 0.0, "")
        math = _render_math(latex, DISPLAY_MATH_SIZE, True)
        if math is None and latex.lstrip().startswith(("=", "<", ">", r"\le", r"\ge", r"\approx", r"\to")):
            math = _render_math("{}" + latex, DISPLAY_MATH_SIZE, True)
        if math is not None:
            return (math, math.width, math.height - math.depth, math.depth, latex)
        width = min(self.pdf.stringWidth(latex, CODE_FONT, CODE_SIZE), CONTENT_WIDTH)
        return (None, width, CODE_SIZE * 0.75, CODE_SIZE * 0.25, latex)

    def _draw_display_row(self, placed, scale: float) -> None:
        ascent = max(c[2] for c, _ in placed) * scale
        descent = max(c[3] for c, _ in placed) * scale
        self._ensure(ascent + descent + 4)
        baseline = self.y - ascent
        bottom = baseline - descent
        for (math, width, _a, depth, source), x in placed:
            if math is not None:
                math.draw(self.pdf, x, baseline, scale)
            elif source:
                last = self._draw_code_wrapped(source, baseline, x if len(placed) > 1 else None)
                bottom = min(bottom, last - CODE_SIZE * 0.25)
        self.y = bottom
        self.at_top = False

    def _draw_code_wrapped(self, source: str, baseline: float, x: float | None = None) -> float:
        """Draw LaTeX that mathtext could not typeset as plain source; return the last baseline."""
        self.pdf.setFillColorRGB(*MUTED)
        self.pdf.setFont(CODE_FONT, CODE_SIZE)
        width = self.pdf.stringWidth(source, CODE_FONT, CODE_SIZE)
        if width <= CONTENT_WIDTH:
            if x is None:
                self.pdf.drawCentredString(PAGE_WIDTH / 2, baseline, source)
            else:
                self.pdf.drawString(x, baseline, source)
            return baseline
        chars = max(20, int(len(source) * CONTENT_WIDTH / width))
        y = baseline
        for start in range(0, len(source), chars):
            self.pdf.drawString(MARGIN_X, y, source[start : start + chars])
            y -= CODE_SIZE + 3
        return y + CODE_SIZE + 3

    # -- paragraph helpers

    def _tokenize(self, text: str) -> list[_Item]:
        items: list[_Item] = []
        pending_space = False

        def add_words(chunk: str) -> None:
            nonlocal pending_space
            for piece in re.findall(r"\s+|\S+", _clean_text(chunk)):
                if piece.isspace():
                    pending_space = True
                else:
                    items.append(_Item("word", text=piece, space_before=pending_space))
                    pending_space = False

        cursor = 0
        for match in INLINE_RE.finditer(text):
            add_words(text[cursor : match.start()])
            expr = (match.group(1) if match.group(1) is not None else match.group(2)).strip()
            math = _render_math(expr, INLINE_MATH_SIZE)
            if math is not None:
                items.append(_Item("math", math=math, space_before=pending_space))
            else:
                items.append(_Item("code", text=expr, space_before=pending_space))
            pending_space = False
            cursor = match.end()
        add_words(text[cursor:])
        return items

    def _break_lines(self, items: list[_Item]) -> list[list[tuple[_Item, float]]]:
        space = self.pdf.stringWidth(" ", BODY_FONT, BODY_SIZE)
        lines: list[list[tuple[_Item, float]]] = [[]]
        x = 0.0
        for item in items:
            w = item.width(self.pdf)
            gap = space if (item.space_before and lines[-1]) else 0.0
            if lines[-1] and x + gap + w > CONTENT_WIDTH and item.space_before:
                lines.append([])
                x, gap = 0.0, 0.0
            lines[-1].append((item, x + gap))
            x += gap + w
        return [line for line in lines if line]

    def _draw_line(self, line: list[tuple[_Item, float]]) -> None:
        ascent = max(item.ascent() for item, _ in line)
        descent = max(item.descent() for item, _ in line)
        height = max(BODY_LEADING, ascent + descent + 4)
        extra = height - (ascent + descent)
        self._ensure(height)
        baseline = self.y - extra / 2 - ascent
        pdf = self.pdf
        for item, offset in line:
            x = MARGIN_X + offset
            if item.kind == "math":
                m = item.math
                scale = min(1.0, CONTENT_WIDTH / m.width)
                m.draw(pdf, x, baseline, scale)
            elif item.kind == "code":
                pdf.setFillColorRGB(*MUTED)
                pdf.setFont(CODE_FONT, CODE_SIZE)
                pdf.drawString(x, baseline, item.text)
            else:
                pdf.setFillColorRGB(*INK)
                pdf.setFont(BODY_FONT, BODY_SIZE)
                pdf.drawString(x, baseline, item.text)
        self.y -= height


class _NumberedCanvas(canvas.Canvas):
    """Canvas that stamps 'n / N' page numbers once the page count is known."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_pages: list[dict] = []

    def showPage(self):
        self._saved_pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        self._saved_pages.append(dict(self.__dict__))
        total = len(self._saved_pages)
        for state in self._saved_pages:
            self.__dict__.update(state)
            if total > 1:
                self.setFillColorRGB(*MUTED)
                self.setFont(BODY_FONT, 9)
                self.drawCentredString(PAGE_WIDTH / 2, MARGIN_BOTTOM / 2, f"{self._pageNumber} / {total}")
            super().showPage()
        super().save()


def _sanitize_title(title: str) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", title or "").strip()
    cleaned = re.sub(r"[^\w \-.,()]+", "", cleaned, flags=re.UNICODE)
    return (cleaned or "Math notes")[:80]
