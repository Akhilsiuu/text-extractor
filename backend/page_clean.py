"""Clean a phone photo of a notebook page before OCR.

Phone photos of handwritten notes usually contain things that confuse a
vision model far more than the handwriting itself:

- the table, bedsheet or fingers around the page;
- uneven lighting and shadows across the sheet;
- show-through: faint, mirror-image writing from the back of the sheet.

The model happily transcribes show-through as if it were part of the page,
which is how whole equations get invented. This module crops to the paper,
flattens the lighting and keeps only the dark front-side ink, giving a
black-on-white scan.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - OpenCV ships with pix2text
    cv2 = None

# Where to put the ink cut-off between the darkest ink and white paper.
# Below LOW is kept as full ink, above HIGH becomes paper, linear in between.
LOW_FRACTION = 0.30
HIGH_FRACTION = 0.63
# Pages whose darkest strokes are lighter than this are left unthresholded
# (very light pencil); only the lighting is flattened.
FAINT_INK_LEVEL = 175
MAX_SIDE = 2400


def clean_page(image: Image.Image) -> Image.Image:
    """Return a cleaned RGB copy of the page; falls back to the input on any problem."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if cv2 is None:
        return image
    try:
        return Image.fromarray(_clean(np.asarray(image))).convert("RGB")
    except Exception:
        return image


def _clean(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    rgb, paper = _crop_to_paper(rgb)

    # Blue and black pens are both darkest in the red channel, which gives
    # the most contrast between ink and paper.
    ink_channel = rgb[..., 0].astype(np.float32)
    flat = _flatten_lighting(ink_channel)
    if paper is not None:
        flat[paper == 0] = 255

    ink_level = float(np.percentile(flat, 0.5))
    if ink_level >= FAINT_INK_LEVEL:
        out = flat
    else:
        span = 255.0 - ink_level
        low = ink_level + LOW_FRACTION * span
        high = ink_level + HIGH_FRACTION * span
        out = np.clip((flat - low) / (high - low), 0.0, 1.0) * 255.0
        out = _drop_specks(out)
    return out.astype(np.uint8)


def _crop_to_paper(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Crop to the largest bright, low-saturation region if it is clearly a sheet of paper."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Paper is unsaturated; it may be fairly dark where the phone casts a shadow.
    mask = ((hsv[..., 1] < 50) & (hsv[..., 2] > 90)).astype(np.uint8) * 255
    k = max(5, min(rgb.shape[:2]) // 120)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # A wide opening cuts thin joins between the page and pale background
    # patterns (bedsheet flowers), so they do not become part of the page.
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 4, k * 4))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgb, None
    page = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(page) / float(rgb.shape[0] * rgb.shape[1])
    # A page that already fills the frame (a scan or screenshot) needs no crop.
    if area < 0.2 or area > 0.97:
        return rgb, None
    # The convex outline keeps a shadowed patch of the page (which the colour
    # test can miss) from cutting text out of the page.
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [cv2.convexHull(page)], -1, 255, thickness=cv2.FILLED)
    # Inside that outline, blank large coloured areas: fingers, or background
    # showing past a page corner. Pen strokes are too thin to survive the opening.
    colored = (hsv[..., 1] > 60).astype(np.uint8) * 255
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, np.ones((k * 3, k * 3), np.uint8))
    colored = cv2.dilate(colored, np.ones((k, k), np.uint8))
    filled[colored > 0] = 0
    # Pull the edge in so the paper's shadowed border and its edge line are dropped.
    filled = cv2.erode(filled, np.ones((k * 3, k * 3), np.uint8))
    x, y, w, h = cv2.boundingRect(page)
    return rgb[y : y + h, x : x + w], filled[y : y + h, x : x + w]


def _flatten_lighting(channel: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the blank paper so shadows and gradients disappear."""
    size = max(15, (min(channel.shape) // 40) | 1)
    background = cv2.dilate(channel, np.ones((size, size), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), size * 0.8)
    return np.clip(channel / np.maximum(background, 1.0) * 255.0, 0, 255)


def find_lines(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Find the written lines on a cleaned page, in reading order, as (x0, y0, x1, y1) boxes.

    Words on one line are joined by a horizontal smear, then pieces that share
    most of their height (a determinant's bar and its rows, a fraction and its
    neighbours) are merged into one line. Returns [] when OpenCV is missing.
    """
    if cv2 is None:
        return []
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    ink = (gray < 140).astype(np.uint8)
    reach = max(9, int(w * 0.045))
    smear = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (reach, max(3, h // 400))))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(smear, connectivity=8)

    boxes = []
    min_ink = max(30, int(h * w * 1.5e-5))
    for i in range(1, count):
        x, y, bw, bh, _area = stats[i]
        if bh < max(8, h * 0.008):
            continue
        if int(ink[y : y + bh, x : x + bw].sum()) < min_ink:
            continue
        boxes.append([x, y, x + bw, y + bh])

    gap = int(w * 0.06)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[3], b[3]) - max(a[1], b[1])
                shorter = min(a[3] - a[1], b[3] - b[1])
                h_gap = max(a[0], b[0]) - min(a[2], b[2])
                inside = (a[0] >= b[0] and a[2] <= b[2]) or (b[0] >= a[0] and b[2] <= a[2])
                if (overlap >= 0.5 * shorter and h_gap <= gap) or (overlap > 0 and inside):
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break

    # Thin leftovers (dots of show-through, a paper corner) are much shorter than real lines.
    if boxes:
        heights = sorted(b[3] - b[1] for b in boxes)
        typical = heights[len(heights) // 2]
        boxes = [b for b in boxes if b[3] - b[1] >= 0.45 * typical]
    if boxes:
        amounts = [int(ink[b[1] : b[3], b[0] : b[2]].sum()) for b in boxes]
        typical_ink = sorted(amounts)[len(amounts) // 2]
        boxes = [b for b, amount in zip(boxes, amounts) if amount >= 0.2 * typical_ink]

    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    return [tuple(int(v) for v in b) for b in boxes]


def _drop_specks(gray: np.ndarray) -> np.ndarray:
    """Remove tiny isolated dots left behind by paper texture or show-through."""
    ink = (gray < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_area = max(6, int(gray.size * 2e-6))
    small = np.zeros(count, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    # Shadows along the paper's edge touch the border of the crop; writing does not.
    h, w = gray.shape
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    right = x + stats[:, cv2.CC_STAT_WIDTH]
    bottom = y + stats[:, cv2.CC_STAT_HEIGHT]
    edge = 2
    small |= (x <= edge) | (y <= edge) | (right >= w - edge) | (bottom >= h - edge)
    small[0] = False
    out = gray.copy()
    out[small[labels]] = 255
    return out
