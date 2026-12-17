"""Create a handwritten-looking math note for local OCR checks."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT_PATHS = [
    ROOT / "samples" / "handwritten-math.png",
    ROOT / "frontend" / "public" / "sample-handwritten-math.png",
]


def load_font(candidates: list[str], size: int) -> ImageFont.ImageFont:
    for name in candidates:
        path = Path(name)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_mixed(draw: ImageDraw.ImageDraw, xy: tuple[int, int], parts: list[tuple[str, ImageFont.ImageFont]], fill: str) -> None:
    x, y = xy
    for text, font in parts:
        draw.text((x, y), text, font=font, fill=fill)
        bbox = draw.textbbox((x, y), text, font=font)
        x = bbox[2] + 4


def main() -> None:
    width, height = 1400, 980
    image = Image.new("RGB", (width, height), "#f7f1e3")
    draw = ImageDraw.Draw(image)

    for y in range(90, height - 40, 46):
        draw.line((70, y, width - 70, y), fill="#d7cbb6", width=2)
    draw.line((110, 40, 110, height - 40), fill="#e2b4b0", width=2)

    hand = load_font(
        [
            r"C:\Windows\Fonts\Inkfree.ttf",
            r"C:\Windows\Fonts\segoepr.ttf",
            r"C:\Windows\Fonts\comic.ttf",
        ],
        46,
    )
    title = load_font(
        [
            r"C:\Windows\Fonts\Inkfree.ttf",
            r"C:\Windows\Fonts\segoepr.ttf",
            r"C:\Windows\Fonts\comic.ttf",
        ],
        54,
    )
    symbol = load_font(
        [
            r"C:\Windows\Fonts\seguisym.ttf",
            r"C:\Windows\Fonts\cambria.ttc",
            r"C:\Windows\Fonts\segoeui.ttf",
        ],
        46,
    )
    ink = "#1d3557"

    draw.text((140, 58), "Algebra notes", font=title, fill=ink)

    rows = [
        [("1)  x = (-b ", hand), ("\u00b1", symbol), (" \u221a(b", symbol), ("2", hand), (" - 4ac)) / (2a)", hand)],
        [("2)  ", hand), ("\u222b", symbol), (" x", hand), ("2", hand), (" dx  =  x", hand), ("3", hand), (" / 3  +  C", hand)],
        [("3)  a", hand), ("2", hand), (" + b", hand), ("2", hand), ("  =  c", hand), ("2", hand)],
        [("4)  (x + 3)(x - 5)  =  0", hand)],
        [("5)  lim  (sin x) / x   =  1", hand)],
    ]

    y = 170
    for parts in rows:
        draw_mixed(draw, (140, y), parts, ink)
        y += 130

    # Limit condition under the last line, handwritten style.
    draw_mixed(draw, (250, 760), [("x", hand), ("\u2192", symbol), ("0", hand)], ink)

    image = image.filter(ImageFilter.SMOOTH)
    for path in OUT_PATHS:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        print(path)


if __name__ == "__main__":
    main()
