"""Write a story title (and an author line) on a cover picture, in the app font (Baloo Bhaijaan 2).

AI image tools often spell Arabic wrong, so covers are made WITHOUT text and the words are added here.
Gold embossed title at the top (like the buckle and Looka's glasses), a small white line at the bottom.

    python stories/tools/title_cover.py IN.png OUT.jpg --title "لوكا" --subtitle "وسر النضارة الدهبية" --author "تأليف فريق لوكا"

Options: --title-size 190 --subtitle-size 92 --author-size 44 --top 40 (pixels from the top, scaled to a 1086 px wide picture).
Needs: pip install pillow (with raqm for Arabic shaping) and the app's node_modules (the font comes from @fontsource).
The font has no Arabic colon, so write «تأليف فريق لوكا», not «تأليف: …».
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT = ROOT / "app/node_modules/@fontsource/baloo-bhaijaan-2/files/baloo-bhaijaan-2-arabic-800-normal.woff"
GOLD = ((255, 240, 160), (232, 150, 30), (92, 52, 12))          # top, bottom, edge
WHITE = ((255, 255, 255), (250, 240, 255), (110, 60, 140))


def layer(width: int, text: str, size: int, colours, stroke: int) -> Image.Image:
    top, bottom, edge = colours
    font = ImageFont.truetype(str(FONT), size)
    box = (width, size * 2)
    fill = Image.new("L", box, 0)
    ImageDraw.Draw(fill).text((width // 2, size), text, font=font, fill=255, anchor="mm", direction="rtl", language="ar")
    outline = Image.new("L", box, 0)
    ImageDraw.Draw(outline).text((width // 2, size), text, font=font, fill=255, anchor="mm", stroke_width=stroke,
                                 stroke_fill=255, direction="rtl", language="ar")
    out = Image.new("RGBA", box, (0, 0, 0, 0))
    shadow = Image.new("RGBA", box, (70, 30, 90, 0))
    shadow.putalpha(outline.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.45)))
    out.alpha_composite(shadow, (0, 5))
    rim = Image.new("RGBA", box, edge + (255,))
    rim.putalpha(outline)
    out.alpha_composite(rim)
    grad = Image.new("RGBA", box)
    draw = ImageDraw.Draw(grad)
    y0, y1 = (fill.getbbox() or (0, 0, 0, box[1]))[1::2]
    for y in range(box[1]):
        t = min(1.0, max(0.0, (y - y0) / max(1, y1 - y0)))
        draw.line((0, y, width, y), fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)) + (255,))
    grad.putalpha(fill)
    out.alpha_composite(grad)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--author", default="")
    ap.add_argument("--title-size", type=int, default=190)
    ap.add_argument("--subtitle-size", type=int, default=92)
    ap.add_argument("--author-size", type=int, default=44)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args(argv)
    img = Image.open(a.src).convert("RGBA")
    w, h = img.size
    k = w / 1086  # sizes are tuned on a 1086 px wide cover
    y = int(a.top * k)
    t = layer(w, a.title, int(a.title_size * k), GOLD, max(2, int(9 * k)))
    img.alpha_composite(t, (0, y))
    if a.subtitle:
        img.alpha_composite(layer(w, a.subtitle, int(a.subtitle_size * k), GOLD, max(2, int(6 * k))), (0, y + int(210 * k)))
    if a.author:
        img.alpha_composite(layer(w, a.author, int(a.author_size * k), WHITE, max(2, int(4 * k))), (0, h - int(110 * k)))
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(a.dst, quality=90)
    print("saved", a.dst)


if __name__ == "__main__":
    main()
