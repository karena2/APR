"""Web images of the project page, made from the figures of the paper.

    python tools/make_images.py --figures PATH/TO/Figures      (needs pdftoppm and Pillow)

Reads the figures of the manuscript (PDF) and writes static/images/. Without --figures it looks for a folder named
Figures next to the webpage folder. Line drawings are stored as PNG and image mosaics as WebP. Run it again whenever a
figure of the paper changes.
"""
import argparse
import colorsys
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--figures", default=str(HERE.parent / "Figures"), help="folder with the PDF figures of the manuscript")
FIGURES = Path(parser.parse_args().figures)
OUT = HERE / "static" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# (figure of the paper, output name, width in pixels, format)
FIGS = [
    ("proposed_method.pdf", "method", 2200, "png"),
    ("results_general.pdf", "convergence_actions", 2200, "png"),
    ("visual_results.pdf", "reconstructions", 2200, "webp"),
    ("magnitude_best_iterate.pdf", "real_reconstructions", 2200, "webp"),
    ("actions_test_600.pdf", "real_policy", 1300, "png"),
]


def render(pdf, width):
    """First page of a PDF as an RGB image of the given width, on a white background."""
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "page"
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", str(width), "-scale-to-y", "-1", str(pdf), str(stem)],
                       check=True)
        return Image.open(str(stem) + ".png").convert("RGB")


def save(img, name, fmt):
    path = OUT / (name + "." + fmt)
    if fmt == "png":
        img.save(path, optimize=True)
    else:
        img.save(path, quality=90, method=6)
    print("%-28s %4d x %4d  %6.0f kB" % (path.name, img.width, img.height, path.stat().st_size / 1024.0))
    return path


for pdf, name, width, fmt in FIGS:
    save(render(FIGURES / pdf, width), name, fmt)

# ---- social preview (1200 x 630): the method figure on white ----
method = render(FIGURES / "proposed_method.pdf", 1120)
card = Image.new("RGB", (1200, 630), "white")
card.paste(method, ((1200 - method.width) // 2, (630 - method.height) // 2))
save(card, "social_preview", "png")

# ---- favicon: a phase wheel (hue = phase), the usual colour code of a complex phase ----
size = 256
wheel = Image.new("RGBA", (size, size), (0, 0, 0, 0))
px = wheel.load()
c = (size - 1) / 2.0
for y in range(size):
    for x in range(size):
        dx, dy = (x - c) / c, (y - c) / c
        r = (dx * dx + dy * dy) ** 0.5
        if 0.34 <= r <= 0.97:
            hue = (math.atan2(-dy, dx) / (2 * math.pi)) % 1.0
            red, green, blue = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
            edge = min(1.0, (0.97 - r) / 0.03, (r - 0.34) / 0.03)
            px[x, y] = (int(255 * red), int(255 * green), int(255 * blue), int(255 * max(0.0, edge)))
draw = ImageDraw.Draw(wheel)
draw.ellipse([c - 0.16 * c, c - 0.16 * c, c + 0.16 * c, c + 0.16 * c], fill=(51, 72, 160, 255))
wheel.save(OUT / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
wheel.resize((180, 180), Image.LANCZOS).save(OUT / "apple-touch-icon.png")
print("favicon.ico, apple-touch-icon.png")
