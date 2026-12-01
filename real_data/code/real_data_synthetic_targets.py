"""Synthetic resolution-target-like objects for training on the CXIDB-175 physics.

The real test object is a chrome-on-glass Siemens star, so training uses objects of the
same kind (glass with opaque chrome patterns) but never that specimen. Values are in
bare-glass units (glass amplitude <= 1, chrome `t_min`). The phase is flat by default
(max_phase=0), as for the real specimen (about 0.06 rad on glass): a real non-negative
object, matching the real_nonneg object model.

Two styles:

* "fine" (default): matched to the statistics of the real star measured by
  real_data_similarity.py -- detail down to the grid limit (Siemens stars with up to 240
  spokes, fine line gratings with 2-10 pixel periods, small letters and shapes), sharp
  lithographic edges, chrome transmission 3-10% of glass, and a smooth glass
  non-uniformity of 10-40% peak to peak (real glass: about +-10%);
* "coarse": the earlier generator (stars with 8-80 spokes, bars, letters, shapes, chrome 2%,
  uniform glass, smoother edges), kept to reproduce the first training run.
"""
from __future__ import annotations

import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def _star(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int, fine: bool) -> None:
    cx, cy = rng.uniform(0.1, 0.9, size=2) * size if fine else rng.uniform(0.25, 0.75, size=2) * size
    radius = rng.uniform(0.1, 0.7) * size if fine else rng.uniform(0.15, 0.6) * size
    spokes = int(np.exp(rng.uniform(np.log(16), np.log(240)))) if fine else int(rng.integers(8, 80))
    rotation = rng.uniform(0, 2 * np.pi)
    for k in range(spokes):
        a0 = rotation + 2 * np.pi * k / spokes
        a1 = a0 + np.pi / spokes
        pts = [(cx, cy)] + [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in np.linspace(a0, a1, 6)]
        draw.polygon(pts, fill=0)
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 4)) if fine else 1):
            ring = rng.uniform(0.1, 0.9) * radius if fine else rng.uniform(0.2, 0.6) * radius
            width = max(1, int(rng.uniform(0.005, 0.03) * radius)) if fine else max(1, int(rng.uniform(0.01, 0.04) * radius))
            draw.ellipse([cx - ring, cy - ring, cx + ring, cy + ring], outline=255 if fine and rng.random() < 0.5 else 0,
                         width=width)


def _bars(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int, fine: bool) -> None:
    for _ in range(int(rng.integers(1, 6))):
        x0, y0 = rng.uniform(0.05, 0.75, size=2) * size
        width = rng.uniform(1, 6) if fine else rng.uniform(2, 0.03 * size)
        length = rng.uniform(0.05, 0.3) * size
        vertical = rng.random() < 0.5
        for b in range(int(rng.integers(2, 12 if fine else 7))):
            off = b * 2 * width
            if vertical:
                draw.rectangle([x0 + off, y0, x0 + off + width, y0 + length], fill=0)
            else:
                draw.rectangle([x0, y0 + off, x0 + length, y0 + off + width], fill=0)


def _grating(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int, fine: bool) -> None:
    """A patch of parallel lines at a random angle, period 2-10 pixels (fine style only)."""
    del fine
    cx, cy = rng.uniform(0.1, 0.9, size=2) * size
    half = rng.uniform(0.05, 0.3) * size
    period = rng.uniform(2.0, 10.0)
    angle = rng.uniform(0, np.pi)
    d, n = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    for t in np.arange(-half, half, period):
        c = np.array([cx, cy]) + t * n
        w = period * rng.uniform(0.3, 0.7) / 2
        pts = [tuple(c + s * half * d + sw * w * n) for s, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        draw.polygon(pts, fill=0)


def _letters(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int, fine: bool) -> None:
    for _ in range(int(rng.integers(1, 8 if fine else 5))):
        lo, hi = (0.02, 0.15) if fine else (0.05, 0.25)
        try:
            font = ImageFont.truetype("arial.ttf", max(6, int(rng.uniform(lo, hi) * size)))
        except OSError:
            font = ImageFont.load_default()
        text = "".join(rng.choice(list(string.ascii_uppercase + string.digits), size=int(rng.integers(1, 5))))
        draw.text(tuple(rng.uniform(0.0, 0.85, size=2) * size), text, fill=0, font=font)


def _shapes(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int, fine: bool) -> None:
    for _ in range(int(rng.integers(2, 30 if fine else 12))):
        x0, y0 = rng.uniform(0, 0.9, size=2) * size
        w, h = rng.uniform(0.005 if fine else 0.02, 0.25, size=2) * size
        if rng.random() < 0.5:
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=0)
        else:
            n = int(rng.integers(3, 7))
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            pts = [(x0 + w * (1 + np.cos(a)) / 2, y0 + h * (1 + np.sin(a)) / 2) for a in ang]
            draw.polygon(pts, fill=0)


COARSE = {"star": _star, "bars": _bars, "letters": _letters, "shapes": _shapes}
FINE = {**COARSE, "grating": _grating}
# Fine style: the star dominates, as in the test specimen.
FINE_WEIGHTS = {"star": 0.45, "grating": 0.2, "bars": 0.15, "letters": 0.1, "shapes": 0.1}


def make_target(size: int, rng: np.random.Generator, t_min: float | None = None, max_phase: float = 0.0,
                style: str = "fine") -> np.ndarray:
    """One object (size x size): glass <= 1, chrome t_min, lithographic edges; flat phase unless max_phase > 0.

    t_min: chrome transmission; default uniform in [0.03, 0.10] ("fine") or 0.02 ("coarse").
    """
    fine = style == "fine"
    if style not in ("fine", "coarse"):
        raise ValueError(f"Unknown target style {style!r}")
    if t_min is None:
        t_min = rng.uniform(0.03, 0.10) if fine else 0.02
    img = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(img)
    if fine:
        names = list(FINE_WEIGHTS)
        kinds = rng.choice(names, size=int(rng.integers(1, 4)), replace=False, p=list(FINE_WEIGHTS.values()))
        if "star" not in kinds and rng.random() < 0.5:
            kinds = ["star", *kinds]
    else:
        kinds = rng.choice(list(COARSE), size=int(rng.integers(1, 4)), replace=False)
    for kind in kinds:
        (FINE if fine else COARSE)[kind](draw, rng, size, fine)
    mask = np.asarray(img, dtype=np.float32) / 255.0  # 1 glass, 0 chrome
    if rng.random() < (0.05 if fine else 0.15):
        mask = 1.0 - mask  # occasionally glass patterns on a chrome background
    # Finite edge width of lithographic patterns (sharper in the fine style).
    mask = gaussian_filter(mask, sigma=rng.uniform(0.3, 0.8) if fine else rng.uniform(0.5, 1.5))
    amplitude = t_min + (1.0 - t_min) * mask
    if fine:  # smooth glass non-uniformity, amplitude stays <= 1
        field = gaussian_filter(rng.standard_normal((size, size)), sigma=size / rng.uniform(4, 16))
        field = (field - field.min()) / max(field.max() - field.min(), 1e-8)
        amplitude = amplitude * (1.0 - rng.uniform(0.1, 0.4) * field)
    phase = np.zeros((size, size))
    if max_phase > 0:
        phase = gaussian_filter(rng.standard_normal((size, size)), sigma=size / 16)
        phase = phase / max(np.abs(phase).max(), 1e-8) * rng.uniform(0, max_phase)
    return (amplitude * np.exp(1j * phase)).astype(np.complex64)
