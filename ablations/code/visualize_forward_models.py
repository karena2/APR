from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


def fft2c(value: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(value), norm="ortho")
    )


def ifft2c(value: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(value), norm="ortho")
    )


def display_intensity(field: np.ndarray) -> np.ndarray:
    intensity = np.abs(field) ** 2
    return np.log1p(20.0 * intensity / (intensity.mean() + 1e-12))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize far- and near-field forward models.")
    parser.add_argument("--wavelength-nm", type=float, default=670.0)
    parser.add_argument("--distance-cm", type=float, default=16.0)
    parser.add_argument("--pixel-pitch-um", type=float, default=6.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "ablations/runs/forward_model_two_images.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = [
        ROOT / "data/ffhq256/validation/00000.png",
        ROOT / "data/ffhq256/validation/00001.png",
    ]
    missing = [path for path in image_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing FFHQ examples: {missing}")

    size = 256
    rng = np.random.default_rng(args.seed)
    mask_phase = rng.uniform(-np.pi, np.pi, size=(size, size))
    coded_mask = np.exp(1j * mask_phase)

    wavelength = args.wavelength_nm * 1e-9
    distance = args.distance_cm * 1e-2
    pixel_pitch = args.pixel_pitch_um * 1e-6
    frequency_rad_m = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(size, d=pixel_pitch))
    ky, kx = np.meshgrid(frequency_rad_m, frequency_rad_m, indexing="ij")
    k0 = 2.0 * np.pi / wavelength
    propagating = 1.0 - (kx / k0) ** 2 - (ky / k0) ** 2
    transfer = np.exp(-1j * k0 * distance * np.sqrt(np.maximum(propagating, 0.0)))
    transfer *= propagating >= 0.0

    fig, axes = plt.subplots(2, 6, figsize=(17, 6.3))
    column_titles = [
        "Input image",
        r"Phase object $x=e^{i\phi}$",
        r"Coded mask $D=e^{iM}$",
        r"Encoded object $Dx$",
        r"Far field $|\mathcal{F}(Dx)|^2$",
        r"Near field $|\mathcal{P}_z(Dx)|^2$",
    ]

    for row, path in enumerate(image_paths):
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
        phase = 2.0 * np.pi * gray - np.pi
        phase_object = np.exp(1j * phase)
        encoded = phase_object * coded_mask
        far_field = fft2c(encoded)
        near_field = ifft2c(fft2c(encoded) * transfer)
        panels = [
            gray,
            np.angle(phase_object),
            mask_phase,
            np.angle(encoded),
            display_intensity(far_field),
            display_intensity(near_field),
        ]
        cmaps = ["gray", "twilight", "twilight", "twilight", "magma", "magma"]
        for col, (panel, cmap) in enumerate(zip(panels, cmaps)):
            axes[row, col].imshow(panel, cmap=cmap)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(column_titles[col], fontsize=11)
            if col == 0:
                axes[row, col].set_ylabel(f"Image {row + 1}", fontsize=12)

    for row in range(2):
        for col in range(5):
            fig.text(
                (axes[row, col].get_position().x1 + axes[row, col + 1].get_position().x0) / 2,
                (axes[row, col].get_position().y0 + axes[row, col].get_position().y1) / 2,
                "→",
                ha="center",
                va="center",
                fontsize=17,
                color="#444444",
            )

    fig.suptitle(
        "Coded diffraction forward models — "
        f"λ={args.wavelength_nm:g} nm, z={args.distance_cm:g} cm, "
        f"pixel pitch={args.pixel_pitch_um:g} μm, L=1",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "Paper near field: Pz(u) = F⁻¹{F(u) · exp[−ik₀z√(1−(kx/k₀)²−(ky/k₀)²)]}; "
        "detector records intensity only.",
        ha="center",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.035, right=0.995, top=0.91, bottom=0.08, wspace=0.06, hspace=0.08)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    print(args.output)
    print(args.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
