from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "ablations/runs/forward_far_vs_paper_near_difference.png"


def fft2c(value: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(value), norm="ortho"))


def ifft2c(value: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(value), norm="ortho"))


def main() -> None:
    size = 256
    wavelength = 670e-9
    distance = 0.16
    pixel_pitch = 6.5e-6

    rng = np.random.default_rng(0)
    mask = np.exp(1j * rng.uniform(-np.pi, np.pi, (size, size)))
    angular_frequency = 2.0 * np.pi * np.fft.fftshift(
        np.fft.fftfreq(size, d=pixel_pitch)
    )
    ky, kx = np.meshgrid(angular_frequency, angular_frequency, indexing="ij")
    k0 = 2.0 * np.pi / wavelength
    propagating = 1.0 - (kx / k0) ** 2 - (ky / k0) ** 2
    transfer = np.exp(-1j * k0 * distance * np.sqrt(np.maximum(propagating, 0.0)))
    transfer *= propagating >= 0.0

    paths = [
        ROOT / "data/ffhq256/validation/00000.png",
        ROOT / "data/ffhq256/validation/00001.png",
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))

    for row, path in enumerate(paths):
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
        phase_object = np.exp(1j * (2.0 * np.pi * gray - np.pi))
        encoded = phase_object * mask
        far = np.abs(fft2c(encoded)) ** 2
        near = np.abs(ifft2c(fft2c(encoded) * transfer)) ** 2

        # Log visualization with one shared scale for both detector images.
        scale = 20.0 / (0.5 * (far.mean() + near.mean()) + 1e-12)
        far_display = np.log1p(scale * far)
        near_display = np.log1p(scale * near)
        shared_max = max(float(far_display.max()), float(near_display.max()))
        difference = np.abs(near - far)

        far_centered = far - far.mean()
        near_centered = near - near.mean()
        correlation = float(
            np.sum(far_centered * near_centered)
            / np.sqrt(
                np.sum(far_centered**2) * np.sum(near_centered**2) + 1e-24
            )
        )
        nrmse = float(
            np.sqrt(np.sum((near - far) ** 2) / (np.sum(far**2) + 1e-24))
        )
        crop = np.s_[96:160, 96:160]

        axes[row, 0].imshow(gray, cmap="gray")
        axes[row, 1].imshow(far_display, cmap="magma", vmin=0, vmax=shared_max)
        axes[row, 2].imshow(near_display, cmap="magma", vmin=0, vmax=shared_max)
        axes[row, 3].imshow(difference, cmap="viridis")
        axes[row, 4].imshow(
            np.concatenate((far_display[crop], near_display[crop]), axis=1),
            cmap="magma",
            vmin=0,
            vmax=shared_max,
        )

        axes[row, 0].set_ylabel(f"Image {row + 1}", fontsize=12)
        axes[row, 3].text(
            0.03,
            0.97,
            f"corr = {correlation:.3f}\nNRMSE = {nrmse:.3f}",
            transform=axes[row, 3].transAxes,
            va="top",
            color="white",
            fontsize=10,
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
        )
        axes[row, 4].axvline(63.5, color="white", linewidth=1.2)
        axes[row, 4].text(0.23, 0.96, "Far", transform=axes[row, 4].transAxes,
                          ha="center", va="top", color="white")
        axes[row, 4].text(0.75, 0.96, "Near", transform=axes[row, 4].transAxes,
                          ha="center", va="top", color="white")

    titles = [
        "Phase image",
        r"Far detector $|\mathcal{F}(Dx)|^2$",
        r"Paper near detector $|P_z(Dx)|^2$",
        "Absolute intensity difference",
        "Central 64×64 crops",
    ]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=11)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    fig.suptitle(
        "Forward-model difference - same object and mask, 670 nm, z=16 cm, pitch=6.5 um",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
