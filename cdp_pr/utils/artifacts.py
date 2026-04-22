from __future__ import annotations

import csv
from pathlib import Path

from cdp_pr.utils.io import ensure_parent_dir
from cdp_pr.utils.metrics import align_to_ground_truth, phase_image


def write_history_csv(history: dict[str, list[float]], path: str | Path) -> Path:
    output_path = Path(path)
    ensure_parent_dir(output_path)
    preferred = ["iter", "loss", "psnr", "field_residual", "prior_residual", "field_dual_residual", "prior_dual_residual"]
    keys = [key for key in preferred if key in history]
    keys.extend(key for key in history if key not in keys)

    rows = zip(*(history.get(key, []) for key in keys))
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for row in rows:
            writer.writerow(row)
    return output_path


def save_history_plot(history: dict[str, list[float]], path: str | Path) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    output_path = Path(path)
    ensure_parent_dir(output_path)

    has_psnr = "psnr" in history and len(history["psnr"]) > 0
    fig, axes = plt.subplots(1, 2 if has_psnr else 1, figsize=(11.0 if has_psnr else 5.5, 4.0))
    if not isinstance(axes, (list, tuple)):
        axes = [axes] if not hasattr(axes, "flat") else list(axes.flat)

    if has_psnr:
        axes[0].plot(history["iter"], history["psnr"], linewidth=1.8)
        axes[0].set_title("PSNR")
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("dB")
        axes[0].grid(True, alpha=0.3)
        loss_ax = axes[1]
    else:
        loss_ax = axes[0]

    loss_ax.plot(history["iter"], [max(float(v), 1e-12) for v in history["loss"]], linewidth=1.8)
    loss_ax.set_title("Loss")
    loss_ax.set_xlabel("Iteration")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_yscale("log")
    loss_ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_reconstruction_plot(
    x_true,
    x_init,
    x_hat,
    image_size: int,
    path: str | Path,
    title: str,
    init_psnr_db: float | None = None,
    final_psnr_db: float | None = None,
    final_loss: float | None = None,
    refined_psnr_db: float | None = None,
    refined_loss: float | None = None,
) -> Path | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    output_path = Path(path)
    ensure_parent_dir(output_path)

    x_init_aligned = align_to_ground_truth(x_init, x_true)
    x_hat_aligned = align_to_ground_truth(x_hat, x_true)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.8))
    axes[0].imshow(phase_image(x_true, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title("GT")
    axes[1].imshow(phase_image(x_init_aligned, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    init_title = "Init"
    if init_psnr_db is not None:
        init_title = f"Init\nPSNR={float(init_psnr_db):.2f} dB"
    axes[1].set_title(init_title)
    axes[2].imshow(phase_image(x_hat_aligned, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    recon_lines = ["Recon"]
    if final_psnr_db is not None:
        recon_lines.append(f"PSNR={float(final_psnr_db):.2f} dB")
    if final_loss is not None:
        recon_lines.append(f"Loss={float(final_loss):.3e}")
    if refined_psnr_db is not None:
        recon_lines.append(f"Refined PSNR={float(refined_psnr_db):.2f} dB")
    if refined_loss is not None:
        recon_lines.append(f"Refined Loss={float(refined_loss):.3e}")
    axes[2].set_title("\n".join(recon_lines))
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path
