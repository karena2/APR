"""Shared utilities for the CXIDB-175 real-data evaluation.

* loading the ptychographic calibration produced by real_data_calibrate.py,
* extracting the reference object patch seen by a given scan frame,
* Fourier resampling between the probe grid and the coarser object grid,
* registration and metrics for single-frame reconstructions (magnitude and phase scored separately).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import fourier_shift
from skimage.metrics import structural_similarity
from skimage.registration import phase_cross_correlation

from cdtools import tools
from cdtools.datasets import Ptycho2DDataset
from cdtools.models import FancyPtycho

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "real_data" / "data" / "CXIDB_ID_175"
PTYCHO_CXI = DATA_DIR / "Optical_Data_ptycho.cxi"
CALIB_DIR = REPO / "real_data" / "runs" / "real_data_calibration"


def load_calibrated_model(calib_dir: Path = CALIB_DIR, device: str = "cpu") -> tuple[FancyPtycho, dict, dict]:
    """Return the calibrated FancyPtycho model, its results dict, and the held-out split."""
    results = tools.data.h5_to_nested_dict(str(calib_dir / "calibration.h5"))
    model = FancyPtycho.from_results_dict(results, units="mm")
    model.to(device=device)
    with open(calib_dir / "heldout.json", encoding="utf-8") as fh:
        split = json.load(fh)
    return model, results, split


def load_dataset(device: str = "cpu") -> Ptycho2DDataset:
    dataset = Ptycho2DDataset.from_cxi(str(PTYCHO_CXI))
    dataset.get_as(device=device)
    return dataset


def frame_pixel_translation(model: FancyPtycho, dataset: Ptycho2DDataset, index: int) -> np.ndarray:
    """Top-left pixel position (row, col) of the probe window for one frame, as used in the fit."""
    translations = dataset.translations[index : index + 1].to(model.obj_basis.device)
    pix = tools.interactions.translations_to_pixel(model.obj_basis, translations, surface_normal=model.surface_normal)
    pix = pix - model.min_translation
    if getattr(model, "translation_offsets", None) is not None:
        pix = pix + model.translation_scale * model.translation_offsets[index : index + 1]
    return pix[0].detach().cpu().numpy()


def reference_patch(model: FancyPtycho, dataset: Ptycho2DDataset, index: int) -> np.ndarray:
    """Reference object on the probe grid for frame `index`, with sub-pixel shift applied."""
    obj = model.obj.detach().cpu().numpy()
    obj = obj[0] if obj.ndim == 3 else obj
    probe_shape = model.probe.shape[-2:]
    pix = frame_pixel_translation(model, dataset, index)
    r0, c0 = np.floor(pix).astype(int)
    frac = pix - np.array([r0, c0])
    pad = 2
    window = obj[r0 - pad : r0 + probe_shape[0] + pad, c0 - pad : c0 + probe_shape[1] + pad]
    shifted = np.fft.ifft2(fourier_shift(np.fft.fft2(window), -frac))
    return shifted[pad : pad + probe_shape[0], pad : pad + probe_shape[1]]


def probe_support(probe: np.ndarray, rel_threshold: float = 0.2, erode: int = 10) -> np.ndarray:
    """Boolean region where the probe illuminates the object, eroded to avoid the aperture edge."""
    from scipy.ndimage import binary_erosion, label, uniform_filter

    amp = uniform_filter(np.abs(probe), size=15)
    mask = amp > rel_threshold * amp.max()
    # Keep only the main illuminated disk (drops wrap-around slivers at the window edge).
    labels, n = label(mask)
    if n > 1:
        sizes = np.bincount(labels.ravel())[1:]
        mask = labels == (np.argmax(sizes) + 1)
    return binary_erosion(mask, iterations=erode) if erode > 0 else mask


def fourier_resample(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Band-limited resampling by cropping or zero-padding the centered spectrum (energy-preserving mean)."""
    spec = np.fft.fftshift(np.fft.fft2(img))
    h, w = img.shape
    H, W = shape
    out = np.zeros((H, W), dtype=complex)
    hh, ww = min(h, H), min(w, W)
    out[(H - hh) // 2 : (H - hh) // 2 + hh, (W - ww) // 2 : (W - ww) // 2 + ww] = spec[
        (h - hh) // 2 : (h - hh) // 2 + hh, (w - ww) // 2 : (w - ww) // 2 + ww
    ]
    return np.fft.ifft2(np.fft.ifftshift(out)) * (H * W) / (h * w)


def downsample_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    fy, fx = mask.shape[0] // shape[0], mask.shape[1] // shape[1]
    return mask[: shape[0] * fy, : shape[1] * fx].reshape(shape[0], fy, shape[1], fx).all(axis=(1, 3))


def support_ssim(amp_est: np.ndarray, amp_ref: np.ndarray, support: np.ndarray, data_range: float) -> float:
    """Mean of the SSIM map over the support only (pixels outside the illuminated disk carry no data)."""
    _, ssim_map = structural_similarity(amp_est, amp_ref, data_range=data_range, full=True)
    return float(ssim_map[support].mean())


GLASS_LEVEL_FRACTION = 0.5  # |ref| above this fraction of the glass level is bare glass
CHROME_LEVEL_FRACTION = 0.2  # |ref| below this fraction of the glass level is chrome


def best_shift(est: np.ndarray, ref: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Sub-pixel shift of `est` that minimizes the magnitude error to `ref` inside `support`.

    The reference patch of a held-out frame is cut at its nominal (unrefined) scan position, which
    is off by 0.5-1.5 object pixels, so the shift must be estimated. Cross-correlating the
    support-masked magnitudes underestimates it (the common support pulls it toward zero) and is
    not idempotent, so the cross-correlation estimate is refined by Nelder-Mead on the magnitude
    MSE with the real scale fitted in closed form. Re-aligning an aligned estimate gives ~0 shift.
    """
    from scipy.optimize import minimize

    spec = np.fft.fft2(est)
    amp_ref = np.abs(ref[support])

    def cost(shift):
        amp = np.abs(np.fft.ifft2(fourier_shift(spec, shift))[support])
        scale = amp @ amp_ref / max(amp @ amp, 1e-12)
        return float(np.mean((scale * amp - amp_ref) ** 2))

    start, _, _ = phase_cross_correlation(np.abs(ref) * support, np.abs(est) * support, upsample_factor=20)
    return minimize(cost, start, method="Nelder-Mead", options={"xatol": 0.005, "fatol": 1e-12}).x


def register_and_score(est: np.ndarray, ref: np.ndarray, support: np.ndarray, shift=None) -> dict:
    """Align a reconstruction to the reference and score magnitude and phase separately (scoring v2).

    The object is a chrome-on-glass amplitude object: its information is in the magnitude, and its
    phase is flat on glass and undefined on chrome. Ambiguities removed: a sub-pixel shift (unrefined
    reference positions, see best_shift), a positive scale (bare-glass units vs ptychographic units),
    and the global phase (intensity data are blind to it).

    * magnitude_psnr_db / magnitude_ssim: |est| scaled by the real least-squares factor
      <|e|,|r|>/<|e|,|e|> inside the support; independent of the estimate's phase. (The earlier
      "amplitude" metrics used a complex scale, which let phase errors lower the magnitude score.)
    * phase_rms_glass_rad: RMS of the wrapped phase difference on bare glass, after removing the
      global phase; the reference phase is only defined where light passes.
    * chrome_glass_ratio: median magnitude on chrome / on glass (reference: about 0.07).
    * complex_nrmse: ||alpha e - r|| / ||r|| with the complex least-squares scalar alpha.
    * aligned: the shifted estimate times scale * exp(-i global phase), in the reference's units.

    shift: reuse a known alignment shift (e.g. the one of a run's final iterate for all its iterates).
    """
    if shift is None:
        shift = best_shift(est, ref, support)
    est_reg = np.fft.ifft2(fourier_shift(np.fft.fft2(est), shift))
    e, r = est_reg[support], ref[support]
    amp_e, amp_r = np.abs(e), np.abs(r)
    peak = amp_r.max()
    scale = float(amp_e @ amp_r / max(amp_e @ amp_e, 1e-12))
    psnr_mag = 10 * np.log10(peak**2 / np.mean((scale * amp_e - amp_r) ** 2))
    ssim_mag = support_ssim(scale * np.abs(est_reg), np.abs(ref), support, peak)

    level = np.percentile(amp_r, 95)
    glass = amp_r > GLASS_LEVEL_FRACTION * level
    chrome = amp_r < CHROME_LEVEL_FRACTION * level
    diff = np.angle(e[glass] * np.conj(r[glass]))
    global_phase = np.angle(np.mean(np.exp(1j * diff)))
    phase_rms = float(np.sqrt(np.mean(np.angle(np.exp(1j * (diff - global_phase))) ** 2)))
    contrast = float(np.median(amp_e[chrome]) / max(np.median(amp_e[glass]), 1e-12))

    alpha = np.vdot(e, r) / max(np.vdot(e, e).real, 1e-12)
    nrmse = float(np.linalg.norm(alpha * e - r) / np.linalg.norm(r))
    return {
        "scoring": "v2",
        "shift_px": [float(s) for s in shift],
        "magnitude_psnr_db": float(psnr_mag),
        "magnitude_ssim": float(ssim_mag),
        "phase_rms_glass_rad": phase_rms,
        "chrome_glass_ratio": contrast,
        "complex_nrmse": nrmse,
        "aligned": scale * np.exp(-1j * global_phase) * est_reg,
    }


SCORE_KEYS = ("magnitude_psnr_db", "magnitude_ssim", "phase_rms_glass_rad", "chrome_glass_ratio", "complex_nrmse")


def to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)
