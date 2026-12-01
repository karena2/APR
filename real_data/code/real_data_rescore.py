"""Re-score every saved CXIDB-175 run with scoring v2 (no reconstruction is re-run).

Scoring v2 (real_data_common.register_and_score) aligns each estimate to the unrefined reference
position and scores magnitude and phase separately: magnitude PSNR/SSIM, phase error on glass,
chrome/glass ratio and complex NRMSE. For every run folder with frame_XXX.npz files (including the
per-method folders of the baseline runs) this writes scores_v2.json next to the original
summary.json, which is left unchanged. real_data_report.py builds the table from these files.

Usage (from the repository root):
    python real_data/code/real_data_rescore.py            # only folders without scores_v2.json
    python real_data/code/real_data_rescore.py --force    # re-score everything
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from real_data_common import SCORE_KEYS, register_and_score  # noqa: E402

RUNS = Path(__file__).resolve().parents[2] / "real_data" / "runs"


def run_info(folder: Path) -> dict:
    """Label and object model from the run's summary.json (runs before the option existed are passive)."""
    summary = folder / "summary.json"
    # real_data_budget_figures.py (folders real_data_budgetNNN/<method>) always installs real_nonneg.
    budget = folder.parent.name.startswith("real_data_budget")
    info = {"label": folder.name, "object_model": "real_nonneg" if budget else "passive"}
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        info["label"] = data.get("label", folder.name)
        info["object_model"] = data.get("object_model", "passive")
        frames = {int(r["frame"]): r for r in data.get("frames", [])}
        info["time_s"] = {k: v.get("time_s") for k, v in frames.items()}
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    folders = sorted({p.parent for p in RUNS.rglob("frame_*.npz")})
    for folder in folders:
        out = folder / "scores_v2.json"
        if out.exists() and not args.force:
            continue
        info = run_info(folder)
        rows = []
        for path in sorted(folder.glob("frame_*.npz")):
            data = np.load(path)
            scores = register_and_score(data["estimate"], data["reference"], data["support"].astype(bool))
            scores.pop("aligned")
            frame = int(path.stem.split("_")[1])
            rows.append({"frame": frame, **scores, "time_s": info.get("time_s", {}).get(frame)})
        keys = [*SCORE_KEYS, "time_s"]
        result = {
            "scoring": "v2",
            "label": info["label"],
            "object_model": info["object_model"],
            "n_frames": len(rows),
            "frames": rows,
            "mean": {k: float(np.mean([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows)
                     else None for k in keys},
            "std": {k: float(np.std([r[k] for r in rows])) for k in SCORE_KEYS},
        }
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        m = result["mean"]
        print(f"{folder.relative_to(RUNS)}: magnitude PSNR {m['magnitude_psnr_db']:.2f} dB, SSIM {m['magnitude_ssim']:.3f}, "
              f"phase {m['phase_rms_glass_rad']:.3f} rad, chrome/glass {m['chrome_glass_ratio']:.3f} "
              f"({info['object_model']}, {len(rows)} frames)", flush=True)


if __name__ == "__main__":
    main()
