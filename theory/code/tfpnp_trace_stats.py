"""Parameters chosen by the learned TFPnP actor over the test images of Table 1 (read-only on the run folders).

For every condition evaluated without the stopping rule (runs/baselines/B14A_tfpnp_L4train_L1eval/*_nostop), reads the
per-image policy trace of report.json: six decisions, each with (sigma_d, mu, tau) for the next five iterations. The
values are normalized to the output ranges of the actor (sigma_d / (70/255), mu / 1, tau / 2), i.e. they are the
sigmoid outputs of the actor.

    python theory/code/tfpnp_trace_stats.py  ->  runs/single_image_updates_20261201/export/tfpnp_trace_stats.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\usuario\Documents\Agentic-Nonlinear")
BASE = ROOT / "runs" / "baselines" / "B14A_tfpnp_L4train_L1eval"
OUT = ROOT / "runs" / "single_image_updates_20261201" / "export" / "tfpnp_trace_stats.json"
NAMES = ("sigma_d", "mu", "tau")

out = {}
for d in sorted(BASE.glob("*_nostop")):
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    rows = rep["rows"]
    rng = rep["config"]["action_range"]
    pack = int(rep["config"]["action_pack"])
    full = [r for r in rows if len(r["policy_trace"]) == int(rep["config"]["eval_max_episode_step"])]
    # u[image, parameter, decision, position in the pack], normalized to [0, 1]
    u = np.array([[[(np.array(t[n], dtype=np.float64) - float(rng[n]["shift"])) / float(rng[n]["scale"]) for t in r["policy_trace"]]
                   for n in NAMES] for r in full])
    n_img, _, n_dec, _ = u.shape
    flat = u.reshape(n_img, 3, n_dec * pack)
    std_img = flat.std(axis=0)                      # across images, per parameter and iteration
    rng_img = flat.max(axis=0) - flat.min(axis=0)
    late = u[:, :, 1:, :]                           # decisions 2..6
    std_dec = late.std(axis=2)                      # across decisions 2..6, per image, parameter and position
    rng_dec = late.max(axis=2) - late.min(axis=2)
    psnr = np.array([float(r["phase_psnr_db"]) for r in rows])
    stop = np.array([[bool(t["stop"]) for t in r["policy_trace"]] for r in full])
    out[d.name] = {
        "num_images": len(rows), "num_images_full_trace": n_img, "decisions": n_dec, "action_pack": pack,
        "config": {k: rep["config"][k] for k in ("num_masks", "mask_type", "snr_db", "init", "eval_stop", "data_dir")},
        "psnr_mean": float(psnr.mean()), "psnr_std": float(psnr.std()),
        "mean": {n: flat[:, i].mean(axis=0).tolist() for i, n in enumerate(NAMES)},
        "std_across_images": {n: std_img[i].tolist() for i, n in enumerate(NAMES)},
        "max_std_across_images": {n: float(std_img[i].max()) for i, n in enumerate(NAMES)},
        "max_range_across_images": {n: float(rng_img[i].max()) for i, n in enumerate(NAMES)},
        "max_std_across_decisions_2to6": {n: float(std_dec[:, i].max()) for i, n in enumerate(NAMES)},
        "max_range_across_decisions_2to6": {n: float(rng_dec[:, i].max()) for i, n in enumerate(NAMES)},
        "mean_pattern_decisions_2to6": {n: late[:, i].mean(axis=(0, 1)).tolist() for i, n in enumerate(NAMES)},
        "first_decision_mean": {n: u[:, i, 0].mean(axis=0).tolist() for i, n in enumerate(NAMES)},
        "stop_preferred_fraction_per_decision": stop.mean(axis=0).tolist(),
        "mu_below_1e-3_fraction_per_position": (u[:, 1] < 1e-3).mean(axis=(0, 1)).tolist(),
    }
    e = out[d.name]
    print("%-36s n=%d  PSNR %.2f +- %.2f | max std over images: sigma %.4f mu %.4f tau %.4f | max range over images: %.3f %.3f %.3f | "
          "max range over decisions 2-6: %.3f %.3f %.3f" % (
              d.name, n_img, e["psnr_mean"], e["psnr_std"], *[e["max_std_across_images"][n] for n in NAMES],
              *[e["max_range_across_images"][n] for n in NAMES], *[e["max_range_across_decisions_2to6"][n] for n in NAMES]))
    print("     pattern of decisions 2-6 (mean):", {n: np.round(e["mean_pattern_decisions_2to6"][n], 3).tolist() for n in NAMES})
    print("     first decision (mean):          ", {n: np.round(e["first_decision_mean"][n], 3).tolist() for n in NAMES})
    print("     stop preferred, per decision:", np.round(e["stop_preferred_fraction_per_decision"], 3).tolist(),
          "| mu < 1e-3, per position:", np.round(e["mu_below_1e-3_fraction_per_position"], 3).tolist())
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", OUT)
