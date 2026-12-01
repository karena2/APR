"""Export, for the single-image samples of Figs. 2-3 and of the binary-mask supplementary figure, everything the
figures need into one compressed .npz per source run plus a .json with scalars (read-only on the run folders).

    python theory/code/export_fig_data.py   ->  runs/single_image_updates_20261201/export/<run>.npz / .json
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(r"C:\Users\usuario\Documents\Agentic-Nonlinear")
sys.path.insert(0, str(ROOT))
from baselines.common import branch_aligned_phase_display, observation_display_image  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402

UPD = ROOT / "runs" / "single_image_updates_20261201"
OUT = UPD / "export"
OUT.mkdir(parents=True, exist_ok=True)
# source run -> folder of the updated baselines run on the same measurement
SOURCES = {
    "nala_20260506_005106": "nala_uniform",       # Fig. 3 (A)
    "nala_20260506_183522": "nala_uniform",       # Fig. 2 (A): same measurement, another APR rollout
    "00117_20260506_081832": "ffhq00117_uniform",  # Figs. 2 (B) and 3 (B)
    "nala_20260506_080426": "nala_binary",        # supplementary figure
}
N = 256
# continuation of the TFPnP actor past its 30 iterations (theory/code/tfpnp_horizon_check.py), per updated-baseline folder
HORIZON = {"nala_uniform": "A_nala_uniform", "ffhq00117_uniform": "B_ffhq00117_uniform", "nala_binary": "C_nala_binary"}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def display_and_psnr(x_hat, x_true, gt_gray):
    aligned = align_to_ground_truth(x_hat, x_true)
    disp = branch_aligned_phase_display(aligned, x_true, gt_gray, N).numpy().astype(np.float32)
    return disp, float(compute_global_phase_psnr(x_hat, x_true))


for run_name, upd_name in SOURCES.items():
    run = ROOT / "runs" / "single_image" / run_name
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    base = next(p for p in (run / "baseline_final").iterdir() if p.is_dir())
    png = np.asarray(Image.open(run / "dataset" / "validation" / "sample_000000.png").convert("L"), dtype=np.uint8)
    gt_gray = torch.as_tensor(png.astype(np.float32).reshape(1, -1) / 255.0)

    arrays = {"gt_png": png}
    info = {"run": run_name, "selected_methods": manifest["selected_methods"], "methods": {}, "checks": {}}
    ref = load(base / "B8A" / "reconstructions" / "sample_000000.pt")
    x_true, y_ref = ref["x_true"], ref["y"]
    # the stored ground truth must be the phase object of the dataset image
    phase = (2.0 * math.pi * gt_gray) - math.pi
    info["checks"]["x_true_vs_png_max_abs"] = float((x_true - torch.exp(1j * phase).to(x_true.dtype)).abs().max())
    arrays["y_disp"] = observation_display_image(y_ref, N).numpy().astype(np.float32)

    method_dirs = sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "reconstructions" / "sample_000000.pt").exists())
    for m in method_dirs:
        pay = load(base / m / "reconstructions" / "sample_000000.pt")
        disp, psnr = display_and_psnr(pay["x_hat"], pay["x_true"], gt_gray)
        arrays["disp_" + m] = disp
        met = pay["metrics"]
        info["methods"][m] = {
            "psnr": psnr, "psnr_stored": float(met["phase_psnr_db"]), "init_psnr": float(met.get("init_phase_psnr_db", float("nan"))),
            "iterations": int(met.get("iterations", -1)),
            "y_max_abs_diff_vs_B8A": float((pay["y"] - y_ref).abs().max()),
            "x_true_max_abs_diff_vs_B8A": float((pay["x_true"] - x_true).abs().max()),
        }
        if "logs" in pay and pay["logs"]:
            arrays["curve_" + m] = np.array([[lg["iteration"], lg["phase_psnr_db"]] for lg in pay["logs"]], dtype=np.float64)
        if "actions" in pay:
            acts = pay["actions"]
            info["methods"][m]["action_keys"] = sorted(acts[0].keys())
            for key in ("solver", "likelihood", "prior"):
                arrays["act_%s_%s" % (key, m)] = np.array([a[key] for a in acts])
            for key in ("step_size", "admm_rho", "raar_beta", "prior_strength"):
                arrays["act_%s_%s" % (key, m)] = np.array([float(a[key]) for a in acts], dtype=np.float64)
            with (base / m / "action_trace.csv").open(encoding="utf-8", newline="") as h:
                rows = list(csv.DictReader(h))
            arrays["act_psnr_" + m] = np.array([float(r["psnr"]) for r in rows], dtype=np.float64)
            rep = json.loads((base / m / "report.json").read_text(encoding="utf-8"))
            info["methods"][m]["agent"] = rep.get("agent")
            info["methods"][m]["action_summary"] = rep.get("action_summary")
            info["methods"][m]["config_init"] = rep.get("config", {}).get("init")

    # consolidated convergence tables written by tools/run_single_image_baselines.py (what the original figure used)
    conv = {}
    for name in ("convergence_agent.csv", "convergence_traditional.csv", "convergence_unrolled.csv"):
        with (run / "assets" / name).open(encoding="utf-8", newline="") as h:
            for r in csv.DictReader(h):
                conv.setdefault(r["method"], {"label": r["label"], "source": r["source"], "pts": []})["pts"].append(
                    (float(r["iteration"]), float(r["phase_psnr_db"])))
    for m, c in conv.items():
        arrays["conv_" + m] = np.array(c["pts"], dtype=np.float64)
    info["convergence"] = {m: {"label": c["label"], "source": c["source"], "n": len(c["pts"])} for m, c in conv.items()}

    # ---- updated baselines on the same measurement ----
    for m in ("B6F", "B14A"):
        pay = load(UPD / upd_name / m / "reconstructions" / "sample_000000.pt")
        disp, psnr = display_and_psnr(pay["x_hat"], pay["x_true"], gt_gray)
        arrays["disp_" + m] = disp
        met = pay["metrics"]
        entry = {
            "psnr": psnr, "psnr_stored": float(met["phase_psnr_db"]), "iterations": int(met["iterations"]),
            "y_max_abs_diff_vs_B8A": float((pay["y"] - y_ref).abs().max()),
            "y_rel_diff_vs_B8A": float((pay["y"] - y_ref).norm() / y_ref.norm()),
            "x_true_max_abs_diff_vs_B8A": float((pay["x_true"] - x_true).abs().max()),
            "runtime_sec": float(met.get("runtime_sec", float("nan"))),
        }
        if m == "B6F":
            logs = pay["logs"]
            arrays["curve_B6F"] = np.array([[lg["iteration"], lg["phase_psnr_db"], lg["timestep"]] for lg in logs], dtype=np.float64)
            entry["metadata"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in pay["metadata"].items()}
        else:
            entry["init_psnr"] = float(met["init_phase_psnr_db"])
            entry["psnr_per_decision"] = [float(v) for v in met["psnr_per_decision"]]
            entry["policy_steps"] = int(met["policy_steps"])
            entry["stopped_early"] = bool(met["stopped_early"])
            x0d, x0p = display_and_psnr(pay["x0"], pay["x_true"], gt_gray)
            entry["init_psnr_recomputed"] = x0p
            # parameters chosen by the actor: per decision, (sigma_d, mu, tau) of each of the next `action_pack` iterations
            rep = json.loads((UPD / upd_name / m / "report.json").read_text(encoding="utf-8"))
            assert abs(float(rep["rows"][0]["phase_psnr_db"]) - float(met["phase_psnr_db"])) < 1e-6
            entry["policy_trace"] = rep["rows"][0]["policy_trace"]
            entry["action_range"] = rep["config"]["action_range"]
            entry["action_pack"] = int(rep["config"]["action_pack"])
            entry["eval_stop"] = bool(rep["config"]["eval_stop"])
            entry["pipeline"] = {k: rep["pipeline"][k] for k in ("init", "solver", "likelihood", "prior", "policy")}
            # the same actor run for 120 decisions (600 iterations): the index of the decision that it receives advances as
            # in training and keeps its last training value after the sixth decision, so the first 30 iterations are the
            # run above
            ext = UPD / "horizon_check" / (HORIZON[upd_name] + "_held_120") / "report.json"
            if ext.exists():
                row = json.loads(ext.read_text(encoding="utf-8"))["rows"][0]
                n0 = len(entry["psnr_per_decision"])
                assert max(abs(a - b) for a, b in zip(row["psnr_per_decision"][:n0], entry["psnr_per_decision"])) < 1e-4
                assert row["policy_trace"][n0 - 2]["mu"] == entry["policy_trace"][n0 - 2]["mu"]
                entry["extended"] = {"mode": "held", "decisions": len(row["policy_trace"]), "iterations": int(row["iterations"]),
                                     "psnr_per_decision": [float(v) for v in row["psnr_per_decision"]],
                                     "policy_trace": row["policy_trace"], "runtime_sec": float(row["runtime_sec"])}
        info["methods"][m] = entry

    np.savez_compressed(OUT / (run_name + ".npz"), **arrays)
    (OUT / (run_name + ".json")).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print("=" * 80)
    print(run_name, "->", upd_name, "| arrays:", len(arrays), "| x_true vs png:", info["checks"]["x_true_vs_png_max_abs"])
    for m in manifest["selected_methods"] + ["B6F", "B14A"]:
        e = info["methods"][m]
        print("   %-5s psnr=%.3f (stored %.3f)  iters=%s  |y-y_ref|max=%.3e" % (m, e["psnr"], e["psnr_stored"], e["iterations"], e["y_max_abs_diff_vs_B8A"]))
    e = info["methods"]["B14A"]
    print("   B14A init %.3f -> per decision %s" % (e["init_psnr"], ["%.2f" % v for v in e["psnr_per_decision"]]))
    print("   B14A pipeline %s | %d decisions x %d iterations | parameters %s" % (
        e["pipeline"], len(e["policy_trace"]), e["action_pack"], sorted(e["action_range"])))
    if "extended" in e:
        x = e["extended"]
        print("   B14A continued to %d iterations (%s): PSNR at 30 / 60 / 100 / 300 / 600 = %s" % (
            x["iterations"], x["mode"], " / ".join("%.2f" % x["psnr_per_decision"][i] for i in (6, 12, 20, 60, 120))))
    c = arrays["curve_B6F"]
    idx = [0, 99, 199, 399, 599, 799, 899, 949, 989, 999]
    print("   B6F trajectory (iteration: psnr):", ", ".join("%d: %.2f" % (c[i, 0], c[i, 1]) for i in idx if i < len(c)), "| max %.2f at %d" % (c[:, 1].max(), c[int(c[:, 1].argmax()), 0]))
print("done ->", OUT)
