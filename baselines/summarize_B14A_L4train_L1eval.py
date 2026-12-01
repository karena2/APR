import csv
import json
from pathlib import Path
from statistics import mean, pstdev

root = Path("runs/baselines/B14A_tfpnp_L4train_L1eval")
reference = {  # actor trained at the tested number of snapshots (L=1, 30 dB), already in the paper
    "ffhq_uniform_30dB": "runs/baselines/B14A_tfpnp_learned",
    "ffhq_uniform_25dB": "runs/baselines/Baseline_final/ffhq256_uniform_phase_snapshots1_snr25dB/B14A",
    "ffhq_binary_30dB": "runs/baselines/Baseline_final/ffhq256_binary_j_snapshots1_snr30dB/B14A",
    "ffhq_gaussian_30dB": "runs/baselines/Baseline_final/ffhq256_gaussian_snapshots1_snr30dB/B14A",
    "bsds_uniform_30dB": "runs/baselines/Baseline_final/BSDS500_uniform_phase_snapshots1_snr30dB_run02/B14A",
    "ffhq_uniform_20dB": "runs/baselines/Baseline_final/ffhq256_uniform_phase_snapshots1_snr20dB/B14A",
}


def load(directory):
    path = Path(directory) / "per_sample.csv"
    if not path.exists():
        return None
    return list(csv.DictReader(path.open(encoding="utf-8")))


out = {}
print(f"{'run':40s} {'n':>4s} {'PSNR':>14s} {'init':>7s} {'iters':>6s} {'stop%':>6s} {'L1-actor':>14s} {'paired diff':>12s}")
for run in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = load(run)
    if rows is None:
        continue
    psnr = [float(r["phase_psnr_db"]) for r in rows]
    init = [float(r["init_phase_psnr_db"]) for r in rows]
    iters = [int(r["iterations"]) for r in rows]
    stop = sum(r["stopped_early"] == "True" for r in rows) / len(rows)
    key = run.name.split("_", 1)[1].replace("_nostop", "")
    ref_rows = load(reference.get(key, "")) if key in reference else None
    ref_txt, diff_txt, ref_mean, diff = "", "", None, None
    if ref_rows and len(ref_rows) == len(rows):
        ref = [float(r["phase_psnr_db"]) for r in ref_rows]
        assert [r["image_path"] for r in ref_rows] == [r["image_path"] for r in rows]
        ref_mean = mean(ref)
        diff = [a - b for a, b in zip(psnr, ref)]
        ref_txt = f"{ref_mean:6.2f}+-{pstdev(ref):4.2f}"
        diff_txt = f"{mean(diff):+6.2f}"
    print(f"{run.name:40s} {len(rows):4d} {mean(psnr):6.2f}+-{pstdev(psnr):4.2f} {mean(init):7.2f} {mean(iters):6.1f} "
          f"{100 * stop:5.0f}% {ref_txt:>14s} {diff_txt:>12s}")
    out[run.name] = {"n": len(rows), "psnr_mean": mean(psnr), "psnr_std": pstdev(psnr), "init_mean": mean(init),
                     "iterations_mean": mean(iters), "stopped_early_fraction": stop, "L1_actor_mean": ref_mean,
                     "paired_diff_vs_L1_actor": mean(diff) if diff else None}
(root / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
