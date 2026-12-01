"""Run the two updated baselines of Table 1 on the single-image samples of Figs. 2-3 and of the binary-mask
supplementary figure, with the measurement of the existing single-image runs (same image file, mask seed, noise seed).

    DiffFPR, DDPM prior   : baselines/B6F_difffpr_cdp.py, released-code DDPM, 1000 steps, 1 RAAR step, beta 0.75
                            (protocol of rebuttal_baselines/difffpr_cdp_ddpm_table2_col1_manifest.json)
    TFPnP, learned actor  : baselines/B14A_tfpnp_learned_cross_L.py, actor trained with L=4, tile adaptation, no stop
                            (protocol of runs/baselines/B14A_tfpnp_L4train_L1eval/tile_*_nostop)

Outputs go to runs/single_image_updates_20261201/<sample>/<method>/ ; nothing else is modified.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\usuario\Documents\Agentic-Nonlinear")
PY = sys.executable
OUT = ROOT / "runs" / "single_image_updates_20261201"
SAMPLES = {
    "nala_uniform": "nala_20260506_005106",
    "ffhq00117_uniform": "00117_20260506_081832",
    "nala_binary": "nala_20260506_080426",
}


def run(cmd, log_path):
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    tic = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    print("    exit=%d  %.1f s  log=%s" % (proc.returncode, time.time() - tic, log_path), flush=True)
    return proc.returncode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status = {}
    for sample, run_name in SAMPLES.items():
        run_dir = ROOT / "runs" / "single_image" / run_name
        metas = list((run_dir / "baseline_final").glob("*/run_metadata.json"))
        assert len(metas) == 1, metas
        meta = json.loads(metas[0].read_text(encoding="utf-8"))
        dataset = run_dir / "dataset"
        mask, snr, snaps = meta["mask_design"], float(meta["snr_db"]), int(meta["num_snapshots"])
        print("=" * 90)
        print(sample, "<-", run_name, "| mask=%s snr=%s L=%d" % (mask, snr, snaps), flush=True)
        sdir = OUT / sample
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "source.json").write_text(json.dumps({"source_run": run_name, "dataset": dataset.as_posix(), **meta}, indent=1), encoding="utf-8")

        common = ["--data-dir", dataset.as_posix(), "--split", "validation", "--image-size", "256", "--num-masks", str(snaps),
                  "--mask-design", mask, "--max-samples", "1", "--start-index", "0", "--seed", "0", "--precision", "32",
                  "--device", "cuda", "--snr-db", str(snr), "--eps", "1e-8", "--save-reconstructions"]

        if not (sdir / "B14A" / "report.json").exists():
            status[sample + "/B14A"] = run(
                [PY, "baselines/B14A_tfpnp_learned_cross_L.py", "--train-num-masks", "4", "--adapt", "tile", "--",
                 *common, "--eval-only", "--checkpoint", "runs/baselines/B14A_tfpnp_learned_L4/checkpoint.pt",
                 "--no-eval-stop", "--save-dir", (sdir / "B14A").as_posix()], sdir / "B14A.log")
        if not (sdir / "B6F" / "report.json").exists():
            status[sample + "/B6F"] = run(
                [PY, "baselines/B6F_difffpr_cdp.py", *common, "--checkpoint", "weights/rebuttal/ffhq_10m.pt",
                 "--sampling-mode", "released_code_ddpm", "--diffusion-steps", "1000", "--inner-raar-steps", "1",
                 "--raar-beta", "0.75", "--log-every", "1", "--no-save-figures", "--save-dir", (sdir / "B6F").as_posix()],
                sdir / "B6F.log")
    print("\nSTATUS", json.dumps(status))


if __name__ == "__main__":
    main()
