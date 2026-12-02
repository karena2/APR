"""Does the 30-iteration horizon limit the learned TFPnP actor?

The actor is trained for episodes of 6 decisions x 5 iterations, the horizon of the official phase-retrieval task.
Part 1 reads the reports of the main comparison (no computation): PSNR after each decision, averaged over the test
images. Part 2 runs the same trained actor for more decisions on single-image measurements given with --single-image
(the measurements of the qualitative figures), and Part 3 on the first test images. The actor receives the index of
the decision as an input, and there are two ways to continue past the sixth decision:

    rescaled : the option --eval-max-episode-step of the baseline script (index = decision / number of decisions)
    held     : the index advances as in training (decision / 6) and keeps its last training value (5/6) afterwards

The runs are written to runs/baselines/B14A_tfpnp_horizon_check/.

    python baselines/analysis/tfpnp_horizon_check.py --test-images 20   # the first 20 FFHQ-256 test images
    python baselines/analysis/tfpnp_horizon_check.py --single-image A runs/single_image/<run>/dataset uniform_phase
"""
import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CROSS = ROOT / "baselines" / "B14A_tfpnp_learned_cross_L.py"
OUT = ROOT / "runs" / "baselines" / "B14A_tfpnp_horizon_check"
TABLE1 = ROOT / "runs" / "baselines" / "B14A_tfpnp_L4train_L1eval"
TRAIN_DECISIONS, PACK = 6, 5
# (name, dataset folder of a single-image run, mask design); filled from --single-image
FIGURE_RUNS: list = []


def child(mode, decisions, save_dir, data_dir, mask, max_samples):
    sys.path.insert(0, str(ROOT))
    if mode == "held":
        import torch

        import baselines.B14A_tfpnp_learned as b14a
        import baselines.tfpnp_learned_common as common

        @torch.no_grad()
        def reconstruct_held(actor, solver, ob, mask_channels, max_episode_step, allow_stop=True):
            assert len(ob) == 1 and not allow_stop
            actor.eval()
            psnrs = [float(common.psnr_per_sample(solver.output(ob.variables), ob.x_true))]
            trace = []
            step = ob.step
            for decision in range(int(max_episode_step)):
                ob = common.Observation(ob.variables, ob.x_true, ob.b, step, ob.sigma_n)
                action, idx_stop, _, _ = actor(common.policy_input(ob, mask_channels), sample_stop=False)
                variables = solver(ob.variables, ob.b, action)
                ob = common.Observation(variables, ob.x_true, ob.b, step, ob.sigma_n)
                psnrs.append(float(common.psnr_per_sample(solver.output(variables), ob.x_true)))
                trace.append({"decision": decision, "stop": bool(idx_stop.item()), "step_input": float(step[0]),
                              **{name: [float(v) for v in values[0]] for name, values in action.items()}})
                if decision + 1 < TRAIN_DECISIONS:        # same arithmetic as tfpnp_reconstruct during the trained horizon
                    step = step + 1.0 / TRAIN_DECISIONS
            return solver.output(ob.variables), psnrs, trace

        b14a.tfpnp_reconstruct = reconstruct_held
    sys.argv = [str(CROSS), "--train-num-masks", "4", "--adapt", "tile", "--",
                "--data-dir", data_dir, "--split", "validation", "--image-size", "256", "--num-masks", "1",
                "--mask-design", mask, "--max-samples", str(max_samples), "--start-index", "0", "--seed", "0",
                "--precision", "32", "--device", "cuda", "--snr-db", "30.0", "--eps", "1e-8", "--eval-only",
                "--checkpoint", "runs/baselines/B14A_tfpnp_learned_L4/checkpoint.pt", "--no-eval-stop",
                "--eval-max-episode-step", str(decisions), "--save-dir", save_dir]
    runpy.run_path(str(CROSS), run_name="__main__")


def run(name, mode, decisions, data_dir, mask, max_samples=1):
    save = OUT / ("%s_%s_%d" % (name, mode, decisions))
    if not (save / "report.json").exists():
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", mode, str(decisions), str(save), data_dir, mask, str(max_samples)]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], res.stderr[-4000:])
            raise SystemExit("run failed: %s %s %d" % (name, mode, decisions))
    return json.loads((save / "report.json").read_text(encoding="utf-8"))["rows"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-images", type=int, default=0)
    ap.add_argument("--decisions", type=int, default=120)
    ap.add_argument("--single-image", nargs=3, action="append", default=[], metavar=("NAME", "DATA_DIR", "MASK"),
                    help="single-image measurement: a name, its dataset folder and the mask design (repeatable)")
    args = ap.parse_args()
    FIGURE_RUNS.extend(tuple(item) for item in args.single_image)
    import numpy as np
    summary = {"table1": {}, "figures": {}, "test": {}}

    print("PART 1. Runs of the main comparison (30 iterations): PSNR after each decision, mean over the test images")
    for d in sorted(TABLE1.glob("tile_*_nostop")):
        rows = json.loads((d / "report.json").read_text(encoding="utf-8"))["rows"]
        p = np.array([r["psnr_per_decision"] for r in rows])
        last = p[:, -1] - p[:, -2]
        best = p.max(axis=1)
        summary["table1"][d.name] = {"n": len(rows), "mean_per_decision": p.mean(axis=0).tolist(), "mean_gain_last_decision": float(last.mean()),
                                     "fraction_still_rising_0p1dB": float((last > 0.1).mean()), "fraction_still_rising_0p5dB": float((last > 0.5).mean()),
                                     "mean_best_minus_final": float((best - p[:, -1]).mean())}
        print("  %-34s n=%d  %s | last decision %+.2f dB (>0.1 dB on %.0f%%, >0.5 dB on %.0f%% of the images) | best - final %.2f" % (
            d.name, len(rows), " ".join("%.2f" % v for v in p.mean(axis=0)), last.mean(), 100 * (last > 0.1).mean(), 100 * (last > 0.5).mean(),
            (best - p[:, -1]).mean()))

    print("PART 2. The same actor run for %d decisions (%d iterations) on the measurements of the figures" % (args.decisions, args.decisions * PACK))
    marks = [m for m in (6, 12, 20, 40, 60, 80, 100, 120) if m <= args.decisions]
    for name, data_dir, mask in FIGURE_RUNS:
        ref = run(name, "held", TRAIN_DECISIONS, data_dir, mask)[0]
        print("  %s: 6 decisions (check of the wrapper) %.4f dB" % (name, ref["phase_psnr_db"]))
        summary["figures"][name] = {"psnr_30_iterations": ref["phase_psnr_db"]}
        for mode in ("held", "rescaled"):
            row = run(name, mode, args.decisions, data_dir, mask)[0]
            p = np.array(row["psnr_per_decision"])
            summary["figures"][name][mode] = {"psnr_per_decision": p.tolist(), "final": float(p[-1]), "best": float(p.max()),
                                              "best_iteration": int(p.argmax()) * PACK, "runtime_sec": row["runtime_sec"]}
            print("     %-9s iteration: PSNR  %s | best %.2f at iteration %d | %.1f s" % (
                mode, "  ".join("%d: %.2f" % (m * PACK, p[m]) for m in marks), p.max(), int(p.argmax()) * PACK, row["runtime_sec"]))

    if args.test_images:
        print("PART 3. First %d FFHQ-256 test images, one uniform-phase mask, 30 dB" % args.test_images)
        base = np.array([r["psnr_per_decision"] for r in run("test%d" % args.test_images, "held", TRAIN_DECISIONS, "data/ffhq256", "uniform_phase", args.test_images)])
        print("     30 iterations: %.2f +- %.2f dB" % (base[:, -1].mean(), base[:, -1].std()))
        summary["test"]["psnr_30_iterations"] = base[:, -1].tolist()
        for mode in ("held", "rescaled"):
            p = np.array([r["psnr_per_decision"] for r in run("test%d" % args.test_images, mode, args.decisions, "data/ffhq256", "uniform_phase", args.test_images)])
            summary["test"][mode] = {"mean_per_decision": p.mean(axis=0).tolist(), "final": p[:, -1].tolist(), "best": p.max(axis=1).tolist()}
            print("     %-9s iteration: mean PSNR  %s | final %.2f +- %.2f | best iterate %.2f +- %.2f" % (
                mode, "  ".join("%d: %.2f" % (m * PACK, p[:, m].mean()) for m in marks), p[:, -1].mean(), p[:, -1].std(), p.max(axis=1).mean(), p.max(axis=1).std()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]))
    else:
        main()
