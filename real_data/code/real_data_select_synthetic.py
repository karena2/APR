"""Re-select the best epoch of a training run on synthetic targets only (no frame of the scan).

The v2/v3 runs chose their checkpoint on 10 real calibration frames, which overlap the test frames on the
specimen. This script scores every saved epoch on the fixed synthetic validation set used by
real_data_train_agent.py (--select-on synthetic: 16 targets of the training distribution, 600 iterations,
magnitude PSNR with a fitted scale) and reports which epoch that rule picks.

Usage (from the repository root):
    python real_data/code/real_data_select_synthetic.py --run real_data/runs/real_data_train_v2 --epochs 1 2 3 4 5 6 7 8 9 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402
import real_data_background_fidelity  # noqa: E402
import real_data_object_model  # noqa: E402
import real_data_rpi_template  # noqa: E402
from real_data_train_agent import make_synthetic_val_set, validate_synthetic  # noqa: E402

ROOT = real_data_setup.ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="*", default=None, help="Default: every saved epoch.")
    parser.add_argument("--n-val-synthetic", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads((args.run / "train_config.json").read_text(encoding="utf-8"))
    tc = config["train_config"]
    epochs = args.epochs or sorted(int(p.stem.split("_")[-1]) for p in args.run.glob("controller_epoch_*.pt"))
    setup = real_data_setup.prepare(device=args.device, background_model="additive")
    source = Path(str(config.get("noise_model", {}).get("source", "")).split(" (")[0])
    if source.exists():
        model = json.loads(source.read_text(encoding="utf-8"))
        setup.noise_gain, setup.noise_floor = float(model["gain_a"]), float(model["floor_b"])
        setup.noise_table = ([r["intensity"] for r in model["bins"]], [r["variance"] for r in model["bins"]])

    first = args.run / f"controller_epoch_{epochs[0]:03d}.pt"
    meta = torch.load(first, map_location="cpu", weights_only=False)["metadata"]
    extra = ["--likelihood-portfolio", *meta["likelihood_portfolio"], "--prior-portfolio", *meta["prior_portfolio"],
             "--learned-action-checkpoint", meta["learned_action_checkpoint"]]
    controller, switcher, _, _, _, dev, dt, cdt = real_data_setup.build_agent(
        setup.n_obj, args.iterations, 0, args.device, first, args.run, extra_args=extra,
        solver_names=meta["solver_portfolio"], load=True)
    real_data_background_fidelity.install(switcher)
    real_data_background_fidelity.install_unrolled(aware=meta.get("unrolled_background", "ignore") == "aware")
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0,
                                   constraint=meta.get("object_model", "real_nonneg"))
    reward = meta.get("reward", "complex")
    real_data_object_model.install_reward(reward, torch.as_tensor(setup.support_proj))
    real_data_rpi_template.set_step_scale(float(meta.get("rpi_step_scale", 1.0)))
    op = setup.operator(dt, cdt, dev, with_background=True)
    items = make_synthetic_val_set(setup, op, args.n_val_synthetic, tc.get("target_style", "fine"), dt, cdt, dev)

    history = {int(r["epoch"]): r for r in json.loads((args.run / "history.json").read_text(encoding="utf-8"))}
    rows = []
    for ep in epochs:
        real_data_rpi_template.load_controller_weights(controller, args.run / f"controller_epoch_{ep:03d}.pt", dev)
        scores = validate_synthetic(items, setup, op, controller, switcher, args.iterations,
                                    real_data_object_model.REWARDS[reward])
        row = {"epoch": ep, **scores, "real_val_magnitude_psnr_db": history.get(ep, {}).get("val_magnitude_psnr_db")}
        rows.append(row)
        print(f"epoch {ep:3d}: synthetic val magnitude {scores['val_synth_magnitude_psnr_db']:.2f} dB, reward PSNR "
              f"{scores['val_synth_reward_psnr_db']:.2f} | real val {row['real_val_magnitude_psnr_db']}", flush=True)
    best_synth = max(rows, key=lambda r: r["val_synth_magnitude_psnr_db"])["epoch"]
    real_rows = [r for r in rows if r["real_val_magnitude_psnr_db"] is not None]
    best_real = max(real_rows, key=lambda r: r["real_val_magnitude_psnr_db"])["epoch"] if real_rows else None
    out = {"run": str(args.run), "n_val_synthetic": args.n_val_synthetic, "iterations": args.iterations,
           "best_epoch_synthetic": best_synth, "best_epoch_real": best_real, "rows": rows}
    (args.run / "selection_synthetic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"best epoch on synthetic targets: {best_synth}; on real calibration frames: {best_real}", flush=True)


if __name__ == "__main__":
    main()
