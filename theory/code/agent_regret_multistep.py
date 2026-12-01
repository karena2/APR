"""H-step local-oracle regret of the trained APR policy over its discrete operator choices.

Reference condition of the paper (L = 1 uniform-phase mask, 30 dB, K = 600, sampled actions; same checkpoint, images,
noise and policy seeds as theory/code/agent_regret.py). At states z_k of the policy's own rollout, from a copy of z_k:
  * fixed: each of the 24 discrete combinations (solver, likelihood, prior) is applied for H iterations, with the
    continuous parameters of the action executed at k;
  * policy: the policy continues for H iterations (N_POLICY_ROLLOUTS sampled continuations, and its most likely
    actions);
  * greedy: the one-step discrete oracle (largest one-step PSNR gain among the 24 combinations, ground truth) is run
    for H_GREEDY iterations.
The H-step oracle over fixed combinations is max_d PSNR gain after H steps; the H-step regret of the policy is that
oracle minus the policy's expected H-step gain (negative: the policy beats every fixed combination over H steps).
The main trajectory is unchanged (random number generators are restored after each analysis).

Usage (from the repository root):
    python theory/code/agent_regret_multistep.py --images 20
Outputs: theory/runs/agent_regret_multistep/image_XXX.json (one per image) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_regret import (ROOT, CONDITIONS, Stepper, action_values, build, clone_state,  # noqa: E402
                          INITIALIZER_REGISTRY, list_images, load_phase_batch, observe_cdp_batch, resolve_device)

ANALYZED = (0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500)
HORIZONS = (10, 50)
H_GREEDY = 10
N_POLICY_ROLLOUTS = 4
OUT = ROOT / "theory" / "runs" / "agent_regret_multistep"


def copy_state(state):
    return None if state is None else clone_state(state)


def policy_step(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev, it, x_true, deterministic):
    lik_name = sw.likelihood_names[last[1]] if last[1] is not None else sw.likelihood_names[0]
    obs_vec, _, _, _ = sw._build_obs(x_k, x_prev, y, operator, sw.likelihoods[lik_name], replace(cfg, likelihood=lik_name),
                                     it, last[0], last[1], last[2], prev["step_size"], prev["rho"], prev["raar_beta"],
                                     prev["prior_strength"], x_true)
    a = action_values(controller.select_action(obs_vec, deterministic=deterministic))
    st, step_cfg = stepper.solver_step(x_k, state, last, a["solver"], a["likelihood"], a)
    x_next, new_state = stepper.finish(x_k, st, step_cfg, a["solver"], a["prior"], a["prior_strength"], it)
    return a, x_next, new_state


def policy_continuation(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev, k, x_true,
                        horizon, deterministic):
    """PSNR after each of `horizon` policy steps from a copy of the state."""
    x, xp, st, la, pr = x_k, x_prev, copy_state(state), last, dict(prev)
    out, switches = [], 0
    for j in range(horizon):
        a, x_next, st = policy_step(sw, controller, stepper, cfg, y, operator, x, xp, st, la, pr, k + j, x_true,
                                    deterministic)
        new_last = (a["solver"], a["likelihood"], a["prior"])
        switches += int(j > 0 and new_last != la)
        xp, x, la = x, x_next, new_last
        pr = {key: a[key] for key in pr}
        out.append(stepper.psnr(x))
    return out, switches


def fixed_continuation(stepper, x_k, state, last, combo, theta, strength, k, horizon):
    s, l, p = combo
    x, st, la = x_k, copy_state(state), last
    out = []
    for j in range(horizon):
        step_state, cfg = stepper.solver_step(x, st, la, s, l, theta)
        x, st = stepper.finish(x, step_state, cfg, s, p, strength, k + j)
        la = (s, l, p)
        out.append(stepper.psnr(x))
    return out


def greedy_continuation(stepper, combos, x_k, state, last, theta, strength, k, horizon):
    x, st, la = x_k, copy_state(state), last
    out, choices = [], []
    for j in range(horizon):
        best = None
        for (s, l, p) in combos:
            step_state, cfg = stepper.solver_step(x, st, la, s, l, theta)
            x_next, new_state = stepper.finish(x, step_state, cfg, s, p, strength, k + j)
            value = stepper.psnr(x_next)
            if best is None or value > best[0]:
                best = (value, x_next, new_state, (s, l, p))
        out.append(best[0])
        x, st, la = best[1], best[2], best[3]
        choices.append(la)
    return out, choices


def analyze(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev, taken, k, x_true, seed):
    combos = [(s, l, p) for s in range(len(sw.solver_names)) for l in range(len(sw.likelihood_names))
              for p in range(len(sw.prior_names))]
    names = [f"{sw.solver_names[s]}/{sw.likelihood_names[l]}/{sw.prior_names[p]}" for s, l, p in combos]
    h_max = max(HORIZONS)
    psnr_k = stepper.psnr(x_k)
    theta = {key: taken[key] for key in ("step_size", "rho", "raar_beta")}
    fixed = np.array([fixed_continuation(stepper, x_k, state, last, c, theta, taken["prior_strength"], k, h_max)
                      for c in combos]) - psnr_k                     # (24, h_max) gains
    pol, sw_counts = [], []
    for r in range(N_POLICY_ROLLOUTS):
        torch.manual_seed(seed + 7919 * (r + 1))
        g, n_sw = policy_continuation(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev, k,
                                      x_true, h_max, deterministic=False)
        pol.append(g)
        sw_counts.append(n_sw)
    pol = np.array(pol) - psnr_k
    det, det_sw = policy_continuation(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev, k,
                                      x_true, h_max, deterministic=True)
    det = np.array(det) - psnr_k
    greedy, greedy_choices = greedy_continuation(stepper, combos, x_k, state, last, theta, taken["prior_strength"], k,
                                                 H_GREEDY)
    greedy = np.array(greedy) - psnr_k
    row = {"iteration": k, "psnr": psnr_k, "combos": names}
    for h in HORIZONS:
        gains = fixed[:, h - 1]
        row[f"H{h}"] = {
            "fixed_gain": gains.tolist(), "oracle_gain": float(gains.max()), "oracle_combo": names[int(gains.argmax())],
            "policy_gain_mean": float(pol[:, h - 1].mean()), "policy_gain_rollouts": pol[:, h - 1].tolist(),
            "most_likely_gain": float(det[h - 1]),
            "regret_sampled": float(gains.max() - pol[:, h - 1].mean()),
            "regret_most_likely": float(gains.max() - det[h - 1]),
        }
    row["policy_switches_in_50"] = sw_counts
    row["most_likely_switches_in_50"] = det_sw
    row["one_step"] = {"fixed_gain": fixed[:, 0].tolist(), "oracle_gain": float(fixed[:, 0].max()),
                       "oracle_combo": names[int(fixed[:, 0].argmax())],
                       "policy_gain_mean": float(pol[:, 0].mean()), "most_likely_gain": float(det[0])}
    row["greedy"] = {"horizon": H_GREEDY, "gain": float(greedy[-1]),
                     "choices": [names[combos.index(c)] for c in greedy_choices]}
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(opts.device)
    args, cfg, cdtype, operator, controller, switcher = build(device, "reference")
    sw = switcher
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    paths = list_images(ROOT / args.data_dir, args.split)[opts.start_index: opts.start_index + opts.images]
    for n, path in enumerate(paths):
        index = opts.start_index + n
        out_file = opts.out / f"image_{index:03d}.json"
        if out_file.exists():
            print(f"[skip] {out_file.name}", flush=True)
            continue
        tic = time.perf_counter()
        x_true, _ = load_phase_batch([path], args.image_size, cdtype, device)
        y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + index)
        rows, psnrs = [], []
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            torch.manual_seed(int(args.seed) + 1000 + index)
            stepper = Stepper(sw, operator, y, x_true)
            x_k = x_prev = x0
            prev = {"step_size": float(cfg.step_size), "rho": float(cfg.admm_rho), "raar_beta": float(cfg.raar_beta),
                    "prior_strength": float(cfg.prior_strength)}
            last, state = (None, None, None), None
            psnrs.append(stepper.psnr(x0))
            for it in range(sw.max_iter):
                lik_name = sw.likelihood_names[last[1]] if last[1] is not None else sw.likelihood_names[0]
                obs_vec, _, _, _ = sw._build_obs(x_k, x_prev, y, operator, sw.likelihoods[lik_name],
                                                 replace(cfg, likelihood=lik_name), it, last[0], last[1], last[2],
                                                 prev["step_size"], prev["rho"], prev["raar_beta"],
                                                 prev["prior_strength"], x_true)
                taken = action_values(controller.select_action(obs_vec, deterministic=False))
                if it in ANALYZED:
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    rows.append(analyze(sw, controller, stepper, cfg, y, operator, x_k, x_prev, state, last, prev,
                                        taken, it, x_true, int(args.seed) + 100000 * (index + 1) + it))
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                st, step_cfg = stepper.solver_step(x_k, state, last, taken["solver"], taken["likelihood"], taken)
                x_next, state = stepper.finish(x_k, st, step_cfg, taken["solver"], taken["prior"],
                                               taken["prior_strength"], it)
                x_prev, x_k = x_k, x_next
                prev = {key: taken[key] for key in prev}
                last = (taken["solver"], taken["likelihood"], taken["prior"])
                psnrs.append(stepper.psnr(x_k))
        out_file.write_text(json.dumps({"sample_index": index, "psnr": psnrs, "states": rows}), encoding="utf-8")
        h = rows[0]
        print(f"[multistep] image {n + 1}/{len(paths)} index {index}: PSNR {psnrs[0]:.2f} -> {psnrs[-1]:.2f} dB, "
              f"k=0: H10 oracle {h['H10']['oracle_gain']:.2f} policy {h['H10']['policy_gain_mean']:.2f}, "
              f"H50 oracle {h['H50']['oracle_gain']:.2f} policy {h['H50']['policy_gain_mean']:.2f}, "
              f"{time.perf_counter() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    main()
