"""Advantage gap of the trained APR policy over its discrete operator choices (reference condition).

Measures the terms of the comparator bound of Section 5 (performance-difference form) for the trained policy in the
reference condition of the paper (L = 1 uniform-phase mask, 30 dB, K = 600, sampled actions; same checkpoint, images,
noise and policy seeds as theory/code/agent_regret_multistep.py, so the analyzed states are the same rollout states).

Definitions (PSNR = reported global-phase PSNR; h = number of steps to the end of the block):
  Q_h(z, c) = E[PSNR after h steps | combination c at the first step, policy afterwards] - PSNR(z),
              with the continuous parameters of the first step sampled from the policy's own heads at z
              (they do not depend on c, so V_h(z) = sum_c pi(c|s) Q_h(z, c) exactly);
  V_h(z)    = E[PSNR after h steps | policy] - PSNR(z);
  A_h(z, c) = Q_h(z, c) - V_h(z);    advantage gap G_h(z) = max_c A_h(z, c) >= 0.
Expectations are estimated with N_CONT continuations; continuation r uses the same seed for every combination and for
the policy (common random numbers).

Two analyses per image (main trajectory unchanged: random number generators are restored after each analysis):
  * on-policy: at the block starts of a partition, k in ONPOLICY, horizon ONPOLICY[k];
  * comparator path (block starts k0 in COMP_STARTS, H = H_COMP): the forced combination c+ with the largest expected
    H-step gain from z_k0 (continuous parameters from the policy's heads at every step) is run for H steps; at each of
    its states z_j the advantages of all combinations are estimated with (H - j)-step continuations. By the
    performance-difference lemma, the block regret of the policy against this comparator equals the sum over the
    path of the policy's advantage of the comparator's action, which is at most the sum of the advantage gaps.

Usage (from the repository root):
    python theory/code/agent_advantage_gap.py --images 20 [--start-index 0] [--no-comparator]
Outputs: theory/runs/agent_advantage_gap/image_XXX.json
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
from agent_regret import (ROOT, Stepper, action_values, build, clone_state,  # noqa: E402
                          INITIALIZER_REGISTRY, list_images, load_phase_batch, observe_cdp_batch, resolve_device)

# On-policy states: horizon 10 at the block starts of the H = 10 partition of the contracting phase (k < 100) and at
# two later states; horizon 50 at k = 0, 50, 150 (their records also give the horizon-10 values).
ONPOLICY = {**{k: 50 for k in (0, 50, 150)}, **{k: 10 for k in (10, 20, 30, 40, 60, 70, 80, 90, 300, 450)}}
COMP_STARTS = (0, 30, 60, 90)
H_COMP = 10
# Continuation r uses the same seed for every combination and for the policy (common random numbers). In a pilot
# state the spread of the gain after 10 steps across continuations was 0.8 dB, but only 0.11 dB for the difference
# between a combination and the policy's mixture, so few continuations suffice for the advantages.
N_CONT = 4          # continuations per combination (on-policy states)
N_CONT_COMP = 2     # the same at the states z_1..z_{H-1} of the comparator path (z_0 is an on-policy state)
N_SELECT = 2        # forced rollouts per combination to choose the comparator combination c+
RECORD = (1, 2, 5, 10, 20, 50)
OUT = ROOT / "theory" / "runs" / "agent_advantage_gap"


def copy_state(state):
    return None if state is None else clone_state(state)


class Ctx:
    """Everything that is fixed for an image."""

    def __init__(self, sw, controller, stepper, cfg, y, operator, x_true, combos):
        self.sw, self.controller, self.stepper, self.cfg = sw, controller, stepper, cfg
        self.y, self.operator, self.x_true, self.combos = y, operator, x_true, combos


def observation(ctx, x_k, x_prev, last, prev, it):
    sw = ctx.sw
    lik_name = sw.likelihood_names[last[1]] if last[1] is not None else sw.likelihood_names[0]
    obs_vec, _, _, _ = sw._build_obs(x_k, x_prev, ctx.y, ctx.operator, sw.likelihoods[lik_name],
                                     replace(ctx.cfg, likelihood=lik_name), it, last[0], last[1], last[2],
                                     prev["step_size"], prev["rho"], prev["raar_beta"], prev["prior_strength"],
                                     ctx.x_true)
    return obs_vec


def policy_tables(ctx, obs_vec):
    """Probabilities of the three categorical heads, probability of every combination, and the critic value."""
    obs = torch.nan_to_num(obs_vec, nan=0.0, posinf=1e3, neginf=-1e3)
    out = ctx.controller.policy(obs.unsqueeze(0) if obs.dim() == 1 else obs)
    ps = torch.softmax(out["solver_logits"].squeeze(0), -1).cpu().numpy()
    pl = torch.softmax(out["likelihood_logits"].squeeze(0), -1).cpu().numpy()
    pp = torch.softmax(out["prior_logits"].squeeze(0), -1).cpu().numpy()
    pc = np.array([ps[s] * pl[l] * pp[p] for (s, l, p) in ctx.combos])
    return {"solver": ps.tolist(), "likelihood": pl.tolist(), "prior": pp.tolist(), "combo": pc.tolist(),
            "value": float(out["value"].reshape(-1)[0].item())}


def step(ctx, x, xp, st, la, pr, it, forced=None):
    """One step of the policy; `forced` replaces its discrete choice (the continuous parameters are still sampled
    from the policy's heads, which do not depend on the discrete choice). The random numbers consumed do not depend
    on `forced`, which keeps the continuations of different combinations coupled."""
    obs_vec = observation(ctx, x, xp, la, pr, it)
    a = action_values(ctx.controller.select_action(obs_vec, deterministic=False))
    if forced is not None:
        a["solver"], a["likelihood"], a["prior"] = forced
    st_s, step_cfg = ctx.stepper.solver_step(x, st, la, a["solver"], a["likelihood"], a)
    x_next, new_state = ctx.stepper.finish(x, st_s, step_cfg, a["solver"], a["prior"], a["prior_strength"], it)
    return a, x_next, new_state


def run(ctx, z, k, horizon, first=None, forced_all=None):
    """PSNR after each of `horizon` steps from a copy of z = (x, x_prev, state, last, prev)."""
    x_k, x_prev, state, last, prev = z
    x, xp, st, la, pr = x_k, x_prev, copy_state(state), last, dict(prev)
    out = []
    for j in range(horizon):
        forced = forced_all if forced_all is not None else (first if j == 0 else None)
        a, x_next, st = step(ctx, x, xp, st, la, pr, k + j, forced)
        xp, x = x, x_next
        la = (a["solver"], a["likelihood"], a["prior"])
        pr = {key: a[key] for key in pr}
        out.append(ctx.stepper.psnr(x))
    return out


def q_table(ctx, z, k, horizon, seed, record, n_cont):
    """Gains after the steps in `record` (<= horizon) of every combination at the first step (then the policy) and of
    the policy: arrays (C, n_cont, R) and (n_cont, R)."""
    psnr0 = ctx.stepper.psnr(z[0])
    idx = [h - 1 for h in record]
    dev = np.zeros((len(ctx.combos), n_cont, len(record)))
    pol = np.zeros((n_cont, len(record)))
    for r in range(n_cont):
        for ci, c in enumerate(ctx.combos):
            torch.manual_seed(seed + 7919 * (r + 1))
            traj = run(ctx, z, k, horizon, first=c)
            dev[ci, r] = [traj[i] - psnr0 for i in idx]
        torch.manual_seed(seed + 7919 * (r + 1))
        traj = run(ctx, z, k, horizon)
        pol[r] = [traj[i] - psnr0 for i in idx]
    return dev, pol


def state_record(ctx, z, k, horizon, seed, n_cont=N_CONT):
    record = sorted({h for h in RECORD if h <= horizon} | {1, horizon})
    obs_vec = observation(ctx, z[0], z[1], z[3], z[4], k)
    dev, pol = q_table(ctx, z, k, horizon, seed, record, n_cont)
    return {"iteration": k, "horizon": horizon, "psnr": ctx.stepper.psnr(z[0]), "record": record,
            "obs": obs_vec.cpu().numpy().tolist(), "policy": policy_tables(ctx, obs_vec),
            "dev_gain": np.round(dev, 4).tolist(), "pol_gain": np.round(pol, 4).tolist()}


def comparator_record(ctx, z0, k0, seed):
    psnr0 = ctx.stepper.psnr(z0[0])
    sel = np.zeros((len(ctx.combos), N_SELECT))
    for ci, c in enumerate(ctx.combos):
        for r in range(N_SELECT):
            torch.manual_seed(seed + 104729 * (r + 1))
            sel[ci, r] = run(ctx, z0, k0, H_COMP, forced_all=c)[-1] - psnr0
    c_plus = ctx.combos[int(sel.mean(1).argmax())]
    # one path of the comparator (fresh seed); its states are analyzed with (H - j)-step continuations
    torch.manual_seed(seed + 1299709)
    x, xp, st, la, pr = z0[0], z0[1], copy_state(z0[2]), z0[3], dict(z0[4])
    path, path_psnr = [], [psnr0]
    for j in range(H_COMP):
        path.append((x, xp, copy_state(st), la, dict(pr)))
        a, x_next, st = step(ctx, x, xp, st, la, pr, k0 + j, forced=c_plus)
        xp, x = x, x_next
        la = (a["solver"], a["likelihood"], a["prior"])
        pr = {key: a[key] for key in pr}
        path_psnr.append(ctx.stepper.psnr(x))
    states = []
    for j, zj in enumerate(path):
        if j == 0:
            continue  # z_0 = z_k0 is analyzed on-policy (ONPOLICY contains every comparator block start)
        h = H_COMP - j
        rec = state_record(ctx, zj, k0 + j, h, seed + 31 * (j + 1), N_CONT_COMP)
        states.append({key: rec[key] for key in ("iteration", "horizon", "psnr", "record", "obs", "policy",
                                                 "dev_gain", "pol_gain")})
    return {"k0": k0, "c_plus": list(c_plus), "select_gain": np.round(sel.mean(1), 4).tolist(),
            "path_psnr": path_psnr, "states": states}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-comparator", action="store_true")
    parser.add_argument("--onpolicy", type=str, default="", help="comma-separated subset of ONPOLICY iterations")
    parser.add_argument("--comp-starts", type=str, default="", help="comma-separated subset of COMP_STARTS")
    parser.add_argument("--condition", default="reference", choices=("reference", "training"),
                        help="training: L = 4 with the training masks, 24-iteration episodes (PPO's horizon); "
                             "advantages to the end of the episode, every step recorded, no comparator")
    opts = parser.parse_args()
    global RECORD
    if opts.condition == "training":
        table = {k: 24 - k for k in (0, 6, 12, 18)}
        RECORD = tuple(range(1, 25))
        opts.no_comparator = True
        if opts.out == OUT:
            opts.out = ROOT / "theory" / "runs" / "agent_advantage_gap_training"
    else:
        table = ONPOLICY
    opts.out.mkdir(parents=True, exist_ok=True)
    onpolicy = {int(k): table[int(k)] for k in opts.onpolicy.split(",")} if opts.onpolicy else table
    comp_starts = () if opts.no_comparator else (
        tuple(int(k) for k in opts.comp_starts.split(",")) if opts.comp_starts else COMP_STARTS)
    device = resolve_device(opts.device)
    args, cfg, cdtype, operator, controller, switcher = build(device, opts.condition)
    sw = switcher
    combos = [(s, l, p) for s in range(len(sw.solver_names)) for l in range(len(sw.likelihood_names))
              for p in range(len(sw.prior_names))]
    names = [f"{sw.solver_names[s]}/{sw.likelihood_names[l]}/{sw.prior_names[p]}" for s, l, p in combos]
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    paths = list_images(ROOT / args.data_dir, args.split)[opts.start_index: opts.start_index + opts.images]
    analyzed = sorted(set(onpolicy) | set(comp_starts))
    for n, path in enumerate(paths):
        index = opts.start_index + n
        out_file = opts.out / f"image_{index:03d}.json"
        if out_file.exists():
            print(f"[skip] {out_file.name}", flush=True)
            continue
        tic = time.perf_counter()
        x_true, _ = load_phase_batch([path], args.image_size, cdtype, device)
        y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + index)
        onp, comp, psnrs = [], [], []
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            torch.manual_seed(int(args.seed) + 1000 + index)
            stepper = Stepper(sw, operator, y, x_true)
            ctx = Ctx(sw, controller, stepper, cfg, y, operator, x_true, combos)
            x_k = x_prev = x0
            prev = {"step_size": float(cfg.step_size), "rho": float(cfg.admm_rho), "raar_beta": float(cfg.raar_beta),
                    "prior_strength": float(cfg.prior_strength)}
            last, state = (None, None, None), None
            psnrs.append(stepper.psnr(x0))
            for it in range(sw.max_iter):
                obs_vec = observation(ctx, x_k, x_prev, last, prev, it)
                taken = action_values(controller.select_action(obs_vec, deterministic=False))
                if it in analyzed:
                    cpu_rng = torch.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    z = (x_k, x_prev, state, last, prev)
                    seed = int(args.seed) + 100000 * (index + 1) + it
                    if it in onpolicy:
                        onp.append(state_record(ctx, z, it, onpolicy[it], seed))
                    if it in comp_starts:
                        comp.append(comparator_record(ctx, z, it, seed + 50000))
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    print(f"[advgap] image {index} k={it} done ({time.perf_counter() - tic:.0f}s)", flush=True)
                st, step_cfg = stepper.solver_step(x_k, state, last, taken["solver"], taken["likelihood"], taken)
                x_next, state = stepper.finish(x_k, st, step_cfg, taken["solver"], taken["prior"],
                                               taken["prior_strength"], it)
                x_prev, x_k = x_k, x_next
                prev = {key: taken[key] for key in prev}
                last = (taken["solver"], taken["likelihood"], taken["prior"])
                psnrs.append(stepper.psnr(x_k))
        out_file.write_text(json.dumps({"sample_index": index, "combos": names, "n_cont": N_CONT,
                                        "psnr": psnrs, "onpolicy": onp, "comparator": comp}), encoding="utf-8")
        print(f"[advgap] image {index}: final {psnrs[-1]:.2f} dB, {time.perf_counter() - tic:.0f}s", flush=True)


if __name__ == "__main__":
    main()
