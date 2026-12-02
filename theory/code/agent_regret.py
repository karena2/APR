"""One-step local-oracle regret of the trained APR policy (Assumption 2 of the paper's Section 5).

At states z_k visited by the trained policy (actions sampled from it), every candidate action d of the library is
applied for one step from the same state, and its PSNR gain
    Delta_d(z_k) = PSNR(x_d^+, x*) - PSNR(x_k, x*)
is recorded (the quantity of the training reward). The regret of Assumption 2 is
    eps_k = max_d Delta_d(z_k) - E_{d ~ pi(.|s_k)} Delta_d(z_k),
with the expectation estimated from N_POLICY_SAMPLES actions sampled from the policy (the action that is executed is
the first of them, so the trajectory is the one of a plain evaluation with the same seed).

Candidate actions (the local oracle is a maximum over a finite set, so it is a lower bound of the true oracle):
  * library: the 24 combinations (solver, likelihood, prior) with the continuous parameters of the executed action;
  * grid: the same combinations with the continuous parameters on a grid over the ranges of the policy;
  * the sampled actions themselves.
The solver state (ADMM variables, layer index of the unrolled network) is copied for every candidate, and reset
exactly when the switcher would reset it (change of solver or likelihood).

Two conditions (FFHQ-256 validation images, uniform-phase masks, 30 dB):
  * reference: the paper's reference evaluation, L = 1 mask and K = 600 iterations (zero-shot for the checkpoint);
  * training: the condition the checkpoint was trained at, L = 4 masks and K = 24 iterations, with its masks.

Outputs (theory/runs/agent_regret/ for the reference condition, theory/runs/agent_regret_training/ for the training
condition): states.csv (one row per analyzed state), states.npz (gains of the 24 library actions and their policy
probabilities), summary.json.

Usage (from the repository root):
    python theory/code/agent_regret.py --images 20
    python theory/code/agent_regret.py --images 20 --condition training
    python theory/code/agent_regret.py --images 2 --check     # also checks the rollout against Agent.switcher
    python theory/code/agent_regret.py --paper-numbers        # numbers of the paper's Section 5.4, from finished runs
    python theory/code/agent_regret.py --figure               # figure of the paper's Section 5.4, from finished runs
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Agent.controller import AgentController, AgentRLConfig  # noqa: E402
from Agent.runner import build_config, build_parser  # noqa: E402
from Agent.switcher import AgenticCDPSwitcher  # noqa: E402
from baselines.common import list_images, load_phase_batch, make_operator, observe_cdp_batch, resolve_device  # noqa: E402
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from core.operator_cdp import CDPOperator  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.metrics import compute_global_phase_psnr  # noqa: E402

CHECKPOINT = "runs/baselines/B12_agentic_selector/controller.pt"
TRAINING_MASKS = "runs/baselines/B12_agentic_selector/operator_masks.pt"
# The reference evaluation of the paper (ablations/code/run_agent_ablation_suite.py, A0_full_B12_reference); the
# number of masks and of iterations are those of the condition
COMMON_ARGS = [
    "--image-size", "256", "--mask-design", "uniform_phase", "--snr-db", "30", "--seed", "0",
    "--precision", "32", "--init", "truncated_spectral", "--init-power-iters", "100", "--init-project",
    "--step-size", "0.01", "--admm-rho", "3.5", "--raar-beta", "0.55", "--prior-strength", "0.0",
    "--solver-portfolio", "raar", "admm", "amplitude_flow", "unrolled_raf",
    "--likelihood-portfolio", "robust", "amplitude", "--prior-portfolio", "none", "drunet_legacy", "tv_legacy",
    "--learned-action-checkpoint", "runs/baselines/B8A_unrolled_raf/checkpoint.pt",
    "--stochastic-eval-actions", "--no-save-figures", "--split", "validation", "--eval-only",
]
# analyzed: iterations at which the candidate actions are evaluated; ranges: iteration ranges of the summary
CONDITIONS = {
    "reference": {
        "num_masks": 1, "max_iters": 600, "out": ROOT / "theory" / "runs" / "agent_regret",
        "analyzed": (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200, 250, 300,
                     350, 400, 450, 500, 550, 599),
        "ranges": {"0-5": (0, 5), "6-30": (6, 30), "31-100": (31, 100), "101-599": (101, 599), "all": (0, 599)},
    },
    "training": {
        "num_masks": 4, "max_iters": 24, "out": ROOT / "theory" / "runs" / "agent_regret_training",
        "analyzed": tuple(range(24)),
        "ranges": {"0-5": (0, 5), "6-11": (6, 11), "12-17": (12, 17), "18-23": (18, 23), "all": (0, 23)},
    },
}
N_POLICY_SAMPLES = 16
GRID = {"step_size": (1e-3, 3e-2, 1.0), "rho": (0.01, 0.3, 5.0), "raar_beta": (0.35, 0.75),
        "prior_strength": (0.003, 0.02)}  # within the ranges of the policy


def clone_state(state):
    """Solver states are updated by reassigning their fields, so a shallow copy is an independent state."""
    new = copy.copy(state)
    new.metadata = dict(state.metadata)
    new.history = {key: list(values) for key, values in state.history.items()}
    return new


class Stepper:
    """One step of an action from a given state, as Agent.switcher.AgenticCDPSwitcher.forward does it."""

    def __init__(self, switcher: AgenticCDPSwitcher, operator, y, x_true):
        self.sw, self.operator, self.y, self.x_true = switcher, operator, y, x_true

    def _tensor(self, value: float, x):
        return torch.tensor(float(value), device=x.device, dtype=x.real.dtype)

    def solver_step(self, x_k, state, last, solver_i: int, lik_i: int, theta: dict):
        """State after the solver step (before the prior). `last`: (solver, likelihood, prior) indices of the
        previous iteration; `theta`: step_size, rho, raar_beta."""
        sw = self.sw
        solver_name, lik_name = sw.solver_names[solver_i], sw.likelihood_names[lik_i]
        cfg = sw._action_to_cfg(solver_name, lik_name, "none", self._tensor(theta["step_size"], x_k),
                                self._tensor(theta["rho"], x_k), self._tensor(theta["raar_beta"], x_k),
                                self._tensor(0.0, x_k))
        solver, likelihood = sw.solvers[solver_name], sw.likelihoods[lik_name]
        if sw._should_reset_state(state, solver_i, lik_i, 0, last[0], last[1], last[2], solver_name):
            st = solver.initialize(x_k, self.y, self.operator, likelihood, sw.priors["none"], cfg)
        else:
            st = clone_state(state)
        return solver.step(st, self.operator, likelihood, cfg), cfg

    def finish(self, x_k, st, cfg, solver_i: int, prior_i: int, prior_strength: float, it: int):
        """Applies the prior to a copy of the state after the solver step. Returns x_next and the new state."""
        sw = self.sw
        prior_name = sw.prior_names[prior_i]
        cfg = replace(cfg, prior=prior_name, prior_strength=float(prior_strength))
        st = sw._apply_prior_if_needed(clone_state(st), sw.solvers[sw.solver_names[solver_i]], sw.priors[prior_name],
                                       prior_name, cfg, it)
        if sw._finite_state(st):
            return st.x, st
        return x_k, None

    def psnr(self, x) -> float:
        return float(compute_global_phase_psnr(x, self.x_true))


def action_values(action: dict) -> dict:
    return {"solver": int(action["solver"].item()), "likelihood": int(action["likelihood"].item()),
            "prior": int(action["prior"].item()), "step_size": float(action["step_size"].item()),
            "rho": float(action["rho"].item()), "raar_beta": float(action["raar_beta"].item()),
            "prior_strength": float(action["prior_strength"].item())}


def solver_parameter_grid(solver_name: str) -> list[dict]:
    """Grid over the continuous parameters that the solver uses (the others are irrelevant to it)."""
    base = {"step_size": GRID["step_size"][0], "rho": GRID["rho"][0], "raar_beta": GRID["raar_beta"][0]}
    if solver_name == "raar":
        return [{**base, "raar_beta": beta, "rho": rho} for beta in GRID["raar_beta"] for rho in GRID["rho"]]
    if solver_name == "admm":
        return [{**base, "rho": rho} for rho in GRID["rho"]]
    if solver_name == "amplitude_flow":
        return [{**base, "step_size": step} for step in GRID["step_size"]]
    return [base]  # unrolled_raf: learned steps


def analyze_state(stepper: Stepper, controller, obs_vec, x_k, state, last, taken: dict, it: int,
                  taken_is_sample: bool = True) -> dict:
    """Gains of every candidate action at the state, and of N_POLICY_SAMPLES actions sampled from the policy.
    `taken`: the executed action, a sample of the policy unless the trajectory is deterministic."""
    sw = stepper.sw
    psnr_k = stepper.psnr(x_k)
    n_s, n_l, n_p = len(sw.solver_names), len(sw.likelihood_names), len(sw.prior_names)
    none_i = sw.prior_names.index("none")
    best = {"gain": -np.inf}
    by_solver, by_likelihood, by_prior = np.full(n_s, -np.inf), np.full(n_l, -np.inf), np.full(n_p, -np.inf)
    n_candidates = n_improving = 0

    def record(gain, solver_i, lik_i, prior_i, theta, strength):
        nonlocal best, n_candidates, n_improving
        n_candidates += 1
        n_improving += gain > 0
        by_solver[solver_i] = max(by_solver[solver_i], gain)
        by_likelihood[lik_i] = max(by_likelihood[lik_i], gain)
        by_prior[prior_i] = max(by_prior[prior_i], gain)
        if gain > best["gain"]:
            best = {"gain": gain, "solver": solver_i, "likelihood": lik_i, "prior": prior_i, **theta,
                    "prior_strength": strength if prior_i != none_i else 0.0}

    # Library: the 24 discrete combinations with the continuous parameters of the executed action
    library = np.zeros((n_s, n_l, n_p))
    theta_taken = {k: taken[k] for k in ("step_size", "rho", "raar_beta")}
    for solver_i in range(n_s):
        for lik_i in range(n_l):
            st, cfg = stepper.solver_step(x_k, state, last, solver_i, lik_i, theta_taken)
            for prior_i in range(n_p):
                x_next, _ = stepper.finish(x_k, st, cfg, solver_i, prior_i, taken["prior_strength"], it)
                library[solver_i, lik_i, prior_i] = stepper.psnr(x_next) - psnr_k
                record(library[solver_i, lik_i, prior_i], solver_i, lik_i, prior_i, theta_taken, taken["prior_strength"])
    library_best = float(library.max())

    # Grid over the continuous parameters
    for solver_i, solver_name in enumerate(sw.solver_names):
        for theta in solver_parameter_grid(solver_name):
            for lik_i in range(n_l):
                st, cfg = stepper.solver_step(x_k, state, last, solver_i, lik_i, theta)
                for prior_i in range(n_p):
                    strengths = (0.0,) if prior_i == none_i else GRID["prior_strength"]
                    for strength in strengths:
                        x_next, _ = stepper.finish(x_k, st, cfg, solver_i, prior_i, strength, it)
                        record(stepper.psnr(x_next) - psnr_k, solver_i, lik_i, prior_i, theta, strength)

    # Actions sampled from the policy (the executed one first, when it is a sample)
    samples = ([taken] if taken_is_sample else []) + [
        action_values(controller.select_action(obs_vec, deterministic=False))
        for _ in range(N_POLICY_SAMPLES - int(taken_is_sample))]
    sample_gains = []
    for a in samples:
        st, cfg = stepper.solver_step(x_k, state, last, a["solver"], a["likelihood"], a)
        x_next, _ = stepper.finish(x_k, st, cfg, a["solver"], a["prior"], a["prior_strength"], it)
        sample_gains.append(stepper.psnr(x_next) - psnr_k)
        record(sample_gains[-1], a["solver"], a["likelihood"], a["prior"],
               {k: a[k] for k in ("step_size", "rho", "raar_beta")}, a["prior_strength"])
    sample_gains = np.array(sample_gains)

    # The action of a deterministic evaluation (most likely discrete choices, means of the continuous parameters)
    mode = action_values(controller.select_action(obs_vec, deterministic=True))
    st, cfg = stepper.solver_step(x_k, state, last, mode["solver"], mode["likelihood"], mode)
    x_next, _ = stepper.finish(x_k, st, cfg, mode["solver"], mode["prior"], mode["prior_strength"], it)
    gain_mode = stepper.psnr(x_next) - psnr_k
    record(gain_mode, mode["solver"], mode["likelihood"], mode["prior"],
           {k: mode[k] for k in ("step_size", "rho", "raar_beta")}, mode["prior_strength"])

    gain_executed = float(sample_gains[0]) if taken_is_sample else float(gain_mode)

    out = controller.policy(torch.nan_to_num(obs_vec, nan=0.0, posinf=1e3, neginf=-1e3).unsqueeze(0))
    probs = [torch.softmax(out[key].squeeze(0), dim=-1).detach().cpu().numpy()
             for key in ("solver_logits", "likelihood_logits", "prior_logits")]
    joint = probs[0][:, None, None] * probs[1][None, :, None] * probs[2][None, None, :]
    row = {
        "iteration": it, "psnr": psnr_k,
        "gain_executed": gain_executed, "gain_policy_mean": float(sample_gains.mean()),
        "gain_policy_std": float(sample_gains.std()), "gain_policy_min": float(sample_gains.min()),
        "gain_mode": float(gain_mode), "mode_solver": sw.solver_names[mode["solver"]],
        "mode_likelihood": sw.likelihood_names[mode["likelihood"]], "mode_prior": sw.prior_names[mode["prior"]],
        "mode_prior_strength": mode["prior_strength"],
        "policy_prior_strength_mean": float(np.mean([a["prior_strength"] for a in samples])),
        "gain_library_oracle": library_best, "gain_oracle": float(best["gain"]),
        "regret": float(best["gain"] - sample_gains.mean()),
        "regret_executed": float(best["gain"] - gain_executed),
        "regret_library_executed": float(library_best - gain_executed),
        "gain_library_policy_mean": float((joint * library).sum()),  # discrete choices of the policy, executed parameters
        "candidates": n_candidates, "candidates_improving": int(n_improving),
        "executed_solver": sw.solver_names[taken["solver"]], "executed_likelihood": sw.likelihood_names[taken["likelihood"]],
        "executed_prior": sw.prior_names[taken["prior"]],
        "oracle_solver": sw.solver_names[best["solver"]], "oracle_likelihood": sw.likelihood_names[best["likelihood"]],
        "oracle_prior": sw.prior_names[best["prior"]], "oracle_step_size": best["step_size"], "oracle_rho": best["rho"],
        "oracle_raar_beta": best["raar_beta"], "oracle_prior_strength": best["prior_strength"],
        "policy_probability_of_oracle_choice": float(joint[best["solver"], best["likelihood"], best["prior"]]),
        **{f"best_gain_solver_{name}": float(by_solver[i]) for i, name in enumerate(sw.solver_names)},
        **{f"best_gain_likelihood_{name}": float(by_likelihood[i]) for i, name in enumerate(sw.likelihood_names)},
        **{f"best_gain_prior_{name}": float(by_prior[i]) for i, name in enumerate(sw.prior_names)},
    }
    return row, library, joint


def rollout(switcher, controller, operator, x0, y, x_true, analyzed: tuple[int, ...], deterministic: bool = False):
    """The loop of AgenticCDPSwitcher.forward (mode "rl"; sampled actions, or the most likely ones if
    `deterministic`), with the candidate actions evaluated at the iterations of `analyzed`. The random number
    generators are restored after each analysis, so the trajectory is the one of a plain evaluation with the same
    seed."""
    sw, cfg = switcher, switcher.cfg
    stepper = Stepper(sw, operator, y, x_true)
    x_k = x_prev = x0
    prev = {"step_size": float(cfg.step_size), "rho": float(cfg.admm_rho), "raar_beta": float(cfg.raar_beta),
            "prior_strength": float(cfg.prior_strength)}
    last = (None, None, None)
    state = None
    rows, libraries, joints, psnrs = [], [], [], [stepper.psnr(x0)]
    for it in range(sw.max_iter):
        lik_name = sw.likelihood_names[last[1]] if last[1] is not None else sw.likelihood_names[0]
        obs_vec, _, _, _ = sw._build_obs(x_k, x_prev, y, operator, sw.likelihoods[lik_name], replace(cfg, likelihood=lik_name),
                                         it, last[0], last[1], last[2], prev["step_size"], prev["rho"], prev["raar_beta"],
                                         prev["prior_strength"], x_true)
        taken = action_values(controller.select_action(obs_vec, deterministic=deterministic))
        if it in analyzed:
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            row, library, joint = analyze_state(stepper, controller, obs_vec, x_k, state, last, taken, it,
                                                taken_is_sample=not deterministic)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            rows.append(row)
            libraries.append(library)
            joints.append(joint)
        st, step_cfg = stepper.solver_step(x_k, state, last, taken["solver"], taken["likelihood"], taken)
        x_next, state = stepper.finish(x_k, st, step_cfg, taken["solver"], taken["prior"], taken["prior_strength"], it)
        x_prev, x_k = x_k, x_next
        prev = {k: taken[k] for k in prev}
        last = (taken["solver"], taken["likelihood"], taken["prior"])
        psnrs.append(stepper.psnr(x_k))
    return x_k, rows, libraries, joints, psnrs


def greedy_rollout(switcher, operator, x0, y, x_true, iterations: int):
    """The local oracle run as a policy: at every iteration the candidate of the grid with the largest PSNR gain is
    executed. It uses the ground truth, so it is a reference for the regret, not a reconstruction method."""
    sw = switcher
    stepper = Stepper(sw, operator, y, x_true)
    none_i = sw.prior_names.index("none")
    x_k, state, last = x0, None, (None, None, None)
    psnrs, choices = [stepper.psnr(x0)], []
    for it in range(iterations):
        best = None
        for solver_i, solver_name in enumerate(sw.solver_names):
            for theta in solver_parameter_grid(solver_name):
                for lik_i in range(len(sw.likelihood_names)):
                    st, cfg = stepper.solver_step(x_k, state, last, solver_i, lik_i, theta)
                    for prior_i in range(len(sw.prior_names)):
                        for strength in ((0.0,) if prior_i == none_i else GRID["prior_strength"]):
                            x_next, new_state = stepper.finish(x_k, st, cfg, solver_i, prior_i, strength, it)
                            value = stepper.psnr(x_next)
                            if best is None or value > best[0]:
                                best = (value, x_next, new_state, (solver_i, lik_i, prior_i), strength)
        x_k, state, last = best[1], best[2], best[3]
        psnrs.append(best[0])
        choices.append({"solver": sw.solver_names[last[0]], "likelihood": sw.likelihood_names[last[1]],
                        "prior": sw.prior_names[last[2]], "prior_strength": best[4]})
    return psnrs, choices


def arguments(condition: str) -> list[str]:
    setup = CONDITIONS[condition]
    return [*COMMON_ARGS, "--num-masks", str(setup["num_masks"]), "--max-iters", str(setup["max_iters"])]


def build(device, condition: str = "reference"):
    args = build_parser().parse_args(arguments(condition))
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    payload = torch.load(ROOT / CHECKPOINT, map_location=device, weights_only=False)
    saved = payload["metadata"]["agent_config"]  # the ranges of the continuous actions the policy was trained with
    agent_cfg = AgentRLConfig(**{f.name: saved[f.name] for f in fields(AgentRLConfig) if f.name in saved})
    if condition == "training":
        # The masks saved by the training run (the same as those of the unrolled network's run, B8A). The seeded
        # GPU generator does not reproduce them on another GPU model, so they are not regenerated.
        masks = torch.load(ROOT / TRAINING_MASKS, map_location=device, weights_only=False)["masks"]
        operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=True)
    else:
        operator, _ = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    controller = AgentController(list(args.solver_portfolio), list(args.likelihood_portfolio), list(args.prior_portfolio),
                                 hidden_dim=args.hidden_dim, config=agent_cfg, device=device)
    controller.load_state_dict(payload["controller_state_dict"])
    controller.eval()
    switcher = AgenticCDPSwitcher(cfg=cfg, max_iter=args.max_iters, controller=controller, rl_config=agent_cfg,
                                  solver_names=list(args.solver_portfolio), likelihood_names=list(args.likelihood_portfolio),
                                  prior_names=list(args.prior_portfolio), eps=args.eps)
    return args, cfg, cdtype, operator, controller, switcher


def summarize(rows: list[dict], phases: dict) -> dict:
    def col(key, subset=None):
        return np.array([r[key] for r in (rows if subset is None else subset)], dtype=float)

    def stats(values):
        return {"mean": float(values.mean()), "median": float(np.median(values)),
                "q25": float(np.percentile(values, 25)), "q75": float(np.percentile(values, 75))}

    out = {"states": len(rows), "images": len({r["sample_index"] for r in rows}), "by_iteration_range": {}}
    for label, (lo, hi) in phases.items():
        sub = [r for r in rows if lo <= r["iteration"] <= hi]
        if not sub:
            continue
        oracle, policy = col("gain_oracle", sub), col("gain_policy_mean", sub)
        out["by_iteration_range"][label] = {
            "states": len(sub),
            "oracle_gain_db": stats(oracle), "policy_gain_db": stats(policy), "regret_db": stats(oracle - policy),
            "executed_gain_db": stats(col("gain_executed", sub)),
            "most_likely_action_gain_db": stats(col("gain_mode", sub)),
            "regret_of_most_likely_action_db": stats(oracle - col("gain_mode", sub)),
            "most_likely_action_share_of_oracle_gain": float(col("gain_mode", sub).sum() / oracle.sum()) if oracle.sum() > 0 else None,
            "most_likely_action_improves_share": float(np.mean(col("gain_mode", sub) > 0)),
            "library_oracle_gain_db": stats(col("gain_library_oracle", sub)),
            "regret_of_executed_action_within_library_db": stats(col("regret_library_executed", sub)),
            "oracle_improves_share": float(np.mean(oracle > 0)),
            "policy_improves_in_expectation_share": float(np.mean(policy > 0)),
            "regret_below_oracle_gain_share": float(np.mean((oracle - policy) < oracle)),
            "policy_share_of_oracle_gain": float(policy.sum() / oracle.sum()) if oracle.sum() > 0 else None,
            "policy_probability_of_oracle_choice": stats(col("policy_probability_of_oracle_choice", sub)),
            "policy_prior_strength_mean": float(col("policy_prior_strength_mean", sub).mean()),
            "oracle_prior_strength_mean": float(col("oracle_prior_strength", sub).mean()),
            "best_gain_by_prior_db": {name: float(col(f"best_gain_prior_{name}", sub).mean())
                                      for name in sorted({r["oracle_prior"] for r in rows} | {"none"})},
            "best_gain_with_executed_parameters_db": float(col("gain_library_oracle", sub).mean()),
            "oracle_solver_share": {name: float(np.mean([r["oracle_solver"] == name for r in sub]))
                                    for name in sorted({r["oracle_solver"] for r in rows})},
            "oracle_prior_share": {name: float(np.mean([r["oracle_prior"] == name for r in sub]))
                                   for name in sorted({r["oracle_prior"] for r in rows})},
            "executed_solver_share": {name: float(np.mean([r["executed_solver"] == name for r in sub]))
                                      for name in sorted({r["executed_solver"] for r in rows})},
        }
    return out


POLICY_GAIN = {"most_likely": "gain_mode", "sampled": "gain_policy_mean"}  # column of the policy's expected gain
POLICY_COLORS = {"most_likely": "#2a78d6", "sampled": "#eda100"}  # two colors of the set used in toy_contraction.py


def training_folders() -> dict:
    base = CONDITIONS["training"]["out"]
    return {"most_likely": base.with_name(base.name + "_deterministic"), "sampled": base}


def gain_grids(rows: list[dict], name: str) -> dict:
    """(images, iterations) arrays of the oracle gain, the expected gain of the policy and the executed gain."""
    images = sorted({r["sample_index"] for r in rows}, key=float)
    n_it = int(max(float(r["iteration"]) for r in rows)) + 1
    grid = {key: np.zeros((len(images), n_it)) for key in ("best", "own", "executed")}
    for r in rows:
        i, k = images.index(r["sample_index"]), int(float(r["iteration"]))
        grid["best"][i, k], grid["own"][i, k] = float(r["gain_oracle"]), float(r[POLICY_GAIN[name]])
        grid["executed"][i, k] = float(r["gain_executed"])
    return grid


def theorem_terms(grid: dict, psnr) -> dict:
    """The terms of Assumptions 1-2 and Theorem 1 with the oracle of the candidate set: sums of the oracle gain and
    of the regret over the rollout (their difference is the expected PSNR gain), the per-state condition
    eps_k < Delta_star_k, and the uniform constants of the geometric bound for the first K iterations."""
    eps = grid["best"] - grid["own"]
    uniform = {}
    for K in range(1, 9):  # constants valid at every state of the first K iterations of the 20 rollouts
        e, b = float(eps[:, :K].max()), float(grid["best"][:, :K].min())
        uniform[str(K)] = {"eps_pol_db": e, "min_oracle_gain_db": b, "rho_bar": 10 ** (-b / 10),
                           "factor": 10 ** (-(b - e) / 10), "guaranteed_gain_db": K * (b - e),
                           "observed_gain_db": float((psnr[:, K] - psnr[:, 0]).mean())}
    difference = (grid["executed"] - grid["own"]).sum(axis=1) * 16 / 15  # executed minus the other 15 samples
    return {
        "sum_over_rollout_db": {"oracle": float(grid["best"].sum(axis=1).mean()), "policy": float(grid["own"].sum(axis=1).mean()),
                                "regret": float(eps.sum(axis=1).mean()), "executed": float(grid["executed"].sum(axis=1).mean())},
        "sum_first_six_iterations_db": {"oracle": float(grid["best"][:, :6].sum(axis=1).mean()),
                                        "policy": float(grid["own"][:, :6].sum(axis=1).mean())},
        "regret_at_iteration_12_db": float(eps[:, 12].mean()),
        "regret_mean_without_iteration_12_db": float(np.delete(eps, 12, axis=1).mean()),
        "regret_below_oracle_gain_share": {"k<=5": float(np.mean(eps[:, :6] < grid["best"][:, :6])),
                                           "k>=6": float(np.mean(eps[:, 6:] < grid["best"][:, 6:]))},
        "k>=6": {"oracle_gain_mean_db": float(grid["best"][:, 6:].mean()), "regret_mean_db": float(eps[:, 6:].mean()),
                 "states_where_the_oracle_does_not_improve": int(np.sum(grid["best"][:, 6:] <= 0)),
                 "mean_psnr_range_db": [float(psnr[:, 6:].mean(axis=0).min()), float(psnr[:, 6:].mean(axis=0).max())]},
        "largest_regret_by_iteration_db": eps.max(axis=0).tolist(),
        "smallest_oracle_gain_by_iteration_db": grid["best"].min(axis=0).tolist(),
        "geometric_bound_uniform_constants": uniform,
        "largest_K_with_factor_below_one": max([int(K) for K, v in uniform.items() if v["factor"] < 1], default=0),
        "executed_minus_expected_gain_db": {"mean": float(difference.mean()),
                                            "standard_error": float(difference.std(ddof=1) / np.sqrt(len(difference)))},
    }


def paper_numbers() -> dict:
    """The numbers quoted in Section 5.4 of the paper and its table, from the two runs at the training condition
    (most likely actions: --condition training --deterministic; sampled actions: --condition training) and from
    the oracle run as a policy (--condition training --greedy-iterations 24)."""
    base = CONDITIONS["training"]["out"]
    out, psnr = {}, {}
    for name, folder in training_folders().items():
        with (folder / "states.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        joint = np.load(folder / "states.npz")["policy_probability"]
        it = np.array([float(r["iteration"]) for r in rows])
        best = np.array([float(r["gain_oracle"]) for r in rows])
        own = np.array([float(r[POLICY_GAIN[name]]) for r in rows])
        ranges = {"0-5": it <= 5, "6-11": (it >= 6) & (it <= 11), "12": it == 12, "13-23": it >= 13, "all": it >= 0}
        psnr[name] = np.array([f["psnr"] for f in sorted(summary["psnr"]["per_image"], key=lambda f: f["sample_index"])])
        out[name] = {
            "images": summary["images"], "states": len(rows), "candidates_per_state": summary["setup"]["candidates_per_state"],
            "table_db": {label: {"best": float(best[m].mean()), "policy": float(own[m].mean()),
                                 "regret": float((best - own)[m].mean()),
                                 "share_of_best_gain": float(own[m].sum() / best[m].sum())} for label, m in ranges.items()},
            "regret_median_db": float(np.median(best - own)),
            "best_candidate_improves_share": float(np.mean(best > 0)),
            "policy_improves_share": float(np.mean(own > 0)),
            "final_psnr_db": {"mean": float(psnr[name][:, -1].mean()), "std": float(psnr[name][:, -1].std(ddof=1))},
            "mean_psnr_by_iteration_db": psnr[name].mean(axis=0).tolist(),
            "probability_of_most_likely_combination": float(joint.reshape(len(joint), -1).max(axis=1).mean()),
        }
        out[name]["theorem_terms"] = theorem_terms(gain_grids(rows, name), psnr[name])
        if name == "most_likely":
            first = it <= 3
            traj = psnr[name].mean(axis=0)
            out[name].update({
                "first_four_iterations": {"largest_regret_db": float((best - own)[first].max()),
                                          "smallest_best_gain_db": float(best[first].min())},
                "share_of_total_gain_after_six_iterations": float((traj[6] - traj[0]) / (traj[-1] - traj[0])),
                "distinct_most_likely_combinations": sorted({"+".join((r["mode_solver"], r["mode_likelihood"], r["mode_prior"]))
                                                             for r in rows}),
                "most_likely_prior_strength_mean": float(np.mean([float(r["mode_prior_strength"]) for r in rows])),
                "psnr_before_iteration_12_minus_five_iterations_after_the_loss_db": float(traj[12] - traj[18]),
            })
        else:  # steps of the unrolled network that restart at its first layer against those that continue
            by_image = {}
            for r in rows:
                by_image.setdefault(r["sample_index"], []).append(r)
            changes, restarted, continued = [], [], []
            for image_rows in by_image.values():
                image_rows.sort(key=lambda r: float(r["iteration"]))
                for k in range(1, len(image_rows)):
                    r, previous = image_rows[k], image_rows[k - 1]
                    same = (r["executed_solver"], r["executed_likelihood"]) == (previous["executed_solver"], previous["executed_likelihood"])
                    changes.append(not same)
                    if r["executed_solver"] == "unrolled_raf" and float(r["iteration"]) >= 3:
                        (continued if same else restarted).append(float(r["gain_executed"]))
            out[name].update({
                "template_or_fidelity_changes_share": float(np.mean(changes)),
                "unrolled_step_from_iteration_3": {"restarted_mean_gain_db": float(np.mean(restarted)), "restarted_states": len(restarted),
                                                   "continued_mean_gain_db": float(np.mean(continued)), "continued_states": len(continued)},
            })
    greedy = json.loads((base / "greedy.json").read_text(encoding="utf-8"))
    index = [image["sample_index"] for image in greedy["images"]]
    oracle = np.array([image["psnr"] for image in greedy["images"]])
    out["oracle_as_a_policy"] = {"images": len(index), "final_psnr_db": float(oracle[:, -1].mean()),
                                 "most_likely_final_psnr_same_images_db": float(psnr["most_likely"][index][:, -1].mean()),
                                 "oracle_minus_most_likely_by_iteration_db": (oracle - psnr["most_likely"][index]).mean(axis=0).tolist()}
    (base / "paper_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def figure_training(paths: list[Path]) -> None:
    """Single-column figure of the paper's Section 5.4, from the two runs at the training condition (means over the
    images at each iteration k). (a), (b) Gain of the local oracle over the candidate actions and expected gain of
    the policy, with the regret as the shaded gap, for the most likely action and for the sampled policy. (c) The
    two regrets on a logarithmic axis."""
    import toy_contraction as toy  # same folder: the style of the other figures of the theory section
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.ticker import MultipleLocator

    plt = toy.setup_matplotlib()
    if plt.rcParams["text.usetex"]:
        plt.rcParams["text.latex.preamble"] += r"\usepackage{amssymb}"
    ink, ink2, grid_color = toy.INK, toy.INK2, toy.GRID
    names = {"most_likely": "most likely action", "sampled": "sampled policy"}
    mean = {}
    for name, folder in training_folders().items():
        with (folder / "states.csv").open(encoding="utf-8") as f:
            grid = gain_grids(list(csv.DictReader(f)), name)
        mean[name] = {"best": grid["best"].mean(axis=0), "own": grid["own"].mean(axis=0),
                      "eps": (grid["best"] - grid["own"]).mean(axis=0)}
    n_it = len(mean["sampled"]["best"])
    k = np.arange(n_it)
    oracle_style = dict(color=ink, linewidth=1.0, linestyle=(0, (3, 1.6)))
    fig = plt.figure(figsize=(3.5, 3.05), facecolor="white")
    axes = {"most_likely": fig.add_axes([0.16, 0.575, 0.375, 0.30]), "sampled": fig.add_axes([0.615, 0.575, 0.375, 0.30])}
    ax_c = fig.add_axes([0.16, 0.115, 0.83, 0.30])
    low = min(m["own"].min() for m in mean.values())
    high = max(m["best"].max() for m in mean.values())
    for letter, (name, ax) in zip("ab", axes.items()):
        m, color = mean[name], POLICY_COLORS[name]
        ax.axhline(0, color=ink2, linewidth=0.6)
        ax.fill_between(k, m["own"], m["best"], color=color, alpha=0.28, linewidth=0)
        ax.plot(k, m["best"], zorder=4, **oracle_style)
        ax.plot(k, m["own"], color=color, linewidth=1.3, marker="o", markersize=2.0, zorder=3)
        ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))
        ax.set_title(f"({letter}) {names[name]}", color=ink, fontsize=7.5, pad=3)
        ax.set_xlabel(r"iteration $k$", color=ink2, labelpad=1)
    axes["most_likely"].set_ylabel("one-step gain (dB)", color=ink2, labelpad=2)
    restart = int(np.argmin(mean["most_likely"]["own"]))  # the unrolled network starts again from its first layer
    axes["most_likely"].annotate("Unrolled RAF\nrestarts", (restart, mean["most_likely"]["own"][restart]),
                                 xytext=(restart + 1.6, mean["most_likely"]["own"][restart] + 0.02), ha="left",
                                 va="center", fontsize=6.5, color=ink2, linespacing=1.0)
    for name in mean:
        ax_c.semilogy(k, np.maximum(mean[name]["eps"], 1e-5), color=POLICY_COLORS[name], linewidth=1.3, marker="o",
                      markersize=2.0)
    floor = 10 ** np.floor(np.log10(max(min(m["eps"].min() for m in mean.values()), 1e-5)))
    ax_c.set_ylim(floor, 4 * max(m["eps"].max() for m in mean.values()))
    ax_c.set_ylabel(r"regret $\epsilon_k^{\mathrm{pol}}$ (dB)", color=ink2, labelpad=2)
    ax_c.set_xlabel(r"iteration $k$", color=ink2, labelpad=1)
    ax_c.set_title("(c) regret of the two policies", color=ink, fontsize=7.5, pad=3)
    # direct labels: above the line of the sampled policy, and below that of the most likely action where it is
    # lowest in the first half of the rollout
    ax_c.annotate(names["sampled"], (n_it - 5, mean["sampled"]["eps"][n_it - 8:n_it - 2].max()), xytext=(0, 3.5),
                  textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=ink2)
    first = slice(1, restart - 1)
    ax_c.annotate(names["most_likely"], (0.5 * (first.start + first.stop - 1), mean["most_likely"]["eps"][first].min()),
                  xytext=(0, -3.5), textcoords="offset points", ha="center", va="top", fontsize=6.5, color=ink2)
    for ax in (*axes.values(), ax_c):
        ax.set_xlim(-0.6, n_it - 0.4)
        ax.xaxis.set_major_locator(MultipleLocator(6))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(True, color=grid_color, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, length=2)
        ax.tick_params(which="minor", colors=grid_color, length=1.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid_color)
    axes["sampled"].tick_params(labelleft=False)
    colors = list(POLICY_COLORS.values())
    handles = [plt.Line2D([], [], **oracle_style),
               tuple(plt.Line2D([], [], color=c, linewidth=1.3) for c in colors),
               tuple(plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.28, linewidth=0) for c in colors)]
    labels = [r"$\Delta_{d_k^\star}$ (oracle)", r"$\mathbb{E}_{\pi}[\Delta_{d_k}]$ (policy)", r"$\epsilon_k^{\mathrm{pol}}$ (regret)"]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="upper center", ncol=3,
               frameon=False, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.012))
    for p in paths:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", action="store_true",
                        help="Only draw the figure of the paper's Section 5.4 from the finished runs at the training condition.")
    parser.add_argument("--paper-numbers", action="store_true",
                        help="Only write the numbers quoted in the paper from the finished runs at the training condition.")
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="reference")
    parser.add_argument("--deterministic", action="store_true",
                        help="Follow the most likely actions (deterministic evaluation) instead of sampled actions.")
    parser.add_argument("--out", type=Path, default=None, help="Default: the folder of the condition.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check", action="store_true",
                        help="Also run Agent.switcher on the first image with the same seed and compare the result.")
    parser.add_argument("--greedy-iterations", type=int, default=0,
                        help="Instead of the regret, run the local oracle as a policy for this many iterations.")
    opts = parser.parse_args()
    if opts.paper_numbers:
        print(json.dumps(paper_numbers(), indent=1))
        return
    if opts.figure:
        base = CONDITIONS["training"]["out"]
        figure_training([base / f"agent_regret_training.{ext}" for ext in ("pdf", "png", "svg")])
        print(f"figure written to {base / 'agent_regret_training.pdf'}")
        return
    setup = CONDITIONS[opts.condition]
    default_out = setup["out"]
    if opts.deterministic:
        default_out = default_out.with_name(default_out.name + "_deterministic")
    opts.out = opts.out or default_out
    opts.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(opts.device)
    args, cfg, cdtype, operator, controller, switcher = build(device, opts.condition)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    paths = list_images(ROOT / args.data_dir, args.split)[opts.start_index: opts.start_index + opts.images]
    if opts.greedy_iterations > 0:
        results = []
        for n, path in enumerate(paths):
            index = opts.start_index + n
            x_true, _ = load_phase_batch([path], args.image_size, cdtype, device)
            y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + index)
            tic = time.perf_counter()
            with torch.no_grad():
                x0 = initializer.build(y, operator, cfg)
                psnrs, choices = greedy_rollout(switcher, operator, x0, y, x_true, opts.greedy_iterations)
            results.append({"sample_index": index, "psnr": psnrs, "choices": choices})
            print(f"[greedy] image {n + 1}/{len(paths)} index {index}: PSNR {psnrs[0]:.2f} -> {psnrs[-1]:.2f} dB "
                  f"(best {max(psnrs):.2f} at iteration {int(np.argmax(psnrs))}), {time.perf_counter() - tic:.0f} s", flush=True)
            (opts.out / "greedy.json").write_text(json.dumps(
                {"iterations": opts.greedy_iterations, "grid": {k: list(v) for k, v in GRID.items()}, "images": results},
                indent=1), encoding="utf-8")
        return
    rows, libraries, joints, finals = [], [], [], []
    for n, path in enumerate(paths):
        index = opts.start_index + n
        x_true, _ = load_phase_batch([path], args.image_size, cdtype, device)
        y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + index)
        tic = time.perf_counter()
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            torch.manual_seed(int(args.seed) + 1000 + index)
            x_hat, image_rows, libs, jts, psnrs = rollout(switcher, controller, operator, x0, y, x_true,
                                                          setup["analyzed"], opts.deterministic)
            if opts.check and n == 0:
                torch.manual_seed(int(args.seed) + 1000 + index)
                x_ref, _ = switcher.forward(x0, y, operator, mode="rl", controller=controller, x_true=x_true,
                                            deterministic=opts.deterministic, store_history=False)
                print(f"[check] PSNR of this rollout {psnrs[-1]:.4f} dB, of Agent.switcher {compute_global_phase_psnr(x_ref, x_true):.4f} dB,"
                      f" max |difference| {float((x_hat - x_ref).abs().max()):.2e}", flush=True)
                x_det, _ = switcher.forward(x0, y, operator, mode="rl", controller=controller, x_true=x_true,
                                            deterministic=True, store_history=False)
                print(f"[check] deterministic evaluation (most likely actions): {psnrs[0]:.4f} -> "
                      f"{compute_global_phase_psnr(x_det, x_true):.4f} dB", flush=True)
        for row in image_rows:
            rows.append({"sample_index": index, **row})
        libraries.extend(libs)
        joints.extend(jts)
        finals.append({"sample_index": index, "psnr_init": psnrs[0], "psnr_final": psnrs[-1], "psnr": psnrs})
        print(f"[regret] image {n + 1}/{len(paths)} index {index}: PSNR {psnrs[0]:.2f} -> {psnrs[-1]:.2f} dB, "
              f"{time.perf_counter() - tic:.0f} s", flush=True)
        with (opts.out / "states.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    np.savez(opts.out / "states.npz", library_gain=np.array(libraries), policy_probability=np.array(joints),
             sample_index=np.array([r["sample_index"] for r in rows]), iteration=np.array([r["iteration"] for r in rows]),
             solvers=np.array(switcher.solver_names), likelihoods=np.array(switcher.likelihood_names),
             priors=np.array(switcher.prior_names))
    summary = {"setup": {"condition": opts.condition, "checkpoint": CHECKPOINT, "arguments": arguments(opts.condition),
                         "actions": "most likely (deterministic)" if opts.deterministic else "sampled from the policy",
                         "analyzed_iterations": list(setup["analyzed"]),
                         "policy_samples": N_POLICY_SAMPLES, "grid": {k: list(v) for k, v in GRID.items()},
                         "candidates_per_state": rows[0]["candidates"]},
               "psnr": {"init_mean": float(np.mean([f["psnr_init"] for f in finals])),
                        "final_mean": float(np.mean([f["psnr_final"] for f in finals])), "per_image": finals},
               **summarize(rows, setup["ranges"])}
    (opts.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "setup"}, indent=2)[:6000])


if __name__ == "__main__":
    main()
