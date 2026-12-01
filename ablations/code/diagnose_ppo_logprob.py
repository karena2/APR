"""Diagnose the rollout/update log-probability mismatch of AgentController in the original B12 setting.

AgentController.select_action scores the *unclamped* Beta sample u, while
_evaluate_actions (used by update_policy) scores clamp(u, eps, 1 - eps) with
eps = beta_clip = 1e-4. When a sample falls in [0, eps) or (1 - eps, 1], the two
log-probabilities differ. update_policy computes the approximate KL on its first
minibatch *before* any parameter change, so any difference there is pure mismatch;
if it exceeds target_kl (0.03) PPO stops after one gradient step.

This script replays training rollouts for saved B12 checkpoints (exact B12 arguments:
FFHQ train images, L = 4 uniform-phase masks, 30 dB, 24-step rollouts shared across a
batch) and reports, per checkpoint:

* the first-minibatch approximate KL and whether it triggers the early stop,
* how often each continuous head samples inside the clamp region, and the Beta shape
  (U-shaped if a parameter < 1, where the density diverges at the boundary),
* the per-head share of the log-probability mismatch and the PPO ratios it produces.

With --inference it also measures the evaluation setting (L = 1, 600 iterations,
stochastic actions) and the effect of clamping on the physical controls.

Usage (from the repository root):
    python ablations/code/diagnose_ppo_logprob.py --epochs 1 2 5 10 15 20 25 30 --inference
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Agent.runner as agent_runner  # noqa: E402
from Agent.controller import AgentController, AgentRollout  # noqa: E402
from Agent.switcher import AgenticCDPSwitcher  # noqa: E402
from baselines.B12_agentic_selector import B12_DEFAULT_ARGS  # noqa: E402
from baselines.common import make_operator  # noqa: E402
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from utils.common import get_dtypes  # noqa: E402

CKPT_DIR = ROOT / "runs" / "baselines" / "B12_agentic_selector"
HEADS = ("step", "rho", "raar", "prior_strength")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, nargs="*", default=[1, 2, 5, 10, 15, 20, 25, 30])
    parser.add_argument("--include-final", action="store_true", default=True)
    parser.add_argument("--rollouts", type=int, default=4, help="Training rollouts per checkpoint.")
    parser.add_argument("--batch-size", type=int, default=128, help="B12 training batch size.")
    parser.add_argument("--inference", action="store_true", help="Also measure the L=1, 600-iteration evaluation.")
    parser.add_argument("--inference-samples", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "ablations" / "runs" / "ppo_logprob_diagnosis.json")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build(num_masks: int, max_iters: int, seed: int):
    argv = [*B12_DEFAULT_ARGS, "--num-masks", str(num_masks), "--max-iters", str(max_iters), "--seed", str(seed),
            "--eval-only"]
    args = agent_runner.build_parser().parse_args(argv)
    device = agent_runner.resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = agent_runner.build_config(args, device)
    agent_cfg = agent_runner.build_agent_config(args)
    controller = AgentController(list(args.solver_portfolio), list(args.likelihood_portfolio), list(args.prior_portfolio),
                                 hidden_dim=args.hidden_dim, config=agent_cfg, device=device)
    switcher = AgenticCDPSwitcher(cfg=cfg, max_iter=args.max_iters, controller=controller, rl_config=agent_cfg,
                                  solver_names=list(args.solver_portfolio),
                                  likelihood_names=list(args.likelihood_portfolio),
                                  prior_names=list(args.prior_portfolio), eps=args.eps)
    operator, _ = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    return args, cfg, controller, switcher, operator, device, dtype, cdtype


def load(controller: AgentController, path: Path, device) -> None:
    payload = torch.load(path, map_location=device)
    controller.load_state_dict(payload.get("controller_state_dict", payload))
    controller.eval()


@torch.no_grad()
def analyse_rollout(controller: AgentController, rollout: AgentRollout) -> dict:
    """Per-step stored vs recomputed log-probabilities, exactly as update_policy's first minibatch."""
    device = next(controller.parameters()).device
    eps = controller.config.beta_clip
    obs = torch.nan_to_num(torch.stack([o.to(device) for o in rollout.observations]), nan=0.0, posinf=1e3, neginf=-1e3)
    old = torch.stack([lp.detach().reshape(()) for lp in rollout.log_probs]).to(device)
    acts = rollout.actions
    out = controller.policy(obs)
    new_total = torch.zeros_like(old)
    unclamped_total = torch.zeros_like(old)
    for key, name in (("solver", "solver_logits"), ("likelihood", "likelihood_logits"), ("prior", "prior_logits")):
        a = torch.stack([x[key].reshape(()) for x in acts]).to(device).long()
        lp = Categorical(logits=out[name]).log_prob(a)
        new_total += lp
        unclamped_total += lp
    per_head = {}
    for head in HEADS:
        u = torch.stack([x[f"{head}_unit"].reshape(()) for x in acts]).to(device)
        dist = controller._beta_dist(out[f"{head}_params"])
        lp_unclamped = dist.log_prob(u)
        lp_clamped = dist.log_prob(u.clamp(eps, 1.0 - eps))
        new_total += lp_clamped
        unclamped_total += lp_unclamped
        alpha, beta = dist.concentration1, dist.concentration0
        per_head[head] = {
            "in_clamp_region": ((u < eps) | (u > 1 - eps)).float().cpu().numpy(),
            "at_low_edge": (u < eps).float().cpu().numpy(),
            "at_high_edge": (u > 1 - eps).float().cpu().numpy(),
            "u_shaped": ((alpha < 1) | (beta < 1)).float().cpu().numpy(),
            "alpha": alpha.cpu().numpy(),
            "beta": beta.cpu().numpy(),
            "delta_logprob": (lp_clamped - lp_unclamped).cpu().numpy(),
        }
    log_ratio = new_total - old
    ratio = torch.exp(log_ratio)
    kl = ((ratio - 1.0) - log_ratio).mean()
    # Sanity: without clamping, the recomputation must reproduce the stored log-probabilities.
    reproduction_error = (unclamped_total - old).abs().max()
    adv, _ = rollout.compute_gae_returns(controller.config.discount, controller.config.gae_lambda)
    return {
        "approx_kl_first_minibatch": float(kl),
        "early_stop": bool(kl.item() > controller.config.target_kl),
        "reproduction_error_unclamped": float(reproduction_error),
        "log_ratio": log_ratio.cpu().numpy(),
        "ratio": ratio.cpu().numpy(),
        "advantage": adv.detach().cpu().numpy(),
        "per_head": per_head,
    }


def summarize(results: list[dict]) -> dict:
    kl = np.array([r["approx_kl_first_minibatch"] for r in results])
    log_ratio = np.concatenate([r["log_ratio"] for r in results])
    ratio = np.concatenate([r["ratio"] for r in results])
    adv = np.concatenate([r["advantage"] for r in results])
    mismatched = np.abs(log_ratio) > 1e-4
    summary = {
        "rollouts": len(results),
        "steps": int(log_ratio.size),
        "approx_kl_first_minibatch_mean": float(kl.mean()),
        "approx_kl_first_minibatch_max": float(kl.max()),
        "early_stop_fraction": float(np.mean([r["early_stop"] for r in results])),
        "steps_with_mismatch_fraction": float(mismatched.mean()),
        "ratio_below_0.8_fraction": float((ratio < 0.8).mean()),
        "ratio_above_1.2_fraction": float((ratio > 1.2).mean()),
        "log_ratio_min": float(log_ratio.min()),
        "log_ratio_max": float(log_ratio.max()),
        "mismatched_steps_with_negative_advantage": float((adv[mismatched] < 0).mean()) if mismatched.any() else None,
        "reproduction_error_unclamped_max": float(max(r["reproduction_error_unclamped"] for r in results)),
        "heads": {},
    }
    for head in HEADS:
        get = lambda k: np.concatenate([r["per_head"][head][k] for r in results])  # noqa: E731
        delta = get("delta_logprob")
        summary["heads"][head] = {
            "in_clamp_region_fraction": float(get("in_clamp_region").mean()),
            "low_edge_fraction": float(get("at_low_edge").mean()),
            "high_edge_fraction": float(get("at_high_edge").mean()),
            "u_shaped_fraction": float(get("u_shaped").mean()),
            "alpha_median": float(np.median(get("alpha"))),
            "beta_median": float(np.median(get("beta"))),
            "share_of_abs_mismatch": float(np.abs(delta).sum() / max(np.abs(log_ratio).sum(), 1e-12)),
            "delta_logprob_min": float(delta.min()),
            "delta_logprob_max": float(delta.max()),
        }
    return summary


def train_rollouts(args, cfg, controller, switcher, operator, device, cdtype, n_rollouts, batch_size, seed) -> list[dict]:
    paths = agent_runner.select_train_paths(args)
    rng = np.random.default_rng(seed)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    results = []
    for r in range(n_rollouts):
        batch = [paths[i] for i in rng.choice(len(paths), size=batch_size, replace=False)]
        x_true, _ = agent_runner.load_batch(batch, args.image_size, cdtype, device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 1000 * r)
        y = operator.measure(x_true, snr_db=args.snr_db, rng=gen)
        torch.manual_seed(seed + r)
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            rollout = AgentRollout(device)
            switcher.forward(x0, y, operator, mode="rl", controller=controller, rollout=rollout, x_true=x_true,
                             deterministic=False, store_history=False)
        results.append(analyse_rollout(controller, rollout))
    return results


@torch.no_grad()
def inference_edges(controller, switcher, operator, args, cfg, device, cdtype, n_samples, seed) -> dict:
    """Evaluation setting: how often units hit the clamp region and how much clamping would move the controls."""
    paths = agent_runner.list_images(Path(args.data_dir).expanduser(), "validation")[:n_samples]
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    eps = controller.config.beta_clip
    cfgc = controller.config
    ranges = {"step": (cfgc.step_size_min, cfgc.step_size_max, cfgc.log_step_size),
              "rho": (cfgc.rho_min, cfgc.rho_max, cfgc.log_rho),
              "raar": (cfgc.raar_beta_min, cfgc.raar_beta_max, False),
              "prior_strength": (cfgc.prior_strength_min, cfgc.prior_strength_max, False)}
    edge_counts = {h: 0 for h in HEADS}
    max_rel_change = {h: 0.0 for h in HEADS}
    max_abs_change = {h: 0.0 for h in HEADS}
    total = 0
    for i, path in enumerate(paths):
        x_true, _ = agent_runner.load_batch([path], args.image_size, cdtype, device)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + i)
        y = operator.measure(x_true, snr_db=args.snr_db, rng=gen)
        torch.manual_seed(seed + i)
        x0 = initializer.build(y, operator, cfg)
        rollout = AgentRollout(device)
        switcher.forward(x0, y, operator, mode="rl", controller=controller, rollout=rollout, x_true=x_true,
                         deterministic=False, store_history=False)
        for act in rollout.actions:
            total += 1
            for head in HEADS:
                u = act[f"{head}_unit"].reshape(())
                if u < eps or u > 1 - eps:
                    edge_counts[head] += 1
                    low, high, log_scale = ranges[head]
                    a = controller._scale_unit(u, low, high, log_scale)
                    b = controller._scale_unit(u.clamp(eps, 1 - eps), low, high, log_scale)
                    max_abs_change[head] = max(max_abs_change[head], float((a - b).abs()))
                    max_rel_change[head] = max(max_rel_change[head], float((a - b).abs() / b.abs().clamp_min(1e-12)))
    return {
        "samples": len(paths),
        "steps": total,
        "in_clamp_region_fraction": {h: edge_counts[h] / max(total, 1) for h in HEADS},
        "max_abs_change_of_physical_control": max_abs_change,
        "max_rel_change_of_physical_control": max_rel_change,
    }


def main() -> None:
    args_cli = parse_args()
    report = {"checkpoints": {}}
    args, cfg, controller, switcher, operator, device, dtype, cdtype = build(4, 24, args_cli.seed)
    ckpts = [(f"epoch_{e:03d}", CKPT_DIR / f"controller_epoch_{e:03d}.pt") for e in args_cli.epochs]
    if args_cli.include_final:
        ckpts.append(("final", CKPT_DIR / "controller.pt"))
    for name, path in ckpts:
        if not path.exists():
            print(f"skip {name}: {path} not found", flush=True)
            continue
        load(controller, path, device)
        results = train_rollouts(args, cfg, controller, switcher, operator, device, cdtype,
                                 args_cli.rollouts, args_cli.batch_size, args_cli.seed)
        summary = summarize(results)
        report["checkpoints"][name] = summary
        heads = ", ".join(f"{h}: {v['in_clamp_region_fraction']:.3f}/{v['share_of_abs_mismatch']:.2f}"
                          for h, v in summary["heads"].items())
        print(f"{name}: KL1 mean {summary['approx_kl_first_minibatch_mean']:.3g} max {summary['approx_kl_first_minibatch_max']:.3g}, "
              f"early stop {summary['early_stop_fraction']:.2f}, mismatched steps {summary['steps_with_mismatch_fraction']:.3f} "
              f"| edge fraction/mismatch share: {heads} | repro err {summary['reproduction_error_unclamped_max']:.1e}", flush=True)
    if args_cli.inference:
        args1, cfg1, controller1, switcher1, operator1, device1, _, cdtype1 = build(1, 600, args_cli.seed)
        load(controller1, CKPT_DIR / "controller.pt", device1)
        report["inference_L1_600it"] = inference_edges(controller1, switcher1, operator1, args1, cfg1, device1, cdtype1,
                                                       args_cli.inference_samples, args_cli.seed)
        print("inference:", json.dumps(report["inference_L1_600it"]), flush=True)
    args_cli.out.parent.mkdir(parents=True, exist_ok=True)
    args_cli.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved", args_cli.out)


if __name__ == "__main__":
    main()
