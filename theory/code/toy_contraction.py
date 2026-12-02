"""Toy illustration of the conditional analysis (paper Section 5): local contraction of gradient-type operators.

Problem. A phase-only object with three pixels, x* in C^3 with |x*_j| = 1, measured with L coded diffraction
patterns (uniform-phase masks, unitary DFT): y = |A x|^2, noiseless. Modulo the global phase the object has two
free parameters, the relative phase errors (delta_2, delta_3) of an estimate x = x* . (1, e^{i delta_2},
e^{i delta_3}), so the whole phase-retrieval landscape is a surface over the torus [-pi, pi)^2 and the solution
orbit is the origin.

Library. Three gradient-type operators, each followed by the projection onto unit-modulus objects (as every
update of the paper's library): x+ = Pi_S(x - eta_d g_d(x)), with g_d the gradient of
    WF   intensity loss                      (Candes et al., 2015)
    AF   amplitude loss                      (Wang et al., 2018)
    RAF  reweighted amplitude loss           (Wang et al., 2018; weights |z| / (|z| + beta b), beta = 5)
One step size per operator, tuned on a separate set of random instances (fewest mean iterations from the
spectral initializer). The number of masks is L = 2 (N_MASKS).
TWF (truncated Poisson-likelihood loss, Chen & Candes, 2017) is implemented but not in the library (KINDS):
without truncated measurements its gradient equals 4 x the AF gradient to first order near the solution, and its
tuned step is 1/4 of AF's, so the two operators coincide there and the oracle would only break ties between them.

Quantities of Section 5, evaluated pointwise (V = dist^2 to the solution orbit, e = aligned error,
R_d = x - x_d^+):
    Q_d(x) = V(x_d^+) / V(x)                                  one-step contraction quotient
    q_d(x) = ||e - R_d||^2 / V(x)                             certificate: smallest factor of Definition 1, Q_d <= q_d
    oracle d*(x) = argmin_d Q_d(x)                            best local operator (Assumption 1)
Region-level certificates (Proposition 1 on the balls B_r = {dist(x, x*) <= r}): with c_d = eta_d / 2, the
regularity constant of operator d on B_r is mu_d(r) = inf_{B_r} (1 - q_d) / (2 eta_d), and the factor it certifies
is rho_d(r) = 1 - 2 eta_d mu_d(r) = sup_{B_r} q_d. The certified radius of d is the largest r with rho_d(r) < 1; a
rollout that starts inside stays inside and obeys V_{k+1} <= rho_d(sqrt(V_k)) V_k, which bounds its iterations
before it is run. The same quantities are computed for the best operator at each state (sup_{B_r} min_d q_d).
The suprema are taken over a grid (with rings of points around the solution), so the certified radius is the
distance of the nearest grid point where the certificate fails, reduced by one grid step, and the envelope reads
rho_d one grid step farther out than the current distance.
Along a rollout that reaches the solution in K iterations, the mean contraction is 10 log10(V_0 / V_K) / K dB per
iteration (the geometric mean of its one-step quotients is 10^(-that / 10)); the fixed solver with the largest
mean contraction is reported for every starting point.

Starting points: the spectral initializer, a unit-modulus object with uniformly random phases, and the
zero-phase object x0 = (1, 1, 1). (Because x* has uniformly random phases, the zero-phase start is, relative to
the solution, also uniformly distributed over the landscape.)

Outputs (theory/runs/toy_contraction/):
    toy_contraction_inits.{pdf,png,svg}   paper figure: for each starting point (columns), (a) the landscape colored by
                                    the best contracting operator, (b) a zoom with the oracle rollout and (c) the
                                    certified one-step gain of every operator at each iteration of that rollout, all
                                    on one instance: the test instance, among those where every policy converges from
                                    the three starting points, whose iteration counts are closest to the medians.
    toy_contraction_region.{pdf,png,svg}  (a) worst-case certified gain on the ball of radius r for the displayed
                                    instance, with its three starting points; (b) share of the random instances
                                    whose ball of radius r is certified, for each operator and for the oracle
    toy_contraction_inits_data.pkl.gz     what the figures are drawn from (--plot-only redraws them without recomputing)
    toy_contraction_inits_stats.json      step sizes, numbers of the displayed instance and statistics over random
                                    instances for each starting point (with the tuning-free check: every operator
                                    with its best step size at each visited state)
    toy_contraction[_<init>].*      with --figure single: one starting point, four panels ((a), (b), (c) certified
                                    one-step gain of every operator along the oracle rollout, (d) V versus iteration)

Text is typeset with LaTeX (Computer Modern) when a LaTeX installation is found.

Usage (from the repository root):
    python theory/code/toy_contraction.py                                # three starting points, panels (a)-(c)
    python theory/code/toy_contraction.py --plot-only                    # redraw from the saved data
    python theory/code/toy_contraction.py --figure single --init random  # four panels for one starting point
    python theory/code/toy_contraction.py --masks 3                      # another number of masks (files end in _L3)
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "theory" / "runs" / "toy_contraction"

N_PIX, N_MASKS = 3, 2
KINDS = ("WF", "AF", "RAF")  # the library; "TWF" is also available
TWF_LB, TWF_UB, TWF_H = 0.3, 5.0, 5.0
RAF_BETA = 5.0
EPS = 1e-12
TOL = 1e-10          # convergence: V(x_k) <= TOL
V_FLOOR = 1e-14      # V is computed with rounding errors of about 1e-15: smaller values are not meaningful
K_MAX = 300
ETA_GRID = {"WF": np.geomspace(0.1, 8, 40), "TWF": np.geomspace(0.05, 4, 40), "AF": np.geomspace(0.2, 16, 40),
            "RAF": np.geomspace(0.5, 60, 40)}
BEST_STEP_GRID = np.geomspace(0.02, 8, 60)  # tuning-free check: step sizes relative to the tuned step of each operator
TUNE_SEED, TEST_SEED = 100, 200
SWITCH_TOL_DB = 0.1  # a switch of the oracle is counted when it gains more than this over keeping its operator
CERTIFICATE_GAP_SHOWN_DB = 0.3  # panel (c): the actual gain is drawn when it exceeds the certificate by more than this
REGION_GRID, REGION_GRID_SHOWN = 361, 1921  # region-level certificates: points per side of the grid over the torus
#                                             (random instances: 0.0175 rad; displayed instance: 0.0033 rad)
REGION_RINGS = (1e-3, 0.7, 1.08, 360)  # rings around the solution, where the grid is too coarse: smallest and largest
#                                        radius (rad), ratio of consecutive radii, points per ring (1 degree)
REGION_BLOCK = 250   # the suprema over the balls are tabulated every REGION_BLOCK points, in order of distance
LONG_K_MAX = 3000    # iteration cap used to check that the rollouts starting in a certified ball converge
CERTIFICATE_AXIS_HEADROOM = 1.35  # panel (c) of the paper figure: the axis ends at this multiple of the largest certified
#                                   gain; actual gains beyond it are written as numbers


# ------------------------------------------------------------------------------------------------
# Model, operators, Section-5 quantities (all batched over leading dimensions)
# ------------------------------------------------------------------------------------------------
def make_instances(rng: np.random.Generator, batch: int):
    """x* (B, n), A (B, m, n) with A^H A = L I, b = |A x*| (B, m)."""
    x_true = np.exp(1j * rng.uniform(-np.pi, np.pi, (batch, N_PIX)))
    masks = np.exp(1j * rng.uniform(-np.pi, np.pi, (batch, N_MASKS, N_PIX)))
    dft = np.fft.fft(np.eye(N_PIX), norm="ortho")
    A = (dft[None, None] * masks[:, :, None, :]).reshape(batch, N_MASKS * N_PIX, N_PIX)
    return x_true, A, np.abs(forward(A, x_true))


def forward(A, x):
    return np.einsum("...mn,...n->...m", A, x)


def gradient(kind: str, x, A, b):
    """Wirtinger gradient of the fidelity of operator `kind`."""
    z = forward(A, x)
    mag = np.abs(z)
    sign = z / np.maximum(mag, EPS)
    if kind == "WF":
        r = (mag**2 - b**2) * z
    elif kind == "TWF":
        res = mag**2 - b**2
        keep = (mag >= TWF_LB) & (mag <= TWF_UB) & (np.abs(res) <= TWF_H * np.abs(res).mean(-1, keepdims=True) * mag)
        r = 2 * keep * res / np.maximum(mag, EPS) * sign
    elif kind == "AF":
        r = (mag - b) * sign
    elif kind == "RAF":
        r = mag / (mag + RAF_BETA * b + EPS) * (mag - b) * sign
    else:
        raise ValueError(kind)
    return np.einsum("...mn,...m->...n", A.conj(), r) / b.shape[-1]


def apply(kind: str, eta: float, x, A, b):
    """x_d^+ = Pi_S(x - eta g_d(x))."""
    u = x - eta * gradient(kind, x, A, b)
    return u / np.maximum(np.abs(u), EPS)


def lyapunov(x, x_true):
    """V(x) = min_phi ||x - e^{i phi} x*||^2."""
    inner = np.sum(x_true.conj() * x, axis=-1)
    return np.maximum(np.sum(np.abs(x) ** 2 + np.abs(x_true) ** 2, axis=-1) - 2 * np.abs(inner), 0.0)


def aligned_error(x, x_true):
    inner = np.sum(x_true.conj() * x, axis=-1, keepdims=True)
    return x - inner / np.maximum(np.abs(inner), EPS) * x_true


def quotients(x, x_true, A, b, etas: dict):
    """Q_d(x) and the certificate q_d(x) for every operator: arrays (len(KINDS), ...)."""
    v = np.maximum(lyapunov(x, x_true), 1e-300)
    e = aligned_error(x, x_true)
    Q, q = [], []
    for kind in KINDS:
        x_new = apply(kind, etas[kind], x, A, b)
        Q.append(lyapunov(x_new, x_true) / v)
        q.append(np.sum(np.abs(e - (x - x_new)) ** 2, axis=-1) / v)
    return np.array(Q), np.array(q)


def best_step_quotients(x, x_true, A, b, etas: dict):
    """Q of every operator when it uses its best step size on BEST_STEP_GRID at each state: array (len(KINDS), N)."""
    v = np.maximum(lyapunov(x, x_true), 1e-300)
    out = []
    for kind in KINDS:
        u = x[None] - (BEST_STEP_GRID[:, None, None] * etas[kind]) * gradient(kind, x, A, b)[None]
        out.append(lyapunov(u / np.maximum(np.abs(u), EPS), x_true[None]).min(axis=0) / v)
    return np.array(out)


def gain_db(Q):
    """One-step PSNR gain 10 log10(1 / Q) (floored quotient: an exact hit of the solution is 120 dB)."""
    return 10 * np.log10(1 / np.maximum(Q, 1e-12))


def phase_coords(x, x_true):
    """Relative phase errors (delta_2, delta_3) of x with respect to x*."""
    r = x * x_true.conj()
    return np.stack([np.angle(r[..., 1] * r[..., 0].conj()), np.angle(r[..., 2] * r[..., 0].conj())], axis=-1)


def from_coords(delta, x_true):
    """x = x* . (1, e^{i delta_2}, e^{i delta_3}) for delta of shape (..., 2) and a single x* of shape (n,)."""
    delta = np.asarray(delta)
    phases = np.concatenate([np.zeros(delta.shape[:-1] + (1,)), delta], axis=-1)
    return x_true * np.exp(1j * phases)


def amplitude_loss(x, A, b):
    return 0.5 * np.mean((np.abs(forward(A, x)) - b) ** 2, axis=-1)


def spectral_init(A, b):
    """Leading eigenvector of (1/m) sum_j y_j a_j a_j^H, projected onto unit-modulus objects."""
    Y = np.einsum("...mn,...m,...mk->...nk", A.conj(), b**2, A) / b.shape[-1]
    x = np.linalg.eigh(Y)[1][..., -1]
    return x / np.maximum(np.abs(x), EPS)


INITS = {"spectral": "spectral initializer", "random": "random start", "zero": "zero-phase start"}


def initial_points(init: str, A, b, rng: np.random.Generator):
    """Starting points: the spectral initializer, a unit-modulus object with uniformly random phases, or the
    zero-phase object (all ones)."""
    if init == "spectral":
        return spectral_init(A, b)
    if init == "zero":
        return np.ones(b.shape[:-1] + (N_PIX,), dtype=complex)
    return np.exp(1j * rng.uniform(-np.pi, np.pi, b.shape[:-1] + (N_PIX,)))


# ------------------------------------------------------------------------------------------------
# Rollouts
# ------------------------------------------------------------------------------------------------
def rollout(policy, x0, x_true, A, b, etas: dict, rng=None, k_max: int = K_MAX):
    """policy: an operator name (fixed solver), "oracle" (argmin_d Q_d) or "random" (uniform switching).
    Returns V (K+1, B), picks (K, B) and the iterates (K+1, B, n); converged rollouts are frozen."""
    x = x0.copy()
    v = [lyapunov(x, x_true)]
    picks, xs = [], [x.copy()]
    for _ in range(k_max):
        cands = np.stack([apply(kind, etas[kind], x, A, b) for kind in KINDS])  # (len(KINDS), B, n)
        if policy == "oracle":
            pick = np.argmin(lyapunov(cands, x_true[None]), axis=0)
        elif policy == "random":
            pick = rng.integers(0, len(KINDS), size=x.shape[0])
        else:
            pick = np.full(x.shape[0], KINDS.index(policy))
        active = v[-1] > TOL
        x = np.where(active[:, None], np.take_along_axis(cands, pick[None, :, None], axis=0)[0], x)
        v.append(lyapunov(x, x_true))
        picks.append(np.where(active, pick, -1))
        xs.append(x.copy())
        if not (v[-1] > TOL).any():
            break
    return np.array(v), np.array(picks), np.array(xs)


def iterations(v):
    """First k with V_k <= TOL per rollout; K_MAX + 1 if never."""
    hit = v <= TOL
    return np.where(hit.any(axis=0), hit.argmax(axis=0), K_MAX + 1)


def mean_contraction_db(v):
    """Mean contraction of each rollout in dB per iteration, 10 log10(V_0 / V_K) / K, with K the iteration at which
    V <= TOL is reached; NaN for rollouts that never reach it. v: (K+1, B)."""
    k = iterations(v)
    reached = (k <= K_MAX) & (k > 0)
    k_safe = np.where(reached, k, 1)
    v_end = np.maximum(v[np.minimum(k_safe, len(v) - 1), np.arange(v.shape[1])], V_FLOOR)
    return np.where(reached, 10 * np.log10(np.maximum(v[0], V_FLOOR) / v_end) / k_safe, np.nan)


def tune_steps(init: str = "spectral", n_instances: int = 500, seed: int = TUNE_SEED):
    """Step size of each operator: fewest mean iterations on a tuning set (non-converged rollouts count K_MAX + 1)."""
    rng = np.random.default_rng(seed)
    x_true, A, b = make_instances(rng, n_instances)
    x0 = initial_points(init, A, b, rng)
    etas, table = {}, {}
    for kind in KINDS:
        scores = [float(iterations(rollout(kind, x0, x_true, A, b, {k: eta for k in KINDS})[0]).mean())
                  for eta in ETA_GRID[kind]]
        etas[kind] = float(ETA_GRID[kind][int(np.argmin(scores))])
        table[kind] = {"eta": etas[kind], "mean_iterations_tuning": float(np.min(scores))}
    return etas, table


# ------------------------------------------------------------------------------------------------
# Statistics over random instances
# ------------------------------------------------------------------------------------------------
def statistics(etas: dict, init: str = "spectral", n_instances: int = 2000, seed: int = TEST_SEED):
    """Rollouts from the chosen starting points on random instances. Returns the statistics, the instance whose
    iteration counts are closest to the medians, and the per-instance results (for shared_instance)."""
    rng = np.random.default_rng(seed)
    x_true, A, b = make_instances(rng, n_instances)
    x0 = initial_points(init, A, b, rng)
    v_all = {kind: rollout(kind, x0, x_true, A, b, etas)[0] for kind in KINDS}
    v_or, picks, xs = rollout("oracle", x0, x_true, A, b, etas)
    v_all["oracle"] = v_or
    v_all["random"] = rollout("random", x0, x_true, A, b, etas, rng=np.random.default_rng(seed + 1))[0]
    its = {k: iterations(v) for k, v in v_all.items()}
    ok = np.all([its[k] <= K_MAX for k in its], axis=0)  # every policy reaches the solution
    rate = {k: mean_contraction_db(v) for k, v in v_all.items()}  # along each policy's own rollout
    best_rate = np.argmax(np.where(ok, [rate[k] for k in KINDS], -np.inf), axis=0)  # fixed solver, per instance
    best_fixed = np.min([its[k] for k in KINDS], axis=0)
    used = picks >= 0

    # Every operator at the states visited by the oracle (rollouts where every policy converges)
    k_idx, i_idx = np.nonzero(used & ok[None])
    states = xs[k_idx, i_idx]
    Q, _ = quotients(states, x_true[i_idx], A[i_idx], b[i_idx], etas)
    gain = gain_db(Q)
    rho = np.zeros((len(KINDS) + 1, n_instances))  # worst one-step quotient of each operator / the oracle per rollout
    for j in range(len(KINDS)):
        np.maximum.at(rho[j], i_idx, Q[j])
    np.maximum.at(rho[-1], i_idx, Q.min(axis=0))
    rho_single, rho_oracle = rho[:-1].min(axis=0)[ok], rho[-1][ok]
    gain_best = gain_db(best_step_quotients(states, x_true[i_idx], A[i_idx], b[i_idx], etas))
    # Switches of the oracle, counted when the new operator gains more than SWITCH_TOL_DB over the previous one
    cols = np.arange(len(k_idx))
    cur, prev = picks[k_idx, i_idx], picks[np.maximum(k_idx - 1, 0), i_idx]
    switched = (k_idx > 0) & (prev != cur) & (gain[cur, cols] - gain[prev, cols] > SWITCH_TOL_DB)
    switches = np.zeros(n_instances)
    np.add.at(switches, i_idx, switched)
    ranked = np.sort(gain, axis=0)

    medians = {k: float(np.median(its[k][ok])) for k in (*KINDS, "oracle")}
    score = sum(np.abs(its[k] - medians[k]) / medians[k] for k in medians)
    typical = int(np.argmin(np.where(ok, score, np.inf)))
    stats = {
        "n_instances": n_instances, "start": INITS[init], "tolerance_V": TOL, "k_max": K_MAX,
        "V0_median": float(np.median(v_or[0])),
        "all_policies_converge_fraction": float(ok.mean()),
        "converge_fraction": {k: float((its[k] <= K_MAX).mean()) for k in its},
        "mean_iterations": {k: float(its[k][ok].mean()) for k in its},
        "median_iterations": {k: float(np.median(its[k][ok])) for k in its},
        "best_fixed_in_hindsight": {"mean_iterations": float(best_fixed[ok].mean()),
                                    "median_iterations": float(np.median(best_fixed[ok]))},
        "oracle_vs_best_fixed_in_hindsight": {"faster": float((its["oracle"] < best_fixed)[ok].mean()),
                                              "equal": float((its["oracle"] == best_fixed)[ok].mean()),
                                              "slower": float((its["oracle"] > best_fixed)[ok].mean()),
                                              "mean_ratio": float((its["oracle"] / best_fixed)[ok].mean())},
        "oracle_vs_each_fixed_faster_or_equal": {kind: float((its["oracle"] <= its[kind])[ok].mean()) for kind in KINDS},
        "mean_contraction_db_per_iteration": {k: float(rate[k][ok].mean()) for k in rate},
        "fixed_solver_with_largest_contraction": {
            "share_of_instances": {kind: float(np.mean(best_rate[ok] == j)) for j, kind in enumerate(KINDS)},
            "most_often": KINDS[int(np.argmax(np.bincount(best_rate[ok], minlength=len(KINDS))))],
            "largest_mean": max(KINDS, key=lambda kind: rate[kind][ok].mean())},
        "oracle_pick_share": {kind: float((picks[:, ok] == j).sum() / used[:, ok].sum())
                              for j, kind in enumerate(KINDS)},
        "oracle_switches": {"counted_when_gain_exceeds_db": SWITCH_TOL_DB,
                            "rollouts_with_at_least_one": float((switches[ok] > 0).mean()),
                            "mean_number": float(switches[ok].mean())},
        "at_oracle_states": {
            "n_states": int(len(k_idx)),
            "mean_one_step_gain_db": {"oracle": float(gain.max(axis=0).mean()),
                                      **{kind: float(gain[j].mean()) for j, kind in enumerate(KINDS)},
                                      "uniform_random": float(gain.mean())},
            "lead_of_best_over_runner_up_db": {"median": float(np.median(ranked[-1] - ranked[-2])),
                                               "fraction_above_switch_tolerance":
                                                   float(np.mean(ranked[-1] - ranked[-2] > SWITCH_TOL_DB))},
            "worst_step_quotient_per_rollout": {
                "oracle_max_k_min_d_Q_mean": float(rho_oracle.mean()),
                "best_single_min_d_max_k_Q_mean": float(rho_single.mean()),
                "strict_fraction": float(np.mean(rho_oracle < rho_single - 1e-9))},
            "best_step_check": {
                "comment": "every operator uses its best step size (60-point grid) at each state",
                "best_operator_share": {kind: float(np.mean(np.argmax(gain_best, axis=0) == j))
                                        for j, kind in enumerate(KINDS)},
                "median_one_step_gain_db": {"oracle": float(np.median(gain_best.max(axis=0))),
                                            **{kind: float(np.median(gain_best[j])) for j, kind in enumerate(KINDS)}}},
        },
    }
    instance = {"index": typical, "x_true": x_true[typical], "A": A[typical], "b": b[typical], "x0": x0[typical],
                "medians": medians, "init": init}
    per_instance = {"x_true": x_true, "A": A, "b": b, "x0": x0, "its": its, "ok": ok, "medians": medians}
    return stats, instance, per_instance


def shared_instance(results: dict) -> dict:
    """One instance for every starting point: among the test instances where every policy converges from all the
    starting points, the one whose iteration counts are closest to the medians of every case.
    results: {init: per-instance results of statistics()} (same instances, in the same order)."""
    ok = np.all([r["ok"] for r in results.values()], axis=0)
    score = sum(np.abs(r["its"][k] - r["medians"][k]) / r["medians"][k] for r in results.values() for k in r["medians"])
    i = int(np.argmin(np.where(ok, score, np.inf)))
    first = next(iter(results.values()))
    return {"index": i, "x_true": first["x_true"][i], "A": first["A"][i], "b": first["b"][i],
            "x0": {init: r["x0"][i] for init, r in results.items()},
            "medians": {init: r["medians"] for init, r in results.items()},
            "fraction_every_policy_converges_from_every_start": float(ok.mean())}


# ------------------------------------------------------------------------------------------------
# Region-level certificates: Proposition 1 on balls around the solution
# ------------------------------------------------------------------------------------------------
POLICIES = (*KINDS, "oracle")  # the fixed operators and the best operator at each state


def region_points(n_torus: int = REGION_GRID):
    """Relative phase errors covering the torus (grid) and the neighbourhood of the solution (rings), in order of
    distance to the solution: delta (P, 2), r (P,) and the step of the grid. The distance is the same for every
    instance: V = 2 n - 2 |1 + e^{i delta_2} + e^{i delta_3}|, and r <= |delta|."""
    axis = np.linspace(-np.pi, np.pi, n_torus)
    d2, d3 = np.meshgrid(axis, axis)
    lo, hi, ratio, n_theta = REGION_RINGS
    radii = np.geomspace(lo, hi, int(np.ceil(np.log(hi / lo) / np.log(ratio))) + 1)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rings = radii[:, None, None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)[None]
    delta = np.concatenate([np.stack([d2.ravel(), d3.ravel()], axis=-1), rings.reshape(-1, 2)])
    r = np.sqrt(np.maximum(2 * N_PIX - 2 * np.abs(1 + np.exp(1j * delta).sum(axis=1)), 0.0))
    order = np.argsort(r)
    order = order[r[order] > 1e-6]
    return delta[order], r[order], 2 * np.pi / (n_torus - 1)


def region_certificates(x_true, A, b, etas: dict, delta, r, step: float, block: int = REGION_BLOCK):
    """Suprema of the certificates over the balls B_r = {dist(x, x*) <= r}: rho_d(r) = sup_{B_r} q_d
    = 1 - 2 eta_d mu_d(r), with mu_d(r) the regularity constant of Proposition 1 on B_r (c_d = eta_d / 2), for each
    operator and for the best operator at each state, min_d q_d (the local oracle, last index).
    The first tabulated ball is the smallest one that contains a whole ring of points (every direction of the error).
    Returns the radii at which the suprema are tabulated (T,), the suprema (B, len(POLICIES), T), and the certified
    radii (2, B, len(POLICIES)): the distance of the nearest point where the certificate fails, reduced by the grid
    step (a failure between grid points can be that much closer), computed with q_d (index 0) and with the actual
    quotient Q_d (index 1); the largest distance of the landscape if the certificate never fails.
    An instance is evaluated up to the first point where no operator contracts: farther points change nothing."""
    phases = np.exp(1j * np.concatenate([np.zeros((len(delta), 1)), delta], axis=1))  # (P, n)
    first = int(np.searchsorted(r, REGION_RINGS[0] * (1 + 1e-9), side="right"))  # points of the smallest ball
    starts = np.concatenate([[0], np.arange(first, len(delta), block)])
    stops = np.append(starts[1:], len(delta))
    r_tab = r[stops - 1]
    sup = np.full((len(x_true), len(POLICIES), len(starts)), np.inf)
    running = np.zeros((len(x_true), len(POLICIES)))
    radius = np.full((2, len(x_true), len(POLICIES)), np.inf)
    active = np.arange(len(x_true))
    for t, (start, stop) in enumerate(zip(starts, stops)):
        if len(active) == 0:
            break
        sl = slice(start, stop)
        xt = x_true[active, None, :]
        Q, q = quotients(xt * phases[None, sl], xt, A[active, None], b[active, None], etas)  # (K, active, block)
        for a, vals in enumerate((q, Q)):
            vals = np.concatenate([vals, vals.min(axis=0, keepdims=True)])  # + the local oracle
            radius[a, active] = np.minimum(radius[a, active], np.where(vals >= 1, r[sl], np.inf).min(axis=2).T)
            if a == 0:
                running[active] = np.maximum(running[active], vals.max(axis=2).T)
        sup[active, :, t] = running[active]
        active = active[np.isinf(radius[1, active, -1])]
    return r_tab, sup, np.where(np.isfinite(radius), np.maximum(radius - step, 0.0), r[-1])


def envelope_iterations(r_tab, sup, v0, margin: float, k_max: int = LONG_K_MAX):
    """Iterations after which the certified envelope v_{k+1} = rho(sqrt(v_k)) v_k, v_0 = V(x_0), reaches TOL. It bounds
    the iterations of every rollout that starts in the certified ball: V_k <= v_k by induction, because rho is
    nondecreasing. rho is read at the first tabulated radius above sqrt(v_k) + margin (the grid step: the suprema
    are taken over grid points); inf where it is not below 1. sup: (B, T), v0: (B,)."""
    v = np.asarray(v0, dtype=float).copy()
    its = np.full(len(v), np.inf)
    rows = np.arange(len(v))
    for k in range(k_max + 1):
        its[(v <= TOL) & np.isinf(its)] = k
        if not (np.isinf(its) & np.isfinite(v)).any():
            break
        idx = np.minimum(np.searchsorted(r_tab, np.sqrt(np.minimum(v, r_tab[-1] ** 2)) + margin, side="left"),
                         len(r_tab) - 1)
        rho = sup[rows, idx]
        v = np.where(np.isfinite(v) & (rho < 1), v * np.minimum(rho, 1.0), np.inf)
    return its


def _stat(fn, values):
    values = np.asarray(values, dtype=float)
    return float(fn(values)) if values.size else None


def region_summary(r_tab, sup, radius) -> dict:
    """Certified radii and worst-case certified gains over the random instances (independent of the starting point)."""
    cert, actual = radius
    single = cert[:, :-1].max(axis=1)  # best single operator of each instance
    out = {
        "grid_step_rad": float(2 * np.pi / (REGION_GRID - 1)),
        "certified_radius": {name: {"median": float(np.median(cert[:, j])),
                                    "q25": float(np.percentile(cert[:, j], 25)),
                                    "q75": float(np.percentile(cert[:, j], 75)),
                                    "median_with_actual_quotient": float(np.median(actual[:, j])),
                                    "median_abs_difference_with_actual_quotient":
                                        float(np.median(np.abs(actual[:, j] - cert[:, j])))}
                             for j, name in enumerate(POLICIES)},
        "best_single_operator_radius": {
            "median": float(np.median(single)),
            "operator_with_largest_radius_share": {kind: float(np.mean(np.argmax(cert[:, :-1], axis=1) == j))
                                                   for j, kind in enumerate(KINDS)}},
        "oracle_radius_vs_best_single": {"larger_by_more_than_2_percent": float(np.mean(cert[:, -1] > 1.02 * single)),
                                         "median_ratio": float(np.median(cert[:, -1] / np.maximum(single, 1e-9)))},
        "worst_case_certified_gain_db": {},
    }
    for label, radius_eval in (("smallest_ball", r_tab[0]), ("0.25", 0.25), ("0.5", 0.5), ("0.75", 0.75), ("1.0", 1.0)):
        idx = min(int(np.searchsorted(r_tab, radius_eval, side="left")), len(r_tab) - 1)
        gain = gain_db(np.minimum(sup[:, :, idx], 1.0))  # 0 dB where the ball is not certified
        ok = sup[:, -1, idx] < 1  # instances where the oracle is certified on the ball
        lead = gain[:, -1] - gain[:, :-1].max(axis=1)
        out["worst_case_certified_gain_db"][label] = {
            "radius": float(r_tab[idx]),
            "ball_certified_share": {name: float(np.mean(sup[:, j, idx] < 1)) for j, name in enumerate(POLICIES)},
            "median_where_oracle_certified": {name: _stat(np.median, gain[ok, j]) for j, name in enumerate(POLICIES)},
            "oracle_minus_best_single": {"mean": _stat(np.mean, lead[ok]), "median": _stat(np.median, lead[ok]),
                                         "share_above_0.1_db": _stat(np.mean, lead[ok] > 0.1),
                                         "mean_where_above_0.1_db": _stat(np.mean, lead[ok & (lead > 0.1)])},
        }
    return out


def region_starts(r_tab, sup, radius, step: float, per_instance: dict, etas: dict) -> dict:
    """Starting points against the certified balls: how many start inside, whether those contract and converge, and
    the certified bound on their iterations against the iterations they need (rollouts of up to LONG_K_MAX)."""
    x_true, A, b, x0, its = (per_instance[k] for k in ("x_true", "A", "b", "x0", "its"))
    v0 = lyapunov(x0, x_true)
    r0 = np.sqrt(v0)
    out = {"start_radius": {"median": float(np.median(r0)), "q25": float(np.percentile(r0, 25)),
                            "q75": float(np.percentile(r0, 75))}}
    for j, name in enumerate(POLICIES):
        inside = r0 < radius[0][:, j]
        conv = its[name] <= K_MAX
        v_long = rollout(name, x0[inside], x_true[inside], A[inside], b[inside], etas, k_max=LONG_K_MAX)[0]
        worst = np.where(v_long[:-1] > TOL, v_long[1:] / np.maximum(v_long[:-1], 1e-300), 0.0).max(axis=0)
        hit = v_long <= TOL
        slow = ~hit.any(axis=0)  # contracting, but not at the solution after LONG_K_MAX iterations
        needed = np.where(slow, np.inf, hit.argmax(axis=0))
        bound = envelope_iterations(r_tab, sup[inside, j], v0[inside], step)
        finite = np.isfinite(bound)
        out[name] = {
            "starts_inside_certified_ball": float(inside.mean()),
            f"reaches_solution_within_{K_MAX}": float(conv.mean()),
            "of_the_starts_inside": {"contract_at_every_iteration": _stat(np.mean, worst < 1),
                                     "largest_one_step_quotient": _stat(np.max, worst),
                                     f"reach_within_{K_MAX}": _stat(np.mean, conv[inside]),
                                     f"reach_within_{LONG_K_MAX}": _stat(np.mean, ~slow),
                                     "certified_factor_near_solution_of_the_others":
                                         [round(float(v), 4) for v in np.sort(sup[inside][slow, j, 0])],
                                     "have_a_certified_bound": _stat(np.mean, finite)},
            "share_of_converging_rollouts_that_start_inside": _stat(np.mean, inside[conv]),
            "iterations_of_the_starts_inside": {
                "n": int(inside.sum()), "bound_holds_share": _stat(np.mean, needed <= bound),
                "rollouts_exceeding_their_bound": int((needed > bound).sum()),
                "needed_median": _stat(np.median, needed[finite]),
                "certified_bound_median": _stat(np.median, bound[finite]),
                "median_excess_of_bound": _stat(np.median, (bound - needed)[finite]),
                "median_ratio_bound_to_needed": _stat(np.median, (bound / np.maximum(needed, 1))[finite])},
        }
    return out


def displayed_region(insts: dict, etas: dict) -> dict:
    """Region-level certificates of the displayed instance on a finer grid, and the certified bound on the iterations
    from each of its starting points."""
    first = next(iter(insts.values()))
    x_true, A, b = first["x_true"], first["A"], first["b"]
    delta, r, step = region_points(REGION_GRID_SHOWN)
    r_tab, sup, radius = region_certificates(x_true[None], A[None], b[None], etas, delta, r, step)
    starts = {}
    for init, inst in insts.items():
        v0 = np.atleast_1d(lyapunov(inst["x0"], x_true))
        bound = {name: float(envelope_iterations(r_tab, sup[:, j], v0, step)[0]) for j, name in enumerate(POLICIES)}
        starts[init] = {"radius": float(np.sqrt(v0[0])),
                        "inside": {name: bool(np.sqrt(v0[0]) < radius[0, 0, j]) for j, name in enumerate(POLICIES)},
                        "certified_bound": {name: int(v) if np.isfinite(v) else None for name, v in bound.items()},
                        "iterations": {name: inst["runs"][name]["iterations"] for name in POLICIES}}
    keep = np.isfinite(sup[0]).all(axis=0)
    return {"r": r_tab[keep], "sup": sup[0][:, keep], "starts": starts,
            "radius": {name: float(radius[0, 0, j]) for j, name in enumerate(POLICIES)},
            "radius_actual": {name: float(radius[1, 0, j]) for j, name in enumerate(POLICIES)}}


def region_numbers(shown: dict) -> dict:
    gain = gain_db(np.minimum(shown["sup"], 1.0))
    out = {"certified_radius": shown["radius"], "certified_radius_with_actual_quotient": shown["radius_actual"],
           "starting_points": shown["starts"], "worst_case_certified_gain_db": {}}
    for radius_eval in (float(shown["r"][0]), 0.25, 0.5, 0.75, 0.9, 1.0, 1.05, 1.1):
        idx = min(int(np.searchsorted(shown["r"], radius_eval, side="left")), len(shown["r"]) - 1)
        out["worst_case_certified_gain_db"][f"{shown['r'][idx]:.3f}"] = {
            **{name: round(float(gain[j, idx]), 2) for j, name in enumerate(POLICIES)},
            "oracle_minus_best_single": round(float(gain[-1, idx] - gain[:-1, idx].max()), 2)}
    return out


# ------------------------------------------------------------------------------------------------
# Displayed instance
# ------------------------------------------------------------------------------------------------
def displayed_instance(instance: dict, etas: dict, n_grid: int = 241, zoom: float = 0.05) -> dict:
    """Maps of the best operator (whole torus, window around the start, zoom on the solution) and rollouts from the
    instance's starting point."""
    x_true, A, b = instance["x_true"], instance["A"], instance["b"]
    out = dict(instance)
    start = phase_coords(instance["x0"], x_true)
    basin = float(np.clip(np.ceil(1.35 * np.abs(start).max() * 20) / 20, 0.3, np.pi))  # whole torus for far starts
    for name, half in (("full", np.pi), ("basin", basin), ("zoom", zoom)):
        axis = np.linspace(-half, half, n_grid)
        d2, d3 = np.meshgrid(axis, axis)
        x = from_coords(np.stack([d2, d3], axis=-1), x_true)
        Q, q = quotients(x, x_true, A, b, etas)
        best = np.argmin(Q, axis=0).astype(float)
        best[Q.min(axis=0) >= 1] = np.nan
        out[name] = {"axis": axis, "loss": amplitude_loss(x, A, b), "Q": Q, "q": q, "best": best}
    x0, xt, Ab, bb = instance["x0"][None], x_true[None], A[None], b[None]
    runs = {}
    for policy in (*KINDS, "oracle"):
        v, picks, xs = rollout(policy, x0, xt, Ab, bb, etas)
        runs[policy] = {"V": v[:, 0], "picks": picks[:, 0], "path": phase_coords(xs[:, 0], x_true),
                        "iterations": int(iterations(v)[0]), "x": xs[:, 0],
                        "contraction_db": float(mean_contraction_db(v)[0])}

    def rep(arr):
        return np.repeat(arr, 500, axis=0)

    v_rand = rollout("random", rep(x0), rep(xt), rep(Ab), rep(bb), etas, rng=np.random.default_rng(TEST_SEED + 2))[0]
    v_pad = np.maximum(np.vstack([v_rand, np.repeat(v_rand[-1:], K_MAX + 1 - len(v_rand), axis=0)]), 1e-300)
    runs["random"] = {"V_geomean": np.exp(np.log(v_pad).mean(axis=1)), "iterations_mean": float(iterations(v_rand).mean())}
    k_or = runs["oracle"]["iterations"]
    Q, q = quotients(runs["oracle"]["x"][:k_or], x_true, A, b, etas)  # every operator at the oracle's states
    runs["oracle"].update(Q=Q, q=q)
    out["runs"] = runs
    out["best_fixed"] = max(KINDS, key=lambda kind: np.nan_to_num(runs[kind]["contraction_db"], nan=-np.inf))
    return out


def instance_numbers(inst: dict) -> dict:
    runs = inst["runs"]
    Q, q = runs["oracle"]["Q"], runs["oracle"]["q"]
    picks = runs["oracle"]["picks"][: Q.shape[1]]
    gain = gain_db(Q)
    full = inst["full"]
    contracting = np.isfinite(full["best"])
    return {
        "test_instance_index": inst["index"], "median_iterations_of_the_test_set": inst["medians"],
        "start": INITS[inst["init"]], "start_delta_rad": [float(c) for c in runs["oracle"]["path"][0]],
        "V0": float(runs["oracle"]["V"][0]),
        "iterations": {k: runs[k]["iterations"] for k in (*KINDS, "oracle")},
        "mean_contraction_db_per_iteration": {k: runs[k]["contraction_db"] for k in (*KINDS, "oracle")},
        "mean_contraction_quotient": {k: float(10 ** (-runs[k]["contraction_db"] / 10)) for k in (*KINDS, "oracle")},
        "fixed_solver_with_largest_contraction": inst["best_fixed"],
        "random_switching_mean_iterations": runs["random"]["iterations_mean"],
        "oracle_picks": " ".join(KINDS[p] for p in picks),
        "oracle_pick_counts": {kind: int((picks == j).sum()) for j, kind in enumerate(KINDS)},
        "oracle_switches": int(((picks[1:] != picks[:-1])
                                & (gain[picks[1:], np.arange(1, len(picks))]
                                   - gain[picks[:-1], np.arange(1, len(picks))] > SWITCH_TOL_DB)).sum()),
        "worst_step_quotient": {"oracle_max_k_min_d_Q": float(Q.min(axis=0).max()),
                                "single_max_k_Q": {kind: float(Q[j].max()) for j, kind in enumerate(KINDS)}},
        "mean_one_step_gain_db_at_oracle_states": {"oracle": float(gain.max(axis=0).mean()),
                                                   **{kind: float(gain[j].mean()) for j, kind in enumerate(KINDS)},
                                                   "uniform_random": float(gain.mean())},
        "certified_gain_db_range": [float(gain_db(q).min()), float(gain_db(q).max())],
        "certified_gain_db_per_iteration": {kind: [round(float(g), 2) for g in gain_db(q)[j]]
                                            for j, kind in enumerate(KINDS)},
        "actual_gain_db_per_iteration": {kind: [round(float(g), 2) for g in gain[j]] for j, kind in enumerate(KINDS)},
        "operator_with_best_certificate": " ".join(KINDS[j] for j in np.argmin(q, axis=0)),
        "changes_of_the_operator_with_best_certificate": int((np.diff(np.argmin(q, axis=0)) != 0).sum()),
        "certificate_gap_max_db": float((gain_db(Q) - gain_db(q)).max()),
        "torus_fraction_some_operator_contracts": float(contracting.mean()),
        "torus_fraction_each_contracts": {kind: float((full["Q"][j] < 1).mean()) for j, kind in enumerate(KINDS)},
        "torus_best_operator_share": {kind: float((full["best"] == j).sum() / contracting.sum())
                                      for j, kind in enumerate(KINDS)},
        "basin_half_width_rad": float(inst["basin"]["axis"][-1]),
        "basin_best_operator_share": {kind: float(np.mean(inst["basin"]["best"] == j)) for j, kind in enumerate(KINDS)},
        "zoom_half_width_rad": float(inst["zoom"]["axis"][-1]),
        "zoom_best_operator_share": {kind: float(np.mean(inst["zoom"]["best"] == j)) for j, kind in enumerate(KINDS)},
    }


# ------------------------------------------------------------------------------------------------
# Figure (drawn at the printed size of a two-column figure: 7.16 in wide, 7 pt text)
# ------------------------------------------------------------------------------------------------
COLORS = {"WF": "#2a78d6", "TWF": "#eda100", "AF": "#e87ba4", "RAF": "#008300"}  # pairwise-distinguishable set
NONE_COLOR, INK, INK2, GRID = "#d8d6cf", "#0b0b0b", "#52514e", "#e4e3df"


def setup_matplotlib():
    """Matplotlib with LaTeX text (Computer Modern); without a LaTeX installation, Matplotlib's own Computer Modern."""
    import shutil

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
          "legend.fontsize": 8, "font.family": "serif", "pdf.fonttype": 42, "svg.fonttype": "none"}
    if shutil.which("latex"):
        rc |= {"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}"}
    else:
        rc |= {"font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}
    plt.rcParams.update(rc)
    return plt


def best_operator_colors(best, loss, axis):
    """RGB image of the best-operator map, shaded by the relief of the loss (for the 3-D surface)."""
    from matplotlib.colors import LightSource, to_rgb

    rgb = np.empty(loss.shape + (3,))
    for j, kind in enumerate(KINDS):
        rgb[best == j] = to_rgb(COLORS[kind])
    rgb[~np.isfinite(best)] = to_rgb(NONE_COLOR)
    shade = LightSource(azdeg=315, altdeg=55).hillshade(loss, vert_exag=6.0, dx=axis[1] - axis[0], dy=axis[1] - axis[0])
    return np.clip(rgb * (0.62 + 0.5 * shade[..., None]), 0, 1)


def break_at_wraps(path):
    """Insert NaN rows where a step crosses the periodic boundary, so that the path is not drawn across the plot."""
    wraps = np.any(np.abs(np.diff(path, axis=0)) > np.pi, axis=1)
    return np.insert(path.astype(float), np.flatnonzero(wraps) + 1, np.nan, axis=0)


def figure_inits(insts: dict, etas: dict, paths: list[Path]) -> None:
    """Paper figure: columns = starting points; (a) landscape colored by the best contracting operator, with the
    oracle rollout and the window of (b); (b) that window from above, with a zoom on the solution; (c) certified
    one-step gain of every operator at the states of the oracle rollout."""
    plt = setup_matplotlib()
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([COLORS[k] for k in KINDS])
    cmap.set_bad(NONE_COLOR)
    pi_ticks = dict(ticks=[-np.pi, 0, np.pi], labels=[r"$-\pi$", "0", r"$\pi$"])
    width, rows_ab, row_c = 7.16, 5.35, 1.58  # inches; rows (a) and (b) are laid out as fractions of rows_ab
    height = rows_ab + row_c
    c_bottom, c_height = 0.36, 0.98  # panel (c), inches from the bottom of the figure

    def fy(y):  # vertical position, given as a fraction of rows (a) and (b)
        return (y * rows_ab + row_c) / height

    certified = {init: gain_db(inst["runs"]["oracle"]["q"]) for init, inst in insts.items()}
    actual = {init: gain_db(inst["runs"]["oracle"]["Q"]) for init, inst in insts.items()}
    loose = {init: actual[init] - certified[init] > CERTIFICATE_GAP_SHOWN_DB for init in insts}
    c_lo = min(0.0, *(g.min() for g in certified.values()))
    c_hi = CERTIFICATE_AXIS_HEADROOM * max(g.max() for g in certified.values())  # the axis is set by the certificates
    c_pad = 0.07 * (c_hi - c_lo)
    k_all = max(inst["runs"]["oracle"]["iterations"] for inst in insts.values())

    fig = plt.figure(figsize=(width, height), facecolor="white")
    for col, (init, inst) in enumerate(insts.items()):
        runs, full, window, zoom = inst["runs"], inst["full"], inst["basin"], inst["zoom"]
        k_or = runs["oracle"]["iterations"]
        path = break_at_wraps(runs["oracle"]["path"][: k_or + 1])
        start = runs["oracle"]["path"][0]
        hb, hz = window["axis"][-1], zoom["axis"][-1]
        whole = hb >= np.pi - 1e-9
        fig.text(0.185 + col * 0.325, fy(0.925), INITS[init].capitalize(), ha="center", fontsize=9.5, color=INK)

        # (a) landscape in 3-D
        ax = fig.add_axes([0.0 + col * 0.325, fy(0.488), 0.335, 0.44 * rows_ab / height], projection="3d",
                          computed_zorder=False)
        ax.patch.set_visible(False)  # neighbouring panels overlap slightly
        axis = full["axis"]
        X, Y = np.meshgrid(axis, axis)
        Z = full["loss"]
        ax.plot_surface(X, Y, Z, facecolors=best_operator_colors(full["best"], Z, axis), rstride=2, cstride=2,
                        linewidth=0, antialiased=False, shade=False, zorder=1, rasterized=True)
        lift = 0.015 * Z.max()
        if not whole:
            t = np.linspace(-hb, hb, 60)
            square = np.concatenate([np.stack([t, np.full_like(t, -hb)], 1), np.stack([np.full_like(t, hb), t], 1),
                                     np.stack([t[::-1], np.full_like(t, hb)], 1),
                                     np.stack([np.full_like(t, -hb), t[::-1]], 1)])
            z_square = amplitude_loss(from_coords(square, inst["x_true"]), inst["A"], inst["b"]) + lift
            ax.plot(square[:, 0], square[:, 1], z_square, color="white", linewidth=1.8, zorder=4)
            ax.plot(square[:, 0], square[:, 1], z_square, color=INK, linewidth=0.8, zorder=5)
        z_path = np.full(len(path), np.nan)
        z_path[np.isfinite(path[:, 0])] = amplitude_loss(runs["oracle"]["x"][: k_or + 1], inst["A"], inst["b"]) + lift
        ax.plot(path[:, 0], path[:, 1], z_path, color="white", linewidth=2.2, zorder=6)
        ax.plot(path[:, 0], path[:, 1], z_path, color=INK, linewidth=1.0, zorder=7)
        ax.scatter(start[0], start[1], z_path[0], s=20, color="white", edgecolor=INK, linewidth=0.9, zorder=8,
                   depthshade=False)
        ax.scatter(0, 0, lift, s=45, marker="*", color=INK, edgecolor="white", linewidth=0.5, zorder=9, depthshade=False)
        ax.view_init(elev=50, azim=-62)
        ax.set_box_aspect((1, 1, 0.42), zoom=0.98)
        ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "", r"$\pi$"])  # the axis label takes the place of the 0
        ax.set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "", r"$\pi$"])
        ax.set_zticks([0, np.floor(float(Z.max()) * 10) / 10])
        ax.tick_params(pad=-4, colors=INK2)
        ax.set_xlabel(r"$\delta_2$", labelpad=-13, color=INK2)
        ax.set_ylabel(r"$\delta_3$", labelpad=-13, color=INK2)
        ax.text2D(0.90, 0.74, r"$f_{\mathrm{amp}}$", transform=ax.transAxes, color=INK2, ha="center")
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.set_pane_color((1, 1, 1, 0))
            pane._axinfo["grid"].update(color=GRID, linewidth=0.5)

        # (b) the window from above, with the oracle rollout and a zoom on the solution
        w = 0.25
        ax = fig.add_axes([0.075 + col * 0.325, fy(0.07), w, w * width / height])
        ax.imshow(window["best"], origin="lower", extent=(-hb, hb, -hb, hb), cmap=cmap, vmin=-0.5,
                  vmax=len(KINDS) - 0.5, interpolation="nearest")
        ax.contour(window["axis"], window["axis"], window["loss"], levels=7, colors="white", linewidths=0.4, alpha=0.75)
        ax.plot(path[:, 0], path[:, 1], color="white", linewidth=2.3)
        ax.plot(path[:, 0], path[:, 1], color=INK, linewidth=1.0, marker="o", markersize=2.4)
        ax.scatter(*start, s=26, color="white", edgecolor=INK, linewidth=0.9, zorder=5)
        ax.scatter(0, 0, s=60, marker="*", color=INK, edgecolor="white", linewidth=0.5, zorder=6)
        ax.set_xlim(-hb, hb)
        ax.set_ylim(-hb, hb)
        if whole:
            ax.set_xticks(**pi_ticks)
            ax.set_yticks(**pi_ticks)
        else:
            ax.set_xticks([-hb, 0, hb], [f"${-hb:g}$", "0", f"${hb:g}$"])
            ax.set_yticks([-hb, 0, hb], [f"${-hb:g}$", "0", f"${hb:g}$"])
        ax.set_xlabel(r"$\delta_2$ (rad)", color=INK2, labelpad=0)
        ax.set_ylabel(r"$\delta_3$ (rad)", color=INK2, labelpad=-8 if not whole else -4)
        ax.tick_params(colors=INK2, length=2)
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(0.8)
        order = sorted(KINDS, key=lambda k: -runs[k]["contraction_db"])
        best = inst["best_fixed"]
        ax.set_title(f"largest contraction: {best} ({runs[best]['contraction_db']:.1f} dB/it.)\n"
                     f"iterations: oracle {k_or},\n" + ", ".join(f"{k} {runs[k]['iterations']}" for k in order),
                     color=INK, fontsize=7.5, pad=3, linespacing=1.15)
        corner = [0.04 if start[0] > 0 else 0.59, 0.04 if start[1] > 0 else 0.59]  # away from the start
        ins = ax.inset_axes([corner[0], corner[1], 0.37, 0.37])
        ins.imshow(zoom["best"], origin="lower", extent=(-hz, hz, -hz, hz), cmap=cmap, vmin=-0.5, vmax=len(KINDS) - 0.5,
                   interpolation="nearest")
        ins.plot(path[:, 0], path[:, 1], color="white", linewidth=1.9)
        ins.plot(path[:, 0], path[:, 1], color=INK, linewidth=0.8, marker="o", markersize=2.2)
        ins.scatter(0, 0, s=38, marker="*", color=INK, edgecolor="white", linewidth=0.5, zorder=6)
        ins.set_xlim(-hz, hz)
        ins.set_ylim(-hz, hz)
        ins.set_xticks([])
        ins.set_yticks([])
        for spine in ins.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(0.7)
        ins.text(0.5, 1.04 if corner[1] < 0.5 else -0.05, rf"$\pm{hz:g}$ rad", transform=ins.transAxes, ha="center",
                 va="bottom" if corner[1] < 0.5 else "top", fontsize=6.5, color=INK,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))

        # (c) certified one-step gain of every operator at the oracle's states; the actual gain (hollow marker) is
        # drawn where it exceeds the certificate visibly; the strip at the top is the operator chosen by the oracle
        ax = fig.add_axes([0.075 + col * 0.325, c_bottom / height, w, c_height / height])
        its = np.arange(k_or)
        shown = np.minimum(actual[init], c_hi)  # actual gains beyond the axis are drawn at its end, with their value
        for j in np.argsort(-actual[init][:, 0]):  # longest connector first
            gap = loose[init][j]
            ax.vlines(its[gap], certified[init][j][gap], shown[j][gap], color=COLORS[KINDS[j]], linewidth=0.8,
                      linestyle=(0, (1, 1)))
        for j, kind in enumerate(KINDS):
            ax.plot(its, certified[init][j], color=COLORS[kind], linewidth=1.2, marker="o", markersize=2.4)
            inside, beyond = loose[init][j] & (actual[init][j] <= c_hi), actual[init][j] > c_hi
            ax.scatter(its[inside], shown[j][inside], s=13, facecolor="white", edgecolor=COLORS[kind], linewidth=1.0,
                       zorder=4)
            ax.scatter(its[beyond], shown[j][beyond], s=16, marker="^", facecolor="white", edgecolor=COLORS[kind],
                       linewidth=1.0, zorder=4, clip_on=False)
        for k in its[(actual[init] > c_hi).any(axis=0)]:
            values = sorted(actual[init][actual[init][:, k] > c_hi, k], reverse=True)
            ax.annotate(", ".join(f"{v:.1f}" for v in values), (k, c_hi), xytext=(4.5, -0.5), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK2)
        strip = c_hi + 1.2 * c_pad
        for k, pick in enumerate(runs["oracle"]["picks"][:k_or]):
            ax.add_patch(plt.Rectangle((k - 0.5, strip), 1.0, 1.4 * c_pad, facecolor=COLORS[KINDS[pick]],
                                       edgecolor="white", linewidth=0.6))
        if c_lo < 0:
            ax.axhline(0, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.set_xlim(-0.7, k_all - 0.3)
        ax.set_ylim(c_lo - (c_pad if c_lo < 0 else 0), strip + 1.4 * c_pad)
        ax.set_xticks(np.arange(0, k_all, 2))
        ax.set_xlabel(r"iteration $k$", color=INK2, labelpad=1)
        if col == 0:
            ax.set_ylabel("certified gain (dB)", color=INK2, labelpad=2)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.text(0.008, fy(0.895), "(a)", fontsize=10, color=INK)
    fig.text(0.008, fy(0.435), "(b)", fontsize=10, color=INK)
    c_top = (c_bottom + c_height) / height
    fig.text(0.008, c_top + 0.085 / height, "(c)", fontsize=10, color=INK)
    from matplotlib.legend_handler import HandlerTuple

    fig.legend(
        [plt.Line2D([], [], color=INK2, linewidth=1.2, marker="o", markersize=2.4),
         plt.Line2D([], [], color=INK2, linestyle="none", marker="o", markersize=3.8, markerfacecolor="white"),
         tuple(plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in KINDS)],
        [r"certified gain $10\log_{10}(1/q_d)$", r"actual gain $10\log_{10}(1/Q_d)$, where larger",
         "oracle's choice (top strip)"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower center", ncol=3, frameon=False,
        handlelength=1.6, columnspacing=1.8, handletextpad=0.5, fontsize=7.5, borderaxespad=0,
        bbox_to_anchor=(0.52, c_top + 0.05 / height))

    full = next(iter(insts.values()))["full"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in KINDS]
    names = [f"{k} ($\\eta={etas[k]:.2g}$)" for k in KINDS]
    if np.mean(~np.isfinite(full["best"])) > 1e-3:  # gray regions large enough to be seen
        handles.append(plt.Rectangle((0, 0), 1, 1, color=NONE_COLOR))
        names.append("none contracts")
    handles += [plt.Line2D([], [], color=INK, linewidth=1.0, marker="o", markersize=2.4),
                plt.Line2D([], [], color=INK, linestyle="none", marker="o", markersize=4.5, markerfacecolor="white"),
                plt.Line2D([], [], color=INK, linestyle="none", marker="*", markersize=7)]
    names += ["oracle rollout", "start", r"solution $\mathbf{x}^\star$"]
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, handlelength=1.3, columnspacing=1.2,
               handletextpad=0.45, bbox_to_anchor=(0.5, fy(1.005)))
    for p in paths:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)


def figure(inst: dict, etas: dict, paths: list[Path]) -> None:
    plt = setup_matplotlib()
    import matplotlib.ticker
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([COLORS[k] for k in KINDS])
    cmap.set_bad(NONE_COLOR)
    runs, full, basin, zoom = inst["runs"], inst["full"], inst["basin"], inst["zoom"]
    k_or = runs["oracle"]["iterations"]
    path = runs["oracle"]["path"][: k_or + 1]
    picks = runs["oracle"]["picks"][:k_or]
    hb, hz = basin["axis"][-1], zoom["axis"][-1]
    pi_ticks = dict(ticks=[-np.pi, 0, np.pi], labels=[r"$-\pi$", "0", r"$\pi$"])

    whole = hb >= np.pi - 1e-9  # panel (b) shows the whole torus (far start)
    broken = break_at_wraps(path)

    def draw_path(ax, lw=1.1, ms=2.6, **kw):
        ax.plot(broken[:, 0], broken[:, 1], color="white", linewidth=lw + 1.3, **kw)
        ax.plot(broken[:, 0], broken[:, 1], color=INK, linewidth=lw, marker="o", markersize=ms, **kw)

    fig = plt.figure(figsize=(7.16, 5.7), facecolor="white")

    # (a) the whole landscape in 3-D, colored by the best contracting operator
    ax = fig.add_axes([-0.035, 0.435, 0.56, 0.52], projection="3d", computed_zorder=False)
    axis = full["axis"]
    X, Y = np.meshgrid(axis, axis)
    Z = full["loss"]
    ax.plot_surface(X, Y, Z, facecolors=best_operator_colors(full["best"], Z, axis), rstride=2, cstride=2,
                    linewidth=0, antialiased=False, shade=False, zorder=1, rasterized=True)
    lift = 0.015 * Z.max()
    t = np.linspace(-hb, hb, 60)
    square = np.concatenate([np.stack([t, np.full_like(t, -hb)], 1), np.stack([np.full_like(t, hb), t], 1),
                             np.stack([t[::-1], np.full_like(t, hb)], 1), np.stack([np.full_like(t, -hb), t[::-1]], 1)])
    z_square = amplitude_loss(from_coords(square, inst["x_true"]), inst["A"], inst["b"]) + lift
    if not whole:
        ax.plot(square[:, 0], square[:, 1], z_square, color="white", linewidth=2.0, zorder=4)
        ax.plot(square[:, 0], square[:, 1], z_square, color=INK, linewidth=0.9, zorder=5)
    ax.scatter(0, 0, lift, s=55, marker="*", color=INK, edgecolor="white", linewidth=0.5, zorder=8, depthshade=False)
    ax.view_init(elev=50, azim=-62)
    ax.set_box_aspect((1, 1, 0.42))
    ax.set_xticks(**pi_ticks)
    ax.set_yticks(**pi_ticks)
    z_top = np.floor(float(Z.max()) * 10) / 10
    ax.set_zticks([0, z_top])
    ax.tick_params(pad=-3, colors=INK2)
    ax.set_xlabel(r"$\delta_2$ (rad)", labelpad=-9, color=INK2)
    ax.set_ylabel(r"$\delta_3$ (rad)", labelpad=-9, color=INK2)
    ax.text2D(0.93, 0.70, r"$f_{\mathrm{amp}}$", transform=ax.transAxes, color=INK2, ha="center")
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
        pane._axinfo["grid"].update(color=GRID, linewidth=0.5)
    fig.text(0.255, 0.925, "(a) Landscape, colored by the best contracting operator", ha="center", fontsize=8,
             color=INK)

    # (b) zoom on the basin: best operator and the oracle rollout
    ax = fig.add_axes([0.605, 0.495, 0.335, 0.335 * 7.16 / 5.7])
    ax.imshow(basin["best"], origin="lower", extent=(-hb, hb, -hb, hb), cmap=cmap, vmin=-0.5, vmax=len(KINDS) - 0.5,
              interpolation="nearest")
    ax.contour(basin["axis"], basin["axis"], basin["loss"], levels=7, colors="white", linewidths=0.4, alpha=0.75)
    draw_path(ax)
    ax.scatter(*path[0], s=30, color="white", edgecolor=INK, linewidth=1.0, zorder=5)
    ax.scatter(0, 0, s=70, marker="*", color=INK, edgecolor="white", linewidth=0.6, zorder=6)
    side = -1 if path[0, 0] > 0 else 1
    ax.annotate(INITS[inst["init"]].replace(" ", "\n"), path[0], xytext=(7 * side, 0), textcoords="offset points",
                ha="left" if side > 0 else "right", va="center", color=INK, fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.8))
    ax.set_xlim(-hb, hb)
    ax.set_ylim(-hb, hb)
    if whole:
        ax.set_xticks(**pi_ticks)
        ax.set_yticks(**pi_ticks)
    else:
        ax.set_xticks([-hb, 0, hb])
        ax.set_yticks([-hb, 0, hb])
    ax.set_xlabel(r"relative phase error $\delta_2$ (rad)", color=INK2, labelpad=1)
    ax.set_ylabel(r"$\delta_3$ (rad)", color=INK2, labelpad=-6)
    ax.tick_params(colors=INK2, length=2)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.9)
    region = "Top view" if whole else "Basin (square in a)" if inst["init"] == "spectral" else "Zoom (square in a)"
    ax.set_title(f"(b) {region}: best operator, oracle rollout", color=INK)
    corner = [0.04 if path[0, 0] > 0 else 0.59, 0.04 if path[0, 1] > 0 else 0.59]  # away from the start
    ins = ax.inset_axes([corner[0], corner[1], 0.37, 0.37])
    ins.imshow(zoom["best"], origin="lower", extent=(-hz, hz, -hz, hz), cmap=cmap, vmin=-0.5, vmax=len(KINDS) - 0.5,
               interpolation="nearest")
    draw_path(ins, lw=0.9, ms=2.4)
    ins.scatter(0, 0, s=45, marker="*", color=INK, edgecolor="white", linewidth=0.5, zorder=6)
    ins.set_xlim(-hz, hz)
    ins.set_ylim(-hz, hz)
    ins.set_xticks([])
    ins.set_yticks([])
    for spine in ins.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    ins.text(0.5, 1.04, rf"zoom: $\pm{hz:g}$ rad", transform=ins.transAxes, ha="center", va="bottom", fontsize=6.5,
             color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

    # (c) certified one-step gain of every operator at the oracle's states; the actual gain (hollow marker) is shown
    # where it exceeds the certificate visibly, and the oracle's pick (best actual gain) is circled
    ax_c = ax = fig.add_axes([0.075, 0.075, 0.405, 0.30])
    gain, actual = gain_db(runs["oracle"]["q"]), gain_db(runs["oracle"]["Q"])
    its = np.arange(k_or)
    for j, kind in enumerate(KINDS):
        ax.plot(its, gain[j], color=COLORS[kind], linewidth=1.3, marker="o", markersize=2.8)
        loose = actual[j] - gain[j] > CERTIFICATE_GAP_SHOWN_DB
        ax.vlines(its[loose], gain[j][loose], actual[j][loose], color=COLORS[kind], linewidth=0.9, linestyle=(0, (1, 1)))
        ax.scatter(its[loose], actual[j][loose], s=16, facecolor="white", edgecolor=COLORS[kind], linewidth=1.1, zorder=4)
    ax.scatter(its, actual[picks, its], s=38, facecolor="none", edgecolor=INK, linewidth=0.9, zorder=5)
    lo, hi = min(gain.min(), 0.0), max(gain.max(), actual.max())
    pad = 0.06 * (hi - lo)
    strip = hi + 2.0 * pad
    for k, p in enumerate(picks):
        ax.add_patch(plt.Rectangle((k - 0.5, strip), 1.0, 1.5 * pad, color=COLORS[KINDS[p]], linewidth=0))
        ax.plot([k - 0.5, k - 0.5], [strip, strip + 1.5 * pad], color="white", linewidth=0.8)
    ax.text(k_or - 0.5, strip + 1.9 * pad, "best operator (circled below)", ha="right", va="bottom", fontsize=6.5,
            color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(k_or - 0.6, 0.2 * pad, "no contraction below", ha="right", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlim(-0.6, k_or - 0.4)
    ax.set_ylim(lo - pad, strip + 4.2 * pad)
    ax.set_xticks(its)
    ax.set_xlabel(r"iteration $k$ of the oracle rollout", color=INK2, labelpad=1)
    ax.set_ylabel(r"certified gain $10\log_{10}(1/q_d)$ (dB)", color=INK2)
    ax.set_title("(c) Certificate of every operator along the iterations", color=INK)

    # (d) V versus iteration
    ax_d = ax = fig.add_axes([0.585, 0.075, 0.40, 0.30])
    entries = []
    for kind in KINDS:
        k = runs[kind]["iterations"]
        line, = ax.semilogy(np.maximum(runs[kind]["V"][: k + 1], 1e-300), color=COLORS[kind], linewidth=1.3)
        entries.append((k, line, f"{kind}: {k}"))
    v_rand = runs["random"]["V_geomean"]
    k_rand = int(np.argmax(v_rand <= TOL)) if (v_rand <= TOL).any() else len(v_rand) - 1
    line, = ax.semilogy(v_rand[: k_rand + 1], color=INK2, linewidth=1.1, linestyle=(0, (4, 2)))
    entries.append((runs["random"]["iterations_mean"], line,
                    f"random switching: {runs['random']['iterations_mean']:.1f} (mean)"))
    line, = ax.semilogy(np.maximum(runs["oracle"]["V"][: k_or + 1], 1e-300), color=INK, linewidth=2.0)
    entries.append((k_or - 0.5, line, f"oracle: {k_or}"))
    ax.axhline(TOL, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    entries.sort(key=lambda e: e[0])
    ax.set_xlim(0, 1.42 * max(runs[k]["iterations"] for k in KINDS))  # room for the legend on the right
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(TOL / 8, runs["oracle"]["V"][0] * 3)
    ax.legend([e[1] for e in entries], [e[2] for e in entries], title=r"iterations to $V\leq10^{-10}$",
              title_fontsize=7, fontsize=7, frameon=False, loc="upper right", handlelength=1.6, labelspacing=0.25,
              borderaxespad=0.2)
    ax.set_xlabel(r"iteration $k$", color=INK2, labelpad=1)
    ax.set_ylabel(r"$V(\mathbf{x}_k)=\mathrm{dist}^2(\mathbf{x}_k,\mathbf{x}^\star)$", color=INK2)
    ax.set_title("(d) Fixed operators, oracle, and random switching", color=INK)

    for ax in (ax_c, ax_d):
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=2)
        for side_name in ("top", "right"):
            ax.spines[side_name].set_visible(False)
        for side_name in ("left", "bottom"):
            ax.spines[side_name].set_color(GRID)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in KINDS]
    names = [f"{k} ($\\eta$ = {etas[k]:.2g})" for k in KINDS]
    if np.mean(~np.isfinite(full["best"])) > 1e-3:  # gray regions large enough to be seen
        handles.append(plt.Rectangle((0, 0), 1, 1, color=NONE_COLOR))
        names.append("none contracts")
    handles += [plt.Line2D([], [], color=INK, linewidth=1.1, marker="o", markersize=2.6),
                plt.Line2D([], [], color=INK, linestyle="none", marker="*", markersize=7)]
    names += ["oracle rollout", r"solution $\mathbf{x}^\star$"]
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False, handlelength=1.3, columnspacing=1.2,
               handletextpad=0.45, bbox_to_anchor=(0.5, 1.0))
    for p in paths:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)


def figure_region(region: dict, paths: list[Path]) -> None:
    """Single-column figure of the region-level certificates. (a) Displayed instance: worst-case certified gain
    10 log10(1 / sup_{B_r} q_d) over the ball of radius r, for each operator and for the best operator at each state;
    the curves end at the certified radii, and the circles are the radii of the three starting points. (b) Share of
    the random instances whose ball of radius r is certified."""
    plt = setup_matplotlib()
    from matplotlib.ticker import MultipleLocator

    shown = region["shown"]
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    style = {**{kind: dict(color=COLORS[kind], linewidth=1.3) for kind in KINDS},
             "oracle": dict(color=INK, linewidth=1.3, linestyle=(0, (3, 1.6)))}
    starts = sorted(shown["starts"].items(), key=lambda item: item[1]["radius"])
    x_max = {"a": 1.1 * starts[-1][1]["radius"], "b": float(region["radii"][-1])}
    fig = plt.figure(figsize=(3.5, 1.9), facecolor="white")
    ax_a = fig.add_axes([0.125, 0.215, 0.335, 0.585])
    ax_b = fig.add_axes([0.655, 0.215, 0.335, 0.585])
    top = 0.0
    for j, name in enumerate(POLICIES):
        rho = shown["sup"][j]
        n = int(np.argmax(rho >= 1)) if (rho >= 1).any() else len(rho)
        radii = np.concatenate([[0.0], shown["r"][:n], [shown["radius"][name]]])
        gain = np.concatenate([[gain_db(rho[0])], gain_db(rho[:n]), [0.0]])
        top = max(top, float(gain.max()))
        ax_a.plot(radii, gain, zorder=4 if name == "oracle" else 3, **style[name])
        ax_b.plot(region["radii"], 100 * region["certified_share"][name], zorder=4 if name == "oracle" else 3,
                  **style[name])
    close = 0.2 * x_max["a"]  # neighbouring labels closer than this are pushed apart
    for i, (init, start) in enumerate(starts):
        ax_a.plot(start["radius"], 0, linestyle="none", marker="o", markersize=4.2, markerfacecolor="white",
                  markeredgecolor=INK, markeredgewidth=0.9, clip_on=False, zorder=6)
        left = i + 1 < len(starts) and starts[i + 1][1]["radius"] - start["radius"] < close
        right = i > 0 and start["radius"] - starts[i - 1][1]["radius"] < close
        ax_a.annotate(init[0].upper(), (start["radius"], 0), xytext=(-2.5 if left else 2.5 if right else 0, 4.5),
                      textcoords="offset points", ha="right" if left else "left" if right else "center", fontsize=6.5,
                      color=INK)
    ax_a.set_ylim(0, 1.12 * top)
    ax_a.xaxis.set_major_locator(MultipleLocator(0.5))
    ax_a.set_ylabel("worst-case certified\ngain (dB)", color=INK2, labelpad=2, linespacing=1.0)
    ax_a.set_title("(a) displayed instance", color=INK, fontsize=7.5, pad=3)
    ax_b.set_ylim(0, 100)
    ax_b.set_yticks([0, 50, 100])
    ax_b.set_ylabel(f"certified instances ({percent})", color=INK2, labelpad=1)
    ax_b.set_title(f"(b) {region['n_instances']:,} instances".replace(",", "{,}" if plt.rcParams["text.usetex"] else ","),
                   color=INK, fontsize=7.5, pad=3)
    for key, ax in (("a", ax_a), ("b", ax_b)):
        ax.set_xlim(0, x_max[key])
        ax.set_xlabel(r"radius $r$ of the ball", color=INK2, labelpad=1)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.legend([plt.Line2D([], [], **style[name]) for name in POLICIES], [*KINDS, "best operator at each state"],
               loc="upper center", ncol=len(POLICIES), frameon=False, handlelength=1.5, columnspacing=1.0,
               handletextpad=0.4, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    for p in paths:
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)


def figure_data(insts: dict) -> dict:
    """What the figures need from displayed_instance(): everything except the quotient maps, which are large."""
    return {init: {**inst, **{m: {k: inst[m][k] for k in ("axis", "loss", "best")} for m in ("full", "basin", "zoom")}}
            for init, inst in insts.items()}


def main() -> None:
    global N_MASKS
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--masks", type=int, default=N_MASKS, help="Number of coded diffraction patterns L.")
    parser.add_argument("--figure", choices=["inits", "single"], default="inits",
                        help="inits: panels (a), (b) for the three starting points; single: four panels for --init.")
    parser.add_argument("--init", choices=list(INITS), default="spectral", help="Starting point (--figure single).")
    parser.add_argument("--plot-only", action="store_true", help="Redraw the figure from the data of the last run.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.masks == N_MASKS else f"_L{args.masks}"
    N_MASKS = args.masks
    if args.figure == "single":
        name = ("toy_contraction" if args.init == "spectral" else f"toy_contraction_{args.init}") + suffix
    else:
        name = "toy_contraction_inits" + suffix
    paths = [args.out / f"{name}.{ext}" for ext in ("pdf", "png", "svg")]
    region_paths = [args.out / f"toy_contraction_region{suffix}.{ext}" for ext in ("pdf", "png", "svg")]

    def draw(data: dict) -> None:
        if args.figure == "single":
            figure(data["insts"][args.init], data["etas"], paths)
        else:
            figure_inits(data["insts"], data["etas"], paths)
            figure_region(data["region"], region_paths)

    data_path = args.out / f"{name}_data.pkl.gz"
    if args.plot_only:
        with gzip.open(data_path, "rb") as f:
            draw(pickle.load(f))
        print("redrawn from", data_path)
        return
    region = None
    etas, tuning = tune_steps()  # the library (operators and step sizes) is the same for every starting point
    model = {"pixels": N_PIX, "masks": N_MASKS, "measurements": N_PIX * N_MASKS, "noise": "none"}
    if args.figure == "single":
        random_stats, instance, _ = statistics(etas, args.init)
        insts = {args.init: displayed_instance(instance, etas)}
        stats = {"model": model, "step_sizes": tuning, "displayed_instance": instance_numbers(insts[args.init]),
                 "random_instances": random_stats}
    else:
        random_stats, results = {}, {}
        for init in INITS:
            random_stats[init], _, results[init] = statistics(etas, init)
        shared = shared_instance(results)
        insts = {init: displayed_instance({**shared, "x0": shared["x0"][init], "medians": shared["medians"][init],
                                           "init": init}, etas) for init in INITS}
        stats = {"model": model, "step_sizes": tuning,
                 "fraction_every_policy_converges_from_every_start":
                     shared["fraction_every_policy_converges_from_every_start"],
                 "displayed_instance": {init: instance_numbers(insts[init]) for init in INITS},
                 "random_instances": random_stats}
        # Region-level certificates (the instances are the same for every starting point)
        first = next(iter(results.values()))
        delta, r, step = region_points()
        r_tab, sup, radius = region_certificates(first["x_true"], first["A"], first["b"], etas, delta, r, step)
        radii = np.linspace(0.0, r[-1], 300)
        region = {"shown": displayed_region(insts, etas), "radii": radii, "n_instances": len(sup),
                  "certified_share": {name: (radius[0][:, j][None] >= radii[:, None]).mean(axis=1)
                                      for j, name in enumerate(POLICIES)}}
        stats["region_certificates"] = {
            "random_instances": region_summary(r_tab, sup, radius),
            "starting_points": {init: region_starts(r_tab, sup, radius, step, results[init], etas) for init in INITS},
            "displayed_instance": region_numbers(region["shown"])}
    (args.out / f"{name}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    data = {"insts": figure_data(insts), "etas": etas, "region": region}
    with gzip.open(data_path, "wb") as f:
        pickle.dump(data, f)
    draw(data)
    print(json.dumps(stats.get("region_certificates", stats["displayed_instance"]), indent=2))
    print("written to", args.out)


if __name__ == "__main__":
    main()
