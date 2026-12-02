"""Analysis of theory/runs/agent_advantage_gap/image_XXX.json (advantage gap of the trained APR policy).

Per on-policy state z (block start k, horizon H) and number of steps h in its record:
  Q(c,h) = mean over continuations of the gain after h steps of combination c at the first step, then the policy;
  V(h)   = sum_c pi(c|s) Q(c,h) (also the direct estimate from the policy's own continuations);
  A = Q - V;  G = max_c A (plug-in, biased up) and a cross-fitted estimate (choose c on one half of the
  continuations, evaluate on the other; biased down);
  one-step regret eps = max_c Q(c,1) - sum_c pi(c|s) Q(c,1), d* = argmax_c Q(c,1);
  decomposition eps = A(d*,h) + mu(h): mu = future gain forgone by the greedy step (identity);
  head decomposition max_c A = sum_i max_{c_i} A^i + I, A^i = head-marginal advantage, I = interaction;
  entropy term tau*H(pi) with tau = alpha_H * sigma (PPO's normalized advantages, alpha_H = 0.003).
Aliasing: ridge regression of A(z,c) on the observation s (leave-one-image-out); G_obs = A(z, argmax_c b~(s,c)).
Comparator paths (H = 10): block regret against the forced combination c+, the sum of the policy's advantages of c+
along the path (performance-difference lemma) and the sum of the advantage gaps.

Usage: python ana_advgap.py <folder with image_XXX.json> [out.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ALPHA_H = 0.003
HEADS = (4, 2, 3)  # solver, likelihood, prior (combination index = (s*2 + l)*3 + p)


def load(folder: Path):
    files = sorted(folder.glob("image_*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def head_marginals(A, pol):
    """Head-marginal advantages A^i(c_i) = E_{c_-i ~ pi_-i} A(c_i, c_-i)."""
    T = A.reshape(HEADS)
    ps, pl, pp = (np.asarray(pol[k]) for k in ("solver", "likelihood", "prior"))
    a_s = np.einsum("slp,l,p->s", T, pl, pp)
    a_l = np.einsum("slp,s,p->l", T, ps, pp)
    a_p = np.einsum("slp,s,l->p", T, ps, pl)
    return a_s, a_l, a_p


def state_stats(st, h):
    rec = st["record"]
    if h not in rec:
        return None
    i, i1 = rec.index(h), rec.index(1)
    dev = np.asarray(st["dev_gain"], float)          # (C, M, R)
    pol_g = np.asarray(st["pol_gain"], float)        # (M, R)
    pc = np.asarray(st["policy"]["combo"], float)
    pc = pc / pc.sum()
    M = dev.shape[1]
    Q = dev[:, :, i].mean(1)
    V = pc @ Q
    A = Q - V
    G_plug = float(A.max())
    h1, h2 = np.arange(0, M, 2), np.arange(1, M, 2)
    Q1, Q2 = dev[:, h1, i].mean(1), dev[:, h2, i].mean(1)
    V1, V2 = pc @ Q1, pc @ Q2
    G_cf = 0.5 * ((Q2[Q1.argmax()] - V2) + (Q1[Q2.argmax()] - V1))
    # one-step regret and its decomposition
    D = dev[:, :, i1].mean(1)
    eps = float(D.max() - pc @ D)
    dstar = int(D.argmax())
    A_dstar = float(A[dstar])
    D1, D2 = dev[:, h1, i1].mean(1), dev[:, h2, i1].mean(1)
    d1, d2 = int(D1.argmax()), int(D2.argmax())
    eps_cf = 0.5 * ((D2[d1] - pc @ D2) + (D1[d2] - pc @ D1))
    A_dstar_cf = 0.5 * ((Q2[d1] - V2) + (Q1[d2] - V1))
    # head decomposition of the plug-in gap
    a_s, a_l, a_p = head_marginals(A, st["policy"])
    g_heads = [float(a.max()) for a in (a_s, a_l, a_p)]
    inter = G_plug - sum(g_heads)
    H_pi = sum(entropy(st["policy"][k]) for k in ("solver", "likelihood", "prior"))
    # single-continuation advantages of policy-distributed actions (for PPO's normalization scale)
    single = dev[:, :, i] - V                         # (C, M)
    sig2 = float((pc[:, None] * single ** 2).sum() / M)
    return {"k": st["iteration"], "h": h, "psnr": st["psnr"], "Q": Q, "A": A, "V": float(V),
            "V_direct": float(pol_g[:, i].mean()), "G_plug": G_plug, "G_cf": float(G_cf),
            "argmax": int(A.argmax()), "eps": eps, "eps_cf": float(eps_cf), "dstar": dstar,
            "A_dstar": A_dstar, "A_dstar_cf": float(A_dstar_cf), "mu": eps - A_dstar,
            "mu_cf": float(eps_cf - A_dstar_cf), "g_heads": g_heads, "inter": float(inter), "H_pi": H_pi,
            "sig2": sig2, "oracle1": float(D.max()), "pol1": float(pc @ D), "pc": pc,
            "obs": np.asarray(st["obs"], float), "pmax": float(pc.max())}


def ridge_oof(X, Y, groups, lam=3.0):
    """Leave-one-group-out ridge predictions of Y (n, C) from X (n, d) (standardized inside each fold)."""
    pred = np.zeros_like(Y)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xt = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
        Xe = np.c_[np.ones(te.sum()), (X[te] - mu) / sd]
        R = lam * np.eye(Xt.shape[1])
        R[0, 0] = 0.0
        W = np.linalg.solve(Xt.T @ Xt + R, Xt.T @ Y[tr])
        pred[te] = Xe @ W
    return pred


def summarize(rows):
    out = {}
    for key in ("G_plug", "G_cf", "eps", "eps_cf", "A_dstar", "A_dstar_cf", "mu", "mu_cf", "inter", "H_pi", "V",
                "V_direct", "oracle1", "pol1", "pmax"):
        v = np.array([r[key] for r in rows], float)
        out[key] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0}
    g = np.array([r["g_heads"] for r in rows], float)
    out["g_heads"] = g.mean(0).tolist()
    sigma = float(np.sqrt(np.mean([r["sig2"] for r in rows])))
    out["sigma_single"] = sigma
    out["tau"] = ALPHA_H * sigma
    out["tau_H"] = float(ALPHA_H * sigma * np.mean([r["H_pi"] for r in rows]))
    out["frac_Adstar_le0"] = float(np.mean([r["A_dstar_cf"] <= 0 for r in rows]))
    out["n"] = len(rows)
    return out


GAMMA, W_T = 0.95, 0.1  # PPO's discount and terminal weight (checkpoint metadata)


def training_stats(st):
    """Training condition (L = 4, 24-iteration episodes): advantage gap to the end of the episode, undiscounted and
    for PPO's own objective (discounted PSNR gains plus the terminal bonus w_T * PSNR_24)."""
    h = st["horizon"]
    dev = np.asarray(st["dev_gain"], float)          # (C, M, h): gains after 1..h steps
    pol_g = np.asarray(st["pol_gain"], float)
    pc = np.asarray(st["policy"]["combo"], float)
    pc = pc / pc.sum()
    disc = GAMMA ** np.arange(h)

    def ppo_return(g):  # g: (..., h) cumulative gains
        steps = np.diff(np.concatenate([np.zeros(g.shape[:-1] + (1,)), g], -1), axis=-1)
        return (steps * disc).sum(-1) + GAMMA ** (h - 1) * W_T * g[..., -1]

    out = {"k": st["iteration"], "h": h}
    for name, Qr in (("undisc", dev[:, :, -1]), ("ppo", ppo_return(dev))):
        Q = Qr.mean(1)
        V = pc @ Q
        A = Q - V
        M = Qr.shape[1]
        h1, h2 = np.arange(0, M, 2), np.arange(1, M, 2)
        Q1, Q2 = Qr[:, h1].mean(1), Qr[:, h2].mean(1)
        G_cf = 0.5 * ((Q2[Q1.argmax()] - pc @ Q2) + (Q1[Q2.argmax()] - pc @ Q1))
        out[name] = {"G_plug": float(A.max()), "G_cf": float(G_cf), "V": float(V), "argmax": int(A.argmax())}
    D = dev[:, :, 0].mean(1)
    out["eps"] = float(D.max() - pc @ D)
    out["H_pi"] = sum(entropy(st["policy"][k]) for k in ("solver", "likelihood", "prior"))
    out["V_direct"] = float(pol_g[:, -1].mean())
    return out


def main_training(folder: Path):
    data = load(folder)
    rows = [training_stats(st) for d in data for st in d["onpolicy"]]
    res = {"n_images": len(data), "final_psnr": float(np.mean([d["psnr"][-1] for d in data]))}
    for k in sorted({r["k"] for r in rows}):
        sub = [r for r in rows if r["k"] == k]
        res[f"k{k}"] = {f"{name}_{key}": float(np.mean([r[name][key] for r in sub]))
                        for name in ("undisc", "ppo") for key in ("G_plug", "G_cf", "V")}
        res[f"k{k}"]["eps"] = float(np.mean([r["eps"] for r in sub]))
        res[f"k{k}"]["H_pi"] = float(np.mean([r["H_pi"] for r in sub]))
    for name in ("undisc", "ppo"):
        for key in ("G_plug", "G_cf", "V"):
            v = np.array([r[name][key] for r in rows])
            res[f"all_{name}_{key}"] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v)))}
    names = data[0]["combos"]
    best = np.bincount([r["ppo"]["argmax"] for r in rows], minlength=len(names))
    res["ppo_best_dev_top"] = [(names[i], int(best[i])) for i in np.argsort(-best)[:4]]
    print(json.dumps(res, indent=1))
    return res


def main():
    folder = Path(sys.argv[1])
    if "training" in folder.name:
        res = main_training(folder)
        if len(sys.argv) > 2:
            Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    data = load(folder)
    names = data[0]["combos"]
    res = {"n_images": len(data), "onpolicy": {}, "comparator": {}}
    per = {}
    for d in data:
        for st in d["onpolicy"]:
            for h in (1, 10, 50):
                if h == 1:
                    continue
                s = state_stats(st, h)
                if s is not None:
                    s["image"] = d["sample_index"]
                    per.setdefault(h, []).append(s)
    phases = {"k<=30": lambda k: k <= 30, "40-100": lambda k: 40 <= k <= 100, "k>=150": lambda k: k >= 150,
              "all": lambda k: True}
    for h, rows in per.items():
        res["onpolicy"][f"h{h}"] = {}
        for ph, f in phases.items():
            sub = [r for r in rows if f(r["k"])]
            if sub:
                res["onpolicy"][f"h{h}"][ph] = summarize(sub)
        # most frequent best deviation and one-step oracle
        best = np.bincount([r["argmax"] for r in rows], minlength=len(names))
        ds = np.bincount([r["dstar"] for r in rows], minlength=len(names))
        res["onpolicy"][f"h{h}"]["best_dev_top"] = [(names[i], int(best[i])) for i in np.argsort(-best)[:4]]
        res["onpolicy"][f"h{h}"]["dstar_top"] = [(names[i], int(ds[i])) for i in np.argsort(-ds)[:4]]
        # aliasing: observation-level advantages (leave-one-image-out ridge)
        X = np.array([r["obs"] for r in rows])
        Y = np.array([r["A"] for r in rows])
        grp = np.array([r["image"] for r in rows])
        if len(np.unique(grp)) >= 3:
            P = ridge_oof(X, Y, grp)
            Pc = np.array([P[n] - rows[n]["pc"] @ P[n] for n in range(len(rows))])
            chosen = Pc.argmax(1)
            G_obs = np.array([Y[n, chosen[n]] for n in range(len(rows))])
            ss_res = ((Y - P) ** 2).sum()
            ss_tot = ((Y - Y.mean(0)) ** 2).sum()
            res["onpolicy"][f"h{h}"]["aliasing"] = {
                "R2_oof": float(1 - ss_res / ss_tot), "G_obs_mean": float(G_obs.mean()),
                "G_obs_se": float(G_obs.std(ddof=1) / np.sqrt(len(G_obs))),
                "G_plug_mean": float(np.mean([r["G_plug"] for r in rows])),
                "by_phase": {ph: float(G_obs[[f(r["k"]) for r in rows]].mean()) for ph, f in phases.items()
                             if any(f(r["k"]) for r in rows)}}
    # comparator paths
    comp_rows = []
    for d in data:
        onp = {st["iteration"]: st for st in d["onpolicy"]}
        for cp in d.get("comparator", []):
            k0 = cp["k0"]
            cplus = tuple(cp["c_plus"])
            ci = (cplus[0] * 2 + cplus[1]) * 3 + cplus[2]
            st0 = onp.get(k0)
            if st0 is None or 10 not in st0["record"]:
                continue
            s0 = state_stats(st0, 10)
            A_path, G_path_plug, G_path_cf = [float(s0["A"][ci])], [s0["G_plug"]], [s0["G_cf"]]
            for st in cp["states"]:
                s = state_stats(st, st["horizon"])
                A_path.append(float(s["A"][ci]))
                G_path_plug.append(s["G_plug"])
                G_path_cf.append(s["G_cf"])
            comp_gain = cp["path_psnr"][-1] - cp["path_psnr"][0]
            comp_rows.append({"image": d["sample_index"], "k0": k0, "c_plus": names[ci], "comp_gain": comp_gain,
                              "pol_gain": s0["V"], "pol_gain_direct": s0["V_direct"],
                              "regret": comp_gain - s0["V"], "sum_A": float(np.sum(A_path)),
                              "sum_G_plug": float(np.sum(G_path_plug)), "sum_G_cf": float(np.sum(G_path_cf)),
                              "best_fixed_select": float(np.max(cp["select_gain"]))})
    if comp_rows:
        def agg(rows):
            o = {}
            for key in ("comp_gain", "pol_gain", "pol_gain_direct", "regret", "sum_A", "sum_G_plug", "sum_G_cf",
                        "best_fixed_select"):
                v = np.array([r[key] for r in rows])
                o[key] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0}
            o["frac_regret_le_sumG_cf"] = float(np.mean([r["regret"] <= r["sum_G_cf"] for r in rows]))
            o["frac_regret_le_sumG_plug"] = float(np.mean([r["regret"] <= r["sum_G_plug"] for r in rows]))
            o["n"] = len(rows)
            return o
        res["comparator"]["all"] = agg(comp_rows)
        res["comparator"]["k<=30"] = agg([r for r in comp_rows if r["k0"] <= 30])
        res["comparator"]["40-90"] = agg([r for r in comp_rows if r["k0"] >= 40])
        cp_top = {}
        for r in comp_rows:
            cp_top[r["c_plus"]] = cp_top.get(r["c_plus"], 0) + 1
        res["comparator"]["c_plus_top"] = sorted(cp_top.items(), key=lambda t: -t[1])[:4]
    out = json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
