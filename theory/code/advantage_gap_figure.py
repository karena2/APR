"""Fig. advgap, reframed: (a) share of the best one-decision override the policy attains, (b) one-step regret =
gap + price of foresight, (c) guarantee of (22) vs. achieved gain, (d) absolute PSNR with TV forced early."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from advantage_gap_analysis import load, state_stats, training_stats  # noqa: E402

D, DT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})
BLUE, DARK, GREY, ORANGE = "#1f5fbf", "#0b2e6b", "#7a7a7a", "#d9822b"
rng = np.random.default_rng(0)

data = load(D)
rows = {10: [], 50: []}
for d in data:
    for st in d["onpolicy"]:
        for h in (10, 50):
            s = state_stats(st, h)
            if s is not None:
                s["image"] = d["sample_index"]
                rows[h].append(s)


def share(sub, key):
    W = np.mean([r["V"] for r in sub])
    G = np.mean([r[key] for r in sub])
    return W / (W + G)


def share_boot(sub, key, B=2000):
    imgs = np.array([r["image"] for r in sub])
    u = np.unique(imgs)
    by = {i: [r for r in sub if r["image"] == i] for i in u}
    out = [share([r for i in rng.choice(u, len(u)) for r in by[i]], key) for _ in range(B)]
    return np.std(out, ddof=1)


fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1, 1, 1]})

# (a) share of the best one-decision override attained by the policy, by condition and phase
a = ax[0]
tr = []
for f in sorted(DT.glob("image_*.json")):
    dd = json.loads(f.read_text(encoding="utf-8"))
    for st in dd["onpolicy"]:
        t = training_stats(st)
        tr.append({"image": dd["sample_index"], "V": t["undisc"]["V"], "G_cf": t["undisc"]["G_cf"],
                   "G_plug": t["undisc"]["G_plug"]})
NL = chr(10)
groups = [("train." + NL + "$L=4$", tr, ORANGE),
          ("$k=0$" + NL + "$H=50$", [r for r in rows[50] if r["k"] == 0], DARK),
          ("$k=50$" + NL + "$H=50$", [r for r in rows[50] if r["k"] == 50], DARK),
          (r"$k\leq30$" + NL + "$H=10$", [r for r in rows[10] if r["k"] <= 30], BLUE),
          ("40-90" + NL + "$H=10$", [r for r in rows[10] if 40 <= r["k"] <= 90], BLUE)]
SHARES = {}
for j, (lab, sub, col) in enumerate(groups):
    cf, pl, se = 100 * share(sub, "G_cf"), 100 * share(sub, "G_plug"), 100 * share_boot(sub, "G_cf")
    SHARES[lab.replace(NL, " ")] = (round(cf, 1), round(pl, 1), round(se, 1), len(sub))
    a.bar(j, cf, width=0.68, color=col, yerr=se, capsize=1.2, error_kw={"elinewidth": 0.6})
    a.plot([j - 0.34, j + 0.34], [pl, pl], color="k", lw=0.7, ls=(0, (2, 1)))
    a.text(j, cf + se + 1.5, f"{cf:.0f}%", ha="center", va="bottom", fontsize=6)
a.set_xticks(range(len(groups)))
a.set_xticklabels([g[0] for g in groups], fontsize=6)
a.set_ylim(0, 112)
a.set_yticks([0, 25, 50, 75, 100])
a.set_ylabel(r"$W/(W+G)$ (%)")
a.set_title("(a) share of the best override attained")
a.grid(alpha=0.25, lw=0.4, axis="y")

# (b) one-step regret = advantage of the greedy step + forgone future gain
a = ax[1]
phases = [("0-30", lambda k: k <= 30), ("40-90", lambda k: 40 <= k <= 90), ("150+", lambda k: k >= 150)]
lab50 = {"0-30": "$k=0$", "40-90": "50", "150+": "150"}
xt, xl, pos = [], [], 0
for h in (10, 50):
    for pname, f in phases:
        sub = [r for r in rows[h] if f(r["k"])]
        if not sub:
            continue
        A = np.mean([r["A_dstar_cf"] for r in sub])
        MU = np.mean([r["mu_cf"] for r in sub])
        E = np.mean([r["eps_cf"] for r in sub])
        a.bar(pos, A, color=BLUE, width=0.7, label=r"greedy step vs. policy" if pos == 0 else None)
        a.bar(pos, MU, bottom=A if (A >= 0) == (MU >= 0) else 0, color=ORANGE, width=0.7,
              label=r"price of foresight $\Lambda$" if pos == 0 else None)
        a.plot([pos - 0.35, pos + 0.35], [E, E], color="k", lw=1.0,
               label=r"one-step regret $\epsilon^{\rm pol}$" if pos == 0 else None)
        xt.append(pos)
        xl.append(pname if h == 10 else lab50[pname])
        pos += 1.2
    pos += 0.4
a.axhline(0, color="0.3", lw=0.5)
a.set_xticks(xt)
a.set_xticklabels(xl, fontsize=5.6, rotation=35, ha="right", rotation_mode="anchor")
a.text(1.2, -0.25, "$H=10$", transform=a.get_xaxis_transform(), ha="center", fontsize=6.3)
a.text(5.2, -0.25, "$H=50$", transform=a.get_xaxis_transform(), ha="center", fontsize=6.3)
a.set_ylabel("dB")
a.set_ylim(-0.07, 0.56)
a.set_title("(b) one-step regret, decomposed")
a.legend(loc="upper right", frameon=False, fontsize=5.4, handlelength=1.2)
a.grid(alpha=0.25, lw=0.4, axis="y")

# (c) comparator blocks: guarantee of (22) vs. what the policy achieves
a = ax[2]
comp = []
for d in data:
    onp = {st["iteration"]: st for st in d["onpolicy"]}
    for cp in d.get("comparator", []):
        st0 = onp.get(cp["k0"])
        if st0 is None:
            continue
        s0 = state_stats(st0, 10)
        G_path = [s0["G_cf"]] + [state_stats(st, st["horizon"])["G_cf"] for st in cp["states"]]
        cg = cp["path_psnr"][-1] - cp["path_psnr"][0]
        comp.append({"k0": cp["k0"], "comp": cg, "pol": s0["V"], "guar": cg - float(np.sum(G_path))})
k0s = sorted({c["k0"] for c in comp})
w = 0.26
for j, k0 in enumerate(k0s):
    sub = [c for c in comp if c["k0"] == k0]
    n = len(sub)
    for off, key, col, lab in ((-w, "comp", "#bdbdbd", r"comparator $c^+$ (uses $\mathbf{x}^\star$)"),
                               (0, "pol", BLUE, "policy (achieved)"),
                               (w, "guar", DARK, "guaranteed (Theorem 1)")):
        v = np.array([c[key] for c in sub])
        a.bar(j + off, v.mean(), yerr=v.std(ddof=1) / np.sqrt(n), width=w, color=col, capsize=1.2,
              error_kw={"elinewidth": 0.6}, label=lab if j == 0 else None)
a.set_xticks(range(len(k0s)))
a.set_xticklabels([f"$k_0={k}$" for k in k0s], fontsize=6)
a.axhline(0, color="0.3", lw=0.5)
a.set_ylabel("PSNR gain over 10 iterations (dB)")
a.set_title("(c) guaranteed vs. achieved gain")
a.set_ylim(top=a.get_ylim()[1] * 1.4)
a.legend(loc="upper right", frameon=False, fontsize=5.4, handlelength=1.2)
a.grid(alpha=0.25, lw=0.4, axis="y")

print("shares", json.dumps(SHARES))
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print("saved", OUT)
