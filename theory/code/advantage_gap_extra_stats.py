"""Derived quantities for the Appendix C text (reference and training condition)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from advantage_gap_analysis import load, state_stats, training_stats

REF_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("theory/runs/agent_advantage_gap")
TRAIN_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("theory/runs/agent_advantage_gap_training")
ref = load(REF_DIR)
names = ref[0]["combos"]
print("prior names:", sorted({n.split("/")[2] for n in names}))
tv_idx = [i for i, n in enumerate(names) if n.endswith("tv_legacy")]
# TV probability of the policy and TV share of the best deviation, by phase (h = 10)
rows = []
for d in ref:
    for st in d["onpolicy"]:
        s = state_stats(st, 10)
        pri = np.asarray(st["policy"]["prior"], float); pri = pri / pri.sum()
        rows.append((s["k"], s["argmax"], float(s["pc"][tv_idx].sum()), pri))
print("prior head order example:", ref[0]["onpolicy"][0]["policy"].keys())
for lab, f in (("k<=30", lambda k: k <= 30), ("40-90", lambda k: 40 <= k <= 100), ("k>=150", lambda k: k >= 150), ("all", lambda k: True)):
    sub = [r for r in rows if f(r[0])]
    tvbest = np.mean([r[1] in tv_idx for r in sub])
    ptv = np.mean([r[2] for r in sub])
    print(f"{lab}: n={len(sub)} best deviation uses TV in {tvbest:.2f}; policy P(TV)={ptv:.3f} (min {min(r[2] for r in sub):.3f}, max {max(r[2] for r in sub):.3f})")
# Lemma 1 check: paired difference regret - sum_A over the comparator blocks
diffs, regs, sumA, sumGcf, comp, pol = [], [], [], [], [], []
for d in ref:
    onp = {st["iteration"]: st for st in d["onpolicy"]}
    for cp in d["comparator"]:
        ci = (cp["c_plus"][0] * 2 + cp["c_plus"][1]) * 3 + cp["c_plus"][2]
        s0 = state_stats(onp[cp["k0"]], 10)
        A_path, G_path = [float(s0["A"][ci])], [s0["G_cf"]]
        for st in cp["states"]:
            s = state_stats(st, st["horizon"])
            A_path.append(float(s["A"][ci])); G_path.append(s["G_cf"])
        cg = cp["path_psnr"][-1] - cp["path_psnr"][0]
        regs.append(cg - s0["V"]); sumA.append(sum(A_path)); sumGcf.append(sum(G_path)); comp.append(cg); pol.append(s0["V"])
regs, sumA, sumGcf, comp, pol = map(np.array, (regs, sumA, sumGcf, comp, pol))
dd = regs - sumA
print(f"blocks={len(regs)}; regret - sumA = {dd.mean():.3f} +- {dd.std(ddof=1)/np.sqrt(len(dd)):.3f} (z={dd.mean()/(dd.std(ddof=1)/np.sqrt(len(dd))):.2f})")
g = comp - sumGcf
print(f"guarantee comp - sumG_cf = {g.mean():.3f} +- {g.std(ddof=1)/np.sqrt(len(g)):.3f}; policy gain {pol.mean():.3f}; frac guarantee<=policy {np.mean(g <= pol):.2f}")
# Training condition: TV share of the best deviation (PPO objective) and TV probability
tr = load(TRAIN_DIR)
trows = []
for d in tr:
    for st in d["onpolicy"]:
        t = training_stats(st)
        pc = np.asarray(st["policy"]["combo"], float); pc = pc / pc.sum()
        trows.append((t["k"], t["ppo"]["argmax"], t["undisc"]["argmax"], float(pc[tv_idx].sum())))
print(f"training: n={len(trows)}; best deviation (PPO objective) uses TV in {np.mean([r[1] in tv_idx for r in trows]):.2f}; "
      f"undiscounted {np.mean([r[2] in tv_idx for r in trows]):.2f}; policy P(TV) {np.mean([r[3] for r in trows]):.3f}")
