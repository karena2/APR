"""Image-clustered standard errors (per-image means, SE over images) for the Appendix C numbers."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from advantage_gap_analysis import load, state_stats, training_stats

def cl(vals, imgs):
    vals, imgs = np.asarray(vals, float), np.asarray(imgs)
    m = np.array([vals[imgs == i].mean() for i in np.unique(imgs)])
    return vals.mean(), m.std(ddof=1) / np.sqrt(len(m)), vals.std(ddof=1) / np.sqrt(len(vals)), len(m)

REF_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("theory/runs/agent_advantage_gap")
TRAIN_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("theory/runs/agent_advantage_gap_training")
ref = load(REF_DIR)
for h in (10, 50):
    rows = []
    for d in ref:
        for st in d["onpolicy"]:
            s = state_stats(st, h)
            if s is not None:
                s["image"] = d["sample_index"]; rows.append(s)
    for lab, f in (("k<=30", lambda k: k <= 30), ("40-90", lambda k: 40 <= k <= 100), ("k>=150", lambda k: k >= 150)):
        sub = [r for r in rows if f(r["k"])]
        im = [r["image"] for r in sub]
        out = []
        for key in ("V", "oracle1", "pol1", "eps_cf", "G_cf", "G_plug", "A_dstar_cf", "mu_cf"):
            m, se_img, se_st, n = cl([r[key] for r in sub], im)
            out.append(f"{key}={m:.3f}(img {se_img:.3f}|st {se_st:.3f})")
        print(f"h={h} {lab} n_states={len(sub)}: " + "  ".join(out))
# comparator blocks
recs = []
for d in ref:
    onp = {st["iteration"]: st for st in d["onpolicy"]}
    for cp in d["comparator"]:
        ci = (cp["c_plus"][0] * 2 + cp["c_plus"][1]) * 3 + cp["c_plus"][2]
        s0 = state_stats(onp[cp["k0"]], 10)
        A_path, Gc, Gp = [float(s0["A"][ci])], [s0["G_cf"]], [s0["G_plug"]]
        for st in cp["states"]:
            s = state_stats(st, st["horizon"])
            A_path.append(float(s["A"][ci])); Gc.append(s["G_cf"]); Gp.append(s["G_plug"])
        cg = cp["path_psnr"][-1] - cp["path_psnr"][0]
        recs.append(dict(img=d["sample_index"], k0=cp["k0"], comp=cg, pol=s0["V"], reg=cg - s0["V"], sA=sum(A_path),
                         sGc=sum(Gc), sGp=sum(Gp), diff=cg - s0["V"] - sum(A_path), guar=cg - sum(Gc)))
for lab, f in (("all", lambda k: True), ("k0<=30", lambda k: k <= 30), ("k0>=60", lambda k: k >= 60)):
    sub = [r for r in recs if f(r["k0"])]
    im = [r["img"] for r in sub]
    out = []
    for key in ("comp", "pol", "reg", "sA", "sGc", "sGp", "diff", "guar"):
        m, se_img, se_st, n = cl([r[key] for r in sub], im)
        out.append(f"{key}={m:.3f}(img {se_img:.3f}|blk {se_st:.3f})")
    print(f"comparator {lab} n_blocks={len(sub)}: " + "  ".join(out))
# training condition
tr = load(TRAIN_DIR)
rows = []
for d in tr:
    for st in d["onpolicy"]:
        t = training_stats(st); t["image"] = d["sample_index"]; rows.append(t)
im = [r["image"] for r in rows]
for name in ("undisc", "ppo"):
    for key in ("G_cf", "G_plug", "V"):
        m, se_img, se_st, n = cl([r[name][key] for r in rows], im)
        print(f"training {name} {key}: {m:.3f} (img {se_img:.3f} | st {se_st:.3f})")
m, se_img, se_st, n = cl([r["eps"] for r in rows], im); print(f"training eps: {m:.3f} (img {se_img:.3f} | st {se_st:.3f})")
k0 = [r for r in rows if r["k"] == 0]
print("training V at k=0 (episode gain):", np.mean([r["undisc"]["V"] for r in k0]), "direct", np.mean([r["V_direct"] for r in k0]))
