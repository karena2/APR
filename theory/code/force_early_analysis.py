"""Analysis of theory/runs/agent_force_early/image_XXX.json: paired PSNR differences of the early-forcing variants
against the unmodified policy (same seeds), and the iteration after which each variant stays within 1e-3 dB of the
policy's trajectory (synchronization)."""
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
data = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("image_*.json"))]
ks = [10, 30, 50, 100, 150, 200, 600]
variants = list(data[0]["psnr"].keys())
base = np.array([d["psnr"]["policy_0"] for d in data])
res = {"n_images": len(data), "policy": {str(k): float(base[:, k].mean()) for k in ks}, "variants": {}}
print(f"n = {len(data)} images")
print("policy        " + " ".join(f"{k:>12d}" for k in ks))
print("              " + " ".join(f"{base[:, k].mean():12.2f}" for k in ks))
for v in variants:
    if v == "policy_0":
        continue
    P = np.array([d["psnr"][v] for d in data])
    D = P - base
    sync = []
    for i in range(len(data)):
        ok = np.abs(D[i]) < 1e-3
        k_sync = next((k for k in range(D.shape[1]) if ok[k:].all()), None)
        sync.append(k_sync if k_sync is not None else np.nan)
    sync = np.array(sync, float)
    row = {str(k): {"mean": float(D[:, k].mean()), "se": float(D[:, k].std(ddof=1) / np.sqrt(len(data))),
                    "abs": float(P[:, k].mean())} for k in ks}
    row["sync_median"] = float(np.nanmedian(sync))
    row["sync_max"] = float(np.nanmax(sync))
    row["n_not_synced"] = int(np.isnan(sync).sum())
    row["final_max_abs_diff"] = float(np.abs(D[:, -1]).max())
    res["variants"][v] = row
    print(f"{v:13s} " + " ".join(f"{row[str(k)]['mean']:+6.2f}±{row[str(k)]['se']:.2f}" for k in ks)
          + f"  sync median {row['sync_median']:.0f} (max {row['sync_max']:.0f}, not synced {row['n_not_synced']})"
          + f"  max|final diff| {row['final_max_abs_diff']:.4f}")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")
