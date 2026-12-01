"""Summarize the 500-image DiffFPR runs of Table 2 (columns 2-7), chunk by chunk.

    python rebuttal_baselines/summarize_difffpr_table2.py

Prints mean +- std (population std, as in Table 2) and the number of images per condition,
and writes runs/rebuttal_baselines/difffpr_cdp_ddpm_table2_500/summary.json.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs" / "rebuttal_baselines" / "difffpr_cdp_ddpm_table2_500"


def main() -> None:
    summary = {}
    for cond in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        rows = []
        for report in sorted(cond.glob("chunk_*/report.json")):
            rows.extend(json.loads(report.read_text(encoding="utf-8"))["rows"])
        rows.sort(key=lambda r: int(r["sample_index"]))
        indices = [int(r["sample_index"]) for r in rows]
        if len(set(indices)) != len(indices):
            raise RuntimeError(f"{cond.name}: duplicated image indices")
        values = [float(r["phase_psnr_db"]) for r in rows]
        summary[cond.name] = {
            "n": len(values),
            "contiguous_from_zero": indices == list(range(len(indices))),
            "phase_psnr_db_mean": statistics.fmean(values) if values else None,
            "phase_psnr_db_std": statistics.pstdev(values) if values else None,
        }
        s = summary[cond.name]
        print(f"{cond.name:30s} n={s['n']:3d} "
              f"{s['phase_psnr_db_mean']:.2f} +- {s['phase_psnr_db_std']:.2f}" if values else f"{cond.name}: no results")
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
