"""Audit and summarize the paired 20-image A9 versus Karen A0 experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def load_run(folder: Path, *, require_open_loop: bool) -> tuple[dict, dict[int, dict[str, str]]]:
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    with (folder / "per_sample.csv").open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) != 20:
        raise ValueError(f"Expected 20 images in {folder}, found {len(raw)}")
    rows = {int(row["sample_index"]): row for row in raw}
    if set(rows) != set(range(20)):
        raise ValueError(f"Expected sample indices 0--19 in {folder}, found {sorted(rows)}")
    config = report["config"]
    expected = {"num_masks": 1, "mask_type": "binary_j", "max_iters": 600, "seed": 0, "split": "validation"}
    mismatches = {key: (config.get(key), value) for key, value in expected.items() if config.get(key) != value}
    if mismatches:
        raise ValueError(f"Protocol mismatch in {folder}: {mismatches}")
    is_open_loop = bool(report.get("agent", {}).get("config", {}).get("open_loop_schedule", False))
    if is_open_loop != require_open_loop:
        raise ValueError(f"open_loop_schedule={is_open_loop} in {folder}; expected {require_open_loop}")
    return report, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a9-root", type=Path, required=True)
    parser.add_argument(
        "--a0-root",
        type=Path,
        default=Path("ablations/karen/L4_train_L1_eval_binary_j/A0_full_agent_retrained/evaluation_600"),
    )
    args = parser.parse_args()
    a9_folder = args.a9_root / "A9_learned_open_loop_schedule" / "evaluation_600"
    _, a0 = load_run(args.a0_root, require_open_loop=False)
    _, a9 = load_run(a9_folder, require_open_loop=True)
    for index in range(20):
        if a0[index]["image_path"] != a9[index]["image_path"]:
            raise ValueError(f"Image mismatch at sample {index}")
        init_delta = abs(float(a0[index]["init_phase_psnr_db"]) - float(a9[index]["init_phase_psnr_db"]))
        if init_delta > 1e-5:
            raise ValueError(f"Initialization mismatch at sample {index}: {init_delta}")

    a0_values = [float(a0[index]["phase_psnr_db"]) for index in range(20)]
    a9_values = [float(a9[index]["phase_psnr_db"]) for index in range(20)]
    differences = [candidate - reference for candidate, reference in zip(a9_values, a0_values)]
    effect = statistics.mean(differences)
    half_width = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
    summary = {
        "protocol": {"images": 20, "sample_indices": [0, 19], "mask": "binary_j", "snr_db": 30, "iterations": 600, "seed": 0},
        "A0_full_10epoch": {"mean_psnr_db": statistics.mean(a0_values), "image_sd_db": statistics.stdev(a0_values)},
        "A9_learned_open_loop": {"mean_psnr_db": statistics.mean(a9_values), "image_sd_db": statistics.stdev(a9_values)},
        "paired_A9_minus_A0_db": effect,
        "paired_95ci_db": [effect - half_width, effect + half_width],
    }
    output = args.a9_root / "r3_open_loop_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
