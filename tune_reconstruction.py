from __future__ import annotations

import json
from pathlib import Path

from main_review import build_tuning_argparser, run_review_tuning


TUNE_SAMPLES = 1024
ACTIVE_OVERRIDES_PATH = Path("review_method_overrides.json")

METHOD_TUNING_RUNS = {
    "taf": {
        "max_iters": 300,
        "lr_grid": [0.01, 0.03, 0.1, 0.3, 1.0],
    },
    "raf": {
        "max_iters": 800,
        "lr_grid": [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0],
    },
    "raf_masked": {
        "max_iters": 800,
        "lr_grid": [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0],
    },
    "rwf": {
        "max_iters": 300,
        "lr_grid": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    },
}


def _base_args():
    parser = build_tuning_argparser()
    args = parser.parse_args([])
    args.tune_samples = TUNE_SAMPLES
    args.x_init = "truncated_spectral"
    args.project_init = True
    args.sync_init_from_debug_init = True
    args.method_overrides_json = None
    return args


def main():
    merged_configs = {}
    for method_name, cfg in METHOD_TUNING_RUNS.items():
        args = _base_args()
        args.methods = [method_name]
        args.tune_max_iters = int(cfg["max_iters"])
        args.tune_lr_grid = list(cfg["lr_grid"])
        print(
            f"\nTuning {method_name} | samples={args.tune_samples} | "
            f"max_iters={args.tune_max_iters} | lr_grid={args.tune_lr_grid}"
        )
        _, _, _, best_configs_path = run_review_tuning(args)
        merged_configs.update(json.loads(best_configs_path.read_text(encoding="utf-8")))

    ACTIVE_OVERRIDES_PATH.write_text(json.dumps(merged_configs, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Active review overrides updated: {ACTIVE_OVERRIDES_PATH.as_posix()}")


if __name__ == "__main__":
    main()
