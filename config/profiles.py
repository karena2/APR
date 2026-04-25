from __future__ import annotations


RUN_PROFILES: dict[str, dict[str, object]] = {
    "fast": {
        "init": "truncated_spectral",
        "solver": "ap",
        "prior": "none",
        "likelihood": "amplitude_l2",
        "max_iters": 50,
        "prior_strength": 0.0,
    },
    "balanced": {
        "init": "truncated_spectral",
        "solver": "raar",
        "prior": "tv_legacy",
        "likelihood": "amplitude_l2",
        "max_iters": 100,
        "prior_strength": 0.02,
        "raar_beta": 0.75,
    },
    "quality": {
        "init": "truncated_spectral",
        "solver": "raar",
        "prior": "drunet_legacy",
        "likelihood": "amplitude_l2",
        "max_iters": 150,
        "prior_strength": 0.02,
        "raar_beta": 0.75,
    },
}
