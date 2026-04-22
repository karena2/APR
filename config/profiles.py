from __future__ import annotations


RUN_PROFILES: dict[str, dict[str, object]] = {
    "fast": {
        "init": "spectral",
        "solver": "ap",
        "prior": "none",
        "likelihood": "amplitude_l2",
        "refiner": "none",
        "max_iters": 50,
        "prior_strength": 0.0,
    },
    "balanced": {
        "init": "robust_spectral",
        "solver": "raar",
        "prior": "tv_legacy",
        "likelihood": "amplitude_l2",
        "refiner": "consensus",
        "max_iters": 100,
        "prior_strength": 0.02,
        "raar_beta": 0.75,
        "refiner_steps": 10,
        "refiner_step_size": 0.01,
        "consensus_weight_z": 1.0,
        "consensus_weight_field": 1.0,
    },
    "quality": {
        "init": "robust_spectral",
        "solver": "raar",
        "prior": "drunet_legacy",
        "likelihood": "amplitude_l2",
        "refiner": "none",
        "max_iters": 150,
        "prior_strength": 0.02,
        "raar_beta": 0.75,
    },
}
