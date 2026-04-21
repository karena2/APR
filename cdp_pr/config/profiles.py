from __future__ import annotations


RUN_PROFILES: dict[str, dict[str, object]] = {
    "fast": {
        "init": "spectral",
        "solver": "admm",
        "prior": "none",
        "likelihood": "amplitude_l2",
        "refiner": "none",
        "max_iters": 50,
        "prior_strength": 0.0,
        "admm_rho": 0.5,
    },
    "balanced": {
        "init": "spectral",
        "solver": "admm",
        "prior": "tv_legacy",
        "likelihood": "amplitude_l2",
        "refiner": "consensus",
        "max_iters": 100,
        "prior_strength": 0.02,
        "admm_rho": 0.5,
        "refiner_steps": 10,
        "refiner_step_size": 0.01,
        "consensus_weight_z": 1.0,
        "consensus_weight_field": 1.0,
    },
    "quality": {
        "init": "spectral",
        "solver": "admm",
        "prior": "drunet_legacy",
        "likelihood": "amplitude_l2",
        "refiner": "none",
        "max_iters": 150,
        "prior_strength": 0.02,
        "admm_rho": 0.5,
    },
}
