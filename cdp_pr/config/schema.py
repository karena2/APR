from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CDPConfig:
    init: str = "spectral"
    solver: str = "admm"
    prior: str = "none"
    likelihood: str = "amplitude_l2"
    refiner: str = "none"

    image_size: int = 96
    num_masks: int = 8
    mask_type: str = "gaussian"
    normalize_operator: bool = True

    max_iters: int = 300
    step_size: float = 1.0
    admm_rho: float = 0.5

    init_power_iters: int = 100
    init_project: bool = True
    init_truncated_p: float = 3.0
    init_truncated_kernel_size: int = 3
    init_truncated_sigma: float = 1.0
    init_null_frac: float = 0.5
    init_orthogonal_frac: float = 0.5

    prior_strength: float = 0.0
    prior_every: int = 1
    prior_domain: str = "phase"
    tv_iters: int = 50
    deep_prior_pretrained: str = "none"
    diffusion_backbone: str = "adm"
    latent_backbone: str = "autoencoder"
    latent_dim: int = 64
    latent_mid_dim: int = 512
    latent_steps: int = 50
    latent_lr: float = 1e-2
    latent_model_path: str = "none"
    refiner_steps: int = 10
    refiner_step_size: float = 1e-2
    refiner_noise_std: float = 1e-3
    consensus_weight_z: float = 1.0
    consensus_weight_field: float = 1.0

    huber_delta: float = 0.05
    poisson_eps: float = 1e-8
    eps: float = 1e-8

    snr_db: float | None = 30.0
    seed: int = 0
    precision: int = 32
    device: str = "cuda"
    dataset_name: str = "STL10"
    split: str = "test"
    batch_size: int = 32
    data_dir: str = "./data"
    save_dir: str = "./runs/example"
    sample_index: int = 0

    legacy_options: dict[str, float] = field(default_factory=dict)

    @property
    def save_path(self) -> Path:
        return Path(self.save_dir)
