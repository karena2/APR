from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class CDPConfig:
    init: str = "truncated_spectral"
    solver: str = "raar"
    prior: str = "none"
    likelihood: str = "amplitude"

    image_size: int = 96
    num_masks: int = 8
    mask_type: str = "gaussian"
    normalize_operator: bool = True

    max_iters: int = 300
    step_size: float = 100.0
    raar_beta: float = 0.75
    hio_beta: float = 0.9
    amplitude_flow_gamma: float = 0.7
    admm_rho: float = 1.0
    phasemax_step: float = 0.1
    init_power_iters: int = 100
    init_project: bool = True
    init_truncated_spectral_alpha: float = 3.0
    init_robust_truncated_p: float = 3.0
    init_truncated_kernel_size: int = 3
    init_truncated_sigma: float = 1.0
    init_null_frac: float = 0.65
    init_orthogonal_frac: float = 0.65
    init_bregman_divergence: str = "kl"
    init_bregman_tail: str = "upper"
    init_bregman_keep_frac: float = 0.25
    init_bregman_clip_quantile: float = 1.0
    init_learned_model_path: str = "none"
    init_learned_input: str = "log_intensity"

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

    robust_loss: str = "huber"
    robust_delta: float = 0.05
    gaussian_noise_var: float = 1.0
    gaussian_prox_iters: int = 8
    poisson_eps: float = 1e-8
    photon_budget: float = 1.0e4
    poisson_gaussian_read_noise_var: float = 1e-3
    poisson_gaussian_background: float = 0.0
    poisson_gaussian_prox_iters: int = 8
    eps: float = 1e-8

    snr_db: float | None = 30.0
    online_batch_frac: float = 0.5
    seed: int = 0
    precision: int = 32
    device: str = "cuda"
    dataset_name: str = "STL10"
    split: str = "test"
    batch_size: int = 32
    data_dir: str = "./data"
    save_dir: str = "./runs/example"
    sample_index: int = 0

    @property
    def save_path(self) -> Path:
        return Path(self.save_dir)
