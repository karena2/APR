from __future__ import annotations

import torch

from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.experiment import CDPExperiment
from utils import gen_random_gaussian_masks, get_dtypes


def test_cdp_pr_synthetic_smoke() -> None:
    cfg = CDPConfig(
        image_size=16,
        num_masks=4,
        max_iters=1,
        device="cpu",
        save_dir="./runs/test_smoke",
    )
    dtype, cdtype = get_dtypes(cfg.precision)
    device = torch.device("cpu")
    rng = torch.Generator()
    rng.manual_seed(int(cfg.seed))
    masks = gen_random_gaussian_masks(
        rng=rng,
        n=cfg.image_size,
        snapshots=cfg.num_masks,
        dtype=dtype,
        device=device,
    )
    operator = CDPOperator(
        masks=masks,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        normalize=cfg.normalize_operator,
    )
    x_true = torch.exp(1j * torch.randn(1, cfg.image_size * cfg.image_size, dtype=dtype)).to(cdtype)
    y = operator.measure(x_true, snr_db=cfg.snr_db)

    experiment = CDPExperiment(cfg)
    x_hat, state = experiment.run(y, operator, x_true=x_true)

    assert x_hat.shape == x_true.shape
    assert len(state.history["iter"]) == int(cfg.max_iters) + 1
    assert "loss" in state.history and len(state.history["loss"]) == int(cfg.max_iters) + 1
    assert "psnr" in state.history and len(state.history["psnr"]) == int(cfg.max_iters) + 1
    assert "x_init" in state.metadata
    assert "x_hat" in state.metadata
