import argparse
from typing import Callable, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from utils import (
    add_awgn_from_snr,
    collect_phase_only_from_loader,
    dct2_lowfreq_basis,
    fft2c,
    fisher_update_c1_dataset,
    gen_mask_from_basis,
    get_dataset,
    get_dtypes,
    ifft2c,
    phase_psnr,
    wrap_to_pi,
)


class Y1FourierSensing:
    """y1-only Fourier sensing model with multiple phase masks."""

    def __init__(self, c1_imgs: torch.Tensor, dtype, cdtype, device: torch.device):
        self.c1_imgs = c1_imgs.to(device=device, dtype=dtype)
        self.dtype = dtype
        self.cdtype = cdtype
        self.device = device
        self.s1, self.n, _ = self.c1_imgs.shape
        self.phase = torch.exp(1j * self.c1_imgs.to(cdtype)).unsqueeze(0)
        self.phase_conj = self.phase.conj()

    def measure(self, x: torch.Tensor, snr_db: float | None = None) -> torch.Tensor:
        """Forward sensing: y1 = |F(exp(i*c1) * x)|^2."""
        bsz = x.shape[0]
        x_img = x.reshape(bsz, 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)
        u1 = fft2c(x_img * self.phase)
        y1 = (u1.abs() ** 2).to(self.dtype)
        return add_awgn_from_snr(y1, snr_db)

    def gradient(self, x: torch.Tensor, y1: torch.Tensor) -> torch.Tensor:
        """
        Wirtinger gradient term in x-domain for y1 data term:
        g = E_s[exp(-i*c1_s) * ifft((|u_s|^2 - y_s) * u_s)].
        """
        bsz = x.shape[0]
        x_img = x.reshape(bsz, 1, self.n, self.n)
        u1 = fft2c(x_img * self.phase)
        e1 = (u1.conj() * u1).real - y1
        tmp = ifft2c(e1.to(self.cdtype) * u1)
        return (self.phase_conj * tmp).mean(dim=1).reshape(bsz, -1)


PhaseUpdateFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float, Dict[str, torch.Tensor]],
    Tuple[torch.Tensor, Dict[str, torch.Tensor]],
]


def pwgd_update(
    phi: torch.Tensor,
    x: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    state: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Baseline projected Wirtinger phase update."""
    phase_grad = (grad * x.conj()).imag
    phi = wrap_to_pi(phi - lr * phase_grad)
    return phi, state


def normalized_update(
    phi: torch.Tensor,
    x: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    state: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Scale-invariant phase update to reduce sensitivity to gradient magnitude."""
    phase_grad = (grad * x.conj()).imag
    scale = phase_grad.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    phi = wrap_to_pi(phi - lr * (phase_grad / scale))
    return phi, state


def momentum_update(
    phi: torch.Tensor,
    x: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    state: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Momentum update that is still independent from the sensing operator."""
    beta = 0.9
    phase_grad = (grad * x.conj()).imag
    velocity = state.get("velocity")
    if velocity is None:
        velocity = torch.zeros_like(phi)
    velocity = beta * velocity + (1.0 - beta) * phase_grad
    phi = wrap_to_pi(phi - lr * velocity)
    state["velocity"] = velocity
    return phi, state


RECON_METHODS: Dict[str, PhaseUpdateFn] = {
    "pwgd": pwgd_update,
    "normalized": normalized_update,
    "momentum": momentum_update,
}


def reconstruct_phase_only(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    method_fn: PhaseUpdateFn,
    iters: int = 600,
    lr: float = 0.05,
    x0: torch.Tensor | None = None,
    log_stride: int = 0,
    x_true: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Generic reconstruction loop decoupled from sensing:
      - sensing provides gradient(x, y)
      - method_fn defines update(phi, x, grad, lr, state)
    """
    bsz, _, n, _ = y1.shape
    n2 = n * n
    dtype = y1.dtype
    cdtype = sensing.cdtype
    device = y1.device

    if x0 is None:
        phi = torch.zeros(bsz, n2, dtype=dtype, device=device)
        x = torch.exp(1j * phi.to(cdtype))
    else:
        x = (x0 / (x0.abs() + 1e-12)).to(device=device, dtype=cdtype).reshape(bsz, n2)
        phi = torch.angle(x).to(dtype=dtype)

    state: Dict[str, torch.Tensor] = {}
    for it in range(iters):
        grad = sensing.gradient(x, y1)
        phi, state = method_fn(phi, x, grad, lr, state)
        x = torch.exp(1j * phi.to(cdtype))

        if x_true is not None and log_stride > 0 and ((it + 1) % log_stride == 0 or it == iters - 1):
            phase_psnr(x, x_true.reshape(bsz, n2), reduce="mean", return_aligned=True)

    return x


def build_argparser():
    parser = argparse.ArgumentParser(description="Y1-only phase retrieval on STL10 96x96 with Fisher masks.")
    parser.add_argument("--dataset", type=str, default="STL10", choices=["STL10"])
    parser.add_argument("--n", type=int, default=96, help="Image side length. STL10 config uses 96.")
    parser.add_argument("--snap-y1", type=int, default=3, help="Number of y1 phase masks.")
    parser.add_argument("--kx", type=int, default=8, help="DCT subspace size in x for mask design.")
    parser.add_argument("--ky", type=int, default=8, help="DCT subspace size in y for mask design.")
    parser.add_argument("--fisher-steps", type=int, default=120, help="Fisher update steps.")
    parser.add_argument("--fisher-lr", type=float, default=0.05, help="Fisher update learning rate.")
    parser.add_argument("--fisher-smooth", type=float, default=0.8, help="Gaussian smoothing in Fisher update.")
    parser.add_argument("--recon-iters", type=int, default=600, help="Reconstruction iterations.")
    parser.add_argument("--recon-lr", type=float, default=0.05, help="Reconstruction step size.")
    parser.add_argument("--recon-method", type=str, default="pwgd", choices=sorted(RECON_METHODS.keys()))
    parser.add_argument("--snr-db", type=float, default=30.0, help="Measurement SNR for y1.")
    parser.add_argument("--log-stride", type=int, default=100, help="Stride for optional recon PSNR tracking.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=20000, help="STL10 train samples used for Fisher.")
    parser.add_argument("--n-test", type=int, default=5000, help="STL10 test samples used for evaluation.")
    parser.add_argument("--data-dir", type=str, default="./data")
    return parser


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(args.precision)

    print(f"Dataset: {args.dataset} | n={args.n} | method={args.recon_method}")
    _, _, _, _, _, _, testloader, trainloader, _ = get_dataset(
        args.dataset,
        args.data_dir,
        args.batch_size,
        (args.n, args.n),
        validation_size=0.1,
        complexify=True,
        force_gray=True,
    )

    train_x = collect_phase_only_from_loader(trainloader, args.n_train, "cpu", cdtype)
    test_x = collect_phase_only_from_loader(testloader, args.n_test, "cpu", cdtype)

    basis = dct2_lowfreq_basis(args.n, args.kx, args.ky, dtype, device)
    g = torch.Generator(device=device)
    g.manual_seed(args.seed)
    c1_init = gen_mask_from_basis(basis, g, args.n, args.snap_y1, dtype).to(device=device, dtype=dtype)

    print("Designing y1 masks with Fisher surrogate...")
    c1 = fisher_update_c1_dataset(
        c1_init,
        train_x,
        steps=args.fisher_steps,
        lr=args.fisher_lr,
        sigma=args.fisher_smooth,
        batch_size=args.batch_size,
    )
    sensing = Y1FourierSensing(c1, dtype, cdtype, device)

    method_fn = RECON_METHODS[args.recon_method]
    test_ds = TensorDataset(test_x)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    total_psnr = 0.0
    total_count = 0

    pbar = tqdm(test_dl, desc="Testing", leave=False)
    for (xb,) in pbar:
        xb = xb.to(device=device, dtype=cdtype)
        bsz = xb.shape[0]
        y1 = sensing.measure(xb, snr_db=args.snr_db)
        xh = reconstruct_phase_only(
            y1,
            sensing,
            method_fn=method_fn,
            iters=args.recon_iters,
            lr=args.recon_lr,
            log_stride=args.log_stride,
            x_true=xb.reshape(bsz, args.n * args.n),
        )

        psnr_batch, _, err = phase_psnr(
            xh,
            xb.reshape(bsz, args.n * args.n),
            reduce="mean",
            return_aligned=True,
            return_error=True,
        )
        psnr_batch_f = float(psnr_batch)
        mse_phase = float((err ** 2).mean().item())
        total_psnr += psnr_batch_f * bsz
        total_count += bsz
        pbar.set_postfix(psnr=f"{psnr_batch_f:.2f}", mse=f"{mse_phase:.3e}")

    avg_psnr = total_psnr / max(total_count, 1)
    print(f"{args.dataset} phase PSNR: {avg_psnr:.2f} dB")


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
