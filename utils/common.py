from __future__ import annotations

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def to_complex(img: torch.Tensor, phase_mode: str = "signed_pi") -> torch.Tensor:
    """Map a real image in [0, 1] to a unit-modulus complex phase image."""
    if phase_mode == "signed_pi":
        phase = (2.0 * torch.pi * img) - torch.pi
    elif phase_mode == "zero_to_2pi":
        phase = 2.0 * torch.pi * img
    elif phase_mode == "unit_interval":
        phase = img
    else:
        raise ValueError(
            f"Unknown phase_mode: {phase_mode}. "
            "Expected one of {'signed_pi', 'zero_to_2pi', 'unit_interval'}."
        )
    return torch.exp(1j * phase)


def get_dataset(
    dataset: str,
    data_path: str,
    batch_size: int,
    im_size: tuple,
    validation_size: float,
    complexify: bool = False,
    force_gray: bool = False,
    phase_mode: str = "signed_pi",
):
    assert len(im_size) == 2, "im_size must be a tuple (H, W)"

    dataset_registry = {
        "MNIST": (datasets.MNIST, 1, 10),
        "FashionMNIST": (datasets.FashionMNIST, 1, 10),
        "STL10": (datasets.STL10, 3, 10),
        "CIFAR10": (datasets.CIFAR10, 3, 10),
        "CIFAR100": (datasets.CIFAR100, 3, 100),
    }
    if dataset not in dataset_registry:
        raise ValueError(f"Unknown dataset: {dataset}")

    dataset_class, channels, num_classes = dataset_registry[dataset]

    transform_list = []
    if force_gray:
        transform_list.append(transforms.Grayscale(num_output_channels=1))
        channels = 1
    transform_list.extend([transforms.Resize(im_size), transforms.ToTensor()])
    if complexify:
        transform_list.append(
            transforms.Lambda(lambda img: to_complex(img, phase_mode=phase_mode))
        )
    transform = transforms.Compose(transform_list)

    if dataset == "STL10":
        dst_train = dataset_class(data_path, split="train", download=True, transform=transform)
        dst_test = dataset_class(data_path, split="test", download=True, transform=transform)
    else:
        dst_train = dataset_class(data_path, train=True, download=True, transform=transform)
        dst_test = dataset_class(data_path, train=False, download=True, transform=transform)

    n_total = len(dst_train)
    n_val = int(validation_size * n_total)
    n_train = n_total - n_val
    train_sample, val_sample = random_split(dst_train, [n_train, n_val])

    class_names = getattr(dst_train, "classes", [str(c) for c in range(num_classes)])

    trainloader = DataLoader(train_sample, batch_size=batch_size, shuffle=True, drop_last=True)
    valloader = DataLoader(val_sample, batch_size=batch_size, shuffle=False, drop_last=True)
    testloader = DataLoader(dst_test, batch_size=batch_size, shuffle=False, drop_last=True)

    return channels, im_size, num_classes, class_names, dst_train, dst_test, testloader, trainloader, valloader


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + torch.pi, 2.0 * torch.pi) - torch.pi


def phase_psnr(
    xh: torch.Tensor,
    xt: torch.Tensor,
    reduce: str = "mean",
    return_aligned: bool = False,
    return_error: bool = False,
):
    """Phase PSNR after global-phase alignment."""
    if xh.ndim == 1:
        xh = xh.unsqueeze(0)
        xt = xt.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False

    bsz = xh.shape[0]
    xh_flat = xh.reshape(bsz, -1)
    xt_flat = xt.reshape(bsz, -1)

    num = torch.sum(torch.conj(xt_flat) * xh_flat, dim=1)
    phi = torch.angle(num)
    rot = torch.exp(-1j * phi)[:, None]
    xh_al_flat = xh_flat * rot

    err = torch.angle(xh_al_flat) - torch.angle(xt_flat)
    err = wrap_to_pi(err)
    mse = torch.mean(err**2, dim=1) + 1e-15
    psnr_vec = 10.0 * torch.log10((torch.pi**2) / mse)

    if reduce == "none":
        psnr_out = psnr_vec
    elif reduce == "sum":
        psnr_out = psnr_vec.sum()
    else:
        psnr_out = psnr_vec.mean()

    if not (return_aligned or return_error):
        if squeeze_out and reduce != "none" and isinstance(psnr_out, torch.Tensor):
            return psnr_out.item()
        return psnr_out

    aligned = None
    if return_aligned:
        aligned = xh_al_flat.reshape_as(xh)
        if squeeze_out:
            aligned = aligned.squeeze(0)

    err_out = None
    if return_error:
        err_out = err.reshape_as(xh)
        if squeeze_out:
            err_out = err_out.squeeze(0)

    if squeeze_out and reduce != "none" and isinstance(psnr_out, torch.Tensor) and psnr_out.numel() == 1:
        psnr_out = psnr_out.item()

    return psnr_out, aligned, err_out


def global_phase_psnr(
    xh: torch.Tensor,
    xt: torch.Tensor,
    reduce: str = "mean",
    return_aligned: bool = False,
    return_error: bool = False,
):
    return phase_psnr(
        xh=xh,
        xt=xt,
        reduce=reduce,
        return_aligned=return_aligned,
        return_error=return_error,
    )


def get_dtypes(precision: int):
    if precision == 64:
        return torch.float64, torch.complex128
    if precision == 32:
        return torch.float32, torch.complex64
    raise ValueError("precision must be 32 or 64")


def fft2c(z: torch.Tensor) -> torch.Tensor:
    """Centered, unitary FFT2."""
    n = z.shape[-2] * z.shape[-1]
    scale = torch.sqrt(torch.tensor(float(n), dtype=z.real.dtype, device=z.device))
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(z, dim=(-2, -1)), dim=(-2, -1)),
        dim=(-2, -1),
    ) / scale


def ifft2c(z: torch.Tensor) -> torch.Tensor:
    """Centered, unitary IFFT2."""
    n = z.shape[-2] * z.shape[-1]
    scale = torch.sqrt(torch.tensor(float(n), dtype=z.real.dtype, device=z.device))
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(z, dim=(-2, -1)), dim=(-2, -1)),
        dim=(-2, -1),
    ) * scale


def gen_random_gaussian_masks(
    rng: torch.Generator,
    n: int,
    snapshots: int,
    dtype,
    device,
    scale: bool = True,
) -> torch.Tensor:
    c = torch.randn((snapshots, n, n), generator=rng, dtype=dtype, device=device)
    if scale:
        max_per_mask = c.abs().amax(dim=(1, 2), keepdim=True) + 1e-12
        c = c * (torch.pi / max_per_mask) * 0.9
    return c


def add_awgn_from_snr(
    signal: torch.Tensor,
    snr_db: float | None,
    eps: float = 1e-12,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Add Gaussian noise to target SNR (dB); no-op if snr_db is None/<=0."""
    if snr_db is None or snr_db <= 0 or torch.isinf(torch.tensor(snr_db)):
        return signal
    signal_power = torch.mean(signal * signal)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = torch.sqrt(noise_power.clamp_min(eps))
    noise = torch.randn(signal.shape, generator=rng, dtype=signal.dtype, device=signal.device)
    return signal + noise * noise_std
