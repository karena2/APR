import argparse
import os

import deepinv as dinv
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepinv.physics.blur import gaussian_blur

from algorithms import (
    AlgoRLConfig,
    AlgorithmController,
    AlgorithmRLRollout,
    AlgorithmSwitcherPnP,
)

torch.serialization.add_safe_globals([AlgoRLConfig])
from utils import ImageDataset, get_dataloaders, set_seed


def _save_controller_checkpoint(controller, optimizer, args, epoch: int = None):
    """Persist controller/optimizer state, optionally tagging with the epoch number."""
    ckpt = {
        "controller_state_dict": controller.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": controller.config,
        "args": vars(args),
        "epoch": epoch,
    }
    base_path = args.rl_checkpoint
    root, ext = os.path.splitext(base_path)
    if epoch is not None:
        ckpt_path = f"{root}_epoch{epoch:04d}{ext or '.pth'}"
    else:
        ckpt_path = base_path
    ckpt_dir = os.path.dirname(ckpt_path) or "."
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(ckpt, ckpt_path)
    tag = f" epoch {epoch}" if epoch is not None else ""
    print(f"Saved controller{tag} to {ckpt_path}")


def build_blur_physics(n: int, sigma_noise: float, blur_sigma: float, grayscale: bool, device: torch.device):
    channels = 1 if grayscale else 3
    blur_filter = gaussian_blur(sigma=blur_sigma).to(device)
    if blur_filter.shape[1] == 1 and channels > 1:
        blur_filter = blur_filter.repeat(1, channels, 1, 1)
    physics = dinv.physics.BlurFFT(
        img_size=(channels, n, n),
        filter=blur_filter,
        device=device,
        noise_model=dinv.physics.GaussianNoise(sigma=sigma_noise),
    )
    return physics


def train_controller(
    switcher: AlgorithmSwitcherPnP,
    controller: AlgorithmController,
    trainloader,
    eval_loader,
    physics,
    args,
    device: torch.device,
):
    optimizer = torch.optim.Adam(controller.parameters(), lr=args.rl_lr)
    for ep in range(args.rl_episodes):
        pbar = tqdm(trainloader, desc=f"RL epoch {ep+1}", total=min(len(trainloader), args.rl_max_samples))
        for step_idx, x_batch in enumerate(pbar):
            if step_idx >= args.rl_max_samples:
                break
            x_batch = x_batch.to(device)
            y_batch = physics(x_batch)
            x0_batch = physics.A_adjoint(y_batch)
            rollout = AlgorithmRLRollout(device)
            switcher(
                x0_batch,
                y_batch,
                physics,
                mode="rl",
                controller=controller,
                rollout=rollout,
                gt=x_batch,
                deterministic=False,
                store_history=False,
            )
            stats = controller.update_policy(rollout, optimizer)
            pbar.set_postfix(
                loss=f"{stats['loss']:.4f}",
                policy=f"{stats['policy_loss']:.4f}",
                value=f"{stats['value_loss']:.4f}",
                entropy=f"{stats['entropy']:.4f}",
                kl=f"{stats['approx_kl']:.4f}",
                clip=f"{stats['clip_fraction']:.3f}",
            )
        pbar.close()
        evaluate_epoch_performance(switcher, eval_loader, physics, device, epoch=ep + 1)
        _save_controller_checkpoint(controller, optimizer, args, epoch=ep + 1)
    _save_controller_checkpoint(controller, optimizer, args)


def build_eval_loader(args):
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((args.n, args.n), antialias=True),
            transforms.Grayscale() if args.grayscale else transforms.Lambda(lambda x: x),
        ]
    )
    max_images = args.rl_eval_max_images if args.rl_eval_max_images > 0 else None
    dataset = ImageDataset(args.eval_dir, transform=eval_transform, max_images=max_images)
    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation images found in {args.eval_dir}.")
    return DataLoader(dataset, batch_size=1, shuffle=False)


def evaluate_epoch_performance(
    switcher: AlgorithmSwitcherPnP,
    eval_loader,
    physics,
    device: torch.device,
    epoch: int,
):
    psnr_metric = dinv.metric.PSNR()
    was_training = switcher.controller.training if switcher.controller is not None else False
    if switcher.controller is not None:
        switcher.controller.eval()

    pgd_scores = []
    rl_scores = []
    for x_eval in eval_loader:
        x_eval = x_eval.to(device)
        y = physics(x_eval)
        x0 = physics.A_adjoint(y)

        x_hat_pgd, _ = switcher(
            x0,
            y,
            physics,
            mode="fixed",
            fixed_algo="pgd",
            fixed_params={"alpha": switcher.default_alpha, "lambd": switcher.default_lambda, "rho": switcher.default_rho},
            store_history=False,
        )
        x_hat_rl, _ = switcher(
            x0,
            y,
            physics,
            mode="rl",
            controller=switcher.controller,
            rollout=None,
            gt=x_eval,
            deterministic=True,
            store_history=False,
        )
        pgd_scores.append(psnr_metric(torch.clamp(x_hat_pgd, 0.0, 1.0), x_eval).mean().item())
        rl_scores.append(psnr_metric(torch.clamp(x_hat_rl, 0.0, 1.0), x_eval).mean().item())

    if switcher.controller is not None and was_training:
        switcher.controller.train()

    pgd_mean = sum(pgd_scores) / max(len(pgd_scores), 1)
    rl_mean = sum(rl_scores) / max(len(rl_scores), 1)
    per_image = ", ".join(f"{score:.2f}" for score in rl_scores)
    print(
        f"Epoch {epoch} eval on {len(rl_scores)} images: "
        f"PGD mean={pgd_mean:.2f} dB | AlgorithmSwitcherPnP RL mean={rl_mean:.2f} dB | "
        f"RL per-image=[{per_image}]"
    )


def evaluate(switcher: AlgorithmSwitcherPnP, physics, args, device: torch.device):
    set5_loader = build_eval_loader(args)
    psnr_metric = dinv.metric.PSNR()

    results = []
    first_curve = None

    for idx_img, x_eval in enumerate(set5_loader):
        x_eval = x_eval.to(device)
        y = physics(x_eval)
        x0 = physics.A_adjoint(y)

        store_history = True
        history_stride = 1

        x_hat_pgd, x_hist_pgd = switcher(
            x0,
            y,
            physics,
            mode="fixed",
            fixed_algo="pgd",
            fixed_params={"alpha": switcher.default_alpha, "lambd": switcher.default_lambda, "rho": switcher.default_rho},
            store_history=store_history,
            history_stride=history_stride,
            store_on_cpu=True,
        )
        x_hat_rl, x_hist_rl, actions_rl = switcher(
            x0,
            y,
            physics,
            mode="rl",
            controller=switcher.controller,
            rollout=None,
            gt=x_eval,
            deterministic=True,
            store_history=store_history,
            history_stride=history_stride,
            store_on_cpu=True,
            return_actions=True,
        )

        res_img = {
            "pgd": psnr_metric(x_hat_pgd, x_eval).mean().item(),
            "rl": psnr_metric(x_hat_rl, x_eval).mean().item(),
        }
        results.append(res_img)

        if store_history:
            x_eval_cpu = x_eval.cpu()
            psnr_pgd = [psnr_metric(x_k.to(x_eval_cpu.device), x_eval_cpu).mean().item() for x_k in x_hist_pgd]
            psnr_rl = [psnr_metric(x_k.to(x_eval_cpu.device), x_eval_cpu).mean().item() for x_k in x_hist_rl]
            if first_curve is None:
                first_curve = {"pgd": psnr_pgd, "rl": psnr_rl}

            steps = [a["step"] for a in actions_rl]
            algo_ids = [a["algo_idx"] for a in actions_rl]
            alphas = [a["alpha"] for a in actions_rl]
            lambdas = [a["lambda"] for a in actions_rl]
            rhos = [a["rho"] for a in actions_rl]

            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
            axes[0].plot(range(len(psnr_rl)), psnr_rl, label="PSNR (RL)")
            axes[0].plot(range(len(psnr_pgd)), psnr_pgd, label="PSNR (PGD)", linestyle="--")
            axes[0].set_ylabel("PSNR (dB)")
            axes[0].grid(True)
            axes[0].legend()

            axes[1].plot(steps, algo_ids, marker="o")
            axes[1].set_yticks(range(len(switcher.algo_names)))
            axes[1].set_yticklabels(switcher.algo_names)
            axes[1].set_ylabel("Selected iterator")
            axes[1].grid(True, axis="x")

            axes[2].plot(steps, alphas, label="alpha (step)")
            axes[2].plot(steps, lambdas, label="lambda (reg)")
            axes[2].plot(steps, rhos, label="rho (relax)")
            axes[2].set_yscale("log")
            axes[2].set_ylabel("Hyperparameters (log)")
            axes[2].set_xlabel("Iteration")
            axes[2].legend()
            axes[2].grid(True)

            fig.suptitle(f"Convergence and choices - Set5 image {idx_img+1}")
            os.makedirs("figures_results", exist_ok=True)
            fig.savefig(f"figures_results/rl_selection_deblur_image{idx_img+1}.png", bbox_inches="tight")
            plt.close(fig)

    print("PSNR per Set5 image (deblurring):")
    for idx_img, res in enumerate(results):
        print(f"Image {idx_img+1}: PGD={res['pgd']:.2f} | RL={res['rl']:.2f}")

    if first_curve is not None:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(first_curve["pgd"])
        plt.plot(first_curve["rl"])
        plt.legend(["PGD baseline", "RL algo selector"])
        plt.xlabel("Iteration")
        plt.ylabel("PSNR")
        plt.title("PSNR vs iteration (first Set5 image, deblurring)")
        plt.grid()
        os.makedirs("figures_results", exist_ok=True)
        plt.savefig(f"figures_results/rl_algo_selector_deblur_cr{args.cr}_sigma{args.sigma}.png")
        plt.close()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    set_seed(seed=0)

    physics = build_blur_physics(args.n, args.sigma, args.blur_sigma, args.grayscale, device)

    trainloader, _ = get_dataloaders(args)
    x_init = next(iter(trainloader)).to(device)
    y_init = physics(x_init)

    data_fidelity = dinv.optim.L2()
    denoiser = dinv.models.DnCNN(device=device, pretrained="download_lipschitz")
    prior = dinv.optim.PnP(denoiser=denoiser)

    stepsize = 0.1 / physics.compute_norm(physics.A_adjoint(y_init), tol=1e-3).item()
    base_lambda = args.lambd
    cfg = AlgoRLConfig(
        alpha_min=max(1e-5, stepsize * 0.1),
        alpha_max=stepsize * 5,
        lambda_min=base_lambda * 0.2,
        lambda_max=base_lambda * 5,
        rho_min=1e-3,
        rho_max=1.5,
        iter_cost=args.rl_iter_cost,
        convergence_weight=args.rl_conv_coef,
        reward_type="psnr",
        terminal_weight=args.rl_terminal_weight,
        discount=args.rl_discount,
        entropy_beta=args.rl_entropy_beta,
        value_coef=args.rl_value_coef,
        gae_lambda=args.rl_gae_lambda,
        ppo_clip=args.rl_ppo_clip,
        ppo_epochs=args.rl_ppo_epochs,
        ppo_minibatch_size=args.rl_ppo_minibatch_size,
        max_grad_norm=args.rl_max_grad_norm,
        target_kl=args.rl_target_kl,
    )
    controller = AlgorithmController(algo_names=list(AlgorithmSwitcherPnP.DEFAULT_ALGOS), config=cfg, device=device)
    switcher = AlgorithmSwitcherPnP(
        data_fidelity=data_fidelity,
        prior_pnp=prior,
        max_iter=args.max_iter,
        base_stepsize=stepsize,
        base_lambda=base_lambda,
        base_rho=args.base_rho,
        controller=controller,
        config=cfg,
    )

    if os.path.isfile(args.rl_checkpoint):
        ckpt = torch.load(args.rl_checkpoint, map_location=device, weights_only=False)
        missing, unexpected = controller.load_state_dict(ckpt.get("controller_state_dict", {}), strict=False)
        if missing or unexpected:
            print(f"Loaded controller with missing={missing} unexpected={unexpected}")

    eval_loader = build_eval_loader(args)
    if args.rl_episodes > 0 and not args.eval_only:
        train_controller(switcher, controller, trainloader, eval_loader, physics, args, device)

    evaluate(switcher, physics, args, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL selection over deepinv optim iterators for Gaussian deblurring with PnP DnCNN.")
    parser.add_argument("--cr", type=float, default=1.0, help="Unused for deblurring, kept for compatibility.")
    parser.add_argument("--n", type=int, default=128, help="Image size n x n.")
    parser.add_argument("--sigma", type=float, default=0.0, help="Gaussian noise level added to the blurred measurements.")
    parser.add_argument("--dataset", type=str, default="places", help="Dataset (celeba, mnist, fashionmnist, cifar10, div2k).")
    parser.add_argument("--train_dir", type=str, default=None, help="Optional local/image directory for custom Places training images.")
    parser.add_argument("--test_dir", type=str, default=None, help="Optional local/image directory for custom Places test images.")
    parser.add_argument("--batch_size", type=int, default=900, help="Batch size.")
    parser.add_argument("--grayscale", action="store_true", help="Use grayscale images.")
    parser.add_argument("--max_iter", type=int, default=500, help="Iterations per reconstruction.")
    parser.add_argument("--lambd", type=float, default=0.01, help="Base regularization weight for PnP denoiser.")
    parser.add_argument("--base_rho", type=float, default=0.9, help="Base relaxation for splitting methods.")
    parser.add_argument("--blur_sigma", type=float, default=3.0, help="Gaussian blur sigma (pixels).")
    parser.add_argument("--rl_episodes", type=int, default=10, help="Number of RL training epochs.")
    parser.add_argument("--rl_lr", type=float, default=1e-5, help="RL learning rate.")
    parser.add_argument("--rl_max_samples", type=int, default=5000, help="Max samples per RL epoch.")
    parser.add_argument("--rl_iter_cost", type=float, default=0.0, help="Per-iteration penalty in reward.")
    parser.add_argument("--rl_conv_coef", type=float, default=1.0, help="Weight on convergence penalty.")
    parser.add_argument("--rl_terminal_weight", type=float, default=1.0, help="Terminal PSNR weight.")
    parser.add_argument("--rl_discount", type=float, default=0.95, help="Discount factor.")
    parser.add_argument("--rl_entropy_beta", type=float, default=1e-3, help="Entropy regularization.")
    parser.add_argument("--rl_value_coef", type=float, default=0.5, help="Value loss weight.")
    parser.add_argument("--rl_gae_lambda", type=float, default=0.95, help="GAE lambda used by PPO.")
    parser.add_argument("--rl_ppo_clip", type=float, default=0.2, help="PPO clipped surrogate epsilon.")
    parser.add_argument("--rl_ppo_epochs", type=int, default=4, help="PPO optimization epochs per collected rollout.")
    parser.add_argument("--rl_ppo_minibatch_size", type=int, default=256, help="PPO minibatch size within each rollout.")
    parser.add_argument("--rl_max_grad_norm", type=float, default=0.5, help="Gradient clipping norm for PPO updates.")
    parser.add_argument("--rl_target_kl", type=float, default=0.03, help="Early-stop PPO epochs when approximate KL exceeds this value.")
    parser.add_argument("--rl_checkpoint", type=str, default="results/rl_algo_selector_deblur.pth", help="Controller checkpoint path.")
    parser.add_argument("--eval_only", action="store_true", help="Skip RL training.")
    parser.add_argument("--debug", action="store_true", help="Load only a small debug subset (20 images).")
    parser.add_argument("--eval_dir", type=str, default=r"C:\Roman\datasets\places\plot", help="Directory of evaluation images (e.g., Set5).")
    parser.add_argument("--rl_eval_max_images", type=int, default=0, help="Max eval_dir images to evaluate after each RL epoch. Use 0 for all images.")
    args = parser.parse_args()

    main(args)
