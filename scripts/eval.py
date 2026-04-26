"""
Evaluation entry point.

Usage:
    python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from vae.data import build_loaders
from vae.evaluate import plot_manifold, sample_grid, test_elbo
from vae.model import VAE, VAEConfig
from vae.utils import get_device, load_config, set_global_seed, setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate paper-faithful VAE")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument(
        "--manifold",
        action="store_true",
        help="Plot the 2D learned manifold (requires latent_dim=2 in config)",
    )
    p.add_argument("--num_samples", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["experiment"]["out_dir"])
    logger = setup_logger(out_dir, name=cfg["experiment"]["name"] + "_eval")
    set_global_seed(int(cfg["experiment"]["seed"]))
    device = get_device()

    _, _, test_loader = build_loaders(cfg["data"], seed=int(cfg["experiment"]["seed"]))

    model_cfg = VAEConfig(
        input_dim=int(cfg["model"]["input_dim"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        decoder_type=str(cfg["model"]["decoder_type"]),
        activation=str(cfg["model"].get("activation", "tanh")),
    )
    model = VAE(model_cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    logger.info("Loaded %s", args.ckpt)

    metrics = test_elbo(model, test_loader, device)
    logger.info(
        "TEST  ELBO=%.4f  KL=%.4f  recon=%.4f",
        metrics["elbo"], metrics["kl"], metrics["recon"],
    )

    image_shape = (28, 28) if cfg["data"]["dataset"] == "mnist" else (28, 20)

    sample_grid(
        model,
        n_rows=8,
        n_cols=args.num_samples // 8,
        image_shape=image_shape,
        device=device,
        out_path=out_dir / "samples.png",
    )
    logger.info("Saved sample grid -> %s", out_dir / "samples.png")

    if args.manifold:
        plot_manifold(
            model,
            image_shape=image_shape,
            device=device,
            out_path=out_dir / "manifold.png",
        )
        logger.info("Saved manifold -> %s", out_dir / "manifold.png")


if __name__ == "__main__":
    main()
