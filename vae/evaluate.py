"""
Evaluation utilities — reproducing paper figures.

    * Test-set ELBO (the headline number in Fig. 2 of the paper)
    * Sample grid: x ~ p_theta(x) for qualitative inspection
    * Learned 2D manifold (paper Fig. 4) — only meaningful when latent_dim == 2
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from vae.data import unpack_batch
from vae.losses import sgvb_loss
from vae.model import VAE


@torch.no_grad()
def test_elbo(model: VAE, loader: DataLoader, device: torch.device) -> dict:
    """Compute mean test-set ELBO and its components."""
    model.eval()
    n = 0
    elbo_sum = kl_sum = recon_sum = 0.0
    for batch in loader:
        x = unpack_batch(batch).to(device)
        out = model(x)
        _, metrics = sgvb_loss(
            x=x,
            mu=out["mu"],
            log_var=out["log_var"],
            decoder_out=out["decoder_out"],
            decoder_type=model.cfg.decoder_type,
        )
        bs = x.size(0)
        elbo_sum += float(metrics["elbo"]) * bs
        kl_sum += float(metrics["kl"]) * bs
        recon_sum += float(metrics["recon"]) * bs
        n += bs
    return {"elbo": elbo_sum / n, "kl": kl_sum / n, "recon": recon_sum / n}


@torch.no_grad()
def sample_grid(
    model: VAE,
    n_rows: int,
    n_cols: int,
    image_shape: tuple[int, int],
    device: torch.device,
    out_path: Optional[Path] = None,
):
    """
    Draw `n_rows * n_cols` ancestral samples from the model and tile them.

    image_shape: (H, W) of one sample (e.g. (28, 28) for MNIST, (28, 20) for Frey)
    """
    import matplotlib.pyplot as plt

    n = n_rows * n_cols
    samples = model.sample(n, device=device).cpu().numpy()
    H, W = image_shape

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols, n_rows))
    for i, ax in enumerate(axes.flat):
        ax.imshow(samples[i].reshape(H, W), cmap="gray")
        ax.axis("off")
    fig.suptitle("Ancestral samples  x ~ p_theta(x)")
    plt.tight_layout()
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


@torch.no_grad()
def plot_manifold(
    model: VAE,
    image_shape: tuple[int, int],
    device: torch.device,
    grid_size: int = 20,
    span: float = 3.0,
    out_path: Optional[Path] = None,
):
    """
    Reproduce Figure 4 of the paper: the learned 2D manifold for Nz = 2.

    Sweep z over a regular grid in [-span, span]^2, decode each point, and
    tile the resulting images. Only valid when latent_dim == 2.
    """
    if model.cfg.latent_dim != 2:
        raise ValueError(
            f"plot_manifold requires latent_dim == 2, got {model.cfg.latent_dim}."
        )

    import matplotlib.pyplot as plt
    from scipy.stats import norm

    H, W = image_shape
    # Quantile sweep: paper notes that uniform-in-quantile is most informative
    # because it accounts for the N(0, I) prior density. Linear in [-span, span]
    # also works; we offer both.
    grid = norm.ppf(np.linspace(0.05, 0.95, grid_size))

    canvas = np.zeros((H * grid_size, W * grid_size), dtype=np.float32)
    for i, zi in enumerate(grid):
        z_row = torch.tensor(
            [[float(zi), float(zj)] for zj in grid],
            dtype=torch.float32,
            device=device,
        )
        out = model.decoder(z_row)
        if model.cfg.decoder_type == "bernoulli":
            imgs = torch.sigmoid(out).cpu().numpy()
        else:
            mu_x, _ = out
            imgs = mu_x.cpu().numpy()
        for j, img in enumerate(imgs):
            canvas[
                i * H : (i + 1) * H,
                j * W : (j + 1) * W,
            ] = img.reshape(H, W)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas, cmap="gray")
    ax.set_title("Learned 2D manifold (paper Fig. 4)")
    ax.axis("off")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig
