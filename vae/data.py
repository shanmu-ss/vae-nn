"""
Dataset loaders.

Two datasets, matching the paper:
    * MNIST          — binarised, 28x28 -> 784-dim float in {0, 1}
    * Frey Face      — 28x20 -> 560-dim float in [0, 1]
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------
class _BinarizedFlatten:
    """
    Transform: PIL image -> flat tensor, optionally Bernoulli-sampled to {0,1}.

    The paper uses *statically* binarised MNIST. We binarise once per epoch
    by thresholding the [0,1] pixel values at 0.5 — the standard simple
    approach. (An alternative is to Bernoulli-sample each pixel; that's
    "dynamically binarised" MNIST, which works too.)
    """

    def __init__(self, binarize: bool = True) -> None:
        self.binarize = binarize
        self._to_tensor = transforms.ToTensor()

    def __call__(self, img) -> torch.Tensor:
        x = self._to_tensor(img).view(-1)  # (784,) in [0, 1]
        if self.binarize:
            x = (x > 0.5).float()
        return x


def build_mnist_loaders(
    data_dir: str | os.PathLike,
    batch_size: int = 100,
    binarize: bool = True,
    num_workers: int = 2,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader). The val split is carved
    out of the training set deterministically using `seed`.
    """
    transform = _BinarizedFlatten(binarize=binarize)

    full_train = datasets.MNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test = datasets.MNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )

    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    g = torch.Generator().manual_seed(seed)
    train, val = random_split(full_train, [n_train, n_val], generator=g)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train, shuffle=True, drop_last=True, **common),
        DataLoader(val, shuffle=False, **common),
        DataLoader(test, shuffle=False, **common),
    )


# ---------------------------------------------------------------------------
# Frey Face
# ---------------------------------------------------------------------------
_FREY_URL = "https://cs.nyu.edu/~roweis/data/frey_rawface.mat"


def _maybe_download_frey(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "frey_rawface.mat"
    if not target.exists():
        urlretrieve(_FREY_URL, target)
    return target


def _load_frey_array(data_dir: str | os.PathLike) -> np.ndarray:
    """
    Loads the Frey Face data as a (N, 560) float32 array in [0, 1].

    The .mat file ships as uint8 28x20 frames in a (560, N) matrix.
    """
    from scipy.io import loadmat

    path = _maybe_download_frey(Path(data_dir))
    mat = loadmat(str(path))
    raw = mat["ff"].T.astype(np.float32) / 255.0  # -> (N, 560), in [0, 1]
    return raw


def build_frey_loaders(
    data_dir: str | os.PathLike,
    batch_size: int = 100,
    num_workers: int = 2,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    arr = _load_frey_array(data_dir)
    tensor = torch.from_numpy(arr)
    ds = TensorDataset(tensor)

    n = len(ds)
    n_test = int(n * test_fraction)
    n_val = int(n * val_fraction)
    n_train = n - n_val - n_test
    g = torch.Generator().manual_seed(seed)
    train, val, test = random_split(ds, [n_train, n_val, n_test], generator=g)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train, shuffle=True, drop_last=True, **common),
        DataLoader(val, shuffle=False, **common),
        DataLoader(test, shuffle=False, **common),
    )


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------
def build_loaders(cfg: dict, seed: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
    name = cfg["dataset"].lower()
    if name == "mnist":
        return build_mnist_loaders(
            data_dir=cfg["data_dir"],
            batch_size=cfg["batch_size"],
            binarize=cfg.get("binarize", True),
            num_workers=cfg.get("num_workers", 2),
            seed=seed,
        )
    if name == "frey":
        return build_frey_loaders(
            data_dir=cfg["data_dir"],
            batch_size=cfg["batch_size"],
            num_workers=cfg.get("num_workers", 2),
            seed=seed,
        )
    raise ValueError(f"Unknown dataset: {name!r}")


def unpack_batch(batch) -> torch.Tensor:
    """
    Both loaders deliver tensors but with slightly different shapes:
      * MNIST (TorchVision): (x, y) — we want x, already (B, 784) by transform
      * Frey  (TensorDataset): (x,)  — already (B, 560)
    """
    if isinstance(batch, (tuple, list)):
        return batch[0]
    return batch
