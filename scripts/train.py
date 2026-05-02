"""
Training entry point.

Usage:
    python -m scripts.train --config configs/mnist.yaml
    python -m scripts.train --config configs/frey.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from vae.data import build_loaders
from vae.model import VAE, VAEConfig
from vae.trainer import Trainer
from vae.utils import (
    count_parameters,
    get_device,
    load_config,
    set_global_seed,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train paper-faithful VAE")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    p.add_argument("--out_dir", type=str, default=None, help="Override output dir")
    p.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Override dataset directory (e.g. for Azure ML mounted inputs)",
    )
    p.add_argument(
        "--mlflow",
        action="store_true",
        help="Enable MLflow tracking (requires `pip install mlflow`)",
    )
    p.add_argument(
        "--mlflow_experiment",
        type=str,
        default="vae_paper",
        help="MLflow experiment name (default: vae_paper)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    out_dir = Path(args.out_dir or cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Allow Azure ML / SageMaker / any external orchestrator to inject the
    # dataset path without editing the YAML. CLI > env var > YAML default.
    if args.data_dir:
        cfg["data"]["data_dir"] = args.data_dir
    elif "AZUREML_DATA_DIR" in __import__("os").environ:
        cfg["data"]["data_dir"] = __import__("os").environ["AZUREML_DATA_DIR"]
    logger = setup_logger(out_dir, name=cfg["experiment"]["name"])

    seed = int(cfg["experiment"]["seed"])
    set_global_seed(seed)

    device = get_device()
    logger.info("Device: %s", device)
    logger.info("Config: %s", cfg)

    train_loader, val_loader, test_loader = build_loaders(cfg["data"], seed=seed)
    logger.info(
        "Data: train=%d  val=%d  test=%d  batch=%d",
        len(train_loader.dataset),  # type: ignore[arg-type]
        len(val_loader.dataset),    # type: ignore[arg-type]
        len(test_loader.dataset),   # type: ignore[arg-type]
        cfg["data"]["batch_size"],
    )

    model_cfg = VAEConfig(
        input_dim=int(cfg["model"]["input_dim"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        decoder_type=str(cfg["model"]["decoder_type"]),
        activation=str(cfg["model"].get("activation", "tanh")),
        init_std=float(cfg["model"].get("init_std", 0.01)),
    )
    model = VAE(model_cfg)
    logger.info("Model: %s", model_cfg)
    logger.info("Trainable parameters: %d", count_parameters(model))

    from vae.tracking import MLflowTracker
    tracker = MLflowTracker(
        enabled=args.mlflow,
        experiment=args.mlflow_experiment,
    )
    if args.mlflow and not tracker.enabled:
        logger.warning(
            "--mlflow passed but mlflow is not installed; tracking disabled. "
            "Install with: pip install mlflow"
        )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        out_dir=out_dir,
        logger=logger,
        tracker=tracker,
    )

    with tracker.run(run_name=cfg["experiment"]["name"]):
        tracker.log_params(cfg)
        trainer.fit()

        # Final test-set ELBO using best checkpoint
        from vae.evaluate import test_elbo
        import torch

        best_path = out_dir / "best.pt"
        if best_path.exists():
            ckpt = torch.load(best_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            logger.info("Loaded best checkpoint for final test eval")
        test_metrics = test_elbo(model, test_loader, device)
        logger.info(
            "TEST  ELBO=%.4f  KL=%.4f  recon=%.4f",
            test_metrics["elbo"], test_metrics["kl"], test_metrics["recon"],
        )
        tracker.log_metrics({f"test/{k}": v for k, v in test_metrics.items()})
        if best_path.exists():
            tracker.log_artifact(best_path, artifact_path="checkpoints")


if __name__ == "__main__":
    main()
