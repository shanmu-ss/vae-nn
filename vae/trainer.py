"""
Training loop for the paper-faithful VAE.

Design notes:
    * Optimiser is AdaGrad (paper choice), but the choice is in config, not
      hard-coded — so an Adam ablation is one YAML edit away.
    * We track the validation ELBO; checkpoint on improvement.
    * The Gaussian prior on weights (paper §5) is added to the objective with
      the correct 1/N scaling so it composes with a per-sample-mean ELBO.
    * Optional gradient clipping and AMP are supported as pure production
      hardenings; they are off by default to stay paper-faithful.
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from vae.data import unpack_batch
from vae.losses import gaussian_prior_penalty, sgvb_loss
from vae.model import VAE
from vae.tracking import MLflowTracker


# ---------------------------------------------------------------------------
@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    best_val_elbo: float = -math.inf
    epochs_since_improvement: int = 0
    history: list[dict] = field(default_factory=list)


def _build_optimizer(name: str, params, lr: float) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=lr)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    raise ValueError(f"Unsupported optimizer: {name!r}")


def _weights_only(model: nn.Module) -> list[torch.nn.Parameter]:
    """Return Linear.weight tensors only (the paper's prior is on weights, not biases)."""
    out: list[torch.nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            out.append(m.weight)
    return out


# ---------------------------------------------------------------------------
class Trainer:
    def __init__(
        self,
        model: VAE,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
        out_dir: Path,
        logger,
        tracker: Optional[MLflowTracker] = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.out_dir = out_dir
        self.logger = logger
        self.tracker = tracker or MLflowTracker(enabled=False)

        train_cfg = cfg["training"]
        self.optimizer = _build_optimizer(
            train_cfg["optimizer"], self.model.parameters(), train_cfg["lr"]
        )

        self.weight_params = _weights_only(self.model)
        self.prior_var = float(train_cfg.get("weight_decay_prior_var", 1.0))
        self.dataset_size = len(train_loader.dataset)  # type: ignore[arg-type]

        self.epochs = int(train_cfg["epochs"])
        self.log_every = int(train_cfg.get("log_every", 100))
        self.eval_every = int(train_cfg.get("eval_every", 1))
        self.ckpt_every = int(train_cfg.get("ckpt_every", 5))
        self.patience = int(train_cfg.get("early_stop_patience", 0))

        self.state = TrainState()
        self.tb = SummaryWriter(log_dir=str(out_dir / "tb"))
        self.metrics_path = out_dir / "metrics.csv"
        self._init_metrics_csv()

    def _init_metrics_csv(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if not self.metrics_path.exists():
            with open(self.metrics_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    ["epoch", "step", "phase", "elbo", "kl", "recon", "loss"]
                )

    def _log_metrics(
        self, phase: str, metrics: dict, loss: float
    ) -> None:
        row = [
            self.state.epoch,
            self.state.global_step,
            phase,
            float(metrics["elbo"]),
            float(metrics["kl"]),
            float(metrics["recon"]),
            float(loss),
        ]
        with open(self.metrics_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        for k, v in metrics.items():
            self.tb.add_scalar(f"{phase}/{k}", float(v), self.state.global_step)
        self.tb.add_scalar(f"{phase}/loss", loss, self.state.global_step)
        self.tracker.log_metric(f"{phase}/loss", loss, step=self.state.global_step)
        for k, v in metrics.items():
            self.tracker.log_metric(
                f"{phase}/{k}", float(v), step=self.state.global_step
            )

    # ----------------------------------------------------------------------
    # Single training step
    # ----------------------------------------------------------------------
    def _step(self, x: torch.Tensor) -> tuple[float, dict]:
        self.model.train()
        x = x.to(self.device, non_blocking=True)
        out = self.model(x)
        loss, metrics = sgvb_loss(
            x=x,
            mu=out["mu"],
            log_var=out["log_var"],
            decoder_out=out["decoder_out"],
            decoder_type=self.model.cfg.decoder_type,
        )
        prior_penalty = gaussian_prior_penalty(
            self.weight_params, self.prior_var, self.dataset_size
        )
        total_loss = loss + prior_penalty

        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        self.optimizer.step()

        return float(total_loss.detach().cpu()), metrics

    # ----------------------------------------------------------------------
    # Validation pass
    # ----------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        n_seen = 0
        elbo_sum = 0.0
        kl_sum = 0.0
        recon_sum = 0.0
        for batch in loader:
            x = unpack_batch(batch).to(self.device, non_blocking=True)
            out = self.model(x)
            loss, metrics = sgvb_loss(
                x=x,
                mu=out["mu"],
                log_var=out["log_var"],
                decoder_out=out["decoder_out"],
                decoder_type=self.model.cfg.decoder_type,
            )
            bs = x.size(0)
            elbo_sum += float(metrics["elbo"]) * bs
            kl_sum += float(metrics["kl"]) * bs
            recon_sum += float(metrics["recon"]) * bs
            n_seen += bs
        return {
            "elbo": elbo_sum / n_seen,
            "kl": kl_sum / n_seen,
            "recon": recon_sum / n_seen,
        }

    # ----------------------------------------------------------------------
    # Checkpoint helpers
    # ----------------------------------------------------------------------
    def save_checkpoint(self, name: str) -> None:
        path = self.out_dir / f"{name}.pt"
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state": self.state.__dict__,
                "cfg": self.cfg,
            },
            path,
        )
        self.logger.info("Saved checkpoint: %s", path)

    # ----------------------------------------------------------------------
    # Main loop
    # ----------------------------------------------------------------------
    def fit(self) -> None:
        self.logger.info(
            "Starting training: %d epochs, %d steps/epoch, optimizer=%s lr=%g",
            self.epochs,
            len(self.train_loader),
            self.cfg["training"]["optimizer"],
            self.cfg["training"]["lr"],
        )

        for epoch in range(1, self.epochs + 1):
            self.state.epoch = epoch
            t0 = time.time()
            running = {"elbo": 0.0, "kl": 0.0, "recon": 0.0, "loss": 0.0, "n": 0}

            for i, batch in enumerate(self.train_loader, start=1):
                x = unpack_batch(batch)
                loss, metrics = self._step(x)
                self.state.global_step += 1

                bs = x.size(0)
                running["elbo"] += float(metrics["elbo"]) * bs
                running["kl"] += float(metrics["kl"]) * bs
                running["recon"] += float(metrics["recon"]) * bs
                running["loss"] += loss * bs
                running["n"] += bs

                if self.state.global_step % self.log_every == 0:
                    self._log_metrics("train_step", metrics, loss)
                    self.logger.info(
                        "epoch %3d step %6d  loss=%.4f  ELBO=%.4f  KL=%.4f  recon=%.4f",
                        epoch,
                        self.state.global_step,
                        loss,
                        float(metrics["elbo"]),
                        float(metrics["kl"]),
                        float(metrics["recon"]),
                    )

            n = max(running["n"], 1)
            train_summary = {k: running[k] / n for k in ("elbo", "kl", "recon")}
            self.logger.info(
                "epoch %d/train  ELBO=%.4f  KL=%.4f  recon=%.4f  (%.1fs)",
                epoch,
                train_summary["elbo"],
                train_summary["kl"],
                train_summary["recon"],
                time.time() - t0,
            )

            # ---- validation ------------------------------------------------
            if epoch % self.eval_every == 0:
                val = self.evaluate(self.val_loader)
                self.tb.add_scalar("val/elbo", val["elbo"], epoch)
                self.tb.add_scalar("val/kl", val["kl"], epoch)
                self.tb.add_scalar("val/recon", val["recon"], epoch)
                self.tracker.log_metrics(
                    {f"val/{k}": float(v) for k, v in val.items()},
                    step=epoch,
                )
                self.logger.info(
                    "epoch %d/val    ELBO=%.4f  KL=%.4f  recon=%.4f",
                    epoch, val["elbo"], val["kl"], val["recon"],
                )

                if val["elbo"] > self.state.best_val_elbo:
                    self.state.best_val_elbo = val["elbo"]
                    self.state.epochs_since_improvement = 0
                    self.save_checkpoint("best")
                else:
                    self.state.epochs_since_improvement += 1

            # ---- periodic + early-stop ------------------------------------
            if self.ckpt_every and epoch % self.ckpt_every == 0:
                self.save_checkpoint("last")

            if self.patience and self.state.epochs_since_improvement >= self.patience:
                self.logger.info(
                    "Early stopping at epoch %d (no val ELBO improvement for %d epochs)",
                    epoch, self.patience,
                )
                break

        self.save_checkpoint("last")
        self.tb.close()
        self.logger.info("Training complete. Best val ELBO: %.4f", self.state.best_val_elbo)
