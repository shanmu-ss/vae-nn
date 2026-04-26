"""
MLflow integration — experiment tracking, parameter logging, artefact uploads.

Opt-in: if the `mlflow` package isn't installed, this module degrades to no-ops
so paper-faithful runs without ML tracking dependencies still work.

Why this matters for production:
    * Every run gets a unique ID and is queryable later.
    * Hyperparameters, metrics, and the trained model are all kept together.
    * Switching backends (file -> SQL -> remote MLflow server) is one
      environment variable away.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover — optional dependency
    mlflow = None  # type: ignore[assignment]
    _MLFLOW_AVAILABLE = False


def _flatten(d: dict[str, Any], parent: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten a nested dict so MLflow can log it as parameters."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{parent}{sep}{k}" if parent else k
        if isinstance(v, dict):
            out.update(_flatten(v, key, sep))
        else:
            out[key] = v
    return out


class MLflowTracker:
    """
    Thin wrapper around mlflow.

    Usage:
        tracker = MLflowTracker(enabled=True, experiment="vae_paper")
        with tracker.run(run_name="mnist_seed1234"):
            tracker.log_params(cfg)
            tracker.log_metric("train/elbo", 0.42, step=100)
            tracker.log_artifact("runs/mnist/best.pt")
    """

    def __init__(
        self,
        enabled: bool = True,
        experiment: str = "vae_paper",
        tracking_uri: Optional[str] = None,
    ) -> None:
        self.enabled = enabled and _MLFLOW_AVAILABLE
        if not self.enabled:
            return

        if tracking_uri is None:
            tracking_uri = os.environ.get(
                "MLFLOW_TRACKING_URI", "file:./mlruns"
            )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, run_name: Optional[str] = None) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        with mlflow.start_run(run_name=run_name):
            yield

    def log_params(self, cfg: dict[str, Any]) -> None:
        if not self.enabled:
            return
        flat = _flatten(cfg)
        # MLflow rejects very long values; coerce to str and truncate.
        clean = {k: str(v)[:500] for k, v in flat.items()}
        mlflow.log_params(clean)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        if not self.enabled:
            return
        mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        if not self.enabled:
            return
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str | Path, artifact_path: Optional[str] = None) -> None:
        if not self.enabled:
            return
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_artifacts(self, dir_path: str | Path, artifact_path: Optional[str] = None) -> None:
        if not self.enabled:
            return
        mlflow.log_artifacts(str(dir_path), artifact_path=artifact_path)
