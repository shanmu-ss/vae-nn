



   # Auto-Encoding Variational Bayes — Paper-Faithful Implementation

A production-grade PyTorch implementation of the original VAE from
**Kingma & Welling (2013), "Auto-Encoding Variational Bayes"** (arXiv:1312.6114),
mirroring Section 5 of the paper exactly.

This is **not** the modern textbook VAE (ReLU + Adam + 400 hidden units).
This is **the paper as written**: tanh activations, AdaGrad optimizer, 500 hidden
units, single-layer MLP encoder/decoder, MC sample `L=1`, minibatch `M=100`,
analytical KL with a standard-normal prior.

---

## Why a paper-faithful version?

If you are presenting a "real-case implementation of the paper's exact approach"
(e.g. for a research paper review, an MS course deliverable, or a reproducibility
study) the marker / reviewer wants to see **the paper's choices, not 2026's**.
Modern variants drift in subtle but important ways:

| Component                    | Modern VAE tutorials | Paper (Kingma & Welling 2013) |
|------------------------------|----------------------|--------------------------------|
| Hidden activation            | ReLU                 | **tanh**                       |
| Optimizer                    | Adam                 | **AdaGrad**                    |
| Hidden units                 | 400                  | **500**                        |
| MC samples per datapoint `L` | 1                    | **1** (paper proves M≥100 ⇒ L=1 OK) |
| Minibatch size `M`           | 64–256               | **100**                        |
| Weight init                  | Xavier / Kaiming     | **N(0, 0.01²)**                |
| Weight regularisation        | none / weight decay  | **N(0, I) prior on weights**   |
| MNIST decoder                | Bernoulli ✓          | **Bernoulli** ✓                |
| Frey Face decoder            | Gaussian ✓           | **Gaussian (μ, log σ²)** ✓     |
| KL term                      | analytical ✓         | **analytical (Appendix B)** ✓  |

---

## Repository layout

```
vae_paper/
├── README.md
├── requirements.txt
├── configs/
│   ├── mnist.yaml          # Bernoulli decoder, 784-dim
│   └── frey.yaml           # Gaussian decoder, 560-dim
├── vae/
│   ├── __init__.py
│   ├── model.py            # Encoder, Decoder, VAE — paper architecture
│   ├── losses.py           # SGVB estimator + analytical KL (Appendix B)
│   ├── data.py             # MNIST + Frey Face loaders
│   ├── trainer.py          # Training loop, logging, checkpointing
│   ├── evaluate.py         # ELBO on test set, manifold viz, samples
│   └── utils.py            # Seeding, config loading, logger
├── scripts/
│   ├── train.py            # Entry point: `python -m scripts.train --config ...`
│   └── eval.py             # ELBO + sample grid + 2D manifold
└── tests/
    ├── test_kl.py          # Analytical KL == MC KL within 1e-2
    └── test_reparam.py     # Gradients flow through z = μ + σ·ε
```

---

## How to run

```bash
pip install -r requirements.txt

# Train MNIST (Bernoulli decoder)
python -m scripts.train --config configs/mnist.yaml

# Train Frey Face (Gaussian decoder)
python -m scripts.train --config configs/frey.yaml

# Evaluate (lower bound on test set + manifold figure for Nz=2)
python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt
```

---

## Mapping back to the paper

| Paper reference                       | Where in this repo                          |
|---------------------------------------|---------------------------------------------|
| Eq. (3) — variational lower bound L   | `vae/losses.py :: elbo`                     |
| Eq. (7) — SGVB estimator (ELBO form)  | `vae/losses.py :: sgvb_loss`                |
| Eq. (10) — reparameterisation trick   | `vae/model.py  :: VAE.reparameterize`       |
| Appendix B — KL for diagonal Gaussian | `vae/losses.py :: kl_standard_normal`       |
| Appendix C.1 — Bernoulli decoder MLP  | `vae/model.py  :: BernoulliDecoder`         |
| Appendix C.2 — Gaussian decoder MLP   | `vae/model.py  :: GaussianDecoder`          |
| §5 experiments setup                  | `configs/mnist.yaml`, `configs/frey.yaml`   |
| Figure 4 — learned 2D manifold        | `vae/evaluate.py :: plot_manifold`          |
| Figure 2 — ELBO vs training samples   | logged to `runs/<name>/metrics.csv`         |

---

## Production-grade choices on top of the paper

The paper itself is a research artefact, not a system. To make this a real
codebase we add (without changing model behaviour):

1. **Config-driven runs.** All hyperparameters in YAML — no magic numbers in code.
2. **Determinism.** Global seeding for `random`, `numpy`, `torch`, CUDA.
3. **Logging.** Structured `logging` + per-step CSV metrics + TensorBoard.
4. **Checkpointing.** Best-on-val ELBO + last; resumable.
5. **Type hints and docstrings** throughout, mypy-clean.
6. **Unit tests** for the two non-obvious bits: the analytical KL (vs Monte
   Carlo) and the reparameterization gradient.
7. **CLI surface** (`scripts/train.py`, `scripts/eval.py`) with `argparse` —
   no Jupyter required to run end-to-end.
8. **Separation of concerns.** Model knows nothing about training; trainer
   knows nothing about data; data knows nothing about losses.

---

## Production tooling

### Docker

Build and run with the bundled multi-stage Dockerfile:

```bash
# CPU build (default)
docker build -t vae-paper:cpu .
docker run --rm -v $(pwd)/runs:/app/runs vae-paper:cpu \
    scripts.train --config configs/mnist.yaml

# GPU build
docker build \
    --build-arg BASE_IMAGE=nvidia/cuda:12.1.1-runtime-ubuntu22.04 \
    -t vae-paper:gpu .
docker run --gpus all --rm -v $(pwd)/runs:/app/runs vae-paper:gpu \
    scripts.train --config configs/mnist.yaml
```

Or use docker-compose, which provides separate CPU and GPU training services plus
TensorBoard and MLflow sidecars:

```bash
# CPU training (default)
docker compose up train

# GPU training — requires NVIDIA Container Toolkit on the host
docker compose --profile gpu build train-gpu   # build once
docker compose --profile gpu up train-gpu

# Start the monitoring sidecars independently
docker compose up tensorboard mlflow
# TensorBoard: http://localhost:6006
# MLflow UI:   http://localhost:5000
```

Three parameters can be overridden at runtime without editing the file:

| Variable | Default | Purpose |
|---|---|---|
| `VAE_CONFIG` | `configs/mnist.yaml` | Config file passed to `scripts.train` |
| `CUDA_IMAGE` | `nvidia/cuda:12.1.1-runtime-ubuntu22.04` | Base image used for the GPU build |
| `GPU_COUNT` | `all` | Number of GPUs to reserve (`all` or an integer) |

```bash
# Example: Frey Face training on 1 GPU with a custom CUDA base
GPU_COUNT=1 VAE_CONFIG=configs/frey.yaml \
    docker compose --profile gpu up train-gpu
```

### MLflow tracking (opt-in)

```bash
pip install mlflow
python -m scripts.train --config configs/mnist.yaml --mlflow
mlflow ui                  # browse runs at http://localhost:5000
```

Without `--mlflow` the training is identical and writes nothing to `mlruns/`.
This keeps the paper-faithful runs portable.

### CI (GitHub Actions)

`.github/workflows/ci.yml` runs three jobs on every push / PR:

1. **lint-and-test** — `ruff` + `mypy` + `pytest` with coverage
2. **smoke-train** — runs 1 epoch on a tiny model to catch end-to-end breakage
3. **docker** — builds the image and runs `--help` to verify the entrypoint

### Make targets

```bash
make install       # deps
make lint type     # code quality
make test          # unit tests
make train-mnist   # full MNIST training with MLflow
make eval-mnist    # ELBO + samples + manifold on best checkpoint
make docker        # build container
```
