# CLAUDE.md — Project context for Claude Code

## What this project is

A **paper-faithful** PyTorch implementation of Kingma & Welling (2013),
"Auto-Encoding Variational Bayes" (arXiv:1312.6114). The implementation
mirrors Section 5 and Appendix C of the paper exactly — it is **not**
the usual modern VAE tutorial.

The code was scaffolded in a Claude.ai chat session and ported here to
iterate on properly. The core math is verified (KL test + reparam test
pass), but it has not yet been trained on real MNIST end-to-end.

## Paper-fidelity contract — DO NOT silently change these

These choices are deliberate and reflect the paper. Changing them turns
this into "yet another modern VAE tutorial":

| Component         | Value          | Source                       |
|-------------------|----------------|------------------------------|
| Activation        | tanh           | paper §5                     |
| Optimizer         | AdaGrad        | paper §5                     |
| Hidden units      | 500            | paper §5                     |
| Minibatch M       | 100            | paper §5                     |
| MC samples L      | 1              | paper §2.3, justified for M≥100 |
| Weight init       | N(0, 0.01²)    | paper §5                     |
| Weight prior      | N(0, I)        | paper §5 (implemented as scaled L2) |
| MNIST decoder     | Bernoulli      | Appendix C.1                 |
| Frey decoder      | Gaussian       | Appendix C.2                 |
| KL term           | analytical     | Appendix B                   |

If a request would change any of these, **ask first** and confirm whether
it's an ablation (keep paper-faithful path intact, add new option) or a
permanent change (rare, needs justification).

## Repository map

```
vae/
  model.py     — VAEConfig, GaussianEncoder, BernoulliDecoder, GaussianDecoder, VAE
  losses.py    — kl_standard_normal (Appx B), sgvb_loss, gaussian_prior_penalty
  data.py      — MNIST + Frey Face loaders
  trainer.py   — AdaGrad loop, checkpointing, early stop, MLflow hooks
  evaluate.py  — test_elbo, sample_grid, plot_manifold (paper Fig. 4)
  tracking.py  — opt-in MLflow wrapper
  utils.py     — seeding, config, logger, device

scripts/
  train.py     — python -m scripts.train --config configs/mnist.yaml [--mlflow]
  eval.py      — python -m scripts.eval --config ... --ckpt ... --manifold

tests/
  test_kl.py        — analytical KL vs Monte Carlo (within 2%)
  test_reparam.py   — encoder receives gradient through z = μ + σε
```

## Status

**Verified working:**
- Both unit tests pass
- Bernoulli + Gaussian forward/backward/sampling
- Full Trainer.fit() loop on synthetic data → produces best.pt, last.pt, metrics.csv

**Not yet verified (needs real laptop run):**
- MNIST training end-to-end
- Frey Face download (cs.nyu.edu mirror — may need swap)
- Reproducing paper test-set ELBO numbers (Table 1 / Fig. 2)
- Docker build (no daemon in scaffolding env)

## Conventions

- Python 3.10+, type hints everywhere, ruff + mypy clean
- Configs in YAML, not in code — every hyperparameter is a config knob
- Logger over print
- Trainer doesn't know about data layout; data doesn't know about losses; model doesn't know about training
- New features land behind a config flag, default = paper behavior

## Common commands

```bash
make test          # pytest
make lint type     # ruff + mypy
make train-mnist   # full MNIST run with MLflow
make eval-mnist    # ELBO + samples + manifold on best ckpt
make smoke         # 1-epoch tiny model — used in CI
make docker        # build container
```

## Likely next tasks

1. **Run real MNIST training** and compare test ELBO against paper Table 1
   (paper reports lower-bound around -110 nats on MNIST with Nz=20)
2. **Frey Face training** — verify Gaussian decoder actually trains
3. **Reproduce Fig. 4** — set `latent_dim: 2` in configs/mnist.yaml,
   train, then `make eval-mnist`
4. **Latent-dim sweep** (Nz ∈ {3, 5, 10, 20, 200}) to reproduce Fig. 2 curves
5. Possibly: SageMaker wrapper for portfolio (RaG is targeting Paris AI/ML roles)

## Things to push back on

- "Use ReLU instead of tanh" → no, that's the modern tutorial; this is paper-faithful
- "Switch to Adam" → only as ablation under a config flag
- "Add KL annealing / β-VAE" → that's a different paper; new branch or new module
- "Make it work without configs" → no, configs are the production interface

## Personal context

I'm RaG — MS AI Systems student at EPITA in France, AWS/DevOps background.
Strong on cloud + CI/CD, building up on the ML theory side. Treat this as
a portfolio piece for AI/ML internship applications in Paris (Dataiku,
Artefact, Mistral, Hugging Face). That means: clean code wins over clever
code, and reproducibility matters more than benchmark-chasing.
