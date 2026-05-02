# Chapter 08 — Code Walkthrough: Every File Explained

This chapter walks through every file in the repository, in the order a beginner should read them. We've already seen the big-picture math; now we anchor it to actual lines of code.

---

## 8.1 Reading order

```
configs/mnist.yaml          ← what the run is configured to do
   │
   ▼
scripts/train.py            ← the entry point
   │
   ▼
vae/utils.py                ← config loading, seeds, device
   │
   ▼
vae/data.py                 ← MNIST + Frey loaders
   │
   ▼
vae/model.py                ← encoder, decoder, VAE
   │
   ▼
vae/losses.py               ← KL, log-likelihood, ELBO, SGVB loss
   │
   ▼
vae/trainer.py              ← training + validation + checkpointing
   │
   ▼
vae/evaluate.py             ← test ELBO, sampling, manifold plot
   │
   ▼
vae/tracking.py             ← optional MLflow
   │
   ▼
tests/test_*.py             ← sanity checks
   │
   ▼
presentation/*              ← single-file pedagogical version
```

---

## 8.2 `configs/mnist.yaml` — the run specification

```yaml
experiment:
  name: mnist_vae_paper          # used as run name in logs/MLflow
  seed: 1234                     # global RNG seed (reproducibility)
  out_dir: runs/mnist            # where checkpoints/logs/csv go

data:
  dataset: mnist
  data_dir: ./data               # MNIST is auto-downloaded here on first run
  binarize: true                 # static binarisation (paper's setup)
  batch_size: 100                # M = 100 (paper §5)
  num_workers: 2                 # DataLoader processes for parallel I/O

model:
  decoder_type: bernoulli        # MNIST = Bernoulli (Appendix C.1)
  input_dim: 784                 # 28*28 flat
  hidden_dim: 500                # paper: 500 hidden units
  latent_dim: 20                 # Nz = 20 (paper sweep, this is the default)
  activation: tanh               # paper §5
  init_std: 0.01                 # weights ~ N(0, 0.01²)

training:
  optimizer: adagrad             # paper §5
  lr: 0.02                       # median of paper's {0.01, 0.02, 0.1}
  weight_decay_prior_var: 1.0    # variance of weight prior (Chapter 5)
  num_mc_samples: 1              # L = 1 (paper §2.3, justified for M ≥ 100)
  epochs: 100
  log_every: 100                 # log per N steps
  eval_every: 1                  # validate per N epochs
  ckpt_every: 5
  early_stop_patience: 20
```

Every comment in the YAML maps to a chapter we've already covered. The YAML *is* the experiment — change a value, get a new experiment.

---

## 8.3 `scripts/train.py` — the entry point

This file is the door. Here's what `main()` does, step by step:

```python
def main():
    args = parse_args()                                # --config required
    cfg = load_config(args.config)                     # parse YAML to dict
    out_dir = Path(args.out_dir or cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir, name=cfg["experiment"]["name"])
    set_global_seed(int(cfg["experiment"]["seed"]))    # reproducibility
    device = get_device()                              # cuda or cpu

    train_loader, val_loader, test_loader = build_loaders(cfg["data"], seed=seed)

    model_cfg = VAEConfig(...)
    model = VAE(model_cfg)

    tracker = MLflowTracker(enabled=args.mlflow, ...)

    trainer = Trainer(model=model, train_loader=..., cfg=cfg, ...)

    with tracker.run(run_name=...):
        tracker.log_params(cfg)
        trainer.fit()                                  # the training loop
        # Final test evaluation using the best checkpoint
        ckpt = torch.load(out_dir / "best.pt")
        model.load_state_dict(ckpt["model"])
        test_metrics = test_elbo(model, test_loader, device)
        logger.info("TEST  ELBO=%.4f", test_metrics["elbo"])
        tracker.log_metrics({f"test/{k}": v for k, v in test_metrics.items()})
```

**Key idea:** the script is a *coordinator*. It wires up data, model, trainer, tracker. None of the actual ML logic lives here — it's all delegated.

---

## 8.4 `vae/utils.py` — small but essential helpers

```python
def load_config(path: str) -> dict:
    """Read a YAML file into a dict."""
    with open(path) as f:
        return yaml.safe_load(f)

def set_global_seed(seed: int) -> None:
    """Make everything reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_logger(out_dir: Path, name: str) -> logging.Logger:
    """File + stdout logger; format includes timestamp."""
    ...

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

Nothing surprising — utilities every PyTorch project has. The seeding function is the most important: without it, two runs of the same config would give different results, defeating reproducibility.

---

## 8.5 `vae/data.py` — datasets and loaders

### MNIST

```python
class _BinarizedFlatten:
    """transform: PIL image -> flat tensor, optionally binarised at 0.5."""
    def __init__(self, binarize=True):
        self.binarize = binarize
        self._to_tensor = transforms.ToTensor()
    def __call__(self, img):
        x = self._to_tensor(img).view(-1)         # (784,) in [0, 1]
        if self.binarize:
            x = (x > 0.5).float()
        return x

def build_mnist_loaders(data_dir, batch_size, binarize=True, ...):
    transform = _BinarizedFlatten(binarize=binarize)
    full_train = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    train, val = random_split(full_train, [n_train, n_val], generator=g)
    return DataLoader(train, ...), DataLoader(val, ...), DataLoader(test, ...)
```

What this does:

1. **Transform** turns each PIL image into a 784-dim float tensor of {0, 1}.
2. **TorchVision** auto-downloads MNIST and applies the transform on-the-fly.
3. **Random_split** carves a deterministic val set out of train using the seeded generator.
4. **DataLoader** wraps each in iterable batches. `shuffle=True` for train, `drop_last=True` to keep batch sizes uniform.

### Frey Face

```python
def _load_frey_array(data_dir):
    from scipy.io import loadmat
    path = _maybe_download_frey(Path(data_dir))
    mat = loadmat(str(path))
    return mat["ff"].T.astype(np.float32) / 255.0   # (N, 560), [0, 1]
```

Frey is a `.mat` file from the NYU Roweis mirror. We download once, cache, normalise to [0, 1], wrap in `TensorDataset`. Exactly the same DataLoader structure thereafter.

### Unified entry point

```python
def build_loaders(cfg, seed):
    if cfg["dataset"] == "mnist": return build_mnist_loaders(...)
    if cfg["dataset"] == "frey":  return build_frey_loaders(...)
    raise ValueError(...)
```

The trainer doesn't care which dataset — it just consumes batches.

---

## 8.6 `vae/model.py` — the heart of the architecture

### Config dataclass

```python
@dataclass(frozen=True)
class VAEConfig:
    input_dim: int
    hidden_dim: int = 500
    latent_dim: int = 20
    decoder_type: str = "bernoulli"
    activation: str = "tanh"
    init_std: float = 0.01
```

Frozen so accidental mutation is forbidden. One source of truth for shapes and choices.

### Encoder

```python
class GaussianEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc_h     = nn.Linear(cfg.input_dim,  cfg.hidden_dim)
        self.act      = _make_activation(cfg.activation)
        self.fc_mu    = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        _init_weights_gaussian(self, cfg.init_std)

    def forward(self, x):
        h = self.act(self.fc_h(x))            # (B, H)
        mu      = self.fc_mu(h)               # (B, Nz)
        log_var = self.fc_logvar(h)           # (B, Nz)
        return mu, log_var
```

Two-layer MLP with two heads. Each head gives one of (μ, log σ²). Notice **no activation** on the output heads — they emit raw real numbers (μ unbounded, log σ² unbounded).

### Decoders

The Bernoulli decoder is just an MLP that returns logits:

```python
class BernoulliDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            _make_activation(cfg.activation),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )
    def forward(self, z):
        return self.net(z)                    # logits, shape (B, D)
```

The Gaussian decoder has two heads (μ_x, log σ²_x), with `log σ²_x` clamped to `[-7, 7]` for numerical stability:

```python
class GaussianDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc_h = nn.Linear(cfg.latent_dim, cfg.hidden_dim)
        self.act = _make_activation(cfg.activation)
        self.fc_mu = nn.Linear(cfg.hidden_dim, cfg.input_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.input_dim)

    def forward(self, z):
        h = self.act(self.fc_h(z))
        mu_x = self.fc_mu(h)
        log_var_x = torch.clamp(self.fc_logvar(h), min=-7.0, max=7.0)
        return mu_x, log_var_x
```

### The VAE wrapper

```python
class VAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = GaussianEncoder(cfg)
        self.decoder = (BernoulliDecoder(cfg) if cfg.decoder_type == "bernoulli"
                        else GaussianDecoder(cfg))

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        decoder_out = self.decoder(z)
        return {"mu": mu, "log_var": log_var, "z": z, "decoder_out": decoder_out}

    @torch.no_grad()
    def sample(self, num_samples, device):
        z = torch.randn(num_samples, self.cfg.latent_dim, device=device)
        out = self.decoder(z)
        return torch.sigmoid(out) if self.cfg.decoder_type == "bernoulli" else out[0]
```

This is the entire architecture. ~80 lines of model code implements the paper.

---

## 8.7 `vae/losses.py` — the math made code

### Closed-form KL (Appendix B)

```python
def kl_standard_normal(mu, log_var):
    kl_per_sample = -0.5 * torch.sum(
        1.0 + log_var - mu.pow(2) - log_var.exp(),
        dim=1,
    )
    return kl_per_sample.mean()
```

One line. Sum over latent dims gives per-sample KL; mean over batch gives the scalar we backprop through.

### Bernoulli log-likelihood

```python
def bernoulli_log_likelihood(logits, x):
    nll_per_pixel = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    nll_per_sample = nll_per_pixel.sum(dim=1)
    return -nll_per_sample.mean()
```

PyTorch's BCE-with-logits is the negative log-likelihood (per pixel, no reduction). Sum over pixels → per-sample NLL. Negate → log-likelihood. Mean over batch → scalar.

### Gaussian log-likelihood

```python
def gaussian_log_likelihood(mu_x, log_var_x, x):
    log_2pi = math.log(2.0 * math.pi)
    var_x = log_var_x.exp()
    log_lik_per_dim = -0.5 * (log_2pi + log_var_x + (x - mu_x).pow(2) / var_x)
    log_lik_per_sample = log_lik_per_dim.sum(dim=1)
    return log_lik_per_sample.mean()
```

Direct from the Gaussian density formula. Per-pixel log-density, sum over pixels, mean over batch.

### ELBO and SGVB loss

```python
def elbo(x, mu, log_var, decoder_out, decoder_type):
    kl = kl_standard_normal(mu, log_var)
    if decoder_type == "bernoulli":
        log_lik = bernoulli_log_likelihood(decoder_out, x)
    else:
        mu_x, log_var_x = decoder_out
        log_lik = gaussian_log_likelihood(mu_x, log_var_x, x)
    return log_lik - kl, kl, log_lik

def sgvb_loss(x, mu, log_var, decoder_out, decoder_type):
    elbo_val, kl_val, recon_val = elbo(x, mu, log_var, decoder_out, decoder_type)
    loss = -elbo_val
    metrics = {"elbo": elbo_val.detach(), "kl": kl_val.detach(),
               "recon": recon_val.detach()}
    return loss, metrics
```

`loss = -elbo`, returned with detached metrics (for logging; detached so they don't accumulate autograd graphs).

### Weight prior penalty

```python
def gaussian_prior_penalty(parameters, prior_var, dataset_size):
    if not parameters:
        return torch.zeros(())
    sq_sum = torch.zeros((), device=parameters[0].device)
    for p in parameters:
        sq_sum = sq_sum + p.pow(2).sum()
    return sq_sum / (2.0 * prior_var * dataset_size)
```

The MAP-AEVB regulariser from Chapter 5.

---

## 8.8 `vae/trainer.py` — orchestrating training

The Trainer class encapsulates the loop. Skeleton:

```python
class Trainer:
    def __init__(self, model, train_loader, val_loader, cfg, device, out_dir, logger, tracker):
        self.model = model.to(device)
        self.optimizer = self._build_optimizer(cfg["training"])
        self.cfg = cfg
        # ... (more state)

    def fit(self):
        for epoch in range(1, self.cfg["training"]["epochs"] + 1):
            self._train_one_epoch(epoch)
            val_metrics = self._validate()
            self._maybe_checkpoint(val_metrics)
            self._maybe_early_stop(val_metrics)

    def _train_one_epoch(self, epoch):
        self.model.train()
        for step, (x, _) in enumerate(self.train_loader):
            x = x.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(x)
            loss, metrics = sgvb_loss(x, **out, decoder_type=...)
            loss = loss + gaussian_prior_penalty(...)
            loss.backward()
            self.optimizer.step()
            self._log_step(epoch, step, metrics)

    def _validate(self):
        self.model.eval()
        with torch.no_grad():
            # ... iterate val_loader, accumulate ELBO, KL, recon
        return {...}
```

The class also handles MLflow tracking, CSV writing, and the file logger. Hairy in places (lots of bookkeeping), but the *learning* logic is the simple loop above.

---

## 8.9 `vae/evaluate.py` — final-mile evaluation

```python
@torch.no_grad()
def test_elbo(model, loader, device):
    model.eval()
    total_elbo = total_kl = total_recon = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device)
        out = model(x)
        e, k, r = elbo(x, out["mu"], out["log_var"], out["decoder_out"], ...)
        b = x.size(0)
        total_elbo  += float(e) * b
        total_kl    += float(k) * b
        total_recon += float(r) * b
        n += b
    return {"elbo": total_elbo/n, "kl": total_kl/n, "recon": total_recon/n}

def sample_grid(model, n=64, device=None, save_path=None):
    samples = model.sample(n, device).cpu().view(n, 28, 28)
    # ... matplotlib grid, save PNG
```

`test_elbo` is what produces the headline number. `sample_grid` and `plot_manifold` are visualisation utilities for the presentation.

---

## 8.10 `vae/tracking.py` — optional MLflow

```python
class MLflowTracker:
    def __init__(self, enabled, experiment):
        self.enabled = enabled and self._mlflow_available()
        if self.enabled:
            mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, run_name=None):
        if self.enabled:
            with mlflow.start_run(run_name=run_name):
                yield
        else:
            yield   # no-op
    # ... log_params, log_metrics, log_artifact: all no-op when disabled
```

Wrapper that does nothing when MLflow isn't installed or `--mlflow` isn't passed. This pattern keeps the trainer free of `if mlflow_enabled:` branches everywhere.

---

## 8.11 `tests/`

Tiny but vital.

```python
# tests/test_kl.py — analytical KL must match brute-force MC
def test_analytical_kl_matches_mc():
    mu = torch.randn(1024, 16) * 0.5
    log_var = torch.randn(1024, 16) * 0.3
    kl_analytic = kl_standard_normal(mu, log_var)
    # ... draw 4096 z samples, compute KL by averaging log q − log p
    rel_err = abs(kl_analytic - kl_mc) / abs(kl_analytic)
    assert rel_err < 0.02
```

```python
# tests/test_reparam.py — encoder must receive non-zero gradient
def test_reparam_grads():
    model = VAE(VAEConfig(input_dim=20, ...))
    x = torch.rand(8, 20)
    out = model(x)
    out["decoder_out"].sum().backward()
    assert any(p.grad.abs().sum() > 0 for p in model.encoder.parameters())
```

If either fails, the model is silently broken. Run them after every install.

---

## 8.12 `presentation/vae_from_scratch.py`

A single-file pedagogical version of everything above, with extensive commentary. Useful for teaching, walkthroughs, or any context where the multi-file structure is overkill.

The math and architecture are identical to `vae/`. The structure is:

```
- Hyperparams dataclass
- Encoder
- Decoder
- VAE (with reparameterize)
- vae_loss (ELBO computation)
- get_mnist_loaders
- train_one_run (the loop, returning a metrics dict)
- main (CLI)
```

If you ever feel lost in the multi-file structure, read this single file. It is the entire paper in ~280 lines.

---

## 8.13 `presentation/compare_runs.py`

Runs a small ablation matrix:

- Latent dim sweep: Nz ∈ {2, 5, 20}
- Optimizer ablation: AdaGrad (paper) vs Adam
- Activation ablation: tanh (paper) vs ReLU

Produces:

- `results/comparison.csv`
- `results/comparison.png` (overlaid test-ELBO curves)
- `results/run_log.txt`

Useful for seeing how each hyperparameter affects training.

---

## 8.14 The big picture, in one diagram

```
configs/mnist.yaml
         │
         ▼
scripts/train.py ── builds ──> Trainer
         │                       │
         │                       ▼
         │                 ┌─── for each epoch:
         │                 │     for each batch in train_loader (data.py):
         │                 │       x = batch
         │                 │       out = VAE(x)         (model.py)
         │                 │       loss = sgvb_loss(x, out)  (losses.py)
         │                 │       loss.backward()
         │                 │       optimizer.step()
         │                 │     val = validate()
         │                 │     save best.pt / last.pt
         │                 │     write metrics.csv
         │                 └─── end
         │
         ▼
  scripts/eval.py ── loads best.pt ──> test_elbo / sample / manifold
                                                (evaluate.py)
```

Every file has a job; every job is one box in the diagram.

---

## 8.15 What to read first if you have only 30 minutes

1. `presentation/vae_from_scratch.py` — get the entire paper in one file.
2. `vae/model.py` — see the architecture.
3. `vae/losses.py` — see the math.
4. `vae/trainer.py: Trainer.fit` — see the training loop.

Skip everything else on a first pass. You can always come back.

Next: **[Chapter 09 — Running Experiments](./09-running-experiments.md)**.
