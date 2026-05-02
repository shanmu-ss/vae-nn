# Chapter 09 — Running Experiments and Interpreting Results

You have the code installed and you understand the math. This chapter is the practical playbook: what to run, what to look for, and how to read the numbers.

---

## 9.1 The three runs every learner should do

### Run 1 — Smoke test
**Goal:** Confirm everything works end-to-end. Takes < 1 minute.

```bash
python -m scripts.train --config configs/smoke.yaml
```

What you should see: ELBO drops from random (~−500) to roughly −200 in a single epoch. Test ELBO around −200 at the end. Checkpoints written.

If this fails, fix the install before doing anything else.

### Run 2 — Paper-faithful MNIST
**Goal:** Reproduce the paper. ~30 min CPU, ~5 min GPU.

```bash
python -m scripts.train --config configs/mnist.yaml
```

Watch for:

- Loss decreases steadily, fastest in the first 10 epochs.
- KL grows from ~0 to ~25 (encoder using the latent code more over time).
- Validation ELBO follows training ELBO closely (good sign — no overfitting).
- Final test ELBO around **−90 to −110 nats**. Paper's number is ~−110.

### Run 3 — The ablation comparison
**Goal:** See how each hyperparameter matters. ~7 minutes.

```bash
cd presentation
python compare_runs.py --epochs 5 --data_dir ../data
```

Produces a CSV, a comparison plot, and a stdout table comparing five configurations. We covered this in detail in the previous turn.

---

## 9.2 What the loss numbers mean — translation guide

When you see this in your log:

```
epoch 6 step 3000  loss=141.40  ELBO=-141.38  KL=18.23  recon=-123.15
```

Translate:

- **`loss=141.40`** — what the optimizer is minimising. Same as `-ELBO`.
- **`ELBO=-141.38`** — the lower bound on log p(x). Higher (less negative) is better.
- **`KL=18.23`** — divergence from the prior, summed over latent dims, mean over batch. Around 15–25 is healthy for Nz=20 on MNIST. Too low (< 1) ⇒ posterior collapse. Too high (> 100) ⇒ encoder is pinning every input to a tiny region.
- **`recon=-123.15`** — Bernoulli log-likelihood per image, summed over 784 pixels, mean over batch. More negative = worse rebuild. -50 to -90 is good for converged MNIST.

Sanity check: `ELBO = recon - KL` always. -123.15 - 18.23 = -141.38 ✓.

---

## 9.3 Reading the per-epoch summary

```
epoch 6/train  ELBO=-134.04  KL=18.04  recon=-115.99  (15.7s)
epoch 6/val    ELBO=-132.86  KL=18.56  recon=-114.30
```

The two should be **close** (within a few nats). If train is much better than val, the model is overfitting. If val is much better than train, your val split is suspicious — investigate.

The `(15.7s)` is the wall-clock for that epoch including data loading. With `num_workers > 0`, it should be GPU-bound; with `num_workers = 0`, it may be I/O-bound on a slow disk.

---

## 9.4 What good and bad look like

### A healthy training curve

```
epoch  1  ELBO=-208     KL= 4
epoch  2  ELBO=-178     KL= 9
epoch  3  ELBO=-160     KL=12
epoch  4  ELBO=-145     KL=15
...
epoch 50  ELBO=-105     KL=22
epoch 75  ELBO=-100     KL=23
epoch 100 ELBO= -98     KL=24
```

ELBO climbs steeply then flattens. KL grows then plateaus. Both are signs of well-behaved training.

### Posterior collapse (the canonical VAE failure)

```
epoch  1  ELBO=-180     KL= 0.5
epoch  5  ELBO=-175     KL= 0.05
epoch 50  ELBO=-170     KL= 0.001
```

KL has gone to zero. The encoder is outputting a unit Gaussian regardless of input — completely ignoring x. The decoder is generating a "blurry average" of all digits. This codebase rarely shows collapse with paper hyperparameters, but you can induce it by setting hidden_dim too small or weighting the KL too heavily.

### Diverging loss (lr too high)

```
epoch 1 step 100  loss=205
epoch 1 step 200  loss=350
epoch 1 step 300  loss=12,400
epoch 1 step 400  loss=NaN
```

Reduce the learning rate by 2× or 10× and try again.

### Overfitting (rare for VAE on MNIST but possible)

```
epoch  10  train_ELBO=-100  val_ELBO=-115
epoch  50  train_ELBO= -85  val_ELBO=-118
epoch 100  train_ELBO= -75  val_ELBO=-120
```

Train improves, val gets worse. Use early stopping (it's already on by default), reduce model capacity, or increase weight prior.

---

## 9.5 Inspecting samples

After training, generate samples:

```bash
python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt
```

This writes `samples.png`. Open it. **What you should see:**

- Recognisable digits, possibly slightly blurry.
- Each sample is different (variety).
- Most look like *some* digit, even if you can't always say which.

**Warning signs:**

- All samples identical → mode collapse, possibly tied to posterior collapse.
- All samples are noise → model didn't train.
- All samples look like the average digit (a blob) → KL too strong, decoder ignoring z.

VAE samples are famously *blurrier* than GAN samples. This is intrinsic — the Bernoulli/Gaussian likelihoods over pixels prefer "safe" averages. It is not a bug. If you want sharp samples, look at GANs, autoregressive models, or diffusion.

---

## 9.6 The 2D-latent manifold (paper Figure 4)

Set `latent_dim: 2` in your YAML, train for 50+ epochs, then:

```bash
python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt --manifold
```

This produces `manifold.png`: a 20×20 grid where each cell is a digit decoded from `z = (z₁, z₂)` taken at evenly spaced quantiles of the prior. You will see:

- Smooth transitions between digit classes.
- Each broad region of the latent space corresponds to a different digit.
- No "rips" or sudden discontinuities.

This visualisation is *the* validating image of the paper. If yours looks smooth, the model has learned a meaningful continuous representation.

---

## 9.7 Comparing runs — what to vary, what to fix

Standard ablation methodology:

1. Fix every hyperparameter at the paper-faithful value.
2. Vary **one** hyperparameter at a time.
3. Compare final test ELBO.

Things worth varying:

| Hyperparameter | Range to try | What you'll learn |
|---|---|---|
| `latent_dim` | 2, 5, 10, 20, 50 | Capacity vs ELBO trade-off |
| `hidden_dim` | 200, 500, 1000 | Network capacity effect |
| `lr` | 0.005, 0.02, 0.1 (AdaGrad); 1e-4, 1e-3, 1e-2 (Adam) | Sensitivity |
| `optimizer` | adagrad vs adam | Speed of convergence |
| `activation` | tanh vs relu | Initial-epoch stability |
| `batch_size` | 32, 100, 256 | SGD noise vs throughput |
| `epochs` | 10, 50, 100 | When does it stop improving |

Things **not** to vary unless you know what you're doing:

- `init_std` — too large blows up gradients; too small is dead.
- `weight_decay_prior_var` — affects regularisation strength non-trivially.
- `num_mc_samples` — paper proves L=1 is fine; L>1 just costs more.

---

## 9.8 Quick experiments to build intuition

### Experiment 1: Latent collapse demonstration
Set `latent_dim: 2` and `hidden_dim: 500`. Train. KL stays low (~3-5) but the model still works because 2D is plenty for digit-like manifolds. Now set `latent_dim: 200`. KL will be much larger but ELBO won't improve much — most dimensions are unused.

### Experiment 2: Decoder type
Train MNIST with `decoder_type: gaussian` instead of `bernoulli`. The model will train but produce worse samples — Gaussian is a poor model for {0, 1} pixels. Demonstrates why Appendix C distinguishes the two cases.

### Experiment 3: Varying epochs
Train for 5, 20, 100 epochs and look at samples. You'll see them get progressively sharper and more digit-like. Useful for understanding "convergence" intuitively.

### Experiment 4: Adam vs AdaGrad with matched lr
Run both with lr=0.001 and 5 epochs. Adam will be far ahead. Now run AdaGrad with lr=0.02 (its "natural" rate) — it catches up but takes longer. Lesson: optimizers have different "natural" learning rates; you cannot copy across.

---

## 9.9 Reading `metrics.csv` and plotting yourself

After any run, `metrics.csv` contains per-epoch numbers:

```csv
epoch,phase,elbo,kl,recon,loss
1,train,-208.14,4.3,-203.84,208.14
1,val,-200.70,3.4,-197.30,
2,train,-178.22,6.1,-172.12,178.22
...
```

Open in pandas:

```python
import pandas as pd
df = pd.read_csv("runs/mnist/metrics.csv")
df_train = df[df["phase"] == "train"]
df_val   = df[df["phase"] == "val"]
df_train.plot(x="epoch", y="elbo", label="train")
df_val.plot(x="epoch", y="elbo", label="val", ax=plt.gca())
```

That gives you the canonical learning curve plot.

---

## 9.10 When to use MLflow

Add `--mlflow` to the train command:

```bash
python -m scripts.train --config configs/mnist.yaml --mlflow
```

This logs:

- All YAML hyperparameters as MLflow params.
- Per-step and per-epoch metrics.
- Final test metrics.
- The `best.pt` checkpoint as an artifact.

To view:

```bash
mlflow ui
# Open http://localhost:5000
```

Useful when running 5+ experiments and you want to compare them in a UI rather than diffing CSV files.

---

## 9.11 Reproducibility checklist

To make any result you produce reproducible by yourself or others:

1. **Pin the seed** in YAML (`seed: 1234`).
2. **Pin batch size** — different sizes give slightly different gradient noise.
3. **Pin num_workers** — different workers means different shuffle order on some platforms.
4. **Save the config** with the run (the trainer does this in the checkpoint).
5. **Record git commit** — the trainer logs it via the file logger if `git` is on PATH.
6. **Pin Python + PyTorch versions** — `pip freeze > requirements.lock` after install.

Then anyone with the lock file + config + seed should reproduce your result exactly.

---

## 9.12 Things to try once you're confident

- Train on **Frey Face** with the Gaussian decoder. See `configs/frey.yaml`.
- Train with `latent_dim: 2` and visualise the manifold.
- Implement a **conditional VAE** — concatenate the digit label to z, train the decoder to use it. Lets you generate "a 7" on demand.
- Implement **β-VAE** — add a `beta` coefficient to the KL term. Shows how the recon/regulariser trade-off shifts.
- Train on **Fashion-MNIST** by changing the dataset in `data.py`. Same shape, different task.

Each of these is an evening of work and teaches a different aspect of generative modelling.

---

## 9.13 Summary

- Three canonical runs: smoke, paper-faithful, ablation.
- Read the four numbers (loss, ELBO, KL, recon) every batch — they tell you what's happening.
- Healthy runs have steady ELBO climbs and KL plateaus around 15–25 for Nz=20.
- Use samples and manifold plots to *visually* validate, not just numerically.
- Vary one hyperparameter at a time; vary the right ones.
- MLflow when running 5+ experiments; CSV is fine for fewer.

Next: **[Chapter 10 — Glossary](./10-glossary.md)**.
