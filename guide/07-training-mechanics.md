# Chapter 07 — Training Mechanics: Epochs, Batches, Optimizers

This chapter is about the *engineering* of training. What is an epoch? What is a step? Where does batch size 100 come from? What does the optimizer actually do? We build all of it from beginner-level up.

---

## 7.1 The full dataset, the minibatch, and the step

You have **N = 60,000** MNIST training images. You cannot push all of them through the GPU at once — they don't fit, and even if they did, you'd get one gradient step per *huge* compute, which is wasteful.

So we break the dataset into **minibatches**:

- **Minibatch (or just "batch")** — a small group of training examples, usually shuffled. Size = `batch_size`. Paper uses M = 100.
- **Step (or iteration)** — one forward pass + one backward pass + one optimizer update on a single minibatch.
- **Epoch** — one full pass over the entire dataset, broken into many steps.

If N = 60,000 and batch_size = 100, then:

```
steps per epoch = N / batch_size = 60,000 / 100 = 600
```

(This codebase carves a 10% validation split out, so train N = 54,000 → 540 steps/epoch.)

If you train for 100 epochs, you've done 54,000 gradient updates. Each one nudges the network parameters slightly toward better ELBO.

---

## 7.2 Why minibatches at all?

Three reasons:

1. **Memory.** A 60,000 × 784 dataset is small for MNIST, but for ImageNet a single batch can already saturate a GPU. Minibatches let us fit on hardware.
2. **Faster convergence.** Many small noisy steps reach a good answer faster than a few precise giant steps. Each step's noise is averaged out over many steps.
3. **Implicit regularisation.** The gradient noise from minibatching helps escape sharp local minima, leading to flatter (more generalising) solutions.

This is the entire reason "stochastic gradient descent" works better than full-batch gradient descent.

---

## 7.3 Why exactly batch size 100?

The paper picks **M = 100**. Why?

- **Big enough** for the SGVB estimator's per-sample noise to average out, justifying the choice of L = 1 Monte Carlo sample per data point. The paper argues (Section 2.3) that for M ≥ 100 the gradient noise from L = 1 is negligible.
- **Small enough** to fit on the modest 2013-era hardware comfortably and to give many gradient updates per epoch.
- **Round number** that's easy to reason about.

For us in 2026, batch size 100 is tiny. You can use 256, 512, or even 1024 on a modern GPU and training will be faster. But to stay paper-faithful, we keep M = 100.

### How batch size interacts with learning rate

This is a thing beginners trip on:

- Bigger batch → less noisy gradient → can usually take **bigger** steps (higher learning rate).
- Smaller batch → noisier gradient → safer to take **smaller** steps.

Rule of thumb: doubling batch size, double the learning rate (the "linear scaling rule"). The paper's lr=0.02 with M=100 corresponds roughly to lr=0.04 at M=200, etc. Not exact, but a starting point.

---

## 7.4 What is an epoch *for*?

You might wonder: "if every step uses a random minibatch, why bother organising into epochs?" Two reasons:

1. **A unit of progress.** "Trained for 100 epochs" is a clear statement; "trained for 540,000 steps" is harder to parse.
2. **Validation cadence.** We typically run a validation pass at the end of each epoch — the model has just seen all the training data, so it's a sensible checkpoint to evaluate.

Epoch is purely an organisational concept. The model itself doesn't know what an epoch is — it just receives a stream of minibatches and updates weights.

---

## 7.5 The training loop, line by line

Here's the loop in `vae/trainer.py:Trainer.fit()`, paraphrased:

```python
for epoch in range(1, num_epochs + 1):
    model.train()                          # turn on train mode
    for x, _ in train_loader:              # iterate minibatches
        x = x.to(device)
        optimizer.zero_grad()              # 1. clear stale gradients
        out = model(x)                     # 2. forward pass
        loss, metrics = sgvb_loss(...)     # 3. compute loss
        loss = loss + prior_penalty        # 4. add weight decay
        loss.backward()                    # 5. compute gradients
        optimizer.step()                   # 6. update parameters

    # End of epoch
    val_metrics = evaluate(model, val_loader)
    if val_metrics["elbo"] > best_so_far:
        save_checkpoint("best.pt")
    save_checkpoint("last.pt")
```

The six numbered steps are the **canonical PyTorch training loop**. Every PyTorch trainer in the world has these six steps. Memorise them.

### Step 1: `optimizer.zero_grad()`
Gradients accumulate by default in PyTorch. Without zeroing, you'd be adding new gradients to old ones from previous steps. Clearing each step gives you fresh gradients per batch.

### Step 2: Forward pass `model(x)`
Pushes input through encoder → reparam → decoder. Builds a computation graph (a record of every operation) used for backprop.

### Step 3: Loss `sgvb_loss(...)`
Computes the negative ELBO (Chapter 4). Returns a single scalar `loss` plus a metrics dict.

### Step 4: Add prior penalty (optional)
If using MAP-AEVB, add the Gaussian-prior weight-decay term (Chapter 5).

### Step 5: `loss.backward()`
Walks the computation graph in reverse, applying the chain rule. Populates `.grad` on every parameter tensor. This is where the reparam trick matters — without it, encoder gradients would be zero.

### Step 6: `optimizer.step()`
Reads each parameter's `.grad` and updates the parameter according to the optimizer's rule.

---

## 7.6 Optimizers — gradient descent and its smarter cousins

An optimizer takes a parameter and its gradient and produces an update.

### Vanilla SGD

```
θ ← θ - η · ∇L(θ)
```

The simplest possible rule. Works, but slow; learning rate is fragile.

### AdaGrad — what the paper uses

Idea: parameters that have received large gradients in the past should now take *smaller* steps; parameters that have rarely been updated should take *bigger* ones. Effectively a per-parameter learning rate.

```
G_t = G_{t-1} + ∇L(θ)²        (running sum of squared grads, per parameter)
θ ← θ - η · ∇L(θ) / √(G_t + ε)
```

In PyTorch: `torch.optim.Adagrad(model.parameters(), lr=...)`. We use this because the paper does.

**Pros:** robust, works without much tuning.
**Cons:** the running sum G_t never decays, so effective learning rate goes to zero over time. Long-running training plateaus.

### Adam — the modern default

Combines two ideas — running mean of gradients (momentum) and running mean of squared gradients (adaptive scaling), with bias correction.

```
m_t = β1 · m_{t-1} + (1 - β1) · ∇L
v_t = β2 · v_{t-1} + (1 - β2) · ∇L²
m̂_t = m_t / (1 - β1^t)
v̂_t = v_t / (1 - β2^t)
θ ← θ - η · m̂_t / (√v̂_t + ε)
```

Trains faster than AdaGrad on most problems, including our VAE. We saw this in the comparison: Adam at lr=1e-3 reached test ELBO -103 in 5 epochs while AdaGrad at lr=0.02 reached only -136. Worth trying as an ablation but not "paper-faithful."

In PyTorch: `torch.optim.Adam(model.parameters(), lr=...)`.

---

## 7.7 Learning rate — the most important hyperparameter

A learning rate too small → training crawls.
A learning rate too big → loss explodes, diverges to NaN.

The paper picks lr ∈ {0.01, 0.02, 0.1} for AdaGrad. This config uses 0.02 — the median, which is usually safest.

For Adam on this problem, the best lr is closer to 1e-3. The optimizers have **different lr scales** because they update parameters by different magnitudes. **Never copy a learning rate from one optimizer to another.**

### Symptoms of bad lr

| Loss curve | Diagnosis | Fix |
|---|---|---|
| Drops, then plateaus quickly | lr too small | Try 2× or 10× larger lr |
| Bounces around, doesn't converge | lr too large | Halve lr |
| NaN or `inf` in loss | lr way too large | Halve until stable, then tune up |
| Drops smoothly, stabilises after many epochs | Just right | Continue training |

---

## 7.8 Validation — checking generalisation

We split the training set into **train** and **val**. After each epoch:

1. Compute the loss on `val_loader` *without* updating parameters (no optimizer step).
2. If the val ELBO is the best we've seen, save `best.pt`.
3. Use val ELBO to decide whether to **early-stop** if it stops improving.

This is the standard ML hygiene to prevent overfitting. The **test set** is touched only once, at the very end, to report a final number — never used to make training decisions.

---

## 7.9 Early stopping

The config has `early_stop_patience: 20`. Meaning:

- Track the best validation ELBO seen so far.
- After every epoch where val ELBO does *not* improve, increment a counter.
- When the counter hits 20, stop training. The model has not improved in 20 epochs — it likely won't.

This avoids wasting compute and prevents over-training. Without early stopping, training continues until `epochs` is reached even when the model has already converged.

---

## 7.10 Checkpointing

Two files saved by the trainer:

- **`best.pt`** — weights at the epoch with the best val ELBO. Loaded for final evaluation and for downstream use.
- **`last.pt`** — weights at the most recent epoch. Lets you resume training if interrupted.

A checkpoint contains the model state dict, the optimizer state (so AdaGrad's running G_t resumes correctly), and metadata (epoch, best val ELBO, config). Loaded with `torch.load()` and `model.load_state_dict()`.

---

## 7.11 Logs and CSV

Each epoch writes one row to `metrics.csv` with train/val ELBO, KL, recon, and time. This file is your friend later — open it in a spreadsheet or pandas and plot how training progressed.

The trainer also writes a `train.log` with timestamped INFO messages for human reading.

---

## 7.12 Mode switching: `model.train()` vs `model.eval()`

In PyTorch, calling `model.train()` and `model.eval()` toggles a flag that affects layers like Dropout and BatchNorm. This codebase doesn't use those, but the calls are present as good practice — and they signal intent to other readers.

The crucial *runtime* difference is whether you're inside `torch.no_grad()`:

- During **training**, autograd builds the computation graph for backprop.
- During **evaluation**, we don't need gradients, so wrap the forward pass in `with torch.no_grad():` to skip graph construction. Faster, less memory.

---

## 7.13 Mapping to the codebase

| Concept | File / function |
|---|---|
| Minibatch loader | `vae/data.py: build_mnist_loaders` |
| Training loop | `vae/trainer.py: Trainer.fit` |
| Loss computation | `vae/losses.py: sgvb_loss` |
| Weight prior penalty | `vae/losses.py: gaussian_prior_penalty` |
| Optimizer construction | `vae/trainer.py: _build_optimizer` |
| Validation pass | `vae/trainer.py: Trainer._validate` |
| Checkpoint save / load | `vae/trainer.py: _save_ckpt` / `torch.load` in scripts |
| CSV writing | `vae/trainer.py` (per-epoch hook) |

---

## 7.14 Things you can change without breaking anything

To experiment as a learner, these are safe knobs:

- `batch_size` — try 32 or 256
- `epochs` — try 5, 50, 100
- `lr` — try 0.005, 0.01, 0.05, 0.1 with AdaGrad
- `latent_dim` — 2, 5, 10, 20, 50
- `hidden_dim` — 200, 500, 1000

These break paper-fidelity:

- `optimizer: adam` (with smaller lr like 1e-3)
- `activation: relu`
- Any change to `init_std`

Both kinds are valuable to try — the first to develop intuition, the second to see how much the paper's choices matter.

---

## 7.15 Summary

- Dataset → minibatches → steps → epochs.
- Each step: zero_grad → forward → loss → backward → optimizer.step.
- Batch size 100 is paper-traditional and lets L = 1 Monte Carlo sampling work.
- AdaGrad is the paper's choice; Adam often trains faster.
- Validation tracks generalisation; checkpoints persist progress; early stopping saves compute.
- Train and eval are the same architecture but different graph construction (gradients on/off).

Next: **[Chapter 08 — Code Walkthrough](./08-code-walkthrough.md)**.
