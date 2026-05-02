# Chapter 04 — Deriving the ELBO, Step by Step

This chapter does the algebra that turns "an intractable integral" into "a loss function." Every step is shown — no skips. By the end you'll see exactly where the ELBO comes from and why the loss in `vae/losses.py` looks the way it does.

---

## 4.1 The starting point — what we want

We want to maximize the **log marginal likelihood** (a.k.a. log evidence) of our data under the model:

```
maximise   log p_θ(x)
```

For a dataset of N independent images we'd actually maximise `Σ_i log p_θ(x_i)`, but the per-sample story is the same — we'll work on a single x.

The marginal is, by the law of total probability:

```
p_θ(x) = ∫ p_θ(x, z) dz = ∫ p_θ(x | z) · p(z) dz
```

This integral is intractable in general (Chapter 2). We need a workaround.

---

## 4.2 Introducing q(z | x)

We bring in an **arbitrary** distribution `q_φ(z | x)` over the latents (we'll later make it a Gaussian whose parameters come from the encoder). For now it's just *any* density — the math works for any q.

The trick is to multiply and divide by `q_φ(z | x)` inside the integral:

```
log p_θ(x) = log ∫ p_θ(x, z) dz
           = log ∫ q_φ(z | x) · [ p_θ(x, z) / q_φ(z | x) ] dz
```

This is a sneaky algebraic rewrite — we haven't changed anything yet. But notice the integral is now an **expectation under q**:

```
log p_θ(x) = log E_{q_φ(z | x)} [ p_θ(x, z) / q_φ(z | x) ]
```

We've turned an integral into an expectation. That's progress because we know how to handle expectations (Monte Carlo, analytical formulas for nice cases).

---

## 4.3 Applying Jensen's inequality

Recall from Chapter 3: for a concave function f (and `log` is concave),

```
log E[Y] ≥ E[log Y]
```

Apply this to `Y = p_θ(x, z) / q_φ(z | x)`:

```
log p_θ(x) = log E_q [ p_θ(x, z) / q_φ(z | x) ]
           ≥      E_q [ log( p_θ(x, z) / q_φ(z | x) ) ]
```

The right-hand side is the **ELBO** (Evidence Lower BOund):

```
ELBO(x; θ, φ)  =  E_{q_φ(z | x)} [ log p_θ(x, z) - log q_φ(z | x) ]
```

This is our optimisation target. Maximising ELBO maximises a *lower bound* on `log p_θ(x)`.

> 🔑 **The whole trick in one line.** Jensen's inequality let us pull the `log` *inside* the expectation, where it becomes a sum of two log-terms we can compute.

---

## 4.4 The two-term decomposition

Let's expand `p_θ(x, z) = p_θ(x | z) · p(z)` (chain rule of probability):

```
ELBO  =  E_q [ log( p_θ(x | z) · p(z) ) - log q_φ(z | x) ]
      =  E_q [ log p_θ(x | z) ]  +  E_q [ log p(z) - log q_φ(z | x) ]
      =  E_q [ log p_θ(x | z) ]  −  E_q [ log q_φ(z | x) - log p(z) ]
                                    └────────── KL(q ‖ p) ─────────┘
      =  E_q [ log p_θ(x | z) ]  −  KL( q_φ(z | x)  ‖  p(z) )
```

So:

```
┌────────────────────────────────────────────────────────────────┐
│                                                                │
│   ELBO  =  E_{q_φ(z|x)}[ log p_θ(x | z) ]  −  KL(q_φ(z|x) ‖ p(z))  │
│           ──────────────────────────         ──────────────────    │
│           "reconstruction"                   "regularisation"    │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

This is the form that `vae/losses.py` computes. **Two terms, both tractable** with the right design choices.

---

## 4.5 Why this decomposition is beautiful

Each term has an interpretable role:

### Term 1 — Reconstruction `E_q[log p_θ(x | z)]`
- Encode x → sample z ~ q(z | x) → decode z → check how well the decoder put high probability on the original x.
- High when the model can faithfully reconstruct x via the latent.
- Pulls the encoder/decoder to be informative — the encoder must put z somewhere the decoder can use.

### Term 2 — KL regulariser `KL(q(z | x) ‖ p(z))`
- Penalises the encoder for moving its distribution too far from the prior.
- Without this, the encoder could memorise each x by mapping it to a unique z and the decoder could reproduce it perfectly — no real generalisation, no useful latent space, no ability to sample new x.
- This term is what makes the VAE a *generative* model, not just a clever auto-encoder.

The two terms are in **tension**. Reconstruction wants the encoder to use lots of latent capacity (so each x gets its own z); KL wants the encoder to look as similar to N(0, I) as possible (no information about x at all). The optimal trade-off is what we train for.

---

## 4.6 The KL term — closed form for Gaussians

We choose:
- `p(z) = N(0, I_J)` — standard normal prior over J latent dims.
- `q_φ(z | x) = N(μ_φ(x), diag(σ_φ²(x)))` — diagonal Gaussian whose μ and σ come from the encoder.

For these two, KL has a closed form (derived in Appendix B of the paper). Skipping the algebra (it's a few lines of moving log densities around), the result is:

```
KL(q ‖ p) = -½ Σ_{j=1..J} ( 1 + log σ_j² − μ_j² − σ_j² )
```

**This is the line we wrote in code.** Per-sample, sum over latent dims. For a batch we average.

```python
kl_per_sample = -0.5 * torch.sum(
    1.0 + log_var - mu.pow(2) - log_var.exp(),
    dim=1,
)
kl = kl_per_sample.mean()
```

No sampling needed for this term. It is a deterministic function of the encoder's outputs.

---

## 4.7 The reconstruction term — Monte Carlo with one sample

The reconstruction term is `E_q[log p_θ(x | z)]`. The expectation is over `z`, and there's no closed form when the decoder is a neural network.

We approximate it with **L** Monte Carlo samples:

```
E_q[log p_θ(x | z)]  ≈  (1/L) Σ_{l=1..L} log p_θ(x | z_l),    z_l ~ q_φ(z | x)
```

The paper's argument (Section 2.3): when the **minibatch size M is ≥ 100**, the per-sample noise (using just L=1) averages out across the batch. So we use `L = 1` — a single z per data point per step. This is what the codebase does and is dramatically cheaper than larger L.

So the practical reconstruction term in our SGVB estimator is just:

```
log p_θ(x | z̃),    z̃ = μ + σ · ε,    ε ~ N(0, I)
```

For binary MNIST, `log p_θ(x | z)` is a Bernoulli log-likelihood — implemented as negative BCE-with-logits in `bernoulli_log_likelihood`. For continuous Frey, it's a Gaussian log-likelihood in `gaussian_log_likelihood`.

---

## 4.8 Putting it all together — the SGVB estimator

The **Stochastic Gradient Variational Bayes (SGVB)** estimator of the ELBO that we actually compute on a minibatch:

```
SGVB(x)  =  log p_θ(x | z̃)  −  KL(q_φ(z | x) ‖ p(z))
            (one MC sample)     (closed form)
```

For a minibatch of size M, we average:

```
SGVB_minibatch  =  (1/M) Σ_{i=1..M} SGVB(x_i)
```

Since PyTorch optimisers minimise, the **loss** is the negative SGVB:

```
loss = -SGVB_minibatch
```

Backprop through this with respect to both θ (decoder) and φ (encoder). The reparameterisation trick (next chapter) is what allows the gradient to flow through `z̃`.

---

## 4.9 The gap between ELBO and `log p(x)`

Earlier we said `log p(x) ≥ ELBO`. **How big is the gap?** It turns out:

```
log p_θ(x) − ELBO(x)  =  KL( q_φ(z | x)  ‖  p_θ(z | x) )
```

The gap is the KL divergence between our **approximate posterior** `q_φ(z | x)` and the **true posterior** `p_θ(z | x)`. Two consequences:

1. The bound is tight if and only if our encoder learns the true posterior. We'll never quite get there with a diagonal Gaussian, but the gap stays small in practice.
2. Maximising the ELBO **simultaneously** (a) increases `log p_θ(x)` and (b) decreases `KL(q ‖ p_θ)` — pushing the encoder toward the true posterior. One objective, two wins.

This is the deep beauty of the formulation. There's no "approximation error" we have to worry about separately — it's wrapped into the same objective.

---

## 4.10 What the loss looks like in the codebase

Putting Chapter 4 together with `vae/losses.py`:

```python
# 1. Closed-form KL term  (Section 4.6)
kl = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=1).mean()

# 2. Monte Carlo reconstruction term, L=1  (Section 4.7)
#    For Bernoulli decoder:
nll = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)
log_lik = -nll.mean()       # log-likelihood (BCE is negative log-lik)

# 3. ELBO and loss (Section 4.8)
elbo = log_lik - kl
loss = -elbo                # we minimise the negative
```

**Three lines do the whole job.** Everything else is plumbing.

---

## 4.11 Common confusions to watch out for

### "Why is loss positive when ELBO is negative?"
ELBO is naturally negative for high-dimensional images (log of a tiny density). `loss = -ELBO` flips the sign, so loss is positive. They mean the same thing — minimise loss, maximise ELBO.

### "Where did the integrals go?"
They became expectations. Expectations under Gaussians have closed forms (KL term) or are estimated by single samples (recon term). Neither integral is computed numerically.

### "Why is the encoder's σ in the loss but ε is not?"
ε is freshly sampled noise with no parameters. It's drawn each step but contributes no learnable signal. The encoder's σ scales how much that noise matters.

### "Why don't we sample z multiple times?"
We could (set L > 1) but the paper proves L = 1 is enough when batch size ≥ 100, and it's L× cheaper. The codebase hard-codes L = 1.

---

## 4.12 Recap — the chain of reasoning in one block

```
We want:           maximise log p(x)              <-- intractable
Trick:             multiply/divide by q(z|x)
Jensen's:          log E_q[...] ≥ E_q[log ...]
Result:            ELBO = E_q[log p(x|z)] − KL(q‖p)
                            ↑                ↑
                    Monte Carlo            closed form
                    (L=1 sample)           (Gaussian KL)
Optimise:          loss = -ELBO, do SGD
```

That's the entire derivation. Every other equation in the paper is a footnote on these five lines.

Next: **[Chapter 05 — SGVB and AEVB Explained](./05-sgvb-aevb.md)**.
