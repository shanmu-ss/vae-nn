# Chapter 06 — The Reparameterisation Trick

If you only remember **one** thing from this paper, it should be this trick. Without it, the entire AEVB algorithm doesn't work.

---

## 6.1 The problem in one picture

We need to compute the gradient of the ELBO with respect to the encoder parameters φ. The ELBO contains an expectation over `z ~ q_φ(z | x)`:

```
∇_φ E_{q_φ(z|x)}[ f(z) ]    ← we need this gradient
```

The naive Monte Carlo approach: sample `z`, compute `f(z)`, differentiate.

```python
mu, log_var = encoder(x)
sigma = torch.exp(0.5 * log_var)
z = torch.normal(mu, sigma)        # ❌ sample
y = decoder(z)
loss = -y
loss.backward()                     # gradient w.r.t. mu, log_var?
```

This **does not work**. Sampling is not a differentiable operation. The gradient w.r.t. `mu` and `log_var` does not exist (or is zero — depends on your framework). The encoder receives no learning signal.

---

## 6.2 Why sampling blocks gradients

A neural-network gradient relies on the **chain rule**. Each operation must be a deterministic function whose derivative we can compute and pass through.

`torch.normal(mu, sigma)` is a stochastic operation — it consults a random number generator. Its output depends not just on `mu` and `sigma` but also on a hidden seed. The relationship "if I increase μ by ε, the sample changes by …" is not a deterministic function — it's a *distribution* over changes. Autograd cannot differentiate that.

Mathematically, `∇_φ E_{q_φ(z)}[f(z)]` is not the same as `E_{q_φ(z)}[∇_φ f(z)]` because the distribution itself depends on φ. If we naively swap, we miss the term coming from how the sampling distribution shifts when we change φ.

---

## 6.3 The trick — push randomness outside

Observation: any sample from `N(μ, σ²)` can be written as

```
z = μ + σ · ε,    where    ε ~ N(0, 1)
```

This is a **deterministic function** of (μ, σ, ε). The randomness is now confined to ε, which has *no parameters* — its distribution doesn't depend on φ.

Now `z` is a smooth, differentiable function of `μ` and `σ`. Autograd can backprop through it:

```
∂z/∂μ = 1
∂z/∂σ = ε
```

Plug into the chain rule and gradients flow back into the encoder. **Done.**

---

## 6.4 The trick in three lines of code

```python
mu, log_var = encoder(x)              # encoder produces (μ, log σ²)
std = torch.exp(0.5 * log_var)        # σ
eps = torch.randn_like(std)           # ε ~ N(0, I), no gradient
z = mu + std * eps                    # ✅ differentiable in mu and std
```

That's it. The full implementation in `vae/model.py`:

```python
@staticmethod
def reparameterize(mu: Tensor, log_var: Tensor) -> Tensor:
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std
```

Five lines, no imports, no special PyTorch features. The "trick" is conceptual, not implementation.

---

## 6.5 Why it works — the formal statement

The reparameterisation trick says: if we can write `z = g_φ(x, ε)` where `ε ~ p(ε)` is independent of φ, then

```
∇_φ E_{q_φ(z|x)}[f(z)]  =  ∇_φ E_{p(ε)}[f(g_φ(x, ε))]
                        =  E_{p(ε)}[∇_φ f(g_φ(x, ε))]
```

The crucial swap: the expectation is now over `ε` (whose distribution doesn't depend on φ), so we can move the gradient *inside* the expectation. Monte Carlo on the right-hand side gives unbiased estimates of the gradient on the left. Pure mathematics.

Without the trick, the swap is invalid (because the distribution `q_φ` depends on φ). With it, the swap is exact.

---

## 6.6 Why a Gaussian — could we use other distributions?

The trick works for any distribution that admits a *differentiable* sampler of the form `z = g_φ(x, ε)` with parameter-free noise ε. Some examples:

| Distribution | Reparameterisation |
|---|---|
| Gaussian | z = μ + σ · ε,  ε ~ N(0, I) |
| Uniform | z = a + (b − a) · ε,  ε ~ U(0, 1) |
| Exponential | z = -log(ε) / λ,  ε ~ U(0, 1) |
| Laplace | z = μ + b · sign(ε - 0.5) · log(1 - 2|ε - 0.5|) |

But not all distributions are reparameterisable easily — discrete categoricals, for example, need different tricks (Gumbel-softmax, REINFORCE).

The Gaussian is the workhorse because it's universally available, has a closed-form KL with itself, and is a sensible model for many continuous quantities.

---

## 6.7 Common confusion: "Why log-variance and not variance?"

We parameterise the encoder to output `log σ²` rather than `σ²`. Two reasons:

1. **Positivity for free.** Variance must be ≥ 0. A neural net that outputs raw real numbers cannot guarantee this. But if we output `log σ²` (which can be any real number) and exponentiate when we need σ², positivity is automatic.

2. **Numerical stability.** Variances close to zero or very large cause `log(σ²)` and divisions by σ² to blow up. Working in log-space keeps everything in a stable range like [-7, 7].

Then in code:

```python
std = torch.exp(0.5 * log_var)        # σ = exp(½ · log σ²) = √σ²
```

---

## 6.8 What gradient actually flows where

After applying the trick, here's the gradient picture for a single data point:

```
loss
  ↑
log_lik ← logits ← decoder(z) ← z = μ + σ·ε
                                │      │
                                │      └── (no grad — ε is fixed noise)
                                │
                                ↓ chain rule splits here
                                │
                               (μ, σ)
                                │
                            encoder(x)
                                │
                              x  (input)
```

So `∂loss/∂(encoder params)` = `(∂loss/∂z) · (∂z/∂μ_or_σ) · (∂μ_or_σ/∂φ)`. All three factors are well-defined real numbers, so the chain rule produces a finite gradient. Autograd assembles this automatically — we never compute it by hand.

---

## 6.9 The unit test that guarantees this works

`tests/test_reparam.py`:

```python
def test_reparam_grads() -> None:
    cfg = VAEConfig(input_dim=20, hidden_dim=16, latent_dim=4, decoder_type="bernoulli")
    model = VAE(cfg)
    x = torch.rand(8, 20)
    out = model(x)

    loss = out["decoder_out"].sum()
    loss.backward()

    enc_grads_exist = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.parameters()
    )
    assert enc_grads_exist, "Encoder received no gradient — reparam trick broken"
```

Translation: build a tiny VAE, push some random input through, sum the decoder logits, backprop. **Then check that the encoder parameters received non-zero gradient.** If you remove the reparam trick, this test fails — the assertion catches the silent failure mode.

---

## 6.10 Frequently asked questions

### "Where does the noise ε come from each step?"
PyTorch's `torch.randn_like(std)` calls a pseudo-random generator. Each step gets a fresh ε. Different ε per data point per step.

### "Could I sample multiple ε's per data point?"
Yes — that's the L > 1 case. The paper's argument is that L = 1 is enough when batch size ≥ 100. Larger L gives lower-variance gradients but L× more compute. The codebase uses L = 1.

### "What if I really want σ to be exactly zero (no randomness)?"
Then the encoder is collapsing to a deterministic mapping, and the KL term will explode (it pushes σ to be 1). In a well-trained VAE σ stays in a sensible range, balancing reconstruction and regularisation.

### "Can I think of this as 'noise injection'?"
Yes — adding ε·σ to μ is exactly noise injection during training. It also doubles as a regulariser: the decoder learns to be robust to small perturbations in z, which generalises better than a deterministic auto-encoder.

### "What about discrete latents?"
The basic trick doesn't apply. You need REINFORCE (high variance), Gumbel-softmax (continuous relaxation), or other techniques. This is one reason VAEs with continuous latents are far more common than discrete ones.

---

## 6.11 The trick's place in history

Before 2013, computing gradients through stochastic operations either required:

- Score-function (REINFORCE) estimators, which are unbiased but extremely high-variance. Often unusable on large neural networks.
- Heuristic methods like wake-sleep, which lack guarantees.

The reparameterisation trick gave a **low-variance, unbiased, exact** way to compute gradients of expectations — for the entire family of "location-scale" distributions. It is the single most important technical contribution of the AEVB paper, and it shows up in:

- VAEs (this paper)
- Normalising flows
- Diffusion models (training relies on similar tricks)
- Score-based generative models
- Bayesian neural networks

It's hard to overstate how much modern generative ML rests on this five-line idea.

---

## 6.12 Summary

- We needed gradients of `E_{q_φ(z|x)}[f(z)]` with respect to φ.
- Sampling is not differentiable; the naive approach gives no gradient to the encoder.
- The trick: rewrite `z ~ N(μ, σ²)` as `z = μ + σ · ε` with `ε ~ N(0, I)`.
- The randomness now lives in parameter-free ε; z is a smooth function of (μ, σ) and gradients flow.
- Five lines of code; central to the entire field.

Next: **[Chapter 07 — Training Mechanics](./07-training-mechanics.md)**.
