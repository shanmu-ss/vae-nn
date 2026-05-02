# Chapter 03 — Math Foundations

The bare minimum probability and information theory you need to read the rest of the guide. We assume you know algebra, basic calculus (derivatives), and what a function is. **Nothing more.**

If you already know what KL divergence is, skim section headings and move on. If you've never heard of expectation, read every word.

---

## 3.1 Probability distributions — quick refresher

A **probability distribution** assigns a number (a probability density or mass) to every possible outcome.

### Discrete vs continuous

- **Discrete**: outcomes are countable. Coin flip: P(heads) = 0.5, P(tails) = 0.5. Probabilities sum to 1.
- **Continuous**: outcomes are real numbers (or vectors). We use a **density function** `p(x)`. The probability of an exact value is zero; only intervals have meaningful probability:
  ```
  P(a ≤ x ≤ b) = ∫_a^b p(x) dx
  ```

For our VAE work, both `x` (an image) and `z` (a latent code) are continuous-valued vectors, so we'll use density functions throughout.

### The two distributions you need to recognise

**1. Gaussian (Normal) distribution** — the bell curve.
Univariate: `N(μ, σ²)` with mean μ and variance σ².
```
p(x) = (1 / √(2π σ²)) · exp( -(x - μ)² / (2σ²) )
```
Multivariate diagonal: `N(μ, diag(σ²))` for vectors. Each coordinate independent, with its own μ and σ². Density is just the product of univariate densities.

**2. Bernoulli distribution** — biased coin flip.
For a single binary x ∈ {0, 1} with probability π of being 1:
```
p(x | π) = π^x · (1 - π)^(1 - x)
```
For 784 pixels of binarised MNIST, we use 784 *independent* Bernoullis, one per pixel.

These two distributions cover the entire codebase.

---

## 3.2 Joint, marginal, conditional

If you have two random variables `x` and `z`:

- **Joint** `p(x, z)` — probability density for both at once.
- **Marginal** `p(x)` — probability density for x alone, after summing/integrating out z:
  ```
  p(x) = ∫ p(x, z) dz
  ```
- **Conditional** `p(x | z)` — probability density of x assuming z is known:
  ```
  p(x | z) = p(x, z) / p(z)
  ```

These three relationships are the entire foundation. You will see them everywhere.

---

## 3.3 Bayes' rule — the direction-flipper

You have `p(x | z)` (forward: cause → effect). You want `p(z | x)` (inverse: effect → cause). Bayes' rule:

```
p(z | x) = p(x | z) · p(z) / p(x)
```

In words:
- `p(z | x)` is the **posterior** — what we believe about z after seeing x.
- `p(x | z)` is the **likelihood** — how well z explains x.
- `p(z)` is the **prior** — what we believe about z before seeing anything.
- `p(x)` is the **evidence** or **marginal likelihood** — probability of x under our model, averaged over all z.

In the VAE:
- The **decoder** parameterises `p(x | z)`.
- The **prior** `p(z) = N(0, I)` is fixed.
- We want the posterior `p(z | x)` for inference.
- The evidence `p(x)` is intractable (Chapter 2), which is the entire problem.

---

## 3.4 Expectation — averaging

The **expected value** of a function f(x) under a distribution p is:

```
E_{p(x)}[f(x)] = ∫ f(x) · p(x) dx       (continuous)
              = Σ_x f(x) · p(x)         (discrete)
```

It's a weighted average of f(x), weighted by how likely each x is.

### Two ways to compute an expectation

**Analytical** — when the integral has a closed form. Example: `E_{N(0, 1)}[x²] = 1` (this is the variance of a standard normal).

**Monte Carlo** — when there's no closed form, sample from p and average f over the samples:
```
E_p[f(x)] ≈ (1/N) Σ_{i=1..N} f(x_i),    x_i ~ p(x)
```
The more samples, the smaller the error. The catch: each sample costs compute.

In the VAE, the reconstruction term in the ELBO is an expectation we cannot compute analytically, so we use Monte Carlo with **just one sample** — see Chapter 5.

---

## 3.5 Logarithms — and why we use them

We work with `log p(x)` instead of `p(x)`. Three reasons:

1. **Numerical stability.** `p(x)` for a 784-pixel image is something like `1e-200`. `log p(x)` is a normal-sized number like `-460`.
2. **Products become sums.** If pixels are independent: `p(x) = Π_i p(x_i)`. Taking log: `log p(x) = Σ_i log p(x_i)`. Sums are kinder to compute than products.
3. **Differentiation is well-behaved.** Gradient of a log is `(1/p) · ∂p/∂θ` — a manageable expression.

You will see `log p`, `log q`, and `log` of likelihoods on every line of the loss code. It's all the same trick.

---

## 3.6 KL divergence — measuring how different two distributions are

If you have two distributions `q(z)` and `p(z)` over the same space, the **Kullback-Leibler divergence** measures how much q "differs from" p:

```
KL(q ‖ p) = ∫ q(z) · log[ q(z) / p(z) ] dz
          = E_{q(z)}[ log q(z) - log p(z) ]
```

Three things to know:

1. **KL ≥ 0** always. It's zero if and only if q and p are the same distribution.
2. **Asymmetric**: `KL(q ‖ p) ≠ KL(p ‖ q)` in general. Order matters.
3. **Closed form for two Gaussians.** This is the magic that makes the ELBO tractable.

### KL between two diagonal Gaussians (the formula we use)

For `q = N(μ, diag(σ²))` and `p = N(0, I)` (latent dim = J):

```
KL(q ‖ p) = -½ Σ_{j=1..J} ( 1 + log(σ_j²) − μ_j² − σ_j² )
```

This is **Appendix B** of the paper. Memorise the *shape* of this formula because it appears verbatim in `vae/losses.py`:

```python
def kl_standard_normal(mu, log_var):
    return -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=1).mean()
```

That one line is doing the entire KL term of the loss.

---

## 3.7 Why `log_var` instead of `var`?

The neural network outputs *log-variance*, not variance. Two reasons:

1. **Variance must be positive.** A network that outputs raw real numbers cannot guarantee positivity. If we predict log(σ²), exponentiating it gives a positive σ² automatically.
2. **Numerical stability.** Variances near zero cause divisions and logs to blow up. Log-variances stay in a comfortable range like [-7, 7].

Then `σ = exp(0.5 · log_var)` whenever we need σ.

---

## 3.8 Jensen's inequality — the bound-builder

For a **concave** function f (one that bends down — `log` is concave), and a random variable X:

```
E[f(X)] ≤ f(E[X])
```

Equivalent flipped form: for **convex** f, `f(E[X]) ≤ E[f(X)]`.

This single inequality is what produces the ELBO. We'll apply it once in Chapter 4 and the lower bound just falls out.

Visual intuition: if f is concave, the chord connecting any two points on its graph lies *below* the curve. Averaging y-values (the chord's midpoint) gives a smaller number than evaluating at the average x.

---

## 3.9 Optimisation — the gradient-descent picture

Training a neural network means finding parameters `θ` that minimise some loss `L(θ)`. We do it iteratively:

1. Compute the gradient `∇L(θ)` — direction of steepest increase.
2. Move slightly in the *opposite* direction: `θ ← θ - η · ∇L(θ)`. (η is the learning rate.)
3. Repeat.

For neural networks, `∇L` is computed by **backpropagation** (chain rule applied through the computation graph). PyTorch does this automatically when you call `.backward()`.

There's a catch we run into in Chapter 6: backprop only works if every operation in the graph is differentiable. **Sampling a random number is not.** That's the obstacle the reparameterisation trick removes.

---

## 3.10 Stochastic gradient descent (SGD) and minibatches

Computing `∇L` over the full dataset every step is too slow. Instead, we approximate the gradient by computing it on a **minibatch** — a small random subset of the data. This is **stochastic gradient descent**.

- Each minibatch gives a noisy but unbiased estimate of the true gradient.
- Many small noisy steps converge faster than few slow exact steps.
- Batch size 100 (paper default) is a good trade-off: enough samples to average out noise, small enough to fit in memory and update fast.

Chapter 7 explores epoch / batch / step terminology in more detail.

---

## 3.11 Cheat-sheet of symbols you'll see throughout

| Symbol | Meaning |
|---|---|
| `x` | a data point (an image), shape (D,) where D = 784 for MNIST |
| `z` | a latent code, shape (Nz,) where Nz = 20 typically |
| `D` | data dimensionality (e.g., 784) |
| `Nz` or `J` | latent dimensionality |
| `B` or `M` | batch size (e.g., 100) |
| `N` | total dataset size (e.g., 60,000 for MNIST) |
| `θ` | parameters of the **decoder** (generative model) |
| `φ` | parameters of the **encoder** (recognition model) |
| `p(z)` | prior over latents — N(0, I) |
| `p_θ(x | z)` | decoder likelihood |
| `q_φ(z | x)` | encoder approximate posterior |
| `μ`, `σ` (or `log_var`) | parameters of the encoder's Gaussian |
| `ε` | unit Gaussian noise: ε ~ N(0, I) |

---

## 3.12 Sanity test — can you read these?

Before moving on, you should be able to translate each into English:

1. `z ~ N(0, I)` → "z is sampled from a standard multivariate normal."
2. `E_{q(z|x)}[log p(x|z)]` → "the expectation of the log-likelihood under the encoder's distribution."
3. `KL(q(z|x) ‖ p(z))` → "the KL divergence from the encoder's distribution to the prior."
4. `∇_φ ELBO` → "gradient of the ELBO with respect to the encoder's parameters."

If any of those are still fuzzy, re-read the relevant section. Don't push forward with shaky foundations — the next chapter does real algebra on top of these.

Next: **[Chapter 04 — Deriving the ELBO](./04-derivation-elbo.md)**.
