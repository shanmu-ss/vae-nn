# Chapter 02 — The Problem the Paper Solves

Before we touch any math, let's understand what Kingma & Welling were trying to do in 2013, and why earlier methods couldn't do it. This chapter has *no equations*. It builds intuition.

---

## 2.1 The grand goal — generative modeling

Imagine you have a folder of 60,000 photos of handwritten digits (MNIST). You want a program that, when asked, can:

1. Look at any digit photo and tell you something compact about it ("this is a 7, written with a steep stroke and a short crossbar").
2. **Invent** a new digit photo that has never existed but looks like it could have come from the same person.
3. **Smoothly morph** between two digits — start as a 3, gradually become an 8.

Building such a program is the goal of **generative modeling**. The math name for what we want is:

> A model `p(x)` that assigns a sensible probability to any image x.

If we can compute or sample from `p(x)`, we can do all three tasks above. High `p(x)` means "this looks like a digit." Sampling from `p(x)` produces new digits.

The problem: writing down `p(x)` directly is hopeless. An MNIST image has 784 pixels. The space of all possible 28×28 grayscale images is unimaginably vast — a tiny tiny fraction of it looks like digits. We cannot enumerate or directly parameterise this distribution.

---

## 2.2 The latent-variable workaround

Here is the key idea — it's older than the paper but the paper made it practical.

> Instead of modelling `p(x)` directly, posit a **hidden** (or "latent") variable `z` that is much smaller and simpler than `x`, and assume `x` is *generated* from `z`.

What does this mean concretely? Imagine a person about to draw a digit. Before pen touches paper, in their head:

- Which digit (0–9)? → 1 number.
- How slanted? → 1 number.
- How thick the strokes? → 1 number.
- How big? → 1 number.
- ... a few dozen more "knobs" describing intent.

Call all those knobs together `z`. Then the actual pixels `x` are produced by some process `p(x | z)` — the muscles, the pen, the paper. We don't see `z`; we only see `x`.

This re-frames the problem. Instead of:

> "Model `p(x)` directly over 784-dim images" (impossible)

we have:

> "Model the simple `p(z)` over the 20-dim knobs, and the conditional `p(x | z)` that turns knobs into images." (much more tractable)

The two together give us `p(x)` indirectly:

```
p(x) = ∫ p(x | z) · p(z) dz
```

This is just the law of total probability — sum over every possible setting of the knobs, weighted by how likely those knobs are.

---

## 2.3 The tractability wall — and why classical methods hit it

The latent-variable idea is decades old. It works beautifully when:

- `p(x | z)` is a simple Gaussian, **and**
- `p(z)` is a simple Gaussian, **and**
- Both are linear functions of each other.

This is **factor analysis** / **PCA**. It has closed-form solutions and was the workhorse of dimensionality reduction for decades.

But MNIST images are *not* a linear function of any small set of latent knobs. The relationship is nonlinear — pen pressure interacts with stroke direction in complex ways. So we need:

- A flexible **nonlinear** mapping from `z` to the parameters of `p(x | z)`. → **A neural network.**

So far so good. But now we have a problem.

### 2.3.1 The two things we need, and why they're hard

To train a generative latent-variable model, we need to do two things:

1. **Inference**: given an image x, what was the likely z? i.e. compute the *posterior* `p(z | x)`.
2. **Learning**: tune the parameters of the model so it explains the data well, i.e. maximize `log p(x)` averaged over the dataset.

#### Why inference is hard

Bayes' rule says:

```
p(z | x) = p(x | z) · p(z) / p(x)
```

The numerator is fine — we can evaluate `p(x | z)` and `p(z)` for any specific values. But the denominator `p(x) = ∫ p(x | z) p(z) dz` is an integral over **all possible z**. For a 20-dim continuous z, that integral has no closed form when the model is a neural network. So we cannot evaluate `p(z | x)` exactly.

#### Why learning is hard

We want to maximize `log p(x)`. But `p(x)` is *the very integral we just said is intractable*. So we cannot even evaluate the thing we're trying to maximize, let alone differentiate it.

These two intractabilities are linked: if we could compute `p(x)`, inference would also follow. Both are blocked by the same integral.

---

## 2.4 Pre-2013 attempts and their pain

People had been trying to solve this for years. Three main schools:

### School 1 — MCMC (Markov Chain Monte Carlo)
Approximate the integral by drawing many samples of z and averaging. **Problem:** very slow. To train on 60,000 images you'd run a Markov chain *per image per step*. Took days even on small data.

### School 2 — Mean-field variational inference
Approximate `p(z | x)` with a simpler distribution `q(z)`, fit per data point by an inner optimisation loop. **Problem:** the inner loop is expensive — for every gradient step on the model, you re-solve a sub-optimisation per data point. Also, you get one optimisation problem per data point, so generalising to unseen x means redoing all the work.

### School 3 — Wake-Sleep algorithm (Helmholtz machine)
Train a separate "recognition network" to approximate `p(z | x)`, but with a heuristic objective. **Problem:** no clean theoretical guarantee — the objective is biased, training is unstable, results were mediocre.

By 2013, generative modelling with neural networks was a known goal but a known headache. People were stuck.

---

## 2.5 What the paper actually contributes

Kingma & Welling's 2013 paper makes three intertwined contributions that together break the tractability wall:

### Contribution 1 — A clean objective: the **ELBO**
Instead of trying to maximize the intractable `log p(x)`, derive a tractable **lower bound** on it. Maximize the bound instead. Pushing the bound up pushes the true thing up too.

The bound is:
```
log p(x) ≥ ELBO(x) = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))
```

The first term you can estimate by sampling. The second term, with the right choice of `q`, has a *closed form*. **No more intractable integrals to fight.**

### Contribution 2 — Amortised inference: the **encoder network**
Replace the per-data-point inner optimisation (Schools 2, 3) with a single neural network that maps any x to the parameters of its q(z|x). Train it once, jointly with everything else. Inference for a new x is now a single forward pass.

### Contribution 3 — The **reparameterisation trick**
Sampling `z ~ q(z|x)` blocks gradient flow — autograd cannot differentiate "sample a random number." The paper rewrites the sample as
```
z = μ(x) + σ(x) · ε,    ε ~ N(0, I)
```
The randomness is now in `ε`, which has no parameters. `z` is a smooth, differentiable function of `μ` and `σ`. Gradients flow back into the encoder. **End-to-end SGD works.**

These three things together are called the **Auto-Encoding Variational Bayes (AEVB) algorithm**, and the specific Monte Carlo estimator inside it is called the **Stochastic Gradient Variational Bayes (SGVB) estimator**. We'll unpack both names in Chapter 05.

---

## 2.6 Why "auto-encoding"?

The architecture ends up looking like a classical auto-encoder:

```
       x  →  encoder  →  z  →  decoder  →  x'
```

Compare with an auto-encoder you might have seen before:

```
classical autoencoder:        x  →  encoder  →  z (a vector)        →  decoder  →  x'
                                            (point estimate)
                              loss = ‖x - x'‖²

variational autoencoder:      x  →  encoder  →  q(z|x) (a distribution)  →  sample z  →  decoder  →  x'
                              loss = -ELBO  =  reconstruction loss  +  KL regulariser
```

Same shape, but the VAE's latent code is a *distribution* (we get a μ and σ from the encoder, not just a single z), and the loss has an extra KL term. Those two changes are what make the VAE a proper generative model — you can sample from `p(z)` afterwards and decode to get new x's.

---

## 2.7 Why MNIST?

The paper used MNIST and Frey Faces. Why these?

- **MNIST** — small (28×28), well-understood, binary or near-binary pixels (so a Bernoulli decoder is natural). Visualisable. Fits on a laptop. The benchmark for "did your generative model learn anything?"
- **Frey Faces** — continuous-valued grayscale faces, smaller dataset (~2000 frames), perfect for showing the Gaussian-decoder variant works on continuous data. Tests a different decoder.

This codebase implements both. Chapter 8 shows where each lives.

---

## 2.8 What you should take away from this chapter

1. The end goal is a `p(x)` that lets you score and sample images.
2. We avoid modeling `p(x)` directly by introducing a latent z.
3. Both inference (`p(z|x)`) and learning (`log p(x)`) are intractable because of the same integral.
4. The paper's three moves — ELBO, amortised encoder, reparameterisation — make all of this trainable end-to-end with plain SGD.
5. The architecture *looks* like an auto-encoder; the loss is what makes it a generative model.

If any of these feels hand-wavy, that's expected — the next chapters will turn each one into precise math and then into code.

Next: **[Chapter 03 — Math Foundations](./03-math-foundations.md)**.
