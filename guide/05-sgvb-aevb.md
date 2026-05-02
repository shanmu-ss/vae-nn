# Chapter 05 — SGVB and AEVB Explained

The paper has two named contributions whose names look intimidating but turn out to be simple:

- **SGVB** = Stochastic Gradient Variational Bayes (an *estimator*).
- **AEVB** = Auto-Encoding Variational Bayes (an *algorithm* that uses SGVB).

This chapter pries those acronyms apart, shows what each is, and links them to the code.

---

## 5.1 What does each letter stand for?

### SGVB — **S**tochastic **G**radient **V**ariational **B**ayes

| Letter | Meaning |
|---|---|
| **S** — Stochastic | We're using random samples to approximate something we can't compute exactly. |
| **G** — Gradient | We compute *gradients* of the objective (so we can do SGD). |
| **V** — Variational | We're doing variational inference: approximating an intractable posterior with a simpler family. |
| **B** — Bayes | The whole framework is Bayesian: priors, likelihoods, posteriors. |

So SGVB is "a way to compute stochastic gradients of the variational objective." It is an **estimator** — a formula you plug data into to get a number plus its gradient.

### AEVB — **A**uto-**E**ncoding **V**ariational **B**ayes

| Letter | Meaning |
|---|---|
| **A** — Auto | The encoder *automatically* (no inner loop) infers latent codes for any input. |
| **E** — Encoding | The architecture has an encoder (and a decoder), like a classical auto-encoder. |
| **V** — Variational | Same as in SGVB — variational inference. |
| **B** — Bayes | Bayesian framework. |

So AEVB is "a training algorithm where an encoder neural network produces variational parameters for any data point, and the whole thing is trained jointly using SGVB."

In one line:

> **AEVB is the algorithm. SGVB is the estimator that powers it. The model trained by AEVB is what we now call a VAE.**

---

## 5.2 The picture — three names for closely related things

```
                       Big idea: variational inference
                                     │
                                     │
                   ┌─────────────────┼────────────────┐
                   │                                  │
            SGVB estimator                    AEVB algorithm
            (a single equation)               (a training procedure)
                   │                                  │
                   └──────────────► uses ─────────────┘
                                     │
                                     ▼
                              VAE  (the model)
```

The "VAE" name became dominant after the paper. People rarely say "AEVB" today; they say "VAE." But the formal contributions in the paper are SGVB + AEVB.

---

## 5.3 The SGVB estimator — what it actually is

From Chapter 4 we have the ELBO:

```
ELBO = E_{q(z|x)}[log p(x|z)] − KL(q(z|x) ‖ p(z))
```

The "expectation" part has no closed form for a neural-network decoder. So we **estimate it stochastically** — by drawing samples.

The paper presents two versions of the estimator (Section 2.3 of the paper):

### SGVB version A — generic, both terms estimated by sampling

Draw L samples `z_l ~ q(z|x)` using reparameterisation, then:

```
SGVB_A(x) = (1/L) Σ_l [ log p(x | z_l) + log p(z_l) − log q(z_l | x) ]
```

Both reconstruction and KL are approximated by samples. This is the most general form — works even when KL doesn't have a closed form.

### SGVB version B — uses the closed-form KL when available

When KL has an analytical form (like Gaussian-to-Gaussian, our case), use it directly:

```
SGVB_B(x) = -KL(q(z|x) ‖ p(z))  +  (1/L) Σ_l log p(x | z_l)
```

This is **lower variance** (we don't introduce sampling noise into the KL term that we can compute exactly). The codebase uses **version B** because we have the closed-form KL for diagonal Gaussian → standard normal.

In `vae/losses.py`, version B is what `sgvb_loss()` returns (with sign flipped to be a minimisation loss).

### The role of "stochastic gradient"

The estimator is *stochastic* because of two sources of randomness:

1. The Monte Carlo sample `z_l` of the latent.
2. The minibatch sampled from the dataset.

Both inject noise. Both noises have zero mean — on average, the estimator equals the true ELBO. So **stochastic gradients of SGVB are unbiased estimates of gradients of the true ELBO**, which is exactly what SGD needs.

---

## 5.4 The AEVB algorithm — pseudocode

Here's AEVB (Algorithm 1 in the paper) in plain pseudocode:

```
Algorithm: AEVB
Input: dataset X = {x_1, ..., x_N}
       prior p(z) = N(0, I)
       likelihood p_θ(x | z)        (decoder neural net, params θ)
       variational family q_φ(z | x) (encoder neural net, params φ)

Initialise θ, φ randomly.
Repeat until convergence:
    1. Draw a minibatch X^M of M samples from X.
    2. For each x in X^M:
         a. Forward pass through encoder → (μ, log σ²).
         b. Sample ε ~ N(0, I). Set z = μ + σ * ε.    (reparameterisation)
         c. Forward pass through decoder with z → likelihood params.
         d. Compute SGVB(x) using closed-form KL + log p(x|z).
    3. Aggregate: L̃(θ, φ) = (1/M) Σ_x SGVB(x).
    4. Compute gradients ∇_θ L̃, ∇_φ L̃ via backpropagation.
    5. Update θ, φ using SGD/AdaGrad/Adam.
```

Three things make this revolutionary in 2013:

1. **Step 2a — amortised inference.** A single forward pass gives the variational parameters for any x. No inner-loop optimisation per datapoint (which earlier methods needed).
2. **Step 2b — reparameterisation.** The sampled z is a smooth function of (μ, σ), so step 4 (gradient of φ) actually works.
3. **Step 4 — joint training.** Both networks update on the same objective, simultaneously. Encoder and decoder co-evolve.

This is exactly what `vae/trainer.py:Trainer.fit()` implements.

---

## 5.5 Mapping AEVB to the code

| AEVB step | Where it lives in the codebase |
|---|---|
| Encoder forward → (μ, log σ²) | `vae/model.py: GaussianEncoder.forward` |
| Reparameterise: z = μ + σ ε | `vae/model.py: VAE.reparameterize` |
| Decoder forward → logits | `vae/model.py: BernoulliDecoder.forward` |
| Closed-form KL term | `vae/losses.py: kl_standard_normal` |
| Reconstruction term | `vae/losses.py: bernoulli_log_likelihood` |
| SGVB estimator → loss | `vae/losses.py: sgvb_loss` |
| Minibatch loop, gradient step, optimiser | `vae/trainer.py: Trainer.fit` |
| Optional weight prior | `vae/losses.py: gaussian_prior_penalty` |

If you can find each one of those lines, you understand the whole algorithm.

---

## 5.6 The "AEVB vs MAP" framing

The paper distinguishes between two types of training:

### AEVB — fully Bayesian
Maximise ELBO over both θ (decoder) and φ (encoder). What we do throughout.

### MAP-AEVB — also a prior on weights
Add a Gaussian prior `p(θ) = N(0, I)` on the decoder weights themselves. The objective becomes ELBO + log p(θ), which after dividing by N (dataset size) equals:

```
loss = -ELBO + ‖θ‖² / (2 · prior_var · N)
```

That second term is just **L2 weight decay**, scaled to the dataset size. It is implemented as `gaussian_prior_penalty()` in `vae/losses.py` and added to the loss in the trainer.

So when people say "the VAE has L2 regularisation," what they really mean is "we placed a Gaussian prior on the weights and did MAP-AEVB instead of pure AEVB." The Bayesian framing makes the regulariser principled rather than ad hoc.

---

## 5.7 Why the paper's algorithm scales

Earlier methods (Chapter 2) had per-data-point inner optimisation loops or per-step MCMC chains. They scaled like O(N · inner_steps) — basically unfeasible at N=60,000.

AEVB scales like O(N) per epoch — same as any standard neural network training. Each data point is touched once per epoch, with one forward + one backward pass. **That is why this paper made VAEs practical** and is now the foundation for diffusion models, normalising flows, and most modern generative ML.

---

## 5.8 Why "amortised" inference?

The word **amortised** is important and confusing.

In economics, "amortise" means to spread a one-time cost over many uses. Here:

- **Cost:** training the encoder network (one big upfront effort).
- **Benefit:** for any new x, inference is now a single forward pass — essentially free.

Earlier variational methods had no encoder. For each new x they ran an inner optimisation to fit q(z|x), every time. That is *not* amortised: cost paid per inference. AEVB pays the cost once during training and reuses the encoder forever.

This is the same idea as **inference networks** in modern probabilistic ML. The encoder is one of the earliest and cleanest examples.

---

## 5.9 Common confusions

### "Is SGVB just the ELBO?"
SGVB is a *stochastic estimator* of the ELBO. The ELBO is a quantity; SGVB is a way to approximate it using samples and minibatches. They have the same expected value.

### "Is AEVB the same as VAE?"
AEVB is the training algorithm. VAE is the model trained by it. People use the names interchangeably; the paper formally distinguishes them.

### "Could AEVB use MCMC instead of reparameterisation?"
Theoretically yes, but you'd lose the differentiability through the sample, so you couldn't backprop gradients into the encoder. The reparameterisation trick is what marries SGD with sampling.

### "Why is it called a 'lower bound' if we're maximising it?"
We maximise the ELBO. Because ELBO ≤ log p(x), maximising the ELBO pushes log p(x) up *along with* it. We use the bound as a stand-in for the thing we actually care about.

---

## 5.10 Summary

- **SGVB** is the equation that produces a noisy but unbiased estimate of the ELBO and its gradients.
- **AEVB** is the training procedure that uses SGVB on a model with an encoder + decoder, both jointly trained.
- The trained model is what we now call a **VAE**.
- The codebase is a literal implementation of AEVB. Every step in Algorithm 1 of the paper is a function in `vae/`.

Next: **[Chapter 06 — The Reparameterisation Trick](./06-reparameterization.md)**.
