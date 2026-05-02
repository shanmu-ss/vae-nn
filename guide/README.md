# A Beginner's Complete Guide to the Variational Auto-Encoder

A zero-to-complete walkthrough of **Auto-Encoding Variational Bayes** (Kingma & Welling, 2013) — the paper this codebase implements — written for a learner with beginner-level ML/probability experience.

---

## Who this guide is for

You are someone who:

- Has written some Python and maybe used PyTorch a little.
- Knows what a neural network is in broad strokes (layers, weights, gradient descent) but has *not* studied probability theory deeply.
- Wants to understand **what the paper is actually doing** and **why every line in the codebase exists**, not just copy a recipe.

By the end, you will be able to:

1. Explain the problem the paper solves and why classical methods fail at it.
2. Derive the ELBO (Evidence Lower Bound) and see why it is the central object.
3. Read every file in this codebase and explain it line by line.
4. Run the code, modify hyperparameters, and interpret the results.

---

## How to read this guide

Each chapter builds strictly on the previous one. Skipping is fine *only* if you've seen the material before — flag the chapter you skipped because it may bite later.

| # | Chapter | What you'll learn |
|---|---|---|
| 01 | [Setup — Zero to Running Code](./01-setup.md) | Install Python, conda env, dependencies, run the smoke test |
| 02 | [The Problem the Paper Solves](./02-the-problem.md) | Why generative modeling is hard, why earlier methods failed |
| 03 | [Math Foundations](./03-math-foundations.md) | Probability, Bayes, expectation, KL — the absolute minimum |
| 04 | [Deriving the ELBO](./04-derivation-elbo.md) | Step-by-step derivation, no skipped algebra |
| 05 | [SGVB and AEVB Explained](./05-sgvb-aevb.md) | The paper's two named algorithms, what each is |
| 06 | [The Reparameterisation Trick](./06-reparameterization.md) | Why `z = μ + σ·ε` is the heart of the paper |
| 07 | [Training Mechanics](./07-training-mechanics.md) | Epochs, batches, optimizers — beginner-level deep dive |
| 08 | [Code Walkthrough](./08-code-walkthrough.md) | Every file in the repo, explained |
| 09 | [Running Experiments](./09-running-experiments.md) | What to run, how to interpret results |
| 10 | [Glossary](./10-glossary.md) | All terms, alphabetised |

---

## A 60-second preview

The paper asks: **"Given a pile of images, can a neural network learn what an image is, well enough to invent new ones?"**

Their answer: **Yes — if you train two neural networks together (an encoder and a decoder), tie them together with the right probabilistic objective (the ELBO), and use a clever sampling trick (reparameterisation) so that gradients can flow through random samples.**

The codebase implements all three pieces:

- **Encoder** — turns an image into a *distribution* over short latent codes.
- **Decoder** — turns a sampled latent code back into an image.
- **Loss = −ELBO** — the single number that, when minimised, makes the whole system a good generative model.

Everything in the next ten chapters is unpacking that paragraph.

---

## What's in this codebase (orientation)

```
vae-nn/
├── vae/                     ← the library code
│   ├── model.py             ← encoder, decoder, VAE class
│   ├── losses.py            ← ELBO and friends
│   ├── data.py              ← MNIST + Frey loaders
│   ├── trainer.py           ← training loop
│   ├── evaluate.py          ← test ELBO + sampling
│   ├── tracking.py          ← optional MLflow
│   └── utils.py             ← config, seed, logger
├── scripts/
│   ├── train.py             ← CLI: train a model
│   └── eval.py              ← CLI: evaluate a checkpoint
├── configs/
│   ├── mnist.yaml           ← paper-faithful MNIST config
│   ├── frey.yaml            ← Frey Face config
│   └── smoke.yaml           ← tiny config for CI
├── tests/
│   ├── test_kl.py           ← analytical KL vs MC sanity
│   └── test_reparam.py      ← gradient flow sanity
├── presentation/
│   ├── vae_from_scratch.py  ← single-file pedagogical version
│   └── compare_runs.py      ← ablation study script
└── guide/                   ← you are here
```

---

Start with **[Chapter 01: Setup](./01-setup.md)**.
