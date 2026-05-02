# Chapter 10 — Glossary

All terms used in this guide and the codebase, alphabetised. If you encounter an unfamiliar word elsewhere in the guide, look it up here first.

---

### AdaGrad
An optimizer that adapts the learning rate per parameter based on the historical sum of squared gradients. Parameters that received large gradients get smaller updates over time. The paper uses AdaGrad. PyTorch: `torch.optim.Adagrad`.

### Adam
A modern adaptive optimizer combining momentum and adaptive scaling. Trains faster than AdaGrad on most problems. Not paper-faithful but useful as an ablation. PyTorch: `torch.optim.Adam`.

### AEVB (Auto-Encoding Variational Bayes)
The training algorithm in Kingma & Welling 2013. Uses an encoder neural network for amortised inference and trains both encoder and decoder jointly via SGVB on the ELBO objective.

### Amortised inference
The idea of training a neural network (the encoder) to produce inference parameters in one forward pass, instead of running an inner optimisation loop per data point. The setup cost is amortised across all future inferences.

### Backpropagation
The chain rule applied to a computation graph to compute gradients of a loss with respect to all parameters. PyTorch's `loss.backward()` performs this automatically.

### Batch / minibatch
A small subset of the training data processed together in one optimization step. Default in this codebase is 100.

### Batch size (M)
Number of examples per minibatch. Paper's default: 100. Matters because the SGVB justification for L=1 sampling requires M ≥ 100.

### Bayes' rule
The formula `p(z|x) = p(x|z) · p(z) / p(x)` that flips a conditional. Foundation of the whole framework.

### Bernoulli distribution
Probability distribution over a binary outcome `{0, 1}` with parameter π = P(x=1). Used as the likelihood for binarised MNIST pixels.

### Binarised MNIST
MNIST with each pixel converted to {0, 1} by thresholding at 0.5. The paper uses this; it makes a Bernoulli decoder appropriate.

### BCE (binary cross-entropy)
Loss function that equals the negative log-likelihood of a Bernoulli model. PyTorch's `binary_cross_entropy_with_logits` is numerically stable and used as the reconstruction term for the Bernoulli decoder.

### Checkpoint
A saved snapshot of the model (and optimizer) state, written to disk during training. We save `best.pt` (best validation ELBO) and `last.pt` (most recent).

### CUDA
NVIDIA's parallel computing platform, used by PyTorch to run tensors on GPU. `torch.cuda.is_available()` checks if a GPU is usable.

### Decoder
The neural network parameterising `p(x | z)` — maps a latent code z back to image space. In this codebase: `BernoulliDecoder` or `GaussianDecoder`.

### ELBO (Evidence Lower BOund)
The lower bound on `log p(x)` that we maximise during training:
```
ELBO = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))
```

### Encoder
The neural network parameterising `q(z | x)` — maps an image x to the parameters (μ, σ) of a Gaussian over latent codes. In this codebase: `GaussianEncoder`.

### Epoch
One full pass over the training dataset. With N=54,000 and batch=100, an epoch is 540 gradient steps.

### Evidence
Another name for the marginal likelihood `p(x) = ∫ p(x|z) p(z) dz`. Generally intractable.

### Expectation
The weighted average of a function under a distribution: `E_p[f(x)] = ∫ f(x) p(x) dx`.

### Forward pass
Running input data through a neural network to produce an output. In our case: x → encoder → (μ, σ) → reparameterise → z → decoder → reconstruction.

### Frey Face dataset
A small dataset of grayscale faces (28×20 pixels, ~2000 frames) used by the paper for the Gaussian-decoder experiments.

### Gaussian (Normal) distribution
The bell curve. Univariate `N(μ, σ²)`; multivariate `N(μ, Σ)`. We use diagonal Gaussians (Σ = diag(σ²)) for both encoder and Gaussian decoder.

### Generative model
A model that learns `p(x)`, allowing both scoring (probability of x) and sampling (drawing new x).

### Gradient
The vector of partial derivatives of a loss with respect to model parameters. Tells you which way to move parameters to decrease loss.

### Jensen's inequality
For a concave function `f`: `E[f(X)] ≤ f(E[X])`. Applied to `log` to derive the ELBO from `log p(x)`.

### KL divergence (Kullback-Leibler)
A measure of how different two distributions are: `KL(q ‖ p) = E_q[log q − log p]`. Always ≥ 0; zero only when q = p. Has a closed form for two Gaussians (Appendix B).

### Latent variable
An unobserved variable in the model. In a VAE, `z` is the latent variable representing "the hidden cause that produced x."

### Learning rate (lr)
Scalar that controls the step size of gradient updates. Too large → divergence; too small → slow training. Paper uses lr=0.02 with AdaGrad on MNIST.

### Likelihood
`p(x | z)`: the probability of observing x given a particular latent z. Parameterised by the decoder.

### Linear scaling rule
Heuristic: doubling batch size, double the learning rate. Holds approximately for SGD, less so for Adam.

### Log-likelihood
`log p(x | z)`. Working in log-space avoids numerical underflow and turns products into sums.

### Log-variance (log_var)
`log(σ²)`. The encoder predicts log-variance instead of variance for positivity and numerical stability.

### Loss
The scalar quantity the optimizer minimises. In a VAE: `loss = -ELBO`.

### MAP estimation
**M**aximum **A** **P**osteriori — find θ that maximises `p(θ | x) ∝ p(x | θ) p(θ)`. With a Gaussian prior on weights, this is equivalent to maximum-likelihood + L2 regularisation.

### MAP-AEVB
Variant of AEVB that places a prior on the model parameters and includes a `log p(θ)` term in the objective. Implemented as `gaussian_prior_penalty` in `vae/losses.py`.

### Marginal likelihood
`p(x) = ∫ p(x | z) p(z) dz`. The "evidence." Generally intractable.

### MCMC (Markov Chain Monte Carlo)
A family of sampling-based inference methods. Pre-VAE state of the art for Bayesian inference but slow.

### Minibatch
Same as batch — a small group of training examples processed together.

### MLflow
Optional experiment tracking tool. Records hyperparameters, metrics, and artifacts. Enabled with `--mlflow`.

### MNIST
Dataset of 70,000 handwritten digits, 28×28 grayscale. Standard benchmark.

### Monte Carlo
Numerical approximation by random sampling. The reconstruction term in the ELBO is estimated by Monte Carlo with one sample (L=1).

### Mu (μ)
Mean of a Gaussian. Output of the encoder per latent dimension; output of the Gaussian decoder per output dimension.

### N(μ, σ²)
Univariate normal distribution with mean μ and variance σ². For multivariate, `N(μ, Σ)` with covariance matrix Σ.

### Negative ELBO
`-ELBO`. The actual loss minimised by the optimizer.

### Optimizer
Algorithm that updates parameters using gradients. AdaGrad, Adam, SGD are common. PyTorch: `torch.optim.*`.

### Posterior
`p(z | x)`: belief about z after observing x. The thing we want for inference; intractable in general.

### Posterior collapse
A failure mode where `q(z | x)` matches the prior for all x — the encoder ignores the input and the decoder learns to produce the average output. Diagnosed by KL → 0.

### Prior
`p(z)`: belief about z before observing anything. We fix it to standard normal `N(0, I)`.

### PyTorch
The deep learning framework this codebase uses. Tensor operations + autograd + `nn.Module`.

### Reparameterisation trick
Rewriting `z ~ N(μ, σ²)` as `z = μ + σ · ε` with `ε ~ N(0, I)`. Makes the sample differentiable in (μ, σ), enabling end-to-end backprop.

### REINFORCE
Score-function gradient estimator. Works for stochastic operations but has very high variance. Reparameterisation is preferred when applicable.

### Sampling
Drawing a value from a distribution. `torch.randn` for standard normal. The reparameterisation trick is needed to make sampling differentiable in autograd.

### SGD (stochastic gradient descent)
Gradient descent using minibatch-estimated gradients. The basic optimization recipe; vanilla version is rarely used today, replaced by AdaGrad/Adam.

### SGVB (Stochastic Gradient Variational Bayes)
The Monte Carlo estimator of the ELBO that powers AEVB. Has two variants (A: both terms sampled; B: closed-form KL + sampled recon). This codebase uses variant B.

### Sigma (σ)
Standard deviation. We compute it from log-variance as `σ = exp(0.5 · log_var)`.

### State dict
PyTorch term for the dictionary of all parameter tensors in a module. Saved with `torch.save(model.state_dict(), path)`.

### Step (iteration)
One forward + backward + optimizer update on one minibatch.

### Tanh
The hyperbolic tangent activation function. Outputs in (-1, 1). The paper uses tanh exclusively. Smoother than ReLU; less prone to dead neurons; less prone to KL collapse on small networks.

### TensorBoard
Visualisation tool for training metrics. Optional; enabled by writing to a `tb/` log dir.

### TorchVision
Companion library to PyTorch with datasets (MNIST, CIFAR, etc.) and image transforms.

### Validation set
A held-out portion of training data used to monitor generalisation and decide on early stopping.

### Variational inference
Approximating an intractable posterior `p(z|x)` with a tractable distribution `q(z|x)` by minimising KL divergence. The "V" in SGVB and AEVB.

### VAE (Variational Auto-Encoder)
The model resulting from training with AEVB. Encoder + decoder + reparameterisation + ELBO.

### Wake-Sleep algorithm
Pre-AEVB algorithm for training generative models with recognition networks. Heuristic objective; superseded by AEVB.

### Weight decay
L2 regularisation on neural network weights. In this codebase, derived from the Gaussian weight prior in MAP-AEVB.

### YAML
Human-readable config file format. All hyperparameters live in `configs/*.yaml`.

### z (latent code)
The hidden, lower-dimensional representation produced by the encoder and consumed by the decoder.

### β-VAE
A VAE variant that scales the KL term by a coefficient β. β > 1 encourages disentangled latents; β < 1 prioritises reconstruction. Not in this codebase; mentioned as a follow-on experiment.
