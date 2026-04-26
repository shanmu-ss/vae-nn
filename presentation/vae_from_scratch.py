"""
================================================================================
 Variational Auto-Encoder — From Scratch in Pure PyTorch
 Reference: Kingma & Welling (2013), "Auto-Encoding Variational Bayes"
            arXiv:1312.6114
================================================================================

PURPOSE OF THIS FILE
--------------------
A single, self-contained, heavily-commented implementation of a VAE for the
purpose of *teaching* and *defending* the model in a presentation. Every line
that matters is annotated with the "why" (the math / the paper) as well as
the "what" (the code).

We use PURE PyTorch — no Lightning, no Keras, no high-level wrappers — so the
gradient flow, the loss math, and the training loop are all visible in one
place.

WHAT IS A VAE? (1-paragraph summary)
------------------------------------
A VAE is a probabilistic auto-encoder. Instead of mapping each image x to a
single latent vector, the encoder maps x to a *distribution* q(z|x) over
latent codes. We sample z from that distribution, decode it back to x', and
train the whole stack end-to-end by maximising a lower bound on the data
log-likelihood (the ELBO). Because the latent space is regularised toward a
standard Gaussian prior, after training we can sample fresh z ~ N(0, I) and
generate new images that resemble the training distribution.

THE FOUR BIG IDEAS (the layers we will build, in order)
-------------------------------------------------------
  1. Probabilistic generative model:    p(x, z) = p(z) * p(x|z)
  2. Variational approximation:         q(z|x) approximates p(z|x)
  3. Optimisation target:               ELBO = recon - KL  (a tractable lower bound)
  4. Reparameterisation trick:          z = mu + sigma * eps  (so SGD can flow)

Everything below is one of those four ideas in code form.
"""

# ------------------------------------------------------------------------------
# Imports — pure PyTorch only.
# ------------------------------------------------------------------------------
from __future__ import annotations

import argparse        # CLI parsing
import math            # for log(2*pi) in Gaussian likelihood
import time            # wall-clock timing of each run
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ==============================================================================
# 1. CONFIGURATION OBJECT
# ------------------------------------------------------------------------------
# We keep all hyperparameters in a single dataclass so each "run" is fully
# described by one object. This is what makes ablation comparisons trivial:
# vary one field, re-run, compare.
# ==============================================================================
@dataclass
class Hyperparams:
    # Model -------------------------------------------------------------------
    input_dim:   int   = 784         # 28 * 28 flat MNIST
    hidden_dim:  int   = 500         # paper §5: 500 hidden units
    latent_dim:  int   = 20          # paper sweeps Nz in {3, 5, 10, 20, 200}
    activation:  str   = "tanh"      # paper §5: tanh (NOT ReLU)
    init_std:    float = 0.01        # weights ~ N(0, 0.01^2), paper §5

    # Optimisation ------------------------------------------------------------
    optimizer:   str   = "adagrad"   # paper §5: AdaGrad
    lr:          float = 0.02        # paper picks from {0.01, 0.02, 0.1}
    batch_size:  int   = 100         # paper: M = 100
    epochs:      int   = 5
    seed:        int   = 0


# ==============================================================================
# 2. ENCODER  q_phi(z | x)
# ------------------------------------------------------------------------------
# The encoder is a small MLP that takes an image and returns the *parameters*
# of a Gaussian over the latent code: a mean vector mu and a log-variance
# vector log_var.
#
# Architectural choices (paper, Appendix C):
#     x  ->  Linear(D, H)  ->  tanh  ->  { Linear(H, Nz),  Linear(H, Nz) }
#                                            (mu)            (log_var)
#
# WHY log-variance instead of variance?
#   Variance must be positive. If we predicted sigma^2 directly we'd need a
#   non-negative activation (softplus, exp...) and we'd risk numerical issues
#   near zero. Predicting log(sigma^2) lets the network output any real
#   number; we just exp() it when needed. This is universal practice in VAEs.
#
# WHY a diagonal Gaussian (not full covariance)?
#   Tractability. A diagonal Gaussian has 2*Nz parameters per sample instead
#   of Nz + Nz*(Nz+1)/2, and its KL with N(0, I) has a closed form
#   (Appendix B of the paper). The cost is some loss of expressiveness; the
#   reward is a clean, fast objective.
# ==============================================================================
class Encoder(nn.Module):
    def __init__(self, hp: Hyperparams) -> None:
        super().__init__()
        # The single hidden layer (shared trunk).
        self.fc_h     = nn.Linear(hp.input_dim,  hp.hidden_dim)
        # Two heads on top of the hidden layer:
        #   - one predicts mu       (no constraint on range)
        #   - one predicts log_var  (no constraint, exp() to recover variance)
        self.fc_mu    = nn.Linear(hp.hidden_dim, hp.latent_dim)
        self.fc_logv  = nn.Linear(hp.hidden_dim, hp.latent_dim)
        # Activation function — we expose this so we can ABLATE tanh vs ReLU
        # in the comparison script. Paper-faithful default is tanh.
        self.act = _make_activation(hp.activation)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        # x has shape (B, 784); h has shape (B, hidden_dim)
        h = self.act(self.fc_h(x))
        # Two parallel heads. No softmax/sigmoid — these are raw real numbers.
        mu      = self.fc_mu(h)        # (B, Nz)
        log_var = self.fc_logv(h)      # (B, Nz)
        return mu, log_var


# ==============================================================================
# 3. DECODER  p_theta(x | z)
# ------------------------------------------------------------------------------
# The decoder is another MLP that maps a latent code z back to image space.
# For binarised MNIST, each pixel is modeled as Bernoulli — so the output is
# 784 logits (we apply sigmoid implicitly via BCEWithLogits for stability).
#
# Architecture (paper, Appendix C.1):
#     z  ->  Linear(Nz, H)  ->  tanh  ->  Linear(H, D)   [returns logits]
#
# WHY logits and not probabilities?
#   F.binary_cross_entropy_with_logits is numerically stable thanks to the
#   log-sum-exp trick. Splitting the sigmoid out and feeding it to a plain
#   BCE is equivalent in math but can NaN at very small / very large pre-
#   activations. We never apply sigmoid here — only at sample time.
# ==============================================================================
class Decoder(nn.Module):
    def __init__(self, hp: Hyperparams) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hp.latent_dim, hp.hidden_dim),
            _make_activation(hp.activation),
            nn.Linear(hp.hidden_dim, hp.input_dim),  # outputs LOGITS, shape (B, 784)
        )

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


# ==============================================================================
# 4. THE VAE — wraps encoder + decoder + the reparameterisation trick
# ==============================================================================
class VAE(nn.Module):
    def __init__(self, hp: Hyperparams) -> None:
        super().__init__()
        self.hp       = hp
        self.encoder  = Encoder(hp)
        self.decoder  = Decoder(hp)
        # Initialise all weights from N(0, init_std^2), biases = 0.
        # This matches the paper's choice (§5) and acts as the prior the
        # weight-prior penalty is consistent with.
        self._init_weights(hp.init_std)

    def _init_weights(self, std: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                nn.init.zeros_(m.bias)

    # --------------------------------------------------------------------------
    # The reparameterisation trick — THE central idea of Kingma & Welling 2013.
    # --------------------------------------------------------------------------
    # We need to sample z ~ N(mu, sigma^2 I) and back-propagate gradients into
    # mu and sigma. A naive `torch.normal(mu, sigma)` is NOT differentiable in
    # mu and sigma — the random sample is a stochastic black box.
    #
    # Fix: rewrite the sample as a deterministic function of an external noise
    # variable that has no parameters:
    #
    #         eps  ~  N(0, I)               <- noise, no gradient
    #         z    =  mu  +  sigma * eps    <- now differentiable in mu, sigma
    #
    # Formally this is a "location-scale" transform. The randomness lives in
    # eps (which we don't differentiate through), and z is a smooth function
    # of (mu, sigma), so PyTorch's autograd can flow gradients into the
    # encoder weights.
    #
    # Without this trick, the encoder would receive zero gradient and never
    # train. We have a unit test (test_reparam.py) that asserts this.
    # --------------------------------------------------------------------------
    @staticmethod
    def reparameterize(mu: Tensor, log_var: Tensor) -> Tensor:
        # sigma = exp(0.5 * log_var)   <-- because log_var = log(sigma^2)
        std  = torch.exp(0.5 * log_var)
        eps  = torch.randn_like(std)         # eps ~ N(0, I), same shape as std
        return mu + eps * std                # z = mu + sigma * eps

    def forward(self, x: Tensor) -> dict:
        """
        Full forward pass: encode -> sample z -> decode.
        Returns a dict so we don't accidentally mis-unpack a tuple later.
        """
        mu, log_var = self.encoder(x)              # parameters of q(z|x)
        z           = self.reparameterize(mu, log_var)  # one MC sample of z
        logits      = self.decoder(z)              # parameters of p(x|z)
        return {"mu": mu, "log_var": log_var, "z": z, "logits": logits}

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> Tensor:
        """
        ANCESTRAL SAMPLING from the trained generative model:
          step 1: z ~ p(z) = N(0, I)
          step 2: x ~ p(x | z)  -- here we return the Bernoulli probabilities
        Useful for visualising what the model "thinks" digits look like.
        """
        z      = torch.randn(n, self.hp.latent_dim, device=device)
        logits = self.decoder(z)
        return torch.sigmoid(logits)               # probabilities in [0, 1]


# ==============================================================================
# 5. THE LOSS FUNCTION — the ELBO
# ------------------------------------------------------------------------------
# We want to maximise the Evidence Lower BOund:
#
#     ELBO  =  E_{q(z|x)}[log p(x|z)]   -   KL( q(z|x) || p(z) )
#              ----------------------       ----------------------
#              "reconstruction"             "regularisation"
#
# The reconstruction term says "the decoder should put high probability on the
# real x given a sampled z". The KL term keeps the encoder's distribution
# close to the prior so we can still sample from N(0, I) at generation time.
#
# Two tractability tricks let us actually compute this:
#
#   (a) The KL of two diagonal Gaussians with prior N(0, I) has a CLOSED FORM
#       (Appendix B of the paper). No Monte Carlo needed.
#
#         KL = -0.5 * sum_j ( 1 + log(sigma_j^2) - mu_j^2 - sigma_j^2 )
#
#   (b) The reconstruction expectation E_q[...] is approximated by ONE Monte
#       Carlo sample of z (L=1). The paper proves that with batch size M >= 100
#       this is enough — the sampling noise averages out across the batch.
#
# Together: SGVB estimator = -KL + log p(x | z_sampled).
#
# We implement the loss as NEGATIVE ELBO so PyTorch's optimisers (which
# minimise) do the right thing.
# ==============================================================================
def vae_loss(x: Tensor, mu: Tensor, log_var: Tensor, logits: Tensor) -> dict:
    # ------ KL term (analytical) --------------------------------------------
    # Per-sample KL summed over latent dimensions, then averaged over batch.
    # This is a scalar. Higher KL = encoder uses MORE of the latent capacity
    # (it strays further from the prior). KL ~= 0 across training is the
    # dreaded "posterior collapse" — encoder ignored, decoder learns nothing
    # about z.
    kl_per_sample = -0.5 * torch.sum(
        1.0 + log_var - mu.pow(2) - log_var.exp(),
        dim=1,
    )
    kl = kl_per_sample.mean()

    # ------ Reconstruction term (Bernoulli log-likelihood) -------------------
    # For each pixel, x is 0 or 1, and the decoder outputs a logit. The
    # log-likelihood is -BCE(logit, x), summed over pixels, averaged over batch.
    # Using BCEWithLogits keeps things numerically stable.
    bce_per_pixel  = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    nll_per_sample = bce_per_pixel.sum(dim=1)            # negative log-lik
    log_lik        = -nll_per_sample.mean()              # log-lik (we WANT this large)

    # ------ ELBO and loss ----------------------------------------------------
    elbo = log_lik - kl                                  # higher is better
    loss = -elbo                                         # PyTorch minimises -> negate

    # We return both `loss` (for backprop) and the components (for logging /
    # plotting). Detaching the components prevents accidental autograd graphs
    # when we accumulate them.
    return {
        "loss":  loss,
        "elbo":  elbo.detach(),
        "kl":    kl.detach(),
        "recon": log_lik.detach(),
    }


# ==============================================================================
# 6. SUPPORTING UTILITIES
# ==============================================================================
def _make_activation(name: str) -> nn.Module:
    """
    Activation factory. The paper uses tanh; we expose this so the
    comparison script can swap in ReLU as an ablation and watch it under-
    perform (a useful pedagogical demonstration).
    """
    name = name.lower()
    if name == "tanh":     return nn.Tanh()
    if name == "relu":     return nn.ReLU(inplace=True)
    if name == "softplus": return nn.Softplus()
    raise ValueError(f"Unknown activation: {name}")


def build_optimizer(model: nn.Module, hp: Hyperparams) -> torch.optim.Optimizer:
    """
    Optimizer factory. Default = AdaGrad (paper). Adam is exposed as an
    ablation: it usually trains faster but moves us away from paper-faithful.
    """
    if hp.optimizer.lower() == "adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=hp.lr)
    if hp.optimizer.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=hp.lr)
    if hp.optimizer.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=hp.lr)
    raise ValueError(f"Unknown optimizer: {hp.optimizer}")


def get_mnist_loaders(
    data_dir: str, batch_size: int, num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """
    MNIST loaders. We binarise statically: any pixel > 0.5 -> 1, else 0.
    This is the paper's setup; it makes the Bernoulli decoder appropriate.
    """
    # Compose two transforms: ToTensor (PIL -> [0,1]) then a lambda that
    # flattens to 784 and binarises by thresholding at 0.5.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t.view(-1) > 0.5).float()),
    ])
    train = datasets.MNIST(data_dir, train=True,  download=True, transform=transform)
    test  = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True,
                   drop_last=True, num_workers=num_workers, pin_memory=True),
        DataLoader(test,  batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )


# ==============================================================================
# 7. TRAINING + EVALUATION LOOP
# ------------------------------------------------------------------------------
# A conventional PyTorch training loop. Two design choices worth noting:
#
#   (1) We never call `.detach()` on the loss before .backward() — the autograd
#       graph must remain intact through z = mu + sigma * eps for the encoder
#       to receive gradient.
#
#   (2) We compute test ELBO using `torch.no_grad()` to skip building a graph,
#       which both saves memory and signals "this is evaluation, not training".
# ==============================================================================
def train_one_run(hp: Hyperparams, data_dir: str, device: torch.device) -> dict:
    """
    Train a VAE end-to-end with the given hyperparameters and return a small
    dict of final metrics + per-epoch history. Designed to be called multiple
    times by the comparison script with different hp.
    """
    # ----- Reproducibility ---------------------------------------------------
    # Setting the seed before constructing model + loaders means each run with
    # the same hp gives identical results — essential for fair comparisons.
    torch.manual_seed(hp.seed)

    # ----- Data, model, optimiser -------------------------------------------
    train_loader, test_loader = get_mnist_loaders(data_dir, hp.batch_size)
    model     = VAE(hp).to(device)
    optimizer = build_optimizer(model, hp)

    # We store one row per epoch for later plotting / printing.
    history = {"epoch": [], "train_elbo": [], "test_elbo": [], "kl": []}

    print(f"\n--- Training run: {hp} ---")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters()):,}")

    t0 = time.time()
    for epoch in range(1, hp.epochs + 1):
        # ============= TRAINING PHASE =======================================
        model.train()
        # Accumulators for batch-weighted means (each batch is the same size,
        # so a simple mean would also work, but this is the safe pattern).
        sum_elbo = sum_kl = sum_recon = 0.0
        n_seen   = 0

        for x, _y in train_loader:                     # we ignore the labels
            x = x.to(device, non_blocking=True)        # (B, 784) on device

            # Standard 4-step PyTorch training step:
            optimizer.zero_grad(set_to_none=True)      # clear old grads
            out  = model(x)                            # forward
            metrics = vae_loss(x, out["mu"],
                                  out["log_var"],
                                  out["logits"])       # ELBO -> loss
            metrics["loss"].backward()                 # backward through reparam
            optimizer.step()                           # AdaGrad update

            # Accumulate batch metrics for the epoch summary.
            b = x.size(0)
            sum_elbo  += float(metrics["elbo"])  * b
            sum_kl    += float(metrics["kl"])    * b
            sum_recon += float(metrics["recon"]) * b
            n_seen    += b

        train_elbo = sum_elbo / n_seen
        train_kl   = sum_kl   / n_seen

        # ============= EVALUATION PHASE =====================================
        model.eval()
        sum_elbo_te = 0.0
        n_te        = 0
        with torch.no_grad():                          # no autograd graph
            for x, _y in test_loader:
                x   = x.to(device, non_blocking=True)
                out = model(x)
                m   = vae_loss(x, out["mu"], out["log_var"], out["logits"])
                sum_elbo_te += float(m["elbo"]) * x.size(0)
                n_te        += x.size(0)
        test_elbo = sum_elbo_te / n_te

        # Record + log this epoch.
        history["epoch"].append(epoch)
        history["train_elbo"].append(train_elbo)
        history["test_elbo"].append(test_elbo)
        history["kl"].append(train_kl)
        print(f"  epoch {epoch:>2}  train_ELBO={train_elbo:8.2f}  "
              f"test_ELBO={test_elbo:8.2f}  KL={train_kl:6.2f}")

    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s, final test ELBO = {test_elbo:.2f}")

    return {
        "hp":         hp,
        "history":    history,
        "final_test_elbo": test_elbo,
        "elapsed_s":  elapsed,
    }


# ==============================================================================
# 8. CLI ENTRY POINT — lets us run a single configuration directly.
#
# The companion script `compare_runs.py` imports `train_one_run` and runs a
# matrix of configurations for the side-by-side comparison.
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="VAE from scratch — single run")
    parser.add_argument("--epochs",      type=int,   default=5)
    parser.add_argument("--latent_dim",  type=int,   default=20)
    parser.add_argument("--hidden_dim",  type=int,   default=500)
    parser.add_argument("--batch_size",  type=int,   default=100)
    parser.add_argument("--lr",          type=float, default=0.02)
    parser.add_argument("--optimizer",   type=str,   default="adagrad")
    parser.add_argument("--activation",  type=str,   default="tanh")
    parser.add_argument("--seed",        type=int,   default=0)
    parser.add_argument("--data_dir",    type=str,   default="./data")
    args = parser.parse_args()

    hp = Hyperparams(
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        activation=args.activation,
        epochs=args.epochs,
        seed=args.seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    result = train_one_run(hp, data_dir=args.data_dir, device=device)
    print(f"\nFinal test ELBO: {result['final_test_elbo']:.2f} nats")


if __name__ == "__main__":
    main()
