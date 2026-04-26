"""
VAE model components — paper-faithful implementation.

Reference: Kingma & Welling (2013), "Auto-Encoding Variational Bayes",
arXiv:1312.6114.

Architectural choices below mirror the paper's experiments (Section 5,
Appendix C.1 for Bernoulli decoder, Appendix C.2 for Gaussian decoder).
The deviations from "modern" VAE tutorials are deliberate and documented.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Configuration object — keeps the model decoupled from YAML / argparse.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VAEConfig:
    input_dim: int
    hidden_dim: int = 500           # paper: 500 hidden units
    latent_dim: int = 20            # paper sweeps Nz in {3, 5, 10, 20, 200}
    decoder_type: str = "bernoulli"  # "bernoulli" (MNIST) or "gaussian" (Frey)
    activation: str = "tanh"         # paper uses tanh
    init_std: float = 0.01           # weights ~ N(0, init_std^2)


def _make_activation(name: str) -> nn.Module:
    """Activation factory. Paper uses tanh; we expose the name for ablation."""
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "softplus":
        return nn.Softplus()
    raise ValueError(f"Unsupported activation: {name!r}")


def _init_weights_gaussian(module: nn.Module, std: float) -> None:
    """
    Paper initialisation: weights ~ N(0, std^2), biases = 0.

    This is referenced as the prior over weights in §3 / §5 — the
    Gaussian prior on weights also acts as a small L2 regulariser
    when MAP-estimating the variational parameters.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# Encoder q_phi(z | x) — diagonal Gaussian (Appendix C, Eq. 12)
# ---------------------------------------------------------------------------
class GaussianEncoder(nn.Module):
    """
    MLP encoder that outputs (mu, log_var) of a diagonal Gaussian q(z | x).

    Architecture (paper, Appendix C):
        x -> Linear(D, H) -> tanh -> {Linear(H, Nz), Linear(H, Nz)}
                                       (mu)         (log_var)
    """

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        self.fc_h = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.act = _make_activation(cfg.activation)
        self.fc_mu = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        _init_weights_gaussian(self, cfg.init_std)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.act(self.fc_h(x))
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var


# ---------------------------------------------------------------------------
# Bernoulli decoder p_theta(x | z) — Appendix C.1 (binarised MNIST).
# Returns logits; the BCE-with-logits loss handles the sigmoid for stability.
# ---------------------------------------------------------------------------
class BernoulliDecoder(nn.Module):
    """
    p(x | z) = prod_i Bernoulli(x_i ; pi_i), with pi = sigmoid(MLP(z)).

    Architecture (Appendix C.1):
        z -> Linear(Nz, H) -> tanh -> Linear(H, D)   [returns logits]
    """

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            _make_activation(cfg.activation),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )
        _init_weights_gaussian(self, cfg.init_std)

    def forward(self, z: Tensor) -> Tensor:
        """Returns Bernoulli logits of shape (B, D)."""
        return self.net(z)


# ---------------------------------------------------------------------------
# Gaussian decoder p_theta(x | z) — Appendix C.2 (continuous data, Frey).
# Outputs (mu, log_var) for a diagonal Gaussian over x.
# ---------------------------------------------------------------------------
class GaussianDecoder(nn.Module):
    """
    p(x | z) = N(x; mu_x(z), diag(sigma_x^2(z))).

    Architecture (Appendix C.2):
        z -> Linear(Nz, H) -> tanh -> {Linear(H, D), Linear(H, D)}
                                        (mu_x)        (log_var_x)
    """

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        self.fc_h = nn.Linear(cfg.latent_dim, cfg.hidden_dim)
        self.act = _make_activation(cfg.activation)
        self.fc_mu = nn.Linear(cfg.hidden_dim, cfg.input_dim)
        self.fc_logvar = nn.Linear(cfg.hidden_dim, cfg.input_dim)
        _init_weights_gaussian(self, cfg.init_std)

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.act(self.fc_h(z))
        mu_x = self.fc_mu(h)
        log_var_x = self.fc_logvar(h)
        # Numerical guard: clamp log_var to keep Gaussian log-likelihood stable.
        # The paper does not specify this; it is a standard production hardening.
        log_var_x = torch.clamp(log_var_x, min=-7.0, max=7.0)
        return mu_x, log_var_x


# ---------------------------------------------------------------------------
# Full VAE — wraps encoder + decoder and exposes the reparameterisation trick
# ---------------------------------------------------------------------------
class VAE(nn.Module):
    """
    Variational Auto-Encoder per Kingma & Welling (2013).

    Notation matches the paper:
        x        — observed data (B, D)
        z        — latent code   (B, Nz)
        q(z|x)   — variational posterior, diagonal Gaussian (encoder)
        p(z)     — prior, N(0, I)
        p(x|z)   — likelihood, Bernoulli (MNIST) or Gaussian (Frey)
    """

    def __init__(self, cfg: VAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = GaussianEncoder(cfg)
        if cfg.decoder_type == "bernoulli":
            self.decoder: nn.Module = BernoulliDecoder(cfg)
        elif cfg.decoder_type == "gaussian":
            self.decoder = GaussianDecoder(cfg)
        else:
            raise ValueError(
                f"decoder_type must be 'bernoulli' or 'gaussian', "
                f"got {cfg.decoder_type!r}"
            )

    # -- Reparameterisation trick (Eq. 10) ----------------------------------
    @staticmethod
    def reparameterize(mu: Tensor, log_var: Tensor) -> Tensor:
        """
        z = mu + sigma * eps, eps ~ N(0, I).

        Keeps the sampling step differentiable wrt (mu, log_var) so gradients
        flow back into the encoder during SGVB.
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    # -- Full forward pass --------------------------------------------------
    def forward(self, x: Tensor) -> dict:
        """
        Returns a dict with everything the loss + logger need.
        Using a dict avoids tuple-unpacking bugs as the model evolves.
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        decoder_out = self.decoder(z)
        return {
            "mu": mu,
            "log_var": log_var,
            "z": z,
            "decoder_out": decoder_out,  # logits (Bernoulli) or (mu_x, log_var_x)
        }

    # -- Generation: sample x ~ p_theta(x) ---------------------------------
    @torch.no_grad()
    def sample(self, num_samples: int, device: torch.device) -> Tensor:
        """
        Ancestral sample: z ~ p(z) = N(0, I), x ~ p_theta(x | z).

        For Bernoulli decoder, returns probabilities (sigmoid of logits).
        For Gaussian decoder, returns the mean mu_x(z) (the MAP point).
        """
        z = torch.randn(num_samples, self.cfg.latent_dim, device=device)
        out = self.decoder(z)
        if self.cfg.decoder_type == "bernoulli":
            return torch.sigmoid(out)
        mu_x, _ = out
        return mu_x
