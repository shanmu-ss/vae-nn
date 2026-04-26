"""
Loss functions — the SGVB estimator from the paper.

Reference equations:
    Eq. (3)  variational lower bound L(theta, phi; x)
    Eq. (7)  SGVB estimator   ~L^B = - KL(q || p) + (1/L) sum_l log p(x | z_l)
    Eq.(10)  reparameterisation z = mu + sigma * eps
    Appx B   analytical KL for diagonal Gaussian q(z|x) vs N(0, I) prior:
             KL = -0.5 * sum_j ( 1 + log(sigma_j^2) - mu_j^2 - sigma_j^2 )

Conventions in this module:
    * All losses are returned as **per-batch averages** (mean over B).
      The training loop is then optimiser-agnostic; you can swap AdaGrad for
      Adam without changing the loss.
    * `*_loss` functions are NEGATIVE-ELBO style (suitable for minimisation).
    * `elbo` returns the bound itself (suitable for evaluation / monitoring).
"""
from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

DecoderOut = Union[Tensor, Tuple[Tensor, Tensor]]


# ---------------------------------------------------------------------------
# Analytical KL: KL[ N(mu, diag(sigma^2)) || N(0, I) ]   (Appendix B)
# ---------------------------------------------------------------------------
def kl_standard_normal(mu: Tensor, log_var: Tensor) -> Tensor:
    """
    Closed-form KL divergence between a diagonal Gaussian q(z|x) and the
    standard-normal prior p(z) = N(0, I), summed over latent dimensions and
    averaged over the batch.

    Args:
        mu:      (B, Nz) posterior mean
        log_var: (B, Nz) posterior log-variance

    Returns:
        Scalar tensor — mean KL over the batch.
    """
    # Per-sample KL summed over latent dims:
    #   -0.5 * sum_j (1 + log(sigma_j^2) - mu_j^2 - sigma_j^2)
    kl_per_sample = -0.5 * torch.sum(
        1.0 + log_var - mu.pow(2) - log_var.exp(),
        dim=1,
    )
    return kl_per_sample.mean()


# ---------------------------------------------------------------------------
# Reconstruction log-likelihoods  log p_theta(x | z)
# ---------------------------------------------------------------------------
def bernoulli_log_likelihood(logits: Tensor, x: Tensor) -> Tensor:
    """
    log p(x | z) for a Bernoulli decoder, summed over pixels and averaged
    over the batch.

    Uses BCE-with-logits for numerical stability; sign flipped because BCE
    is the *negative* log-likelihood.
    """
    # F.binary_cross_entropy_with_logits with reduction='none' returns
    # the per-pixel NLL; we sum over pixels then take the batch mean.
    nll_per_pixel = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none"
    )
    nll_per_sample = nll_per_pixel.sum(dim=1)
    return -nll_per_sample.mean()  # log-lik = -NLL


def gaussian_log_likelihood(
    mu_x: Tensor, log_var_x: Tensor, x: Tensor
) -> Tensor:
    """
    log p(x | z) for a diagonal-Gaussian decoder, summed over output dims
    and averaged over the batch.

        log N(x; mu, sigma^2)
            = -0.5 * [ log(2*pi) + log(sigma^2) + (x - mu)^2 / sigma^2 ]
    """
    log_2pi = math.log(2.0 * math.pi)
    var_x = log_var_x.exp()
    log_lik_per_dim = -0.5 * (
        log_2pi + log_var_x + (x - mu_x).pow(2) / var_x
    )
    log_lik_per_sample = log_lik_per_dim.sum(dim=1)
    return log_lik_per_sample.mean()


# ---------------------------------------------------------------------------
# ELBO and the SGVB minimisation loss
# ---------------------------------------------------------------------------
def elbo(
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
    decoder_out: DecoderOut,
    decoder_type: str,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    ELBO = E_q[log p(x|z)] - KL(q(z|x) || p(z))

    The expectation E_q is approximated by a single MC sample (L=1) of z, as
    justified by the paper for minibatch size M >= 100. With analytical KL
    and L=1, the SGVB estimator is

        ~L^B = - KL(q || p) + log p(x | z_1)

    Returns:
        (elbo_value, kl_value, recon_log_lik)
    """
    kl = kl_standard_normal(mu, log_var)

    if decoder_type == "bernoulli":
        assert isinstance(decoder_out, Tensor), (
            "Bernoulli decoder must output a single logits tensor"
        )
        log_lik = bernoulli_log_likelihood(decoder_out, x)
    elif decoder_type == "gaussian":
        assert isinstance(decoder_out, tuple) and len(decoder_out) == 2, (
            "Gaussian decoder must output (mu_x, log_var_x)"
        )
        mu_x, log_var_x = decoder_out
        log_lik = gaussian_log_likelihood(mu_x, log_var_x, x)
    else:
        raise ValueError(f"Unknown decoder_type: {decoder_type!r}")

    return log_lik - kl, kl, log_lik


def sgvb_loss(
    x: Tensor,
    mu: Tensor,
    log_var: Tensor,
    decoder_out: DecoderOut,
    decoder_type: str,
) -> Tuple[Tensor, dict]:
    """
    Minimisation form of the SGVB estimator: returns negative ELBO.

    Returns:
        (loss, metrics_dict)

        metrics_dict has scalar tensors {'elbo', 'kl', 'recon'} for logging.
    """
    elbo_val, kl_val, recon_val = elbo(x, mu, log_var, decoder_out, decoder_type)
    loss = -elbo_val
    metrics = {
        "elbo": elbo_val.detach(),
        "kl": kl_val.detach(),
        "recon": recon_val.detach(),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Optional weight regulariser — paper places a Gaussian prior N(0, I) on
# weights. When MAP-estimating the variational parameters this is equivalent
# to L2 weight decay with strength 1 / (2 * prior_var * N), where N is the
# dataset size. The training loop applies this on top of the ELBO.
# ---------------------------------------------------------------------------
def gaussian_prior_penalty(
    parameters: list, prior_var: float, dataset_size: int
) -> Tensor:
    """
    Negative log-prior on weights (excluding biases), scaled to compose with
    a per-sample-mean ELBO.

    Derivation: with N data points the joint objective is
        sum_i ELBO(x_i) + log p(theta)
    Dividing by N to match a per-sample-mean ELBO, the prior contribution is
        log p(theta) / N
    For p(theta) = N(0, prior_var * I), -log p(theta) / N (up to a constant) is
        ||theta||_2^2 / (2 * prior_var * N)

    Args:
        parameters:   list of nn.Parameter (typically just .weight tensors)
        prior_var:    variance of the Gaussian prior on each weight
        dataset_size: N (used to scale the penalty per-sample)

    Returns:
        Scalar tensor — the penalty to ADD to the negative ELBO (i.e. minimise).
    """
    if not parameters:
        # Defensive: caller passed nothing — return a zero on whichever device
        # is convenient. Use CPU; trainer will move losses as needed.
        return torch.zeros(())
    device = parameters[0].device
    sq_sum = torch.zeros((), device=device)
    for p in parameters:
        sq_sum = sq_sum + p.pow(2).sum()
    return sq_sum / (2.0 * prior_var * dataset_size)
