"""
Sanity check: the analytical KL from Appendix B should match an MC estimate.

If this fails, the SGVB objective is silently wrong.
"""
import torch

from vae.losses import kl_standard_normal


def test_analytical_kl_matches_mc(seed: int = 0) -> None:
    torch.manual_seed(seed)
    B, Nz = 1024, 16
    mu = torch.randn(B, Nz) * 0.5
    log_var = torch.randn(B, Nz) * 0.3

    # Analytical
    kl_analytic = kl_standard_normal(mu, log_var)

    # Monte Carlo: KL(q || p) = E_q[log q(z) - log p(z)]
    L = 4096
    std = torch.exp(0.5 * log_var)
    eps = torch.randn(L, B, Nz)
    z = mu.unsqueeze(0) + std.unsqueeze(0) * eps          # (L, B, Nz)

    # log q(z|x) = sum_j  -0.5 * ( log(2pi) + log_var_j + (z_j - mu_j)^2 / sigma_j^2 )
    log_2pi = torch.log(torch.tensor(2.0 * torch.pi))
    log_q = -0.5 * (
        log_2pi
        + log_var.unsqueeze(0)
        + (z - mu.unsqueeze(0)).pow(2) / log_var.exp().unsqueeze(0)
    ).sum(dim=2)
    # log p(z) = sum_j  -0.5 * (log(2pi) + z_j^2)
    log_p = -0.5 * (log_2pi + z.pow(2)).sum(dim=2)

    kl_mc = (log_q - log_p).mean(dim=0).mean()

    rel = abs(float(kl_analytic - kl_mc)) / abs(float(kl_analytic))
    assert rel < 0.02, (
        f"Analytical KL ({float(kl_analytic):.4f}) and MC KL "
        f"({float(kl_mc):.4f}) disagree (rel err {rel:.4f})"
    )


if __name__ == "__main__":
    test_analytical_kl_matches_mc()
    print("OK")
