"""
Sanity check: the reparameterisation trick keeps gradients flowing through z.

If this fails, the encoder will not train.
"""
import torch

from vae.model import VAE, VAEConfig


def test_reparam_grads() -> None:
    torch.manual_seed(0)
    cfg = VAEConfig(input_dim=20, hidden_dim=16, latent_dim=4, decoder_type="bernoulli")
    model = VAE(cfg)
    x = torch.rand(8, 20)
    out = model(x)

    # Force a scalar loss that depends on z through the decoder's logits
    loss = out["decoder_out"].sum()
    loss.backward()

    enc_grads_exist = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.parameters()
    )
    assert enc_grads_exist, "Encoder received no gradient — reparam trick broken"


if __name__ == "__main__":
    test_reparam_grads()
    print("OK")
