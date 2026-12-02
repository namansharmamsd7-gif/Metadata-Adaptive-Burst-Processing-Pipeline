#!/usr/bin/env python3
"""Synthetic shape, gradient, and metadata-sensitivity tests for MA-NAFNet."""
import torch
from ma_nafnet_v1 import MANAFNetConfig, MA_NAFNet, masked_charbonnier_loss


def main():
    torch.manual_seed(7)
    cfg = MANAFNetConfig(
        width=8, middle_blocks=1, encoder_blocks=(1, 1), decoder_blocks=(1, 1),
        metadata_numeric_dim=12, camera_vocab_size=4, cfa_vocab_size=3,
        metadata_hidden_dim=32,
    )
    model = MA_NAFNet(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.rand(2, 4, 32, 32)
    m1 = torch.randn(2, 12)
    m2 = m1.clone()
    m2[:, 0] += 2.0
    camera = torch.tensor([1, 2])
    cfa = torch.tensor([1, 2])

    y, aux = model(x, m1, camera, cfa, return_aux=True)
    assert y.shape == (2, 3, 64, 64), y.shape
    with torch.no_grad():
        y_changed_metadata = model(x, m2, camera, cfa)
    initial_metadata_delta = float((y - y_changed_metadata).abs().mean().item())
    assert initial_metadata_delta > 0.0, "Metadata has no effect on initial forward pass"
    target = torch.rand_like(y)
    mask = torch.ones(2, 1, 64, 64)
    loss = masked_charbonnier_loss(y, target, mask)
    loss.backward()

    mag_grads = [p.grad for n, p in model.named_parameters() if ".mag.proj." in n or ".ffn_mag.proj." in n]
    mag_grads = [g for g in mag_grads if g is not None]
    assert mag_grads, "No MAG gradients observed"
    assert sum(float(g.abs().sum()) for g in mag_grads) > 0.0, "MAG gradients are all zero"
    metadata_grads = [p.grad for n, p in model.named_parameters() if n.startswith("metadata_encoder.")]
    metadata_grads = [g for g in metadata_grads if g is not None]
    assert metadata_grads and sum(float(g.abs().sum()) for g in metadata_grads) > 0.0, "Metadata encoder receives no gradient"
    router_grads = [p.grad for n, p in model.named_parameters() if ".router." in n]
    router_grads = [g for g in router_grads if g is not None]
    assert router_grads and sum(float(g.abs().sum()) for g in router_grads) > 0.0, "Router has no nonzero gradients"
    optimizer.step()

    # A second optimization step lets the initially identity-like conditioning
    # projections move away from their stable initialization.
    optimizer.zero_grad(set_to_none=True)
    y_train = model(x, m1, camera, cfa)
    loss2 = masked_charbonnier_loss(y_train, target, mask)
    loss2.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        y1 = model(x, m1, camera, cfa)
        y2 = model(x, m2, camera, cfa)
        _, trained_aux = model(x, m1, camera, cfa, return_aux=True)
    delta = float((y1 - y2).abs().mean().item())
    assert torch.isfinite(y1).all() and torch.isfinite(y2).all()
    assert delta > 0.0, "After optimization, changing metadata did not affect the output"
    router_mean = trained_aux["router_weights_mean"]
    assert torch.isfinite(router_mean).all() and abs(float(router_mean.sum()) - 1.0) < 1e-4

    print("PASS: output shape", tuple(y.shape))
    print("PASS: masked loss", float(loss.item()))
    print("PASS: metadata changes the initial forward output")
    print("PASS: MAG receives nonzero gradients")
    print("PASS: metadata encoder receives nonzero gradients")
    print("PASS: adaptive router receives nonzero gradients")
    print("Initial metadata output delta:", initial_metadata_delta)
    print("PASS: after optimization, changed metadata changes prediction")
    print("Prediction mean absolute change:", delta)
    print("Gate modulation abs mean:", float(trained_aux["gate_modulation_abs_mean"]))
    print("Router mean:", router_mean.detach().cpu().tolist())


if __name__ == "__main__":
    main()
