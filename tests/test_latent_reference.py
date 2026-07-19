"""Neutrality checks for latent-reference Visual Coupler sampling."""
from __future__ import annotations

import torch

from open_oasis.oasis.engine import OasisEngine


def main() -> None:
    source = torch.randn(1, 1, 16, 18, 32)
    assert OasisEngine._apply_latent_reference(source, None) is source

    engine = OasisEngine.__new__(OasisEngine)
    engine.device = torch.device("cpu")
    engine.latents = torch.zeros_like(source)
    engine._next_latent_reference = None
    engine._next_latent_reference_mask = None
    engine._next_latent_reference_strength = 0.0
    engine.set_next_latent_reference(
        torch.ones_like(source), torch.zeros(18, 32), strength=1.0)
    assert engine._consume_next_latent_reference() is None
    assert torch.equal(OasisEngine._apply_latent_reference(source, None), source)

    reference = torch.ones_like(source)
    mask = torch.zeros(1, 1, 1, 18, 32)
    mask[..., 4:8, 7:12] = 1.0
    projected = OasisEngine._apply_latent_reference(
        source, (reference, mask, 1.0))
    expanded = mask.expand_as(source).bool()
    assert torch.allclose(projected[expanded], reference[expanded])
    assert torch.equal(projected[~expanded], source[~expanded])
    print("PASS: latent reference neutrality and masked projection")


def test_latent_reference_neutrality():
    main()


if __name__ == "__main__":
    main()
