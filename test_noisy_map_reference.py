#!/usr/bin/env python3
"""Small deterministic unit tests for the pre-forward noisy-map hook.

This deliberately exercises only the tensor contract: loading the OASIS
weights is unnecessary here.  The end-to-end H11 driver separately checks
that a queued zero mask is RGB- and latent-bitwise neutral through DDIM10.
"""
from __future__ import annotations

import torch

from oasis_engine import OasisEngine


def main() -> None:
    torch.manual_seed(20260810)
    x_t = torch.randn(1, 1, 2, 3, 4)
    clean = torch.randn_like(x_t)
    epsilon = torch.randn_like(x_t)
    alpha = torch.tensor(0.37)

    # Disabled is a true identity, including object identity.
    assert OasisEngine._apply_noisy_map_reference(x_t, None, alpha) is x_t

    mask = torch.zeros(1, 1, 1, 3, 4)
    mask[..., 1, 2] = 1.0
    result = OasisEngine._apply_noisy_map_reference(
        x_t, (clean, mask, epsilon, 1.0), alpha)
    expected_map = alpha.sqrt() * clean + (1.0 - alpha).sqrt() * epsilon
    assert torch.allclose(result[..., 1, 2], expected_map[..., 1, 2])
    outside = mask.expand_as(x_t) == 0
    assert torch.equal(result[outside], x_t[outside])

    full = torch.ones_like(mask)
    full_result = OasisEngine._apply_noisy_map_reference(
        x_t, (clean, full, epsilon, 1.0), alpha)
    assert torch.allclose(full_result, expected_map)
    print("PASS_NOISY_MAP_REFERENCE_UNIT")


if __name__ == "__main__":
    main()
