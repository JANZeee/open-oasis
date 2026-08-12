#!/usr/bin/env python3
"""Tensor-only invariants for the H13 paired noisy-map outside lock.

This test intentionally avoids loading OASIS weights.  The H13 driver later
checks the stronger end-to-end invariants: a paired baseline DDIM branch must
match ordinary frozen OASIS, and a queued zero map must remain RGB/latent
neutral through DDIM10.
"""
from __future__ import annotations

import torch

from oasis_engine import OasisEngine


def main() -> None:
    torch.manual_seed(20260811)
    baseline = torch.randn(1, 1, 2, 3, 4)
    candidate = torch.randn_like(baseline)
    support = torch.zeros(1, 1, 1, 3, 4, dtype=torch.bool)
    support[..., 0, 1] = True
    support[..., 2, 3] = True

    locked = OasisEngine._apply_noisy_map_outside_lock(
        candidate, baseline, support)
    expanded = support.expand_as(baseline)
    assert torch.equal(locked[~expanded], baseline[~expanded])
    assert torch.equal(locked[expanded], candidate[expanded])

    # Full support is a candidate identity; empty support is a baseline
    # identity.  These are useful guards around the exact `torch.where`
    # semantics used in H13.
    assert torch.equal(
        OasisEngine._apply_noisy_map_outside_lock(
            candidate, baseline, torch.ones_like(support)), candidate)
    assert torch.equal(
        OasisEngine._apply_noisy_map_outside_lock(
            candidate, baseline, torch.zeros_like(support)), baseline)

    try:
        OasisEngine._apply_noisy_map_outside_lock(
            candidate, baseline, support.float())
    except ValueError:
        pass
    else:  # pragma: no cover - makes a contract failure obvious
        raise AssertionError("non-bool outside-lock support was accepted")

    print("PASS_NOISY_MAP_OUTSIDE_LOCK_UNIT")


if __name__ == "__main__":
    main()
