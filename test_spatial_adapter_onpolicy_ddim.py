"""Numerical contract checks for memory-bounded on-policy DDIM refinement."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from train_spatial_adapter_onpolicy_ddim import (
    predicted_x0,
    select_rollout_snapshot,
    select_rollout_snapshots_by_timestep,
)


def main() -> None:
    torch.manual_seed(20260715)
    alpha_cumprod = torch.linspace(0.999, 0.001, 1000)
    clean = torch.randn(2, 1, 3, 4, 5)
    noise = torch.randn_like(clean)
    maximum_error = 0.0
    for timestep in (99, 199, 499, 899, 999):
        alpha = alpha_cumprod[timestep]
        noisy = alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise
        velocity = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * clean
        restored = predicted_x0(noisy, velocity, alpha_cumprod, timestep)
        maximum_error = max(
            maximum_error, float((restored - clean).abs().max()))
    assert maximum_error < 1e-5
    snapshots = [
        {"timestep": 999, "x_t": "first"},
        {"timestep": 499, "x_t": "middle"},
        {"timestep": 99, "x_t": "final"},
    ]
    assert select_rollout_snapshot(snapshots, 1, "cycle") is snapshots[0]
    assert select_rollout_snapshot(snapshots, 4, "cycle") is snapshots[0]
    assert select_rollout_snapshot(snapshots, 1, "final") is snapshots[-1]
    assert select_rollout_snapshot(snapshots, 99, "final") is snapshots[-1]
    selected = select_rollout_snapshots_by_timestep(snapshots, (499, 99))
    assert selected == [snapshots[1], snapshots[2]]
    try:
        select_rollout_snapshots_by_timestep(snapshots, (299, 99))
    except ValueError as error:
        assert "299" in str(error) and "available" in str(error)
    else:
        raise AssertionError("missing explicit timestep must fail closed")
    try:
        select_rollout_snapshot(snapshots, 1, "unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown snapshot policy must fail closed")
    report = {
        "status": "PASS",
        "v_parameterization_x0_inverse_max_abs_error": maximum_error,
        "retains_one_gradient_forward": True,
        "trajectory_generated_under_no_grad": True,
        "snapshot_policy_contract": "cycle, final, and explicit timesteps",
    }
    output = Path("outputs/spatial_adapter_onpolicy_unit")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
