"""Neutrality, localization, gradients, and Visual Coupler checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from open_oasis.oasis.dit import DiT
from open_oasis.visual_coupler.coupler import (
    GatedSpatialStateAdapter,
    load_spatial_adapter_checkpoint,
    save_spatial_adapter_checkpoint,
)


def grad_norm(parameters) -> float:
    values = [p.grad.detach().abs().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum()) if values else 0.0


def main() -> None:
    torch.manual_seed(11)
    model = DiT(
        input_h=4,
        input_w=4,
        patch_size=2,
        in_channels=2,
        hidden_size=16,
        depth=1,
        num_heads=2,
        external_cond_dim=3,
        max_frames=2,
    ).eval()
    # Production uses a trained OASIS readout. Fresh DiT instances deliberately
    # zero their readout, which would make every input gradient zero and would
    # invalidate this gradient-flow test fixture.
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.02)
    torch.nn.init.zeros_(model.final_layer.linear.bias)
    adapter = GatedSpatialStateAdapter(64, 16, bottleneck=8)
    state = torch.randn(2, 1, 64)
    mask = torch.zeros(2, 1, 2, 2)
    mask[:, :, 0, 1] = 1
    x = torch.randn(2, 1, 2, 4, 4)
    t = torch.tensor([[100], [500]])
    action = torch.randn(2, 1, 3)

    baseline = model(x, t, action)
    residual_zero = adapter(state, mask)
    neutral = model(x, t, action, spatial_residual=residual_zero)
    assert torch.equal(residual_zero, torch.zeros_like(residual_zero))
    assert torch.equal(baseline, neutral)

    adapter.gate.data.fill_(0.5)
    residual_active = adapter(state, mask)
    assert torch.count_nonzero(residual_active[:, :, 1, 0]) == 0
    assert torch.count_nonzero(residual_active[:, :, 0, 1]) > 0

    adapter.gate.data.zero_()
    loss = model(x, t, action, spatial_residual=adapter(state, mask)).square().mean()
    loss.backward()
    gate_grad = float(adapter.gate.grad.abs())
    net_grad_first = grad_norm(adapter.state_net.parameters())
    assert gate_grad > 0 and net_grad_first == 0

    output = Path("outputs/spatial_state_adapter")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "unit_checkpoint.pt"
    save_spatial_adapter_checkpoint(checkpoint, adapter, extra={"test": True})
    restored = GatedSpatialStateAdapter(64, 16, bottleneck=8)
    payload = load_spatial_adapter_checkpoint(checkpoint, restored)
    assert all(
        torch.equal(left, right)
        for left, right in zip(adapter.state_dict().values(), restored.state_dict().values())
    )
    parameters = sum(value.numel() for value in adapter.parameters())
    report = {
        "status": "PASS",
        "zero_gate_bitwise_neutral": True,
        "active_residual_localized": True,
        "gate_grad_first": gate_grad,
        "net_grad_first": net_grad_first,
        "checkpoint_bitwise_restore": True,
        "checkpoint_extra": payload["extra"],
        "unit_parameters": parameters,
        "production_parameters_64_128_1024": sum(
            value.numel()
            for value in GatedSpatialStateAdapter(64, 1024, 128).parameters()
        ),
    }
    (output / "unit_test.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def test_spatial_adapter_contract():
    main()


if __name__ == "__main__":
    main()
