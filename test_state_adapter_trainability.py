"""Gradient staging and versioned checkpoint round-trip for the tiny adapter."""
import json
from pathlib import Path

import torch

from bridge_state import BRIDGE_STATE_SCHEMA_VERSION
from state_condition_adapter import (GatedStateConditionAdapter,
                                     load_adapter_checkpoint,
                                     save_adapter_checkpoint)


def grad_norm(parameters):
    values = [p.grad.detach().abs().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum()) if values else 0.0


def main():
    torch.manual_seed(7)
    adapter = GatedStateConditionAdapter(64, 16, bottleneck=16)
    state = torch.randn(32, 64)
    target = torch.randn(32, 16) * 0.2
    initial = adapter(state)
    assert torch.equal(initial, torch.zeros_like(initial))
    optimizer = torch.optim.Adam(adapter.parameters(), lr=0.04)
    losses = []
    optimizer.zero_grad(set_to_none=True)
    loss = (adapter(state) - target).square().mean()
    loss.backward()
    gate_grad_first = float(adapter.gate.grad.abs())
    net_grad_first = grad_norm(adapter.net.parameters())
    assert gate_grad_first > 0 and net_grad_first == 0
    optimizer.step()
    gate_after_first = float(adapter.gate.detach())
    assert gate_after_first != 0

    net_grad_after_gate = 0.0
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = (adapter(state) - target).square().mean()
        loss.backward()
        current_net_grad = grad_norm(adapter.net.parameters())
        if current_net_grad > 0 and torch.isfinite(torch.tensor(current_net_grad)):
            net_grad_after_gate = max(net_grad_after_gate, current_net_grad)
        optimizer.step()
        losses.append(float(loss.detach()))
    assert net_grad_after_gate > 0 and losses[-1] < losses[0] * 0.25

    out = Path("outputs/state_adapter")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "trainability_checkpoint.pt"
    save_adapter_checkpoint(checkpoint, adapter)
    restored = GatedStateConditionAdapter(64, 16, bottleneck=16)
    load_adapter_checkpoint(checkpoint, restored)
    assert all(torch.equal(a, b) for a, b in zip(adapter.state_dict().values(),
                                                 restored.state_dict().values()))
    assert torch.equal(adapter(state), restored(state))
    wrong_dim_rejected = False
    try:
        load_adapter_checkpoint(checkpoint, GatedStateConditionAdapter(63, 16, 16))
    except ValueError:
        wrong_dim_rejected = True
    wrong_schema_rejected = False
    try:
        load_adapter_checkpoint(checkpoint, restored,
                                expected_schema_version=BRIDGE_STATE_SCHEMA_VERSION + 1)
    except ValueError:
        wrong_schema_rejected = True
    assert wrong_dim_rejected and wrong_schema_rejected
    report = {
        "status": "PASS", "initial_output_exact_zero": True,
        "gate_grad_first": gate_grad_first, "net_grad_first": net_grad_first,
        "gate_after_first": gate_after_first,
        "net_grad_after_gate": net_grad_after_gate,
        "loss_first": losses[0], "loss_last": losses[-1],
        "checkpoint_bitwise_restore": True,
        "wrong_dim_rejected": wrong_dim_rejected,
        "wrong_schema_rejected": wrong_schema_rejected,
        "schema_version": BRIDGE_STATE_SCHEMA_VERSION,
    }
    (out / "trainability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def test_state_adapter_training_contract():
    main()


if __name__ == "__main__":
    main()
