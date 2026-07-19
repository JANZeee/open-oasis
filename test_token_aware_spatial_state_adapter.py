"""Contract tests for the low-rank token-aware spatial Adapter v2."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from spatial_state_adapter import (
    OBJECT_VISUAL_STATE_INDICES,
    TokenAwareSpatialStateAdapter,
    load_token_aware_invariant_spatial_adapter_checkpoint,
    load_token_aware_spatial_adapter_checkpoint,
    save_token_aware_invariant_spatial_adapter_checkpoint,
    save_token_aware_spatial_adapter_checkpoint,
)


def grad_sum(parameters) -> float:
    values = [
        parameter.grad.detach().abs().sum()
        for parameter in parameters if parameter.grad is not None
    ]
    return float(torch.stack(values).sum()) if values else 0.0


def main() -> None:
    torch.manual_seed(20260714)
    adapter = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    tokens = torch.randn(2, 1, 2, 3, 16)
    states = torch.randn(2, 1, 64)
    mask = torch.zeros(2, 1, 2, 3)
    mask[:, :, 0, 1] = 1

    zero = adapter(tokens, states, mask)
    assert torch.equal(zero, torch.zeros_like(zero))
    assert torch.equal(tokens + zero, tokens)

    adapter.gate.data.fill_(0.5)
    active = adapter(tokens, states, mask)
    assert torch.count_nonzero(active[:, :, 1]) == 0
    assert torch.count_nonzero(active[:, :, 0, 1]) > 0
    changed_tokens = tokens.clone()
    changed_tokens[..., 0] += 0.25
    changed_states = states.clone()
    changed_states[..., 30] += 0.25
    assert not torch.equal(
        adapter(tokens, states, mask),
        adapter(changed_tokens, states, mask))
    assert not torch.equal(
        adapter(tokens, states, mask),
        adapter(tokens, changed_states, mask))

    adapter.zero_grad(set_to_none=True)
    adapter.gate.data.zero_()
    adapter(tokens, states, mask).sum().backward()
    first_gate_grad = float(adapter.gate.grad.abs())
    first_path_grad = (
        grad_sum(adapter.state_net.parameters())
        + grad_sum(adapter.token_down.parameters())
        + grad_sum(adapter.token_up.parameters()))
    assert first_gate_grad > 0 and first_path_grad == 0

    adapter.zero_grad(set_to_none=True)
    adapter.gate.data.fill_(0.1)
    adapter(tokens, states, mask).square().mean().backward()
    active_path_grad = (
        grad_sum(adapter.state_net.parameters())
        + grad_sum(adapter.token_down.parameters())
        + grad_sum(adapter.token_up.parameters()))
    assert active_path_grad > 0

    output = Path("outputs/token_aware_spatial_adapter_unit")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "unit_checkpoint.pt"
    save_token_aware_spatial_adapter_checkpoint(
        checkpoint, adapter, extra={"test": True})
    restored = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    payload = load_token_aware_spatial_adapter_checkpoint(checkpoint, restored)
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            adapter.state_dict().values(), restored.state_dict().values()))

    production_parameters = sum(
        value.numel()
        for value in TokenAwareSpatialStateAdapter(
            64, 1024, state_bottleneck=128,
            token_bottleneck=64).parameters())
    assert production_parameters < 1_000_000

    torch.manual_seed(99)
    seeded_left = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    torch.manual_seed(99)
    seeded_right = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    seeded_initialization_equal = all(
        torch.equal(left, right)
        for left, right in zip(
            seeded_left.state_dict().values(),
            seeded_right.state_dict().values()))
    assert seeded_initialization_equal

    invariant = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        state_feature_indices=OBJECT_VISUAL_STATE_INDICES)
    invariant.gate.data.fill_(0.5)
    authoritative = torch.zeros(2, 1, 64)
    authoritative[..., 21] = 1.0  # target_block_grass
    authoritative[..., 30] = 1.0  # target_present
    nuisance_changed = authoritative.clone()
    excluded = sorted(set(range(64)) - set(OBJECT_VISUAL_STATE_INDICES))
    nuisance_changed[..., excluded] = torch.randn(
        2, 1, len(excluded))
    invariant_reference = invariant(tokens, authoritative, mask)
    assert torch.equal(
        invariant_reference, invariant(tokens, nuisance_changed, mask))
    destroyed = authoritative.clone()
    destroyed[..., 30] = 0.0
    destroyed[..., 31] = 1.0
    assert not torch.equal(
        invariant_reference, invariant(tokens, destroyed, mask))

    invariant_checkpoint = output / "unit_invariant_checkpoint.pt"
    save_token_aware_invariant_spatial_adapter_checkpoint(
        invariant_checkpoint, invariant, extra={"test": "invariant"})
    invariant_restored = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        state_feature_indices=OBJECT_VISUAL_STATE_INDICES)
    invariant_payload = load_token_aware_invariant_spatial_adapter_checkpoint(
        invariant_checkpoint, invariant_restored)
    assert invariant_payload["state_feature_indices"] == (
        OBJECT_VISUAL_STATE_INDICES)
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            invariant.state_dict().values(),
            invariant_restored.state_dict().values()))
    invariant_production_parameters = sum(
        value.numel()
        for value in TokenAwareSpatialStateAdapter(
            64, 1024, state_bottleneck=128, token_bottleneck=64,
            state_feature_indices=OBJECT_VISUAL_STATE_INDICES).parameters())
    assert invariant_production_parameters < production_parameters
    report = {
        "status": "PASS",
        "zero_gate_bitwise_neutral": True,
        "active_residual_localized": True,
        "token_dependent": True,
        "state_dependent": True,
        "first_gate_grad": first_gate_grad,
        "first_path_grad": first_path_grad,
        "active_path_grad": active_path_grad,
        "checkpoint_bitwise_restore": True,
        "checkpoint_extra": payload["extra"],
        "production_parameters": production_parameters,
        "under_one_million": production_parameters < 1_000_000,
        "seeded_initialization_equal": seeded_initialization_equal,
        "invariant_nuisance_fields_bitwise_ignored": True,
        "invariant_object_state_dependent": True,
        "invariant_checkpoint_bitwise_restore": True,
        "invariant_state_feature_indices": list(OBJECT_VISUAL_STATE_INDICES),
        "invariant_production_parameters": invariant_production_parameters,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
