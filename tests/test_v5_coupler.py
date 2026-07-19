"""Contracts for the retained V5 coupler and compatible predecessors."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from open_oasis.visual_coupler.coupler import (
    MaskAwareTokenMixingInvariantSpatialStateAdapter,
    OBJECT_VISUAL_STATE_INDICES,
    RowwiseSceneCompletionVisualCoupler,
    TokenAwareSpatialStateAdapter,
    TokenMixingInvariantSpatialStateAdapter,
    load_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
    load_rowwise_scene_completion_visual_coupler_checkpoint,
    load_token_mixing_invariant_spatial_adapter_checkpoint,
    save_token_aware_invariant_spatial_adapter_checkpoint,
    save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
    save_rowwise_scene_completion_visual_coupler_checkpoint,
    save_token_mixing_invariant_spatial_adapter_checkpoint,
    warmstart_token_mixing_invariant_from_v3_checkpoint,
    warmstart_rowwise_scene_completion_from_v5_checkpoint,
)


def grad_sum(parameters) -> float:
    values = [
        parameter.grad.detach().abs().sum()
        for parameter in parameters if parameter.grad is not None
    ]
    return float(torch.stack(values).sum()) if values else 0.0


def main() -> None:
    torch.manual_seed(20260716)
    adapter = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    assert torch.count_nonzero(adapter.spatial_pointwise.weight) == 0
    tokens = torch.randn(2, 1, 4, 5, 16)
    state = torch.zeros(2, 1, 64)
    state[..., 21] = 1.0  # target_block_grass
    state[..., 30] = 1.0  # target_present
    mask = torch.zeros(2, 1, 4, 5)
    mask[:, :, 1, 2] = 1.0

    zero_gate = adapter(tokens, state, mask)
    assert torch.equal(zero_gate, torch.zeros_like(zero_gate))
    assert torch.equal(tokens + zero_gate, tokens)

    with torch.no_grad():
        adapter.gate.fill_(0.5)
        # Make the spatial dependency deterministic: the edited position reads
        # its right-hand neighbor through a depthwise offset and identity 1x1.
        adapter.spatial_depthwise.weight.zero_()
        adapter.spatial_depthwise.weight[:, 0, 1, 2] = 1.0
        adapter.spatial_pointwise.weight.zero_()
        for channel in range(adapter.token_bottleneck):
            adapter.spatial_pointwise.weight[channel, channel, 0, 0] = 1.0

    active = adapter(tokens, state, mask)
    outside = mask[..., None] == 0
    assert torch.count_nonzero(active.masked_select(outside)) == 0
    assert torch.count_nonzero(active[:, :, 1, 2]) > 0

    neighbor_changed = tokens.clone()
    neighbor_changed[:, :, 1, 3, 0] += 1.0
    assert not torch.equal(
        active[:, :, 1, 2],
        adapter(neighbor_changed, state, mask)[:, :, 1, 2])

    far_changed = tokens.clone()
    far_changed[:, :, 3, 4, 0] += 1.0
    assert torch.equal(active, adapter(far_changed, state, mask))

    target_changed = tokens.clone()
    target_changed[:, :, 1, 2, 0] += 1.0
    assert not torch.equal(active, adapter(target_changed, state, mask))

    nuisance_changed = state.clone()
    excluded = sorted(set(range(64)) - set(OBJECT_VISUAL_STATE_INDICES))
    nuisance_changed[..., excluded] = torch.randn(
        2, 1, len(excluded))
    assert torch.equal(active, adapter(tokens, nuisance_changed, mask))
    destroyed = state.clone()
    destroyed[..., 30] = 0.0
    destroyed[..., 31] = 1.0
    assert not torch.equal(active, adapter(tokens, destroyed, mask))

    active_gate_zero_mask = adapter(tokens, state, torch.zeros_like(mask))
    assert torch.equal(
        active_gate_zero_mask, torch.zeros_like(active_gate_zero_mask))

    adapter.zero_grad(set_to_none=True)
    adapter.gate.data.zero_()
    adapter(tokens, state, mask).sum().backward()
    first_gate_grad = float(adapter.gate.grad.abs())
    first_path_grad = (
        grad_sum(adapter.state_net.parameters())
        + grad_sum(adapter.token_norm.parameters())
        + grad_sum(adapter.token_down.parameters())
        + grad_sum(adapter.token_up.parameters())
        + grad_sum(adapter.spatial_depthwise.parameters())
        + grad_sum(adapter.spatial_pointwise.parameters()))
    assert first_gate_grad > 0 and first_path_grad == 0

    adapter.zero_grad(set_to_none=True)
    adapter.gate.data.fill_(0.1)
    adapter(tokens, state, mask).square().mean().backward()
    active_mixer_grad = (
        grad_sum(adapter.spatial_depthwise.parameters())
        + grad_sum(adapter.spatial_pointwise.parameters()))
    active_path_grad = (
        active_mixer_grad
        + grad_sum(adapter.state_net.parameters())
        + grad_sum(adapter.token_down.parameters())
        + grad_sum(adapter.token_up.parameters()))
    assert active_mixer_grad > 0 and active_path_grad > 0

    output = Path("outputs/token_mixing_spatial_adapter_unit")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "unit_v4_checkpoint.pt"
    save_token_mixing_invariant_spatial_adapter_checkpoint(
        checkpoint, adapter, extra={"test": "v4"})
    restored = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    payload = load_token_mixing_invariant_spatial_adapter_checkpoint(
        checkpoint, restored)
    assert payload["mixer_kernel_size"] == 3
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            adapter.state_dict().values(), restored.state_dict().values()))

    production_parameters = sum(
        parameter.numel()
        for parameter in TokenMixingInvariantSpatialStateAdapter(
            64, 1024, state_bottleneck=128,
            token_bottleneck=64).parameters())
    assert production_parameters == 155_473
    assert production_parameters < 1_000_000

    torch.manual_seed(77)
    seeded_left = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    torch.manual_seed(77)
    seeded_right = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    seeded_initialization_equal = all(
        torch.equal(left, right)
        for left, right in zip(
            seeded_left.state_dict().values(),
            seeded_right.state_dict().values()))
    assert seeded_initialization_equal

    # A v4 Adapter warm-started from v3 must be exactly v3 before the new
    # residual mixer learns anything, including with an active nonzero gate.
    v3 = TokenAwareSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        state_feature_indices=OBJECT_VISUAL_STATE_INDICES)
    with torch.no_grad():
        v3.gate.fill_(0.37)
    v3_checkpoint = output / "unit_v3_warmstart.pt"
    save_token_aware_invariant_spatial_adapter_checkpoint(
        v3_checkpoint, v3, extra={"test": "v3-to-v4"})
    warm_v4 = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4)
    warm_payload = warmstart_token_mixing_invariant_from_v3_checkpoint(
        v3_checkpoint, warm_v4)
    v3_output = v3(tokens, state, mask)
    warm_v4_output = warm_v4(tokens, state, mask)
    assert torch.equal(v3_output, warm_v4_output)
    assert torch.count_nonzero(warm_v4.spatial_pointwise.weight) == 0
    for key, value in v3.state_dict().items():
        assert torch.equal(value, warm_v4.state_dict()[key])

    # The 5x5 candidate may read a two-token halo, but must still write only
    # inside the authoritative mask.  Its zero-residual v3 warm-start remains
    # bitwise equivalent before training.
    wide = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    wide_tokens = torch.randn(1, 1, 5, 7, 16)
    wide_state = state[:1]
    wide_mask = torch.zeros(1, 1, 5, 7)
    wide_mask[:, :, 2, 2] = 1.0
    with torch.no_grad():
        wide.gate.fill_(0.5)
        wide.spatial_depthwise.weight.zero_()
        wide.spatial_depthwise.weight[:, 0, 2, 4] = 1.0
        wide.spatial_pointwise.weight.zero_()
        for channel in range(wide.token_bottleneck):
            wide.spatial_pointwise.weight[channel, channel, 0, 0] = 1.0
    wide_active = wide(wide_tokens, wide_state, wide_mask)
    two_away = wide_tokens.clone()
    two_away[:, :, 2, 4, 0] += 1.0
    assert not torch.equal(
        wide_active[:, :, 2, 2],
        wide(two_away, wide_state, wide_mask)[:, :, 2, 2])
    three_away = wide_tokens.clone()
    three_away[:, :, 2, 5, 0] += 1.0
    assert torch.equal(
        wide_active, wide(three_away, wide_state, wide_mask))
    assert torch.count_nonzero(
        wide_active.masked_select(wide_mask[..., None] == 0)) == 0
    wide_warm = TokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    warmstart_token_mixing_invariant_from_v3_checkpoint(
        v3_checkpoint, wide_warm)
    assert torch.equal(
        v3(wide_tokens, wide_state, wide_mask),
        wide_warm(wide_tokens, wide_state, wide_mask))
    wide_parameters = sum(
        parameter.numel()
        for parameter in TokenMixingInvariantSpatialStateAdapter(
            64, 1024, state_bottleneck=128, token_bottleneck=64,
            mixer_kernel_size=5).parameters())
    assert wide_parameters == 156_497

    # v5 changes one mechanism only: the new branch sees a normalized 5x5
    # average of visible (1-mask) scene tokens.  A fully masked neighboring
    # token must therefore be ignored while an equally distant visible token
    # must affect the target residual.
    visible = MaskAwareTokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    warmstart_token_mixing_invariant_from_v3_checkpoint(
        v3_checkpoint, visible)
    assert torch.equal(
        v3(wide_tokens, wide_state, wide_mask),
        visible(wide_tokens, wide_state, wide_mask))
    assert torch.count_nonzero(visible.context_pointwise.weight) == 0
    visible_mask = wide_mask.clone()
    visible_mask[:, :, 2, 3] = 1.0
    with torch.no_grad():
        visible.gate.fill_(0.5)
        for channel in range(visible.token_bottleneck):
            visible.context_pointwise.weight[channel, channel, 0, 0] = 1.0
    visible_active = visible(wide_tokens, wide_state, visible_mask)
    masked_neighbor = wide_tokens.clone()
    masked_neighbor[:, :, 2, 3, 0] += 1.0
    assert torch.equal(
        visible_active[:, :, 2, 2],
        visible(masked_neighbor, wide_state, visible_mask)[:, :, 2, 2])
    unmasked_neighbor = wide_tokens.clone()
    unmasked_neighbor[:, :, 2, 4, 0] += 1.0
    assert not torch.equal(
        visible_active[:, :, 2, 2],
        visible(unmasked_neighbor, wide_state, visible_mask)[:, :, 2, 2])
    assert torch.equal(
        visible(wide_tokens, wide_state, torch.zeros_like(wide_mask)),
        torch.zeros_like(visible_active))
    visible_checkpoint = output / "unit_v5_checkpoint.pt"
    save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
        visible_checkpoint, visible, extra={"test": "visible-context"})
    visible_restored = MaskAwareTokenMixingInvariantSpatialStateAdapter(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    load_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
        visible_checkpoint, visible_restored)
    assert all(torch.equal(left, right) for left, right in zip(
        visible.state_dict().values(), visible_restored.state_dict().values()))
    visible_parameters = sum(
        parameter.numel()
        for parameter in MaskAwareTokenMixingInvariantSpatialStateAdapter(
            64, 1024, state_bottleneck=128, token_bottleneck=64,
            mixer_kernel_size=5).parameters())
    assert visible_parameters == 160_593
    assert visible_parameters < 1_000_000

    # v6 is v5 plus one destroyed-only scalar-gated row-wise completion path.
    # Its zero completion gate is exactly v5, and intact state never activates it.
    rowwise = RowwiseSceneCompletionVisualCoupler(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    warmstart_rowwise_scene_completion_from_v5_checkpoint(
        visible_checkpoint, rowwise)
    assert torch.equal(
        visible(wide_tokens, wide_state, visible_mask),
        rowwise(wide_tokens, wide_state, visible_mask))
    destroyed_state = wide_state.clone()
    destroyed_state[..., 30] = 0.0
    with torch.no_grad():
        rowwise.completion_gate.fill_(0.5)
    assert not torch.equal(
        visible(wide_tokens, destroyed_state, visible_mask),
        rowwise(wide_tokens, destroyed_state, visible_mask))
    assert torch.equal(
        visible(wide_tokens, wide_state, visible_mask),
        rowwise(wide_tokens, wide_state, visible_mask))
    assert torch.count_nonzero(
        rowwise(wide_tokens, destroyed_state, visible_mask).masked_select(
            visible_mask[..., None] == 0)) == 0
    assert torch.equal(
        rowwise(wide_tokens, destroyed_state, torch.zeros_like(visible_mask)),
        torch.zeros_like(visible_active))
    rowwise_checkpoint = output / "unit_v6_checkpoint.pt"
    save_rowwise_scene_completion_visual_coupler_checkpoint(
        rowwise_checkpoint, rowwise, extra={"test": "rowwise-completion"})
    rowwise_restored = RowwiseSceneCompletionVisualCoupler(
        64, 16, state_bottleneck=8, token_bottleneck=4,
        mixer_kernel_size=5)
    load_rowwise_scene_completion_visual_coupler_checkpoint(
        rowwise_checkpoint, rowwise_restored)
    assert all(torch.equal(left, right) for left, right in zip(
        rowwise.state_dict().values(), rowwise_restored.state_dict().values()))
    rowwise_parameters = sum(
        parameter.numel()
        for parameter in RowwiseSceneCompletionVisualCoupler(
            64, 1024, state_bottleneck=128, token_bottleneck=64,
            mixer_kernel_size=5).parameters())
    assert rowwise_parameters == 160_594

    report = {
        "status": "PASS",
        "architecture": "token_mixing_invariant_v4",
        "zero_gate_bitwise_neutral": True,
        "active_zero_mask_bitwise_zero": True,
        "output_strictly_mask_localized": True,
        "immediate_neighbor_changes_target_residual": True,
        "outside_one_token_halo_bitwise_ignored": True,
        "target_token_dependent": True,
        "nuisance_fields_bitwise_ignored": True,
        "authoritative_object_state_dependent": True,
        "first_gate_grad": first_gate_grad,
        "first_path_grad": first_path_grad,
        "active_mixer_grad": active_mixer_grad,
        "active_path_grad": active_path_grad,
        "checkpoint_bitwise_restore": True,
        "checkpoint_extra": payload["extra"],
        "mixer_kernel_size": adapter.mixer_kernel_size,
        "production_parameters": production_parameters,
        "under_one_million": production_parameters < 1_000_000,
        "seeded_initialization_equal": seeded_initialization_equal,
        "zero_residual_mixer_initialization": True,
        "v3_warmstart_bitwise_equivalent": True,
        "v3_warmstart_extra": warm_payload["extra"],
        "wide_mixer_kernel_size": wide.mixer_kernel_size,
        "wide_reads_two_token_halo": True,
        "wide_output_strictly_mask_localized": True,
        "wide_ignores_outside_two_token_halo": True,
        "wide_v3_warmstart_bitwise_equivalent": True,
        "wide_production_parameters": wide_parameters,
        "mask_aware_visible_context": True,
        "fully_masked_neighbor_ignored": True,
        "visible_neighbor_changes_target_residual": True,
        "visible_context_checkpoint_bitwise_restore": True,
        "visible_context_production_parameters": visible_parameters,
        "rowwise_destroyed_scene_completion": True,
        "rowwise_intact_bitwise_v5": True,
        "rowwise_zero_mask_bitwise_zero": True,
        "rowwise_checkpoint_bitwise_restore": True,
        "rowwise_production_parameters": rowwise_parameters,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def test_token_mixing_adapter_contract():
    main()


if __name__ == "__main__":
    main()
