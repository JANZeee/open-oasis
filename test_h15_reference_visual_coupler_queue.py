#!/usr/bin/env python3
"""CPU-only contract checks for H15's ephemeral v7 condition queue.

No OASIS/VAE checkpoint is loaded.  The small v7 module below exists only so
the queue can verify the exact State Spine V2 / pose contract used at runtime.
"""
from __future__ import annotations

import oasis_engine as oasis_engine_module
import torch

from bridge_state_v2 import STATE_SPINE_V2_DIM, STATE_SPINE_V2_SCHEMA_VERSION
from oasis_engine import OasisEngine
from spatial_state_adapter import GeometryBoundedSceneConditionedVisualCoupler


class _Encoded:
    def __init__(self, mean: torch.Tensor) -> None:
        self.mean = mean


class _TinyVAE:
    """Enough of the VAE API to exercise reset() without model weights."""

    def encode(self, image: torch.Tensor) -> _Encoded:
        return _Encoded(torch.zeros(
            image.shape[0], 18 * 32, 16, dtype=image.dtype,
            device=image.device))

    def decode(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            latent_tokens.shape[0], 3, 360, 640,
            dtype=latent_tokens.dtype, device=latent_tokens.device)


def _bare_engine() -> OasisEngine:
    """Build a queue fixture without calling OasisEngine.__init__()."""
    engine = OasisEngine.__new__(OasisEngine)
    engine.device = torch.device("cpu")
    engine.latents = torch.zeros(1, 1, 16, 18, 32)
    engine.spatial_state_adapter = GeometryBoundedSceneConditionedVisualCoupler(
        STATE_SPINE_V2_DIM, hidden_size=8, state_bottleneck=4,
        token_bottleneck=4, pose_dim=6).eval()
    engine.spatial_state_dim = STATE_SPINE_V2_DIM
    engine.spatial_state_schema_version = STATE_SPINE_V2_SCHEMA_VERSION
    engine._next_spatial_state_condition = None
    engine._next_spatial_mask = None
    engine._next_reference_visual_coupler_condition = None
    return engine


def _valid_inputs():
    state = torch.zeros(STATE_SPINE_V2_DIM)
    state[0] = STATE_SPINE_V2_SCHEMA_VERSION
    target = torch.zeros(9, 16)
    target[4, 8] = 1.0
    support = torch.zeros(9, 16)
    support[3:6, 7:10] = 1.0
    reference = torch.randn(16, 18, 32)
    pose = torch.zeros(6)
    return state, target, reference, pose, support


def _raises(fn) -> None:
    try:
        fn()
    except (RuntimeError, ValueError):
        return
    raise AssertionError("expected a fail-closed queue validation error")


def _reset_fixture() -> OasisEngine:
    engine = _bare_engine()
    engine.vae = _TinyVAE()
    engine.state_adapter = None
    engine.temporal_action_coupler = None
    engine.state_dim = 0
    engine.context_noise = False
    engine.base_seed = 0
    engine._g_sample = torch.Generator(device="cpu")
    engine._g_context = torch.Generator(device="cpu")
    engine._g_memory = torch.Generator(device="cpu")
    engine._prefill = lambda: None
    engine.flow_pose = False
    engine.caches = []
    return engine


def _step_fixture():
    """Stub only OASIS forwards to test H15 step routing on CPU."""
    engine = _bare_engine()
    engine.actions = torch.zeros(1, 1, 25)
    engine.state_adapter = None
    engine.temporal_action_coupler = None
    engine.state_conditions = None
    engine.spatial_state_conditions = torch.zeros(1, 1, STATE_SPINE_V2_DIM)
    engine.spatial_masks = torch.zeros(1, 1, 9, 16)
    engine._next_state_condition = None
    engine._next_latent_reference = None
    engine._next_latent_reference_mask = None
    engine._next_latent_reference_strength = 0.0
    engine._next_latent_reference_scope = None
    engine._next_latent_reference_corrector = None
    engine._next_noisy_map_reference = None
    engine._next_noisy_map_mask = None
    engine._next_noisy_map_epsilon = None
    engine._next_noisy_map_strength = 0.0
    engine._next_noisy_map_outside_lock = False
    engine.sampler = "ddim"
    engine.memory = False
    engine.anchor = False
    engine.renorm_alpha = 0.0
    engine.lowpass_alpha = 0.0
    engine.reproject_every = 0
    engine.color_anchor = 0.0
    engine.eps_scale = 1.0
    engine.ddim_steps = 10
    engine.noise_range = torch.linspace(-1, 999, 11)
    engine.alphas_cumprod = torch.full((1000,), 0.5)
    engine._g_sample = torch.Generator(device="cpu").manual_seed(17)
    engine._g_context = torch.Generator(device="cpu").manual_seed(18)
    engine.context_noise = False
    engine.pos_base = 0
    engine.frames_generated = 0
    engine.context_frames = 8
    engine.window_mode = "stream"
    engine.recache_every = 0
    engine._cam = None
    engine.profile = False
    engine.nan_events = 0
    engine._reproj_img_min = 0.0
    engine._reproj_img_max = 0.0
    engine._reproj_clip_frac = 0.0
    calls = []
    supports = []

    def forward(x_last, timestep, _act, _pos, **kwargs):
        calls.append((int(timestep), kwargs))
        return torch.zeros_like(x_last)

    def outside_lock(candidate, baseline, support_mask):
        supports.append(support_mask.clone())
        return OasisEngine._apply_noisy_map_outside_lock(
            candidate, baseline, support_mask)

    engine._forward_one = forward
    engine._apply_noisy_map_outside_lock = outside_lock
    engine._extend_cache = lambda *_args, **_kwargs: None
    engine._decode = lambda _latent: torch.zeros(
        360, 640, 3, dtype=torch.uint8).numpy()
    return engine, calls, supports


def main() -> None:
    torch.manual_seed(20260811)
    state, target, reference, pose, support = _valid_inputs()

    engine = _bare_engine()
    engine.set_next_reference_visual_coupler_condition(
        state, target, reference, pose, support)
    bundle = engine._next_reference_visual_coupler_condition
    assert bundle is not None
    assert tuple(bundle[0].shape) == (1, 1, 72)
    assert tuple(bundle[1].shape) == (1, 1, 9, 16)
    assert tuple(bundle[2].shape) == (1, 1, 16, 18, 32)
    assert tuple(bundle[3].shape) == (1, 1, 6)
    assert tuple(bundle[4].shape) == (1, 1, 9, 16)
    assert engine._consume_next_reference_visual_coupler_condition() is not None
    assert engine._next_reference_visual_coupler_condition is None

    # Schema, support containment, and tensor shape checks fail before a
    # condition is ever installed.
    bad_schema = state.clone()
    bad_schema[0] = 1.0
    _raises(lambda: _bare_engine().set_next_reference_visual_coupler_condition(
        bad_schema, target, reference, pose, support))
    _raises(lambda: _bare_engine().set_next_reference_visual_coupler_condition(
        state, target, reference[:, :-1], pose, support))
    _raises(lambda: _bare_engine().set_next_reference_visual_coupler_condition(
        state, target, reference, pose, torch.zeros_like(support)))

    # The legacy and H15 spatial queues are deliberately mutually exclusive.
    legacy_first = _bare_engine()
    legacy_first.set_next_spatial_state_condition(state, target)
    _raises(lambda: legacy_first.set_next_reference_visual_coupler_condition(
        state, target, reference, pose, support))
    h15_first = _bare_engine()
    h15_first.set_next_reference_visual_coupler_condition(
        state, target, reference, pose, support)
    _raises(lambda: h15_first.set_next_spatial_state_condition(state, target))

    # A one-token support cell corresponds to a 2x2 latent region at OASIS's
    # fixed 9x16 patch / 18x32 latent geometry.
    one = torch.zeros(1, 1, 9, 16)
    one[..., 4, 8] = 1.0
    upsampled = OasisEngine._upsample_reference_visual_coupler_support(
        one, torch.zeros(1, 1, 16, 18, 32))
    assert upsampled.dtype is torch.bool
    assert tuple(upsampled.shape) == (1, 1, 1, 18, 32)
    assert int(upsampled.sum().item()) == 4
    assert bool(upsampled[..., 8:10, 16:18].all())

    # reset() must discard an unconsumed bundle.  The fixture uses a tiny CPU
    # VAE stub and a monkey-patched prompt loader, never model checkpoints.
    reset_engine = _reset_fixture()
    reset_engine.set_next_reference_visual_coupler_condition(
        state, target, reference, pose, support)
    original_load_prompt = oasis_engine_module.load_prompt
    oasis_engine_module.load_prompt = lambda _path: torch.zeros(1, 1, 3, 360, 640)
    try:
        reset_engine.reset("unused.png")
    finally:
        oasis_engine_module.load_prompt = original_load_prompt
    assert reset_engine._next_reference_visual_coupler_condition is None
    assert int(reset_engine.spatial_state_conditions.count_nonzero()) == 0
    assert int(reset_engine.spatial_masks.count_nonzero()) == 0

    # This is a stubbed-DDIM routing check, not a generator quality test.  It
    # verifies that H13's paired baseline bypasses the installed Coupler, only
    # the candidate sees the full H15 bundle at t={299,99}, and the finalized
    # history receives zeros rather than the bundle's State Spine data.
    step_engine, calls, locked_supports = _step_fixture()
    step_engine.set_next_reference_visual_coupler_condition(
        state, target, reference, pose, support)
    map_mask = torch.zeros(18, 32)
    map_mask[0, 0] = 1.0
    step_engine.set_next_noisy_map_reference(
        torch.zeros(16, 18, 32), map_mask,
        torch.zeros(16, 18, 32), outside_lock=True)
    step_engine.step(torch.zeros(25))
    baseline_calls = [kwargs for _t, kwargs in calls
                      if kwargs.get("apply_spatial_adapter") is False]
    candidate_calls = [(t, kwargs) for t, kwargs in calls
                       if kwargs.get("apply_spatial_adapter", True)]
    assert len(baseline_calls) == 10
    assert len(candidate_calls) == 10
    active = {t: kwargs for t, kwargs in candidate_calls
              if t in {299, 99}}
    assert set(active) == {299, 99}
    for kwargs in active.values():
        assert torch.equal(kwargs["spatial_state"], state[None, None])
        assert torch.equal(kwargs["spatial_mask"], target[None, None])
        assert torch.equal(
            kwargs["spatial_reference_latent"], reference[None, None])
        assert torch.equal(kwargs["spatial_pose_features"], pose[None, None])
        assert torch.equal(kwargs["spatial_support_mask"], support[None, None])
    for timestep, kwargs in candidate_calls:
        if timestep not in {299, 99}:
            assert kwargs["spatial_reference_latent"] is None
            assert kwargs["spatial_pose_features"] is None
            assert kwargs["spatial_support_mask"] is None
            assert int(kwargs["spatial_state"].count_nonzero()) == 0
            assert int(kwargs["spatial_mask"].count_nonzero()) == 0
    assert len(locked_supports) == 10
    assert all(int(value.sum().item()) == 37 for value in locked_supports)
    assert int(step_engine.spatial_state_conditions[:, -1:].count_nonzero()) == 0
    assert int(step_engine.spatial_masks[:, -1:].count_nonzero()) == 0

    print("PASS_H15_REFERENCE_VISUAL_COUPLER_QUEUE_UNIT")


if __name__ == "__main__":
    main()
