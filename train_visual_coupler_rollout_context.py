"""Minimal fixed-f02 rollout-context refinement for the Visual Coupler.

The Visual Coupler architecture is unchanged.  The only new supervision
condition is the real autoregressive context immediately after:
intact -> turn away -> return -> three authoritative attacks -> destroyed.
OASIS and VAE remain frozen; no blind data is read.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from bridge_runtime import ProxyBridgeRuntime
from eval_state_spine_visual_coupler_closed_loop import (
    ROOT,
    SOURCE,
    action,
    load_fixed_scene,
    projected_patch_mask,
    trajectory,
)
from oasis_engine import SCALING, OasisEngine
from overfit_spatial_adapter_transition_pair import (
    region_losses,
    safe_grad_norm_and_clip,
)
from spatial_state_adapter import (
    MaskAwareTokenMixingInvariantSpatialStateAdapter,
    RowwiseSceneCompletionVisualCoupler,
    save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
    save_rowwise_scene_completion_visual_coupler_checkpoint,
    warmstart_rowwise_scene_completion_from_v5_checkpoint,
)
from train_spatial_adapter_onpolicy_ddim import (
    predicted_x0,
    rollout_snapshots,
    select_rollout_snapshots_by_timestep,
)


INPUT = ROOT / os.environ.get(
    "VISUAL_COUPLER_ROLLOUT_INPUT",
    "outputs/mask_aware_visible_context_v5_fold_b_to_a/"
    "onpolicy_multiview_adapter.pt")
OUTPUT = ROOT / os.environ.get(
    "VISUAL_COUPLER_ROLLOUT_OUTPUT",
    "outputs/visual_coupler_f02_rollout_context")
UPDATES = int(os.environ.get("VISUAL_COUPLER_ROLLOUT_UPDATES", "8"))
LEARNING_RATE = float(os.environ.get(
    "VISUAL_COUPLER_ROLLOUT_LR", "0.00005"))
ROWWISE_COMPLETION = os.environ.get(
    "VISUAL_COUPLER_ROLLOUT_ROWWISE", "0") == "1"
SUPERVISION_TIMESTEPS = (299, 99)
OUTSIDE_WEIGHT = 0.05
PIXEL_WEIGHT = 1.0
SEED = 2026071500


def load_destroyed_targets(device: torch.device):
    records = [
        json.loads(line)
        for line in (SOURCE / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    cache = torch.load(
        SOURCE / "multiview_latents.pt", map_location="cpu", weights_only=True)
    index = next(
        i for i, record in enumerate(records)
        if record["pair_id"] == "f02_initial_clean"
        and record["target_state_class"] == "destroyed")
    target = cache["latents"][index:index + 1, None].to(device)
    latent_mask = cache["latent_masks"][index:index + 1, None].to(device)
    scene = load_fixed_scene()
    rgb_target = torch.from_numpy(
        scene.gt_destroyed.copy()).to(device).permute(2, 0, 1)[None].float() / 255
    rgb_mask = torch.from_numpy(
        scene.pixel_mask.astype(np.float32)).to(device)[None, None]
    return scene, target, latent_mask, rgb_target, rgb_mask


@torch.no_grad()
def build_failure_context(engine: OasisEngine, scene):
    """Materialize the exact context before the destroyed_now hold frame."""
    spine = ProxyBridgeRuntime(target_block=2, selected_hotbar_slot=4)
    for stage, act in trajectory():
        if stage == "destroyed_now":
            break
        transition = spine.step(act)
        engine.set_next_spatial_state_condition(
            transition.vector, projected_patch_mask(scene, transition.snapshot))
        engine.step(torch.from_numpy(act))
    if spine.last_transition.snapshot["target_present"]:
        raise RuntimeError("State Spine did not destroy the fixed target")
    state = torch.from_numpy(spine.last_transition.vector).to(
        engine.device)[None, None]
    mask = projected_patch_mask(
        scene, spine.last_transition.snapshot).to(engine.device)[None, None]
    return spine, state, mask


def evaluate_rollout_loss(engine, state, mask, target, latent_mask,
                          rgb_target, rgb_mask, seed):
    snapshots, final = rollout_snapshots(engine, state, mask, seed)
    latent = float(region_losses(
        (final - target).square(), latent_mask).mean().cpu())
    with torch.no_grad():
        decoded = (
            engine.vae.decode(rearrange(
                final, "b t c h w -> (b t) (h w) c") / SCALING) + 1) / 2
        pixel_value = (
            ((decoded - rgb_target).abs() * rgb_mask).sum()
            / (rgb_mask.sum() * 3))
        pixel = float(pixel_value.cpu())
    return {"latent_mask_mse": latent, "rgb_mask_l1": pixel,
            "snapshots": snapshots}


def main() -> None:
    maximum_lr = 0.2 if ROWWISE_COMPLETION else 1.0e-3
    if UPDATES < 1 or UPDATES > 32 or not 0 < LEARNING_RATE <= maximum_lr:
        raise ValueError("invalid fixed rollout-context budget")
    if not torch.backends.mps.is_available():
        raise RuntimeError("rollout-context refinement requires MPS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    if ROWWISE_COMPLETION:
        coupler = engine.install_spatial_state_adapter(
            None, state_dim=64, bottleneck=128,
            architecture="rowwise_scene_completion_v6",
            token_bottleneck=64, mixer_kernel_size=5)
        warmstart_rowwise_scene_completion_from_v5_checkpoint(INPUT, coupler)
        for parameter in coupler.parameters():
            parameter.requires_grad_(False)
        coupler.completion_gate.requires_grad_(True)
    else:
        coupler = engine.install_spatial_state_adapter(INPUT)
        if not isinstance(
                coupler, MaskAwareTokenMixingInvariantSpatialStateAdapter):
            raise TypeError("expected mask-aware v5 Visual Coupler")
        coupler.token_norm.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in coupler.parameters())
    if parameter_count >= 1_000_000:
        raise RuntimeError("Visual Coupler parameter budget exceeded")
    engine.memory = True
    engine.mem_min_gap = 8
    engine.mem_max_gain = .4
    engine.mem_yaw_thresh = 15.0
    engine.flow_pose = False
    engine.base_seed = SEED
    scene, target, latent_mask, rgb_target, rgb_mask = load_destroyed_targets(
        engine.device)
    engine.reset(str(scene.prompt_path))
    _, state, mask = build_failure_context(engine, scene)

    baseline = evaluate_rollout_loss(
        engine, state, mask, target, latent_mask, rgb_target, rgb_mask,
        SEED + 4000)
    baseline.pop("snapshots")
    optimizer = torch.optim.AdamW(
        (parameter for parameter in coupler.parameters()
         if parameter.requires_grad),
        lr=LEARNING_RATE, weight_decay=0.0)
    coupler.train()
    curve = []
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        snapshots, _ = rollout_snapshots(
            engine, state, mask, SEED + 4000 + update)
        selected = select_rollout_snapshots_by_timestep(
            snapshots, SUPERVISION_TIMESTEPS)
        optimizer.zero_grad(set_to_none=True)
        rows = []
        for snapshot in selected:
            timestep = int(snapshot["timestep"])
            x_t = snapshot["x_t"]
            velocity = engine._forward_one(
                x_t, timestep,
                torch.zeros(1, 1, 25, device=engine.device),
                engine.pos_base + engine.latents.shape[1],
                spatial_state=state, spatial_mask=mask)
            clean = predicted_x0(
                x_t, velocity, engine.alphas_cumprod, timestep)
            error = (clean - target).square()
            inside = region_losses(error, latent_mask).mean()
            outside = region_losses(error, 1.0 - latent_mask).mean()
            decoded = (
                engine.vae.decode(rearrange(
                    clean, "b t c h w -> (b t) (h w) c") / SCALING) + 1) / 2
            pixel = ((decoded - rgb_target).abs() * rgb_mask).sum() / (
                rgb_mask.sum() * 3)
            loss = inside + OUTSIDE_WEIGHT * outside + PIXEL_WEIGHT * pixel
            (loss / len(selected)).backward()
            rows.append({
                "timestep": timestep,
                "inside_x0_mse": float(inside.detach().cpu()),
                "outside_x0_mse": float(outside.detach().cpu()),
                "rgb_mask_l1": float(pixel.detach().cpu()),
                "loss": float(loss.detach().cpu()),
            })
        grad_norm, grad_max, grad_scale = safe_grad_norm_and_clip(coupler)
        if any(parameter.grad is not None for parameter in engine.model.parameters()):
            raise RuntimeError("frozen OASIS received gradients")
        if any(parameter.grad is not None for parameter in engine.vae.parameters()):
            raise RuntimeError("frozen VAE received gradients")
        optimizer.step()
        # Historical context latents stay fixed, but their K/V representation
        # must reflect the updated Visual Coupler before the next replay.
        with torch.no_grad():
            engine._prefill()
        curve.append({
            "update": update,
            "timesteps": rows,
            "gradient_norm_before_clip": grad_norm,
            "gradient_max_abs_before_clip": grad_max,
            "gradient_clip_scale": grad_scale,
            "gate": float(coupler.gate.detach().cpu()),
            "completion_gate": (
                float(coupler.completion_gate.detach().cpu())
                if isinstance(coupler, RowwiseSceneCompletionVisualCoupler)
                else None),
        })
        print(json.dumps(curve[-1]), flush=True)

    coupler.eval()
    final = evaluate_rollout_loss(
        engine, state, mask, target, latent_mask, rgb_target, rgb_mask,
        SEED + 4000)
    final.pop("snapshots")
    relative_rgb_reduction = (
        (baseline["rgb_mask_l1"] - final["rgb_mask_l1"])
        / max(baseline["rgb_mask_l1"], 1.0e-12))
    report = {
        "status": "PASS_PENDING_CLOSED_LOOP_RGB"
        if relative_rgb_reduction > 0.01 else "NO_GO",
        "architecture": "State Spine-Visual Coupler Architecture",
        "scope": "fixed f02 destroyed_now autoregressive context only",
        "algorithm_change": (
            "destroyed-only horizontal visible-token completion with one "
            "trainable strength scalar"
            if ROWWISE_COMPLETION else
            "none; v5 Visual Coupler receives supervision in a 17-frame "
            "OASIS rollout context instead of a clean one-step context"),
        "input_checkpoint": str(INPUT.relative_to(ROOT)),
        "updates": UPDATES,
        "learning_rate": LEARNING_RATE,
        "supervision_timesteps": list(SUPERVISION_TIMESTEPS),
        "oasis_frozen": True,
        "vae_frozen": True,
        "visual_coupler_parameters": parameter_count,
        "trainable_visual_coupler_parameters": sum(
            parameter.numel() for parameter in coupler.parameters()
            if parameter.requires_grad),
        "baseline": baseline,
        "final": final,
        "relative_rgb_mask_l1_reduction": relative_rgb_reduction,
        "elapsed_seconds": time.perf_counter() - started,
        "curve": curve,
    }
    save_function = (
        save_rowwise_scene_completion_visual_coupler_checkpoint
        if isinstance(coupler, RowwiseSceneCompletionVisualCoupler)
        else save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint)
    save_function(OUTPUT / "visual_coupler.pt", coupler, extra={
        "status": report["status"],
        "purpose": "fixed-f02 rollout-context background completion",
        "updates": UPDATES,
        "source_checkpoint": str(INPUT.relative_to(ROOT)),
    })
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
