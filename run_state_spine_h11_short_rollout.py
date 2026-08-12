#!/usr/bin/env python3
"""One fixed-budget H11 full-DDIM10 short causal Visual Coupler pilot.

The scope is intentionally narrow: Train only teaches a fresh <1M parameter
72-D State Spine V2 Visual Coupler from a three-frame *self-generated* DDIM10
context.  The independently captured H11 Dev scene is then evaluated with
paired noise under original frozen OASIS, gate-zero State Spine conditioning,
and the trained Coupler.  No latent/RGB reference transport and no H11 Test
input are permitted in this experiment.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw
from torch.nn import functional as F

from bridge_state_v2 import FIELD_INDEX_V2, STATE_SPINE_V2_SCHEMA_VERSION
from oasis_engine import NOISE_ABS_MAX, OasisEngine
from overfit_spatial_adapter_transition_pair import region_losses, safe_grad_norm_and_clip
from spatial_state_adapter import (
    MaskAwareTokenMixingInvariantSpatialStateAdapter,
    save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
)
from train_spatial_adapter_onpolicy_ddim import predicted_x0
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask


ROOT = Path(__file__).resolve().parent
# Revision-2 H11 cache/session data had a two-block placement artifact.  The
# r4 caches are rebuilt only from the repaired single-target captures; retain
# the old output directories as historical NO-GO evidence rather than silently
# continuing to train on them.
TRAIN_SOURCE = ROOT / "outputs/state_spine_h11_sequence_train_cache_r4"
DEV_SOURCE = ROOT / "outputs/state_spine_h11_sequence_dev_cache_r4"
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h11_short_rollout_v2_r4"
SEED = 2026081001
INITIAL_GATE = 0.15
LEARNING_RATE = 5.0e-5
OUTSIDE_WEIGHT = 0.05
DDIM_TIMESTEPS = (299, 99)
PARAMETER_LIMIT = 1_000_000
MIN_TERMINAL_ROI_REDUCTION = 0.05

# The V2 selector is explicit because historical V1 object indices cannot
# express placed state or the terminal destroy/place events.  It still excludes
# camera coordinates and revision counters: pose/location arrive through the
# authoritative mask, not a scene-id shortcut.
H11_VISUAL_STATE_FIELDS = (
    "target_block_air", "target_block_grass", "target_block_dirt",
    "target_block_stone", "target_block_wood", "target_block_sand",
    "target_present", "break_progress",
    "event_block_damaged", "event_block_destroyed", "event_block_placed",
    "object_visual_intact", "object_visual_destroyed", "object_visual_placed",
    "phase_attack_transition", "phase_placement_transition",
    "placement_support_valid", "placement_slot_selected",
    "placement_inventory_available", "placement_item_matches_target",
)
H11_VISUAL_STATE_INDICES = tuple(FIELD_INDEX_V2[field] for field in H11_VISUAL_STATE_FIELDS)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def module_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def module_non_gate_sha256(module: torch.nn.Module) -> str:
    """Digest learned content separately from scalar residual gates."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if name == "gate" or name.endswith("_gate"):
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def zero_initialize_output(adapter: MaskAwareTokenMixingInvariantSpatialStateAdapter) -> None:
    """Make an active-gate, untrained Coupler exactly neutral at initialization.

    A nonzero gate is necessary for gradients to reach a newly added residual
    branch.  Zeroing only the final projection makes the active pre-training
    control identical to frozen OASIS while still allowing that projection to
    learn on the first update.  It removes random-adapter perturbation as a
    possible explanation for any later visual difference.
    """
    with torch.no_grad():
        adapter.token_up.weight.zero_()
        if adapter.token_up.bias is not None:
            adapter.token_up.bias.zero_()


def load_cache(source: Path, expected_status: str, expected_split: str) -> tuple[dict, list[dict], dict]:
    report = json.loads((source / "report.json").read_text())
    if (report.get("status") != expected_status
            or report.get("split") != expected_split
            or report.get("reference_policy") != "none"
            or report.get("test_accessed") is not False):
        raise RuntimeError(f"invalid H11 {expected_split} cache report")
    cache = torch.load(source / "sequence_cache.pt", map_location="cpu", weights_only=True)
    records = read_jsonl(source / "records.jsonl")
    if (cache.get("protocol_id") != report.get("protocol_id")
            or len(records) != int(report["records"])
            or tuple(cache["states"].shape) != (len(records), 72)
            or tuple(cache["actions"].shape) != (len(records), 25)):
        raise RuntimeError(f"invalid H11 {expected_split} cache payload")
    if any(row.get("split") != expected_split for row in records):
        raise RuntimeError(f"H11 {expected_split} manifest contains another split")
    return cache, records, report


def groups(records: list[dict]) -> dict[int, list[int]]:
    result: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        if int(row["record_index"]) != index:
            raise RuntimeError("H11 record ordering changed")
        result[int(row["sequence_index"])].append(index)
    for sequence_index, indices in result.items():
        if len(indices) != 3 or [records[index]["sequence_offset"] for index in indices] != [0, 1, 2]:
            raise RuntimeError(f"invalid H11 three-frame sequence {sequence_index}")
        if len({records[index]["sequence_id"] for index in indices}) != 1:
            raise RuntimeError("H11 sequence identity changed")
    return dict(sorted(result.items()))


def make_engine(*, checkpoint: Path | None = None,
                state_conditioning: bool = False) -> tuple[OasisEngine, MaskAwareTokenMixingInvariantSpatialStateAdapter | None]:
    if not torch.backends.mps.is_available():
        raise RuntimeError("H11 short rollout requires MPS")
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    adapter = None
    if checkpoint is not None:
        adapter = engine.install_spatial_state_adapter(
            checkpoint, state_schema_version=STATE_SPINE_V2_SCHEMA_VERSION)
    elif state_conditioning:
        adapter = engine.install_spatial_state_adapter(
            None, state_dim=72, bottleneck=128,
            architecture="mask_aware_token_mixing_invariant_v5",
            token_bottleneck=64, mixer_kernel_size=5,
            state_feature_indices=H11_VISUAL_STATE_INDICES,
            state_schema_version=STATE_SPINE_V2_SCHEMA_VERSION)
    if adapter is not None:
        if not isinstance(adapter, MaskAwareTokenMixingInvariantSpatialStateAdapter):
            raise RuntimeError("H11 requires the v5 mask-aware Visual Coupler")
        parameters = sum(value.numel() for value in adapter.parameters())
        if parameters >= PARAMETER_LIMIT:
            raise RuntimeError(f"H11 Visual Coupler exceeds budget: {parameters}")
        if adapter.state_dim != 72 or tuple(adapter.state_feature_indices) != H11_VISUAL_STATE_INDICES:
            raise RuntimeError("H11 Visual Coupler state selector changed")
    return engine, adapter


def release_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def state_tensor(cache: dict, index: int, device: torch.device) -> torch.Tensor:
    return cache["states"][index:index + 1, None].to(device=device, dtype=torch.float32)


def action_tensor(cache: dict, index: int, device: torch.device) -> torch.Tensor:
    return cache["actions"][index].to(device=device, dtype=torch.float32)


def mask_tensor(cache: dict, index: int, device: torch.device, *, zero: bool = False) -> torch.Tensor:
    value = cache["patch_masks"][index:index + 1, None].to(device=device, dtype=torch.float32)
    return torch.zeros_like(value) if zero else value


def support_latent_mask(cache: dict, index: int, device: torch.device) -> torch.Tensor:
    support = cache["support_masks"][index:index + 1, None].to(device=device, dtype=torch.float32)
    return F.interpolate(support, size=(18, 32), mode="nearest")


@torch.no_grad()
def ddim10_snapshots(engine: OasisEngine, state: torch.Tensor, patch_mask: torch.Tensor,
                     action: torch.Tensor, seed: int) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Full DDIM10 proposal for one next frame without mutating engine context."""
    generator = torch.Generator(device=engine.device).manual_seed(int(seed))
    x = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:], generator=generator, device=engine.device),
        -NOISE_ABS_MAX, NOISE_ABS_MAX)
    act = action.view(1, 1, -1)
    position = engine.pos_base + engine.latents.shape[1]
    snapshots: dict[int, torch.Tensor] = {}
    for step in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[step].item())
        next_timestep = int(engine.noise_range[step - 1].item())
        next_timestep = max(next_timestep, 0) if step > 1 else next_timestep
        snapshots[timestep] = x.clone()
        velocity = engine._forward_one(
            x, timestep, act, position,
            spatial_state=state, spatial_mask=patch_mask)
        clean = predicted_x0(x, velocity, engine.alphas_cumprod, timestep)
        if step == 1:
            x = clean
        else:
            alpha = engine.alphas_cumprod[timestep]
            next_alpha = engine.alphas_cumprod[next_timestep]
            noise = ((1.0 / alpha).sqrt() * x - clean) / (
                1.0 / alpha - 1.0).sqrt()
            x = next_alpha.sqrt() * clean + (1.0 - next_alpha).sqrt() * noise
    if set(DDIM_TIMESTEPS) - set(snapshots):
        raise RuntimeError("H11 DDIM schedule lacks a supervised timestep")
    return snapshots, x


def training_schedule(records: list[dict]) -> list[tuple[int, int]]:
    by_sequence = groups(records)
    # One supervision point per true Train sequence.  Terminal destroy/place
    # always supervise the post-action second generated frame; turns cycle
    # offsets so the small motion is not reduced to a still-image objective.
    selected_records = []
    for sequence_index, indices in by_sequence.items():
        kind = records[indices[0]]["sequence_kind"]
        selected = indices[1] if kind in {"destroy", "place"} else indices[sequence_index % 3]
        selected_records.append(selected)
    if (len(selected_records) != 30
            or {records[index]["sequence_kind"] for index in selected_records} != {
            "intact_turn", "destroy", "destroyed_turn", "place", "placed_turn"}):
        raise RuntimeError("H11 fixed Train schedule changed")
    # Every state/motion/transition sequence must be trained at both chosen
    # DDIM noise levels.  The prior one-pass schedule accidentally entangled
    # some task types with a single timestep.
    result = [
        (selected, timestep)
        for selected in selected_records
        for timestep in DDIM_TIMESTEPS
    ]
    if len(result) != 60:
        raise RuntimeError("H11 balanced Train schedule changed")
    return result


def train_one_update(engine: OasisEngine, adapter, cache: dict, records: list[dict],
                     sequence_groups: dict[int, list[int]], selected_index: int,
                     supervised_timestep: int, update: int,
                     optimizer: torch.optim.Optimizer) -> dict:
    selected = records[selected_index]
    indices = sequence_groups[int(selected["sequence_index"])]
    offset = int(selected["sequence_offset"])
    engine.base_seed = SEED + 10_000 + update
    engine.reset(selected["prompt_rgb_path"])
    # The preceding generated frames, not ground-truth RGB, form the context.
    for index in indices[:offset]:
        engine.set_next_spatial_state_condition(
            state_tensor(cache, index, engine.device), mask_tensor(cache, index, engine.device))
        engine.step(action_tensor(cache, index, engine.device))
    state = state_tensor(cache, selected_index, engine.device)
    patch_mask = mask_tensor(cache, selected_index, engine.device)
    action = action_tensor(cache, selected_index, engine.device)
    snapshots, _ = ddim10_snapshots(
        engine, state, patch_mask, action, SEED + 20_000 + 101 * update)
    timestep = int(supervised_timestep)
    if timestep not in DDIM_TIMESTEPS:
        raise RuntimeError("H11 requested an undeclared DDIM supervision timestep")
    x_t = snapshots[timestep]
    optimizer.zero_grad(set_to_none=True)
    velocity = engine._forward_one(
        x_t, timestep, action.view(1, 1, -1),
        engine.pos_base + engine.latents.shape[1],
        spatial_state=state, spatial_mask=patch_mask)
    clean = predicted_x0(x_t, velocity, engine.alphas_cumprod, timestep)
    target = cache["target_latents"][selected_index:selected_index + 1, None].to(engine.device)
    latent_mask = cache["latent_masks"][selected_index:selected_index + 1, None].to(engine.device)
    outside_mask = 1.0 - support_latent_mask(cache, selected_index, engine.device)
    roi = region_losses((clean - target).square(), latent_mask).mean()
    outside = region_losses((clean - target).square(), outside_mask).mean()
    loss = roi + OUTSIDE_WEIGHT * outside
    loss.backward()
    if any(value.grad is not None for value in engine.model.parameters()):
        raise RuntimeError("frozen OASIS received gradients")
    if any(value.grad is not None for value in engine.vae.parameters()):
        raise RuntimeError("frozen VAE received gradients")
    grad_norm, grad_max, grad_scale = safe_grad_norm_and_clip(adapter)
    if not math.isfinite(grad_norm) or grad_norm <= 0.0 or not torch.isfinite(loss):
        raise RuntimeError("H11 rollout update has invalid loss or gradient")
    optimizer.step()
    return {
        "update": update,
        "record_index": selected_index,
        "sequence_id": selected["sequence_id"],
        "sequence_kind": selected["sequence_kind"],
        "sequence_offset": offset,
        "target_rgb_tick": selected["target_rgb_tick"],
        "supervised_ddim_timestep": timestep,
        "roi_x0_mse": float(roi.detach().cpu()),
        "outside_x0_mse": float(outside.detach().cpu()),
        "loss": float(loss.detach().cpu()),
        "gradient_norm_before_clip": grad_norm,
        "gradient_max_abs_before_clip": grad_max,
        "gradient_clip_scale": grad_scale,
        "gate": float(adapter.gate.detach().cpu()),
    }


def load_rgb(path: str) -> np.ndarray:
    with Image.open(ROOT / path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def cube_rgb_mask(record: dict, raw_ticks_by_session: dict[str, list[dict]]) -> np.ndarray:
    """Recover the analytic cube polygon for the exact evaluated RGB tick."""
    session = ROOT / Path(record["target_rgb_path"]).parents[1]
    key = str(session)
    if key not in raw_ticks_by_session:
        raw_ticks_by_session[key] = read_jsonl(session / "ticks.jsonl")
    tick = int(record["target_rgb_tick"])
    rows = raw_ticks_by_session[key]
    if not 0 <= tick < len(rows) or int(rows[tick]["index"]) != tick:
        raise RuntimeError("H11 RGB metric tick no longer aligns with recorder evidence")
    mask, geometry = cube_mask(rows[tick])
    if not geometry["visible"] or not int(mask.sum()):
        raise RuntimeError("H11 RGB metric has no visible analytic target polygon")
    return mask.astype(bool)


def frame_metrics(generated: np.ndarray, target: np.ndarray, rgb_mask: np.ndarray,
                  latent: torch.Tensor, target_latent: torch.Tensor,
                  latent_mask: torch.Tensor) -> dict:
    if generated.shape != target.shape or generated.shape != (360, 640, 3):
        raise RuntimeError("H11 generated/target RGB shape changed")
    if rgb_mask.shape != generated.shape[:2] or not np.any(rgb_mask):
        raise RuntimeError("H11 RGB metric mask changed")
    error = np.abs(generated.astype(np.float32) - target.astype(np.float32)) / 255.0
    roi = error[rgb_mask]
    outside = error[~rgb_mask]
    latent_error = region_losses((latent - target_latent).square(), latent_mask).mean()
    return {
        "rgb_roi_mae": float(roi.mean()),
        "rgb_outside_mae": float(outside.mean()),
        "rgb_roi_pixels": int(rgb_mask.sum()),
        "latent_roi_mse": float(latent_error.cpu()),
    }


def evaluate(engine: OasisEngine, cache: dict, records: list[dict], *,
             condition: str, zero_mask: bool = False,
             maximum_sequences: int | None = None) -> dict:
    if condition not in {"oasis_only", "state"}:
        raise ValueError("unknown H11 evaluation condition")
    sequence_groups = groups(records)
    if maximum_sequences is not None:
        sequence_groups = dict(list(sequence_groups.items())[:maximum_sequences])
    frame_rows, frames, latents = [], {}, {}
    raw_ticks_by_session: dict[str, list[dict]] = {}
    started = time.perf_counter()
    for sequence_index, indices in sequence_groups.items():
        first = records[indices[0]]
        engine.base_seed = SEED + 40_000 + sequence_index
        engine.reset(first["prompt_rgb_path"])
        for index in indices:
            if condition == "state":
                engine.set_next_spatial_state_condition(
                    state_tensor(cache, index, engine.device),
                    mask_tensor(cache, index, engine.device, zero=zero_mask))
            result = engine.step(action_tensor(cache, index, engine.device))
            generated = result["frame"]
            latent = engine.latents[:, -1:].detach().float().cpu()
            target = load_rgb(records[index]["target_rgb_path"])
            target_latent = cache["target_latents"][index:index + 1, None]
            latent_mask = cache["latent_masks"][index:index + 1, None]
            rgb_mask = cube_rgb_mask(records[index], raw_ticks_by_session)
            metrics = frame_metrics(
                generated, target, rgb_mask,
                latent, target_latent, latent_mask)
            frame_rows.append({
                "record_index": index,
                "sequence_id": records[index]["sequence_id"],
                "sequence_kind": records[index]["sequence_kind"],
                "sequence_offset": records[index]["sequence_offset"],
                "target_rgb_tick": records[index]["target_rgb_tick"],
                "seconds": float(result["seconds_raw"]),
                **metrics,
            })
            frames[index] = generated.copy()
            latents[index] = latent.clone()
    def aggregate(rows: list[dict]) -> dict:
        if not rows:
            return {"frames": 0}
        return {
            "frames": len(rows),
            "rgb_roi_mae_mean": float(np.mean([row["rgb_roi_mae"] for row in rows])),
            "rgb_roi_mae_p95": float(np.percentile([row["rgb_roi_mae"] for row in rows], 95)),
            "rgb_outside_mae_mean": float(np.mean([row["rgb_outside_mae"] for row in rows])),
            "latent_roi_mse_mean": float(np.mean([row["latent_roi_mse"] for row in rows])),
            "step_seconds_mean": float(np.mean([row["seconds"] for row in rows])),
        }
    by_kind = {"all": aggregate(frame_rows)}
    for kind in sorted({row["sequence_kind"] for row in frame_rows}):
        by_kind[kind] = aggregate([row for row in frame_rows if row["sequence_kind"] == kind])
    for event, key in (("block_destroyed", "destroy_terminal"), ("block_placed", "place_terminal")):
        selected = [
            row for row in frame_rows
            if event in records[row["record_index"]]["event_kinds"]
        ]
        by_kind[key] = aggregate(selected)
    return {
        "condition": condition,
        "zero_mask": zero_mask,
        "frames": frame_rows,
        "summary": by_kind,
        "generated_frames": frames,
        "generated_latents": latents,
        "elapsed_seconds": time.perf_counter() - started,
    }


def bitwise_match(left: dict, right: dict) -> dict:
    left_indices, right_indices = set(left["generated_frames"]), set(right["generated_frames"])
    if left_indices != right_indices:
        return {"rgb_bitwise": False, "latent_bitwise": False, "records": 0}
    return {
        "records": len(left_indices),
        "rgb_bitwise": all(np.array_equal(
            left["generated_frames"][index], right["generated_frames"][index])
            for index in left_indices),
        "latent_bitwise": all(torch.equal(
            left["generated_latents"][index], right["generated_latents"][index])
            for index in left_indices),
    }


def make_contact(output: Path, records: list[dict], baseline: dict,
                 untrained: dict, active: dict) -> Path:
    selected = groups(records)
    width, height = 160, 90
    tiles = []
    for sequence_index, indices in selected.items():
        header = Image.new("RGB", (width * 13, 18), "white")
        ImageDraw.Draw(header).text(
            (4, 3), records[indices[0]]["sequence_id"], fill="black")
        row = Image.new("RGB", (width * 13, height), "white")
        with Image.open(ROOT / records[indices[0]]["prompt_rgb_path"]) as image:
            row.paste(image.convert("RGB").resize((width, height)), (0, 0))
        for offset, index in enumerate(indices):
            target = Image.fromarray(load_rgb(records[index]["target_rgb_path"])).resize((width, height))
            base = Image.fromarray(baseline["generated_frames"][index]).resize((width, height))
            initial = Image.fromarray(untrained["generated_frames"][index]).resize((width, height))
            coupled = Image.fromarray(active["generated_frames"][index]).resize((width, height))
            x = width * (1 + 4 * offset)
            row.paste(target, (x, 0))
            row.paste(base, (x + width, 0))
            row.paste(initial, (x + 2 * width, 0))
            row.paste(coupled, (x + 3 * width, 0))
        tiles.extend((header, row))
    legend = Image.new("RGB", (width * 13, 18), "white")
    ImageDraw.Draw(legend).text(
        (4, 3),
        "prompt | each step: Minecraft Dev target | frozen OASIS | untrained active Coupler | trained Coupler",
        fill="black")
    canvas = Image.new("RGB", (width * 13, legend.height + sum(tile.height for tile in tiles)), "white")
    cursor = 0
    canvas.paste(legend, (0, cursor))
    cursor += legend.height
    for tile in tiles:
        canvas.paste(tile, (0, cursor))
        cursor += tile.height
    path = output / "dev_full_ddim10_contact.png"
    canvas.save(path)
    return path


def relative_reduction(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / max(baseline, 1.0e-12)


def transition_comparison(baseline: dict, active: dict, key: str) -> dict | None:
    base = baseline["summary"][key]
    coupled = active["summary"][key]
    if base["frames"] == 0 or coupled["frames"] == 0:
        return None
    return {
        "roi_mae_relative_reduction": relative_reduction(
            base["rgb_roi_mae_mean"], coupled["rgb_roi_mae_mean"]),
        "outside_delta": (
            coupled["rgb_outside_mae_mean"] - base["rgb_outside_mae_mean"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-dev-sequences", type=int)
    args = parser.parse_args()
    if not 1 <= args.updates <= 60:
        raise ValueError("H11 updates must be in [1,60]")
    if args.max_dev_sequences is not None and not 1 <= args.max_dev_sequences <= 5:
        raise ValueError("max-dev-sequences must be in [1,5]")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("H11 rollout output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    train_cache, train_records, train_report = load_cache(
        TRAIN_SOURCE, "PASS_H11_TRAIN_SHORT_CAUSAL_CACHE", "train")
    dev_cache, dev_records, dev_report = load_cache(
        DEV_SOURCE, "PASS_H11_DEV_SHORT_CAUSAL_CACHE", "dev")
    if set(row["scene_id"] for row in train_records) & set(row["scene_id"] for row in dev_records):
        raise RuntimeError("H11 Train/Dev scene boundary leaked")
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)

    engine = None
    adapter = None
    try:
        engine, adapter = make_engine(state_conditioning=True)
        parameter_count = sum(value.numel() for value in adapter.parameters())
        zero_initialize_output(adapter)
        with torch.no_grad():
            adapter.gate.fill_(INITIAL_GATE)
        # This is a required active-path control, not an optional checkpoint:
        # it demonstrates that a later change came from optimization rather
        # than random token residuals exposed by opening the gate.
        initial_sha = module_sha256(adapter)
        initial_non_gate_sha = module_non_gate_sha256(adapter)
        initial_checkpoint = output / "visual_coupler_h11_v2_untrained_active.pt"
        save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
            initial_checkpoint, adapter, schema_version=STATE_SPINE_V2_SCHEMA_VERSION,
            extra={
                "protocol": "state_spine_h11_short_causal_r4_v2",
                "scope": "active-gate zero-output pre-training control",
                "reference_policy": "none",
                "state_fields": list(H11_VISUAL_STATE_FIELDS),
            })
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
        schedule = training_schedule(train_records)[:args.updates]
        train_groups = groups(train_records)
        adapter.train()
        curve = []
        started = time.perf_counter()
        for update, (selected_index, timestep) in enumerate(schedule, start=1):
            row = train_one_update(
                engine, adapter, train_cache, train_records, train_groups,
                selected_index, timestep, update, optimizer)
            curve.append(row)
            print(json.dumps(row), flush=True)
        elapsed_train = time.perf_counter() - started
        adapter.eval()
        final_sha = module_sha256(adapter)
        final_non_gate_sha = module_non_gate_sha256(adapter)
        if final_sha == initial_sha or final_non_gate_sha == initial_non_gate_sha:
            raise RuntimeError("H11 Visual Coupler learned no non-gate parameters")
        checkpoint = output / "visual_coupler_h11_v2.pt"
        save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
            checkpoint, adapter, schema_version=STATE_SPINE_V2_SCHEMA_VERSION,
            extra={
                "protocol": "state_spine_h11_short_causal_r4_v2",
                "scope": (
                    "Train-only three-frame full-DDIM10 stop-gradient rollout; "
                    "every selected sequence supervises t=299 and t=99"
                ),
                "reference_policy": "none",
                "updates": args.updates,
                "state_fields": list(H11_VISUAL_STATE_FIELDS),
            })
    finally:
        del adapter
        del engine
        release_mps()

    # A: original frozen OASIS. B: State Spine with gate zero. C: an
    # initialized-but-untrained active gate. D: trained Coupler. E: trained
    # Coupler with a zero mask.  A/B/C/E must be bitwise neutral.
    base_engine, base_adapter = make_engine()
    try:
        baseline = evaluate(
            base_engine, dev_cache, dev_records, condition="oasis_only",
            maximum_sequences=args.max_dev_sequences)
    finally:
        del base_adapter
        del base_engine
        release_mps()
    zero_engine, zero_adapter = make_engine(state_conditioning=True)
    try:
        with torch.no_grad():
            zero_adapter.gate.zero_()
        gate_zero = evaluate(
            zero_engine, dev_cache, dev_records, condition="state",
            maximum_sequences=args.max_dev_sequences)
    finally:
        del zero_adapter
        del zero_engine
        release_mps()
    initial_engine, initial_adapter = make_engine(checkpoint=initial_checkpoint)
    try:
        untrained_active = evaluate(
            initial_engine, dev_cache, dev_records, condition="state",
            maximum_sequences=args.max_dev_sequences)
    finally:
        del initial_adapter
        del initial_engine
        release_mps()
    active_engine, active_adapter = make_engine(checkpoint=checkpoint)
    try:
        active = evaluate(
            active_engine, dev_cache, dev_records, condition="state",
            maximum_sequences=args.max_dev_sequences)
    finally:
        del active_adapter
        del active_engine
        release_mps()
    mask_engine, mask_adapter = make_engine(checkpoint=checkpoint)
    try:
        zero_mask = evaluate(
            mask_engine, dev_cache, dev_records, condition="state", zero_mask=True,
            maximum_sequences=args.max_dev_sequences)
    finally:
        del mask_adapter
        del mask_engine
        release_mps()

    neutrality = {
        "zero_gate": bitwise_match(baseline, gate_zero),
        "untrained_active": bitwise_match(baseline, untrained_active),
        "zero_mask": bitwise_match(baseline, zero_mask),
    }
    if not all(value["rgb_bitwise"] and value["latent_bitwise"] for value in neutrality.values()):
        raise RuntimeError(f"H11 Visual Coupler neutrality regressed: {neutrality}")
    selected_dev_records = dev_records[:args.max_dev_sequences * 3 if args.max_dev_sequences else None]
    contact = make_contact(output, selected_dev_records, baseline, untrained_active, active)
    vs_original = {
        "destroy_terminal": transition_comparison(baseline, active, "destroy_terminal"),
        "place_terminal": transition_comparison(baseline, active, "place_terminal"),
    }
    vs_untrained_active = {
        "destroy_terminal": transition_comparison(
            untrained_active, active, "destroy_terminal"),
        "place_terminal": transition_comparison(
            untrained_active, active, "place_terminal"),
    }
    comparison = {
        "trained_vs_original_oasis": vs_original,
        "trained_vs_untrained_active": vs_untrained_active,
    }
    full_train_budget = args.updates == 60
    full_dev_protocol = args.max_dev_sequences is None or args.max_dev_sequences == 5
    terminal_comparisons = [
        *vs_original.values(), *vs_untrained_active.values(),
    ]
    visual_pass = (
        full_train_budget and full_dev_protocol
        and all(value is not None for value in terminal_comparisons)
        and all(value["roi_mae_relative_reduction"] >= MIN_TERMINAL_ROI_REDUCTION
                and value["outside_delta"] <= 0.0
                for value in terminal_comparisons if value is not None))
    smoke = not (full_train_budget and full_dev_protocol)
    report = {
        "status": (
            "PASS_H11_SHORT_CAUSAL_SMOKE" if smoke
            else ("PASS_H11_SHORT_CAUSAL_COUPLER" if visual_pass
                  else "NO_GO_H11_SHORT_CAUSAL_COUPLER")),
        "scope": (
            "fixed-budget H11 Train-only, reference-free, three-frame causal full-DDIM10 "
            "Visual Coupler pilot; Dev is one independent small-overlap scene and Test is untouched"
        ),
        "algorithm": (
            "fresh 72-D State Spine V2-conditioned v5 mask-aware Visual Coupler; "
            "zero-output active initialization, self-generated preceding DDIM10 context, "
            "and one stop-gradient DDIM snapshot replay at both t=299 and t=99"
        ),
        "oasis_frozen": True,
        "vae_frozen": True,
        "reference_transport": False,
        "test_accessed": False,
        "visual_coupler_parameters": parameter_count,
        "parameter_limit": PARAMETER_LIMIT,
        "state_schema_version": STATE_SPINE_V2_SCHEMA_VERSION,
        "state_feature_fields": list(H11_VISUAL_STATE_FIELDS),
        "train_cache": str((TRAIN_SOURCE / "report.json").relative_to(ROOT)),
        "dev_cache": str((DEV_SOURCE / "report.json").relative_to(ROOT)),
        "updates": args.updates,
        "learning_rate": LEARNING_RATE,
        "initial_gate": INITIAL_GATE,
        "supervised_ddim_timesteps": list(DDIM_TIMESTEPS),
        "balanced_timestep_supervision_per_sequence": full_train_budget,
        "train_seconds": elapsed_train,
        "initial_module_sha256": initial_sha,
        "initial_non_gate_module_sha256": initial_non_gate_sha,
        "final_module_sha256": final_sha,
        "final_non_gate_module_sha256": final_non_gate_sha,
        "curve": curve,
        "neutrality": neutrality,
        "dev_original_oasis": {key: value for key, value in baseline.items()
                               if key not in {"generated_frames", "generated_latents"}},
        "dev_state_gate_zero": {key: value for key, value in gate_zero.items()
                                if key not in {"generated_frames", "generated_latents"}},
        "dev_untrained_active_visual_coupler": {
            key: value for key, value in untrained_active.items()
            if key not in {"generated_frames", "generated_latents"}},
        "dev_active_visual_coupler": {key: value for key, value in active.items()
                                      if key not in {"generated_frames", "generated_latents"}},
        "comparison": comparison,
        "visual_pass_rule": (
            "trained Coupler must improve each destroy/place terminal by at least 5% "
            "against both original OASIS and the untrained active control, with no "
            "increase in analytic-cube-polygon outside-region MAE"
        ),
        "smoke_only": smoke,
        "artifacts": {
            "untrained_active_checkpoint": initial_checkpoint.name,
            "checkpoint": checkpoint.name,
            "dev_contact": contact.name,
        },
        "caveats": [
            "ROI is a State-Spine analytic projected cube polygon, not an independent detector.",
            "This is a short overlapping 12-degree view protocol, not off-screen persistence.",
            "No latent/RGB reference transport is included in this corrected H11 Coupler-only pilot.",
        ],
    }
    write_json(output / "report.json", report)
    print(json.dumps({
        "status": report["status"], "parameters": parameter_count,
        "comparison": comparison, "neutrality": neutrality,
        "contact": str(contact.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
