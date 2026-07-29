"""Eight-update Train-only smoke run for Visual Coupler v7.

This run validates plumbing and gradient boundaries.  Its RGB diagnostics are
not checkpoint-selection evidence and must not be used to tune hyperparameters.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from oasis_engine import NOISE_ABS_MAX, SCALING, OasisEngine
from overfit_spatial_adapter_transition_pair import (
    region_losses,
    safe_grad_norm_and_clip,
)
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
    load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
    save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
)
from train_spatial_adapter_onpolicy_ddim import predicted_x0


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/visual_coupler_v7_train_cache"
OUTPUT = ROOT / "outputs/visual_coupler_v7_smoke"
PROTOCOL_ID = "state_spine_visual_coupler_multiscene_v7_20260725"
SEED = 2026072501
UPDATES = 8
TIMESTEPS = (299, 99)
LEARNING_RATE = 5.0e-5
REFERENCE_STRENGTH = 0.85
INITIAL_TRAIN_GATE = 0.2
PARAMETER_LIMIT = 1_000_000
LOSS_WEIGHTS = {
    "roi": 1.0,
    "boundary": 0.5,
    "outside": 0.1,
    "state_rank": 0.25,
    "temporal": 0.25,
}
SMOKE_PAIR_IDS = (
    "v7_t00_right_tick288",
    "v7_t01_right_tick288",
    "v7_t02_right_tick288",
    "v7_t03_right_tick288",
    "v7_t04_right_tick288",
    "v7_t05_right_tick288",
    "v7_t00_left_tick288",
    "v7_t05_left_tick288",
)
RGB_PROBE_PAIR_IDS = (
    "v7_t00_right_tick288",
    "v7_t03_right_tick288",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def pair_index(records: list[dict]) -> dict[str, dict[str, int]]:
    pairs = {}
    for index, record in enumerate(records):
        state = record["state"]
        if state in pairs.setdefault(record["pair_id"], {}):
            raise RuntimeError(f"duplicate pair state: {record['pair_id']}")
        pairs[record["pair_id"]][state] = index
    if any(set(value) != {"destroyed", "intact"} for value in pairs.values()):
        raise RuntimeError("incomplete v7 Train pair")
    return pairs


def pair_payload(
        cache: dict, records: list[dict], pairs: dict,
        pair_id: str, device: torch.device) -> dict:
    indices = [
        pairs[pair_id]["destroyed"],
        pairs[pair_id]["intact"],
    ]
    intact_record = records[indices[1]]
    return {
        "pair_id": pair_id,
        "indices": indices,
        "prompt": ROOT / intact_record["prompt_rgb_path"],
        "target_paths": [
            ROOT / records[index]["target_rgb_path"] for index in indices],
        "targets": cache["target_latents"][indices][:, None].to(device),
        "references": cache["reference_latents"][indices][:, None].to(device),
        "states": cache["states"][indices][:, None].to(device),
        "patch_masks": cache["patch_masks"][indices][:, None].to(device),
        "latent_masks": cache["latent_masks"][indices][:, None].to(device),
        "support_masks": cache["support_masks"][indices][:, None].to(device),
        "boundary_masks": cache["boundary_masks"][indices][:, None].to(device),
        "poses": cache["pose_features"][indices][:, None].to(device),
    }


def adjacent_payload(
        cache: dict, records: list[dict], pairs: dict,
        record: dict, state: str, device: torch.device) -> dict:
    offset = int(record["sequence_offset"])
    adjacent_offset = offset + 1 if offset < 3 else offset - 1
    prefix = record["pair_id"].rsplit("tick", 1)[0]
    tick = int(record["source_tick"]) + 2 * (adjacent_offset - offset)
    pair_id = f"{prefix}tick{tick:03d}"
    index = pairs[pair_id][state]
    return {
        "target": cache["target_latents"][index:index + 1, None].to(device),
        "reference": cache["reference_latents"][index:index + 1, None].to(device),
        "state": cache["states"][index:index + 1, None].to(device),
        "patch_mask": cache["patch_masks"][index:index + 1, None].to(device),
        "latent_mask": cache["latent_masks"][index:index + 1, None].to(device),
        "support_mask": cache["support_masks"][index:index + 1, None].to(device),
        "pose": cache["pose_features"][index:index + 1, None].to(device),
    }


def apply_reference(
        clean: torch.Tensor, reference: torch.Tensor,
        latent_mask: torch.Tensor) -> torch.Tensor:
    mask = latent_mask[:, :, None].to(
        device=clean.device, dtype=clean.dtype)
    return clean + REFERENCE_STRENGTH * mask * (reference - clean)


def latent_regions(payload: dict, item: int) -> dict[str, torch.Tensor]:
    roi = payload["latent_masks"][item:item + 1]
    boundary = F.interpolate(
        payload["boundary_masks"][item:item + 1],
        size=(18, 32), mode="nearest")
    support = F.interpolate(
        payload["support_masks"][item:item + 1],
        size=(18, 32), mode="nearest")
    outside = 1.0 - support
    return {
        "roi": roi,
        "boundary": boundary,
        "outside": outside,
        "support": support,
    }


@torch.no_grad()
def rollout_snapshots_v7(
        engine: OasisEngine, payload: dict, item: int,
        seed: int) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    x = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:],
        generator=generator, device=engine.device),
        -NOISE_ABS_MAX, NOISE_ABS_MAX)
    snapshots = {}
    for index in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[index].item())
        next_timestep = int(engine.noise_range[index - 1].item())
        next_timestep = max(next_timestep, 0) if index > 1 else next_timestep
        if timestep in TIMESTEPS:
            snapshots[timestep] = x.clone()
        velocity = engine._forward_one(
            x, timestep, action, position,
            spatial_state=payload["states"][item:item + 1],
            spatial_mask=payload["patch_masks"][item:item + 1],
            spatial_reference_latent=payload[
                "references"][item:item + 1],
            spatial_pose_features=payload["poses"][item:item + 1],
            spatial_support_mask=payload[
                "support_masks"][item:item + 1])
        clean = predicted_x0(
            x, velocity, engine.alphas_cumprod, timestep)
        clean = apply_reference(
            clean, payload["references"][item:item + 1],
            payload["latent_masks"][item:item + 1])
        if index == 1:
            x = clean
        else:
            alpha = engine.alphas_cumprod[timestep]
            next_alpha = engine.alphas_cumprod[next_timestep]
            noise = ((1.0 / alpha).sqrt() * x - clean) / (
                1.0 / alpha - 1.0).sqrt()
            x = (
                next_alpha.sqrt() * clean
                + (1.0 - next_alpha).sqrt() * noise)
    if set(snapshots) != set(TIMESTEPS):
        raise RuntimeError(
            f"missing locked DDIM snapshots: {sorted(snapshots)}")
    return snapshots, x


def predict_clean(
        engine: OasisEngine, x_t: torch.Tensor, timestep: int,
        state: torch.Tensor, patch_mask: torch.Tensor,
        reference: torch.Tensor, pose: torch.Tensor,
        support_mask: torch.Tensor, latent_mask: torch.Tensor) -> torch.Tensor:
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    velocity = engine._forward_one(
        x_t, timestep, action, position,
        spatial_state=state, spatial_mask=patch_mask,
        spatial_reference_latent=reference,
        spatial_pose_features=pose,
        spatial_support_mask=support_mask)
    clean = predicted_x0(
        x_t, velocity, engine.alphas_cumprod, timestep)
    return apply_reference(clean, reference, latent_mask)


@torch.no_grad()
def decode_rgb(engine: OasisEngine, latent: torch.Tensor) -> np.ndarray:
    decoded = (
        engine.vae.decode(
            rearrange(latent, "b t c h w -> (b t) (h w) c") / SCALING)
        + 1.0) / 2.0
    return (
        decoded.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0
    ).round().astype(np.uint8)


def rgb_roi_mae(
        prediction: np.ndarray, target_path: Path,
        latent_mask: torch.Tensor) -> float:
    with Image.open(target_path) as image:
        target = np.asarray(image.convert("RGB"), dtype=np.float32)
    mask_tensor = torch.as_tensor(latent_mask)
    if mask_tensor.shape[-2:] != (18, 32):
        raise ValueError(
            f"unexpected latent ROI mask shape: {tuple(mask_tensor.shape)}")
    mask = F.interpolate(
        mask_tensor.reshape(1, 1, 18, 32), size=(360, 640),
        mode="nearest")[0, 0].cpu().numpy()
    error = np.abs(prediction.astype(np.float32) - target).mean(axis=2)
    return float((error * mask).sum() / max(mask.sum(), 1.0))


@torch.no_grad()
def engine_neutrality(
        engine: OasisEngine,
        adapter: GeometryBoundedSceneConditionedVisualCoupler,
        payload: dict) -> dict:
    engine.reset(str(payload["prompt"]))
    generator = torch.Generator(
        device=engine.device).manual_seed(SEED + 77)
    x = torch.randn(
        1, 1, *engine.latents.shape[-3:],
        generator=generator, device=engine.device)
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    baseline = engine._forward_one(
        x, 99, action, position,
        spatial_state=torch.zeros_like(payload["states"][0:1]),
        spatial_mask=torch.zeros_like(payload["patch_masks"][0:1]),
        spatial_reference_latent=torch.zeros_like(
            payload["references"][0:1]),
        spatial_pose_features=torch.zeros_like(payload["poses"][0:1]),
        spatial_support_mask=torch.zeros_like(
            payload["support_masks"][0:1]))
    adapter.gate.zero_()
    zero_gate = engine._forward_one(
        x, 99, action, position,
        spatial_state=payload["states"][0:1],
        spatial_mask=payload["patch_masks"][0:1],
        spatial_reference_latent=payload["references"][0:1],
        spatial_pose_features=payload["poses"][0:1],
        spatial_support_mask=payload["support_masks"][0:1])
    adapter.gate.fill_(INITIAL_TRAIN_GATE)
    zero_mask = engine._forward_one(
        x, 99, action, position,
        spatial_state=payload["states"][0:1],
        spatial_mask=torch.zeros_like(payload["patch_masks"][0:1]),
        spatial_reference_latent=payload["references"][0:1],
        spatial_pose_features=payload["poses"][0:1],
        spatial_support_mask=torch.zeros_like(
            payload["support_masks"][0:1]))
    latent_zero_gate = torch.equal(baseline, zero_gate)
    latent_zero_mask = torch.equal(baseline, zero_mask)
    baseline_rgb = decode_rgb(
        engine, predicted_x0(
            x, baseline, engine.alphas_cumprod, 99))
    zero_gate_rgb = decode_rgb(
        engine, predicted_x0(
            x, zero_gate, engine.alphas_cumprod, 99))
    zero_mask_rgb = decode_rgb(
        engine, predicted_x0(
            x, zero_mask, engine.alphas_cumprod, 99))
    return {
        "zero_gate_latent_bitwise": latent_zero_gate,
        "zero_mask_latent_bitwise": latent_zero_mask,
        "zero_gate_rgb_bitwise": np.array_equal(
            baseline_rgb, zero_gate_rgb),
        "zero_mask_rgb_bitwise": np.array_equal(
            baseline_rgb, zero_mask_rgb),
    }


@torch.no_grad()
def evaluate_probe(
        engine: OasisEngine, cache: dict, records: list[dict],
        pairs: dict, pair_ids: tuple[str, ...]) -> tuple[dict, list[dict]]:
    rows = []
    images = []
    for pair_offset, pair_id in enumerate(pair_ids):
        payload = pair_payload(
            cache, records, pairs, pair_id, engine.device)
        engine.reset(str(payload["prompt"]))
        for item, state in enumerate(("destroyed", "intact")):
            _, final = rollout_snapshots_v7(
                engine, payload, item,
                SEED + 50_000 + pair_offset * 10 + item)
            rgb = decode_rgb(engine, final)
            mae = rgb_roi_mae(
                rgb, payload["target_paths"][item],
                payload["latent_masks"][item])
            rows.append({
                "pair_id": pair_id,
                "state": state,
                "roi_rgb_mae": mae,
            })
            images.append({
                "pair_id": pair_id,
                "state": state,
                "prediction": rgb,
                "target_path": payload["target_paths"][item],
            })
    return {
        "mean_roi_rgb_mae": sum(
            row["roi_rgb_mae"] for row in rows) / len(rows),
        "rows": rows,
    }, images


def write_probe_contact(
        path: Path, before: list[dict], after: list[dict],
        before_label: str = "before smoke",
        after_label: str = "after smoke") -> None:
    if len(before) != len(after):
        raise RuntimeError("probe image count mismatch")
    width, tile_h = 640, 360
    canvas = Image.new(
        "RGB", (width * 3, (tile_h + 42) * len(before)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row, (before_item, after_item) in enumerate(zip(before, after)):
        if (
                before_item["pair_id"], before_item["state"]
        ) != (
                after_item["pair_id"], after_item["state"]
        ):
            raise RuntimeError("probe alignment changed")
        y = row * (tile_h + 42)
        with Image.open(before_item["target_path"]) as image:
            target = image.convert("RGB")
        canvas.paste(target, (0, y + 42))
        canvas.paste(
            Image.fromarray(before_item["prediction"]), (width, y + 42))
        canvas.paste(
            Image.fromarray(after_item["prediction"]), (2 * width, y + 42))
        label = f"{before_item['pair_id']} | {before_item['state']}"
        draw.text((10, y + 10), label, font=font, fill=(25, 32, 44))
        draw.text((460, y + 10), "Minecraft target", font=font,
                  fill=(25, 32, 44))
        draw.text((1035, y + 10), before_label, font=font,
                  fill=(25, 32, 44))
        draw.text((1680, y + 10), after_label, font=font,
                  fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 smoke output must be new or empty; one run only")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache_report = json.loads(
        (SOURCE / "report.json").read_text(encoding="utf-8"))
    if cache_report.get("status") != "PASS_V7_TRAIN_CACHE":
        raise RuntimeError("v7 Train cache gate is not PASS")
    cache = torch.load(
        SOURCE / "train_cache.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "train_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    if (len(records) != 384
            or any(row["split"] != "train" for row in records)
            or any(row["scene_id"].startswith(("v7_d", "v7_x"))
                   for row in records)):
        raise RuntimeError("v7 smoke received non-Train records")
    pairs = pair_index(records)
    if any(pair_id not in pairs for pair_id in SMOKE_PAIR_IDS):
        raise RuntimeError("locked smoke pair is absent from Train cache")
    if not torch.backends.mps.is_available():
        raise RuntimeError("v7 smoke training requires MPS")

    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact",
        sampler="ddim", oasis_ckpt="oasis500m.pt",
        vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    adapter = engine.install_spatial_state_adapter(
        None, state_dim=64, bottleneck=128,
        architecture="geometry_bounded_scene_conditioned_v7",
        token_bottleneck=64, pose_dim=6)
    if not isinstance(
            adapter, GeometryBoundedSceneConditionedVisualCoupler):
        raise RuntimeError("wrong v7 Visual Coupler installed")
    parameters = sum(value.numel() for value in adapter.parameters())
    if parameters != 237_378 or parameters >= PARAMETER_LIMIT:
        raise RuntimeError(f"v7 parameter budget drifted: {parameters}")

    first_payload = pair_payload(
        cache, records, pairs, SMOKE_PAIR_IDS[0], engine.device)
    neutrality = engine_neutrality(engine, adapter, first_payload)
    if not all(neutrality.values()):
        raise RuntimeError(f"v7 neutrality failed: {neutrality}")
    with torch.no_grad():
        adapter.gate.fill_(INITIAL_TRAIN_GATE)
    initial_module = module_sha256(adapter)

    before_probe, before_images = evaluate_probe(
        engine, cache, records, pairs, RGB_PROBE_PAIR_IDS)
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    started = time.perf_counter()

    for update, pair_id in enumerate(SMOKE_PAIR_IDS, start=1):
        payload = pair_payload(
            cache, records, pairs, pair_id, engine.device)
        engine.reset(str(payload["prompt"]))
        optimizer.zero_grad(set_to_none=True)
        component_totals = {
            key: 0.0 for key in LOSS_WEIGHTS}
        replay_count = 0
        for item, state_name in enumerate(("destroyed", "intact")):
            snapshots, _ = rollout_snapshots_v7(
                engine, payload, item,
                SEED + update * 1000 + item)
            swapped = 1 - item
            regions = latent_regions(payload, item)
            record = records[payload["indices"][item]]
            adjacent = adjacent_payload(
                cache, records, pairs, record,
                state_name, engine.device)
            for timestep in TIMESTEPS:
                x_t = snapshots[timestep]
                correct = predict_clean(
                    engine, x_t, timestep,
                    payload["states"][item:item + 1],
                    payload["patch_masks"][item:item + 1],
                    payload["references"][item:item + 1],
                    payload["poses"][item:item + 1],
                    payload["support_masks"][item:item + 1],
                    payload["latent_masks"][item:item + 1])
                wrong = predict_clean(
                    engine, x_t, timestep,
                    payload["states"][swapped:swapped + 1],
                    payload["patch_masks"][item:item + 1],
                    payload["references"][swapped:swapped + 1],
                    payload["poses"][swapped:swapped + 1],
                    payload["support_masks"][item:item + 1],
                    payload["latent_masks"][item:item + 1])
                error = (
                    correct - payload["targets"][item:item + 1]).square()
                wrong_error = (
                    wrong - payload["targets"][item:item + 1]).square()
                roi = region_losses(error, regions["roi"]).mean()
                boundary = region_losses(
                    error, regions["boundary"]).mean()
                outside = region_losses(
                    error, regions["outside"]).mean()
                wrong_roi = region_losses(
                    wrong_error, regions["roi"]).mean()
                state_rank = F.softplus(roi - wrong_roi)
                temporal = torch.zeros(
                    (), device=engine.device)
                if timestep == 99:
                    adjacent_clean = predict_clean(
                        engine, x_t, timestep,
                        adjacent["state"], adjacent["patch_mask"],
                        adjacent["reference"], adjacent["pose"],
                        adjacent["support_mask"], adjacent["latent_mask"])
                    target_delta = (
                        payload["targets"][item:item + 1]
                        - adjacent["target"])
                    temporal_error = (
                        (correct - adjacent_clean) - target_delta).square()
                    temporal_mask = torch.maximum(
                        regions["roi"], adjacent["latent_mask"])
                    temporal = region_losses(
                        temporal_error, temporal_mask).mean()
                loss = (
                    LOSS_WEIGHTS["roi"] * roi
                    + LOSS_WEIGHTS["boundary"] * boundary
                    + LOSS_WEIGHTS["outside"] * outside
                    + LOSS_WEIGHTS["state_rank"] * state_rank
                    + LOSS_WEIGHTS["temporal"] * temporal)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite v7 loss: update={update}, t={timestep}")
                (loss / (2 * len(TIMESTEPS))).backward()
                replay_count += 1
                for key, value in (
                        ("roi", roi), ("boundary", boundary),
                        ("outside", outside), ("state_rank", state_rank),
                        ("temporal", temporal)):
                    component_totals[key] += float(value.detach().cpu())
        gradient_norm, gradient_max, gradient_scale = (
            safe_grad_norm_and_clip(adapter))
        if (not math.isfinite(gradient_norm) or gradient_norm <= 0.0
                or any(parameter.grad is not None
                       for parameter in engine.model.parameters())
                or any(parameter.grad is not None
                       for parameter in engine.vae.parameters())):
            raise RuntimeError("v7 gradient ownership/finiteness failed")
        optimizer.step()
        row = {
            "update": update,
            "pair_id": pair_id,
            "mean_components": {
                key: value / replay_count
                for key, value in component_totals.items()},
            "gradient_norm_before_clip": gradient_norm,
            "gradient_max_abs_before_clip": gradient_max,
            "gradient_clip_scale": gradient_scale,
            "gate": float(adapter.gate.detach().cpu()),
        }
        curve.append(row)
        print(json.dumps(row), flush=True)

    elapsed = time.perf_counter() - started
    adapter.eval()
    after_probe, after_images = evaluate_probe(
        engine, cache, records, pairs, RGB_PROBE_PAIR_IDS)
    contact_path = OUTPUT / "train_only_rgb_ab.png"
    write_probe_contact(
        contact_path, before_images, after_images)
    checkpoint_path = OUTPUT / "visual_coupler_v7_smoke.pt"
    save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
        checkpoint_path, adapter,
        extra={
            "status": "PASS_V7_SMOKE",
            "purpose": "eight-update Train-only plumbing smoke",
            "protocol_id": PROTOCOL_ID,
            "not_for_checkpoint_selection": True,
        })
    restored = GeometryBoundedSceneConditionedVisualCoupler(
        state_dim=adapter.state_dim,
        hidden_size=adapter.hidden_size,
        state_bottleneck=adapter.state_bottleneck,
        token_bottleneck=adapter.token_bottleneck,
        pose_dim=adapter.pose_dim,
        state_feature_indices=adapter.state_feature_indices,
        context_kernel_size=adapter.context_kernel_size)
    load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
        checkpoint_path, restored)
    checkpoint_roundtrip_strict = all(
        torch.equal(value.detach().cpu(), restored.state_dict()[name])
        for name, value in adapter.state_dict().items())
    final_module = module_sha256(adapter)
    trainable_changed = final_module != initial_module
    checks = {
        **neutrality,
        "train_cache_only": True,
        "dev_test_paths_not_indexed": not any(
            row["split"] != "train"
            or row["scene_id"].startswith(("v7_d", "v7_x"))
            for row in records),
        "parameter_budget_below_one_million": parameters < PARAMETER_LIMIT,
        "all_updates_completed": len(curve) == UPDATES,
        "all_losses_finite": all(
            math.isfinite(value)
            for row in curve
            for value in row["mean_components"].values()),
        "all_gradients_positive_finite": all(
            math.isfinite(row["gradient_norm_before_clip"])
            and row["gradient_norm_before_clip"] > 0
            for row in curve),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_weights_changed": trainable_changed,
        "checkpoint_roundtrip_strict": checkpoint_roundtrip_strict,
    }
    status = "PASS_V7_SMOKE" if all(checks.values()) else "FAIL_V7_SMOKE"
    report = {
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "scope": (
            "six Train scenes; eight-update shape/gradient/runtime smoke only"),
        "configuration": {
            "seed": SEED,
            "updates": UPDATES,
            "timesteps": list(TIMESTEPS),
            "learning_rate": LEARNING_RATE,
            "reference_strength_all_ddim_steps": REFERENCE_STRENGTH,
            "initial_train_gate": INITIAL_TRAIN_GATE,
            "loss_weights": LOSS_WEIGHTS,
            "smoke_pair_ids": list(SMOKE_PAIR_IDS),
            "rgb_probe_pair_ids": list(RGB_PROBE_PAIR_IDS),
        },
        "parameters": {
            "visual_coupler_v7": parameters,
            "limit": PARAMETER_LIMIT,
        },
        "checks": checks,
        "curve": curve,
        "train_only_rgb_diagnostic": {
            "before": before_probe,
            "after": after_probe,
            "relative_change": (
                after_probe["mean_roi_rgb_mae"]
                / before_probe["mean_roi_rgb_mae"] - 1.0),
            "selection_role": "none; diagnostic only",
            "contact_sheet": str(contact_path.relative_to(ROOT)),
        },
        "elapsed_seconds_training_only": elapsed,
        "artifacts": {
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": sha256(checkpoint_path),
            "contact_sheet": str(contact_path.relative_to(ROOT)),
            "cache_report": str((SOURCE / "report.json").relative_to(ROOT)),
            "method_contract": (
                "research/VISUAL_COUPLER_V7_METHOD_CONTRACT_2026-07-28.md"),
        },
        "claim_boundary": (
            "PASS means the v7 Train-only pipeline is runnable with correct "
            "freezing, neutrality and gradients; it is not evidence of visual "
            "improvement or cross-scene transfer"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if status != "PASS_V7_SMOKE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
