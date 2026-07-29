"""Select one fixed v7 checkpoint on held-out, teacher-forced Dev scenes."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont

from oasis_engine import NOISE_ABS_MAX, SCALING, OasisEngine
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
    load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
)
from train_spatial_adapter_onpolicy_ddim import predicted_x0


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/visual_coupler_v7_dev_cache"
CANDIDATE_REPORT = (
    ROOT / "outputs/visual_coupler_v7_main_train/report.json")
OUTPUT = ROOT / "outputs/visual_coupler_v7_dev_selection"
EVAL_SEED = 2026072505
DEV_SCENES = ("v7_d00", "v7_d01", "v7_d02")
UPDATES = (96, 192, 288, 384)
BOUNDARY_RADIUS_PX = 40
SAMPLE_TICKS = (274, 318)
PROTOCOL_ID = "state_spine_visual_coupler_multiscene_v7_20260725"
REFERENCE_STRENGTH = 0.85
PARAMETER_LIMIT = 1_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_index(records: list[dict]) -> dict[str, dict[str, int]]:
    pairs: dict[str, dict[str, int]] = {}
    for index, record in enumerate(records):
        state = record["state"]
        if state in pairs.setdefault(record["pair_id"], {}):
            raise RuntimeError(f"duplicate Dev pair state: {record['pair_id']}")
        pairs[record["pair_id"]][state] = index
    if any(set(value) != {"destroyed", "intact"} for value in pairs.values()):
        raise RuntimeError("incomplete v7 Dev pair")
    return pairs


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def module_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def single_payload(
        cache: dict, records: list[dict], index: int,
        device: torch.device) -> dict:
    return {
        "prompt": ROOT / records[index]["prompt_rgb_path"],
        "states": cache["states"][index:index + 1, None].to(device),
        "patch_masks": cache[
            "patch_masks"][index:index + 1, None].to(device),
        "latent_masks": cache[
            "latent_masks"][index:index + 1, None].to(device),
        "support_masks": cache[
            "support_masks"][index:index + 1, None].to(device),
        "poses": cache[
            "pose_features"][index:index + 1, None].to(device),
        "references": cache[
            "reference_latents"][index:index + 1, None].to(device),
    }


@torch.no_grad()
def rollout(
        engine: OasisEngine, payload: dict, seed: int, *,
        reference_strength: float,
        coupler_reference: bool) -> torch.Tensor:
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    latent = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:],
        generator=generator, device=engine.device),
        -NOISE_ABS_MAX, NOISE_ABS_MAX)
    reference = (
        payload["references"]
        if coupler_reference else torch.zeros_like(payload["references"]))
    for step in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[step].item())
        next_timestep = int(engine.noise_range[step - 1].item())
        next_timestep = max(next_timestep, 0) if step > 1 else next_timestep
        velocity = engine._forward_one(
            latent, timestep, action, position,
            spatial_state=payload["states"],
            spatial_mask=payload["patch_masks"],
            spatial_reference_latent=reference,
            spatial_pose_features=payload["poses"],
            spatial_support_mask=payload["support_masks"])
        clean = predicted_x0(
            latent, velocity, engine.alphas_cumprod, timestep)
        if reference_strength:
            mask = payload["latent_masks"][:, :, None].to(
                device=clean.device, dtype=clean.dtype)
            clean = clean + reference_strength * mask * (
                payload["references"] - clean)
        if step == 1:
            latent = clean
        else:
            alpha = engine.alphas_cumprod[timestep]
            next_alpha = engine.alphas_cumprod[next_timestep]
            noise = ((1.0 / alpha).sqrt() * latent - clean) / (
                1.0 / alpha - 1.0).sqrt()
            latent = (
                next_alpha.sqrt() * clean
                + (1.0 - next_alpha).sqrt() * noise)
    return latent


@torch.no_grad()
def decode_rgb(engine: OasisEngine, latent: torch.Tensor) -> np.ndarray:
    decoded = (
        engine.vae.decode(
            rearrange(latent, "b t c h w -> (b t) (h w) c") / SCALING)
        + 1.0) / 2.0
    return (
        decoded.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0
    ).round().astype(np.uint8)


@torch.no_grad()
def engine_neutrality(
        engine: OasisEngine,
        adapter: GeometryBoundedSceneConditionedVisualCoupler,
        payload: dict) -> dict[str, bool]:
    engine.reset(str(payload["prompt"]))
    generator = torch.Generator(
        device=engine.device).manual_seed(EVAL_SEED + 77)
    latent = torch.randn(
        1, 1, *engine.latents.shape[-3:],
        generator=generator, device=engine.device)
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    baseline = engine._forward_one(
        latent, 99, action, position,
        spatial_state=torch.zeros_like(payload["states"]),
        spatial_mask=torch.zeros_like(payload["patch_masks"]),
        spatial_reference_latent=torch.zeros_like(payload["references"]),
        spatial_pose_features=torch.zeros_like(payload["poses"]),
        spatial_support_mask=torch.zeros_like(payload["support_masks"]))
    saved_gate = adapter.gate.detach().clone()
    adapter.gate.zero_()
    zero_gate = engine._forward_one(
        latent, 99, action, position,
        spatial_state=payload["states"],
        spatial_mask=payload["patch_masks"],
        spatial_reference_latent=payload["references"],
        spatial_pose_features=payload["poses"],
        spatial_support_mask=payload["support_masks"])
    adapter.gate.copy_(saved_gate)
    zero_mask = engine._forward_one(
        latent, 99, action, position,
        spatial_state=payload["states"],
        spatial_mask=torch.zeros_like(payload["patch_masks"]),
        spatial_reference_latent=payload["references"],
        spatial_pose_features=payload["poses"],
        spatial_support_mask=torch.zeros_like(payload["support_masks"]))
    adapter.gate.copy_(saved_gate)
    baseline_rgb = decode_rgb(
        engine, predicted_x0(
            latent, baseline, engine.alphas_cumprod, 99))
    zero_gate_rgb = decode_rgb(
        engine, predicted_x0(
            latent, zero_gate, engine.alphas_cumprod, 99))
    zero_mask_rgb = decode_rgb(
        engine, predicted_x0(
            latent, zero_mask, engine.alphas_cumprod, 99))
    return {
        "zero_gate_latent_bitwise": torch.equal(baseline, zero_gate),
        "zero_mask_latent_bitwise": torch.equal(baseline, zero_mask),
        "zero_gate_rgb_bitwise": np.array_equal(
            baseline_rgb, zero_gate_rgb),
        "zero_mask_rgb_bitwise": np.array_equal(
            baseline_rgb, zero_mask_rgb),
    }


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB"), dtype=np.uint8).copy()


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8) > 0


def region_mae(
        prediction: np.ndarray, target: np.ndarray,
        mask: np.ndarray) -> float:
    error = np.abs(
        prediction.astype(np.float32) - target.astype(np.float32)).mean(axis=2)
    return float((error * mask).sum() / max(mask.sum(), 1))


def binary_dilate_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """O(HW) square dilation using two cumulative-sum window passes."""
    window = 2 * radius + 1
    horizontal_input = np.pad(
        mask.astype(np.int32), ((0, 0), (radius, radius)))
    horizontal_sum = np.pad(
        np.cumsum(horizontal_input, axis=1, dtype=np.int32),
        ((0, 0), (1, 0)))
    horizontal = (
        horizontal_sum[:, window:] - horizontal_sum[:, :-window]) > 0
    vertical_input = np.pad(
        horizontal.astype(np.int32), ((radius, radius), (0, 0)))
    vertical_sum = np.pad(
        np.cumsum(vertical_input, axis=0, dtype=np.int32),
        ((1, 0), (0, 0)))
    return (
        vertical_sum[window:] - vertical_sum[:-window]) > 0


def scoring_regions(
        record: dict, support_mask: torch.Tensor
) -> dict[str, np.ndarray]:
    changed = load_mask(ROOT / record["scoring_mask_path"])
    if not changed.any():
        raise RuntimeError(f"empty scoring mask: {record['pair_id']}")
    # The dominant component is one projected cube face. Fill its texture
    # holes scanline-wise without importing OpenCV into the OASIS process.
    roi = changed.copy()
    for y in np.flatnonzero(changed.any(axis=1)):
        xs = np.flatnonzero(changed[y])
        roi[y, xs[0]:xs[-1] + 1] = True
    dilated = binary_dilate_square(roi, BOUNDARY_RADIUS_PX)
    boundary = dilated & ~roi
    support = torch.nn.functional.interpolate(
        support_mask.reshape(1, 1, 9, 16),
        size=(360, 640), mode="nearest"
    )[0, 0].cpu().numpy() > 0
    return {
        "roi": roi,
        "boundary": boundary,
        "outside": ~support,
    }


def temporal_metrics(
        predictions: dict[int, np.ndarray],
        records: list[dict],
        regions_by_index: list[dict[str, np.ndarray]],
) -> dict[str, dict]:
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record["sequence_kind"] == "dynamic_return":
            grouped[(
                record["scene_id"],
                record["direction"],
                record["state"],
            )].append(index)
    result = {}
    for key, indices in sorted(grouped.items()):
        indices.sort(key=lambda value: records[value]["source_tick"])
        values = []
        for left, right in zip(indices, indices[1:]):
            left_record = records[left]
            right_record = records[right]
            left_target = load_rgb(ROOT / left_record["target_rgb_path"])
            right_target = load_rgb(ROOT / right_record["target_rgb_path"])
            union = (
                regions_by_index[left]["roi"]
                | regions_by_index[right]["roi"])
            predicted_delta = (
                predictions[right].astype(np.float32)
                - predictions[left].astype(np.float32))
            target_delta = (
                right_target.astype(np.float32)
                - left_target.astype(np.float32))
            error = np.abs(predicted_delta - target_delta).mean(axis=2)
            values.append(float(
                (error * union).sum() / max(union.sum(), 1)))
        result["/".join(key)] = {
            "adjacent_pairs": len(values),
            "delta_mae": float(np.mean(values)),
        }
    return result


def evaluate_condition(
        engine: OasisEngine,
        adapter: GeometryBoundedSceneConditionedVisualCoupler,
        cache: dict,
        records: list[dict],
        pairs: dict[str, dict[str, int]],
        regions_by_index: list[dict[str, np.ndarray]],
        condition: str,
        *,
        checkpoint: Path | None,
        reference_strength: float,
        coupler_reference: bool,
) -> tuple[dict, dict[tuple, np.ndarray]]:
    if checkpoint is None:
        with torch.no_grad():
            adapter.gate.zero_()
        checkpoint_metadata = None
    else:
        payload = (
            load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
                checkpoint, adapter))
        expected_update = int(condition.rsplit("u", 1)[-1])
        if (
                payload["extra"].get("update") != expected_update
                or payload["extra"].get("status")
                != "UNSELECTED_V7_MAIN_CANDIDATE"):
            raise RuntimeError(f"candidate metadata mismatch: {checkpoint}")
        checkpoint_metadata = {
            "path": str(checkpoint.relative_to(ROOT)),
            "sha256": sha256(checkpoint),
            "module_sha256": module_sha256(adapter),
            "update": expected_update,
            "gate": float(adapter.gate.detach().cpu()),
        }
    adapter.eval()

    rows = []
    predictions: dict[int, np.ndarray] = {}
    samples: dict[tuple, np.ndarray] = {}
    pair_ids = sorted(pairs)
    started = time.perf_counter()
    for pair_offset, pair_id in enumerate(pair_ids):
        indices = {
            state: pairs[pair_id][state]
            for state in ("destroyed", "intact")
        }
        prompt = ROOT / records[indices["intact"]]["prompt_rgb_path"]
        engine.reset(str(prompt))
        for state_offset, state in enumerate(("destroyed", "intact")):
            index = indices[state]
            record = records[index]
            payload = single_payload(
                cache, records, index, engine.device)
            latent = rollout(
                engine, payload,
                EVAL_SEED + pair_offset * 10 + state_offset,
                reference_strength=reference_strength,
                coupler_reference=coupler_reference)
            prediction = decode_rgb(engine, latent)
            predictions[index] = prediction
            target = load_rgb(ROOT / record["target_rgb_path"])
            swapped = load_rgb(ROOT / record["swapped_target_rgb_path"])
            regions = regions_by_index[index]
            correct_roi = region_mae(
                prediction, target, regions["roi"])
            swapped_roi = region_mae(
                prediction, swapped, regions["roi"])
            row = {
                "condition": condition,
                "sample_index": index,
                "pair_id": pair_id,
                "scene_id": record["scene_id"],
                "direction": record["direction"],
                "tick": record["source_tick"],
                "sequence_kind": record["sequence_kind"],
                "state": state,
                "roi_mae": correct_roi,
                "boundary_mae": region_mae(
                    prediction, target, regions["boundary"]),
                "outside_mae": region_mae(
                    prediction, target, regions["outside"]),
                "swapped_roi_mae": swapped_roi,
                "correct_state": correct_roi < swapped_roi,
                "resurrection": (
                    state == "destroyed" and correct_roi >= swapped_roi),
            }
            if not all(
                    math.isfinite(row[key])
                    for key in (
                        "roi_mae", "boundary_mae",
                        "outside_mae", "swapped_roi_mae")):
                raise RuntimeError(f"non-finite Dev metric: {row}")
            rows.append(row)
            sample_key = (
                record["scene_id"], record["direction"],
                record["source_tick"], state)
            if (
                    record["direction"] == "right"
                    and record["source_tick"] in SAMPLE_TICKS):
                samples[sample_key] = prediction
        if (pair_offset + 1) % 12 == 0:
            print(json.dumps({
                "condition": condition,
                "pairs_completed": pair_offset + 1,
                "pairs_total": len(pair_ids),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    temporal = temporal_metrics(
        predictions, records, regions_by_index)
    report = {
        "condition": condition,
        "checkpoint": checkpoint_metadata,
        "reference_strength": reference_strength,
        "coupler_reference": coupler_reference,
        "rows": rows,
        "temporal": temporal,
        "elapsed_seconds": time.perf_counter() - started,
    }
    condition_root = OUTPUT / "conditions"
    condition_root.mkdir(parents=True, exist_ok=True)
    (condition_root / f"{condition}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return report, samples


def mean(values: list[float]) -> float:
    return float(np.mean(values))


def aggregate_condition(report: dict) -> dict:
    rows = report["rows"]
    episodes = {}
    for key in sorted({
            (row["scene_id"], row["direction"], row["state"])
            for row in rows}):
        selected = [
            row for row in rows
            if (row["scene_id"], row["direction"], row["state"]) == key
        ]
        episodes["/".join(key)] = {
            "roi_mae": mean([row["roi_mae"] for row in selected]),
            "boundary_mae": mean([
                row["boundary_mae"] for row in selected]),
            "outside_mae": mean([
                row["outside_mae"] for row in selected]),
            "correct_state_rate": mean([
                float(row["correct_state"]) for row in selected]),
            "resurrection_rate": mean([
                float(row["resurrection"]) for row in selected]),
        }
    scenes = {}
    for scene_id in DEV_SCENES:
        scenes[scene_id] = {}
        for state in ("destroyed", "intact"):
            selected = [
                value for key, value in episodes.items()
                if key.startswith(scene_id + "/") and key.endswith("/" + state)
            ]
            scenes[scene_id][state] = {
                metric: mean([row[metric] for row in selected])
                for metric in (
                    "roi_mae", "boundary_mae", "outside_mae",
                    "correct_state_rate", "resurrection_rate")
            }
    macro = {}
    for state in ("destroyed", "intact"):
        macro[state] = {
            metric: mean([
                scenes[scene_id][state][metric]
                for scene_id in DEV_SCENES])
            for metric in (
                "roi_mae", "boundary_mae", "outside_mae",
                "correct_state_rate", "resurrection_rate")
        }
    temporal_values = [
        row["delta_mae"] for row in report["temporal"].values()]
    return {
        "episodes": episodes,
        "scenes": scenes,
        "macro": macro,
        "dynamic_temporal_delta_mae": mean(temporal_values),
    }


def relative_improvement(baseline: float, candidate: float) -> float:
    return 100.0 * (baseline - candidate) / max(baseline, 1.0e-12)


def candidate_gate(
        sparse: dict, complete: dict,
        neutrality: dict, parameters: int) -> dict:
    scene_effects = {}
    for scene_id in DEV_SCENES:
        baseline = sparse["scenes"][scene_id]["destroyed"]
        candidate = complete["scenes"][scene_id]["destroyed"]
        scene_effects[scene_id] = {
            "roi_relative_improvement_pct": relative_improvement(
                baseline["roi_mae"], candidate["roi_mae"]),
            "boundary_relative_improvement_pct": relative_improvement(
                baseline["boundary_mae"], candidate["boundary_mae"]),
            "outside_worsening": (
                candidate["outside_mae"] - baseline["outside_mae"]),
            "correct_state_rate": candidate["correct_state_rate"],
            "resurrection_rate": candidate["resurrection_rate"],
        }
    baseline_macro = sparse["macro"]["destroyed"]
    candidate_macro = complete["macro"]["destroyed"]
    macro = {
        "roi_relative_improvement_pct": relative_improvement(
            baseline_macro["roi_mae"], candidate_macro["roi_mae"]),
        "boundary_relative_improvement_pct": relative_improvement(
            baseline_macro["boundary_mae"],
            candidate_macro["boundary_mae"]),
        "outside_worsening": (
            candidate_macro["outside_mae"]
            - baseline_macro["outside_mae"]),
        "dynamic_temporal_relative_improvement_pct": relative_improvement(
            sparse["dynamic_temporal_delta_mae"],
            complete["dynamic_temporal_delta_mae"]),
    }
    checks = {
        "macro_destroyed_roi_improvement_at_least_10pct": (
            macro["roi_relative_improvement_pct"] >= 10.0),
        "macro_destroyed_boundary_improvement_at_least_10pct": (
            macro["boundary_relative_improvement_pct"] >= 10.0),
        "at_least_two_scenes_improve_roi_and_boundary": sum(
            row["roi_relative_improvement_pct"] > 0.0
            and row["boundary_relative_improvement_pct"] > 0.0
            for row in scene_effects.values()) >= 2,
        "no_scene_destroyed_roi_worsening_above_5pct": all(
            row["roi_relative_improvement_pct"] >= -5.0
            for row in scene_effects.values()),
        "every_scene_destroyed_correct_state_rate_at_least_90pct": all(
            row["correct_state_rate"] >= 0.90
            for row in scene_effects.values()),
        "every_scene_destroyed_resurrection_rate_at_most_10pct": all(
            row["resurrection_rate"] <= 0.10
            for row in scene_effects.values()),
        "macro_outside_worsening_at_most_2": (
            macro["outside_worsening"] <= 2.0),
        "no_scene_outside_worsening_above_5": all(
            row["outside_worsening"] <= 5.0
            for row in scene_effects.values()),
        "zero_gate_and_zero_mask_neutrality": all(neutrality.values()),
        "parameters_below_one_million": parameters < PARAMETER_LIMIT,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "macro_effects": macro,
        "scene_effects": scene_effects,
    }


def write_overview(
        path: Path,
        records: list[dict],
        sparse_samples: dict[tuple, np.ndarray],
        candidate_samples: dict[str, dict[tuple, np.ndarray]],
) -> None:
    conditions = ["sparse_memory_only", *sorted(candidate_samples)]
    width, height, header = 640, 360, 44
    keys = [
        (scene_id, "right", 274, "destroyed")
        for scene_id in DEV_SCENES
    ]
    canvas = Image.new(
        "RGB",
        (width * (2 + len(conditions)), (height + header) * len(keys)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    record_by_key = {
        (
            row["scene_id"], row["direction"],
            row["source_tick"], row["state"],
        ): row for row in records
    }
    labels = ["intact prompt", "destroyed GT", *conditions]
    for row_index, key in enumerate(keys):
        y = row_index * (height + header)
        record = record_by_key[key]
        prompt = load_rgb(ROOT / record["prompt_rgb_path"])
        target = load_rgb(ROOT / record["target_rgb_path"])
        images = [
            prompt, target, sparse_samples[key],
            *[candidate_samples[name][key]
              for name in sorted(candidate_samples)],
        ]
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{key[0]} | {label}", font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 Dev selection output must be new or empty; do not overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_report = json.loads(
        (SOURCE / "report.json").read_text(encoding="utf-8"))
    if (
            source_report.get("status") != "PASS_V7_DEV_CACHE"
            or source_report["input_scoring_separation"][
                "scoring_mask_used_as_model_input"]):
        raise RuntimeError("v7 Dev cache independence gate failed")
    cache = torch.load(
        SOURCE / "dev_cache.pt", map_location="cpu", weights_only=True)
    records = load_jsonl(SOURCE / "dev_manifest.jsonl")
    if (
            len(records) != 240
            or any(row["split"] != "dev" for row in records)
            or {row["scene_id"] for row in records} != set(DEV_SCENES)
            or any(row["scene_id"].startswith("v7_x") for row in records)):
        raise RuntimeError("Dev manifest split boundary failed")
    pairs = pair_index(records)
    if len(pairs) != 120:
        raise RuntimeError("Dev evaluator expected 120 paired views")
    regions_by_index = [
        scoring_regions(record, cache["support_masks"][index])
        for index, record in enumerate(records)
    ]

    candidate_report = json.loads(
        CANDIDATE_REPORT.read_text(encoding="utf-8"))
    candidates = {
        int(row["update"]): ROOT / row["path"]
        for row in candidate_report["candidates"]
    }
    expected_hashes = {
        int(row["update"]): row["sha256"]
        for row in candidate_report["candidates"]
    }
    if set(candidates) != set(UPDATES) or any(
            sha256(candidates[update]) != expected_hashes[update]
            for update in UPDATES):
        raise RuntimeError("locked candidate set changed")
    if not torch.backends.mps.is_available():
        raise RuntimeError("v7 Dev selection requires MPS")

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact",
        sampler="ddim", oasis_ckpt="oasis500m.pt",
        vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False).eval()
    engine.vae.requires_grad_(False).eval()
    adapter = engine.install_spatial_state_adapter(
        None, state_dim=64, bottleneck=128,
        architecture="geometry_bounded_scene_conditioned_v7",
        token_bottleneck=64, pose_dim=6)
    if not isinstance(
            adapter, GeometryBoundedSceneConditionedVisualCoupler):
        raise RuntimeError("wrong v7 module installed for Dev")
    parameters = sum(value.numel() for value in adapter.parameters())
    if parameters != 237_378 or parameters >= PARAMETER_LIMIT:
        raise RuntimeError(f"v7 parameter budget changed: {parameters}")

    first = single_payload(cache, records, 0, engine.device)
    candidate_neutrality = {}
    reports = {}
    aggregates = {}
    samples = {}

    sparse_report, sparse_samples = evaluate_condition(
        engine, adapter, cache, records, pairs, regions_by_index,
        "sparse_memory_only",
        checkpoint=None,
        reference_strength=REFERENCE_STRENGTH,
        coupler_reference=True)
    reports["sparse_memory_only"] = sparse_report
    aggregates["sparse_memory_only"] = aggregate_condition(sparse_report)
    samples["sparse_memory_only"] = sparse_samples

    gates = {}
    for update in UPDATES:
        condition = f"complete_u{update:03d}"
        checkpoint = candidates[update]
        loaded = (
            load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
                checkpoint, adapter))
        saved_gate = adapter.gate.detach().clone()
        neutrality = engine_neutrality(engine, adapter, first)
        with torch.no_grad():
            adapter.gate.copy_(saved_gate)
        if loaded["extra"]["update"] != update:
            raise RuntimeError("candidate update metadata changed")
        candidate_neutrality[condition] = neutrality
        report, condition_samples = evaluate_condition(
            engine, adapter, cache, records, pairs, regions_by_index,
            condition,
            checkpoint=checkpoint,
            reference_strength=REFERENCE_STRENGTH,
            coupler_reference=True)
        reports[condition] = report
        aggregates[condition] = aggregate_condition(report)
        samples[condition] = condition_samples
        gates[condition] = candidate_gate(
            aggregates["sparse_memory_only"],
            aggregates[condition],
            neutrality, parameters)
        print(json.dumps({
            "condition": condition,
            "pass": gates[condition]["pass"],
            "macro_effects": gates[condition]["macro_effects"],
        }), flush=True)

    passing = [
        condition for condition, gate in gates.items() if gate["pass"]]
    selected = None
    if passing:
        selected = sorted(
            passing,
            key=lambda condition: (
                -gates[condition]["macro_effects"][
                    "roi_relative_improvement_pct"],
                -gates[condition]["macro_effects"][
                    "boundary_relative_improvement_pct"],
                int(condition.rsplit("u", 1)[-1]),
            ))[0]

    attribution = {}
    if selected is not None:
        selected_update = int(selected.rsplit("u", 1)[-1])
        selected_checkpoint = candidates[selected_update]
        load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
            selected_checkpoint, adapter)
        state_report, _ = evaluate_condition(
            engine, adapter, cache, records, pairs, regions_by_index,
            "state_spine_only",
            checkpoint=None, reference_strength=0.0,
            coupler_reference=False)
        load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
            selected_checkpoint, adapter)
        coupler_report, _ = evaluate_condition(
            engine, adapter, cache, records, pairs, regions_by_index,
            f"coupler_only_u{selected_update:03d}",
            checkpoint=selected_checkpoint, reference_strength=0.0,
            coupler_reference=False)
        attribution = {
            "state_spine_only": aggregate_condition(state_report),
            "sparse_memory_only": aggregates["sparse_memory_only"],
            f"coupler_only_u{selected_update:03d}": aggregate_condition(
                coupler_report),
            selected: aggregates[selected],
        }

    overview_path = OUTPUT / "dev_destroyed_dynamic_overview.png"
    write_overview(
        overview_path, records, sparse_samples,
        {condition: samples[condition] for condition in sorted(gates)})

    status = "PASS_V7_DEV" if selected is not None else "NO_GO_V7_DEV"
    final = {
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "scope": (
            "three held-out Dev scenes; teacher-forced local compliance; "
            "no optimizer update and no Test access"),
        "evaluation_seed": EVAL_SEED,
        "ddim_steps": 10,
        "parameters": parameters,
        "candidate_updates": list(UPDATES),
        "selected_condition": selected,
        "selected_checkpoint": (
            reports[selected]["checkpoint"] if selected else None),
        "selection_rule": (
            "all preregistered gates; largest macro destroyed ROI gain; "
            "then boundary gain; then earlier update"),
        "input_scoring_separation": source_report[
            "input_scoring_separation"],
        "source_projection_iou": source_report["projection_audit"],
        "aggregates": aggregates,
        "candidate_neutrality": candidate_neutrality,
        "gates": gates,
        "attribution": attribution,
        "artifacts": {
            "condition_reports": "conditions/",
            "overview": str(overview_path.relative_to(ROOT)),
            "dev_cache_report": str(
                (SOURCE / "report.json").relative_to(ROOT)),
            "selection_contract": (
                "research/"
                "VISUAL_COUPLER_V7_DEV_SELECTION_CONTRACT_2026-07-28.md"),
        },
        "claim_boundary": (
            "Dev checkpoint selection only; not sealed-Test transfer, causal "
            "rollout, general 3D memory or unconstrained Minecraft"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": status,
        "selected_condition": selected,
        "passing_candidates": passing,
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
