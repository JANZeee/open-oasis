"""Run the locked v8 Stage-5A diagnosis and Train-only latent oracle."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from oasis_engine import NOISE_ABS_MAX, SCALING, OasisEngine
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
)
from train_spatial_adapter_onpolicy_ddim import predicted_x0


ROOT = Path(__file__).resolve().parent
TRAIN_SOURCE = ROOT / "outputs/visual_coupler_v7_train_cache"
DEV_SOURCE = ROOT / "outputs/visual_coupler_v7_dev_cache"
DEV_RESULT = ROOT / "outputs/visual_coupler_v7_dev_selection"
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5a_feasibility"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5A_DEOCCLUSION_FEASIBILITY_2026-07-29.md"
)
TRAIN_SCENES = tuple(f"v7_t0{index}" for index in range(6))
DEV_SCENES = tuple(f"v7_d0{index}" for index in range(3))
SAMPLE_TICKS = (288, 318)
SAMPLE_DIRECTIONS = ("right", "left")
DYNAMIC_TICKS = {268, 270, 272, 274}
REFERENCE_STRENGTH = 0.85
ORACLE_SEED = 2026072901
BOUNDARY_RADIUS_PX = 40


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return float(np.mean(values))


def relative_improvement(baseline: float, candidate: float) -> float:
    return 100.0 * (baseline - candidate) / max(baseline, 1.0e-12)


def average_ranks(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def correlation(left: list[float], right: list[float]) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("correlation inputs must have equal nontrivial length")
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def dev_failure_decomposition() -> dict:
    final = read_json(DEV_RESULT / "report.json")
    if final.get("status") != "NO_GO_V7_DEV":
        raise RuntimeError("Stage 5A expects the locked NO_GO_V7_DEV parent")
    sparse = read_json(
        DEV_RESULT / "conditions/sparse_memory_only.json")["rows"]
    u384 = read_json(DEV_RESULT / "conditions/complete_u384.json")["rows"]
    projection = read_json(DEV_SOURCE / "report.json")["projection_audit"]
    if {row["scene_id"] for row in sparse + u384} != set(DEV_SCENES):
        raise RuntimeError("unexpected scene in Dev failure decomposition")
    key = lambda row: (
        row["scene_id"], row["direction"],
        int(row["tick"]), row["state"],
    )
    sparse_by_key = {key(row): row for row in sparse}
    u384_by_key = {key(row): row for row in u384}
    iou_by_key = {
        (row["scene_id"], row["direction"], int(row["tick"])):
        float(row["state_spine_to_scoring_iou"])
        for row in projection["rows"]
    }
    if set(sparse_by_key) != set(u384_by_key):
        raise RuntimeError("Dev condition rows are not paired")

    rows = []
    for item_key in sorted(sparse_by_key):
        if item_key[-1] != "destroyed":
            continue
        baseline = sparse_by_key[item_key]
        candidate = u384_by_key[item_key]
        iou = iou_by_key[item_key[:3]]
        row = {
            "scene_id": item_key[0],
            "direction": item_key[1],
            "tick": item_key[2],
            "sequence_kind": (
                "dynamic" if item_key[2] in DYNAMIC_TICKS else "stable"),
            "projection_iou": iou,
            "sparse_roi_mae": float(baseline["roi_mae"]),
            "u384_roi_mae": float(candidate["roi_mae"]),
            "roi_improvement": float(
                baseline["roi_mae"] - candidate["roi_mae"]),
            "sparse_boundary_mae": float(baseline["boundary_mae"]),
            "u384_boundary_mae": float(candidate["boundary_mae"]),
            "boundary_improvement": float(
                baseline["boundary_mae"] - candidate["boundary_mae"]),
            "outside_change": float(
                candidate["outside_mae"] - baseline["outside_mae"]),
        }
        if not all(math.isfinite(value) for value in row.values()
                   if isinstance(value, float)):
            raise RuntimeError("non-finite Dev diagnostic")
        rows.append(row)
    if len(rows) != 120:
        raise RuntimeError(f"expected 120 destroyed Dev rows, got {len(rows)}")

    by_kind = {}
    for sequence_kind in ("dynamic", "stable"):
        selected = [
            row for row in rows if row["sequence_kind"] == sequence_kind]
        summary = {"rows": len(selected)}
        summary.update({
            metric: mean([row[metric] for row in selected])
            for metric in (
                "projection_iou", "sparse_roi_mae", "u384_roi_mae",
                "roi_improvement", "sparse_boundary_mae",
                "u384_boundary_mae", "boundary_improvement",
                "outside_change")
        })
        by_kind[sequence_kind] = summary
    by_scene = {}
    for scene_id in DEV_SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        summary = {"rows": len(selected)}
        summary.update({
            metric: mean([row[metric] for row in selected])
            for metric in (
                "projection_iou", "sparse_roi_mae", "u384_roi_mae",
                "roi_improvement", "sparse_boundary_mae",
                "u384_boundary_mae", "boundary_improvement",
                "outside_change")
        })
        by_scene[scene_id] = summary

    ious = [row["projection_iou"] for row in rows]
    sparse_roi = [row["sparse_roi_mae"] for row in rows]
    improvements = [row["roi_improvement"] for row in rows]
    pearson_error = correlation(ious, sparse_roi)
    rank_error = correlation(
        average_ranks(ious).tolist(),
        average_ranks(sparse_roi).tolist())
    pearson_gain = correlation(ious, improvements)
    rank_gain = correlation(
        average_ranks(ious).tolist(),
        average_ranks(improvements).tolist())
    dynamic_ratio = (
        by_kind["dynamic"]["sparse_roi_mae"]
        / by_kind["stable"]["sparse_roi_mae"])
    geometry_dominant = (
        pearson_error <= -0.50 and dynamic_ratio >= 1.10)
    return {
        "status": "PASS_STAGE5A_DEV_FAILURE_DECOMPOSITION",
        "scope": "existing Dev outputs only; no new generation or training",
        "rows": rows,
        "by_sequence_kind": by_kind,
        "by_scene": by_scene,
        "correlations": {
            "projection_iou_vs_sparse_roi_pearson": pearson_error,
            "projection_iou_vs_sparse_roi_rank": rank_error,
            "projection_iou_vs_u384_roi_gain_pearson": pearson_gain,
            "projection_iou_vs_u384_roi_gain_rank": rank_gain,
            "dynamic_to_stable_sparse_roi_ratio": dynamic_ratio,
        },
        "locked_geometry_dominant_rule": {
            "pearson_error_at_most": -0.50,
            "dynamic_to_stable_ratio_at_least": 1.10,
            "geometry_dominant": geometry_dominant,
        },
        "diagnosis": (
            "geometry_dominant_observation"
            if geometry_dominant
            else "content_completion_not_explained_by_projection_alone"),
    }


def pair_index(records: list[dict]) -> dict[str, dict[str, int]]:
    pairs: dict[str, dict[str, int]] = {}
    for index, record in enumerate(records):
        state = record["state"]
        if state in pairs.setdefault(record["pair_id"], {}):
            raise RuntimeError(f"duplicate state in pair: {record['pair_id']}")
        pairs[record["pair_id"]][state] = index
    if any(set(value) != {"destroyed", "intact"} for value in pairs.values()):
        raise RuntimeError("incomplete Train pair")
    return pairs


def payload_for_index(
        cache: dict, records: list[dict], index: int,
        device: torch.device) -> dict:
    record = records[index]
    return {
        "record": record,
        "prompt": ROOT / record["prompt_rgb_path"],
        "target_path": ROOT / record["target_rgb_path"],
        "target": cache["target_latents"][index:index + 1, None].to(device),
        "reference": cache[
            "reference_latents"][index:index + 1, None].to(device),
        "state": cache["states"][index:index + 1, None].to(device),
        "patch_mask": cache[
            "patch_masks"][index:index + 1, None].to(device),
        "latent_mask": cache[
            "latent_masks"][index:index + 1, None].to(device),
        "support_mask": cache[
            "support_masks"][index:index + 1, None].to(device),
        "pose": cache["pose_features"][index:index + 1, None].to(device),
    }


@torch.no_grad()
def sparse_rollout(
        engine: OasisEngine, payload: dict, seed: int) -> torch.Tensor:
    engine.reset(str(payload["prompt"]))
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    latent = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:],
        generator=generator, device=engine.device),
        -NOISE_ABS_MAX, NOISE_ABS_MAX)
    for step in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[step].item())
        next_timestep = int(engine.noise_range[step - 1].item())
        next_timestep = max(next_timestep, 0) if step > 1 else next_timestep
        velocity = engine._forward_one(
            latent, timestep, action, position,
            spatial_state=payload["state"],
            spatial_mask=payload["patch_mask"],
            spatial_reference_latent=payload["reference"],
            spatial_pose_features=payload["pose"],
            spatial_support_mask=payload["support_mask"])
        clean = predicted_x0(
            latent, velocity, engine.alphas_cumprod, timestep)
        mask = payload["latent_mask"][:, :, None].to(
            device=clean.device, dtype=clean.dtype)
        clean = clean + REFERENCE_STRENGTH * mask * (
            payload["reference"] - clean)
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


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def load_filled_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    filled = mask.copy()
    for y in np.flatnonzero(mask.any(axis=1)):
        xs = np.flatnonzero(mask[y])
        filled[y, xs[0]:xs[-1] + 1] = True
    if not filled.any():
        raise RuntimeError(f"empty Train oracle mask: {path}")
    return filled


def binary_dilate_square(mask: np.ndarray, radius: int) -> np.ndarray:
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
    return vertical_sum[window:] - vertical_sum[:-window] > 0


def regions(payload: dict) -> dict[str, np.ndarray]:
    roi = load_filled_mask(ROOT / payload["record"]["mask_path"])
    boundary = binary_dilate_square(roi, BOUNDARY_RADIUS_PX) & ~roi
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16).cpu(),
        size=(360, 640), mode="nearest")[0, 0].numpy() > 0
    return {"roi": roi, "boundary": boundary, "outside": ~support}


def region_mae(
        prediction: np.ndarray, target: np.ndarray,
        mask: np.ndarray) -> float:
    error = np.abs(
        prediction.astype(np.float32) - target.astype(np.float32)).mean(axis=2)
    return float((error * mask).sum() / max(mask.sum(), 1))


def metrics(
        prediction: np.ndarray, target: np.ndarray,
        region: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        f"{name}_mae": region_mae(prediction, target, mask)
        for name, mask in region.items()
    }


def aggregate_oracle(rows: list[dict]) -> dict:
    scenes = {}
    for scene_id in TRAIN_SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        if len(selected) != 4:
            raise RuntimeError(f"unexpected oracle scene count: {scene_id}")
        scenes[scene_id] = {}
        for condition in ("sparse", "oracle", "vae_roundtrip"):
            scenes[scene_id][condition] = {
                metric: mean([
                    row[condition][metric] for row in selected])
                for metric in ("roi_mae", "boundary_mae", "outside_mae")
            }
    macro = {
        condition: {
            metric: mean([
                scenes[scene_id][condition][metric]
                for scene_id in TRAIN_SCENES])
            for metric in ("roi_mae", "boundary_mae", "outside_mae")
        }
        for condition in ("sparse", "oracle", "vae_roundtrip")
    }
    scene_effects = {}
    for scene_id in TRAIN_SCENES:
        baseline = scenes[scene_id]["sparse"]
        oracle = scenes[scene_id]["oracle"]
        scene_effects[scene_id] = {
            "roi_relative_improvement_pct": relative_improvement(
                baseline["roi_mae"], oracle["roi_mae"]),
            "boundary_relative_improvement_pct": relative_improvement(
                baseline["boundary_mae"], oracle["boundary_mae"]),
            "outside_worsening": (
                oracle["outside_mae"] - baseline["outside_mae"]),
        }
    macro_effects = {
        "roi_relative_improvement_pct": relative_improvement(
            macro["sparse"]["roi_mae"], macro["oracle"]["roi_mae"]),
        "boundary_relative_improvement_pct": relative_improvement(
            macro["sparse"]["boundary_mae"],
            macro["oracle"]["boundary_mae"]),
        "outside_worsening": (
            macro["oracle"]["outside_mae"]
            - macro["sparse"]["outside_mae"]),
    }
    checks = {
        "macro_roi_improvement_at_least_30pct": (
            macro_effects["roi_relative_improvement_pct"] >= 30.0),
        "macro_boundary_improvement_at_least_15pct": (
            macro_effects["boundary_relative_improvement_pct"] >= 15.0),
        "at_least_five_scenes_improve_roi_and_boundary": sum(
            value["roi_relative_improvement_pct"] > 0.0
            and value["boundary_relative_improvement_pct"] > 0.0
            for value in scene_effects.values()) >= 5,
        "macro_outside_worsening_at_most_2": (
            macro_effects["outside_worsening"] <= 2.0),
        "no_scene_outside_worsening_above_5": all(
            value["outside_worsening"] <= 5.0
            for value in scene_effects.values()),
        "all_metrics_finite": all(
            math.isfinite(value)
            for row in rows
            for condition in ("sparse", "oracle", "vae_roundtrip")
            for value in row[condition].values()),
    }
    return {
        "scenes": scenes,
        "macro": macro,
        "scene_effects": scene_effects,
        "macro_effects": macro_effects,
        "checks": checks,
        "pass": all(checks.values()),
    }


def write_contact(path: Path, samples: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "intact prompt", "destroyed GT", "sparse memory",
        "support target-latent oracle", "full target VAE round-trip")
    canvas = Image.new(
        "RGB", (width * len(labels), (height + header) * len(samples)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row, sample in enumerate(samples):
        y = row * (height + header)
        images = (
            sample["prompt"], sample["target"], sample["sparse"],
            sample["oracle"], sample["vae_roundtrip"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{sample['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def train_oracle() -> tuple[dict, list[dict]]:
    report = read_json(TRAIN_SOURCE / "report.json")
    if report.get("status") != "PASS_V7_TRAIN_CACHE":
        raise RuntimeError("unaccepted Train cache")
    records = read_jsonl(TRAIN_SOURCE / "train_manifest.jsonl")
    if (
            len(records) != 384
            or any(
                row["split"] != "train"
                or row["scene_id"].startswith(("v7_d", "v7_x"))
                for row in records)):
        raise RuntimeError("Train-only oracle boundary failed")
    cache = torch.load(
        TRAIN_SOURCE / "train_cache.pt",
        map_location="cpu", weights_only=True)
    pairs = pair_index(records)
    pair_ids = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in TRAIN_SCENES
        for direction in SAMPLE_DIRECTIONS
        for tick in SAMPLE_TICKS
    ]
    if len(pair_ids) != 24 or any(pair_id not in pairs for pair_id in pair_ids):
        raise RuntimeError("locked 24-sample oracle set is incomplete")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Stage 5A oracle requires MPS")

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
    if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
        raise RuntimeError("wrong disabled v7 module in oracle")
    with torch.no_grad():
        adapter.gate.zero_()

    rows = []
    samples = []
    started = time.perf_counter()
    for offset, pair_id in enumerate(pair_ids):
        index = pairs[pair_id]["destroyed"]
        payload = payload_for_index(cache, records, index, engine.device)
        sparse = sparse_rollout(engine, payload, ORACLE_SEED + offset)
        support = F.interpolate(
            payload["support_mask"].reshape(1, 1, 9, 16),
            size=(18, 32), mode="nearest")[:, :, None]
        oracle = sparse + support * (payload["target"] - sparse)
        sparse_rgb = decode_rgb(engine, sparse)
        oracle_rgb = decode_rgb(engine, oracle)
        vae_rgb = decode_rgb(engine, payload["target"])
        target_rgb = load_rgb(payload["target_path"])
        region = regions(payload)
        row = {
            "pair_id": pair_id,
            "scene_id": payload["record"]["scene_id"],
            "direction": payload["record"]["direction"],
            "tick": int(payload["record"]["source_tick"]),
            "seed": ORACLE_SEED + offset,
            "sparse": metrics(sparse_rgb, target_rgb, region),
            "oracle": metrics(oracle_rgb, target_rgb, region),
            "vae_roundtrip": metrics(vae_rgb, target_rgb, region),
        }
        rows.append(row)
        if (
                payload["record"]["direction"] == "right"
                and payload["record"]["source_tick"] == 288):
            samples.append({
                "scene_id": payload["record"]["scene_id"],
                "prompt": load_rgb(payload["prompt"]),
                "target": target_rgb,
                "sparse": sparse_rgb,
                "oracle": oracle_rgb,
                "vae_roundtrip": vae_rgb,
            })
        if (offset + 1) % 4 == 0:
            print(json.dumps({
                "phase": "train_oracle",
                "completed": offset + 1,
                "total": len(pair_ids),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
    if len(samples) != 6:
        raise RuntimeError("oracle contact sample coverage failed")
    aggregate = aggregate_oracle(rows)
    return {
        "status": (
            "PASS_V8_STAGE5A_ORACLE"
            if aggregate["pass"] else "NO_GO_V8_STAGE5A_ORACLE"),
        "scope": (
            "24 destroyed Train-only views; non-deployable upper bound; "
            "no optimizer update and no Dev/Test target input"),
        "ddim_steps": 10,
        "reference_strength": REFERENCE_STRENGTH,
        "seed_base": ORACLE_SEED,
        "samples": len(rows),
        "rows": rows,
        "aggregate": aggregate,
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "oracle representational feasibility only; not learned visual "
            "quality, transfer, rollout or deployable performance"),
    }, samples


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage 5A output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    decomposition = dev_failure_decomposition()
    oracle, samples = train_oracle()
    contact = OUTPUT / "train_oracle_contact.png"
    write_contact(contact, samples)
    status = (
        "PASS_V8_STAGE5A_FEASIBILITY"
        if oracle["status"] == "PASS_V8_STAGE5A_ORACLE"
        else "NO_GO_V8_STAGE5A_FEASIBILITY")
    final = {
        "status": status,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "dev_failure_decomposition": decomposition,
        "train_only_oracle": oracle,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "implement one minimal Train-only local residual smoke"
            if status == "PASS_V8_STAGE5A_FEASIBILITY"
            else "do not implement v8; revisit projection/support/VAE boundary"),
        "sealed_test_accessed": False,
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": status,
        "diagnosis": decomposition["diagnosis"],
        "oracle_pass": oracle["aggregate"]["pass"],
        "macro_effects": oracle["aggregate"]["macro_effects"],
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
