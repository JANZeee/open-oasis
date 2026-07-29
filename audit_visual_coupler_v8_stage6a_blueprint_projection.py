"""Audit a spatial State-Spine blueprint projection before geometry training."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5x_expanded_teacher_distillation as stage5x


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage6a_blueprint_projection_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE6A_BLUEPRINT_PROJECTION_AUDIT_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/report.json"
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/expanded_aligned_teacher_latents.pt"
)
SPLIT = ROOT / "research/phase1_multiscene_split_v1.json"
PLANS = (
    ROOT / "outputs/minecraft_collection_v7_stage2_v7_t00/plan.json",
    ROOT / "outputs/minecraft_collection_v7_stage3_train/plan.json",
)
WIDTH, HEIGHT = 640, 360
LATENT_WIDTH, LATENT_HEIGHT = 32, 18
MATERIALS = ("air", "grass", "dirt", "stone", "wood", "sand")
MATERIAL_INDEX = {name: index for index, name in enumerate(MATERIALS)}
MATERIAL_RGB = np.asarray([
    (110, 167, 245),
    (86, 135, 52),
    (126, 82, 48),
    (128, 128, 128),
    (119, 84, 48),
    (219, 203, 140),
], dtype=np.uint8)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scene_contracts() -> dict[str, dict]:
    split = read_json(SPLIT)
    layouts = {
        row["scene_id"]: row["layout"]
        for row in split["scenes"] if row["split"] == "train"
    }
    contracts = {}
    for path in PLANS:
        for episode in read_json(path)["episodes"]:
            scene_id = episode["scene_id"]
            if scene_id not in layouts:
                continue
            value = {
                "scene_id": scene_id,
                "layout": layouts[scene_id],
                "scene_seed": int(episode["scene_seed"]),
                "target_block_pos": tuple(
                    int(value) for value in episode["target_block_pos"]),
                "target_block_id": episode["target_block_id"],
            }
            if scene_id in contracts and contracts[scene_id] != value:
                raise RuntimeError(f"inconsistent scene contract: {scene_id}")
            contracts[scene_id] = value
    expected = {f"v7_t{index:02d}" for index in range(6)}
    if set(contracts) != expected:
        raise RuntimeError("incomplete Stage-6A Train scene contracts")
    return contracts


def arena_blocks(contract: dict) -> list[tuple[int, int, int, str]]:
    tx, ty, tz = contract["target_block_pos"]
    parity = contract["scene_seed"] % 2
    blocks = [
        (x, ty - 1, z, "grass")
        for x in range(tx - 8, tx + 9)
        for z in range(tz - 3, tz + 13)
    ]
    layout = contract["layout"]
    if layout == "open":
        side = -1 if parity == 0 else 1
        blocks.extend([
            (tx + side * 3, ty, tz + 4, "stone"),
            (tx - side * 4, ty, tz + 5, "grass"),
        ])
    elif layout == "side_pillars":
        left_height, right_height = ((2, 3) if parity == 0 else (3, 2))
        blocks.extend(
            (tx - 3, ty + dy, tz + 4, "wood")
            for dy in range(left_height))
        blocks.extend(
            (tx + 3, ty + dy, tz + 4, "stone")
            for dy in range(right_height))
    elif layout == "low_wall":
        blocks.extend(
            (tx + dx, ty, tz + 4,
             "stone" if (dx + parity) % 3 == 0 else "grass")
            for dx in range(-4, 5))
    elif layout == "stripe":
        for dx in range(-4, 5):
            material = "stone" if (dx + parity) % 2 == 0 else "dirt"
            blocks.extend(
                (tx + dx, ty + dy, tz + 4, material)
                for dy in (0, 1))
    else:
        raise ValueError(f"unsupported v7 layout: {layout}")
    target = contract["target_block_pos"]
    if any(block[:3] == target for block in blocks):
        raise RuntimeError("destroyed target leaked into Stage-6A blueprint")
    return blocks


def camera_axes(camera: list[float]) -> tuple[np.ndarray, ...]:
    cx, cy, cz, yaw_deg, pitch_deg, fov_deg = (
        float(value) for value in camera)
    yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
    forward = np.asarray([
        -np.sin(yaw) * np.cos(pitch),
        -np.sin(pitch),
        np.cos(yaw) * np.cos(pitch),
    ], dtype=np.float64)
    right = np.asarray(
        [-np.cos(yaw), 0.0, -np.sin(yaw)], dtype=np.float64)
    up = np.cross(right, forward)
    return (
        np.asarray([cx, cy, cz], dtype=np.float64),
        forward, right, up, np.asarray(fov_deg, dtype=np.float64))


def project_points(points: np.ndarray, camera: list[float]) -> np.ndarray:
    origin, forward, right, up, fov = camera_axes(camera)
    relative = points - origin
    depth = relative @ forward
    tan_y = math.tan(math.radians(float(fov)) / 2.0)
    tan_x = tan_y * WIDTH / HEIGHT
    x = (relative @ right / (depth * tan_x) + 1.0) * WIDTH / 2.0
    y = (-(relative @ up) / (depth * tan_y) + 1.0) * HEIGHT / 2.0
    return np.stack([x, y, depth], axis=1)


def projected_cube_bbox(
        block: tuple[int, int, int, str],
        camera: list[float]) -> tuple[float, ...] | None:
    x, y, z, _ = block
    corners = np.asarray([
        (x + dx, y + dy, z + dz)
        for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
    ], dtype=np.float64)
    projected = project_points(corners, camera)
    if np.any(projected[:, 2] <= 1.0e-6):
        return None
    return (
        float(projected[:, 0].min()),
        float(projected[:, 1].min()),
        float(projected[:, 0].max()),
        float(projected[:, 1].max()),
        float(projected[:, 2].mean()),
    )


def projection_calibration(record: dict, contract: dict) -> dict:
    tx, ty, tz = contract["target_block_pos"]
    raw = projected_cube_bbox(
        (tx, ty, tz, "target"), record["target_camera"])
    if raw is None:
        raise RuntimeError("target projection is behind camera")
    actual = record["target_bbox_xyxy_exclusive"]
    raw_width, raw_height = raw[2] - raw[0], raw[3] - raw[1]
    actual_width = float(actual[2] - actual[0])
    actual_height = float(actual[3] - actual[1])
    if min(raw_width, raw_height, actual_width, actual_height) <= 0.0:
        raise RuntimeError("invalid Stage-6A target projection box")
    return {
        "raw_center": ((raw[0] + raw[2]) / 2.0, (raw[1] + raw[3]) / 2.0),
        "actual_center": (
            (actual[0] + actual[2]) / 2.0,
            (actual[1] + actual[3]) / 2.0),
        "scale_x": actual_width / raw_width,
        "scale_y": actual_height / raw_height,
        "raw_target_bbox": list(raw[:4]),
        "actual_target_bbox": list(actual),
    }


def calibrated_bbox(raw: tuple[float, ...], calibration: dict) -> tuple[float, ...]:
    raw_cx, raw_cy = calibration["raw_center"]
    actual_cx, actual_cy = calibration["actual_center"]
    return (
        actual_cx + (raw[0] - raw_cx) * calibration["scale_x"],
        actual_cy + (raw[1] - raw_cy) * calibration["scale_y"],
        actual_cx + (raw[2] - raw_cx) * calibration["scale_x"],
        actual_cy + (raw[3] - raw_cy) * calibration["scale_y"],
        raw[4],
    )


def geometry_for_row(row: dict, contract: dict) -> tuple[torch.Tensor, dict, np.ndarray]:
    payload, record = row["payload"], row["payload"]["record"]
    calibration = projection_calibration(record, contract)
    zbuffer = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
    material = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
    for block in arena_blocks(contract):
        raw = projected_cube_bbox(block, record["target_camera"])
        if raw is None:
            continue
        box = calibrated_bbox(raw, calibration)
        x0 = max(0, min(WIDTH, math.floor(box[0])))
        y0 = max(0, min(HEIGHT, math.floor(box[1])))
        x1 = max(0, min(WIDTH, math.ceil(box[2])))
        y1 = max(0, min(HEIGHT, math.ceil(box[3])))
        if x1 <= x0 or y1 <= y0:
            continue
        region_depth = zbuffer[y0:y1, x0:x1]
        closer = box[4] < region_depth
        region_depth[closer] = box[4]
        region_material = material[y0:y1, x0:x1]
        region_material[closer] = MATERIAL_INDEX[block[3]]

    pixel_support = stage5f.exhaustive_regions(payload)["full_support"]
    present = np.isfinite(zbuffer) & pixel_support
    zbuffer[~present] = 0.0
    material[~pixel_support] = MATERIAL_INDEX["air"]
    geometry = np.zeros((8, HEIGHT, WIDTH), dtype=np.float32)
    for index in range(len(MATERIALS)):
        geometry[index] = (
            (material == index) & pixel_support).astype(np.float32)
    geometry[6] = np.clip(zbuffer / 16.0, 0.0, 1.0)
    geometry[7] = present.astype(np.float32)
    latent = F.interpolate(
        torch.from_numpy(geometry)[None],
        size=(LATENT_HEIGHT, LATENT_WIDTH), mode="area")
    support = row["support"].cpu()
    materials = latent[:, :len(MATERIALS)] * support
    material_sum = materials.sum(dim=1, keepdim=True)
    normalizer = torch.where(
        support > 0.0,
        support / material_sum.clamp_min(1.0e-12),
        torch.zeros_like(material_sum))
    materials = materials * normalizer
    latent = torch.cat([
        materials,
        latent[:, 6:] * support,
    ], dim=1)
    latent = latent[:, None]

    core = payload["latent_mask"].reshape(1, 1, 1, 18, 32).cpu()
    core_denominator = core.sum().clamp_min(1.0)
    core_fractions = {
        name: float((latent[:, :, index:index + 1] * core).sum()
                    / core_denominator)
        for index, name in enumerate(MATERIALS)
    }
    audit = {
        "pair_id": row["pair_id"],
        "scene_id": row["scene_id"],
        "split": (
            "train" if row["tick"] != 318 else "intra_scene_eval"),
        "layout": contract["layout"],
        "scale_x": calibration["scale_x"],
        "scale_y": calibration["scale_y"],
        "core_material_fractions": core_fractions,
        "surface_present_fraction_in_core": float(
            (latent[:, :, 7:8] * core).sum() / core_denominator),
        "maximum_outside_support": float(
            (latent * (1.0 - support[:, :, None])).abs().max()),
        "material_partition_error": float(
            (latent[:, :, :len(MATERIALS)].sum(dim=2) - support).abs().max()),
    }
    return latent, audit, material


def visualization(
        row: dict, material: np.ndarray) -> tuple[np.ndarray, ...]:
    target = stage5a.load_rgb(row["payload"]["target_path"])
    support = stage5f.exhaustive_regions(row["payload"])["full_support"]
    colors = MATERIAL_RGB[material]
    projection = np.full_like(target, 28)
    projection[support] = colors[support]
    overlay = target.copy()
    overlay[support] = np.rint(
        0.45 * target[support].astype(np.float32)
        + 0.55 * colors[support].astype(np.float32)
    ).astype(np.uint8)
    core = stage5f.exhaustive_regions(row["payload"])["roi"]
    core_only = np.full_like(target, 28)
    core_only[core] = colors[core]
    return target, projection, overlay, core_only


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "destroyed Minecraft", "blueprint material support",
        "projection overlay", "target-core material")
    canvas = Image.new(
        "RGB", (4 * width, len(rows) * (height + header)), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row_index, row in enumerate(rows):
        y = row_index * (height + header)
        for column, (label, array) in enumerate(zip(labels, row["images"])):
            x = column * width
            canvas.paste(Image.fromarray(array), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{row['pair_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS":
        raise RuntimeError("Stage 6A requires accepted Stage-5W data")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-6A output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    contracts = scene_contracts()
    dataset = torch.load(DATASET, map_location="cpu", weights_only=True)["pairs"]
    cache, records, pairs = stage5c.load_train()
    train_rows = stage5x.build_rows(
        cache, records, pairs, dataset, "train", torch.device("cpu"))
    eval_rows = stage5x.build_rows(
        cache, records, pairs, dataset,
        "intra_scene_eval", torch.device("cpu"))
    rows = train_rows + eval_rows
    if len(train_rows) != 60 or len(eval_rows) != 12:
        raise RuntimeError("Stage-6A split changed")

    maps, audits, visual_rows = {}, [], []
    for row in rows:
        geometry, audit, material = geometry_for_row(
            row, contracts[row["scene_id"]])
        maps[row["pair_id"]] = {
            "split": (
                "train" if row["tick"] != 318 else "intra_scene_eval"),
            "geometry": geometry,
        }
        audits.append(audit)
        if row["tick"] == 318:
            visual_rows.append({
                "pair_id": row["pair_id"],
                "images": visualization(row, material),
            })

    tensor_bytes = b"".join(
        maps[pair_id]["geometry"].contiguous().numpy().tobytes()
        for pair_id in sorted(maps))
    geometry_sha256 = hashlib.sha256(tensor_bytes).hexdigest()
    repeated_bytes = []
    for row in rows:
        repeated, _, _ = geometry_for_row(
            row, contracts[row["scene_id"]])
        repeated_bytes.append((row["pair_id"], repeated))
    repeated_sha256 = hashlib.sha256(b"".join(
        geometry.contiguous().numpy().tobytes()
        for _, geometry in sorted(repeated_bytes)
    )).hexdigest()
    scenes = {row["scene_id"] for row in audits}
    maximum_partition_error = max(
        row["material_partition_error"] for row in audits)
    maximum_outside = max(row["maximum_outside_support"] for row in audits)
    scales = [
        value for row in audits for value in (row["scale_x"], row["scale_y"])
    ]
    wall_checks = []
    for row in audits:
        if row["layout"] == "low_wall":
            wall_checks.append(
                row["core_material_fractions"]["grass"]
                + row["core_material_fractions"]["stone"] > 0.05)
        elif row["layout"] == "stripe":
            wall_checks.append(
                row["core_material_fractions"]["dirt"]
                + row["core_material_fractions"]["stone"] > 0.05)

    automatic_checks = {
        "exactly_sixty_train_maps": len(train_rows) == 60,
        "exactly_twelve_eval_maps": len(eval_rows) == 12,
        "train_scenes_exact": scenes == {f"v7_t{i:02d}" for i in range(6)},
        "no_dev_or_test_records": not any(
            scene.startswith(("v7_d", "v7_x")) for scene in scenes),
        "all_maps_finite": all(
            torch.isfinite(value["geometry"]).all().item()
            for value in maps.values()),
        "material_partition_within_1e_5": maximum_partition_error <= 1.0e-5,
        "all_channels_zero_outside_support": maximum_outside == 0.0,
        "destroyed_target_absent_from_blueprint": all(
            not any(block[:3] == contracts[scene]["target_block_pos"]
                    for block in arena_blocks(contracts[scene]))
            for scene in contracts),
        "projection_scale_within_0_8_to_1_2": min(scales) >= 0.8
        and max(scales) <= 1.2,
        "wall_core_has_expected_material": all(wall_checks),
        "geometry_sha256_stable_nonempty": (
            len(geometry_sha256) == 64 and repeated_sha256 == geometry_sha256),
    }
    automatic_pass = all(automatic_checks.values())
    contact = OUTPUT / "blueprint_projection_eval_contact.png"
    write_contact(contact, visual_rows)
    cache_path = OUTPUT / "blueprint_geometry_maps.pt"
    if automatic_pass:
        torch.save({
            "format": "visual_coupler_v8_stage6a_blueprint_geometry_maps",
            "materials": MATERIALS,
            "geometry_channels": 8,
            "pairs": maps,
            "sha256": geometry_sha256,
        }, cache_path)
    report = {
        "status": (
            "PASS_AUTOMATIC_AWAITING_VISUAL_V8_STAGE6A_BLUEPRINT_PROJECTION"
            if automatic_pass else "NO_GO_V8_STAGE6A_BLUEPRINT_PROJECTION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "six fixed Train scenes; no Dev/Test",
        "mechanism": (
            "deterministic State Spine arena blueprint projected to an "
            "8-channel 18x32 material/depth/presence map"),
        "counts": {"train": len(train_rows), "intra_scene_eval": len(eval_rows)},
        "materials": MATERIALS,
        "geometry_sha256": geometry_sha256,
        "repeated_geometry_sha256": repeated_sha256,
        "maximum_material_partition_error": maximum_partition_error,
        "maximum_outside_support": maximum_outside,
        "projection_scale_range": [min(scales), max(scales)],
        "rows": audits,
        "automatic_checks": automatic_checks,
        "automatic_pass": automatic_pass,
        "visual_review": {
            "completed": False,
            "passed": None,
            "criterion": (
                "wall phase and open-scene air/ground structure are spatial "
                "and aligned rather than constant scene labels"),
        },
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
            "geometry_cache": (
                str(cache_path.relative_to(ROOT)) if automatic_pass else None),
        },
        "next_action": (
            "complete visual review before Stage-6B training"
            if automatic_pass else
            "do not train; repair projection or expand voxel capture"),
        "claim_boundary": (
            "fixed Train-scene blueprint projection audit only; no learned "
            "3D reconstruction or unseen-scene claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "counts": report["counts"],
        "geometry_sha256": geometry_sha256,
        "maximum_material_partition_error": maximum_partition_error,
        "maximum_outside_support": maximum_outside,
        "projection_scale_range": report["projection_scale_range"],
        "automatic_checks": automatic_checks,
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
