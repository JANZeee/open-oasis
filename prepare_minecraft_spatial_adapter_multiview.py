"""Build a strict two-view paired cache from the validated Minecraft v2 data.

Only g00-g11 are opened.  g12-g15 remain blind.  Each accepted view contains
an intact and a destroyed frame at exactly the same camera pose.  The new
initial view is selected after destruction particles have settled and before
the scripted turn begins; the existing stable revisit remains the second view.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from bridge_state import BRIDGE_STATE_DIM
from prepare_minecraft_spatial_adapter_data import (
    DATASET,
    ROOT,
    canonical_sample,
    make_state,
    read_json,
    read_jsonl,
    sha256,
)


OUTPUT = ROOT / "outputs/spatial_state_adapter_multiview_v1"
ALLOWED_GROUPS = tuple(f"g{index:02d}" for index in range(12))
BLIND_GROUPS = tuple(f"g{index:02d}" for index in range(12, 16))
DIFF_THRESHOLD = 8
MAX_OUTSIDE_PAIR_MAE = 0.50
MIN_COMPONENT_DOMINANCE = 0.80
MAX_MASK_FRACTION = 0.10


def camera_signature(row: dict) -> tuple[float, ...]:
    camera = row["camera"]
    return tuple(float(value) for value in (
        *camera["position"], camera["yaw_deg"], camera["pitch_deg"],
        camera["vertical_fov_deg"],
    ))


def assert_same_camera(left: dict, right: dict, pair_id: str) -> None:
    error = max(abs(a - b) for a, b in zip(
        camera_signature(left), camera_signature(right)))
    if error > 1e-6:
        raise ValueError(f"camera mismatch for {pair_id}: {error}")


def load_verified_rgb(episode_dir: Path, row: dict) -> np.ndarray:
    path = episode_dir / row["rgb_path"]
    if sha256(path) != row["rgb_sha256"]:
        raise ValueError(f"RGB hash mismatch: {path}")
    with Image.open(path) as image:
        if image.size != (640, 360):
            raise ValueError(f"unexpected RGB size: {path}: {image.size}")
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def initial_clean_row(rows: list[dict], episode_id: str) -> dict:
    first_destroyed = next(
        (row for row in rows if row["target_state_class"] == "destroyed"), None)
    if first_destroyed is None:
        raise ValueError(f"no destroyed state: {episode_id}")
    initial_camera = camera_signature(rows[0])
    first_motion = next(
        (row for row in rows
         if row["index"] > first_destroyed["index"]
         and camera_signature(row) != initial_camera),
        None,
    )
    if first_motion is None:
        raise ValueError(f"no scripted camera motion: {episode_id}")
    row = rows[first_motion["index"] - 1]
    if row["index"] - first_destroyed["index"] < 8:
        raise ValueError(f"insufficient particle settling interval: {episode_id}")
    if (row["target_state_class"] != "destroyed"
            or row["target_visibility_class"] != "confidently_in_view"
            or any(float(value) != 0.0 for value in row["derived_action_25d"])):
        raise ValueError(f"invalid clean pre-turn row: {episode_id}")
    return row


def difference_mask(intact: np.ndarray, destroyed: np.ndarray,
                    pair_id: str) -> tuple[np.ndarray, dict]:
    difference = np.max(np.abs(
        intact.astype(np.int16) - destroyed.astype(np.int16)), axis=2)
    raw = (difference >= DIFF_THRESHOLD).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw, connectivity=8)
    if component_count < 2:
        raise ValueError(f"no foreground difference component: {pair_id}")
    areas = stats[1:, cv2.CC_STAT_AREA]
    component_label = 1 + int(np.argmax(areas))
    component = (labels == component_label).astype(np.uint8)
    component_area = int(component.sum())
    raw_area = int(raw.sum())
    dominance = component_area / max(raw_area, 1)
    if dominance < MIN_COMPONENT_DOMINANCE:
        raise ValueError(
            f"fragmented difference/possible transient for {pair_id}: {dominance}")
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(component, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise ValueError(f"unexpected mask contour count for {pair_id}: {len(contours)}")
    cv2.drawContours(mask, contours, -1, color=1, thickness=cv2.FILLED)
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    area = int(mask.sum())
    max_mask_pixels = int(mask.shape[0] * mask.shape[1] * MAX_MASK_FRACTION)
    if not 500 <= area <= max_mask_pixels:
        raise ValueError(f"implausible mask area for {pair_id}: {area}")
    outside = mask == 0
    outside_mae = float(np.abs(
        intact.astype(np.float32) - destroyed.astype(np.float32)
    )[outside].mean())
    if outside_mae > MAX_OUTSIDE_PAIR_MAE:
        raise ValueError(
            f"outside-pair MAE suggests transient/misalignment for {pair_id}: "
            f"{outside_mae}")
    return mask * 255, {
        "raw_difference_pixels": raw_area,
        "largest_component_pixels": component_area,
        "largest_component_fraction": dominance,
        "mask_pixels": area,
        "mask_bbox_xyxy": bbox,
        "outside_pair_rgb_mae": outside_mae,
    }


def main() -> None:
    validation = read_json(DATASET / "validation.json")
    if validation["status"] != "PASS":
        raise RuntimeError("source dataset validation is not PASS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mask_dir = OUTPUT / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    states, actions, patch_masks, latent_masks = [], [], [], []
    pair_audits: list[dict] = []
    contact_rows: list[Image.Image] = []

    for group_id in ALLOWED_GROUPS:
        group_number = int(group_id[1:])
        episode_dirs = {
            scenario: DATASET / "episodes" / f"{group_id}_{scenario}"
            for scenario in ("break_revisit", "no_attack_revisit")
        }
        manifests = {
            scenario: read_json(path / "manifest.json")
            for scenario, path in episode_dirs.items()
        }
        if any(manifest["group_id"] != group_id
               for manifest in manifests.values()):
            raise ValueError(f"group identity mismatch: {group_id}")
        break_rows = read_jsonl(
            episode_dirs["break_revisit"] / "transitions.jsonl")
        intact_rows = read_jsonl(
            episode_dirs["no_attack_revisit"] / "transitions.jsonl")
        intact_by_index = {row["index"]: row for row in intact_rows}
        selected = {
            "initial_clean": initial_clean_row(
                break_rows, manifests["break_revisit"]["episode_id"]),
            "stable_revisit": canonical_sample(
                episode_dirs["break_revisit"]),
        }
        tiles: list[Image.Image] = []

        for view_id, destroyed_row in selected.items():
            pair_id = f"{group_id}_{view_id}"
            intact_row = intact_by_index.get(destroyed_row["index"])
            if intact_row is None:
                raise ValueError(f"missing synchronized intact row: {pair_id}")
            assert_same_camera(destroyed_row, intact_row, pair_id)
            if (destroyed_row["target_state_class"] != "destroyed"
                    or intact_row["target_state_class"] != "intact"):
                raise ValueError(f"counterfactual state mismatch: {pair_id}")
            if (destroyed_row["target_visibility_class"] != "confidently_in_view"
                    or intact_row["target_visibility_class"] != "confidently_in_view"):
                raise ValueError(f"target not confidently visible: {pair_id}")
            if (any(float(value) != 0.0 for value in destroyed_row["derived_action_25d"])
                    or any(float(value) != 0.0 for value in intact_row["derived_action_25d"])):
                raise ValueError(f"non-zero paired action: {pair_id}")

            images = {
                "destroyed": load_verified_rgb(
                    episode_dirs["break_revisit"], destroyed_row),
                "intact": load_verified_rgb(
                    episode_dirs["no_attack_revisit"], intact_row),
            }
            mask_array, audit = difference_mask(
                images["intact"], images["destroyed"], pair_id)
            mask_path = mask_dir / f"{pair_id}.png"
            Image.fromarray(mask_array, mode="L").save(mask_path)
            mask_digest = sha256(mask_path)
            bbox = audit["mask_bbox_xyxy"]
            mask = torch.from_numpy(
                mask_array.astype(np.float32) / 255.0)[None, None]
            patch_mask = F.interpolate(mask, size=(9, 16), mode="area")[0, 0]
            latent_mask = F.interpolate(mask, size=(18, 32), mode="area")[0, 0]
            if float(patch_mask.max()) <= 0 or float(latent_mask.sum()) <= 0:
                raise ValueError(f"empty downsampled mask: {pair_id}")

            rows = {
                "destroyed": destroyed_row,
                "intact": intact_row,
            }
            episode_scenarios = {
                "destroyed": "break_revisit",
                "intact": "no_attack_revisit",
            }
            for state_class in ("destroyed", "intact"):
                row = rows[state_class]
                scenario = episode_scenarios[state_class]
                rgb_path = episode_dirs[scenario] / row["rgb_path"]
                state = make_state(row, group_number, bbox)
                record = {
                    "sample_index": len(records),
                    "pair_id": pair_id,
                    "view_id": view_id,
                    "group_id": group_id,
                    "scenario": scenario,
                    "split": manifests[scenario]["split"],
                    "source_transition_index": row["index"],
                    "source_tick_index": row["source_tick_index"],
                    "target_state_class": state_class,
                    "target_block_id": row["target_block_id_expected"],
                    "rgb_path": str(rgb_path.relative_to(ROOT)),
                    "rgb_sha256": row["rgb_sha256"],
                    "mask_path": str(mask_path.relative_to(ROOT)),
                    "mask_sha256": mask_digest,
                    "camera_signature": list(camera_signature(row)),
                    "patch_mask_sum": float(patch_mask.sum()),
                    "latent_mask_sum": float(latent_mask.sum()),
                }
                records.append(record)
                states.append(torch.from_numpy(state))
                actions.append(torch.tensor(
                    row["derived_action_25d"], dtype=torch.float32))
                patch_masks.append(patch_mask)
                latent_masks.append(latent_mask)

            pair_audits.append({
                "pair_id": pair_id,
                "group_id": group_id,
                "view_id": view_id,
                "transition_index": destroyed_row["index"],
                "camera_signature": list(camera_signature(destroyed_row)),
                **audit,
            })
            for label, array in (
                (f"{pair_id} intact", images["intact"]),
                ("destroyed", images["destroyed"]),
                ("paired mask", np.repeat(mask_array[:, :, None], 3, axis=2)),
            ):
                tile = Image.fromarray(array).resize((320, 180))
                canvas = Image.new("RGB", (320, 200), "black")
                canvas.paste(tile, (0, 20))
                ImageDraw.Draw(canvas).text((4, 4), label, fill="white")
                tiles.append(canvas)

        contact_rows.append(Image.fromarray(np.concatenate(
            [np.array(tile) for tile in tiles], axis=1)))

    expected_samples = len(ALLOWED_GROUPS) * 2 * 2
    if len(records) != expected_samples:
        raise AssertionError(f"unexpected sample count: {len(records)}")
    tensors = {
        "format_version": 1,
        "bridge_state_schema_version": 1,
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
    }
    if tensors["states"].shape != (expected_samples, BRIDGE_STATE_DIM):
        raise AssertionError("BridgeState shape invariant failed")
    torch.save(tensors, OUTPUT / "multiview_tensors.pt")
    (OUTPUT / "multiview_manifest.jsonl").write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n"
                for record in records),
        encoding="utf-8",
    )
    contact_sheet = Image.fromarray(np.concatenate(
        [np.array(row) for row in contact_rows], axis=0))
    contact_sheet.save(OUTPUT / "paired_view_contact_sheet.png")
    report = {
        "status": "PASS",
        "claim_boundary": (
            f"paired RGB/state preparation for {len(ALLOWED_GROUPS)} explicitly "
            "allowed groups only; no OASIS training or blind-test access"),
        "allowed_groups": list(ALLOWED_GROUPS),
        "blind_groups": list(BLIND_GROUPS),
        "blind_group_payloads_indexed": [],
        "views_per_group": 2,
        "independent_paired_views": len(pair_audits),
        "state_samples": len(records),
        "selection_policy": {
            "initial_clean": (
                "last zero-action frame at the initial camera before scripted "
                "motion, at least 8 observations after the destroy event"),
            "stable_revisit": (
                "maximum source tick among validated clean stable-revisit rows"),
        },
        "mask_policy": {
            "rgb_difference_threshold": DIFF_THRESHOLD,
            "minimum_largest_component_fraction": MIN_COMPONENT_DOMINANCE,
            "maximum_outside_pair_rgb_mae": MAX_OUTSIDE_PAIR_MAE,
            "maximum_mask_fraction": MAX_MASK_FRACTION,
        },
        "maximum_outside_pair_rgb_mae": max(
            item["outside_pair_rgb_mae"] for item in pair_audits),
        "minimum_largest_component_fraction": min(
            item["largest_component_fraction"] for item in pair_audits),
        "pairs": pair_audits,
        "artifacts": {
            "manifest": "multiview_manifest.jsonl",
            "tensors": "multiview_tensors.pt",
            "contact_sheet": "paired_view_contact_sheet.png",
            "masks": "masks/",
        },
    }
    (OUTPUT / "preparation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
