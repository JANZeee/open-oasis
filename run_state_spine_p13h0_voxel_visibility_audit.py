#!/usr/bin/env python3
"""P13-H0: audit analytic State Spine voxel visibility against RGB pairs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "outputs/state_spine_p13e_multiview_calibration_dev/report.json"
OUTPUT = ROOT / "outputs/state_spine_p13h0_voxel_visibility_audit"
WIDTH, HEIGHT, VERTICAL_FOV_DEG = 640, 360, 70.0
TAN_VERTICAL = math.tan(math.radians(VERTICAL_FOV_DEG) / 2.0)
TAN_HORIZONTAL = TAN_VERTICAL * WIDTH / HEIGHT


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def camera_basis(player: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eye = np.asarray(player["eye_position"], dtype=np.float64)
    yaw, pitch = math.radians(float(player["yaw_deg"])), math.radians(float(player["pitch_deg"]))
    forward = np.array([-math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    right = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    up = np.cross(forward, right)
    return eye, forward, right, up / np.linalg.norm(up)


def target_bounds(row: dict) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(row["tracked_voxel"]["block_pos"], dtype=np.float64)
    return pos, pos + 1.0


def cube_mask(row: dict) -> tuple[np.ndarray, dict]:
    lo, hi = target_bounds(row)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    eye, forward, right, up = camera_basis(row["player"])
    delta = corners - eye
    x, y, z = delta @ right, delta @ up, delta @ forward
    valid = z > 1.0e-4
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    if not np.any(valid):
        return mask, {"visible": False, "bbox": None, "center_xy": None}
    # The recorder framebuffer uses the opposite horizontal handedness from
    # the intermediate camera-right convention.  The yaw=0 centre ray cannot
    # reveal this sign, while the independently captured +/-30 degree pairs
    # do; retain that explicit calibrated convention here.
    u = WIDTH / 2.0 - x[valid] / (z[valid] * TAN_HORIZONTAL) * WIDTH / 2.0
    v = HEIGHT / 2.0 - y[valid] / (z[valid] * TAN_VERTICAL) * HEIGHT / 2.0
    points = np.stack((u, v), axis=1).astype(np.float32)
    hull = cv2.convexHull(points.astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    # Visibility requires actual overlap with viewport, not merely points in
    # front of camera.  Clip is implicit in the raster buffer.
    bbox = cv2.boundingRect(hull) if int(mask.sum()) else None
    if bbox is None or bbox[2] <= 0 or bbox[3] <= 0:
        return np.zeros_like(mask), {"visible": False, "bbox": None, "center_xy": None}
    ys, xs = np.nonzero(mask)
    return mask, {"visible": bool(len(xs)), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "center_xy": [float(xs.mean()), float(ys.mean())]}


def ray_hits_target(row: dict) -> bool:
    lo, hi = target_bounds(row)
    eye, forward, _, _ = camera_basis(row["player"])
    inv = np.where(np.abs(forward) > 1e-9, 1.0 / forward, np.inf)
    enter = np.maximum.reduce(np.minimum((lo - eye) * inv, (hi - eye) * inv))
    leave = np.minimum.reduce(np.maximum((lo - eye) * inv, (hi - eye) * inv))
    return bool(leave >= max(enter, 0.0))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def observed_component(intact: np.ndarray, destroyed: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, dict]:
    changed = (np.max(np.abs(intact.astype(np.int16) - destroyed.astype(np.int16)), axis=2) > 16).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(changed, 8)
    candidates = []
    for label in range(1, count):
        component = (labels == label).astype(np.uint8)
        overlap = int(np.logical_and(component, predicted > 0).sum())
        candidates.append((overlap, int(stats[label, cv2.CC_STAT_AREA]), label, component))
    if not candidates:
        return np.zeros_like(changed), {"component_area": 0, "overlap_px": 0, "bbox": None, "center_xy": None}
    overlap, area, label, component = max(candidates, key=lambda value: (value[0], value[1]))
    ys, xs = np.nonzero(component)
    return component, {
        "component_area": area, "overlap_px": overlap,
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None,
        "center_xy": [float(xs.mean()), float(ys.mean())] if len(xs) else None,
    }


def overlay(rgb: np.ndarray, predicted: np.ndarray, observed: np.ndarray, label: str) -> np.ndarray:
    image = rgb.copy()
    image[predicted > 0] = (0.55 * image[predicted > 0] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    image[observed > 0] = (0.55 * image[observed > 0] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    canvas = Image.new("RGB", (320, 202), "white")
    canvas.paste(Image.fromarray(image).resize((320, 180), Image.Resampling.BILINEAR), (0, 22))
    ImageDraw.Draw(canvas).text((4, 4), label, fill="black")
    return np.asarray(canvas)


def main() -> None:
    report = json.loads(CALIBRATION.read_text())
    if report.get("status") != "PASS_TRUSTED_MULTIVIEW_CALIBRATION" or report.get("test_accessed") is not False:
        raise RuntimeError("P13-H0 requires the passing Dev-only P13-E0 calibration")
    state_data = {}
    for state in ("intact", "destroyed"):
        payload = report["states"][state]
        session = ROOT / payload["report"]["session"]
        ticks = read_jsonl(session / "ticks.jsonl")
        state_data[state] = {"session": session, "ticks": ticks, "anchors": payload["anchors"]}
    rows, tiles = [], []
    for intact_anchor, destroyed_anchor in zip(state_data["intact"]["anchors"], state_data["destroyed"]["anchors"]):
        yaw = float(intact_anchor["expected_relative_yaw_deg"])
        if yaw != float(destroyed_anchor["expected_relative_yaw_deg"]):
            raise RuntimeError("P13-H0 anchor yaw pairing mismatch")
        intact_row = state_data["intact"]["ticks"][int(intact_anchor["rgb_tick"])]
        destroyed_row = state_data["destroyed"]["ticks"][int(destroyed_anchor["rgb_tick"])]
        intact_rgb = np.asarray(Image.open(state_data["intact"]["session"] / intact_anchor["rgb_path"]).convert("RGB"), dtype=np.uint8)
        destroyed_rgb = np.asarray(Image.open(state_data["destroyed"]["session"] / destroyed_anchor["rgb_path"]).convert("RGB"), dtype=np.uint8)
        predicted, geometry = cube_mask(intact_row)
        observed, observed_meta = observed_component(intact_rgb, destroyed_rgb, predicted)
        center_error = None
        if geometry["center_xy"] and observed_meta["center_xy"]:
            center_error = float(np.linalg.norm(np.subtract(geometry["center_xy"], observed_meta["center_xy"])))
        expected_hit = ray_hits_target(intact_row)
        recorder_hit = intact_row["center_hit"].get("block_pos") == intact_row["tracked_voxel"]["block_pos"]
        row = {
            "yaw_deg": yaw, "predicted_visible": geometry["visible"],
            "observed_component_area": observed_meta["component_area"],
            "observed_overlap_px": observed_meta["overlap_px"],
            "projection_iou": iou(predicted, observed), "center_error_px": center_error,
            "predicted_bbox": geometry["bbox"], "observed_bbox": observed_meta["bbox"],
            "analytic_center_ray_hit": expected_hit, "recorder_center_ray_hit": recorder_hit,
            "center_ray_match": expected_hit == recorder_hit,
        }
        rows.append(row)
        tiles.append(overlay(intact_rgb, predicted, observed, f"yaw {yaw:+.0f} | IoU {row['projection_iou']:.3f}"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    width = 3
    strips = []
    for start in range(0, len(tiles), width):
        group = tiles[start:start + width]
        while len(group) < width:
            group.append(np.full_like(tiles[0], 255))
        strips.append(np.hstack(group))
    Image.fromarray(np.vstack(strips)).save(OUTPUT / "projection_vs_rgb_contact.png")
    visible = [row for row in rows if row["predicted_visible"]]
    invisible = [row for row in rows if not row["predicted_visible"]]
    y0 = next(row for row in rows if row["yaw_deg"] == 0.0)
    status_checks = {
        "yaw0_iou_ge_0p60": y0["projection_iou"] >= 0.60,
        "visible_mean_iou_ge_0p45": bool(visible) and float(np.mean([row["projection_iou"] for row in visible])) >= 0.45,
        "visible_mean_center_error_le_12px": bool(visible) and float(np.mean([row["center_error_px"] for row in visible if row["center_error_px"] is not None])) <= 12.0,
        "invisible_no_overlap_component": all(row["observed_overlap_px"] == 0 for row in invisible),
        "center_ray_matches_recorder": all(row["center_ray_match"] for row in rows),
    }
    result = {
        "protocol": "state_spine_p13h0_voxel_visibility_audit_v1", "development_only": True,
        "test_accessed": False, "oasis_called": False, "training_performed": False,
        "state_source": "recorded State Spine voxel/camera contract", "rgb_used_only_for_audit": True,
        "rows": rows,
        "aggregate": {
            "visible_anchor_count": len(visible), "invisible_anchor_count": len(invisible),
            "visible_mean_iou": float(np.mean([row["projection_iou"] for row in visible])) if visible else None,
            "visible_mean_center_error_px": float(np.mean([row["center_error_px"] for row in visible if row["center_error_px"] is not None])) if visible else None,
        },
        "checks": status_checks,
        "status": "PASS_VOXEL_VISIBILITY_GEOMETRY" if all(status_checks.values()) else "NO_GO_VOXEL_VISIBILITY_GEOMETRY",
        "artifact": "projection_vs_rgb_contact.png",
    }
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "aggregate": result["aggregate"], "checks": status_checks}, indent=2))


if __name__ == "__main__":
    main()
