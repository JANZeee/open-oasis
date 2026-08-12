#!/usr/bin/env python3
"""H12: independent reference/evaluation ground-interaction data pilot.

H11-r4 established a clean real-Minecraft ``intact -> destroyed -> placed``
State Spine contract.  It could not, however, support an independent visual
memory evaluation: the first destroyed RGB anchor was captured while breaking
particles were still visible, and source and score frames belonged to one
trajectory.  H12 deliberately collects *two* fresh world-reset runs of one
fixed scene:

* ``reference`` records only immutable version-keyed yaw anchors; and
* ``evaluation`` records interleaved yaw query views which must never enter a
  VAE cache, a reference bank, training, or model selection.

This script is intentionally a raw-data contract gate.  It never imports or
calls OASIS, the VAE, a Visual Coupler, or a reference sampler.  A passing pair
is merely permission to construct one later, predeclared causal map experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

import run_minecraft_pose_h11_ground_triplet_capture as h11
import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask, iou


ROOT = Path(__file__).resolve().parent
PROTOCOL = "state_spine_ground_reference_eval_h12_20260810"
COLLECTOR_IMPLEMENTATION_REVISION = 1
OUTPUT = ROOT / "outputs/state_spine_h12_reference_eval_pilot"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h12_reference_eval_pilot"

MAX_TICKS = 480
BREAK_TICK = 120
PLACE_TICK = 296
TARGET_POS = [8, -59, 16]
SURFACE_INTERVAL_TICKS = 14
SURFACE_PHASE_TICKS = 0
# Same-pose post-event checks are stricter than cross-session alignment: they
# specifically reject particle/rollback residue in an otherwise static view.
RGB_STABILITY_THRESHOLD = 0.02
PAIR_ALIGNMENT_THRESHOLD = 8.0 / 255.0
POSE_TOLERANCE_DEG = 0.25
MASK_IOU_THRESHOLD = 0.90

ROLES = ("reference", "evaluation")
ROLE_OFFSETS = {
    "reference": (-12.0, -6.0, 0.0, 6.0, 12.0),
    "evaluation": (-9.0, -3.0, 3.0, 9.0),
}
# Central frames are deliberately shared only for raw alignment QA.  They are
# never admissible reference anchors for the evaluation run.
CENTER_TICKS = {0: 14, 1: 168, 2: 350}
SWEEP_STARTS = {0: 22, 1: 176, 2: 358}
STABILITY_TICK_PAIRS = {0: (14, 16), 1: (168, 170), 2: (350, 352)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def source_scene() -> dict[str, Any]:
    """Return the sole fixed P4 scene used by this data-quality pilot."""
    source = json.loads(
        (ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text()
    )
    rows = [
        dict(row)
        for row in source["episodes"]
        if row["scene_id"] == "p4_t00"
        and row["trajectory_direction"] == "right"
        and row["split"] == "train"
    ]
    if len(rows) != 1:
        raise RuntimeError(f"H12 expected exactly one p4_t00/right Train row, got {len(rows)}")
    return rows[0]


def role_anchor_ticks(role: str) -> dict[int, tuple[int, ...]]:
    if role not in ROLE_OFFSETS:
        raise ValueError(f"unknown H12 role: {role}")
    # The Java schedule holds each offset for 12 ticks after a two-tick move.
    # Its midpoint is start + 6 + 14 * index; every midpoint lands on the
    # two-tick RGB cadence and the 14-tick surface-label cadence.
    return {
        version: tuple(
            SWEEP_STARTS[version] + 6 + SURFACE_INTERVAL_TICKS * index
            for index in range(len(ROLE_OFFSETS[role]))
        )
        for version in (0, 1, 2)
    }


def expected_episodes() -> list[dict[str, Any]]:
    source = source_scene()
    for key in (
        "status", "started_at_utc", "completed_at_utc", "gradle_exit_code",
        "session", "error", "source",
    ):
        source.pop(key, None)
    world_blueprint = canonical_sha256({
        "source_p4_blueprint_sha256": source["blueprint_sha256"],
        "protocol": PROTOCOL,
        "ground_target": True,
        "target_support": "minecraft:grass_block_top_face",
        "break_tick": BREAK_TICK,
        "place_tick": PLACE_TICK,
        "reference_and_evaluation_share_world_geometry": True,
    })
    scene_identity = {
        key: source[key]
        for key in (
            "scene_id", "split", "trajectory_direction", "layout_class",
            "layout_variant", "target_block_id", "target_eye_distance",
            "target_lateral_offset_m", "scene_seed",
        )
    }
    scene_contract = canonical_sha256({
        "protocol": PROTOCOL,
        "scene_identity": scene_identity,
        "world_blueprint_sha256": world_blueprint,
        "target_support": "minecraft:grass_block_top_face",
        "state_timing": {"break": BREAK_TICK, "place": PLACE_TICK},
        "target": TARGET_POS,
    })
    rows: list[dict[str, Any]] = []
    for role in ROLES:
        row = dict(source)
        anchors = role_anchor_ticks(role)
        all_declared_anchors = sorted({
            *CENTER_TICKS.values(),
            *(tick for ticks in anchors.values() for tick in ticks),
        })
        row.update({
            "episode_id": f"h12_{row['scene_id']}_right_{role}_break_place",
            "scenario": "correct_tool_break_place",
            "capture_role": role,
            "ground_target": True,
            "capture_scene_voxels": True,
            "scene_voxel_radius_xz": 16,
            "scene_voxel_half_height": 8,
            "scene_voxel_warmup_ticks": 6,
            "scene_voxel_anchor_ticks": all_declared_anchors,
            "capture_surface_roi": True,
            "surface_roi_interval_ticks": SURFACE_INTERVAL_TICKS,
            "surface_roi_phase_ticks": SURFACE_PHASE_TICKS,
            "surface_roi_minimum_stride": 4,
            "surface_roi_maximum_grid_side": 96,
            "anchor_ticks_by_version": {
                str(version): list(ticks) for version, ticks in anchors.items()
            },
            "center_calibration_ticks_by_version": {
                str(version): tick for version, tick in CENTER_TICKS.items()
            },
            "blueprint_sha256": world_blueprint,
            "scene_contract_sha256": scene_contract,
            "role_contract_sha256": canonical_sha256({
                "scene_contract_sha256": scene_contract,
                "role": role,
                "yaw_offsets_deg": ROLE_OFFSETS[role],
                "anchor_ticks_by_version": anchors,
                "center_calibration_ticks_by_version": CENTER_TICKS,
            }),
            "status": "PENDING",
        })
        rows.append(row)
    return rows


def initialize() -> dict[str, Any]:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": PROTOCOL,
            "collector_implementation_revision": COLLECTOR_IMPLEMENTATION_REVISION,
            "status": "IN_PROGRESS",
            "created_at_utc": now(),
            "scope": (
                "One fixed grounded scene with independent reference/evaluation "
                "sessions. Raw collection and integrity evaluation only; no "
                "OASIS, VAE, Visual Coupler, or reference-bank construction."
            ),
            "information_boundary": {
                "reference_role": (
                    "May become immutable RGB/latent bank input only after this "
                    "raw-data gate passes."
                ),
                "evaluation_role": (
                    "May be read only for raw-data quality/alignment checks in this "
                    "script; it must never be VAE-encoded, selected as a reference, "
                    "or used for training/checkpoint selection."
                ),
                "oasis_or_vae_called": False,
                "visual_coupler_training_performed": False,
                "reference_bank_built": False,
                "test_accessed": False,
            },
            "capture": {
                "max_ticks": MAX_TICKS,
                "rgb_interval_ticks": 2,
                "resolution": [640, 360],
                "break_tick": BREAK_TICK,
                "place_tick": PLACE_TICK,
                "post_event_settle_ticks_minimum": 48,
                "reference_yaw_offsets_deg": list(ROLE_OFFSETS["reference"]),
                "evaluation_yaw_offsets_deg": list(ROLE_OFFSETS["evaluation"]),
                "surface_roi": {
                    "enabled": True,
                    "interval_ticks": SURFACE_INTERVAL_TICKS,
                    "phase_ticks": SURFACE_PHASE_TICKS,
                    "full_depth_enabled": False,
                },
            },
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    identity_keys = (
        "episode_id", "scene_id", "split", "scenario", "capture_role",
        "trajectory_direction", "layout_class", "layout_variant", "target_block_id",
        "target_eye_distance", "target_lateral_offset_m", "scene_seed",
        "blueprint_sha256", "scene_contract_sha256", "role_contract_sha256",
        "scene_voxel_anchor_ticks", "anchor_ticks_by_version",
        "center_calibration_ticks_by_version",
    )
    if (plan.get("protocol") != PROTOCOL
            or plan.get("collector_implementation_revision") != COLLECTOR_IMPLEMENTATION_REVISION
            or [{key: row[key] for key in identity_keys} for row in plan["episodes"]]
            != [{key: row[key] for key in identity_keys} for row in expected]):
        raise RuntimeError("H12 plan identity changed; create a new namespace for a repair")
    return plan


def rgb_paths(session: Path) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for item in h11.load_jsonl(session / "rgb.jsonl"):
        tick = int(item["latest_tick_index"])
        if tick in paths:
            raise RuntimeError(f"duplicate H12 RGB tick {tick}")
        paths[tick] = session / item["path"]
    return paths


def exact_rgb(session: Path, tick: int, cache: dict[int, Path] | None = None) -> np.ndarray:
    path = (cache or rgb_paths(session)).get(tick)
    if path is None:
        raise RuntimeError(f"missing exact H12 RGB at tick {tick}")
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def normalized_roi_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    selector = mask > 0
    if not np.any(selector):
        raise RuntimeError("H12 analytic target aperture is empty")
    return float(np.mean(np.abs(
        left.astype(np.float32)[selector] - right.astype(np.float32)[selector]
    )) / 255.0)


def expected_break_tool(target_block_id: str) -> str:
    return h11.expected_break_tool(target_block_id)


def _event_rows(ticks: list[dict[str, Any]]) -> tuple[list[tuple[int, str]], list[tuple[Any, ...]]]:
    events: list[tuple[int, str]] = []
    payloads: list[tuple[Any, ...]] = []
    for tick in ticks:
        for event in tick["tracked_voxel"]["events"]:
            events.append((int(tick["index"]), event["type"]))
            payloads.append((
                int(tick["index"]), event["type"], event.get("from_block_id"),
                event.get("to_block_id"), event.get("version"),
            ))
    return events, payloads


def _anchor_checks(
        row: dict[str, Any], ticks: list[dict[str, Any]], session: Path,
) -> tuple[dict[str, bool], dict[str, Any], dict[tuple[int, int], Path]]:
    role = row["capture_role"]
    anchors = h11._anchor_paths(session)
    anchor_checks: dict[str, bool] = {}
    pose_metrics: dict[str, Any] = {}
    for version in (0, 1, 2):
        center_tick = int(row["center_calibration_ticks_by_version"][str(version)])
        center = h11._tick_by_index(ticks, center_tick)
        declared = [center_tick, *row["anchor_ticks_by_version"][str(version)]]
        expected_offsets = [0.0, *ROLE_OFFSETS[role]]
        for tick, expected_offset in zip(declared, expected_offsets, strict=True):
            anchor = anchors.get((version, int(tick)))
            name = f"v{version}_t{tick}"
            valid = anchor is not None
            if valid:
                payload = json.loads(anchor.read_text())
                valid = (
                    payload.get("capture_kind") == "declared_stable_anchor"
                    and int(payload.get("captured_tick_index", -1)) == int(tick)
                    and int(payload.get("tracked_object_version", -1)) == version
                )
            current = h11._tick_by_index(ticks, int(tick))
            yaw_delta = h11.wrapped_yaw_delta(
                float(current["player"]["yaw_deg"]), float(center["player"]["yaw_deg"])
            )
            position_delta = float(np.linalg.norm(
                np.asarray(current["player"]["eye_position"], dtype=np.float64)
                - np.asarray(center["player"]["eye_position"], dtype=np.float64)
            ))
            pitch_delta = abs(float(current["player"]["pitch_deg"])
                              - float(center["player"]["pitch_deg"]))
            expected_present = version != 1
            pose_ok = (
                abs(yaw_delta - float(expected_offset)) <= POSE_TOLERANCE_DEG
                and position_delta <= 1.0e-4
                and pitch_delta <= POSE_TOLERANCE_DEG
                and bool(current["tracked_voxel"]["present"]) is expected_present
                and int(current["tracked_voxel"]["object_lifecycle_version"]) == version
            )
            anchor_checks[f"declared_anchor_{name}"] = bool(valid and pose_ok)
            pose_metrics[name] = {
                "expected_yaw_offset_deg": float(expected_offset),
                "observed_yaw_offset_deg": yaw_delta,
                "position_delta_m": position_delta,
                "pitch_delta_deg": pitch_delta,
                "version": int(current["tracked_voxel"]["object_lifecycle_version"]),
                "present": bool(current["tracked_voxel"]["present"]),
            }
    return anchor_checks, pose_metrics, anchors


def validate_row(row: dict[str, Any]) -> dict[str, Any]:
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = h11.load_jsonl(session / "ticks.jsonl")
    rgb = h11.load_jsonl(session / "rgb.jsonl")
    labels = h11.load_jsonl(session / "surface_roi.jsonl")
    events, event_payloads = _event_rows(ticks)
    attacks = [int(tick["index"]) for tick in ticks if tick["input_state"]["attack"]]
    uses = [int(tick["index"]) for tick in ticks if tick["input_state"]["use"]]
    spine = h11.replay_state_spine(ticks)
    break_row = h11._tick_by_index(ticks, BREAK_TICK)
    place_row = h11._tick_by_index(ticks, PLACE_TICK)
    break_receipt = break_row.get("interaction_receipt", {})
    place_receipt = place_row.get("interaction_receipt", {})
    anchor_checks, pose_metrics, anchors = _anchor_checks(row, ticks, session)

    required_paths = {
        version: anchors.get((version, CENTER_TICKS[version])) for version in (0, 1, 2)
    }
    if any(path is None for path in required_paths.values()):
        raise RuntimeError("H12 missing central lifecycle sidecar")
    v0_to_v1 = h11._anchor_delta(required_paths[0], required_paths[1])
    v1_to_v2 = h11._anchor_delta(required_paths[1], required_paths[2])
    expected_v0_to_v1 = [{
        "block_pos": TARGET_POS,
        "from_block_id": row["target_block_id"],
        "to_block_id": "minecraft:air",
    }]
    expected_v1_to_v2 = [{
        "block_pos": TARGET_POS,
        "from_block_id": "minecraft:air",
        "to_block_id": row["target_block_id"],
    }]

    rgb_by_tick = rgb_paths(session)
    stability: dict[str, float] = {}
    stability_ok = True
    for version, (before_tick, after_tick) in STABILITY_TICK_PAIRS.items():
        before = exact_rgb(session, before_tick, rgb_by_tick)
        after = exact_rgb(session, after_tick, rgb_by_tick)
        mask, geometry = cube_mask(h11._tick_by_index(ticks, after_tick))
        if not geometry["visible"]:
            raise RuntimeError(f"H12 v{version} stability aperture is not visible")
        value = normalized_roi_mae(before, after, mask)
        stability[f"v{version}_roi_temporal_mae"] = value
        stability_ok &= value <= RGB_STABILITY_THRESHOLD

    label_ticks = {int(item["latest_tick_index"]) for item in labels}
    declared_ticks = {
        int(tick) for ticks_by_version in row["anchor_ticks_by_version"].values()
        for tick in ticks_by_version
    }
    anchor_camera_sources = {
        h11._tick_by_index(ticks, tick).get("camera_command", {}).get("source")
        for tick in {
            *declared_ticks,
            *(int(tick) for tick in row["center_calibration_ticks_by_version"].values()),
        }
    }
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_v2": manifest.get("schema_version") == 2,
        "protocol": manifest.get("controlled_protocol") == PROTOCOL,
        "capture_role": manifest.get("controlled_capture_role") == row["capture_role"],
        "scene_id": manifest.get("controlled_scene_id") == row["scene_id"],
        "scene_contract": (
            manifest.get("controlled_scene_contract_sha256") == row["scene_contract_sha256"]
        ),
        "ticks_exact": len(ticks) == MAX_TICKS,
        "no_paused_ticks": all(not bool(tick.get("paused", False)) for tick in ticks),
        "rgb_sufficient": len(rgb) >= MAX_TICKS // 2 - 2 and manifest.get("rgb_drop_records") == 0,
        "rgb_covers_all_declared_yaw_anchors": declared_ticks.issubset(rgb_by_tick),
        "surface_roi_enabled": manifest.get("surface_roi_capture_enabled") is True,
        "full_depth_disabled": manifest.get("depth_capture_enabled") is False,
        "surface_labels_cover_all_declared_yaw_anchors": declared_ticks.issubset(label_ticks),
        "anchor_camera_command_source": anchor_camera_sources == {
            f"scenario_runner_h12_{row['capture_role']}_interleaved_multiview"
        },
        "raw_recorder_schema_v3": all(
            tick["tracked_voxel"].get("state_semantics_version") == 3 for tick in ticks
        ),
        "engine_events": events == [
            (BREAK_TICK, "block_destroyed"), (PLACE_TICK, "block_placed")
        ],
        "event_payloads": event_payloads == [
            (BREAK_TICK, "block_destroyed", row["target_block_id"], "minecraft:air", 1),
            (PLACE_TICK, "block_placed", "minecraft:air", row["target_block_id"], 2),
        ],
        "recorded_attack": attacks == [BREAK_TICK, BREAK_TICK + 1, BREAK_TICK + 2],
        "recorded_use": uses == [PLACE_TICK],
        "post_event_lifecycle_versions": (
            break_row["tracked_voxel"].get("engine_transition_revision") == 1
            and break_row["tracked_voxel"].get("object_lifecycle_version") == 1
            and place_row["tracked_voxel"].get("engine_transition_revision") == 2
            and place_row["tracked_voxel"].get("object_lifecycle_version") == 2
        ),
        "break_receipt": (
            break_receipt.get("kind") == "attack"
            and break_receipt.get("pre_center_hit", {}).get("block_pos") == TARGET_POS
            and break_receipt.get("target_present_before") is True
            and break_receipt.get("selected_hotbar_slot") == 1
            and break_receipt.get("selected_item_id") == expected_break_tool(
                row["target_block_id"])
        ),
        "place_receipt": (
            place_receipt.get("kind") == "use"
            and place_receipt.get("pre_center_hit", {}).get("block_pos") == [8, -60, 16]
            and place_receipt.get("pre_center_hit", {}).get("face") == "up"
            and place_receipt.get("pre_center_hit", {}).get("block_id") == "minecraft:grass_block"
            and place_receipt.get("target_present_before") is False
            and place_receipt.get("selected_hotbar_slot") == 2
            and place_receipt.get("selected_item_id") == row["target_block_id"]
            and int(place_receipt.get("selected_item_count", 0)) >= 1
        ),
        "single_target_destroy_voxel_delta": v0_to_v1 == expected_v0_to_v1,
        "single_target_place_voxel_delta": v1_to_v2 == expected_v1_to_v2,
        "state_spine_final": spine == {
            "present": True, "inventory": 0, "lifecycle": 2,
            "events": [(BREAK_TICK, "block_destroyed"), (PLACE_TICK, "block_placed")],
        },
        "replay_20x_identical": len({
            json.dumps(h11.replay_state_spine(ticks), sort_keys=True) for _ in range(20)
        }) == 1,
        "post_event_particle_stability": stability_ok,
        **anchor_checks,
    }
    return {
        "episode": row["episode_id"],
        "role": row["capture_role"],
        "session": row["session"],
        "pass": all(checks.values()),
        "checks": checks,
        "state_spine": spine,
        "particle_stability": stability,
        "anchor_pose_metrics": pose_metrics,
        "scene_voxel_deltas": {"v0_to_v1": v0_to_v1, "v1_to_v2": v1_to_v2},
        "surface_label_ticks": sorted(label_ticks),
    }


def validate_pair(reference: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    reference_session = ROOT / reference["session"]
    evaluation_session = ROOT / evaluation["session"]
    reference_manifest = json.loads((reference_session / "manifest.json").read_text())
    evaluation_manifest = json.loads((evaluation_session / "manifest.json").read_text())
    reference_ticks = h11.load_jsonl(reference_session / "ticks.jsonl")
    evaluation_ticks = h11.load_jsonl(evaluation_session / "ticks.jsonl")
    reference_rgb = rgb_paths(reference_session)
    evaluation_rgb = rgb_paths(evaluation_session)
    rows: list[dict[str, Any]] = []
    for version, tick in CENTER_TICKS.items():
        ref_frame = exact_rgb(reference_session, tick, reference_rgb)
        eval_frame = exact_rgb(evaluation_session, tick, evaluation_rgb)
        ref_mask, ref_geometry = cube_mask(h11._tick_by_index(reference_ticks, tick))
        eval_mask, eval_geometry = cube_mask(h11._tick_by_index(evaluation_ticks, tick))
        if not ref_geometry["visible"] or not eval_geometry["visible"]:
            raise RuntimeError(f"H12 pair v{version} central target aperture is invisible")
        # Use the union to make a slight projection mismatch visible in the
        # raw image-alignment metric rather than quietly masking it away.
        union = np.maximum(ref_mask, eval_mask)
        rows.append({
            "version": version,
            "tick": tick,
            "full_frame_mae": float(np.mean(np.abs(
                ref_frame.astype(np.float32) - eval_frame.astype(np.float32)
            )) / 255.0),
            "roi_mae": normalized_roi_mae(ref_frame, eval_frame, union),
            "target_mask_iou": iou(ref_mask, eval_mask),
        })
    same_fingerprint = all(
        reference_manifest.get(key) == evaluation_manifest.get(key)
        for key in (
            "controlled_scene_id", "controlled_layout_class", "controlled_layout_variant",
            "controlled_scene_seed", "controlled_target_block_id",
            "controlled_target_block_pos", "controlled_target_eye_distance",
            "controlled_target_lateral_offset_m", "controlled_arena_context_fingerprint_sha256",
            "controlled_initial_scene_fingerprint_sha256",
        )
    )
    checks = {
        "same_scene_contract": reference["scene_contract_sha256"] == evaluation["scene_contract_sha256"],
        "same_raw_world_fingerprint": same_fingerprint,
        "all_center_full_frame_mae_le_8_over_255": all(
            item["full_frame_mae"] <= PAIR_ALIGNMENT_THRESHOLD for item in rows
        ),
        "all_center_alignment_mae_le_8_over_255": all(
            item["roi_mae"] <= PAIR_ALIGNMENT_THRESHOLD for item in rows
        ),
        "all_target_mask_iou_ge_0p90": all(
            item["target_mask_iou"] >= MASK_IOU_THRESHOLD for item in rows
        ),
        "roles_are_disjoint_sessions": reference["session"] != evaluation["session"],
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "matched_pose_alignment": rows,
        "information_boundary": {
            "evaluation_rgb_read_only_for_raw_alignment_audit": True,
            "evaluation_rgb_vae_encoded": False,
            "evaluation_rgb_used_for_reference_selection": False,
            "evaluation_rgb_used_for_training_or_checkpoint_selection": False,
            "reference_bank_built": False,
            "oasis_or_vae_called": False,
        },
    }


def make_contact(reference: dict[str, Any], evaluation: dict[str, Any]) -> None:
    """Save a compact raw-data visual audit, not a generated-world result."""
    selections = [
        ("R v0 centre", reference, CENTER_TICKS[0]),
        ("E v0 centre", evaluation, CENTER_TICKS[0]),
        ("R v1 centre", reference, CENTER_TICKS[1]),
        ("E v1 centre", evaluation, CENTER_TICKS[1]),
        ("R v2 centre", reference, CENTER_TICKS[2]),
        ("E v2 centre", evaluation, CENTER_TICKS[2]),
        ("R v1 +12", reference, role_anchor_ticks("reference")[1][-1]),
        ("E v1 +9", evaluation, role_anchor_ticks("evaluation")[1][-1]),
    ]
    tiles: list[Image.Image] = []
    rgb_cache: dict[Path, dict[int, Path]] = {}
    for label, row, tick in selections:
        session = ROOT / row["session"]
        cache = rgb_cache.setdefault(session, rgb_paths(session))
        image = Image.fromarray(exact_rgb(session, tick, cache)).resize((256, 144))
        tile = Image.new("RGB", (256, 166), "white")
        tile.paste(image, (0, 22))
        ImageDraw.Draw(tile).text((4, 5), f"{label} | t{tick}", fill="black")
        tiles.append(tile)
    rows = [tiles[:4], tiles[4:]]
    Image.new("RGB", (1, 1), "white")
    canvas = Image.new("RGB", (256 * 4, 166 * 2), "white")
    for row_index, tile_row in enumerate(rows):
        for column_index, tile in enumerate(tile_row):
            canvas.paste(tile, (256 * column_index, 166 * row_index))
    canvas.save(OUTPUT / "h12_reference_eval_raw_contact.png")


def run_one(plan: dict[str, Any], row: dict[str, Any], validate_existing: bool) -> dict[str, Any]:
    if not validate_existing and row.get("status") == "PENDING":
        p9.run_episode(plan, row)
    elif row.get("status") not in {"CAPTURED", "PASS"}:
        raise RuntimeError(
            f"cannot validate/capture H12 {row['episode_id']} from {row.get('status')}")
    if "session" not in row:
        raise RuntimeError(f"H12 row is missing session: {row['episode_id']}")
    try:
        report = validate_row(row)
    except (KeyError, RuntimeError, ValueError, OSError) as error:
        row["status"] = "INVALID_CAPTURE"
        row["error"] = f"{type(error).__name__}: {error}"
        write_json(PLAN_PATH, plan)
        raise
    row["status"] = "PASS" if report["pass"] else "FAIL"
    row["validated_at_utc"] = now()
    write_json(PLAN_PATH, plan)
    if not report["pass"]:
        raise RuntimeError(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=(*ROLES, "both"), default="both")
    parser.add_argument("--validate-existing", action="store_true")
    args = parser.parse_args()
    plan = initialize()
    # `runClient` consumes a remapped client build. Compile it before any
    # capture so a stale Java schedule cannot masquerade as an H12 result.
    subprocess.run(
        [str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
        cwd=p4.core.MOD_DIR,
        check=True,
    )
    p4.PROTOCOL = PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = (
        OUTPUT, PLAN_PATH, NAMESPACE, MAX_TICKS)
    selected_roles = ROLES if args.role == "both" else (args.role,)
    rows = {row["capture_role"]: row for row in plan["episodes"]}
    reports: dict[str, dict[str, Any]] = {}
    for role in selected_roles:
        reports[role] = run_one(plan, rows[role], args.validate_existing)

    pair_report = None
    if all(row.get("status") == "PASS" for row in rows.values()):
        pair_report = validate_pair(rows["reference"], rows["evaluation"])
        plan["pair_raw_data_quality"] = pair_report
        plan["status"] = (
            "PASS_H12_INDEPENDENT_REFERENCE_EVAL_DATA_PILOT"
            if pair_report["pass"] else "NO_GO_H12_REFERENCE_EVAL_ALIGNMENT"
        )
        write_json(PLAN_PATH, plan)
        make_contact(rows["reference"], rows["evaluation"])
        if not pair_report["pass"]:
            write_json(OUTPUT / "report.json", {
                "protocol": PROTOCOL,
                "status": plan["status"],
                "reports": reports,
                "pair_raw_data_quality": pair_report,
            })
            raise RuntimeError(json.dumps(pair_report, indent=2))

    status = (
        "PASS_H12_INDEPENDENT_REFERENCE_EVAL_DATA_PILOT"
        if pair_report is not None and pair_report["pass"]
        else f"PASS_H12_{args.role.upper()}_RAW_CAPTURE"
    )
    result = {
        "protocol": PROTOCOL,
        "status": status,
        "scope": "Raw-data integrity and independent-reference/evaluation separation only.",
        "oasis_or_vae_called": False,
        "visual_coupler_training_performed": False,
        "reference_bank_built": False,
        "test_accessed": False,
        "reports": reports,
        "pair_raw_data_quality": pair_report,
        "artifacts": {
            "plan": "plan.json",
            "raw_contact": (
                "h12_reference_eval_raw_contact.png" if pair_report is not None else None
            ),
        },
    }
    write_json(OUTPUT / "report.json", result)
    print(json.dumps({"status": status, "roles": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
