#!/usr/bin/env python3
"""H15 raw data capture and validation for boundary-residual training.

This is deliberately *only* a real-Minecraft raw-data contract.  It collects
three fresh Train reference/query (RQ) sessions and one fresh Dev reference /
evaluation (R/E) world-reset pair for the H15 reference-conditioned boundary
residual Visual Coupler experiment.  It never imports OASIS, the VAE, a
Visual Coupler, a latent cache, or a sampler.

The important split rule is intentionally enforced here rather than deferred
to a later cache builder:

* Train has one ``train`` session per new scene.  Its source and supervised
  query yaw anchors live in the same Train-only recording.
* Dev has independent ``reference`` and ``evaluation`` sessions with the
  same new world contract.  Dev-E RGB is opened only by explicit raw-data
  validation, never by planning or Train capture.
* No H12 session and no Test asset is read by this script.

Run modes are fail-closed.  The default ``--phase plan`` only writes/checks
the immutable plan; it never starts Minecraft.  ``train`` and ``dev`` compile
the client before launching the corresponding pending captures.  ``validate``
never launches Minecraft and requires existing captured sessions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

import run_minecraft_pose_h11_ground_triplet_capture as h11
import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask, iou


ROOT = Path(__file__).resolve().parent
PROTOCOL = "state_spine_boundary_residual_h15_20260811"
# Revision 2 corrects the H15 Train v1 yaw-grid phase.  Revision 1's 246 +
# 14k anchors were deliberately rejected because they missed the 14-tick
# surface-ROI labels.  The migration in ``initialize`` keeps that session
# immutable under ``superseded_attempts`` and creates a fresh PENDING row.
COLLECTOR_IMPLEMENTATION_REVISION = 2
NAMESPACE = "state_spine_boundary_residual_h15_20260811"
OUTPUT = ROOT / "outputs/state_spine_h15_boundary_residual_capture"
PLAN_PATH = OUTPUT / "plan.json"
REPORT_PATH = OUTPUT / "report.json"

# H15 Train is intentionally longer than H12: it leaves >=48 settled ticks
# after each real engine event before beginning the v1/v2 yaw grid.  Dev uses
# the proven H12 R/E timing but shares the same recorder budget for a simple,
# auditable contract.
MAX_TICKS = 640
TARGET_POS = [8, -59, 16]
SURFACE_INTERVAL_TICKS = 14
SURFACE_PHASE_TICKS = 0
RGB_STABILITY_THRESHOLD = 0.02
PAIR_ALIGNMENT_THRESHOLD = 8.0 / 255.0
POSE_TOLERANCE_DEG = 0.25
POSITION_TOLERANCE_M = 1.0e-4
MASK_IOU_THRESHOLD = 0.90

TRAIN_ROLE = "train"
DEV_ROLES = ("reference", "evaluation")
ALL_ROLES = (TRAIN_ROLE, *DEV_ROLES)

TRAIN_YAWS = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0)
TRAIN_SOURCE_INDICES = (0, 2, 4, 6, 8)
TRAIN_QUERY_INDICES = (1, 3, 5, 7)
DEV_YAWS = {
    "reference": (-12.0, -6.0, 0.0, 6.0, 12.0),
    "evaluation": (-9.0, -3.0, 3.0, 9.0),
}

# These are new H15 scene identities and fresh seeds.  They reuse only the
# stable *geometry family* of the recorder, not historical RGB/latent data.
# Each new seed flips the P4 template parity, so its actual world fingerprint
# is distinct from its closest old P4 layout.  The three Train materials are
# deliberately one dirt, one oak log, and one stone scene.
TRAIN_SCENES: tuple[dict[str, Any], ...] = (
    {
        "scene_id": "h15_tr_dirt_rq",
        "source_geometry_family": "p4_t03_natural_ridge",
        "layout_class": "natural_ridge",
        "layout_variant": 3,
        "target_block_id": "minecraft:dirt",
        "target_eye_distance": 4.0,
        "target_lateral_offset_m": 0.0,
        "scene_seed": 2026081102,
    },
    {
        "scene_id": "h15_tr_oak_log_rq",
        "source_geometry_family": "p4_t04_natural_grove",
        "layout_class": "natural_grove",
        "layout_variant": 4,
        "target_block_id": "minecraft:oak_log",
        "target_eye_distance": 3.4,
        "target_lateral_offset_m": -0.4,
        "scene_seed": 2026081103,
    },
    {
        "scene_id": "h15_tr_stone_rq",
        "source_geometry_family": "p4_t05_natural_ridge",
        "layout_class": "natural_ridge",
        "layout_variant": 5,
        "target_block_id": "minecraft:stone",
        "target_eye_distance": 3.6,
        "target_lateral_offset_m": 0.4,
        "scene_seed": 2026081104,
    },
)

# Dev is a separate fresh H15 contract, not H12 p4_t00 and not a sealed Test
# scene.  Its R/E runs differ only by the declared camera role.
DEV_SCENE: dict[str, Any] = {
    "scene_id": "h15_dev_stone_re",
    "source_geometry_family": "p4_d00_natural_grove",
    "layout_class": "natural_grove",
    "layout_variant": 6,
    "target_block_id": "minecraft:stone",
    "target_eye_distance": 3.0,
    "target_lateral_offset_m": -0.4,
    "scene_seed": 2026081105,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def event_ticks(role: str) -> tuple[int, int]:
    if role == TRAIN_ROLE:
        return 180, 410
    if role in DEV_ROLES:
        return 120, 296
    raise ValueError(f"unknown H15 capture role: {role}")


def source_yaw_ticks_by_version() -> dict[int, tuple[int, ...]]:
    """H15 Train source holds: [-12,-6,0,+6,+12] in each lifecycle state."""
    # Every midpoint is divisible by 14, matching the CPU surface-ROI
    # recorder cadence.  In particular v1 starts at 246 (not 240) so its
    # source/query supervision has authoritative surface labels too.
    starts = {0: 22, 1: 246, 2: 470}
    return {
        version: tuple(starts[version] + 6 + 14 * index for index in TRAIN_SOURCE_INDICES)
        for version in (0, 1, 2)
    }


def query_yaw_ticks_by_version() -> dict[int, tuple[int, ...]]:
    """H15 Train supervised query holds: [-9,-3,+3,+9]."""
    starts = {0: 22, 1: 246, 2: 470}
    return {
        version: tuple(starts[version] + 6 + 14 * index for index in TRAIN_QUERY_INDICES)
        for version in (0, 1, 2)
    }


def all_train_yaw_ticks_by_version() -> dict[int, tuple[int, ...]]:
    starts = {0: 22, 1: 246, 2: 470}
    return {
        version: tuple(starts[version] + 6 + 14 * index for index in range(len(TRAIN_YAWS)))
        for version in (0, 1, 2)
    }


def dev_anchor_ticks_by_version(role: str) -> dict[int, tuple[int, ...]]:
    if role not in DEV_ROLES:
        raise ValueError(f"not an H15 Dev role: {role}")
    starts = {0: 22, 1: 176, 2: 358}
    return {
        version: tuple(starts[version] + 6 + 14 * index
                       for index in range(len(DEV_YAWS[role])))
        for version in (0, 1, 2)
    }


def center_ticks_by_version(role: str) -> dict[int, int]:
    if role == TRAIN_ROLE:
        # 0 degree is index 4 in every H15 Train nine-yaw grid.
        return {0: 84, 1: 308, 2: 532}
    if role in DEV_ROLES:
        # These are H12-style same-pose calibration frames, separate from the
        # R/E grids and used only for raw world-reset alignment QA.
        return {0: 14, 1: 168, 2: 350}
    raise ValueError(f"unknown H15 capture role: {role}")


def stability_tick_pairs(role: str) -> dict[int, tuple[int, int]]:
    centers = center_ticks_by_version(role)
    return {version: (tick, tick + 2) for version, tick in centers.items()}


def expected_yaw_anchors(role: str) -> dict[int, list[dict[str, Any]]]:
    """Return timing/semantic partitions without reading any capture asset."""
    if role == TRAIN_ROLE:
        all_ticks = all_train_yaw_ticks_by_version()
        result: dict[int, list[dict[str, Any]]] = {}
        for version in (0, 1, 2):
            result[version] = [
                {
                    "tick": all_ticks[version][index],
                    "yaw_offset_deg": TRAIN_YAWS[index],
                    "partition": (
                        "source" if index in TRAIN_SOURCE_INDICES else "query"
                    ),
                }
                for index in range(len(TRAIN_YAWS))
            ]
        return result
    if role in DEV_ROLES:
        ticks = dev_anchor_ticks_by_version(role)
        return {
            version: [
                {
                    "tick": ticks[version][index],
                    "yaw_offset_deg": DEV_YAWS[role][index],
                    "partition": "reference" if role == "reference" else "evaluation_query",
                }
                for index in range(len(DEV_YAWS[role]))
            ]
            for version in (0, 1, 2)
        }
    raise ValueError(f"unknown H15 capture role: {role}")


def _serializable_anchor_table(role: str) -> dict[str, list[dict[str, Any]]]:
    return {
        str(version): expected_yaw_anchors(role)[version]
        for version in (0, 1, 2)
    }


def _scene_blueprint(scene: dict[str, Any]) -> str:
    return canonical_sha256({
        "generator": "ScenarioRunner.applyV7Arena.h15_boundary_residual",
        "protocol": PROTOCOL,
        "scene_id": scene["scene_id"],
        "layout_class": scene["layout_class"],
        "layout_variant": scene["layout_variant"],
        "scene_seed": scene["scene_seed"],
        "target_block_id": scene["target_block_id"],
        "target_support": "minecraft:grass_block_top_face",
        "target": TARGET_POS,
    })


def _scene_contract(scene: dict[str, Any], blueprint_sha256: str) -> str:
    return canonical_sha256({
        "protocol": PROTOCOL,
        "scene": scene,
        "target": TARGET_POS,
        "target_support": "minecraft:grass_block_top_face",
        "world_blueprint_sha256": blueprint_sha256,
        "event_timing_by_role": {
            role: {"break_tick": event_ticks(role)[0], "place_tick": event_ticks(role)[1]}
            for role in ALL_ROLES
        },
    })


def _episode(scene: dict[str, Any], role: str, split: str) -> dict[str, Any]:
    break_tick, place_tick = event_ticks(role)
    yaw_table = expected_yaw_anchors(role)
    centers = center_ticks_by_version(role)
    declared_anchor_ticks = sorted({
        *(entry["tick"] for anchors in yaw_table.values() for entry in anchors),
        *centers.values(),
    })
    blueprint_sha256 = _scene_blueprint(scene)
    scene_contract_sha256 = _scene_contract(scene, blueprint_sha256)
    role_contract_sha256 = canonical_sha256({
        "protocol": PROTOCOL,
        "scene_contract_sha256": scene_contract_sha256,
        "capture_role": role,
        "split": split,
        "max_ticks": MAX_TICKS,
        "break_tick": break_tick,
        "place_tick": place_tick,
        "yaw_anchor_table": yaw_table,
        "center_calibration_ticks": centers,
        "surface_roi_interval_ticks": SURFACE_INTERVAL_TICKS,
    })
    row: dict[str, Any] = {
        "episode_id": f"h15_{scene['scene_id']}_{role}_break_place",
        "scene_id": scene["scene_id"],
        "source_geometry_family": scene["source_geometry_family"],
        "split": split,
        "scenario": "correct_tool_break_place",
        "capture_role": role,
        "trajectory_direction": "right",
        "layout_class": scene["layout_class"],
        "layout_variant": scene["layout_variant"],
        "target_block_id": scene["target_block_id"],
        "target_eye_distance": scene["target_eye_distance"],
        "target_lateral_offset_m": scene["target_lateral_offset_m"],
        "scene_seed": scene["scene_seed"],
        "blueprint_sha256": blueprint_sha256,
        "scene_contract_sha256": scene_contract_sha256,
        "role_contract_sha256": role_contract_sha256,
        "ground_target": True,
        "target_support": "minecraft:grass_block_top_face",
        "capture_scene_voxels": True,
        "scene_voxel_radius_xz": 16,
        "scene_voxel_half_height": 8,
        "scene_voxel_warmup_ticks": 6,
        "scene_voxel_anchor_ticks": declared_anchor_ticks,
        "capture_surface_roi": True,
        "surface_roi_interval_ticks": SURFACE_INTERVAL_TICKS,
        "surface_roi_phase_ticks": SURFACE_PHASE_TICKS,
        "surface_roi_minimum_stride": 4,
        "surface_roi_maximum_grid_side": 96,
        "break_tick": break_tick,
        "place_tick": place_tick,
        "post_event_settle_ticks_minimum": 48,
        "yaw_anchor_table": _serializable_anchor_table(role),
        "center_calibration_ticks_by_version": {
            str(version): tick for version, tick in centers.items()
        },
        "stability_tick_pairs_by_version": {
            str(version): list(pair) for version, pair in stability_tick_pairs(role).items()
        },
        "status": "PENDING",
    }
    if role == TRAIN_ROLE:
        row["training_pair_policy"] = {
            "source_yaw_offsets_deg": [-12.0, -6.0, 0.0, 6.0, 12.0],
            "query_yaw_offsets_deg": [-9.0, -3.0, 3.0, 9.0],
            "source_ticks_by_version": {
                str(version): list(ticks)
                for version, ticks in source_yaw_ticks_by_version().items()
            },
            "query_ticks_by_version": {
                str(version): list(ticks)
                for version, ticks in query_yaw_ticks_by_version().items()
            },
            "allowed_use": "Train-only VAE cache, reference source, RGB supervision, training",
        }
    else:
        row["development_information_boundary"] = {
            "reference": (
                "May become a versioned Dev-R reference bank only after raw QA. "
                "It is not a training RGB target."
            ),
            "evaluation": (
                "Dev-E RGB may be opened only after outputs are written by a future "
                "frozen-checkpoint evaluation; it must never be VAE-encoded, cached, "
                "selected as a reference, or used for training/checkpoint selection."
            ),
        }
    return row


def expected_episodes() -> list[dict[str, Any]]:
    rows = [_episode(scene, TRAIN_ROLE, "train") for scene in TRAIN_SCENES]
    rows.extend(_episode(DEV_SCENE, role, "dev") for role in DEV_ROLES)
    if len(rows) != 5:
        raise RuntimeError("H15 must contain exactly 3 Train RQ + 1 Dev R/E pair")
    if {row["target_block_id"] for row in rows if row["split"] == "train"} != {
        "minecraft:dirt", "minecraft:oak_log", "minecraft:stone"
    }:
        raise RuntimeError("H15 Train material contract changed")
    return rows


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "episode_id", "scene_id", "source_geometry_family", "split", "scenario",
        "capture_role", "trajectory_direction", "layout_class", "layout_variant",
        "target_block_id", "target_eye_distance", "target_lateral_offset_m", "scene_seed",
        "blueprint_sha256", "scene_contract_sha256", "role_contract_sha256", "ground_target",
        "target_support", "capture_scene_voxels", "scene_voxel_radius_xz",
        "scene_voxel_half_height", "scene_voxel_warmup_ticks", "scene_voxel_anchor_ticks",
        "capture_surface_roi", "surface_roi_interval_ticks", "surface_roi_phase_ticks",
        "surface_roi_minimum_stride", "surface_roi_maximum_grid_side", "break_tick",
        "place_tick", "post_event_settle_ticks_minimum", "yaw_anchor_table",
        "center_calibration_ticks_by_version", "stability_tick_pairs_by_version",
    )
    result = {key: row[key] for key in keys}
    if row["capture_role"] == TRAIN_ROLE:
        result["training_pair_policy"] = row["training_pair_policy"]
    else:
        result["development_information_boundary"] = row["development_information_boundary"]
    return result


def initialize() -> dict[str, Any]:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": PROTOCOL,
            "collector_implementation_revision": COLLECTOR_IMPLEMENTATION_REVISION,
            "status": "PLANNED_H15_RAW_CAPTURE",
            "created_at_utc": now(),
            "scope": (
                "H15 raw real-Minecraft capture only: three new Train RQ scenes and "
                "one new Dev R/E pair for reference-conditioned local boundary-residual "
                "training. No model, VAE, latent cache, sampler, or Visual Coupler is "
                "called by this script."
            ),
            "information_boundary": {
                "h12_sessions_accessed": False,
                "test_accessed": False,
                "oasis_or_vae_called": False,
                "visual_coupler_training_performed": False,
                "latent_cache_built": False,
                "dev_e_rgb_opened_by_plan_or_train_phase": False,
                "dev_e_rgb_permitted_only_for_raw_validation": True,
            },
            "capture": {
                "max_ticks": MAX_TICKS,
                "rgb_interval_ticks": 2,
                "resolution": [640, 360],
                "scene_voxels": {
                    "enabled": True,
                    "radius_xz": 16,
                    "half_height": 8,
                    "capture_at_all_declared_source_query_anchor_ticks": True,
                },
                "surface_roi": {
                    "enabled": True,
                    "interval_ticks": SURFACE_INTERVAL_TICKS,
                    "phase_ticks": SURFACE_PHASE_TICKS,
                    "full_depth_enabled": False,
                    "semantics": "CPU authoritative target-cube ray labels",
                },
                "state_sequence": "correct_tool_break_place: target -> air -> same target",
                "train_yaw_grid_deg": list(TRAIN_YAWS),
                "train_source_yaw_grid_deg": [-12.0, -6.0, 0.0, 6.0, 12.0],
                "train_query_yaw_grid_deg": [-9.0, -3.0, 3.0, 9.0],
                "dev_reference_yaw_grid_deg": list(DEV_YAWS["reference"]),
                "dev_evaluation_yaw_grid_deg": list(DEV_YAWS["evaluation"]),
                "post_event_settle_ticks_minimum": 48,
                "raw_stability_roi_mae_maximum": RGB_STABILITY_THRESHOLD,
            },
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan

    plan = json.loads(PLAN_PATH.read_text())
    previous_revision = int(plan.get("collector_implementation_revision", 1))
    if (
        plan.get("protocol") == PROTOCOL
        and previous_revision == 1
        and COLLECTOR_IMPLEMENTATION_REVISION == 2
    ):
        # Do not mutate or reuse the failed raw session.  It is valid evidence
        # that the old schedule missed the surface-ROI grid, but it is not
        # eligible H15 training/evaluation data.  New revision-2 rows have no
        # session field and can only be filled by a new world-reset capture.
        superseded_rows = [
            {
                key: row.get(key)
                for key in (
                    "episode_id", "scene_id", "split", "capture_role", "status",
                    "session", "error", "started_at_utc", "completed_at_utc",
                    "gradle_exit_code", "role_contract_sha256",
                    "scene_voxel_anchor_ticks", "yaw_anchor_table",
                    "center_calibration_ticks_by_version",
                )
            }
            for row in plan.get("episodes", [])
        ]
        plan.setdefault("superseded_attempts", []).append({
            "collector_implementation_revision": previous_revision,
            "superseded_at_utc": now(),
            "reason": (
                "H15 Train v1 anchors were 246 + 14k while the requested CPU "
                "surface-ROI cadence was tick % 14 == 0. The capture therefore "
                "lacked authoritative v1 source/query labels and is excluded "
                "rather than repaired or overwritten."
            ),
            "excluded_from_training_and_evaluation": True,
            "sessions_preserved_immutable": True,
            "raw_qa_paths_preserved": [
                str(path.relative_to(OUTPUT))
                for path in sorted((OUTPUT / "raw_qa").glob("*.json"))
            ] if (OUTPUT / "raw_qa").exists() else [],
            "episodes": superseded_rows,
        })
        plan["collector_implementation_revision"] = COLLECTOR_IMPLEMENTATION_REVISION
        plan["status"] = "IN_PROGRESS_H15_RAW_CAPTURE_REV2"
        plan["episodes"] = expected
        plan["schedule_correction"] = {
            "revision": 2,
            "train_v1_sweep_start_tick": 246,
            "train_v1_anchor_ticks": list(all_train_yaw_ticks_by_version()[1]),
            "train_v1_center_tick": center_ticks_by_version(TRAIN_ROLE)[1],
            "rationale": "Align every v1 source/query hold with surface-ROI phase 0.",
        }
        write_json(PLAN_PATH, plan)
        return plan
    actual = [_identity(row) for row in plan.get("episodes", [])]
    wanted = [_identity(row) for row in expected]
    if (
        plan.get("protocol") != PROTOCOL
        or plan.get("collector_implementation_revision") != COLLECTOR_IMPLEMENTATION_REVISION
        or actual != wanted
    ):
        raise RuntimeError(
            "H15 plan identity changed. Do not mutate a raw-data contract; create a new namespace."
        )
    return plan


def rgb_paths(session: Path) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for item in h11.load_jsonl(session / "rgb.jsonl"):
        tick = int(item["latest_tick_index"])
        if tick in paths:
            raise RuntimeError(f"duplicate H15 RGB tick {tick}")
        paths[tick] = session / item["path"]
    return paths


def exact_rgb(session: Path, tick: int, cache: dict[int, Path] | None = None) -> np.ndarray:
    path = (cache or rgb_paths(session)).get(tick)
    if path is None:
        raise RuntimeError(f"missing exact H15 RGB at tick {tick}")
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def normalized_roi_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    selector = mask > 0
    if not np.any(selector):
        raise RuntimeError("H15 analytic target aperture is empty")
    return float(np.mean(np.abs(
        left.astype(np.float32)[selector] - right.astype(np.float32)[selector]
    )) / 255.0)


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


def _anchor_sidecars(session: Path) -> dict[tuple[int, int], Path]:
    return h11._anchor_paths(session)


def _expected_present(version: int) -> bool:
    return version != 1


def _h15_camera_source(role: str) -> str:
    return f"scenario_runner_h15_{role}_boundary_residual"


def _validate_anchor_grid(
        row: dict[str, Any], ticks: list[dict[str, Any]], session: Path,
) -> tuple[dict[str, bool], dict[str, Any], dict[tuple[int, int], Path]]:
    """Validate every declared source/query/reference/evaluation hold."""
    role = row["capture_role"]
    anchors = _anchor_sidecars(session)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    centers = {
        int(version): int(tick)
        for version, tick in row["center_calibration_ticks_by_version"].items()
    }
    for version in (0, 1, 2):
        center = h11._tick_by_index(ticks, centers[version])
        center_sidecar = anchors.get((version, centers[version]))
        center_valid = center_sidecar is not None
        if center_valid:
            payload = json.loads(center_sidecar.read_text())
            center_valid = (
                payload.get("capture_kind") == "declared_stable_anchor"
                and int(payload.get("captured_tick_index", -1)) == centers[version]
                and int(payload.get("tracked_object_version", -1)) == version
            )
        center_state_ok = (
            bool(center["tracked_voxel"]["present"]) is _expected_present(version)
            and int(center["tracked_voxel"]["object_lifecycle_version"]) == version
        )
        checks[f"center_anchor_v{version}_t{centers[version]}"] = bool(
            center_valid and center_state_ok
        )
        metrics[f"v{version}_center_t{centers[version]}"] = {
            "present": bool(center["tracked_voxel"]["present"]),
            "lifecycle_version": int(center["tracked_voxel"]["object_lifecycle_version"]),
        }
        for anchor in row["yaw_anchor_table"][str(version)]:
            tick_index = int(anchor["tick"])
            expected_offset = float(anchor["yaw_offset_deg"])
            current = h11._tick_by_index(ticks, tick_index)
            sidecar = anchors.get((version, tick_index))
            sidecar_ok = sidecar is not None
            if sidecar_ok:
                payload = json.loads(sidecar.read_text())
                sidecar_ok = (
                    payload.get("capture_kind") == "declared_stable_anchor"
                    and int(payload.get("captured_tick_index", -1)) == tick_index
                    and int(payload.get("tracked_object_version", -1)) == version
                )
            yaw_delta = h11.wrapped_yaw_delta(
                float(current["player"]["yaw_deg"]), float(center["player"]["yaw_deg"])
            )
            position_delta = float(np.linalg.norm(
                np.asarray(current["player"]["eye_position"], dtype=np.float64)
                - np.asarray(center["player"]["eye_position"], dtype=np.float64)
            ))
            pitch_delta = abs(
                float(current["player"]["pitch_deg"]) - float(center["player"]["pitch_deg"])
            )
            mask, geometry = cube_mask(current)
            state_ok = (
                bool(current["tracked_voxel"]["present"]) is _expected_present(version)
                and int(current["tracked_voxel"]["object_lifecycle_version"]) == version
            )
            command_ok = current.get("camera_command", {}).get("source") == _h15_camera_source(role)
            pose_ok = (
                abs(yaw_delta - expected_offset) <= POSE_TOLERANCE_DEG
                and position_delta <= POSITION_TOLERANCE_M
                and pitch_delta <= POSE_TOLERANCE_DEG
            )
            key = f"v{version}_t{tick_index}_{anchor['partition']}"
            checks[f"declared_anchor_{key}"] = bool(
                sidecar_ok and state_ok and command_ok and pose_ok and geometry["visible"]
            )
            metrics[key] = {
                "expected_yaw_offset_deg": expected_offset,
                "observed_yaw_offset_deg": yaw_delta,
                "position_delta_m": position_delta,
                "pitch_delta_deg": pitch_delta,
                "camera_source": current.get("camera_command", {}).get("source"),
                "version": int(current["tracked_voxel"]["object_lifecycle_version"]),
                "present": bool(current["tracked_voxel"]["present"]),
                "projected_mask_visible": bool(geometry["visible"]),
                "projected_mask_area_px": int((mask > 0).sum()),
                "partition": anchor["partition"],
            }
    return checks, metrics, anchors


def _surface_label_ticks(session: Path) -> set[int]:
    labels = h11.load_jsonl(session / "surface_roi.jsonl")
    for item in labels:
        if item.get("kind") != "surface_roi_raycast":
            raise RuntimeError("H15 unexpected non-surface row in surface_roi.jsonl")
    return {int(item["latest_tick_index"]) for item in labels}


def _required_anchor_ticks(row: dict[str, Any]) -> set[int]:
    return {int(tick) for tick in row["scene_voxel_anchor_ticks"]}


def _support_and_state_surface_labels_ok(
        session: Path, row: dict[str, Any],
) -> bool:
    """Check the anchor-time CPU labels carry the correct lifecycle version.

    This does not treat CPU ray labels as GPU depth.  It only confirms that
    the requested authoritative surface ROI side channel exists at each
    declared yaw anchor and has the State Spine lifecycle expected there.
    """
    label_by_tick = {
        int(item["latest_tick_index"]): item
        for item in h11.load_jsonl(session / "surface_roi.jsonl")
    }
    for version_text, anchors in row["yaw_anchor_table"].items():
        version = int(version_text)
        for anchor in anchors:
            payload = label_by_tick.get(int(anchor["tick"]))
            if payload is None:
                return False
            state = payload.get("state", {})
            if (
                int(state.get("object_lifecycle_version", -1)) != version
                or bool(state.get("engine_physical_present")) is not _expected_present(version)
                or payload.get("target_in_front") is not True
                or payload.get("roi_intersects_viewport") is not True
            ):
                return False
    return True


def validate_row(row: dict[str, Any]) -> dict[str, Any]:
    """Raw session QA.  It may open the row's own RGB only for validation."""
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = h11.load_jsonl(session / "ticks.jsonl")
    rgb = h11.load_jsonl(session / "rgb.jsonl")
    events, event_payloads = _event_rows(ticks)
    attacks = [int(tick["index"]) for tick in ticks if tick["input_state"]["attack"]]
    uses = [int(tick["index"]) for tick in ticks if tick["input_state"]["use"]]
    spine = h11.replay_state_spine(ticks)
    break_tick, place_tick = int(row["break_tick"]), int(row["place_tick"])
    break_row = h11._tick_by_index(ticks, break_tick)
    place_row = h11._tick_by_index(ticks, place_tick)
    break_receipt = break_row.get("interaction_receipt", {})
    place_receipt = place_row.get("interaction_receipt", {})
    anchor_checks, pose_metrics, anchors = _validate_anchor_grid(row, ticks, session)

    centers = {
        int(version): int(tick)
        for version, tick in row["center_calibration_ticks_by_version"].items()
    }
    center_paths = {version: anchors.get((version, centers[version])) for version in (0, 1, 2)}
    if any(path is None for path in center_paths.values()):
        raise RuntimeError("H15 missing central lifecycle voxel anchor")
    v0_to_v1 = h11._anchor_delta(center_paths[0], center_paths[1])
    v1_to_v2 = h11._anchor_delta(center_paths[1], center_paths[2])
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
    for version_text, pair in row["stability_tick_pairs_by_version"].items():
        version = int(version_text)
        before_tick, after_tick = (int(pair[0]), int(pair[1]))
        before = exact_rgb(session, before_tick, rgb_by_tick)
        after = exact_rgb(session, after_tick, rgb_by_tick)
        mask, geometry = cube_mask(h11._tick_by_index(ticks, after_tick))
        if not geometry["visible"]:
            raise RuntimeError(f"H15 v{version} stability aperture is not visible")
        value = normalized_roi_mae(before, after, mask)
        stability[f"v{version}_roi_temporal_mae"] = value
        stability_ok &= value <= RGB_STABILITY_THRESHOLD

    required_anchor_ticks = _required_anchor_ticks(row)
    label_ticks = _surface_label_ticks(session)
    expected_tool = h11.expected_break_tool(row["target_block_id"])
    expected_source = _h15_camera_source(row["capture_role"])
    declared_command_sources = {
        h11._tick_by_index(ticks, tick).get("camera_command", {}).get("source")
        for version in (0, 1, 2)
        for tick in [int(anchor["tick"]) for anchor in row["yaw_anchor_table"][str(version)]]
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
        "world_target_material": manifest.get("controlled_target_block_id") == row["target_block_id"],
        "ticks_exact": len(ticks) == MAX_TICKS,
        "ticks_contiguous": [int(tick["index"]) for tick in ticks] == list(range(MAX_TICKS)),
        "no_paused_ticks": all(not bool(tick.get("paused", False)) for tick in ticks),
        "rgb_sufficient": len(rgb) >= MAX_TICKS // 2 - 2 and manifest.get("rgb_drop_records") == 0,
        "rgb_covers_all_declared_anchors": required_anchor_ticks.issubset(rgb_by_tick),
        "scene_voxel_enabled": manifest.get("scene_voxel_sidecar_enabled") is True,
        "scene_voxel_radius": manifest.get("scene_voxel_radius_xz") == row["scene_voxel_radius_xz"],
        "scene_voxel_half_height": manifest.get("scene_voxel_half_height") == row["scene_voxel_half_height"],
        "surface_roi_enabled": manifest.get("surface_roi_capture_enabled") is True,
        "full_depth_disabled": manifest.get("depth_capture_enabled") is False,
        "surface_labels_cover_all_declared_anchors": required_anchor_ticks.issubset(label_ticks),
        "surface_label_lifecycle_and_visibility": _support_and_state_surface_labels_ok(session, row),
        "raw_recorder_schema_v3": all(
            tick["tracked_voxel"].get("state_semantics_version") == 3 for tick in ticks
        ),
        "anchor_camera_command_source": declared_command_sources == {expected_source},
        "engine_events": events == [
            (break_tick, "block_destroyed"), (place_tick, "block_placed")
        ],
        "event_payloads": event_payloads == [
            (break_tick, "block_destroyed", row["target_block_id"], "minecraft:air", 1),
            (place_tick, "block_placed", "minecraft:air", row["target_block_id"], 2),
        ],
        "recorded_attack": attacks == [break_tick, break_tick + 1, break_tick + 2],
        "recorded_use": uses == [place_tick],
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
            and break_receipt.get("selected_item_id") == expected_tool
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
            "present": True,
            "inventory": 0,
            "lifecycle": 2,
            "events": [(break_tick, "block_destroyed"), (place_tick, "block_placed")],
        },
        "replay_20x_identical": len({
            json.dumps(h11.replay_state_spine(ticks), sort_keys=True) for _ in range(20)
        }) == 1,
        "post_event_particle_stability": stability_ok,
        **anchor_checks,
    }
    return {
        "episode": row["episode_id"],
        "split": row["split"],
        "role": row["capture_role"],
        "session": row["session"],
        "pass": all(checks.values()),
        "checks": checks,
        "state_spine": spine,
        "particle_stability": stability,
        "anchor_pose_metrics": pose_metrics,
        "scene_voxel_deltas": {"v0_to_v1": v0_to_v1, "v1_to_v2": v1_to_v2},
        "surface_label_ticks": sorted(label_ticks),
        "dev_e_rgb_opened_for_raw_validation": row["capture_role"] == "evaluation",
    }


def validate_dev_pair(reference: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    """R/E world-reset alignment QA; this is the sole planned Dev-E RGB read."""
    if reference["capture_role"] != "reference" or evaluation["capture_role"] != "evaluation":
        raise RuntimeError("H15 pair must be reference/evaluation in this order")
    if reference["scene_contract_sha256"] != evaluation["scene_contract_sha256"]:
        raise RuntimeError("H15 R/E scene contracts differ")
    reference_session = ROOT / reference["session"]
    evaluation_session = ROOT / evaluation["session"]
    reference_manifest = json.loads((reference_session / "manifest.json").read_text())
    evaluation_manifest = json.loads((evaluation_session / "manifest.json").read_text())
    reference_ticks = h11.load_jsonl(reference_session / "ticks.jsonl")
    evaluation_ticks = h11.load_jsonl(evaluation_session / "ticks.jsonl")
    reference_rgb = rgb_paths(reference_session)
    evaluation_rgb = rgb_paths(evaluation_session)
    centers = center_ticks_by_version("reference")
    rows: list[dict[str, Any]] = []
    for version, tick in centers.items():
        reference_frame = exact_rgb(reference_session, tick, reference_rgb)
        evaluation_frame = exact_rgb(evaluation_session, tick, evaluation_rgb)
        reference_mask, reference_geometry = cube_mask(
            h11._tick_by_index(reference_ticks, tick)
        )
        evaluation_mask, evaluation_geometry = cube_mask(
            h11._tick_by_index(evaluation_ticks, tick)
        )
        if not reference_geometry["visible"] or not evaluation_geometry["visible"]:
            raise RuntimeError(f"H15 Dev R/E v{version} central aperture is invisible")
        union = np.maximum(reference_mask, evaluation_mask)
        rows.append({
            "version": version,
            "tick": tick,
            "full_frame_mae": float(np.mean(np.abs(
                reference_frame.astype(np.float32) - evaluation_frame.astype(np.float32)
            )) / 255.0),
            "roi_mae": normalized_roi_mae(reference_frame, evaluation_frame, union),
            "target_mask_iou": iou(reference_mask, evaluation_mask),
        })
    fingerprint_keys = (
        "controlled_scene_id", "controlled_layout_class", "controlled_layout_variant",
        "controlled_scene_seed", "controlled_target_block_id",
        "controlled_target_block_pos", "controlled_target_eye_distance",
        "controlled_target_lateral_offset_m", "controlled_arena_context_fingerprint_sha256",
        "controlled_initial_scene_fingerprint_sha256",
    )
    checks = {
        "same_scene_contract": reference["scene_contract_sha256"] == evaluation["scene_contract_sha256"],
        "same_raw_world_fingerprint": all(
            reference_manifest.get(key) == evaluation_manifest.get(key)
            for key in fingerprint_keys
        ),
        "roles_are_disjoint_sessions": reference["session"] != evaluation["session"],
        "all_center_full_frame_mae_le_8_over_255": all(
            item["full_frame_mae"] <= PAIR_ALIGNMENT_THRESHOLD for item in rows
        ),
        "all_center_roi_mae_le_8_over_255": all(
            item["roi_mae"] <= PAIR_ALIGNMENT_THRESHOLD for item in rows
        ),
        "all_target_mask_iou_ge_0p90": all(
            item["target_mask_iou"] >= MASK_IOU_THRESHOLD for item in rows
        ),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "matched_pose_alignment": rows,
        "information_boundary": {
            "evaluation_rgb_opened_only_for_raw_alignment_audit": True,
            "evaluation_rgb_vae_encoded": False,
            "evaluation_rgb_used_for_reference_selection": False,
            "evaluation_rgb_used_for_training_or_checkpoint_selection": False,
            "reference_bank_built": False,
            "oasis_or_vae_called": False,
            "test_accessed": False,
        },
    }


def _write_row_qa(row: dict[str, Any], report: dict[str, Any]) -> None:
    # Revision-scoped paths ensure a rejected raw QA report is never replaced
    # by the later re-capture that deliberately reuses the episode identity.
    write_json(
        OUTPUT / "raw_qa" / f"revision_{COLLECTOR_IMPLEMENTATION_REVISION}"
        / f"{row['episode_id']}.json",
        report,
    )


def _validate_existing_row(plan: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    if "session" not in row:
        raise RuntimeError(f"H15 row has no captured session: {row['episode_id']}")
    try:
        report = validate_row(row)
    except (KeyError, RuntimeError, ValueError, OSError) as error:
        row["status"] = "INVALID_CAPTURE"
        row["error"] = f"{type(error).__name__}: {error}"
        row["validated_at_utc"] = now()
        write_json(PLAN_PATH, plan)
        raise
    row["status"] = "PASS" if report["pass"] else "FAIL"
    row["validated_at_utc"] = now()
    _write_row_qa(row, report)
    write_json(PLAN_PATH, plan)
    if not report["pass"]:
        raise RuntimeError(json.dumps(report, indent=2))
    return report


def _capture_or_validate_rows(
        plan: dict[str, Any], rows: Iterable[dict[str, Any]], *, launch: bool,
) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for row in rows:
        status = row.get("status")
        if launch and status == "PENDING":
            p9.run_episode(plan, row)
        elif status not in {"CAPTURED", "PASS"}:
            action = "capture/validate" if launch else "validate"
            raise RuntimeError(
                f"cannot {action} H15 {row['episode_id']} from {status}; "
                "raw captures are fail-closed and are never silently overwritten"
            )
        reports[row["episode_id"]] = _validate_existing_row(plan, row)
    return reports


def compile_client() -> None:
    """Compile the current Java schedule before any H15 collector launch."""
    subprocess.run(
        [str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
        cwd=p4.core.MOD_DIR,
        check=True,
    )


def configure_runtime() -> None:
    """Set shared P9 runner globals without changing historical callers."""
    p4.PROTOCOL = PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = (
        OUTPUT, PLAN_PATH, NAMESPACE, MAX_TICKS
    )


def _summary(
        plan: dict[str, Any], phase: str, reports: dict[str, dict[str, Any]],
        pair_report: dict[str, Any] | None,
) -> dict[str, Any]:
    all_rows_pass = all(row.get("status") == "PASS" for row in plan["episodes"])
    pair_pass = pair_report is not None and pair_report.get("pass") is True
    if all_rows_pass and pair_pass:
        status = "PASS_H15_RAW_TRAIN_RQ_AND_DEV_RE_CAPTURE"
        plan["status"] = status
    elif phase == "plan":
        status = "PLANNED_H15_RAW_CAPTURE"
    else:
        status = f"H15_{phase.upper()}_RAW_QA_COMPLETE"
        if plan.get("status") == "PLANNED_H15_RAW_CAPTURE":
            plan["status"] = "IN_PROGRESS_H15_RAW_CAPTURE"
    result = {
        "protocol": PROTOCOL,
        "status": status,
        "phase": phase,
        "scope": "Raw real-Minecraft capture and integrity QA only.",
        "oasis_or_vae_called": False,
        "visual_coupler_training_performed": False,
        "latent_cache_built": False,
        "h12_sessions_accessed": False,
        "test_accessed": False,
        "collector_launched": phase in {"train", "dev"},
        "reports": reports,
        "dev_re_raw_alignment": pair_report,
        "artifacts": {
            "plan": "plan.json",
            "per_session_raw_qa": (
                f"raw_qa/revision_{COLLECTOR_IMPLEMENTATION_REVISION}/*.json"
            ),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="H15 raw RQ/R-E capture; default is plan-only and never launches Minecraft."
    )
    parser.add_argument(
        "--phase", choices=("plan", "train", "dev", "validate"), default="plan",
        help="plan only (default); capture Train; capture Dev R/E; or validate existing sessions",
    )
    args = parser.parse_args()
    plan = initialize()

    # This script intentionally has no Test option.  Keeping the guard close
    # to the command entry point prevents accidental expansion of the scope.
    if any(row.get("split") == "test" for row in plan["episodes"]):
        raise RuntimeError("H15 raw capture plan must never contain Test rows")

    reports: dict[str, dict[str, Any]] = {}
    pair_report: dict[str, Any] | None = None
    if args.phase == "plan":
        result = _summary(plan, args.phase, reports, pair_report)
        write_json(PLAN_PATH, plan)
        write_json(REPORT_PATH, result)
        print(json.dumps({
            "status": result["status"],
            "collector_launched": False,
            "episodes": [row["episode_id"] for row in plan["episodes"]],
        }, indent=2))
        return

    configure_runtime()
    if args.phase in {"train", "dev"}:
        # Compile is intentionally before the first possible runClient call.
        # It does not start the collector and catches a stale Java H15 schedule.
        compile_client()

    if args.phase == "train":
        train_rows = [row for row in plan["episodes"] if row["split"] == "train"]
        reports = _capture_or_validate_rows(plan, train_rows, launch=True)
    elif args.phase == "dev":
        dev_rows = [row for row in plan["episodes"] if row["split"] == "dev"]
        reports = _capture_or_validate_rows(plan, dev_rows, launch=True)
        if all(row.get("status") == "PASS" for row in dev_rows):
            reference = next(row for row in dev_rows if row["capture_role"] == "reference")
            evaluation = next(row for row in dev_rows if row["capture_role"] == "evaluation")
            pair_report = validate_dev_pair(reference, evaluation)
            write_json(
                OUTPUT / "raw_qa" / f"revision_{COLLECTOR_IMPLEMENTATION_REVISION}"
                / "h15_dev_reference_evaluation_alignment.json",
                pair_report,
            )
            if not pair_report["pass"]:
                plan["status"] = "NO_GO_H15_DEV_RE_RAW_ALIGNMENT"
                write_json(PLAN_PATH, plan)
                raise RuntimeError(json.dumps(pair_report, indent=2))
    else:  # validate
        reports = _capture_or_validate_rows(plan, plan["episodes"], launch=False)
        dev_rows = [row for row in plan["episodes"] if row["split"] == "dev"]
        reference = next(row for row in dev_rows if row["capture_role"] == "reference")
        evaluation = next(row for row in dev_rows if row["capture_role"] == "evaluation")
        pair_report = validate_dev_pair(reference, evaluation)
        write_json(
            OUTPUT / "raw_qa" / f"revision_{COLLECTOR_IMPLEMENTATION_REVISION}"
            / "h15_dev_reference_evaluation_alignment.json",
            pair_report,
        )
        if not pair_report["pass"]:
            plan["status"] = "NO_GO_H15_DEV_RE_RAW_ALIGNMENT"
            write_json(PLAN_PATH, plan)
            raise RuntimeError(json.dumps(pair_report, indent=2))

    result = _summary(plan, args.phase, reports, pair_report)
    write_json(PLAN_PATH, plan)
    write_json(REPORT_PATH, result)
    print(json.dumps({
        "status": result["status"],
        "phase": args.phase,
        "episodes": list(reports),
        "dev_re_raw_alignment_pass": None if pair_report is None else pair_report["pass"],
    }, indent=2))


if __name__ == "__main__":
    main()
