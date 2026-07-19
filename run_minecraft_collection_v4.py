"""Preregistered V4 Minecraft collection with calibration and sealed blind data.

The script is deliberately fail-closed:

* four calibration groups must pass before the formal plan can be created;
* the formal training design is two balanced eight-group folds;
* blind scenes use disjoint coordinates, seeds, and layout variants;
* collection code and the baseline world are SHA-256 locked in preregistration;
* blind episodes require a separate frozen-model unlock manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
CAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4_calibration"
FORMAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4"
SCENARIOS = core.SCENARIOS
BLOCK_IDS = core.BLOCK_IDS
DISTANCES_M = (1.8, 1.9, 2.0, 2.1)
POSES_DEG = ((-18.0, -7.0), (-6.0, 8.0), (6.0, -2.0), (18.0, 3.0))
TRAIN_ROLE = "supplement_train"
BLIND_ROLE = "sealed_blind"
CAL_ROLE = "calibration_only"
FORMAL_MASK_RANGE = (0.060, 0.105)

# id, fold, material, arena, distance, camera, pose
TRAIN_MATRIX = (
    ("T00", "A", 0, 0, 0, 0, 0),
    ("T01", "A", 0, 1, 1, 2, 3),
    ("T02", "A", 1, 2, 2, 1, 2),
    ("T03", "A", 1, 3, 3, 3, 0),
    ("T04", "A", 2, 0, 2, 3, 1),
    ("T05", "A", 2, 2, 0, 0, 2),
    ("T06", "A", 3, 1, 3, 2, 3),
    ("T07", "A", 3, 3, 1, 1, 1),
    ("T08", "B", 0, 2, 3, 1, 1),
    ("T09", "B", 0, 3, 2, 3, 2),
    ("T10", "B", 1, 0, 1, 0, 3),
    ("T11", "B", 1, 1, 0, 2, 1),
    ("T12", "B", 2, 1, 1, 1, 0),
    ("T13", "B", 2, 3, 3, 2, 3),
    ("T14", "B", 3, 0, 0, 3, 2),
    ("T15", "B", 3, 2, 2, 0, 0),
)

# id, material, arena, layout, distance, camera, pose
BLIND_MATRIX = (
    ("B00", 0, 0, 4, 1, 3, 2),
    ("B01", 0, 2, 4, 3, 0, 0),
    ("B02", 1, 1, 4, 0, 2, 3),
    ("B03", 1, 3, 4, 2, 1, 1),
    ("B04", 2, 2, 5, 0, 3, 1),
    ("B05", 2, 0, 5, 2, 2, 3),
    ("B06", 3, 3, 5, 1, 0, 2),
    ("B07", 3, 1, 5, 3, 1, 0),
)

IMMUTABLE_GROUP_FIELDS = (
    "group_id", "role", "fold", "scene_id", "scene_seed",
    "scene_contract_sha256", "blueprint_sha256", "arena_variant",
    "layout_variant", "target_block_id", "target_block_pos",
    "distance_level", "target_eye_distance", "camera_variant",
    "pose_variant", "revisit_yaw_offset_deg", "revisit_pitch_offset_deg",
    "session_namespace",
)
IMMUTABLE_EPISODE_FIELDS = (
    "episode_id", "group_id", "scenario",
    *tuple(field for field in IMMUTABLE_GROUP_FIELDS if field != "group_id"),
    "warmup_ticks",
)


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    """Hash relative paths and contents for every file in a directory tree."""
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(file_sha256(path)))
    digest.update(len(files).to_bytes(8, "big"))
    return digest.hexdigest()


def project_file(value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise RuntimeError("project-relative artifact path is missing")
    relative = Path(value)
    if relative.is_absolute():
        raise RuntimeError(f"artifact path must be project-relative: {value}")
    resolved = (ROOT / relative).resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"artifact path escapes the project: {value}")
    return resolved


def code_lock() -> dict[str, str]:
    files = (
        Path(__file__),
        ROOT / "run_minecraft_collection_v2.py",
        ROOT / "validate_minecraft_controlled_episode.py",
        ROOT / "validate_minecraft_counterfactual_group.py",
        ROOT / "build_minecraft_pilot_dataset.py",
        ROOT / "minecraft_recorder_mod/build.gradle",
        ROOT / "minecraft_recorder_mod/settings.gradle",
        ROOT / "minecraft_recorder_mod/gradle.properties",
        ROOT / "minecraft_recorder_mod/gradle_mc.sh",
        ROOT / "minecraft_recorder_mod/gradlew",
        ROOT / "minecraft_recorder_mod/gradle/wrapper/gradle-wrapper.jar",
        ROOT / "minecraft_recorder_mod/gradle/wrapper/gradle-wrapper.properties",
        ROOT / "minecraft_recorder_mod/run/options.txt",
        ROOT / "minecraft_recorder_mod/run/data/fabric_default_resource_packs.json",
    )
    lock = {str(path.relative_to(ROOT)): file_sha256(path) for path in files}
    lock["tree:minecraft_recorder_mod/src"] = tree_sha256(
        ROOT / "minecraft_recorder_mod/src")
    lock[f"tree:{core.BASELINE.relative_to(ROOT)}"] = tree_sha256(core.BASELINE)
    return lock


def target_position(index: int, role: str) -> list[int]:
    if role == CAL_ROLE:
        return [8, -59, 16]
    if role == TRAIN_ROLE:
        return [32 + 16 * (index % 4), -59, 48 + 16 * (index // 4)]
    if role == BLIND_ROLE:
        return [144 + 16 * (index % 4), -59, 48 + 24 * (index // 4)]
    raise ValueError(role)


def finish_group(group: dict) -> dict:
    blueprint_spec = {
        "generator": "ScenarioRunner.applyV4Arena.v1",
        "arena_variant": group["arena_variant"],
        "layout_variant": group["layout_variant"],
        # The Java generator currently uses only seed parity.  Absolute world
        # position and target material belong to the scene contract, not the
        # target-sentinel context blueprint.
        "scene_seed_parity": group["scene_seed"] % 2,
        "target_cell": "<TARGET>",
    }
    group["blueprint_sha256"] = canonical_sha256(blueprint_spec)
    contract = {
        key: group[key]
        for key in IMMUTABLE_GROUP_FIELDS
        if key in group and key not in {"scene_contract_sha256", "blueprint_sha256"}
    }
    contract["blueprint_sha256"] = group["blueprint_sha256"]
    group["scene_contract_sha256"] = canonical_sha256(contract)
    group["status"] = "PENDING"
    return group


def calibration_rows() -> list[dict]:
    rows = []
    for distance_index, distance in enumerate(DISTANCES_M):
        # Hold camera, pose, layout geometry, and scene-seed parity fixed so
        # the calibration varies only requested raycast distance.  Absolute
        # coordinates and full contract hashes remain unique per group.
        pose_variant = 2
        yaw, pitch = POSES_DEG[pose_variant]
        rows.append(finish_group({
            "group_id": f"C{distance_index:02d}",
            "role": CAL_ROLE,
            "fold": "CAL",
            "scene_id": f"v4_cal_D{distance_index}",
            "scene_seed": 202607150100 + 2 * distance_index,
            "arena_variant": 0,
            "layout_variant": 0,
            "target_block_id": "minecraft:stone",
            "target_block_pos": target_position(distance_index, CAL_ROLE),
            "distance_level": distance_index,
            "target_eye_distance": distance,
            "camera_variant": 0,
            "pose_variant": pose_variant,
            "revisit_yaw_offset_deg": yaw,
            "revisit_pitch_offset_deg": pitch,
            "session_namespace": "v4_calibration",
        }))
    validate_calibration_design(rows)
    return rows


def formal_rows() -> list[dict]:
    rows = []
    next_layout = Counter()
    for index, (group_id, fold, material, arena, distance, camera, pose) in enumerate(
            TRAIN_MATRIX):
        layout = next_layout[arena]
        next_layout[arena] += 1
        yaw, pitch = POSES_DEG[pose]
        rows.append(finish_group({
            "group_id": group_id,
            "role": TRAIN_ROLE,
            "fold": fold,
            "scene_id": f"v4_train_{group_id}",
            "scene_seed": 202607151000 + index,
            "arena_variant": arena,
            "layout_variant": layout,
            "target_block_id": BLOCK_IDS[material],
            "target_block_pos": target_position(index, TRAIN_ROLE),
            "distance_level": distance,
            "target_eye_distance": DISTANCES_M[distance],
            "camera_variant": camera,
            "pose_variant": pose,
            "revisit_yaw_offset_deg": yaw,
            "revisit_pitch_offset_deg": pitch,
            "session_namespace": "v4_train",
        }))
    for index, (group_id, material, arena, layout, distance, camera, pose) in enumerate(
            BLIND_MATRIX):
        yaw, pitch = POSES_DEG[pose]
        rows.append(finish_group({
            "group_id": group_id,
            "role": BLIND_ROLE,
            "fold": "BLIND",
            "scene_id": f"v4_blind_{group_id}",
            "scene_seed": 202607152000 + index,
            "arena_variant": arena,
            "layout_variant": layout,
            "target_block_id": BLOCK_IDS[material],
            "target_block_pos": target_position(index, BLIND_ROLE),
            "distance_level": distance,
            "target_eye_distance": DISTANCES_M[distance],
            "camera_variant": camera,
            "pose_variant": pose,
            "revisit_yaw_offset_deg": yaw,
            "revisit_pitch_offset_deg": pitch,
            "session_namespace": "v4_sealed_blind",
        }))
    validate_formal_design(rows)
    return rows


def immutable_groups(rows: list[dict]) -> list[dict]:
    return [
        {key: row[key] for key in IMMUTABLE_GROUP_FIELDS if key in row}
        for row in rows
    ]


def immutable_episodes(rows: list[dict]) -> list[dict]:
    return [
        {key: row[key] for key in IMMUTABLE_EPISODE_FIELDS if key in row}
        for row in rows
    ]


def validate_unique_scene_contracts(
        rows: list[dict], *, require_unique_target: bool = True,
        require_unique_blueprint: bool = True) -> None:
    for field in (
            "group_id", "scene_id", "scene_seed",
            "scene_contract_sha256"):
        values = [tuple(row[field]) if isinstance(row[field], list) else row[field]
                  for row in rows]
        if len(values) != len(set(values)):
            raise AssertionError(f"scene field must be globally unique: {field}")
    if require_unique_target:
        targets = [tuple(row["target_block_pos"]) for row in rows]
        if len(targets) != len(set(targets)):
            raise AssertionError("formal target positions must be globally unique")
    if require_unique_blueprint:
        blueprints = [row["blueprint_sha256"] for row in rows]
        if len(blueprints) != len(set(blueprints)):
            raise AssertionError("formal relative-context blueprints must be unique")


def validate_calibration_design(rows: list[dict]) -> None:
    if len(rows) != 4:
        raise AssertionError("calibration must contain exactly four groups")
    validate_unique_scene_contracts(
        rows, require_unique_target=False, require_unique_blueprint=False)
    if {row["distance_level"] for row in rows} != set(range(4)):
        raise AssertionError("calibration must cover all distance levels")
    if any(row["role"] != CAL_ROLE for row in rows):
        raise AssertionError("calibration role contamination")
    fixed_controls = {
        "arena_variant": 0,
        "layout_variant": 0,
        "camera_variant": 0,
        "pose_variant": 2,
        "target_block_id": "minecraft:stone",
    }
    for key, expected in fixed_controls.items():
        if {row[key] for row in rows} != {expected}:
            raise AssertionError(f"calibration changed a controlled factor: {key}")
    if {row["scene_seed"] % 2 for row in rows} != {0}:
        raise AssertionError("calibration scene-seed parity must remain fixed")
    if len({tuple(row["target_block_pos"]) for row in rows}) != 1:
        raise AssertionError("calibration target coordinate must remain fixed")


def assert_factor_count(rows: list[dict], key: str, expected: int) -> None:
    if Counter(row[key] for row in rows) != Counter({value: expected for value in range(4)}):
        raise AssertionError(f"factor balance failed: {key}")


def pairwise_factor_diagnostics(rows: list[dict]) -> dict:
    factors = ("arena_variant", "distance_level", "camera_variant", "pose_variant")
    pairs = {}
    total_coverage = 0
    total_squared_deviation = 0
    for left, right in combinations(factors, 2):
        counts = Counter((row[left], row[right]) for row in rows)
        squared_deviation = sum(
            (counts.get((a, b), 0) - 1) ** 2
            for a in range(4) for b in range(4))
        coverage = len(counts)
        pairs[f"{left}__{right}"] = {
            "covered_cells_of_16": coverage,
            "max_cell_count": max(counts.values()),
            "squared_deviation_from_full_orthogonality": squared_deviation,
        }
        total_coverage += coverage
        total_squared_deviation += squared_deviation
    return {
        "claim": (
            "marginal balance only; the 8-group folds are not a full orthogonal array"),
        "pairs": pairs,
        "total_covered_cells_of_96": total_coverage,
        "total_squared_deviation": total_squared_deviation,
    }


def validate_formal_design(rows: list[dict]) -> None:
    if len(rows) != 24:
        raise AssertionError("formal design must contain 24 groups")
    validate_unique_scene_contracts(rows)
    train = [row for row in rows if row["role"] == TRAIN_ROLE]
    blind = [row for row in rows if row["role"] == BLIND_ROLE]
    if len(train) != 16 or len(blind) != 8:
        raise AssertionError("formal design must be 16 train / 8 sealed blind")
    if {row["layout_variant"] for row in train} != set(range(4)):
        raise AssertionError("training layouts must be variants 0--3")
    if {row["layout_variant"] for row in blind} != {4, 5}:
        raise AssertionError("blind layouts must be variants 4--5")
    for fold in ("A", "B"):
        subset = [row for row in train if row["fold"] == fold]
        if len(subset) != 8:
            raise AssertionError(f"fold {fold} must contain eight groups")
        if Counter(row["target_block_id"] for row in subset) != Counter(
                {block_id: 2 for block_id in BLOCK_IDS}):
            raise AssertionError(f"material balance failed in fold {fold}")
        for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
            assert_factor_count(subset, key, 2)
    for block_id in BLOCK_IDS:
        material = [row for row in train if row["target_block_id"] == block_id]
        for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
            if {row[key] for row in material} != set(range(4)):
                raise AssertionError(f"material coverage failed: {block_id} {key}")
    if Counter(row["target_block_id"] for row in blind) != Counter(
            {block_id: 2 for block_id in BLOCK_IDS}):
        raise AssertionError("blind material balance failed")
    for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
        assert_factor_count(blind, key, 2)
    for field in ("scene_id", "scene_seed", "target_block_pos", "blueprint_sha256"):
        train_values = {
            tuple(row[field]) if isinstance(row[field], list) else row[field]
            for row in train}
        blind_values = {
            tuple(row[field]) if isinstance(row[field], list) else row[field]
            for row in blind}
        if train_values & blind_values:
            raise AssertionError(f"train/blind scene leakage: {field}")
    diagnostics = pairwise_factor_diagnostics(train)
    if (diagnostics["total_covered_cells_of_96"] < 70
            or diagnostics["total_squared_deviation"] > 56
            or any(item["covered_cells_of_16"] < 9
                   or item["max_cell_count"] > 3
                   for item in diagnostics["pairs"].values())):
        raise AssertionError("training pairwise factor coverage regressed")


def protocol(phase: str) -> dict:
    mask_range = [0.050, 0.120] if phase == "calibration" else list(FORMAL_MASK_RANGE)
    return {
        "minecraft_version": "26.2",
        "world_seed": 20260713,
        "counterfactual_scenarios": list(SCENARIOS),
        "ticks_per_episode": 240,
        "warmup_ticks": 40,
        "rgb_interval_ticks": 3,
        "viewport_px": [640, 360],
        "framebuffer_px": [1280, 720],
        "fov_option_deg": 70,
        "render_distance_chunks": 16,
        "simulation_distance_chunks": 12,
        "target_eye_distances_m": list(DISTANCES_M),
        "target_eye_distance_tolerance_m": 0.005,
        "baseline_world": str(core.BASELINE.relative_to(ROOT)),
        "reset_policy": "fresh recursive copy before every episode",
        "automation_scope": "isolated Loom gameDir only; official save is never opened",
        "difference_mask_semantics": (
            "paired counterfactual RGB difference; not semantic or instance segmentation"),
        "arena_fingerprint_cuboid": {
            "target_relative_dx": [-5, 5],
            "target_relative_dy": [-2, 4],
            "target_relative_dz": [-2, 6],
            "order": "y,z,x; x fastest",
            "context_policy": "target cell replaced by <TARGET> sentinel",
        },
        "group_validation_policy": {
            "stable_mask_fraction_range": mask_range,
            "mask_temporal_iou_min": 0.90,
            "stable_revisit_observations_min": 12,
            "rgb_drop_max_per_episode": 0,
            "bbox_min_margin_px": 48,
            "bbox_temporal_exact": True,
        },
        "blind_policy": (
            "raw sessions physically namespaced; no preview, copy, latent encoding, "
            "training, or model metrics before a frozen-model unlock manifest"),
        "factor_balance_claim": (
            "each fold is marginally balanced; no claim of a full orthogonal array"),
    }


def episodes_for(groups: list[dict]) -> list[dict]:
    result = []
    for group in groups:
        for scenario in SCENARIOS:
            result.append({
                "episode_id": f"{group['group_id']}_{scenario}",
                "group_id": group["group_id"],
                "scenario": scenario,
                **{key: group[key] for key in IMMUTABLE_GROUP_FIELDS
                   if key not in {"group_id", "scene_contract_sha256"}
                   and key in group},
                "scene_contract_sha256": group["scene_contract_sha256"],
                "warmup_ticks": 40,
                "status": "PENDING",
            })
    return result


def paths_for(phase: str) -> tuple[Path, Path, Path]:
    output = CAL_OUTPUT if phase == "calibration" else FORMAL_OUTPUT
    return output, output / "plan.json", output / "preregistration.json"


def configure_core(phase: str) -> None:
    output, plan_path, _ = paths_for(phase)
    core.OUTPUT = output
    core.PLAN_PATH = plan_path


def calibration_gate() -> dict:
    plan_path = CAL_OUTPUT / "plan.json"
    if not plan_path.is_file():
        raise RuntimeError("calibration plan is missing")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_calibration_design(plan["groups"])
    verify_preregistration("calibration", plan)
    if plan.get("status") != "PASS":
        raise RuntimeError("all four calibration groups must PASS before formal lock")
    audit_collected_groups(plan)
    results = []
    for group in plan["groups"]:
        report_path = CAL_OUTPUT / "group_reports" / f"{group['group_id']}.json"
        if group.get("report") != str(report_path.relative_to(ROOT)):
            raise RuntimeError(f"calibration report path changed: {group['group_id']}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        low, high = report["metrics"]["mask_fraction_range"]
        if low < FORMAL_MASK_RANGE[0] or high > FORMAL_MASK_RANGE[1]:
            raise RuntimeError(
                f"calibration mask outside formal range: {group['group_id']} {low, high}")
        results.append({
            "group_id": group["group_id"],
            "distance_level": group["distance_level"],
            "requested_distance_m": group["target_eye_distance"],
            "mask_fraction_range": [low, high],
            "mask_fraction_mean": report["metrics"]["mask_fraction_mean"],
            "mask_temporal_iou_mean": report["metrics"]["mask_temporal_iou_mean"],
            "bbox_margin_min_px": report["metrics"]["mask_bbox_margin_min_px"],
        })
    return {
        "calibration_plan_sha256": file_sha256(plan_path),
        "results": results,
        "results_sha256": canonical_sha256(results),
    }


def create_plan(phase: str) -> dict:
    output, plan_path, prereg_path = paths_for(phase)
    groups = calibration_rows() if phase == "calibration" else formal_rows()
    episode_rows = episodes_for(groups)
    calibration_evidence = None if phase == "calibration" else calibration_gate()
    immutable = immutable_groups(groups)
    immutable_episode_rows = immutable_episodes(episode_rows)
    design_sha256 = canonical_sha256(immutable)
    episode_design_sha256 = canonical_sha256(immutable_episode_rows)
    prereg = {
        "schema_version": 4,
        "phase": phase,
        "created_at_utc": core.utc_now(),
        "design_sha256": design_sha256,
        "episode_design_sha256": episode_design_sha256,
        "immutable_groups": immutable,
        "immutable_episodes": immutable_episode_rows,
        "protocol": protocol(phase),
        "code_and_baseline_sha256": code_lock(),
        "calibration_evidence": calibration_evidence,
        "design_diagnostics": (
            None if phase == "calibration"
            else pairwise_factor_diagnostics(
                [row for row in groups if row["role"] == TRAIN_ROLE])),
    }
    output.mkdir(parents=True, exist_ok=True)
    if prereg_path.exists() or plan_path.exists():
        raise RuntimeError("refusing to overwrite an existing v4 plan or preregistration")
    plan = {
        "schema_version": 4,
        "phase": phase,
        "status": "IN_PROGRESS",
        "created_at_utc": prereg["created_at_utc"],
        "purpose": (
            "distance calibration excluded from learning" if phase == "calibration"
            else "marginally balanced two-fold training plus sealed scene-disjoint blind set"),
        "design_sha256": design_sha256,
        "episode_design_sha256": episode_design_sha256,
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "protocol": prereg["protocol"],
        "groups": groups,
        "episodes": episode_rows,
    }
    prereg_pending = prereg_path.with_suffix(".json.pending")
    plan_pending = plan_path.with_suffix(".json.pending")
    try:
        core.write_json(prereg_pending, prereg)
        core.write_json(plan_pending, plan)
        prereg_pending.replace(prereg_path)
        plan_pending.replace(plan_path)
    except Exception:
        for path in (prereg_pending, plan_pending, prereg_path, plan_path):
            path.unlink(missing_ok=True)
        raise
    return plan


def verify_preregistration(phase: str, plan: dict) -> None:
    _, _, prereg_path = paths_for(phase)
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    expected_prereg_path = str(prereg_path.relative_to(ROOT))
    if (prereg.get("schema_version") != 4
            or plan.get("schema_version") != 4
            or prereg.get("phase") != phase
            or plan.get("phase") != phase
            or plan.get("preregistration") != expected_prereg_path):
        raise RuntimeError("v4 schema, phase, or preregistration path mismatch")
    if plan.get("protocol") != prereg.get("protocol"):
        raise RuntimeError("v4 protocol changed after preregistration")
    immutable = immutable_groups(plan["groups"])
    design_sha256 = canonical_sha256(immutable)
    if (design_sha256 != prereg.get("design_sha256")
            or design_sha256 != plan.get("design_sha256")
            or immutable != prereg.get("immutable_groups")):
        raise RuntimeError("immutable v4 design changed after preregistration")
    expected_episode_rows = immutable_episodes(episodes_for(plan["groups"]))
    actual_episode_rows = immutable_episodes(plan["episodes"])
    episode_design_sha256 = canonical_sha256(actual_episode_rows)
    if (actual_episode_rows != expected_episode_rows
            or actual_episode_rows != prereg.get("immutable_episodes")
            or episode_design_sha256 != prereg.get("episode_design_sha256")
            or episode_design_sha256 != plan.get("episode_design_sha256")):
        raise RuntimeError("immutable v4 episode contract changed after preregistration")
    expected_diagnostics = (
        None if phase == "calibration"
        else pairwise_factor_diagnostics(
            [row for row in plan["groups"] if row["role"] == TRAIN_ROLE]))
    if prereg.get("design_diagnostics") != expected_diagnostics:
        raise RuntimeError("v4 design diagnostics changed after preregistration")
    current_lock = code_lock()
    if current_lock != prereg.get("code_and_baseline_sha256"):
        changed = sorted(
            key for key in set(current_lock) | set(prereg.get("code_and_baseline_sha256", {}))
            if current_lock.get(key) != prereg.get("code_and_baseline_sha256", {}).get(key))
        raise RuntimeError(f"collection code or baseline changed after lock: {changed}")


def initialize(phase: str, *, allow_create: bool = False) -> dict:
    configure_core(phase)
    _, plan_path, prereg_path = paths_for(phase)
    if not plan_path.exists() and not prereg_path.exists():
        if not allow_create:
            raise RuntimeError(
                "v4 plan is not initialized; use explicit --initialize first")
        return create_plan(phase)
    if not plan_path.exists() or not prereg_path.exists():
        raise RuntimeError("partial v4 initialization; stop for manual audit")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if phase == "calibration":
        validate_calibration_design(plan["groups"])
    else:
        validate_formal_design(plan["groups"])
    verify_preregistration(phase, plan)
    return plan


def audit_collected_groups(plan: dict) -> None:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    seen_sessions: dict[str, str] = {}
    seen_sequences: dict[str, tuple[str, str]] = {}
    seen_context_fingerprints: dict[str, str] = {}
    for episode in plan["episodes"]:
        if episode["status"] != "PASS":
            continue
        session = episode.get("session")
        if not session or session in seen_sessions:
            raise RuntimeError(
                f"missing or duplicate session path: {episode['episode_id']} {session}")
        expected_parent = (core.SESSIONS / episode["session_namespace"]).resolve()
        if (ROOT / session).resolve().parent != expected_parent:
            raise RuntimeError(
                f"session escaped its role namespace: {episode['episode_id']} {session}")
        expected_episode_report = output / "reports" / f"{episode['episode_id']}.json"
        if episode.get("report") != str(expected_episode_report.relative_to(ROOT)):
            raise RuntimeError(f"episode report path changed: {episode['episode_id']}")
        episode_report = json.loads(
            expected_episode_report.read_text(encoding="utf-8"))
        if (episode_report.get("status") != "PASS"
                or Path(episode_report.get("session", "")).resolve()
                != (ROOT / session).resolve()):
            raise RuntimeError(f"episode report provenance mismatch: {episode['episode_id']}")
        seen_sessions[session] = episode["episode_id"]
    for group in plan["groups"]:
        if group["status"] != "PASS":
            continue
        expected_group_report = output / "group_reports" / f"{group['group_id']}.json"
        if group.get("report") != str(expected_group_report.relative_to(ROOT)):
            raise RuntimeError(f"group report path changed: {group['group_id']}")
        report = json.loads(expected_group_report.read_text(encoding="utf-8"))
        expected_sessions = {
            episode["scenario"]: episode["session"]
            for episode in plan["episodes"]
            if episode["group_id"] == group["group_id"]
        }
        if (report.get("status") != "PASS"
                or report.get("source_sessions") != expected_sessions):
            raise RuntimeError(f"group report provenance mismatch: {group['group_id']}")
        fingerprint = report["metrics"]["arena_context_fingerprint_sha256"]
        if plan["phase"] == "calibration":
            if seen_context_fingerprints and fingerprint not in seen_context_fingerprints:
                raise RuntimeError(
                    "calibration context changed while distance was the only allowed factor")
        elif fingerprint in seen_context_fingerprints:
            raise RuntimeError(
                f"cross-group relative context collision: {group['group_id']} "
                f"and {seen_context_fingerprints[fingerprint]}")
        seen_context_fingerprints[fingerprint] = group["group_id"]
        for scenario, digest in report["metrics"]["rgb_sequence_sha256"].items():
            if digest in seen_sequences and seen_sequences[digest][0] != group["group_id"]:
                other_group, other_scenario = seen_sequences[digest]
                raise RuntimeError(
                    "cross-group RGB sequence collision: "
                    f"{group['group_id']}/{scenario} and {other_group}/{other_scenario}")
            seen_sequences[digest] = (group["group_id"], scenario)


def require_blind_unlock(plan: dict) -> None:
    train_groups = [row for row in plan["groups"] if row["role"] == TRAIN_ROLE]
    train_episodes = [row for row in plan["episodes"] if row["role"] == TRAIN_ROLE]
    if (len(train_groups) != 16 or len(train_episodes) != 48
            or any(row["status"] != "PASS" for row in train_groups)
            or any(row["status"] != "PASS" for row in train_episodes)):
        raise RuntimeError("all 16 training groups and 48 episodes must PASS before blind unlock")
    audit_collected_groups(plan)

    prereg_path = FORMAL_OUTPUT / "preregistration.json"
    prereg_sha256 = file_sha256(prereg_path)
    protocol_sha256 = canonical_sha256(plan["protocol"])
    unlock_path = FORMAL_OUTPUT / "blind_unlock.json"
    if not unlock_path.is_file():
        raise RuntimeError(
            "sealed blind collection is locked until a frozen-model manifest is recorded")
    unlock = json.loads(unlock_path.read_text(encoding="utf-8"))
    if (unlock.get("schema_version") != 1
            or unlock.get("collection_design_sha256") != plan["design_sha256"]
            or unlock.get("episode_design_sha256") != plan["episode_design_sha256"]
            or unlock.get("protocol_sha256") != protocol_sha256
            or unlock.get("preregistration_sha256") != prereg_sha256):
        raise RuntimeError("sealed blind unlock is not bound to this collection design")
    manifest_path = project_file(unlock.get("frozen_model_manifest"))
    if (not manifest_path.is_file()
            or file_sha256(manifest_path) != unlock.get("frozen_model_manifest_sha256")):
        raise RuntimeError("sealed blind unlock manifest is missing or changed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_ids = sorted(
        row["group_id"] for row in plan["groups"] if row["role"] == TRAIN_ROLE)
    blind_ids = sorted(
        row["group_id"] for row in plan["groups"] if row["role"] == BLIND_ROLE)
    required_identity = (
        manifest.get("schema_version") == 1
        and manifest.get("collection_design_sha256") == plan["design_sha256"]
        and manifest.get("episode_design_sha256") == plan["episode_design_sha256"]
        and manifest.get("protocol_sha256") == protocol_sha256
        and manifest.get("preregistration_sha256") == prereg_sha256
        and manifest.get("training_source_role") == TRAIN_ROLE
        and manifest.get("training_group_ids") == train_ids
        and manifest.get("excluded_blind_group_ids") == blind_ids
        and manifest.get("selection_gate_status") == "PASS"
        and manifest.get("inner_fold_status") == {"A": "PASS", "B": "PASS"}
        and manifest.get("blind_model_evaluations_before_unlock") == 0
    )
    if not required_identity:
        raise RuntimeError("frozen-model manifest does not satisfy the blind gate contract")
    artifacts = manifest.get("artifacts", {})
    if set(artifacts) != {"checkpoint", "training_config", "selection_report"}:
        raise RuntimeError("frozen-model manifest has an incomplete artifact set")
    for name, record in artifacts.items():
        if not isinstance(record, dict):
            raise RuntimeError(f"invalid frozen artifact record: {name}")
        artifact_path = project_file(record.get("path"))
        if (not artifact_path.is_file()
                or file_sha256(artifact_path) != record.get("sha256")):
            raise RuntimeError(f"frozen artifact is missing or changed: {name}")

    locked_contract = {
        "collection_design_sha256": plan["design_sha256"],
        "episode_design_sha256": plan["episode_design_sha256"],
        "protocol_sha256": protocol_sha256,
        "preregistration_sha256": prereg_sha256,
        "unlock_path": str(unlock_path.relative_to(ROOT)),
        "unlock_sha256": file_sha256(unlock_path),
        "frozen_model_manifest": str(manifest_path.relative_to(ROOT)),
        "frozen_model_manifest_sha256": file_sha256(manifest_path),
        "artifacts": artifacts,
        "training_group_ids": train_ids,
        "excluded_blind_group_ids": blind_ids,
    }
    gate_path = FORMAL_OUTPUT / "blind_gate_lock.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if (gate.get("schema_version") != 1
                or gate.get("locked_contract") != locked_contract
                or gate.get("locked_contract_sha256")
                != canonical_sha256(locked_contract)):
            raise RuntimeError("sealed blind gate changed after its first use")
        return

    blind_groups = [row for row in plan["groups"] if row["role"] == BLIND_ROLE]
    blind_episodes = [row for row in plan["episodes"] if row["role"] == BLIND_ROLE]
    if (len(blind_groups) != 8 or len(blind_episodes) != 24
            or any(row["status"] != "PENDING" for row in blind_groups)
            or any(row["status"] != "PENDING" for row in blind_episodes)
            or any(any(field in row for field in ("session", "report", "started_at_utc"))
                   for row in blind_episodes)):
        raise RuntimeError("first blind unlock requires an untouched 8-group/24-episode set")
    sealed_session_root = core.SESSIONS / "v4_sealed_blind"
    if sealed_session_root.exists() and any(sealed_session_root.iterdir()):
        raise RuntimeError("sealed blind session namespace is not empty before first unlock")
    gate = {
        "schema_version": 1,
        "created_at_utc": core.utc_now(),
        "locked_contract": locked_contract,
        "locked_contract_sha256": canonical_sha256(locked_contract),
    }
    pending = gate_path.with_suffix(".json.pending")
    if pending.exists():
        raise RuntimeError("partial blind gate lock exists; manual audit is required")
    core.write_json(pending, gate)
    if gate_path.exists():
        pending.unlink(missing_ok=True)
        raise RuntimeError("blind gate lock was created concurrently")
    pending.replace(gate_path)


def assert_no_recorded_failures(plan: dict) -> None:
    failed_groups = [row["group_id"] for row in plan["groups"]
                     if row["status"] == "FAIL"]
    failed_episodes = [row["episode_id"] for row in plan["episodes"]
                       if row["status"] == "FAIL"]
    if failed_groups or failed_episodes or plan.get("status") == "FAIL":
        raise RuntimeError(
            "collection contains a recorded failure; manual audit is required before resume: "
            f"groups={failed_groups}, episodes={failed_episodes}")


def run_group(phase: str, plan: dict, group_id: str,
              allow_sealed_blind: bool) -> None:
    matches = [group for group in plan["groups"] if group["group_id"] == group_id]
    if len(matches) != 1:
        raise KeyError(group_id)
    group = matches[0]
    assert_no_recorded_failures(plan)
    verify_preregistration(phase, plan)
    if group["role"] == BLIND_ROLE:
        if not allow_sealed_blind:
            raise RuntimeError("sealed blind group requires --allow-sealed-blind")
        require_blind_unlock(plan)
    episodes = [row for row in plan["episodes"] if row["group_id"] == group_id]
    if len(episodes) != len(SCENARIOS):
        raise RuntimeError(f"group triplet is incomplete in plan: {group_id}")
    for episode in episodes:
        if episode["status"] == "PENDING":
            verify_preregistration(phase, plan)
            core.execute_episode(plan, episode)
        elif episode["status"] != "PASS":
            raise RuntimeError(f"cannot resume failed group without manual audit: {group_id}")
    if all(episode["status"] == "PASS" for episode in episodes):
        if group["status"] in {"PENDING", "RUNNING"}:
            core.validate_group(plan, group_id)
        elif group["status"] != "PASS":
            raise RuntimeError(f"group validation is not recoverable automatically: {group_id}")
    if group["status"] != "PASS":
        raise RuntimeError(f"group did not reach PASS: {group_id}")
    verify_preregistration(phase, plan)
    audit_collected_groups(plan)


def run_pending_groups(phase: str, plan: dict, role: str, count: int,
                       allow_sealed_blind: bool) -> None:
    if count <= 0:
        raise ValueError("--group-count must be positive")
    pending = [group for group in plan["groups"]
               if group["role"] == role and group["status"] == "PENDING"]
    for group in pending[:count]:
        run_group(phase, plan, group["group_id"], allow_sealed_blind)


def summary(plan: dict) -> dict:
    return {
        "phase": plan["phase"],
        "status": plan["status"],
        "design_sha256": plan["design_sha256"],
        "groups": len(plan["groups"]),
        "episodes": len(plan["episodes"]),
        "group_status": dict(Counter(row["status"] for row in plan["groups"])),
        "episode_status": dict(Counter(row["status"] for row in plan["episodes"])),
        "role_groups": dict(Counter(row["role"] for row in plan["groups"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("calibration", "formal"))
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--group-id")
    parser.add_argument("--group-count", type=int)
    parser.add_argument("--role", choices=(TRAIN_ROLE, BLIND_ROLE))
    parser.add_argument("--allow-sealed-blind", action="store_true")
    args = parser.parse_args()
    actions = sum(bool(value) for value in (
        args.initialize, args.audit, args.group_id, args.group_count is not None))
    if actions != 1:
        parser.error("choose exactly one of --initialize, --audit, --group-id, --group-count")
    if args.phase == "calibration" and args.role is not None:
        parser.error("--role is not used for calibration")
    if args.initialize and (args.role is not None or args.allow_sealed_blind):
        parser.error("--initialize does not accept execution authorization flags")
    plan = initialize(args.phase, allow_create=args.initialize)
    if args.audit:
        audit_collected_groups(plan)
    elif args.group_id:
        run_group(args.phase, plan, args.group_id, args.allow_sealed_blind)
    elif args.group_count is not None:
        role = CAL_ROLE if args.phase == "calibration" else (args.role or TRAIN_ROLE)
        run_pending_groups(
            args.phase, plan, role, args.group_count, args.allow_sealed_blind)
    print(json.dumps(summary(plan), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
