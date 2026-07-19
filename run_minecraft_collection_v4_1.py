"""Fail-closed V4.1 recovery protocol for controlled Minecraft collection.

V4 stopped at its first formal group because the distance-only calibration did
not cover oblique revisit poses and because a far, chunk-corner coordinate
introduced a transient client-rendering difference.  This runner deliberately
does not rewrite that failed preregistration.  It adds two new, isolated plans:

* ten calibration groups excluded from learning, including an exact repeated
  worst-case render preflight and a 4-pose x 2-distance boundary matrix;
* a new 16-train / 8-sealed-blind formal plan at one verified near-spawn anchor.

The original V4 code, baseline and distance-calibration evidence remain hashed.
The existing fully-out visual gate is retained without relaxation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import run_minecraft_collection_v4 as v4
from verify_v41_frozen_model_inputs import (
    EXPECTED_FROZEN_MODEL_INPUTS,
    canonical_sha256 as frozen_inputs_sha256,
)


ROOT = Path(__file__).resolve().parent
PROJECT_PYTHON = ROOT / ".venv/bin/python"
OLD_CAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4_calibration"
OLD_FORMAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4"
CAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4_1_calibration"
FORMAL_OUTPUT = ROOT / "outputs/minecraft_collection_v4_1"
ANCHOR = [8, -59, 16]
CAL_ROLE = v4.CAL_ROLE
TRAIN_ROLE = v4.TRAIN_ROLE
BLIND_ROLE = v4.BLIND_ROLE
CAL_SESSION_NAMESPACE = "v41_calibration"
TRAIN_SESSION_NAMESPACE = "v41_train"
BLIND_SESSION_NAMESPACE = "v41_sealed_blind"
CALIBRATION_HARD_MASK_RANGE = (0.040, 0.130)
MASK_MARGIN = 0.005
MASK_GRID = 0.005
REPEATABILITY_MASK_DELTA_MAX = 0.002
FROZEN_MODEL_INPUTS = copy.deepcopy(EXPECTED_FROZEN_MODEL_INPUTS)
FROZEN_MODEL_INPUTS_ROOT_SHA256 = frozen_inputs_sha256(FROZEN_MODEL_INPUTS)
EPISODE_CHECK_KEYS = {
    "manifest_complete", "version_lock", "scenario_identity",
    "target_raycast_distance_exact", "scene_fingerprints_present",
    "render_contract_exact", "expected_tick_count", "tick_indices_sequential",
    "input_precedes_state", "action_shape_finite", "attack_schedule_exact",
    "tracked_target_locked_from_start", "voxel_target_matches_tracked_state",
    "scenario_state_transition", "view_exit_and_revisit", "rgb_manifest_counts",
    "rgb_schedule_accounted", "rgb_drop_rate_below_5pct", "rgb_frame_alignment",
    "rgb_files_clean", "privacy_fields_absent",
}
GROUP_CHECK_KEYS = {
    "complete_pass_triplet", "rgb_drop_contract", "manifest_identity_exact",
    "scene_fingerprint_triplet_exact", "rgb_tick_schedule_exact",
    "camera_sequence_exact", "player_sequence_exact",
    "exit_revisit_protocol_present", "final_target_is_spatially_offset",
    "pre_event_visual_match", "fully_out_visual_match",
    "negative_action_visual_match", "stable_revisit_state_contrast",
    "stable_revisit_states_correct", "counterfactual_mask_nonempty_bounded",
    "counterfactual_mask_temporally_stable", "counterfactual_bbox_contract",
}
GROUP_METRIC_KEYS = {
    "rgb_per_episode", "rgb_drop_counts_raw", "pre_event_mean_mae",
    "pre_event_high_amplitude_fraction_max", "fully_out_mean_mae",
    "fully_out_high_amplitude_fraction_max", "no_attack_vs_attack_miss_mean_mae",
    "stable_revisit_mean_mae", "stable_to_pre_event_mae_ratio",
    "stable_revisit_observations", "stable_revisit_ticks",
    "final_target_view_angle_deg", "mask_fraction_mean", "mask_fraction_range",
    "mask_temporal_iou_mean", "mask_bbox_range", "mask_bbox_margin_min_px",
    "initial_scene_fingerprint_sha256", "arena_context_fingerprint_sha256",
    "rgb_sequence_sha256",
}
TRAINING_SELECTION_POLICY = {
    "fold_rule": "ALL_FOLDS_MUST_PASS",
    "pair_passes": 4,
    "fold_state_replays": 128,
    "fold_optimizer_steps": 64,
    "final_state_replays": 256,
    "final_optimizer_steps": 128,
    "final_fit_sanity": {
        "rule": "ALL_PARTITIONS_MUST_PASS",
        "purpose": (
            "non-selective regression gate on the fixed all-group refit; never used "
            "for checkpoint or hyperparameter selection"
        ),
        "evaluations": {
            "final_on_A": {"evaluation_fold": "A", "reference_fold": "B"},
            "final_on_B": {"evaluation_fold": "B", "reference_fold": "A"},
        },
        "metric_policy": "identical locked latent and RGB thresholds used for each fold",
    },
    "dataset_views": {
        "view_ids": ["initial_clean", "stable_revisit"],
        "pair_alignment": "exact source tick, frame, camera and zero-action interval",
        "selection_policy": {
            "initial_clean": (
                "last zero-action RGB observation at the initial camera before scripted "
                "motion, at least 8 RGB observations after the first destroyed observation"
            ),
            "stable_revisit": "maximum tick in the validated stable_revisit_ticks set",
        },
    },
    "counterfactual_mask": {
        "image_size_wh": [640, 360],
        "rgb_difference": "maximum absolute uint8 channel difference",
        "difference_threshold_inclusive": 8,
        "connected_components_connectivity": 8,
        "component_selection": "single largest non-background component",
        "minimum_largest_component_fraction": 0.80,
        "morphological_close_kernel_hw": [5, 5],
        "dilation_kernel_hw": [3, 3],
        "dilation_iterations": 1,
        "contour_policy": "exactly one external contour, then fill",
        "minimum_mask_pixels": 500,
        "maximum_mask_fraction": 0.13,
        "maximum_outside_pair_rgb_mae": 0.50,
        "artifact_values": [0, 255],
        "artifact_equality": "bitwise equal to independent recomputation from receipt-bound paired RGB",
    },
    "latent_cache": {
        "encoder": "vit-l-20-shallow-encoder",
        "input": "receipt-bound RGB converted to float32 [0,1], then 2*x-1",
        "posterior": "encoder distribution mean",
        "scaling_factor": 0.07843137255,
        "reshape": "b (h w) c -> b c h w with h=18,w=32",
        "dtype": "torch.float32",
        "device": "mps",
        "artifact_equality": "bitwise equal to independent frozen-VAE recomputation",
    },
    "execution": {
        "training_configuration": {
            "architecture": "token_mixing_invariant_v4_k5_frozen_norm",
            "adapter_parameters": 156497,
            "trainable_parameters": 154449,
            "dataset_root": "outputs/minecraft_collection_v4_1/training/dataset",
            "initialization_policy": "direct restore of the single preregistered V4 baseline",
            "initial_module_sha256": "59af9246fc067a03e20fd42fb7a6c805ae1d0fc9b58a8ac047dd7cebebbf022a",
            "warmstart_v3": False,
            "mixer_kernel_size": 5,
            "initial_gate": 0.2,
            "freeze_token_norm_affine": True,
            "pair_accumulation": True,
            "gradient_diagnostics": False,
            "optimizer": "AdamW",
            "learning_rate": 0.00005,
            "weight_decay": 0.0,
            "gradient_clip_l2_max": 1.0,
            "outside_loss_weight": 0.05,
            "pixel_loss_weight": 1.0,
            "minimum_loss_reduction": 0.02,
            "destroyed_loss_weight": 1.0,
            "intact_loss_weight": 1.0,
            "destroyed_pixel_max_multiplier": 1.0,
            "destroyed_pixel_area_start": 0.05,
            "destroyed_pixel_area_full": 0.085,
            "supervision_timesteps": [299, 99],
            "snapshot_policy": "explicit_equal_weight_timesteps",
            "ddim_steps": 10,
            "context_frames": 8,
            "window_mode": "exact",
            "sampler": "ddim",
            "seed": 20260716,
            "fold_inner_split": True,
            "final_fit_inner_split": False,
            "fold_validate_every": 128,
            "final_fit_validate_every": 256,
        },
        "latent_evaluation": {
            "seed": 20260716,
            "groups_per_fold": 8,
            "views_per_group": 2,
            "states_per_view": 2,
            "ddim_steps": 10,
            "context_frames": 8,
            "window_mode": "exact",
            "sampler": "ddim",
        },
        "rgb_evaluation": {
            "base_seed": 7120713,
            "gate_scale": 1.0,
            "screen_mode": True,
            "mean_mae_limit": 25.0,
            "maximum_destroyed_mae_limit": 45.0,
            "ddim_steps": 10,
            "context_frames": 8,
            "window_mode": "exact",
            "sampler": "ddim",
        },
    },
    "latent": {
        "relative_final_x0_loss_reduction_min": 0.02,
        "mean_retrieval_accuracy_min": 0.75,
        "each_state_retrieval_accuracy_min": 0.75,
        "minimum_group_retrieval_accuracy_min": 0.50,
        "minimum_group_correct_state_margin_exclusive_min": 0.0,
    },
    "rgb": {
        "correct_pair_wins_min": 12,
        "correct_pair_total": 16,
        "individual_state_wins_min": 24,
        "individual_state_total": 32,
        "mean_correct_pair_advantage_exclusive_min": 0.0,
        "mean_inside_outside_effect_ratio_exclusive_min": 1.0,
        "inside_outside_effect_ratio_formula": (
            "mean(inside_effect)/max(mean(outside_effect),1e-12)"
        ),
        "mean_intact_mask_mae_max": 25.0,
        "mean_destroyed_mask_mae_max": 25.0,
        "maximum_destroyed_mask_mae_max": 45.0,
        "zero_mask_rgb_bitwise_equal": True,
        "zero_mask_latent_bitwise_equal": True,
    },
}

OLD_CAL_DESIGN_SHA256 = "8a1868a9f5d55e78aa7985da1f6978b331fc17e05af2115ff7c0594bf113b83f"
OLD_CAL_EPISODE_DESIGN_SHA256 = "81fc7e0d8b05afce7374951a80e27aa5a5cd4cdfa741fbfa422202ad620dcf26"
OLD_CAL_PLAN_SHA256 = "5a01cb992bf0900f803c51bcad37455dda1752e23d1d0c1b84c93ec9e1c57206"
OLD_CAL_PREREG_SHA256 = "a5452be6c97d7d169b7e62b15c264c0733995c3887fefbfbf7918e22a5306ca6"
OLD_CAL_GROUP_REPORT_SHA256 = {
    "C00": "fd2a725ef3470e6c39aaea08d0e4b9b13a8c6d644c14199d14fd1056914fbcba",
    "C01": "d4d108328658670d8cd8d2095c2cd6b8d6a47adeeb96384ad2d43332d1d0da39",
    "C02": "8d43f993a307fe272f9c46f70956e4634c051b6d0447e2ebaa97cf4817c4c44b",
    "C03": "f8a3eef6eed2eae823bb0b4287758ed43d168a842cd3fe144fd647a1b0924f30",
}
OLD_FORMAL_DESIGN_SHA256 = "ce44da4cf1937d7dc656140d3dee5d84348e09a631fb8cbbae2326928243c679"
OLD_FORMAL_EPISODE_DESIGN_SHA256 = "a3bb495cb88039f27caedd033e18a499d89a2a104ffdd8dd5634b08ebad938eb"
OLD_FORMAL_PLAN_SHA256 = "4dea439f08194cc5680d1d348a823c97a6c95b3a562abfd447cd2fb133a0a9ba"
OLD_FORMAL_PREREG_SHA256 = "c7c74de177b46f78d3ad56fbd78adf70c030521417bfc259bcbd410bcf69d6ec"
OLD_T00_REPORT_SHA256 = "1dfe1dbe03f24d0f96cc746c4cbd841fecd874e24c1f1e98f1931bf7c096869a"
OLD_T00_EPISODE_REPORT_SHA256 = {
    "T00_break_revisit": "3067d9ccb7fb8748a76ff8ebb9af473e6f5242b8132653e6ea7f9ea209572374",
    "T00_no_attack_revisit": "cdd733edc96c0a028a458ea76ee8ad93abb07a76422eddec4c1d8eb0c2500cd8",
    "T00_attack_miss": "9a4b2da225327cf3cbbb936af770e5e140701f3a07f892e139c26091762e55f2",
}

_ORIGINAL_CODE_LOCK = v4.code_lock
_ORIGINAL_PROTOCOL = v4.protocol
_ORIGINAL_VERIFY = v4.verify_preregistration
_ORIGINAL_AUDIT = v4.audit_collected_groups
_ORIGINAL_REQUIRE_BLIND_UNLOCK = v4.require_blind_unlock
_ORIGINAL_VALIDATE_CALIBRATION = v4.validate_calibration_design
_ORIGINAL_VALIDATE_FORMAL = v4.validate_formal_design
_ORIGINAL_EXECUTE_EPISODE = v4.core.execute_episode
_ORIGINAL_VALIDATE_GROUP = v4.core.validate_group


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_file_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def _json_file_sha256(value: object) -> str:
    return hashlib.sha256(_json_file_bytes(value)).hexdigest()


def verify_frozen_model_input_files(*, deep: bool) -> dict:
    """Rehash the predeclared artifacts; optionally run registry/schema checks."""
    for name, spec in FROZEN_MODEL_INPUTS.items():
        value = spec["path"]
        path = ROOT / value
        if (path.is_symlink() or not path.is_file()
                or path.resolve().relative_to(ROOT.resolve()).as_posix() != value
                or path.stat().st_size != spec["bytes"]
                or _sha256(path) != spec["sha256"]):
            raise RuntimeError(f"frozen V4.1 model input changed: {name}")
    if deep:
        verifier = ROOT / "verify_v41_frozen_model_inputs.py"
        with tempfile.TemporaryDirectory(
                prefix="v41_frozen_inputs_", dir=ROOT / "outputs") as tmp:
            report_path = Path(tmp) / "report.json"
            result = subprocess.run([
                str(PROJECT_PYTHON), str(verifier), "--output", str(report_path),
            ], cwd=ROOT, text=True, capture_output=True, check=False)
            if result.returncode != 0 or not report_path.is_file():
                raise RuntimeError(
                    "deep frozen-model-input verification failed: "
                    + (result.stdout + result.stderr)[-4000:])
            report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("schema")
                != "oasis_v41_frozen_model_inputs_verification"
                or report.get("schema_version") != 1
                or report.get("status") != "PASS"
                or report.get("frozen_model_inputs") != FROZEN_MODEL_INPUTS
                or report.get("frozen_model_inputs_root_sha256")
                != FROZEN_MODEL_INPUTS_ROOT_SHA256):
            raise RuntimeError("deep frozen-model-input report changed")
    return copy.deepcopy(FROZEN_MODEL_INPUTS)


def code_lock() -> dict[str, str]:
    """Extend the untouched V4 lock with the V4.1 runner and design tests."""
    lock = dict(_ORIGINAL_CODE_LOCK())
    for path in (
        Path(__file__),
        ROOT / "test_minecraft_collection_v4_1_design.py",
        ROOT / "verify_v41_frozen_training.py",
        ROOT / "build_v41_training_collection_lock.py",
        ROOT / "recover_v41_receipts.py",
        ROOT / "train_spatial_adapter_onpolicy_multiview.py",
        ROOT / "eval_spatial_adapter_v41_latent.py",
        ROOT / "eval_spatial_adapter_v41_rgb.py",
        ROOT / "spatial_state_adapter.py",
        ROOT / "eval_token_mixing_v4_2_formal_rgb.py",
        ROOT / "build_v41_canonical_warmstart.py",
        ROOT / "verify_v41_frozen_model_inputs.py",
        ROOT / "build_minecraft_spatial_adapter_v41_dataset.py",
        ROOT / "prepare_minecraft_spatial_adapter_multiview_v41.py",
        ROOT / "encode_minecraft_spatial_adapter_multiview_v41.py",
        ROOT / "run_token_mixing_v41_twofold_workflow.py",
        ROOT / "bridge_state.py",
        ROOT / "state_condition_adapter.py",
        ROOT / "attention.py",
        ROOT / "train_spatial_adapter_multigroup_cached.py",
        ROOT / "oasis_engine.py",
        ROOT / "dit.py",
        ROOT / "vae.py",
        ROOT / "utils.py",
        ROOT / "train_spatial_adapter_onpolicy_ddim.py",
        ROOT / "overfit_spatial_adapter_transition_pair.py",
        ROOT / "video_io.py",
        ROOT / ".venv/pyvenv.cfg",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
        lock[str(path.relative_to(ROOT))] = _sha256(path)
    return lock


def _group(
    *, group_id: str, role: str, fold: str, scene_id: str, scene_seed: int,
    arena: int, layout: int, block_id: str, distance: int, camera: int,
    pose: int, namespace: str,
) -> dict:
    yaw, pitch = v4.POSES_DEG[pose]
    return v4.finish_group({
        "group_id": group_id,
        "role": role,
        "fold": fold,
        "scene_id": scene_id,
        "scene_seed": scene_seed,
        "arena_variant": arena,
        "layout_variant": layout,
        "target_block_id": block_id,
        "target_block_pos": list(ANCHOR),
        "distance_level": distance,
        "target_eye_distance": v4.DISTANCES_M[distance],
        "camera_variant": camera,
        "pose_variant": pose,
        "revisit_yaw_offset_deg": yaw,
        "revisit_pitch_offset_deg": pitch,
        "session_namespace": namespace,
    })


def calibration_rows() -> list[dict]:
    rows = []
    # R00/R01 are independent repetitions of the V4 T00 worst case, changing
    # only the absolute coordinate to the already verified near-spawn anchor.
    for index in range(2):
        rows.append(_group(
            group_id=f"R{index:02d}", role=CAL_ROLE, fold="CAL_RENDER_REPEAT",
            scene_id=f"v41_cal_render_repeat_{index}",
            scene_seed=202607154000 + 2 * index,
            arena=0, layout=0, block_id="minecraft:grass_block",
            distance=0, camera=0, pose=0, namespace=CAL_SESSION_NAMESPACE,
        ))

    # R02--R09 calibrate every revisit pose at both distance boundaries.  Near
    # and far rows use different camera/pose pairings, and the four materials
    # are balanced once at each distance.  This estimates an engineering
    # envelope; it is not a fully crossed causal factor experiment.
    near_materials = (
        "minecraft:stone", "minecraft:dirt",
        "minecraft:grass_block", "minecraft:oak_log",
    )
    far_materials = (
        "minecraft:grass_block", "minecraft:oak_log",
        "minecraft:stone", "minecraft:dirt",
    )
    next_index = 2
    for pose in range(4):
        for distance in (0, 3):
            camera = pose if distance == 0 else (pose + 1) % 4
            material = near_materials[pose] if distance == 0 else far_materials[pose]
            rows.append(_group(
                group_id=f"R{next_index:02d}", role=CAL_ROLE,
                fold="CAL_POSE_DISTANCE",
                scene_id=f"v41_cal_pose{pose}_distance{distance}",
                scene_seed=202607154000 + 2 * next_index,
                arena=0, layout=0, block_id=material,
                distance=distance, camera=camera, pose=pose,
                namespace=CAL_SESSION_NAMESPACE,
            ))
            next_index += 1
    validate_calibration_design(rows)
    return rows


def formal_rows() -> list[dict]:
    rows = []
    next_layout = Counter()
    for index, (_, fold, material, arena, distance, camera, pose) in enumerate(
            v4.TRAIN_MATRIX):
        layout = next_layout[arena]
        next_layout[arena] += 1
        rows.append(_group(
            group_id=f"N{index:02d}", role=TRAIN_ROLE, fold=fold,
            scene_id=f"v41_train_N{index:02d}",
            scene_seed=202607155000 + index,
            arena=arena, layout=layout, block_id=v4.BLOCK_IDS[material],
            distance=distance, camera=camera, pose=pose,
            namespace=TRAIN_SESSION_NAMESPACE,
        ))
    for index, (_, material, arena, layout, distance, camera, pose) in enumerate(
            v4.BLIND_MATRIX):
        rows.append(_group(
            group_id=f"Z{index:02d}", role=BLIND_ROLE, fold="BLIND",
            scene_id=f"v41_blind_Z{index:02d}",
            scene_seed=202607156000 + index,
            arena=arena, layout=layout, block_id=v4.BLOCK_IDS[material],
            distance=distance, camera=camera, pose=pose,
            namespace=BLIND_SESSION_NAMESPACE,
        ))
    validate_formal_design(rows)
    return rows


def validate_calibration_design(rows: list[dict]) -> None:
    if len(rows) != 10:
        raise AssertionError("V4.1 calibration must contain exactly ten groups")
    v4.validate_unique_scene_contracts(
        rows, require_unique_target=False, require_unique_blueprint=False)
    if {row["group_id"] for row in rows} != {f"R{i:02d}" for i in range(10)}:
        raise AssertionError("V4.1 calibration group IDs changed")
    if any(row["role"] != CAL_ROLE for row in rows):
        raise AssertionError("V4.1 calibration role contamination")
    if {tuple(row["target_block_pos"]) for row in rows} != {tuple(ANCHOR)}:
        raise AssertionError("V4.1 calibration anchor changed")
    if {row["session_namespace"] for row in rows} != {CAL_SESSION_NAMESPACE}:
        raise AssertionError("V4.1 calibration namespace changed")
    for field, value in (("arena_variant", 0), ("layout_variant", 0)):
        if {row[field] for row in rows} != {value}:
            raise AssertionError(f"V4.1 calibration changed controlled field: {field}")
    if {row["scene_seed"] % 2 for row in rows} != {0}:
        raise AssertionError("V4.1 calibration seed parity changed")
    if len({row["blueprint_sha256"] for row in rows}) != 1:
        raise AssertionError("V4.1 calibration relative context changed")

    repeats = rows[:2]
    repeat_fields = (
        "target_block_id", "target_block_pos", "distance_level",
        "target_eye_distance", "camera_variant", "pose_variant",
        "revisit_yaw_offset_deg", "revisit_pitch_offset_deg",
        "arena_variant", "layout_variant", "blueprint_sha256",
    )
    if any(repeats[0][field] != repeats[1][field] for field in repeat_fields):
        raise AssertionError("V4.1 render repeat is not an exact factor repeat")
    if (repeats[0]["target_block_id"] != "minecraft:grass_block"
            or repeats[0]["distance_level"] != 0
            or repeats[0]["camera_variant"] != 0
            or repeats[0]["pose_variant"] != 0):
        raise AssertionError("V4.1 render repeat no longer reproduces the T00 worst case")

    boundary = rows[2:]
    expected = {(pose, distance) for pose in range(4) for distance in (0, 3)}
    actual = {(row["pose_variant"], row["distance_level"]) for row in boundary}
    if actual != expected:
        raise AssertionError("V4.1 pose-distance boundary matrix changed")
    for row in boundary:
        expected_camera = (row["pose_variant"] if row["distance_level"] == 0
                           else (row["pose_variant"] + 1) % 4)
        if row["camera_variant"] != expected_camera:
            raise AssertionError("V4.1 boundary camera/pose mapping changed")
    if len({(row["camera_variant"], row["pose_variant"]) for row in boundary}) != 8:
        raise AssertionError("V4.1 boundary camera/pose coverage regressed")
    if Counter(row["target_block_id"] for row in boundary) != Counter(
            {block_id: 2 for block_id in v4.BLOCK_IDS}):
        raise AssertionError("V4.1 boundary material balance changed")


def validate_formal_design(rows: list[dict]) -> None:
    if len(rows) != 24:
        raise AssertionError("V4.1 formal design must contain 24 groups")
    v4.validate_unique_scene_contracts(
        rows, require_unique_target=False, require_unique_blueprint=True)
    train = [row for row in rows if row["role"] == TRAIN_ROLE]
    blind = [row for row in rows if row["role"] == BLIND_ROLE]
    if len(train) != 16 or len(blind) != 8:
        raise AssertionError("V4.1 formal design must be 16 train / 8 sealed blind")
    if {tuple(row["target_block_pos"]) for row in rows} != {tuple(ANCHOR)}:
        raise AssertionError("V4.1 formal anchor changed")
    if {row["group_id"] for row in train} != {f"N{i:02d}" for i in range(16)}:
        raise AssertionError("V4.1 training group IDs changed")
    if {row["group_id"] for row in blind} != {f"Z{i:02d}" for i in range(8)}:
        raise AssertionError("V4.1 blind group IDs changed")
    if {row["session_namespace"] for row in train} != {TRAIN_SESSION_NAMESPACE}:
        raise AssertionError("V4.1 training namespace changed")
    if {row["session_namespace"] for row in blind} != {BLIND_SESSION_NAMESPACE}:
        raise AssertionError("V4.1 blind namespace changed")
    if {row["layout_variant"] for row in train} != set(range(4)):
        raise AssertionError("V4.1 training layouts must be 0--3")
    if {row["layout_variant"] for row in blind} != {4, 5}:
        raise AssertionError("V4.1 blind layouts must be 4--5")

    for fold in ("A", "B"):
        subset = [row for row in train if row["fold"] == fold]
        if len(subset) != 8:
            raise AssertionError(f"V4.1 fold {fold} must contain eight groups")
        if Counter(row["target_block_id"] for row in subset) != Counter(
                {block_id: 2 for block_id in v4.BLOCK_IDS}):
            raise AssertionError(f"V4.1 material balance failed in fold {fold}")
        for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
            v4.assert_factor_count(subset, key, 2)
    for block_id in v4.BLOCK_IDS:
        material = [row for row in train if row["target_block_id"] == block_id]
        for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
            if {row[key] for row in material} != set(range(4)):
                raise AssertionError(f"V4.1 material coverage failed: {block_id} {key}")
    if Counter(row["target_block_id"] for row in blind) != Counter(
            {block_id: 2 for block_id in v4.BLOCK_IDS}):
        raise AssertionError("V4.1 blind material balance failed")
    for key in ("arena_variant", "distance_level", "camera_variant", "pose_variant"):
        v4.assert_factor_count(blind, key, 2)
    for field in ("scene_id", "scene_seed", "blueprint_sha256", "scene_contract_sha256"):
        train_values = {row[field] for row in train}
        blind_values = {row[field] for row in blind}
        if train_values & blind_values:
            raise AssertionError(f"V4.1 train/blind scene leakage: {field}")
    diagnostics = v4.pairwise_factor_diagnostics(train)
    if (diagnostics["total_covered_cells_of_96"] < 70
            or diagnostics["total_squared_deviation"] > 56
            or any(item["covered_cells_of_16"] < 9
                   or item["max_cell_count"] > 3
                   for item in diagnostics["pairs"].values())):
        raise AssertionError("V4.1 pairwise factor coverage regressed")


def derive_formal_mask_range(ranges: list[list[float]]) -> list[float]:
    """Apply a preregistered 0.5%-margin, 0.5%-grid boundary rule."""
    if not ranges or any(len(item) != 2 for item in ranges):
        raise ValueError("mask calibration ranges are missing")
    flattened = [float(value) for item in ranges for value in item]
    if any(not math.isfinite(value) for value in flattened):
        raise ValueError("mask calibration ranges contain non-finite values")
    if any(not 0.0 <= item[0] <= item[1] <= 1.0 for item in ranges):
        raise ValueError("mask calibration ranges are invalid")
    observed_low = min(float(item[0]) for item in ranges)
    observed_high = max(float(item[1]) for item in ranges)
    low = math.floor((observed_low - MASK_MARGIN + 1.0e-12) / MASK_GRID) * MASK_GRID
    high = math.ceil((observed_high + MASK_MARGIN - 1.0e-12) / MASK_GRID) * MASK_GRID
    low, high = round(low, 3), round(high, 3)
    if (low < CALIBRATION_HARD_MASK_RANGE[0]
            or high > CALIBRATION_HARD_MASK_RANGE[1]):
        raise RuntimeError(
            f"expanded calibration range exceeds hard safety range: "
            f"observed={observed_low, observed_high} expanded={low, high}")
    if not (low <= observed_low and high >= observed_high and low < high):
        raise RuntimeError(
            f"calibration cannot be bounded safely: observed={observed_low, observed_high} "
            f"derived={low, high}")
    return [low, high]


def protocol(phase: str) -> dict:
    policy = dict(_ORIGINAL_PROTOCOL(phase))
    group_policy = dict(policy["group_validation_policy"])
    policy.update({
        "protocol_revision": "4.1",
        "coordinate_policy": (
            "all groups use verified near-spawn anchor [8,-59,16]; scene isolation is "
            "defined by reset, layout, seed, blueprint, contract, and namespace"),
        "v4_failure_policy": (
            "the immutable failed V4 T00 is excluded from learning and cannot be retried"),
        "fully_out_gate_policy": (
            "retain the original all-angle>=70 visual gate and thresholds unchanged"),
        "training_selection_policy": TRAINING_SELECTION_POLICY,
        "frozen_model_inputs_root_sha256": FROZEN_MODEL_INPUTS_ROOT_SHA256,
        "blind_scope_claim": (
            "protocol-sealed, anchor-fixed and layout-disjoint; not cryptographically "
            "sealed and not evidence of cross-location generalization"),
        "validation_python": ".venv/bin/python",
    })
    if phase == "calibration":
        group_policy["stable_mask_fraction_range"] = list(
            CALIBRATION_HARD_MASK_RANGE)
        policy["calibration_design"] = (
            "two restart/reset repeats plus four poses at both 1.8m and 2.1m; "
            "boundary rows balance all four materials and calibration data are "
            "excluded from learning; this is an engineering envelope, not a fully "
            "crossed causal factor design")
        policy["formal_mask_derivation"] = {
            "margin_fraction": MASK_MARGIN,
            "grid_fraction": MASK_GRID,
            "hard_range": list(CALIBRATION_HARD_MASK_RANGE),
            "rule": "floor(min-margin) and ceil(max+margin) to the fixed grid",
        }
    else:
        evidence = calibration_gate()
        group_policy["stable_mask_fraction_range"] = list(
            evidence["derived_formal_mask_fraction_range"])
        policy["calibration_design"] = (
            "formal threshold derived only after the locked V4.1 calibration passed")
        policy["formal_mask_derivation"] = evidence["formal_mask_derivation"]
    policy["group_validation_policy"] = group_policy
    return policy


def _historical_distance_evidence() -> dict:
    plan_path = OLD_CAL_OUTPUT / "plan.json"
    prereg_path = OLD_CAL_OUTPUT / "preregistration.json"
    if not plan_path.is_file() or not prereg_path.is_file():
        raise RuntimeError("locked V4 distance calibration is missing")
    if (_sha256(plan_path) != OLD_CAL_PLAN_SHA256
            or _sha256(prereg_path) != OLD_CAL_PREREG_SHA256):
        raise RuntimeError("locked V4 distance calibration identity changed")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (plan.get("design_sha256") != OLD_CAL_DESIGN_SHA256
            or plan.get("episode_design_sha256") != OLD_CAL_EPISODE_DESIGN_SHA256):
        raise RuntimeError("locked V4 distance calibration design changed")
    _ORIGINAL_VALIDATE_CALIBRATION(plan["groups"])

    # Verify under the exact original V4 globals.  The temporary substitution
    # is local to this process and is always restored before returning.
    current_output, current_lock = v4.CAL_OUTPUT, v4.code_lock
    try:
        v4.CAL_OUTPUT = OLD_CAL_OUTPUT
        v4.code_lock = _ORIGINAL_CODE_LOCK
        _ORIGINAL_VERIFY("calibration", plan)
        _ORIGINAL_AUDIT(plan)
    finally:
        v4.CAL_OUTPUT = current_output
        v4.code_lock = current_lock
    if (plan.get("status") != "PASS"
            or any(row.get("status") != "PASS" for row in plan["groups"])
            or any(row.get("status") != "PASS" for row in plan["episodes"])):
        raise RuntimeError("locked V4 distance calibration is not fully PASS")
    results = []
    for group in plan["groups"]:
        report_path = OLD_CAL_OUTPUT / "group_reports" / f"{group['group_id']}.json"
        if _sha256(report_path) != OLD_CAL_GROUP_REPORT_SHA256[group["group_id"]]:
            raise RuntimeError(f"historical report identity changed: {group['group_id']}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "PASS":
            raise RuntimeError(f"historical calibration report failed: {group['group_id']}")
        results.append({
            "group_id": group["group_id"],
            "distance_level": group["distance_level"],
            "requested_distance_m": group["target_eye_distance"],
            "mask_fraction_range": report["metrics"]["mask_fraction_range"],
            "mask_fraction_mean": report["metrics"]["mask_fraction_mean"],
            "report_sha256": _sha256(report_path),
        })
    return {
        "plan": str(plan_path.relative_to(ROOT)),
        "plan_sha256": _sha256(plan_path),
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "preregistration_sha256": _sha256(prereg_path),
        "results": results,
        "results_sha256": v4.canonical_sha256(results),
    }


def _historical_failure_evidence() -> dict:
    """Pin the failed V4 T00 so it cannot be silently retried or relabelled."""
    plan_path = OLD_FORMAL_OUTPUT / "plan.json"
    prereg_path = OLD_FORMAL_OUTPUT / "preregistration.json"
    report_path = OLD_FORMAL_OUTPUT / "group_reports/T00.json"
    required = (plan_path, prereg_path, report_path)
    if any(not path.is_file() for path in required):
        raise RuntimeError("immutable failed V4 T00 evidence is missing")
    if (_sha256(plan_path) != OLD_FORMAL_PLAN_SHA256
            or _sha256(prereg_path) != OLD_FORMAL_PREREG_SHA256
            or _sha256(report_path) != OLD_T00_REPORT_SHA256):
        raise RuntimeError("immutable failed V4 T00 evidence identity changed")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (plan.get("design_sha256") != OLD_FORMAL_DESIGN_SHA256
            or plan.get("episode_design_sha256") != OLD_FORMAL_EPISODE_DESIGN_SHA256):
        raise RuntimeError("immutable failed V4 formal design changed")
    _ORIGINAL_VALIDATE_FORMAL(plan["groups"])

    current_output, current_lock = v4.FORMAL_OUTPUT, v4.code_lock
    try:
        v4.FORMAL_OUTPUT = OLD_FORMAL_OUTPUT
        v4.code_lock = _ORIGINAL_CODE_LOCK
        _ORIGINAL_VERIFY("formal", plan)
        _ORIGINAL_AUDIT(plan)
    finally:
        v4.FORMAL_OUTPUT = current_output
        v4.code_lock = current_lock

    groups = {row["group_id"]: row for row in plan["groups"]}
    episodes = {row["episode_id"]: row for row in plan["episodes"]}
    t00_episode_ids = set(OLD_T00_EPISODE_REPORT_SHA256)
    if (plan.get("status") != "FAIL"
            or groups.get("T00", {}).get("status") != "FAIL"
            or any(row.get("status") != "PENDING"
                   for group_id, row in groups.items() if group_id != "T00")
            or {episode_id for episode_id, row in episodes.items()
                if row.get("status") == "PASS"} != t00_episode_ids
            or any(row.get("status") != "PENDING"
                   for episode_id, row in episodes.items()
                   if episode_id not in t00_episode_ids)):
        raise RuntimeError("immutable failed V4 T00 disposition changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    failed_checks = {key for key, value in report.get("checks", {}).items() if not value}
    if (report.get("status") != "FAIL"
            or failed_checks != {
                "fully_out_visual_match", "counterfactual_mask_nonempty_bounded"}):
        raise RuntimeError("immutable failed V4 T00 checks changed")
    episode_reports = {}
    for episode_id, expected_sha in OLD_T00_EPISODE_REPORT_SHA256.items():
        path = OLD_FORMAL_OUTPUT / "reports" / f"{episode_id}.json"
        if not path.is_file() or _sha256(path) != expected_sha:
            raise RuntimeError(f"immutable failed V4 episode report changed: {episode_id}")
        episode_reports[episode_id] = {
            "path": str(path.relative_to(ROOT)), "sha256": expected_sha}
    return {
        "design_sha256": OLD_FORMAL_DESIGN_SHA256,
        "episode_design_sha256": OLD_FORMAL_EPISODE_DESIGN_SHA256,
        "plan": str(plan_path.relative_to(ROOT)),
        "plan_sha256": OLD_FORMAL_PLAN_SHA256,
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "preregistration_sha256": OLD_FORMAL_PREREG_SHA256,
        "failed_group_report": str(report_path.relative_to(ROOT)),
        "failed_group_report_sha256": OLD_T00_REPORT_SHA256,
        "episode_reports": episode_reports,
        "disposition": "T00 excluded; no T01 collection started",
    }


def calibration_gate(*, ensure_deep: bool = False) -> dict:
    plan_path = CAL_OUTPUT / "plan.json"
    prereg_path = CAL_OUTPUT / "preregistration.json"
    if not plan_path.is_file() or not prereg_path.is_file():
        raise RuntimeError("V4.1 calibration plan or preregistration is missing")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_calibration_design(plan["groups"])
    v4.verify_preregistration("calibration", plan)
    if (plan.get("status") != "PASS"
            or any(row.get("status") != "PASS" for row in plan["groups"])
            or any(row.get("status") != "PASS" for row in plan["episodes"])):
        raise RuntimeError("all ten V4.1 calibration groups must PASS before formal lock")
    audit_collected_groups(plan)
    deep_validation = _ensure_deep_validation_lock(
        plan, [row["group_id"] for row in plan["groups"]], create=ensure_deep)

    results = []
    for group in plan["groups"]:
        report_path = CAL_OUTPUT / "group_reports" / f"{group['group_id']}.json"
        if group.get("report") != str(report_path.relative_to(ROOT)):
            raise RuntimeError(f"V4.1 calibration report path changed: {group['group_id']}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "PASS":
            raise RuntimeError(f"V4.1 calibration report failed: {group['group_id']}")
        metrics = report["metrics"]
        mask_range = metrics.get("mask_fraction_range")
        if not isinstance(mask_range, list) or len(mask_range) != 2:
            raise RuntimeError(f"V4.1 calibration mask range is invalid: {group['group_id']}")
        low = _finite_number(mask_range[0], name=f"{group['group_id']}.mask_low",
                             low=0.0, high=1.0)
        high = _finite_number(mask_range[1], name=f"{group['group_id']}.mask_high",
                              low=0.0, high=1.0)
        mean_mask = _finite_number(
            metrics.get("mask_fraction_mean"), name=f"{group['group_id']}.mask_mean",
            low=0.0, high=1.0)
        if not low <= mean_mask <= high:
            raise RuntimeError(f"V4.1 calibration mask mean is outside range: {group['group_id']}")
        if (low < CALIBRATION_HARD_MASK_RANGE[0]
                or high > CALIBRATION_HARD_MASK_RANGE[1]):
            raise RuntimeError(
                f"V4.1 calibration mask exceeds hard safety range: "
                f"{group['group_id']} {low, high}")
        mask_iou = _finite_number(
            metrics.get("mask_temporal_iou_mean"),
            name=f"{group['group_id']}.mask_temporal_iou_mean", low=0.0, high=1.0)
        fully_out_mean = _finite_number(
            metrics.get("fully_out_mean_mae"),
            name=f"{group['group_id']}.fully_out_mean_mae", low=0.0, high=255.0)
        fully_out_high = _finite_number(
            metrics.get("fully_out_high_amplitude_fraction_max"),
            name=f"{group['group_id']}.fully_out_high_fraction", low=0.0, high=1.0)
        bbox_range = metrics.get("mask_bbox_range")
        if (not isinstance(bbox_range, list) or not bbox_range
                or any(not isinstance(bbox, list) or len(bbox) != 4
                       or any(isinstance(value, bool) or not isinstance(value, int)
                              for value in bbox)
                       for bbox in bbox_range)):
            raise RuntimeError(f"V4.1 calibration bbox schema is invalid: {group['group_id']}")
        group_receipt_path = _group_receipt_path(plan, group["group_id"])
        results.append({
            "group_id": group["group_id"],
            "fold": group["fold"],
            "pose_variant": group["pose_variant"],
            "distance_level": group["distance_level"],
            "requested_distance_m": group["target_eye_distance"],
            "material": group["target_block_id"],
            "mask_fraction_range": [low, high],
            "mask_fraction_mean": mean_mask,
            "mask_temporal_iou_mean": mask_iou,
            "mask_bbox_range": bbox_range,
            "fully_out_mean_mae": fully_out_mean,
            "fully_out_high_amplitude_fraction_max": fully_out_high,
            "report_sha256": _sha256(report_path),
            "group_receipt_sha256": _sha256(group_receipt_path),
        })

    _repeat_gate(plan)

    historical = _historical_distance_evidence()
    all_ranges = ([row["mask_fraction_range"] for row in results]
                  + [row["mask_fraction_range"] for row in historical["results"]])
    derived = derive_formal_mask_range(all_ranges)
    evidence = {
        "v41_calibration_plan": str(plan_path.relative_to(ROOT)),
        "v41_calibration_plan_sha256": _sha256(plan_path),
        "v41_calibration_preregistration": str(prereg_path.relative_to(ROOT)),
        "v41_calibration_preregistration_sha256": _sha256(prereg_path),
        "v41_results": results,
        "v41_results_sha256": v4.canonical_sha256(results),
        "historical_v4_distance_calibration": historical,
        "deep_validation": deep_validation,
        "derived_formal_mask_fraction_range": derived,
        "formal_mask_derivation": {
            "observed_ranges_sha256": v4.canonical_sha256(all_ranges),
            "margin_fraction": MASK_MARGIN,
            "grid_fraction": MASK_GRID,
            "hard_range": list(CALIBRATION_HARD_MASK_RANGE),
            "derived_range": derived,
            "rule": "floor(min-margin) and ceil(max+margin) to the fixed grid",
        },
    }
    return evidence


def verify_preregistration(
        phase: str, plan: dict, *, audit_existing: bool = True) -> None:
    """Reject coordinated plan/prereg edits by recomputing every locked input."""
    _ORIGINAL_VERIFY(phase, plan)
    _, _, prereg_path = v4.paths_for(phase)
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if (plan.get("protocol_revision") != "4.1"
            or prereg.get("protocol_revision") != "4.1"):
        raise RuntimeError("V4.1 protocol revision changed")

    expected_groups = calibration_rows() if phase == "calibration" else formal_rows()
    expected_immutable = v4.immutable_groups(expected_groups)
    expected_episodes = v4.immutable_episodes(v4.episodes_for(expected_groups))
    if (v4.immutable_groups(plan["groups"]) != expected_immutable
            or prereg.get("immutable_groups") != expected_immutable):
        raise RuntimeError("exact V4.1 group design changed")
    if (v4.immutable_episodes(plan["episodes"]) != expected_episodes
            or prereg.get("immutable_episodes") != expected_episodes):
        raise RuntimeError("exact V4.1 episode design changed")

    expected_protocol = protocol(phase)
    if (plan.get("protocol") != expected_protocol
            or prereg.get("protocol") != expected_protocol):
        raise RuntimeError("V4.1 protocol no longer matches locked code")
    frozen_inputs = verify_frozen_model_input_files(deep=False)
    if (plan.get("frozen_model_inputs") != frozen_inputs
            or prereg.get("frozen_model_inputs") != frozen_inputs
            or plan.get("frozen_model_inputs_root_sha256")
            != FROZEN_MODEL_INPUTS_ROOT_SHA256
            or prereg.get("frozen_model_inputs_root_sha256")
            != FROZEN_MODEL_INPUTS_ROOT_SHA256):
        raise RuntimeError("V4.1 frozen model inputs changed after preregistration")

    failure_evidence = _historical_failure_evidence()
    failure_sha = v4.canonical_sha256(failure_evidence)
    if (prereg.get("v4_failure_evidence") != failure_evidence
            or plan.get("v4_failure_evidence_sha256") != failure_sha):
        raise RuntimeError("immutable failed V4 T00 evidence changed")
    expected_calibration_evidence = (
        None if phase == "calibration" else calibration_gate())
    if prereg.get("calibration_evidence") != expected_calibration_evidence:
        raise RuntimeError("V4.1 calibration evidence changed")
    expected_calibration_sha = (
        None if expected_calibration_evidence is None
        else v4.canonical_sha256(expected_calibration_evidence))
    if plan.get("calibration_evidence_sha256") != expected_calibration_sha:
        raise RuntimeError("V4.1 calibration evidence digest changed")
    if (audit_existing
            and any(row.get("status") == "PASS" for row in plan.get("episodes", []))):
        try:
            audit_collected_groups(plan)
        except Exception as error:
            _persist_plan_failure(plan, "provenance_audit", error)
            raise


def create_plan(phase: str) -> dict:
    output, plan_path, prereg_path = v4.paths_for(phase)
    frozen_inputs = verify_frozen_model_input_files(deep=True)
    namespaces = (
        (CAL_SESSION_NAMESPACE,) if phase == "calibration"
        else (TRAIN_SESSION_NAMESPACE, BLIND_SESSION_NAMESPACE))
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"V4.1 output directory is not empty: {output}")
    for namespace in namespaces:
        session_root = v4.core.SESSIONS / namespace
        if session_root.exists() and any(session_root.iterdir()):
            raise RuntimeError(f"V4.1 session namespace is not empty: {namespace}")
    groups = calibration_rows() if phase == "calibration" else formal_rows()
    episode_rows = v4.episodes_for(groups)
    calibration_evidence = (
        None if phase == "calibration" else calibration_gate(ensure_deep=True))
    failure_evidence = _historical_failure_evidence()
    immutable = v4.immutable_groups(groups)
    immutable_episode_rows = v4.immutable_episodes(episode_rows)
    design_sha256 = v4.canonical_sha256(immutable)
    episode_design_sha256 = v4.canonical_sha256(immutable_episode_rows)
    prereg = {
        "schema_version": 4,
        "protocol_revision": "4.1",
        "phase": phase,
        "created_at_utc": v4.core.utc_now(),
        "design_sha256": design_sha256,
        "episode_design_sha256": episode_design_sha256,
        "immutable_groups": immutable,
        "immutable_episodes": immutable_episode_rows,
        "protocol": protocol(phase),
        "code_and_baseline_sha256": code_lock(),
        "frozen_model_inputs": frozen_inputs,
        "frozen_model_inputs_root_sha256": FROZEN_MODEL_INPUTS_ROOT_SHA256,
        "calibration_evidence": calibration_evidence,
        "v4_failure_evidence": failure_evidence,
        "design_diagnostics": (
            None if phase == "calibration"
            else v4.pairwise_factor_diagnostics(
                [row for row in groups if row["role"] == TRAIN_ROLE])),
    }
    output.mkdir(parents=True, exist_ok=True)
    if prereg_path.exists() or plan_path.exists():
        raise RuntimeError("refusing to overwrite an existing V4.1 plan or preregistration")
    plan = {
        "schema_version": 4,
        "protocol_revision": "4.1",
        "phase": phase,
        "status": "IN_PROGRESS",
        "created_at_utc": prereg["created_at_utc"],
        "purpose": (
            "render-repeat and pose-distance calibration excluded from learning"
            if phase == "calibration"
            else "fixed-anchor two-fold training plus layout-disjoint sealed blind set"),
        "design_sha256": design_sha256,
        "episode_design_sha256": episode_design_sha256,
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "v4_failure_evidence_sha256": v4.canonical_sha256(failure_evidence),
        "calibration_evidence_sha256": (
            None if calibration_evidence is None
            else v4.canonical_sha256(calibration_evidence)),
        "frozen_model_inputs": frozen_inputs,
        "frozen_model_inputs_root_sha256": FROZEN_MODEL_INPUTS_ROOT_SHA256,
        "protocol": prereg["protocol"],
        "groups": groups,
        "episodes": episode_rows,
    }
    prereg_pending = prereg_path.with_suffix(".json.pending")
    plan_pending = plan_path.with_suffix(".json.pending")
    try:
        v4.core.write_json(prereg_pending, prereg)
        v4.core.write_json(plan_pending, plan)
        prereg_pending.replace(prereg_path)
        plan_pending.replace(plan_path)
    except Exception:
        for path in (prereg_pending, plan_pending, prereg_path, plan_path):
            path.unlink(missing_ok=True)
        raise
    return plan


def _canonical_project_path(value: object, *, directory: bool) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise RuntimeError(f"artifact path is not canonical project-relative: {value}")
    candidate = ROOT / value
    resolved = candidate.resolve(strict=True)
    try:
        canonical = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError(f"artifact path escapes project: {value}") from error
    if value != canonical:
        raise RuntimeError(f"artifact path is not canonical: {value} != {canonical}")
    if directory and not resolved.is_dir():
        raise RuntimeError(f"expected directory artifact: {value}")
    if not directory and not resolved.is_file():
        raise RuntimeError(f"expected regular file artifact: {value}")
    return resolved


def _session_file_manifest(session: Path) -> dict:
    if session.is_symlink() or not session.is_dir():
        raise RuntimeError(f"invalid session root: {session}")
    files = []
    for path in sorted(session.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"session contains a symbolic link: {path}")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(session.resolve()):
            raise RuntimeError(f"session entry escapes root: {path}")
        if resolved.is_dir():
            continue
        if not resolved.is_file():
            raise RuntimeError(f"session contains a non-regular entry: {path}")
        files.append({
            "path": path.relative_to(session).as_posix(),
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        })
    if not files:
        raise RuntimeError(f"session contains no files: {session}")
    return {
        "file_count": len(files),
        "total_bytes": sum(row["size"] for row in files),
        "files": files,
        "tree_sha256": v4.canonical_sha256(files),
    }


def _episode_receipt_path(plan: dict, episode_id: str) -> Path:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    return output / "receipts/episodes" / f"{episode_id}.json"


def _group_receipt_path(plan: dict, group_id: str) -> Path:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    return output / "receipts/groups" / f"{group_id}.json"


def _build_episode_receipt(plan: dict, episode: dict) -> dict:
    if episode.get("status") != "PASS":
        raise RuntimeError(f"cannot receipt non-PASS episode: {episode['episode_id']}")
    session = _canonical_project_path(episode.get("session"), directory=True)
    expected_parent = (v4.core.SESSIONS / episode["session_namespace"]).resolve()
    if session.parent != expected_parent:
        raise RuntimeError(f"session escaped namespace: {episode['episode_id']}")
    report = _canonical_project_path(episode.get("report"), directory=False)
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    expected_report = output / "reports" / f"{episode['episode_id']}.json"
    if report != expected_report.resolve(strict=True):
        raise RuntimeError(f"episode report path changed: {episode['episode_id']}")
    log = output / "logs" / f"{episode['episode_id']}.log"
    if not log.is_file() or log.is_symlink():
        raise RuntimeError(f"episode log is missing or invalid: {episode['episode_id']}")
    immutable = v4.immutable_episodes([episode])[0]
    return {
        "schema_version": 1,
        "episode_id": episode["episode_id"],
        "immutable_episode_contract_sha256": v4.canonical_sha256(immutable),
        "session": str(session.relative_to(ROOT)),
        "session_namespace": episode["session_namespace"],
        "session_manifest": _session_file_manifest(session),
        "log": str(log.resolve().relative_to(ROOT)),
        "log_sha256": _sha256(log),
        "episode_report": str(report.relative_to(ROOT)),
        "episode_report_sha256": _sha256(report),
        "code_lock_root_sha256": v4.canonical_sha256(code_lock()),
    }


def _write_new_json(path: Path, value: dict) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite immutable receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    if pending.exists():
        raise RuntimeError(f"partial receipt exists: {pending}")
    try:
        v4.core.write_json(pending, value)
        if path.exists():
            raise RuntimeError(f"receipt appeared concurrently: {path}")
        pending.replace(path)
    except Exception:
        pending.unlink(missing_ok=True)
        raise


def _record_episode_receipt(plan: dict, episode: dict) -> None:
    receipt_path = _episode_receipt_path(plan, episode["episode_id"])
    receipt = _build_episode_receipt(plan, episode)
    _write_new_json(receipt_path, receipt)
    episode["receipt"] = str(receipt_path.relative_to(ROOT))
    episode["receipt_sha256"] = _sha256(receipt_path)
    episode["session_tree_sha256"] = receipt["session_manifest"]["tree_sha256"]
    v4.core.write_json(v4.core.PLAN_PATH, plan)


def _group_receipt_from_payloads(
        plan: dict, group: dict, episode_payloads: dict[str, dict]) -> dict:
    if group.get("status") != "PASS":
        raise RuntimeError(f"cannot receipt non-PASS group: {group['group_id']}")
    episodes = sorted(
        (row for row in plan["episodes"] if row["group_id"] == group["group_id"]),
        key=lambda row: row["scenario"])
    if len(episodes) != len(v4.SCENARIOS):
        raise RuntimeError(f"group triplet is incomplete: {group['group_id']}")
    episode_receipts = []
    for episode in episodes:
        receipt_path = _episode_receipt_path(plan, episode["episode_id"])
        receipt = episode_payloads.get(episode["episode_id"])
        if not isinstance(receipt, dict):
            raise RuntimeError(f"episode receipt payload missing: {episode['episode_id']}")
        episode_receipts.append({
            "episode_id": episode["episode_id"],
            "scenario": episode["scenario"],
            "path": str(receipt_path.relative_to(ROOT)),
            "sha256": _json_file_sha256(receipt),
            "session_tree_sha256": receipt["session_manifest"]["tree_sha256"],
        })
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    report_path = output / "group_reports" / f"{group['group_id']}.json"
    if not report_path.is_file() or report_path.is_symlink():
        raise RuntimeError(f"group report missing: {group['group_id']}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    immutable = v4.immutable_groups([group])[0]
    return {
        "schema_version": 1,
        "group_id": group["group_id"],
        "immutable_group_contract_sha256": v4.canonical_sha256(immutable),
        "episode_receipts": episode_receipts,
        "group_report": str(report_path.relative_to(ROOT)),
        "group_report_sha256": _sha256(report_path),
        "source_sessions": report.get("source_sessions"),
        "arena_context_fingerprint_sha256": report.get("metrics", {}).get(
            "arena_context_fingerprint_sha256"),
        "rgb_sequence_sha256": report.get("metrics", {}).get(
            "rgb_sequence_sha256"),
        "code_lock_root_sha256": v4.canonical_sha256(code_lock()),
    }


def _build_group_receipt(plan: dict, group: dict) -> dict:
    episodes = [row for row in plan["episodes"]
                if row["group_id"] == group["group_id"]]
    payloads = {}
    for episode in episodes:
        receipt_path = _episode_receipt_path(plan, episode["episode_id"])
        if (episode.get("receipt") != str(receipt_path.relative_to(ROOT))
                or not receipt_path.is_file() or receipt_path.is_symlink()
                or episode.get("receipt_sha256") != _sha256(receipt_path)):
            raise RuntimeError(f"episode receipt missing: {episode['episode_id']}")
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        if _json_file_sha256(payload) != _sha256(receipt_path):
            raise RuntimeError(f"episode receipt serialization changed: {episode['episode_id']}")
        payloads[episode["episode_id"]] = payload
    return _group_receipt_from_payloads(plan, group, payloads)


def _record_group_receipt(plan: dict, group: dict) -> None:
    receipt_path = _group_receipt_path(plan, group["group_id"])
    receipt = _build_group_receipt(plan, group)
    _write_new_json(receipt_path, receipt)
    group["receipt"] = str(receipt_path.relative_to(ROOT))
    group["receipt_sha256"] = _sha256(receipt_path)
    v4.core.write_json(v4.core.PLAN_PATH, plan)


def execute_episode(plan: dict, episode: dict) -> None:
    """Run the original collector, then atomically bind its complete raw tree."""
    _ORIGINAL_EXECUTE_EPISODE(plan, episode)
    if episode.get("status") != "PASS":
        raise RuntimeError(f"episode did not PASS: {episode['episode_id']}")
    try:
        _record_episode_receipt(plan, episode)
        groups = [row for row in plan["groups"] if row["group_id"] == episode["group_id"]]
        if len(groups) != 1:
            raise RuntimeError(f"episode group identity changed: {episode['episode_id']}")
        group = groups[0]
        if group.get("status") == "PASS" and "receipt" not in group:
            _record_group_receipt(plan, group)
    except Exception as error:
        episode["status"] = "FAIL"
        episode["receipt_error"] = str(error)
        plan["status"] = "FAIL"
        for group in plan["groups"]:
            if group["group_id"] == episode["group_id"]:
                group["status"] = "FAIL"
                group["receipt_error"] = str(error)
        v4.core.write_json(v4.core.PLAN_PATH, plan)
        raise


def validate_group(plan: dict, group_id: str) -> None:
    """Bind a group report once all three independently receipted sessions exist."""
    _ORIGINAL_VALIDATE_GROUP(plan, group_id)
    group = next(row for row in plan["groups"] if row["group_id"] == group_id)
    episodes = [row for row in plan["episodes"] if row["group_id"] == group_id]
    if all("receipt" in row for row in episodes) and "receipt" not in group:
        try:
            _record_group_receipt(plan, group)
        except Exception as error:
            group["status"] = "FAIL"
            group["receipt_error"] = str(error)
            plan["status"] = "FAIL"
            v4.core.write_json(v4.core.PLAN_PATH, plan)
            raise


def _validate_episode_receipt(plan: dict, episode: dict) -> tuple[Path, dict, dict]:
    receipt_path = _episode_receipt_path(plan, episode["episode_id"])
    if (episode.get("receipt") != str(receipt_path.relative_to(ROOT))
            or not receipt_path.is_file()
            or episode.get("receipt_sha256") != _sha256(receipt_path)):
        raise RuntimeError(f"episode receipt provenance mismatch: {episode['episode_id']}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = _build_episode_receipt(plan, episode)
    if receipt != expected:
        raise RuntimeError(f"episode receipt/raw tree changed: {episode['episode_id']}")
    if episode.get("session_tree_sha256") != receipt["session_manifest"]["tree_sha256"]:
        raise RuntimeError(f"episode plan/tree digest changed: {episode['episode_id']}")
    report_path = _canonical_project_path(episode["report"], directory=False)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checks = report.get("checks")
    if (report.get("status") != "PASS" or set(checks or {}) != EPISODE_CHECK_KEYS
            or not all(value is True for value in checks.values())):
        raise RuntimeError(f"episode PASS checks are incomplete: {episode['episode_id']}")
    session = _canonical_project_path(episode["session"], directory=True)
    report_session = Path(report.get("session", "")).resolve(strict=True)
    if report_session != session:
        raise RuntimeError(f"episode report session changed: {episode['episode_id']}")
    return session, receipt, report


def _validate_group_receipt(plan: dict, group: dict) -> tuple[dict, dict]:
    receipt_path = _group_receipt_path(plan, group["group_id"])
    if (group.get("receipt") != str(receipt_path.relative_to(ROOT))
            or not receipt_path.is_file()
            or group.get("receipt_sha256") != _sha256(receipt_path)):
        raise RuntimeError(f"group receipt provenance mismatch: {group['group_id']}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = _build_group_receipt(plan, group)
    if receipt != expected:
        raise RuntimeError(f"group receipt/raw inputs changed: {group['group_id']}")
    report_path = _canonical_project_path(receipt["group_report"], directory=False)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checks = report.get("checks")
    if (report.get("status") != "PASS" or set(checks or {}) != GROUP_CHECK_KEYS
            or not all(value is True for value in checks.values())):
        raise RuntimeError(f"group PASS checks are incomplete: {group['group_id']}")
    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != GROUP_METRIC_KEYS:
        raise RuntimeError(f"group metric schema changed: {group['group_id']}")
    if v4.immutable_groups([report.get("group", {})])[0] != v4.immutable_groups([group])[0]:
        raise RuntimeError(f"group report immutable contract changed: {group['group_id']}")
    if report.get("validation_policy") != plan["protocol"]["group_validation_policy"]:
        raise RuntimeError(f"group report validation policy changed: {group['group_id']}")
    if set(report.get("source_sessions", {})) != set(v4.SCENARIOS):
        raise RuntimeError(f"group source scenario set changed: {group['group_id']}")
    rgb_digests = metrics.get("rgb_sequence_sha256", {})
    if set(rgb_digests) != set(v4.SCENARIOS):
        raise RuntimeError(f"group RGB digest scenario set changed: {group['group_id']}")
    if any(not isinstance(value, str) or len(value) != 64
           or any(char not in "0123456789abcdef" for char in value)
           for value in rgb_digests.values()):
        raise RuntimeError(f"group RGB digest is invalid: {group['group_id']}")
    return receipt, report


def audit_collected_groups(
        plan: dict, *, check_recovery_ledger: bool = True,
        persist_repeat_gate: bool = True) -> None:
    """Preserve V4 provenance checks, allowing only the declared R00/R01 repeat."""
    if check_recovery_ledger:
        _audit_recovery_ledger(plan)
    seen_sessions: dict[Path, str] = {}
    seen_sequences: dict[str, tuple[str, str]] = {}
    seen_context_fingerprints: dict[str, str] = {}
    for episode in plan["episodes"]:
        if episode["status"] != "PASS":
            continue
        session, _, _ = _validate_episode_receipt(plan, episode)
        if session in seen_sessions:
            raise RuntimeError(
                f"duplicate resolved session: {episode['episode_id']} and "
                f"{seen_sessions[session]}")
        seen_sessions[session] = episode["episode_id"]

    for group in plan["groups"]:
        if group["status"] != "PASS":
            continue
        _, report = _validate_group_receipt(plan, group)
        expected_sessions = {
            episode["scenario"]: episode["session"]
            for episode in plan["episodes"]
            if episode["group_id"] == group["group_id"]
        }
        if report.get("source_sessions") != expected_sessions:
            raise RuntimeError(f"group report provenance mismatch: {group['group_id']}")
        fingerprint = report["metrics"]["arena_context_fingerprint_sha256"]
        if plan["phase"] == "calibration":
            if seen_context_fingerprints and fingerprint not in seen_context_fingerprints:
                raise RuntimeError("V4.1 calibration relative arena context changed")
        elif fingerprint in seen_context_fingerprints:
            raise RuntimeError(
                f"cross-group relative context collision: {group['group_id']} and "
                f"{seen_context_fingerprints[fingerprint]}")
        seen_context_fingerprints[fingerprint] = group["group_id"]

        for scenario, digest in report["metrics"]["rgb_sequence_sha256"].items():
            if digest in seen_sequences and seen_sequences[digest][0] != group["group_id"]:
                other_group, other_scenario = seen_sequences[digest]
                declared_repeat = (
                    plan["phase"] == "calibration"
                    and {group["group_id"], other_group} == {"R00", "R01"}
                    and scenario == other_scenario)
                if not declared_repeat:
                    raise RuntimeError(
                        "cross-group RGB sequence collision: "
                        f"{group['group_id']}/{scenario} and {other_group}/{other_scenario}")
            seen_sequences[digest] = (group["group_id"], scenario)
    _repeat_gate(plan, persist=persist_repeat_gate)


def _finite_number(value: object, *, name: str, low: float | None = None,
                   high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"metric is not numeric: {name}={value}")
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"metric is not finite: {name}={value}")
    if low is not None and number < low:
        raise RuntimeError(f"metric is below range: {name}={number} < {low}")
    if high is not None and number > high:
        raise RuntimeError(f"metric is above range: {name}={number} > {high}")
    return number


def _persist_plan_failure(plan: dict, gate: str, error: Exception | str) -> None:
    message = str(error)
    plan["status"] = "FAIL"
    plan[gate] = {"status": "FAIL", "error": message}
    output = CAL_OUTPUT if plan.get("phase") == "calibration" else FORMAL_OUTPUT
    plan_path = output / "plan.json"
    if plan_path.is_file():
        v4.core.write_json(plan_path, plan)


def _repeat_gate(plan: dict, *, persist: bool = True) -> None:
    """Stop immediately after R01 if the restart/reset repeat is unstable."""
    if plan.get("phase") != "calibration":
        return
    groups = {row["group_id"]: row for row in plan["groups"]}
    if not all(groups.get(group_id, {}).get("status") == "PASS"
               for group_id in ("R00", "R01")):
        return
    try:
        results = {}
        for group_id in ("R00", "R01"):
            _, report = _validate_group_receipt(plan, groups[group_id])
            metrics = report["metrics"]
            mean_mask = _finite_number(
                metrics.get("mask_fraction_mean"), name=f"{group_id}.mask_fraction_mean",
                low=0.0, high=1.0)
            bbox = metrics.get("mask_bbox_range")
            if not isinstance(bbox, list) or not bbox:
                raise RuntimeError(f"repeat bbox is missing: {group_id}")
            results[group_id] = {"mask_fraction_mean": mean_mask, "bbox": bbox}
        if abs(results["R00"]["mask_fraction_mean"]
               - results["R01"]["mask_fraction_mean"]) > REPEATABILITY_MASK_DELTA_MAX:
            raise RuntimeError("V4.1 repeated mask fraction is not reproducible")
        if results["R00"]["bbox"] != results["R01"]["bbox"]:
            raise RuntimeError("V4.1 repeated stable bbox is not exactly reproducible")
    except Exception as error:
        if persist:
            _persist_plan_failure(plan, "repeat_gate", error)
        raise
    plan["repeat_gate"] = {"status": "PASS"}
    plan_path = CAL_OUTPUT / "plan.json"
    if persist and plan_path.is_file():
        v4.core.write_json(plan_path, plan)


def _receipt_index(plan: dict, group_ids: list[str]) -> dict:
    group_set = set(group_ids)
    episode_rows = []
    for episode in sorted(plan["episodes"], key=lambda row: row["episode_id"]):
        if episode["group_id"] not in group_set:
            continue
        path = _episode_receipt_path(plan, episode["episode_id"])
        receipt = json.loads(path.read_text(encoding="utf-8"))
        tree_sha256 = receipt["session_manifest"]["tree_sha256"]
        if episode.get("session_tree_sha256") != tree_sha256:
            raise RuntimeError(f"episode plan/tree digest changed: {episode['episode_id']}")
        episode_rows.append({
            "episode_id": episode["episode_id"],
            "path": str(path.relative_to(ROOT)),
            "sha256": _sha256(path),
            "session_tree_sha256": tree_sha256,
        })
    group_rows = []
    for group in sorted(
            (row for row in plan["groups"] if row["group_id"] in group_set),
            key=lambda row: row["group_id"]):
        path = _group_receipt_path(plan, group["group_id"])
        group_rows.append({
            "group_id": group["group_id"],
            "path": str(path.relative_to(ROOT)),
            "sha256": _sha256(path),
        })
    index = {"episodes": episode_rows, "groups": group_rows}
    index["root_sha256"] = v4.canonical_sha256(index)
    return index


def _episode_validation_command(episode: dict, session: Path, output: Path) -> list[str]:
    command = [
        str(PROJECT_PYTHON), str(ROOT / "validate_minecraft_controlled_episode.py"),
        "--session", str(session),
        "--scenario", episode["scenario"],
        "--variant", str(episode["camera_variant"]),
        "--expected-block-id", episode["target_block_id"],
        "--expected-target", *(str(value) for value in episode["target_block_pos"]),
        "--expected-group-id", episode["group_id"],
        "--expected-arena-variant", str(episode["arena_variant"]),
        "--expected-revisit-yaw-offset", str(episode["revisit_yaw_offset_deg"]),
        "--expected-revisit-pitch-offset", str(episode["revisit_pitch_offset_deg"]),
        "--output", str(output),
    ]
    for field, flag in (
        ("layout_variant", "--expected-layout-variant"),
        ("scene_id", "--expected-scene-id"),
        ("scene_seed", "--expected-scene-seed"),
        ("blueprint_sha256", "--expected-blueprint-sha256"),
        ("scene_contract_sha256", "--expected-scene-contract-sha256"),
        ("target_eye_distance", "--expected-target-eye-distance"),
        ("session_namespace", "--expected-session-namespace"),
    ):
        command.extend([flag, str(episode[field])])
    return command


def _normalized_group_report(report: dict) -> dict:
    normalized = json.loads(json.dumps(report))
    normalized["group"] = v4.immutable_groups([normalized["group"]])[0]
    return normalized


def _recovery_directory(output: Path) -> Path:
    return output / "receipt_recoveries"


def _recovery_record_path(output: Path, sequence: int) -> Path:
    return _recovery_directory(output) / f"recovery_{sequence:06d}.json"


def _recovery_pending_path(output: Path, sequence: int) -> Path:
    return _recovery_directory(output) / f"recovery_{sequence:06d}.pending.json"


def _read_json_object(path: Path, label: str) -> dict:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"invalid JSON artifact: {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(f"malformed JSON artifact: {label}: {path}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON artifact is not an object: {label}: {path}")
    return value


def _target_identity(targets: dict) -> dict:
    return {
        kind: [{key: row[key] for key in (
            "id", "group_id", "path", "sha256")}
            for row in targets.get(kind, [])]
        for kind in ("episodes", "groups")
    }


def _transaction_id(
        sequence: int, previous_record: dict | None,
        before_plan_sha256: str, targets: dict) -> str:
    return v4.canonical_sha256({
        "sequence": sequence,
        "previous_record": previous_record,
        "before_plan_sha256": before_plan_sha256,
        "target_identity": _target_identity(targets),
        "target_root_sha256": v4.canonical_sha256(targets),
    })


def _snapshot_binding(snapshot: dict, target: dict, kind: str) -> bool:
    key = "episode_id" if kind == "episodes" else "group_id"
    rows = [row for row in snapshot[kind] if row.get(key) == target["id"]]
    if len(rows) != 1:
        return False
    row = rows[0]
    expected = {
        "receipt": target["path"],
        "receipt_sha256": target["sha256"],
    }
    if kind == "episodes":
        expected["session_tree_sha256"] = target["payload"][
            "session_manifest"]["tree_sha256"]
    return all(row.get(field) == value for field, value in expected.items())


def _recovery_target_group(plan: dict, target: dict, kind: str) -> str:
    key = "episode_id" if kind == "episodes" else "group_id"
    rows = [row for row in plan[kind] if row.get(key) == target.get("id")]
    if len(rows) != 1:
        raise RuntimeError(f"recovery target is absent from before-plan: {kind}")
    authoritative_group = rows[0].get("group_id")
    expected_path = (
        _episode_receipt_path(plan, target["id"])
        if kind == "episodes" else _group_receipt_path(plan, target["id"]))
    payload_identity = target.get("payload", {}).get(
        "episode_id" if kind == "episodes" else "group_id")
    if (not isinstance(authoritative_group, str)
            or target.get("group_id") != authoritative_group
            or (kind == "groups" and target.get("group_id") != target.get("id"))
            or target.get("path") != str(expected_path.relative_to(ROOT))
            or payload_identity != target.get("id")):
        raise RuntimeError(f"recovery target identity changed: {kind}:{target.get('id')}")
    return authoritative_group


def _load_recovery_records(output: Path) -> list[dict]:
    directory = _recovery_directory(output)
    if not directory.exists():
        return []
    if not directory.is_dir() or directory.is_symlink():
        raise RuntimeError("recovery ledger directory is invalid")
    paths = []
    for path in directory.iterdir():
        match = re.fullmatch(r"recovery_(\d{6})\.json", path.name)
        if match:
            paths.append((int(match.group(1)), path))
        elif not re.fullmatch(
                r"recovery_\d{6}\.pending\.json(?:\.tmp)?", path.name):
            raise RuntimeError(f"unexpected recovery ledger artifact: {path.name}")
    paths.sort()
    if [sequence for sequence, _ in paths] != list(range(len(paths))):
        raise RuntimeError("recovery ledger has a sequence gap or reorder")
    records = []
    previous_record = None
    expected_history = []
    for sequence, path in paths:
        record = _read_json_object(path, f"recovery ledger {sequence}")
        required = {
            "schema_version", "sequence", "stage", "transaction_id",
            "previous_record", "before_plan", "before_plan_sha256",
            "targets", "target_root_sha256", "after_plan",
            "after_plan_sha256", "after_plan_file_sha256", "method",
        }
        if (set(record) != required or record["schema_version"] != 2
                or record["sequence"] != sequence
                or record["stage"] != "COMMIT_READY"
                or record["previous_record"] != previous_record
                or record["before_plan_sha256"]
                != v4.canonical_sha256(record["before_plan"])
                or record["after_plan_sha256"]
                != v4.canonical_sha256(record["after_plan"])
                or record["after_plan_file_sha256"]
                != _json_file_sha256(record["after_plan"])
                or record["target_root_sha256"]
                != v4.canonical_sha256(record["targets"])
                or record["transaction_id"] != _transaction_id(
                    sequence, previous_record, record["before_plan_sha256"],
                    record["targets"])):
            raise RuntimeError(f"recovery ledger record changed: {sequence}")
        if set(record["targets"]) != {"episodes", "groups"}:
            raise RuntimeError(f"recovery ledger target schema changed: {sequence}")
        before_history = record["before_plan"].get("recovery_history", [])
        entry = {"sequence": sequence, "transaction_id": record["transaction_id"]}
        expected_after_history = expected_history + [entry]
        if (before_history != expected_history
                or record["after_plan"].get("recovery_history")
                != expected_after_history):
            raise RuntimeError(f"recovery history snapshot changed: {sequence}")
        target_groups = set()
        for kind in ("episodes", "groups"):
            seen_ids = set()
            for target in record["targets"][kind]:
                if (not isinstance(target, dict)
                        or set(target) != {"id", "group_id", "path", "sha256", "payload"}
                        or target["id"] in seen_ids
                        or target["sha256"] != _json_file_sha256(target["payload"])
                        or not _snapshot_binding(record["after_plan"], target, kind)):
                    raise RuntimeError(
                        f"recovery target changed: {sequence}:{kind}")
                seen_ids.add(target["id"])
                target_groups.add(_recovery_target_group(
                    record["before_plan"], target, kind))
                target_path = _canonical_project_path(target["path"], directory=False)
                if (_sha256(target_path) != target["sha256"]
                        or _read_json_object(target_path, "recovered receipt")
                        != target["payload"]):
                    raise RuntimeError(
                        f"recovered receipt changed: {sequence}:{target['id']}")
                for suffix in (".pending", ".pending.tmp"):
                    if Path(str(target_path) + suffix).exists():
                        raise RuntimeError(
                            f"partial recovered receipt remains: {target['id']}")
        expected_after = _after_recovery_plan(
            record["before_plan"], record["targets"], sequence,
            record["transaction_id"])
        _repeat_gate(expected_after, persist=False)
        if record["after_plan"] != expected_after:
            raise RuntimeError(
                f"recovery after-plan is not the deterministic transition: {sequence}")
        path_record = {"path": str(path.relative_to(ROOT)), "sha256": _sha256(path)}
        records.append({
            "sequence": sequence,
            "transaction_id": record["transaction_id"],
            "path": path_record["path"],
            "sha256": path_record["sha256"],
            "target_group_ids": sorted(target_groups),
        })
        previous_record = path_record
        expected_history = expected_after_history
    return records


def _pending_recovery_artifacts(output: Path) -> list[Path]:
    found = []
    ledger = _recovery_directory(output)
    if ledger.exists():
        found.extend(path for path in ledger.iterdir()
                     if path.name.endswith(".pending.json")
                     or path.name.endswith(".pending.json.tmp"))
    receipts = output / "receipts"
    if receipts.exists():
        found.extend(path for path in receipts.rglob("*")
                     if path.is_symlink() or path.name.endswith(".pending")
                     or path.name.endswith(".pending.tmp"))
    plan_tmp = output / "plan.json.tmp"
    if plan_tmp.exists():
        found.append(plan_tmp)
    return sorted(set(found))


def _audit_recovery_ledger(plan: dict, *, allow_pending: bool = False) -> dict:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    records = _load_recovery_records(output)
    expected_history = [
        {"sequence": row["sequence"], "transaction_id": row["transaction_id"]}
        for row in records]
    history = plan.get("recovery_history", [])
    if not isinstance(history, list):
        raise RuntimeError("plan recovery history is not a list")
    history_matches = history == expected_history
    pending_history_matches = (
        allow_pending and len(history) == len(expected_history) + 1
        and history[:-1] == expected_history
        and isinstance(history[-1], dict)
        and set(history[-1]) == {"sequence", "transaction_id"}
        and history[-1]["sequence"] == len(expected_history)
    )
    if not history_matches and not pending_history_matches:
        raise RuntimeError("plan recovery history does not match the append-only ledger")
    pending = _pending_recovery_artifacts(output)
    if pending and not allow_pending:
        raise RuntimeError(
            "unfinished recovery artifact exists: "
            + ", ".join(str(path.relative_to(ROOT)) for path in pending))
    summary = {"schema_version": 1, "records": records}
    summary["root_sha256"] = v4.canonical_sha256(summary)
    return summary


def _recovery_ledger_lock(plan: dict, group_ids: list[str]) -> dict:
    ledger = _audit_recovery_ledger(plan)
    selected = set(group_ids)
    value = {
        "schema_version": 1,
        "records": [row for row in ledger["records"]
                    if selected.intersection(row["target_group_ids"])],
    }
    value["root_sha256"] = v4.canonical_sha256(value)
    return value


def _run_deep_validation(plan: dict, group_ids: list[str]) -> dict:
    """Rerun both validators from receipted raw data and hash their outputs."""
    audit_collected_groups(plan)
    selected = set(group_ids)
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    validations = {"episodes": [], "groups": []}
    with tempfile.TemporaryDirectory(prefix="v41_deep_", dir=output) as temporary:
        temporary_root = Path(temporary)
        for episode in sorted(plan["episodes"], key=lambda row: row["episode_id"]):
            if episode["group_id"] not in selected:
                continue
            session = _canonical_project_path(episode["session"], directory=True)
            regenerated_path = temporary_root / f"{episode['episode_id']}.json"
            result = subprocess.run(
                _episode_validation_command(episode, session, regenerated_path),
                cwd=ROOT, text=True, capture_output=True, check=False)
            if result.returncode != 0 or not regenerated_path.is_file():
                raise RuntimeError(
                    f"deep episode validation failed: {episode['episode_id']} "
                    f"{(result.stdout + result.stderr)[-2000:]}")
            regenerated = json.loads(regenerated_path.read_text(encoding="utf-8"))
            stored_path = _canonical_project_path(episode["report"], directory=False)
            stored = json.loads(stored_path.read_text(encoding="utf-8"))
            if regenerated != stored:
                raise RuntimeError(
                    f"deep episode validation differs from receipt: {episode['episode_id']}")
            validations["episodes"].append({
                "episode_id": episode["episode_id"],
                "canonical_report_sha256": v4.canonical_sha256(regenerated),
            })
        plan_path = output / "plan.json"
        for group in sorted(
                (row for row in plan["groups"] if row["group_id"] in selected),
                key=lambda row: row["group_id"]):
            regenerated_path = temporary_root / f"{group['group_id']}_group.json"
            result = subprocess.run([
                str(PROJECT_PYTHON), str(ROOT / "validate_minecraft_counterfactual_group.py"),
                "--plan", str(plan_path), "--group-id", group["group_id"],
                "--output", str(regenerated_path),
            ], cwd=ROOT, text=True, capture_output=True, check=False)
            if result.returncode != 0 or not regenerated_path.is_file():
                raise RuntimeError(
                    f"deep group validation failed: {group['group_id']} "
                    f"{(result.stdout + result.stderr)[-2000:]}")
            regenerated = _normalized_group_report(json.loads(
                regenerated_path.read_text(encoding="utf-8")))
            stored_path = _canonical_project_path(group["report"], directory=False)
            stored = _normalized_group_report(json.loads(
                stored_path.read_text(encoding="utf-8")))
            if regenerated != stored:
                raise RuntimeError(
                    f"deep group validation differs from receipt: {group['group_id']}")
            validations["groups"].append({
                "group_id": group["group_id"],
                "canonical_report_sha256": v4.canonical_sha256(regenerated),
            })
    validations["root_sha256"] = v4.canonical_sha256(validations)
    return validations


def _deep_lock_path(plan: dict) -> Path:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    return output / "deep_validation_lock.json"


def _ensure_deep_validation_lock(plan: dict, group_ids: list[str], *, create: bool) -> dict:
    receipt_index = _receipt_index(plan, group_ids)
    base = {
        "schema_version": 1,
        "phase": plan["phase"],
        "design_sha256": plan["design_sha256"],
        "episode_design_sha256": plan["episode_design_sha256"],
        "protocol_sha256": v4.canonical_sha256(plan["protocol"]),
        "code_lock_root_sha256": v4.canonical_sha256(code_lock()),
        "group_ids": sorted(group_ids),
        "receipt_index": receipt_index,
        "recovery_ledger": _recovery_ledger_lock(plan, group_ids),
    }
    path = _deep_lock_path(plan)
    if not path.exists():
        if not create:
            raise RuntimeError("deep validation lock is missing")
        value = dict(base)
        value["validator_outputs"] = _run_deep_validation(plan, sorted(group_ids))
        value["locked_root_sha256"] = v4.canonical_sha256(value)
        _write_new_json(path, value)
    value = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in base.items():
        if value.get(key) != expected:
            raise RuntimeError(f"deep validation lock changed: {key}")
    if value.get("locked_root_sha256") != v4.canonical_sha256(
            {key: item for key, item in value.items() if key != "locked_root_sha256"}):
        raise RuntimeError("deep validation lock root changed")
    if create:
        rerun = _run_deep_validation(plan, sorted(group_ids))
        if value.get("validator_outputs") != rerun:
            raise RuntimeError("deep validator outputs are not reproducible")
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": _sha256(path),
        "locked_root_sha256": value["locked_root_sha256"],
    }


def _receipt_reference_complete(row: dict, *, episode: bool) -> bool:
    fields = (["receipt", "receipt_sha256", "session_tree_sha256"]
              if episode else ["receipt", "receipt_sha256"])
    present = [field in row for field in fields]
    if any(present) and not all(present):
        raise RuntimeError(f"partial receipt reference exists: {row}")
    return all(present)


def _audit_existing_receipt_references(plan: dict) -> None:
    for episode in plan["episodes"]:
        if episode.get("status") != "PASS":
            continue
        if _receipt_reference_complete(episode, episode=True):
            _validate_episode_receipt(plan, episode)
    for group in plan["groups"]:
        if group.get("status") != "PASS":
            continue
        if _receipt_reference_complete(group, episode=False):
            episodes = [row for row in plan["episodes"]
                        if row["group_id"] == group["group_id"]]
            if not all(_receipt_reference_complete(row, episode=True)
                       for row in episodes):
                raise RuntimeError(
                    f"group receipt precedes episode receipts: {group['group_id']}")
            _validate_group_receipt(plan, group)


def _rerun_recovery_validators(
        plan: dict, episode_ids: list[str], group_ids: list[str]) -> None:
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    with tempfile.TemporaryDirectory(prefix="v41_receipt_recovery_", dir=output) as tmp:
        temporary = Path(tmp)
        episodes = {row["episode_id"]: row for row in plan["episodes"]}
        groups = {row["group_id"]: row for row in plan["groups"]}
        for episode_id in episode_ids:
            episode = episodes[episode_id]
            session = _canonical_project_path(episode.get("session"), directory=True)
            regenerated_path = temporary / f"{episode_id}.json"
            result = subprocess.run(
                _episode_validation_command(episode, session, regenerated_path),
                cwd=ROOT, text=True, capture_output=True, check=False)
            stored_path = _canonical_project_path(episode.get("report"), directory=False)
            if (result.returncode != 0 or not regenerated_path.is_file()
                    or _read_json_object(regenerated_path, "regenerated episode report")
                    != _read_json_object(stored_path, "stored episode report")):
                raise RuntimeError(
                    f"receipt recovery episode validation failed: {episode_id}")
        for group_id in group_ids:
            group = groups[group_id]
            regenerated_path = temporary / f"{group_id}_group.json"
            result = subprocess.run([
                str(PROJECT_PYTHON), str(ROOT / "validate_minecraft_counterfactual_group.py"),
                "--plan", str(output / "plan.json"), "--group-id", group_id,
                "--output", str(regenerated_path),
            ], cwd=ROOT, text=True, capture_output=True, check=False)
            stored_path = _canonical_project_path(group.get("report"), directory=False)
            if (result.returncode != 0 or not regenerated_path.is_file()
                    or _normalized_group_report(_read_json_object(
                        regenerated_path, "regenerated group report"))
                    != _normalized_group_report(_read_json_object(
                        stored_path, "stored group report"))):
                raise RuntimeError(
                    f"receipt recovery group validation failed: {group_id}")


def _expected_recovery_targets(
        plan: dict, episode_ids: list[str], group_ids: list[str]) -> dict:
    episode_ids = sorted(episode_ids)
    group_ids = sorted(group_ids)
    episodes = {row["episode_id"]: row for row in plan["episodes"]}
    groups = {row["group_id"]: row for row in plan["groups"]}
    if (any(episode_id not in episodes or episodes[episode_id].get("status") != "PASS"
            for episode_id in episode_ids)
            or any(group_id not in groups or groups[group_id].get("status") != "PASS"
                   for group_id in group_ids)):
        raise RuntimeError("recovery target no longer names a PASS row")
    _rerun_recovery_validators(plan, episode_ids, group_ids)
    payloads = {}
    target_episodes = []
    for episode_id in episode_ids:
        episode = episodes[episode_id]
        path = _episode_receipt_path(plan, episode_id)
        payload = _build_episode_receipt(plan, episode)
        payloads[episode_id] = payload
        target_episodes.append({
            "id": episode_id,
            "group_id": episode["group_id"],
            "path": str(path.relative_to(ROOT)),
            "sha256": _json_file_sha256(payload),
            "payload": payload,
        })
    target_groups = []
    for group_id in group_ids:
        group = groups[group_id]
        for episode in (row for row in plan["episodes"] if row["group_id"] == group_id):
            if episode["episode_id"] not in payloads:
                path = _episode_receipt_path(plan, episode["episode_id"])
                payload = _read_json_object(path, "existing episode receipt")
                if (_sha256(path) != _json_file_sha256(payload)
                        or episode.get("receipt_sha256") != _sha256(path)):
                    raise RuntimeError(
                        f"existing episode receipt changed: {episode['episode_id']}")
                payloads[episode["episode_id"]] = payload
        path = _group_receipt_path(plan, group_id)
        payload = _group_receipt_from_payloads(plan, group, payloads)
        target_groups.append({
            "id": group_id,
            "group_id": group_id,
            "path": str(path.relative_to(ROOT)),
            "sha256": _json_file_sha256(payload),
            "payload": payload,
        })
    return {"episodes": target_episodes, "groups": target_groups}


def _discover_recovery_targets(plan: dict) -> tuple[list[str], list[str]]:
    episode_ids = [
        row["episode_id"] for row in plan["episodes"]
        if row.get("status") == "PASS"
        and not _receipt_reference_complete(row, episode=True)]
    group_ids = [
        row["group_id"] for row in plan["groups"]
        if row.get("status") == "PASS"
        and not _receipt_reference_complete(row, episode=False)]
    if not episode_ids and not group_ids:
        raise RuntimeError("no missing receipt reference is recoverable")
    for group_id in group_ids:
        group_episode_ids = {
            row["episode_id"] for row in plan["episodes"]
            if row["group_id"] == group_id}
        if not group_episode_ids <= (set(episode_ids) | {
                row["episode_id"] for row in plan["episodes"]
                if _receipt_reference_complete(row, episode=True)}):
            raise RuntimeError(f"group recovery target is incomplete: {group_id}")
    return sorted(episode_ids), sorted(group_ids)


def _ensure_recovered_receipt(target: dict) -> None:
    value = target["path"]
    if not isinstance(value, str) or Path(value).is_absolute():
        raise RuntimeError(f"invalid recovery target path: {value}")
    path = ROOT / value
    try:
        if path.relative_to(ROOT).as_posix() != value:
            raise ValueError(value)
    except ValueError as error:
        raise RuntimeError(f"non-canonical recovery target path: {value}") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    if (path.parent.resolve(strict=True) != path.parent
            or any(parent.is_symlink() for parent in path.parents
                   if parent != ROOT.parent)
            or path.is_symlink()):
        raise RuntimeError(f"non-canonical recovery target path: {value}")
    pending = path.with_suffix(path.suffix + ".pending")
    temporary = pending.with_suffix(pending.suffix + ".tmp")
    existing = [candidate for candidate in (path, pending, temporary)
                if candidate.exists() or candidate.is_symlink()]
    if any(candidate.is_symlink() or candidate.is_dir() for candidate in existing):
        raise RuntimeError(f"invalid recovery receipt state: {value}")
    if path.exists() and (pending.exists() or temporary.exists()):
        raise RuntimeError(f"multiple recovery receipt copies exist: {value}")

    def exact(candidate: Path) -> bool:
        return (_read_json_object(candidate, "recovery receipt candidate")
                == target["payload"] and _sha256(candidate) == target["sha256"])

    if path.exists():
        if not exact(path):
            raise RuntimeError(f"orphan receipt differs from raw data: {value}")
    else:
        if pending.exists() and temporary.exists():
            raise RuntimeError(f"multiple partial receipt copies exist: {value}")
        if temporary.exists():
            if not exact(temporary):
                raise RuntimeError(f"partial temporary receipt differs: {value}")
            temporary.replace(pending)
        if pending.exists():
            if not exact(pending):
                raise RuntimeError(f"partial pending receipt differs: {value}")
            pending.replace(path)
        else:
            _write_new_json(path, target["payload"])
    if not exact(path):
        raise RuntimeError(f"recovered receipt did not commit exactly: {value}")


def _after_recovery_plan(
        before: dict, targets: dict, sequence: int, transaction_id: str) -> dict:
    after = copy.deepcopy(before)
    episodes = {row["episode_id"]: row for row in after["episodes"]}
    groups = {row["group_id"]: row for row in after["groups"]}
    for target in targets["episodes"]:
        _recovery_target_group(before, target, "episodes")
        row = episodes[target["id"]]
        row["receipt"] = target["path"]
        row["receipt_sha256"] = target["sha256"]
        row["session_tree_sha256"] = target["payload"][
            "session_manifest"]["tree_sha256"]
    for target in targets["groups"]:
        _recovery_target_group(before, target, "groups")
        row = groups[target["id"]]
        row["receipt"] = target["path"]
        row["receipt_sha256"] = target["sha256"]
    previous_failure = after.get("provenance_audit")
    after["provenance_audit"] = {
        "status": "RECOVERED",
        "previous_failure": previous_failure,
        "transaction_id": transaction_id,
    }
    history = list(after.get("recovery_history", []))
    history.append({"sequence": sequence, "transaction_id": transaction_id})
    after["recovery_history"] = history
    after["status"] = (
        "PASS" if all(row.get("status") == "PASS" for row in after["groups"])
        and all(row.get("status") == "PASS" for row in after["episodes"])
        else "IN_PROGRESS")
    return after


def _load_pending_recovery(output: Path, sequence: int) -> tuple[Path, dict] | None:
    directory = _recovery_directory(output)
    if not directory.exists():
        return None
    pending_paths = sorted(directory.glob("recovery_*.pending.json"))
    temporary_paths = sorted(directory.glob("recovery_*.pending.json.tmp"))
    expected_pending = _recovery_pending_path(output, sequence)
    expected_temporary = expected_pending.with_suffix(expected_pending.suffix + ".tmp")
    if any(path not in (expected_pending, expected_temporary)
           for path in pending_paths + temporary_paths):
        raise RuntimeError("multiple or out-of-sequence recovery transactions exist")
    pending_exists = expected_pending.exists() or expected_pending.is_symlink()
    temporary_exists = expected_temporary.exists() or expected_temporary.is_symlink()
    if not pending_exists and not temporary_exists:
        return None
    if ((pending_exists and (expected_pending.is_symlink() or not expected_pending.is_file()))
            or (temporary_exists and (
                expected_temporary.is_symlink() or not expected_temporary.is_file()))):
        raise RuntimeError("recovery transaction artifact is invalid")
    if temporary_exists:
        temporary = _read_json_object(expected_temporary, "recovery transaction update")
        if pending_exists:
            pending = _read_json_object(expected_pending, "recovery transaction")
            shared = ("schema_version", "sequence", "transaction_id",
                      "previous_record", "before_plan", "before_plan_sha256",
                      "targets", "target_root_sha256", "method")
            if (temporary.get("stage") != "COMMIT_READY"
                    or any(temporary.get(key) != pending.get(key) for key in shared)):
                raise RuntimeError("recovery transaction update is not an exact upgrade")
        expected_temporary.replace(expected_pending)
    return expected_pending, _read_json_object(
        expected_pending, "pending recovery transaction")


def _commit_plan_snapshot(path: Path, before: dict, after: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    current = _read_json_object(path, "live plan")
    if temporary.exists() or temporary.is_symlink():
        if temporary.is_symlink() or not temporary.is_file():
            raise RuntimeError("plan transaction temporary is invalid")
        staged = _read_json_object(temporary, "staged plan")
        if current != before or staged != after:
            raise RuntimeError("plan transaction temporary differs from snapshots")
        temporary.replace(path)
        current = after
    if current == before:
        v4.core.write_json(path, after)
        current = _read_json_object(path, "committed plan")
    if current != after or _sha256(path) != _json_file_sha256(after):
        raise RuntimeError("live plan is neither the before nor after snapshot")


def recover_receipts(plan: dict) -> dict:
    """Resume an append-only, two-phase receipt-recovery transaction."""
    output = CAL_OUTPUT if plan["phase"] == "calibration" else FORMAL_OUTPUT
    plan_path = output / "plan.json"
    if (any(row.get("status") == "FAIL" for row in plan["episodes"])
            or any(row.get("status") == "FAIL" for row in plan["groups"])
            or plan.get("repeat_gate", {}).get("status") == "FAIL"):
        raise RuntimeError("receipt recovery cannot override an episode/group/gate failure")
    allowed_plan_failure = (
        plan.get("status") != "FAIL"
        or plan.get("provenance_audit", {}).get("status") == "FAIL")
    if not allowed_plan_failure:
        raise RuntimeError("receipt recovery cannot override this plan failure")

    records = _load_recovery_records(output)
    sequence = len(records)
    previous_record = (
        {"path": records[-1]["path"], "sha256": records[-1]["sha256"]}
        if records else None)
    pending = _load_pending_recovery(output, sequence)
    _audit_recovery_ledger(plan, allow_pending=True)
    _audit_existing_receipt_references(plan)

    if pending is None:
        if (output / "plan.json.tmp").exists():
            raise RuntimeError("orphan plan transaction temporary exists")
        episode_ids, group_ids = _discover_recovery_targets(plan)
        targets = _expected_recovery_targets(plan, episode_ids, group_ids)
        before = copy.deepcopy(plan)
        before_sha256 = v4.canonical_sha256(before)
        transaction_id = _transaction_id(
            sequence, previous_record, before_sha256, targets)
        transaction = {
            "schema_version": 2,
            "sequence": sequence,
            "stage": "INTENT",
            "transaction_id": transaction_id,
            "previous_record": previous_record,
            "before_plan": before,
            "before_plan_sha256": before_sha256,
            "targets": targets,
            "target_root_sha256": v4.canonical_sha256(targets),
            "method": (
                "rerun both validators; stage exact receipts; audit an immutable "
                "after-plan snapshot; atomically commit plan once; append ledger record"
            ),
        }
        pending_path = _recovery_pending_path(output, sequence)
        pending_path.parent.mkdir(parents=True, exist_ok=True)
        v4.core.write_json(pending_path, transaction)
    else:
        pending_path, transaction = pending
        required_intent = {
            "schema_version", "sequence", "stage", "transaction_id",
            "previous_record", "before_plan", "before_plan_sha256", "targets",
            "target_root_sha256", "method",
        }
        required_ready = required_intent | {
            "after_plan", "after_plan_sha256", "after_plan_file_sha256"}
        if (set(transaction) not in (required_intent, required_ready)
                or transaction.get("schema_version") != 2
                or transaction.get("sequence") != sequence
                or transaction.get("stage") not in ("INTENT", "COMMIT_READY")
                or transaction.get("previous_record") != previous_record
                or transaction.get("before_plan_sha256")
                != v4.canonical_sha256(transaction.get("before_plan"))
                or transaction.get("target_root_sha256")
                != v4.canonical_sha256(transaction.get("targets"))
                or transaction.get("transaction_id") != _transaction_id(
                    sequence, previous_record, transaction["before_plan_sha256"],
                    transaction["targets"])):
            raise RuntimeError("pending recovery transaction changed")
        current = _read_json_object(plan_path, "live recovery plan")
        allowed = [transaction["before_plan"]]
        if transaction["stage"] == "COMMIT_READY":
            allowed.append(transaction["after_plan"])
        if current not in allowed:
            raise RuntimeError("live plan diverged from the recovery transaction")
        episode_ids = [row["id"] for row in transaction["targets"]["episodes"]]
        group_ids = [row["id"] for row in transaction["targets"]["groups"]]
        targets = _expected_recovery_targets(plan, episode_ids, group_ids)
        if targets != transaction["targets"]:
            raise RuntimeError("pending recovery targets differ from revalidated raw data")

    for kind in ("episodes", "groups"):
        for target in transaction["targets"][kind]:
            _ensure_recovered_receipt(target)

    before = transaction["before_plan"]
    after = _after_recovery_plan(
        before, transaction["targets"], sequence, transaction["transaction_id"])
    try:
        audit_collected_groups(
            after, check_recovery_ledger=False, persist_repeat_gate=False)
    except Exception as error:
        failed = copy.deepcopy(plan)
        failed["status"] = "FAIL"
        failed["provenance_audit"] = {
            "status": "FAIL", "error": str(error),
            "transaction_id": transaction["transaction_id"],
        }
        v4.core.write_json(plan_path, failed)
        plan.clear()
        plan.update(failed)
        raise
    ready = {
        **{key: value for key, value in transaction.items()
           if key not in {"stage", "after_plan", "after_plan_sha256",
                          "after_plan_file_sha256"}},
        "stage": "COMMIT_READY",
        "after_plan": after,
        "after_plan_sha256": v4.canonical_sha256(after),
        "after_plan_file_sha256": _json_file_sha256(after),
    }
    if transaction.get("stage") == "COMMIT_READY" and transaction != ready:
        raise RuntimeError("ready recovery snapshot is not reproducible")
    if transaction != ready:
        v4.core.write_json(pending_path, ready)
        transaction = ready
    _commit_plan_snapshot(plan_path, transaction["before_plan"], transaction["after_plan"])
    plan.clear()
    plan.update(copy.deepcopy(transaction["after_plan"]))
    final_path = _recovery_record_path(output, sequence)
    if final_path.exists() or final_path.is_symlink():
        raise RuntimeError("recovery ledger record appeared concurrently")
    pending_path.replace(final_path)
    ledger = _audit_recovery_ledger(plan)
    return {
        "path": str(final_path.relative_to(ROOT)),
        "sha256": _sha256(final_path),
        "ledger_root_sha256": ledger["root_sha256"],
    }


def training_collection_lock(plan: dict, *, create: bool) -> dict:
    """Bind all 16 training groups to raw-tree receipts before preprocessing."""
    if plan.get("phase") != "formal":
        raise RuntimeError("training collection lock requires the formal plan")
    train_groups = sorted(
        (row for row in plan["groups"] if row["role"] == TRAIN_ROLE),
        key=lambda row: row["group_id"])
    train_ids = [row["group_id"] for row in train_groups]
    train_episodes = [row for row in plan["episodes"] if row["role"] == TRAIN_ROLE]
    if (train_ids != [f"N{i:02d}" for i in range(16)]
            or len(train_episodes) != 48
            or any(row.get("status") != "PASS" for row in train_groups)
            or any(row.get("status") != "PASS" for row in train_episodes)):
        raise RuntimeError("all 16 N-groups and 48 episodes must PASS before training lock")
    audit_collected_groups(plan)
    deep = _ensure_deep_validation_lock(plan, train_ids, create=create)
    prereg_path = FORMAL_OUTPUT / "preregistration.json"
    base = {
        "schema_version": 1,
        "collection_design_sha256": plan["design_sha256"],
        "episode_design_sha256": plan["episode_design_sha256"],
        "protocol_sha256": v4.canonical_sha256(plan["protocol"]),
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "preregistration_sha256": _sha256(prereg_path),
        "code_lock_root_sha256": v4.canonical_sha256(code_lock()),
        "frozen_model_inputs": verify_frozen_model_input_files(deep=False),
        "frozen_model_inputs_root_sha256": FROZEN_MODEL_INPUTS_ROOT_SHA256,
        "training_group_ids": train_ids,
        "training_receipts": _receipt_index(plan, train_ids),
        "recovery_ledger": _recovery_ledger_lock(plan, train_ids),
        "deep_validation": deep,
        "excluded_sources": {
            "v41_calibration_group_ids": [f"R{i:02d}" for i in range(10)],
            "failed_v4_group_ids": ["T00"],
            "sealed_blind_group_ids": [f"Z{i:02d}" for i in range(8)],
        },
    }
    base["locked_root_sha256"] = v4.canonical_sha256(base)
    path = FORMAL_OUTPUT / "training_collection_lock.json"
    if not path.exists():
        if not create:
            raise RuntimeError("training collection lock is missing")
        blind_groups = [row for row in plan["groups"] if row["role"] == BLIND_ROLE]
        blind_episodes = [row for row in plan["episodes"] if row["role"] == BLIND_ROLE]
        sealed_root = v4.core.SESSIONS / BLIND_SESSION_NAMESPACE
        if (any(row.get("status") != "PENDING" for row in blind_groups + blind_episodes)
                or (sealed_root.exists() and any(sealed_root.iterdir()))):
            raise RuntimeError("training lock requires an untouched sealed-blind set")
        _write_new_json(path, base)
    value = json.loads(path.read_text(encoding="utf-8"))
    if value != base:
        raise RuntimeError("training collection lock or raw receipts changed")
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": _sha256(path),
        "locked_root_sha256": value["locked_root_sha256"],
    }


def _verified_artifact(record: object, *, label: str) -> tuple[Path, dict]:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise RuntimeError(f"invalid artifact record: {label}")
    path = _canonical_project_path(record["path"], directory=False)
    if _sha256(path) != record["sha256"]:
        raise RuntimeError(f"artifact digest changed: {label}")
    return path, record


def _run_frozen_training_verifier(
        plan: dict, manifest_path: Path, collection_lock_path: Path) -> dict:
    verifier = ROOT / "verify_v41_frozen_training.py"
    if not verifier.is_file():
        raise RuntimeError("V4.1 frozen-training verifier is missing")
    with tempfile.TemporaryDirectory(prefix="v41_training_verify_", dir=FORMAL_OUTPUT) as tmp:
        report_path = Path(tmp) / "report.json"
        result = subprocess.run([
            str(PROJECT_PYTHON), str(verifier),
            "--plan", str(FORMAL_OUTPUT / "plan.json"),
            "--training-collection-lock", str(collection_lock_path),
            "--manifest", str(manifest_path), "--output", str(report_path),
        ], cwd=ROOT, text=True, capture_output=True, check=False)
        if result.returncode != 0 or not report_path.is_file():
            raise RuntimeError(
                "frozen training verifier failed: "
                + (result.stdout + result.stderr)[-4000:])
        report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise RuntimeError("frozen training verifier did not PASS")
    return report


def require_blind_unlock(plan: dict) -> None:
    """Unlock only after raw-data, dataset, two-fold and final-fit verification."""
    collection_lock = training_collection_lock(plan, create=False)
    collection_lock_path = _canonical_project_path(
        collection_lock["path"], directory=False)
    prereg_path = FORMAL_OUTPUT / "preregistration.json"
    unlock_path = FORMAL_OUTPUT / "blind_unlock.json"
    if not unlock_path.is_file():
        raise RuntimeError("sealed blind requires an explicit frozen-model unlock file")
    unlock = json.loads(unlock_path.read_text(encoding="utf-8"))
    expected_identity = {
        "collection_design_sha256": plan["design_sha256"],
        "episode_design_sha256": plan["episode_design_sha256"],
        "protocol_sha256": v4.canonical_sha256(plan["protocol"]),
        "preregistration_sha256": _sha256(prereg_path),
        "training_collection_lock": collection_lock,
        "frozen_model_inputs": verify_frozen_model_input_files(deep=False),
        "frozen_model_inputs_root_sha256": FROZEN_MODEL_INPUTS_ROOT_SHA256,
    }
    if (unlock.get("schema_version") != 1
            or any(unlock.get(key) != value for key, value in expected_identity.items())):
        raise RuntimeError("V4.1 blind unlock identity changed")
    manifest_path, manifest_record = _verified_artifact(
        unlock.get("frozen_model_manifest"), label="frozen_model_manifest")
    verification = _run_frozen_training_verifier(
        plan, manifest_path, collection_lock_path)
    locked_contract = {
        **expected_identity,
        "unlock": {"path": str(unlock_path.relative_to(ROOT)),
                   "sha256": _sha256(unlock_path)},
        "frozen_model_manifest": manifest_record,
        "verification_report_sha256": v4.canonical_sha256(verification),
        "verification_provenance_root_sha256": verification[
            "provenance_root_sha256"],
    }
    gate_path = FORMAL_OUTPUT / "blind_gate_lock.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if (gate.get("schema_version") != 1
                or gate.get("locked_contract") != locked_contract
                or gate.get("locked_contract_sha256")
                != v4.canonical_sha256(locked_contract)):
            raise RuntimeError("V4.1 blind gate changed after first use")
        return

    blind_groups = [row for row in plan["groups"] if row["role"] == BLIND_ROLE]
    blind_episodes = [row for row in plan["episodes"] if row["role"] == BLIND_ROLE]
    sealed_root = v4.core.SESSIONS / BLIND_SESSION_NAMESPACE
    if (len(blind_groups) != 8 or len(blind_episodes) != 24
            or any(row.get("status") != "PENDING" for row in blind_groups + blind_episodes)
            or any(any(field in row for field in ("session", "report", "receipt"))
                   for row in blind_episodes)
            or (sealed_root.exists() and any(sealed_root.iterdir()))):
        raise RuntimeError("first V4.1 blind unlock requires an untouched physical set")
    gate = {
        "schema_version": 1,
        "locked_contract": locked_contract,
        "locked_contract_sha256": v4.canonical_sha256(locked_contract),
    }
    _write_new_json(gate_path, gate)


def install() -> dict:
    """Temporarily install V4.1 into the generic V4 executor."""
    state = {
        "v4": {
            name: getattr(v4, name) for name in (
                "CAL_OUTPUT", "FORMAL_OUTPUT", "code_lock", "calibration_rows",
                "formal_rows", "validate_calibration_design",
                "validate_formal_design", "protocol", "calibration_gate",
                "create_plan", "verify_preregistration", "audit_collected_groups",
                "require_blind_unlock")
        },
        "core": {
            "execute_episode": v4.core.execute_episode,
            "validate_group": v4.core.validate_group,
        },
    }
    replacements = {
        "CAL_OUTPUT": CAL_OUTPUT,
        "FORMAL_OUTPUT": FORMAL_OUTPUT,
        "code_lock": code_lock,
        "calibration_rows": calibration_rows,
        "formal_rows": formal_rows,
        "validate_calibration_design": validate_calibration_design,
        "validate_formal_design": validate_formal_design,
        "protocol": protocol,
        "calibration_gate": calibration_gate,
        "create_plan": create_plan,
        "verify_preregistration": verify_preregistration,
        "audit_collected_groups": audit_collected_groups,
        "require_blind_unlock": require_blind_unlock,
    }
    for name, value in replacements.items():
        setattr(v4, name, value)
    v4.core.execute_episode = execute_episode
    v4.core.validate_group = validate_group
    return state


def restore(state: dict) -> None:
    for name, value in state["v4"].items():
        setattr(v4, name, value)
    for name, value in state["core"].items():
        setattr(v4.core, name, value)


@contextmanager
def installed():
    state = install()
    try:
        yield
    finally:
        restore(state)


def main() -> None:
    with installed():
        v4.main()


if __name__ == "__main__":
    main()
