"""Independent fail-closed verifier for the V4.1 frozen Adapter provenance.

This verifier never trusts a stored PASS string.  It checks source partitions,
artifact hashes, fold directions, checkpoint structure, and recomputes the
locked latent/RGB selection metrics from hashed per-comparison evidence files.
It does not make the local blind set cryptographically secret; it enforces the
declared protocol on the artifacts available on this machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

from verify_v41_frozen_model_inputs import (
    EXPECTED_FROZEN_MODEL_INPUTS,
    canonical_sha256 as frozen_inputs_sha256,
    verify_all as verify_frozen_model_inputs,
)


ROOT = Path(__file__).resolve().parent
FROZEN_MODEL_INPUTS = EXPECTED_FROZEN_MODEL_INPUTS
FROZEN_MODEL_INPUTS_ROOT_SHA256 = frozen_inputs_sha256(FROZEN_MODEL_INPUTS)
SCENARIOS = {"break_revisit", "no_attack_revisit", "attack_miss"}
POLICY = {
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
EXPECTED_PREPROCESSING_CODE_PATHS = {
    "builder": "build_minecraft_spatial_adapter_v41_dataset.py",
    "preparation": "prepare_minecraft_spatial_adapter_multiview_v41.py",
    "encoder": "encode_minecraft_spatial_adapter_multiview_v41.py",
}
EXPECTED_TRAINING_CODE_PATHS = {
    "workflow": "run_token_mixing_v41_twofold_workflow.py",
    "trainer": "train_spatial_adapter_onpolicy_multiview.py",
    "adapter": "spatial_state_adapter.py",
    "latent_evaluator": "eval_spatial_adapter_v41_latent.py",
    "rgb_evaluator": "eval_spatial_adapter_v41_rgb.py",
}
EXPECTED_VIEW_IDS = tuple(POLICY["dataset_views"]["view_ids"])
EXPECTED_VIEW_SELECTION_POLICY = POLICY["dataset_views"]["selection_policy"]
ACTION_BOOLEAN_FIELDS = (
    "inventory", "forward", "back", "left", "right", "jump", "sneak",
    "sprint", "swap_hands", "attack", "use", "pick_item", "drop",
)
BLOCK_STATE_FEATURE_INDEX = {
    "minecraft:grass_block": 21,
    "minecraft:dirt": 22,
    "minecraft:stone": 23,
    "minecraft:oak_log": 24,
}
PREPARED_ROW_FIELDS = {
    "sample_index", "pair_id", "view_id", "group_id", "state",
    "source_episode_id", "source_scenario",
    "source_episode_receipt_sha256", "source_session_tree_sha256",
    "source_rgb_index", "source_tick_index", "source_frame_index",
    "source_session_file", "source_frame_content_sha256",
    "camera_signature", "action_is_zero", "target_block_id",
    "rgb_path", "rgb_sha256", "mask_path", "mask_sha256",
    "patch_mask_sum", "latent_mask_sum",
}
LATENT_COMPARISON_FIELDS = {
    "group_id", "pair_id", "state", "baseline_distance", "correct_distance",
    "wrong_distance",
}
RGB_COMPARISON_FIELDS = {
    "group_id", "pair_id", "state", "correct_mask_mae", "wrong_mask_mae",
    "inside_effect", "outside_effect", "zero_mask_rgb_bitwise_equal",
    "zero_mask_latent_bitwise_equal",
}
CACHE_TENSOR_SHAPES = {
    "states": [64, 64], "actions": [64, 25],
    "patch_masks": [64, 9, 16], "latent_masks": [64, 18, 32],
}
EXPECTED_CHECKPOINT_METADATA = {
    "format": "oasis_token_mixing_invariant_spatial_state_adapter_v4",
    "schema_version": 1,
    "state_dim": 64,
    "hidden_size": 1024,
    "state_bottleneck": 128,
    "token_bottleneck": 64,
    "state_feature_indices": (20, 21, 22, 23, 24, 25, 30, 31),
    "mixer_kernel_size": 5,
}
EXPECTED_STATE_SHAPES = {
    "gate": [],
    "state_net.0.weight": [8],
    "state_net.0.bias": [8],
    "state_net.1.weight": [128, 8],
    "state_net.1.bias": [128],
    "state_net.3.weight": [128, 128],
    "state_net.3.bias": [128],
    "token_norm.weight": [1024],
    "token_norm.bias": [1024],
    "token_down.weight": [64, 1024],
    "token_up.weight": [1024, 64],
    "spatial_depthwise.weight": [64, 1, 5, 5],
    "spatial_pointwise.weight": [64, 64, 1, 1],
}


def canonical_sha256(value: object) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(record: object, label: str, seen: set[Path] | None = None) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise RuntimeError(f"invalid artifact record: {label}")
    value = record["path"]
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise RuntimeError(f"artifact path is not project-relative: {label}")
    candidate = ROOT / value
    if candidate.is_symlink():
        raise RuntimeError(f"artifact is a symbolic link: {label}")
    path = candidate.resolve(strict=True)
    if path.relative_to(ROOT.resolve()).as_posix() != value or not path.is_file():
        raise RuntimeError(f"artifact path is not canonical: {label}")
    if file_sha256(path) != record["sha256"]:
        raise RuntimeError(f"artifact digest changed: {label}")
    if seen is not None:
        if path in seen:
            raise RuntimeError(f"distinct artifacts share a file: {label}")
        seen.add(path)
    return path


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON artifact is not an object: {path}")
    return value


def jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise RuntimeError(f"JSONL row is not an object: {path}:{line_number}")
        rows.append(row)
    return rows


def finite(value: object, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"non-numeric evidence: {label}")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise RuntimeError(f"invalid numeric evidence: {label}={value}")
    return result


def mean(values: list[float]) -> float:
    if not values:
        raise RuntimeError("cannot average an empty metric")
    return sum(values) / len(values)


def recompute_counterfactual_mask(
        intact_path: Path, destroyed_path: Path, label: str,
) -> tuple[object, dict]:
    """Independently derive the locked binary mask from receipt-bound RGB.

    The producer is not trusted: this implementation starts from the two source
    PNGs and follows the exact algorithm recorded in ``POLICY``.
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except Exception as error:
        raise RuntimeError(
            "counterfactual mask verification requires cv2/numpy/Pillow") from error
    policy = POLICY["counterfactual_mask"]
    expected_size = tuple(policy["image_size_wh"])

    def load_rgb(path: Path, state: str):
        with Image.open(path) as image:
            if image.size != expected_size:
                raise RuntimeError(
                    f"source RGB dimensions changed: {label}.{state}: {image.size}")
            return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)

    intact = load_rgb(intact_path, "intact")
    destroyed = load_rgb(destroyed_path, "destroyed")
    difference = np.max(np.abs(
        intact.astype(np.int16) - destroyed.astype(np.int16)), axis=2)
    raw = (difference >= policy["difference_threshold_inclusive"]).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw, connectivity=policy["connected_components_connectivity"])
    if component_count < 2:
        raise RuntimeError(f"no foreground difference component: {label}")
    areas = stats[1:, cv2.CC_STAT_AREA]
    component_label = 1 + int(np.argmax(areas))
    component = (labels == component_label).astype(np.uint8)
    component_area = int(component.sum())
    raw_area = int(raw.sum())
    dominance = component_area / max(raw_area, 1)
    if dominance < policy["minimum_largest_component_fraction"]:
        raise RuntimeError(
            f"fragmented receipt-bound RGB difference: {label}: {dominance}")
    close_kernel = np.ones(
        tuple(policy["morphological_close_kernel_hw"]), dtype=np.uint8)
    mask = cv2.morphologyEx(component, cv2.MORPH_CLOSE, close_kernel)
    dilation_kernel = np.ones(
        tuple(policy["dilation_kernel_hw"]), dtype=np.uint8)
    mask = cv2.dilate(
        mask, dilation_kernel, iterations=policy["dilation_iterations"])
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise RuntimeError(
            f"receipt-bound mask contour count changed: {label}: {len(contours)}")
    cv2.drawContours(mask, contours, -1, color=1, thickness=cv2.FILLED)
    area = int(mask.sum())
    maximum_pixels = int(
        mask.shape[0] * mask.shape[1] * policy["maximum_mask_fraction"])
    if not policy["minimum_mask_pixels"] <= area <= maximum_pixels:
        raise RuntimeError(f"receipt-bound mask area is implausible: {label}: {area}")
    outside = mask == 0
    outside_mae = float(np.abs(
        intact.astype(np.float32) - destroyed.astype(np.float32))[outside].mean())
    if (not math.isfinite(outside_mae)
            or outside_mae > policy["maximum_outside_pair_rgb_mae"]):
        raise RuntimeError(
            f"receipt-bound outside-pair RGB MAE changed: {label}: {outside_mae}")
    ys, xs = np.nonzero(mask)
    return (mask * 255).astype(np.uint8), {
        "raw_difference_pixels": raw_area,
        "largest_component_pixels": component_area,
        "largest_component_fraction": dominance,
        "mask_pixels": area,
        "mask_fraction": area / float(mask.shape[0] * mask.shape[1]),
        "mask_bbox_xyxy": [
            int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "outside_pair_rgb_mae": outside_mae,
    }


def verify_pair_mask_artifact(
        mask_path: Path, intact_path: Path, destroyed_path: Path, label: str,
) -> tuple[object, dict]:
    """Require the stored mask to equal the independent RGB derivation bitwise."""
    try:
        import numpy as np
        from PIL import Image
    except Exception as error:
        raise RuntimeError("mask artifact verification dependencies are missing") from error
    expected, audit = recompute_counterfactual_mask(
        intact_path, destroyed_path, label)
    with Image.open(mask_path) as image:
        if (image.mode != "L"
                or image.size != tuple(POLICY["counterfactual_mask"]["image_size_wh"])):
            raise RuntimeError(f"prepared mask encoding changed: {label}")
        actual = np.array(image, dtype=np.uint8, copy=True)
    if (set(int(value) for value in np.unique(actual))
            - set(POLICY["counterfactual_mask"]["artifact_values"])
            or not np.array_equal(actual, expected)):
        raise RuntimeError(
            f"prepared mask is not receipt-bound RGB difference: {label}")
    return expected, audit


def project_rgb_backend_comparisons(
        report: dict, evaluation_groups: list[str], label: str,
) -> list[dict]:
    """Rebuild the wrapper rows from the hashed raw backend report."""
    expected_pair_ids = {
        f"{group_id}_{view_id}"
        for group_id in evaluation_groups for view_id in EXPECTED_VIEW_IDS}
    pairs = report.get("pairs")
    neutrality = report.get("neutrality")
    if (not isinstance(pairs, list) or len(pairs) != len(expected_pair_ids)
            or {row.get("pair_id") for row in pairs} != expected_pair_ids
            or not isinstance(neutrality, dict)
            or neutrality.get("pair_id") not in expected_pair_ids
            or type(neutrality.get("rgb_bitwise_equal")) is not bool
            or type(neutrality.get("latent_bitwise_equal")) is not bool):
        raise RuntimeError(f"RGB backend pair/neutrality changed: {label}")
    backend_fields = (
        "intact_correct_mask_mae", "intact_swapped_mask_mae",
        "destroyed_correct_mask_mae", "destroyed_swapped_mask_mae",
        "state_effect_inside_mask_mae", "state_effect_outside_mask_mae",
    )
    comparisons = []
    for index, row in enumerate(sorted(
            pairs, key=lambda value: value.get("pair_id", ""))):
        group_id = row.get("group_id")
        pair_id = row.get("pair_id")
        view_id = row.get("view_id")
        if (group_id not in evaluation_groups or view_id not in EXPECTED_VIEW_IDS
                or pair_id != f"{group_id}_{view_id}"):
            raise RuntimeError(f"RGB backend pair identity changed: {label}.{index}")
        values = {
            key: finite(row.get(key), f"{label}.backend[{index}].{key}",
                        nonnegative=True)
            for key in backend_fields}
        if max(values.values()) > 255.0:
            raise RuntimeError(f"RGB backend metric exceeds physical range: {label}")
        shared = {
            "group_id": group_id,
            "pair_id": pair_id,
            "inside_effect": row["state_effect_inside_mask_mae"],
            "outside_effect": row["state_effect_outside_mask_mae"],
            "zero_mask_rgb_bitwise_equal": neutrality["rgb_bitwise_equal"],
            "zero_mask_latent_bitwise_equal": neutrality["latent_bitwise_equal"],
        }
        comparisons.extend((
            {
                **shared, "state": "intact",
                "correct_mask_mae": row["intact_correct_mask_mae"],
                "wrong_mask_mae": row["intact_swapped_mask_mae"],
            },
            {
                **shared, "state": "destroyed",
                "correct_mask_mae": row["destroyed_correct_mask_mae"],
                "wrong_mask_mae": row["destroyed_swapped_mask_mae"],
            },
        ))
    return comparisons


def verify_combined_latent_payload(tensors: dict, payload: object):
    """Validate the exact cache consumed by training and both evaluators."""
    try:
        import torch
    except Exception as error:
        raise RuntimeError("combined latent cache verification requires torch") from error
    tensor_fields = {
        "format_version", "bridge_state_schema_version", *CACHE_TENSOR_SHAPES}
    latent_fields = tensor_fields | {"latents", "vae_scaling_factor"}
    if (not isinstance(payload, dict) or set(payload) != latent_fields
            or payload.get("format_version") != 1
            or type(payload.get("format_version")) is not int
            or payload.get("bridge_state_schema_version") != 1
            or type(payload.get("bridge_state_schema_version")) is not int
            or type(payload.get("vae_scaling_factor")) is not float
            or payload.get("vae_scaling_factor") != 0.07843137255
            or any(not torch.equal(payload[key], tensors[key])
                   for key in CACHE_TENSOR_SHAPES)):
        raise RuntimeError(
            "combined latent cache is not bitwise bound to verified control tensors")
    latents = payload["latents"]
    if (latents.dtype != torch.float32
            or list(latents.shape) != [64, 16, 18, 32]
            or not bool(torch.isfinite(latents).all())):
        raise RuntimeError("cached latent semantic contract changed")
    return latents


def verify_cached_latents_against_receipt_rgb(
        rgb_paths: dict[int, Path], latents,
) -> dict:
    """Re-encode every receipted RGB and require an exact cached latent."""
    try:
        import numpy as np
        import torch
        from einops import rearrange
        from PIL import Image
        from vae import VAE_models
    except Exception as error:
        raise RuntimeError("independent latent recomputation dependencies are missing") from error
    if (not torch.backends.mps.is_available() or set(rgb_paths) != set(range(64))
            or list(latents.shape) != [64, 16, 18, 32]):
        raise RuntimeError("independent latent recomputation contract changed")
    policy = POLICY["latent_cache"]
    device = torch.device("mps")
    model = VAE_models[policy["encoder"]]()
    checkpoint = torch.load(
        ROOT / FROZEN_MODEL_INPUTS["vae"]["path"], map_location="cpu",
        weights_only=True, mmap=True)
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False).eval().to(device)
    try:
        for index in range(64):
            with Image.open(rgb_paths[index]) as image:
                if image.size != (640, 360):
                    raise RuntimeError(
                        f"latent source RGB dimensions changed: index={index}")
                array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
            image_tensor = torch.from_numpy(array).permute(2, 0, 1).float()
            image_tensor.div_(255.0).unsqueeze_(0)
            with torch.inference_mode():
                recomputed = model.encode(
                    image_tensor.to(device) * 2.0 - 1.0).mean
                recomputed = recomputed * policy["scaling_factor"]
                recomputed = rearrange(
                    recomputed, "b (h w) c -> b c h w", h=18, w=32)[0]
                recomputed = recomputed.float().cpu()
            if not torch.equal(recomputed, latents[index]):
                difference = (recomputed - latents[index]).abs()
                raise RuntimeError(
                    "cached latent is not the frozen-VAE encoding of receipt-bound RGB: "
                    f"index={index} max_abs={float(difference.max())}")
    finally:
        del model
        torch.mps.empty_cache()
    return {
        "records": 64,
        "device": "mps",
        "dtype": "torch.float32",
        "bitwise_equal": True,
        "vae_sha256": FROZEN_MODEL_INPUTS["vae"]["sha256"],
    }


def camera_signature(frame: dict, label: str) -> list[float]:
    camera = frame.get("camera")
    if not isinstance(camera, dict):
        raise RuntimeError(f"camera is missing: {label}")
    position = camera.get("position")
    if not isinstance(position, list) or len(position) != 3:
        raise RuntimeError(f"camera position changed: {label}")
    values = [
        *position, camera.get("yaw_deg"), camera.get("pitch_deg"),
        camera.get("vertical_fov_deg"),
    ]
    return [finite(value, f"{label}.camera[{index}]")
            for index, value in enumerate(values)]


def _raw_rgb_contract(
        rgb: list[dict], frames: list[dict], ticks: list[dict], label: str,
) -> None:
    if (not rgb or not frames or not ticks
            or [row.get("index") for row in rgb] != list(range(len(rgb)))
            or [row.get("index") for row in frames] != list(range(len(frames)))
            or [row.get("index") for row in ticks] != list(range(len(ticks)))):
        raise RuntimeError(f"raw RGB/frame/tick indices changed: {label}")
    previous_tick = -1
    seen_paths = set()
    for position, row in enumerate(rgb):
        tick = row.get("latest_tick_index")
        frame = row.get("source_frame_index")
        path = row.get("path")
        if (isinstance(tick, bool) or not isinstance(tick, int)
                or isinstance(frame, bool) or not isinstance(frame, int)
                or not 0 <= tick < len(ticks) or not 0 <= frame < len(frames)
                or tick <= previous_tick or not isinstance(path, str)
                or not path.startswith("rgb/") or not path.endswith(".png")
                or path in seen_paths
                or frames[frame].get("latest_tick_index") != tick):
            raise RuntimeError(f"raw RGB mapping changed: {label}[{position}]")
        previous_tick = tick
        seen_paths.add(path)
        camera_signature(frames[frame], f"{label}.frames[{frame}]")


def _zero_action_interval(
        rgb: list[dict], ticks: list[dict], rgb_position: int, label: str,
) -> bool:
    end = rgb[rgb_position]["latest_tick_index"]
    start = (rgb[rgb_position - 1]["latest_tick_index"] + 1
             if rgb_position > 0 else 0)
    if not 0 <= start <= end < len(ticks):
        raise RuntimeError(f"invalid RGB action interval: {label}")
    for tick_index in range(start, end + 1):
        tick = ticks[tick_index]
        input_state = tick.get("input_state")
        if not isinstance(input_state, dict):
            raise RuntimeError(f"input state is missing: {label}@{tick_index}")
        action = tick.get("derived_action_25d")
        if not isinstance(action, list) or len(action) != 25:
            raise RuntimeError(
                f"derived action shape changed: {label}@{tick_index}")
        action_values = [
            finite(value, f"{label}.derived_action[{index}]@{tick_index}")
            for index, value in enumerate(action)]
        hotbar = input_state.get("hotbar_keys")
        if (any(input_state.get(field) is not False
                for field in ACTION_BOOLEAN_FIELDS)
                or not isinstance(hotbar, list) or len(hotbar) != 9
                or any(value is not False for value in hotbar)
                or any(value != 0.0 for value in action_values)
                or finite(input_state.get("derived_yaw_delta_deg"),
                          f"{label}.yaw@{tick_index}") != 0.0
                or finite(input_state.get("derived_pitch_delta_deg"),
                          f"{label}.pitch@{tick_index}") != 0.0):
            return False
    return True


def locked_group_view_selection(
        group_id: str, group_report: dict, raw: dict[str, dict],
) -> dict[str, dict[str, dict]]:
    """Recompute the two allowed paired views only from receipted raw files."""
    paired_scenarios = ("break_revisit", "no_attack_revisit")
    if set(raw) < set(paired_scenarios):
        raise RuntimeError(f"paired raw scenarios are missing: {group_id}")
    for scenario in paired_scenarios:
        payload = raw[scenario]
        _raw_rgb_contract(
            payload["rgb"], payload["frames"], payload["ticks"],
            f"{group_id}.{scenario}")
    break_raw = raw["break_revisit"]
    intact_raw = raw["no_attack_revisit"]
    break_rgb = break_raw["rgb"]
    intact_rgb = intact_raw["rgb"]
    if ([row["latest_tick_index"] for row in break_rgb]
            != [row["latest_tick_index"] for row in intact_rgb]
            or len(break_rgb) != len(intact_rgb)):
        raise RuntimeError(f"paired RGB tick schedules changed: {group_id}")
    for position in range(len(break_rgb)):
        left = camera_signature(
            break_raw["frames"][break_rgb[position]["source_frame_index"]],
            f"{group_id}.break.camera[{position}]")
        right = camera_signature(
            intact_raw["frames"][intact_rgb[position]["source_frame_index"]],
            f"{group_id}.intact.camera[{position}]")
        if left != right:
            raise RuntimeError(f"paired camera sequence changed: {group_id}@{position}")

    group = group_report.get("group", {})
    target_block_id = group.get("target_block_id")
    phase = group_report.get("phase_policy", {})
    stable_ticks = group_report.get("metrics", {}).get("stable_revisit_ticks")
    if (not isinstance(target_block_id, str)
            or not isinstance(stable_ticks, list) or not stable_ticks
            or any(isinstance(tick, bool) or not isinstance(tick, int)
                   for tick in stable_ticks)
            or stable_ticks != sorted(set(stable_ticks))):
        raise RuntimeError(f"stable-view contract changed: {group_id}")

    def block_id(payload: dict, row: dict, label: str) -> str:
        tracked = payload["ticks"][row["latest_tick_index"]].get("tracked_voxel")
        value = tracked.get("block_id") if isinstance(tracked, dict) else None
        if not isinstance(value, str):
            raise RuntimeError(f"tracked voxel state is missing: {label}")
        return value

    destroyed_positions = [
        position for position, row in enumerate(break_rgb)
        if block_id(break_raw, row, f"{group_id}.break[{position}]") == "minecraft:air"
    ]
    if not destroyed_positions:
        raise RuntimeError(f"no destroyed observation exists: {group_id}")
    first_destroyed = destroyed_positions[0]
    initial_camera = camera_signature(
        break_raw["frames"][break_rgb[0]["source_frame_index"]],
        f"{group_id}.initial_camera")
    first_motion = next((
        position for position in range(first_destroyed + 1, len(break_rgb))
        if camera_signature(
            break_raw["frames"][break_rgb[position]["source_frame_index"]],
            f"{group_id}.motion[{position}]") != initial_camera
    ), None)
    if first_motion is None or first_motion <= 0:
        raise RuntimeError(f"scripted camera motion is missing: {group_id}")
    initial_clean = first_motion - 1
    if (initial_clean - first_destroyed < 8
            or break_rgb[initial_clean]["latest_tick_index"]
            < phase.get("destroy_tick", math.inf)
            or break_rgb[initial_clean]["latest_tick_index"]
            >= phase.get("first_fully_out_tick", -math.inf)):
        raise RuntimeError(f"initial-clean selection changed: {group_id}")
    stable_tick = max(stable_ticks)
    stable_positions = [
        position for position, row in enumerate(break_rgb)
        if row["latest_tick_index"] == stable_tick]
    if len(stable_positions) != 1:
        raise RuntimeError(f"maximum stable tick is not a unique RGB row: {group_id}")
    stable_revisit = stable_positions[0]
    selections = {
        "initial_clean": initial_clean,
        "stable_revisit": stable_revisit,
    }
    if (len(set(selections.values())) != 2
            or camera_signature(
                break_raw["frames"][break_rgb[initial_clean]["source_frame_index"]],
                f"{group_id}.initial_clean")
            == camera_signature(
                break_raw["frames"][break_rgb[stable_revisit]["source_frame_index"]],
                f"{group_id}.stable_revisit")):
        raise RuntimeError(f"two-view camera diversity changed: {group_id}")

    result = {}
    for view_id, position in selections.items():
        result[view_id] = {}
        for scenario, expected_state in (
                ("break_revisit", "minecraft:air"),
                ("no_attack_revisit", target_block_id)):
            payload = raw[scenario]
            row = payload["rgb"][position]
            if (block_id(payload, row, f"{group_id}.{view_id}.{scenario}")
                    != expected_state
                    or not _zero_action_interval(
                        payload["rgb"], payload["ticks"], position,
                        f"{group_id}.{view_id}.{scenario}")):
                raise RuntimeError(
                    f"selected view state/action changed: {group_id}.{view_id}.{scenario}")
            frame_index = row["source_frame_index"]
            result[view_id][scenario] = {
                "source_rgb_index": row["index"],
                "source_tick_index": row["latest_tick_index"],
                "source_frame_index": frame_index,
                "source_session_file": row["path"],
                "camera_signature": camera_signature(
                    payload["frames"][frame_index],
                    f"{group_id}.{view_id}.{scenario}.camera"),
            }
    return result


def checkpoint_parameter_count(
        path: Path, *, expected_blind_groups: list[str] | None = None,
) -> int:
    try:
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError(f"checkpoint cannot be loaded safely: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("checkpoint payload is not a mapping")
    if set(payload) != set(EXPECTED_CHECKPOINT_METADATA) | {"state_dict", "extra"}:
        raise RuntimeError("checkpoint top-level schema changed")
    for key, expected in EXPECTED_CHECKPOINT_METADATA.items():
        actual = payload.get(key)
        if key == "state_feature_indices" and isinstance(actual, list):
            actual = tuple(actual)
        if actual != expected or (key != "state_feature_indices"
                                  and type(actual) is not type(expected)):
            raise RuntimeError(f"checkpoint metadata changed: {key}")
    extra = payload.get("extra")
    expected_blind = [] if expected_blind_groups is None else expected_blind_groups
    if (not isinstance(extra, dict) or extra.get("blind_groups") != expected_blind
            or extra.get("blind_group_payloads_indexed", []) != []
            or extra.get("pair_accumulation") is not True):
        raise RuntimeError("checkpoint extra provenance changed or contains blind groups")
    state = payload.get("state_dict")
    if (not isinstance(state, dict) or set(state) != set(EXPECTED_STATE_SHAPES)
            or any(not isinstance(key, str) or not hasattr(value, "numel")
                   for key, value in state.items())):
        raise RuntimeError("checkpoint has no exact Adapter state_dict schema")
    count = 0
    for key, tensor in state.items():
        if list(tensor.shape) != EXPECTED_STATE_SHAPES[key]:
            raise RuntimeError(f"checkpoint tensor shape changed: {key}")
        if not getattr(tensor, "is_floating_point", lambda: False)():
            raise RuntimeError(f"checkpoint tensor is not floating point: {key}")
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"checkpoint tensor is non-finite: {key}")
        count += int(tensor.numel())
    if count <= 0 or count >= 1_000_000:
        raise RuntimeError(f"Adapter parameter count is outside lightweight scope: {count}")
    return count


def validate_dataset_manifest(
        path: Path, record: dict, collection_record: dict,
        collection: dict, folds: dict[str, list[str]], blind_ids: list[str],
        seen_paths: set[Path]) -> dict:
    data = load_json(path)
    if (data.get("schema") != "oasis_v41_dataset_source_manifest"
            or data.get("schema_version") != 1
            or data.get("training_collection_lock") != collection_record):
        raise RuntimeError("dataset source manifest identity changed")
    expected_partition = {
        "training_role": "supplement_train",
        "folds": folds,
        "excluded_calibration_groups": [f"R{i:02d}" for i in range(10)],
        "excluded_failed_v4_groups": ["T00"],
        "excluded_blind_groups": blind_ids,
    }
    if data.get("partition") != expected_partition:
        raise RuntimeError("dataset partition contains an excluded or missing group")
    source_path = artifact(data.get("source_index"), "source_index", seen_paths)
    source_rows = jsonl(source_path)
    expected_episode_keys = {
        (group_id, scenario) for group_ids in folds.values()
        for group_id in group_ids for scenario in SCENARIOS}
    actual_episode_keys = {
        (row.get("group_id"), row.get("scenario")) for row in source_rows}
    if (len(source_rows) != 48 or actual_episode_keys != expected_episode_keys
            or any(row.get("episode_id") != f"{row.get('group_id')}_{row.get('scenario')}"
                   for row in source_rows)):
        raise RuntimeError("dataset source index is not the exact 48-episode training set")
    locked_episodes = {
        row["episode_id"]: row
        for row in collection.get("training_receipts", {}).get("episodes", [])}
    if set(locked_episodes) != {row["episode_id"] for row in source_rows}:
        raise RuntimeError("dataset source index is not bound to all training receipts")
    receipt_file_maps = {}
    source_meta = {}
    source_seen: set[Path] = set()
    for row in source_rows:
        locked = locked_episodes[row["episode_id"]]
        receipt_path = artifact(
            {"path": locked["path"], "sha256": locked["sha256"]},
            f"episode_receipt.{row['episode_id']}", source_seen)
        receipt = load_json(receipt_path)
        expected_fold = "A" if row["group_id"] in folds["A"] else "B"
        if (row.get("fold") != expected_fold
                or row.get("episode_receipt")
                != {"path": locked["path"], "sha256": locked["sha256"]}
                or row.get("session") != receipt.get("session")
                or row.get("session_tree_sha256") != locked["session_tree_sha256"]
                or receipt.get("session_manifest", {}).get("tree_sha256")
                != locked["session_tree_sha256"]):
            raise RuntimeError(f"dataset source row lineage changed: {row['episode_id']}")
        receipt_file_maps[row["episode_id"]] = {
            item["path"]: item["sha256"]
            for item in receipt["session_manifest"]["files"]}
        raw = {}
        for name in ("rgb.jsonl", "frames.jsonl", "ticks.jsonl"):
            digest = receipt_file_maps[row["episode_id"]].get(name)
            raw_path = artifact({
                "path": f"{receipt['session']}/{name}", "sha256": digest,
            }, f"raw.{row['episode_id']}.{name}", source_seen)
            raw[name.removesuffix(".jsonl")] = jsonl(raw_path)
        source_meta[row["episode_id"]] = {
            "group_id": row["group_id"], "scenario": row["scenario"],
            "session": receipt["session"], "raw": raw,
        }

    train_ids = set(folds["A"]) | set(folds["B"])
    locked_groups = {
        row["group_id"]: row
        for row in collection.get("training_receipts", {}).get("groups", [])}
    if set(locked_groups) != train_ids:
        raise RuntimeError("dataset source is not bound to all training group receipts")
    view_selection = {}
    group_target_blocks = {}
    for group_id in sorted(train_ids):
        locked = locked_groups[group_id]
        receipt_path = artifact(
            {"path": locked["path"], "sha256": locked["sha256"]},
            f"group_receipt.{group_id}", source_seen)
        receipt = load_json(receipt_path)
        if receipt.get("group_id") != group_id:
            raise RuntimeError(f"training group receipt identity changed: {group_id}")
        report_path = artifact({
            "path": receipt.get("group_report"),
            "sha256": receipt.get("group_report_sha256"),
        }, f"group_report.{group_id}", source_seen)
        report = load_json(report_path)
        expected_receipts = {
            f"{group_id}_{scenario}": locked_episodes[f"{group_id}_{scenario}"]["sha256"]
            for scenario in SCENARIOS}
        actual_receipts = {
            item.get("episode_id"): item.get("sha256")
            for item in receipt.get("episode_receipts", [])}
        if (report.get("status") != "PASS" or report.get("group_id") != group_id
                or actual_receipts != expected_receipts):
            raise RuntimeError(f"training group report lineage changed: {group_id}")
        target_block = report.get("group", {}).get("target_block_id")
        if target_block not in BLOCK_STATE_FEATURE_INDEX:
            raise RuntimeError(f"training target block changed: {group_id}")
        group_target_blocks[group_id] = target_block
        raw = {
            scenario: source_meta[f"{group_id}_{scenario}"]["raw"]
            for scenario in SCENARIOS}
        view_selection[group_id] = locked_group_view_selection(
            group_id, report, raw)

    prepared = data.get("prepared_records", {})
    manifest_path = artifact(prepared.get("manifest"), "prepared_manifest", seen_paths)
    prepared_rows = jsonl(manifest_path)
    if (prepared.get("records") != 64 or len(prepared_rows) != 64
            or prepared.get("pairs") != 32
            or prepared.get("views_per_group") != 2
            or prepared.get("view_ids") != list(EXPECTED_VIEW_IDS)
            or prepared.get("selection_policy") != EXPECTED_VIEW_SELECTION_POLICY
            or prepared.get("states_per_pair") != 2
            or [row.get("sample_index") for row in prepared_rows] != list(range(64))
            or any(set(row) != PREPARED_ROW_FIELDS for row in prepared_rows)
            or {row.get("group_id") for row in prepared_rows} != train_ids
            or any(row.get("group_id") not in train_ids for row in prepared_rows)):
        raise RuntimeError("prepared-record contract changed or contains excluded groups")
    pair_counts = Counter((row.get("group_id"), row.get("pair_id")) for row in prepared_rows)
    if len(pair_counts) != 32 or set(pair_counts.values()) != {2}:
        raise RuntimeError("prepared records are not 32 intact/destroyed pairs")
    if Counter(row.get("group_id") for row in prepared_rows) != Counter(
            {group_id: 4 for group_id in train_ids}):
        raise RuntimeError("prepared records are not exactly four rows per group")
    for pair in pair_counts:
        pair_rows = [row for row in prepared_rows
                     if (row.get("group_id"), row.get("pair_id")) == pair]
        states = {row.get("state") for row in pair_rows}
        view_ids = {row.get("view_id") for row in pair_rows}
        if (states != {"intact", "destroyed"} or len(view_ids) != 1
                or pair[1] != f"{pair[0]}_{next(iter(view_ids))}"):
            raise RuntimeError(f"prepared pair state contract changed: {pair}")
    for group_id in train_ids:
        group_rows = [row for row in prepared_rows if row.get("group_id") == group_id]
        if Counter(row.get("view_id") for row in group_rows) != Counter({
                view_id: 2 for view_id in EXPECTED_VIEW_IDS}):
            raise RuntimeError(f"prepared two-view contract changed: {group_id}")
    prepared_rgb_paths = {}
    for index, row in enumerate(prepared_rows):
        group_id = row.get("group_id")
        view_id = row.get("view_id")
        state = row.get("state")
        scenario = ("break_revisit" if state == "destroyed"
                    else "no_attack_revisit" if state == "intact" else None)
        episode_id = f"{group_id}_{scenario}" if scenario is not None else None
        locked = locked_episodes.get(episode_id)
        source_file = row.get("source_session_file")
        expected = view_selection.get(group_id, {}).get(view_id, {}).get(scenario, {})
        source_digest = (receipt_file_maps.get(episode_id, {}).get(source_file)
                         if isinstance(source_file, str) else None)
        expected_rgb_path = (
            f"{source_meta[episode_id]['session']}/{source_file}"
            if episode_id in source_meta and isinstance(source_file, str) else None)
        if (locked is None or row.get("source_episode_id") != episode_id
                or row.get("source_scenario") != scenario
                or row.get("target_block_id") != group_target_blocks.get(group_id)
                or row.get("source_episode_receipt_sha256") != locked["sha256"]
                or row.get("source_session_tree_sha256") != locked["session_tree_sha256"]
                or source_meta[episode_id]["group_id"] != row.get("group_id")
                or source_meta[episode_id]["scenario"] != scenario
                or row.get("source_rgb_index") != expected.get("source_rgb_index")
                or row.get("source_tick_index") != expected.get("source_tick_index")
                or row.get("source_frame_index") != expected.get("source_frame_index")
                or row.get("camera_signature") != expected.get("camera_signature")
                or source_file != expected.get("source_session_file")
                or not isinstance(source_file, str)
                or not source_file.startswith("rgb/") or not source_file.endswith(".png")
                or source_digest != row.get("source_frame_content_sha256")
                or row.get("rgb_path") != expected_rgb_path
                or row.get("rgb_sha256") != source_digest
                or row.get("action_is_zero") is not True):
            raise RuntimeError(f"prepared row lineage changed: index={index}")
        prepared_rgb_paths[index] = artifact({
            "path": expected_rgb_path, "sha256": source_digest,
        }, f"prepared_rgb.{index}", source_seen)
    prepared_root = canonical_sha256(prepared_rows)
    if prepared.get("canonical_rows_sha256") != prepared_root:
        raise RuntimeError("prepared canonical-row root changed")
    pair_masks = {}
    for group_id, pair_id in sorted(pair_counts):
        indexed_rows = [(index, row) for index, row in enumerate(prepared_rows)
                        if row["group_id"] == group_id
                        and row["pair_id"] == pair_id]
        rows = [row for _, row in indexed_rows]
        records = {(row["mask_path"], row["mask_sha256"],
                    finite(row["patch_mask_sum"], "patch_mask_sum", nonnegative=True),
                    finite(row["latent_mask_sum"], "latent_mask_sum", nonnegative=True))
                   for row in rows}
        if len(records) != 1:
            raise RuntimeError(f"prepared pair mask identity changed: {group_id}.{pair_id}")
        mask_path, mask_sha, patch_sum, latent_sum = next(iter(records))
        path = artifact(
            {"path": mask_path, "sha256": mask_sha},
            f"prepared_mask.{group_id}.{pair_id}", seen_paths)
        state_indices = {row["state"]: index for index, row in indexed_rows}
        if set(state_indices) != {"intact", "destroyed"}:
            raise RuntimeError(f"prepared pair states changed: {group_id}.{pair_id}")
        mask_array, mask_audit = verify_pair_mask_artifact(
            path,
            prepared_rgb_paths[state_indices["intact"]],
            prepared_rgb_paths[state_indices["destroyed"]],
            f"{group_id}.{pair_id}")
        pair_masks[(group_id, pair_id)] = {
            "path": path, "array": mask_array, "audit": mask_audit,
            "patch_sum": patch_sum, "latent_sum": latent_sum}

    cache = data.get("cache", {})
    if cache.get("vae_model_input") != FROZEN_MODEL_INPUTS["vae"]:
        raise RuntimeError("latent cache is not bound to the preregistered VAE")
    tensor_path = artifact(cache.get("tensors"), "cached_tensors", seen_paths)
    latent_path = artifact(cache.get("latents"), "cached_latents", seen_paths)
    if cache.get("prepared_rows_sha256") != prepared_root:
        raise RuntimeError("cache is not bound to the prepared-row root")
    try:
        import numpy as np
        import torch
        from PIL import Image
        from torch.nn import functional as F
        tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
        latents_payload = torch.load(latent_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError("cached tensor artifacts cannot be loaded safely") from error
    expected_shapes = CACHE_TENSOR_SHAPES
    tensor_fields = {
        "format_version", "bridge_state_schema_version", *expected_shapes}
    if (not isinstance(tensors, dict) or set(tensors) != tensor_fields
            or tensors.get("format_version") != 1
            or type(tensors.get("format_version")) is not int
            or tensors.get("bridge_state_schema_version") != 1
            or type(tensors.get("bridge_state_schema_version")) is not int
            or any(list(tensors[key].shape) != shape
                   for key, shape in expected_shapes.items())
            or any(tensors[key].dtype != torch.float32 for key in expected_shapes)
            or int(torch.count_nonzero(tensors["actions"]).item()) != 0
            or any(not bool(torch.isfinite(tensors[key]).all())
                   for key in expected_shapes)
            or any(float(tensors[key].min()) < 0.0 or float(tensors[key].max()) > 1.0
                   for key in ("patch_masks", "latent_masks"))):
        raise RuntimeError("cached tensor semantic contract changed")
    states = tensors["states"]
    for index, row in enumerate(prepared_rows):
        present = 1.0 if row["state"] == "intact" else 0.0
        expected_block_feature = BLOCK_STATE_FEATURE_INDEX[row["target_block_id"]]
        target_one_hot = states[index, 20:26]
        if (float(states[index, 0]) != 1.0
                or float(states[index, 30]) != present
                or float(states[index, 31]) != 1.0 - present
                or float(states[index, 58]) != present
                or int(torch.count_nonzero(target_one_hot).item()) != 1
                or float(states[index, expected_block_feature]) != 1.0
                or int(torch.count_nonzero(states[index, 59:]).item()) != 0):
            raise RuntimeError(
                f"cached BridgeState row is not aligned with prepared state: {index}")
    for group_id, pair_id in pair_counts:
        indices = [index for index, row in enumerate(prepared_rows)
                   if row["group_id"] == group_id and row["pair_id"] == pair_id]
        mask_record = pair_masks[(group_id, pair_id)]
        mask_array = mask_record["array"].astype(np.float32) / 255.0
        mask = torch.from_numpy(mask_array)[None, None]
        expected_patch = F.interpolate(mask, size=(9, 16), mode="area")[0, 0]
        expected_latent = F.interpolate(mask, size=(18, 32), mode="area")[0, 0]
        if (len(indices) != 2
                or float(expected_patch.max()) <= 0.0
                or float(expected_latent.sum()) <= 0.0
                or not torch.equal(tensors["patch_masks"][indices[0]], expected_patch)
                or not torch.equal(tensors["latent_masks"][indices[0]], expected_latent)
                or not torch.equal(
                    tensors["patch_masks"][indices[0]],
                    tensors["patch_masks"][indices[1]])
                or not torch.equal(
                    tensors["latent_masks"][indices[0]],
                    tensors["latent_masks"][indices[1]])
                or abs(float(expected_patch.sum()) - mask_record["patch_sum"]) > 1e-6
                or abs(float(expected_latent.sum()) - mask_record["latent_sum"]) > 1e-6):
            raise RuntimeError(
                f"cached paired masks are not state-aligned: {group_id}.{pair_id}")
    latents = verify_combined_latent_payload(tensors, latents_payload)
    latent_recomputation = verify_cached_latents_against_receipt_rgb(
        prepared_rgb_paths, latents)
    code = data.get("preprocessing_code", {})
    if not isinstance(code, dict) or set(code) != {"builder", "preparation", "encoder"}:
        raise RuntimeError("preprocessing code provenance is incomplete")
    for name, code_record in code.items():
        if code_record.get("path") != EXPECTED_PREPROCESSING_CODE_PATHS[name]:
            raise RuntimeError(f"unexpected preprocessing code path: {name}")
        artifact(code_record, f"preprocessing_code.{name}", seen_paths)
    return {
        "record": record,
        "source_index_sha256": file_sha256(source_path),
        "prepared_manifest_sha256": file_sha256(manifest_path),
        "cached_tensors_sha256": file_sha256(tensor_path),
        "cached_latents_sha256": file_sha256(latent_path),
        "vae_model_input": cache.get("vae_model_input"),
        "latent_recomputation": latent_recomputation,
        "root_sha256": canonical_sha256(data),
    }


def validate_training_provenance(
        path: Path, record: dict, dataset_record: dict,
        dataset_summary: dict, folds: dict[str, list[str]], final_checkpoint_record: dict,
        seen: set[Path]) -> tuple[dict, dict]:
    data = load_json(path)
    if (data.get("schema") != "oasis_v41_training_provenance"
            or data.get("schema_version") != 1
            or data.get("dataset_source_manifest") != dataset_record):
        raise RuntimeError("training provenance identity changed")
    inputs = data.get("model_inputs", {})
    if inputs != FROZEN_MODEL_INPUTS:
        raise RuntimeError("training model inputs differ from preregistered artifacts")
    for name, input_record in inputs.items():
        artifact({
            "path": input_record["path"], "sha256": input_record["sha256"],
        }, f"model_inputs.{name}", seen)
    warmstart_path = ROOT / inputs["warmstart"]["path"]
    if checkpoint_parameter_count(warmstart_path) != 156_497:
        raise RuntimeError("preregistered warmstart checkpoint schema changed")
    config = data.get("configuration", {})
    if config != POLICY["execution"]["training_configuration"]:
        raise RuntimeError("training configuration is outside the locked lightweight contract")
    runs = data.get("runs", {})
    if set(runs) != {"A_to_B", "B_to_A", "final_fit"}:
        raise RuntimeError("training runs are incomplete")
    expected_runs = {
        "A_to_B": (folds["A"], folds["B"], POLICY["fold_state_replays"],
                   POLICY["fold_optimizer_steps"]),
        "B_to_A": (folds["B"], folds["A"], POLICY["fold_state_replays"],
                   POLICY["fold_optimizer_steps"]),
        "final_fit": (folds["A"] + folds["B"], [], POLICY["final_state_replays"],
                      POLICY["final_optimizer_steps"]),
    }
    checkpoints = {}
    for name, (train_ids, eval_ids, replays, steps) in expected_runs.items():
        run = runs[name]
        if (not isinstance(run, dict) or set(run) != {
                "train_groups", "evaluation_groups", "state_replays",
                "optimizer_steps", "initial_module_sha256", "trainer_report",
                "checkpoint"}
                or run.get("train_groups") != train_ids
                or run.get("evaluation_groups") != eval_ids
                or run.get("state_replays") != replays
                or run.get("optimizer_steps") != steps
                or run.get("initial_module_sha256")
                != config["initial_module_sha256"]):
            raise RuntimeError(f"training run contract changed: {name}")
        trainer_report_path = artifact(
            run.get("trainer_report"), f"runs.{name}.trainer_report", seen)
        if name == "final_fit":
            if run.get("checkpoint") != final_checkpoint_record:
                raise RuntimeError("final-fit checkpoint identity changed")
            checkpoint = artifact(run.get("checkpoint"), f"runs.{name}.checkpoint")
        else:
            checkpoint = artifact(run.get("checkpoint"), f"runs.{name}.checkpoint", seen)
        count = checkpoint_parameter_count(
            checkpoint,
            expected_blind_groups=[f"Z{index:02d}" for index in range(8)])
        if count != config["adapter_parameters"]:
            raise RuntimeError(f"checkpoint parameter count changed: {name} {count}")
        trainer_report = load_json(trainer_report_path)
        manifest = trainer_report.get("manifest", {})
        expected_pair_ids = [
            f"{group_id}_{view_id}" for group_id in train_ids
            for view_id in EXPECTED_VIEW_IDS]
        expected_eval_pair_ids = [
            f"{group_id}_{view_id}" for group_id in eval_ids
            for view_id in EXPECTED_VIEW_IDS]
        final_mode = name == "final_fit"
        expected_validation = None if final_mode else trainer_report.get(
            "final_validation")
        if (trainer_report.get("schema") != "oasis_v41_locked_trainer_report"
                or trainer_report.get("schema_version") != 1
                or trainer_report.get("status") != "PASS"
                or trainer_report.get("adapter_parameters")
                != config["adapter_parameters"]
                or trainer_report.get("trainable_adapter_parameters")
                != config["trainable_parameters"]
                or manifest.get("architecture") != "token_mixing_invariant_v4_k5"
                or manifest.get("input_checkpoint")
                != FROZEN_MODEL_INPUTS["warmstart"]["path"]
                or manifest.get("input_checkpoint_sha256")
                != FROZEN_MODEL_INPUTS["warmstart"]["sha256"]
                or manifest.get("source_manifest_sha256")
                != dataset_summary["prepared_manifest_sha256"]
                or manifest.get("source_latents_sha256")
                != dataset_summary["cached_latents_sha256"]
                or manifest.get("checkpoint_gate")
                != FROZEN_MODEL_INPUTS["warmstart"]["initial_gate_float32"]
                or manifest.get("initial_gate") != config["initial_gate"]
                or manifest.get("initialization_policy") != "direct checkpoint restore"
                or manifest.get("mixer_kernel_size") != config["mixer_kernel_size"]
                or manifest.get("initial_module_sha256")
                != config["initial_module_sha256"]
                or manifest.get("train_groups") != train_ids
                or manifest.get("validation_groups") != eval_ids
                or manifest.get("untouched_groups")
                != [f"Z{index:02d}" for index in range(8)]
                or manifest.get("blind_groups")
                != [f"Z{index:02d}" for index in range(8)]
                or manifest.get("external_holdout_groups")
                != [f"Z{index:02d}" for index in range(8)]
                or manifest.get("unused_cached_groups") != []
                or manifest.get("blind_group_payloads_indexed") != []
                or manifest.get("train_pair_ids") != expected_pair_ids
                or manifest.get("validation_pair_ids") != expected_eval_pair_ids
                or manifest.get("steps") != replays
                or manifest.get("state_replays") != replays
                or manifest.get("optimizer_steps") != steps
                or manifest.get("pair_accumulation")
                is not config["pair_accumulation"]
                or manifest.get("freeze_token_norm_affine")
                is not config["freeze_token_norm_affine"]
                or manifest.get("final_fit_mode") is not final_mode
                or manifest.get("optimizer_updates_per_paired_view") != 4.0
                or manifest.get("validate_every")
                != (config["final_fit_validate_every"] if final_mode
                    else config["fold_validate_every"])
                or manifest.get("learning_rate") != config["learning_rate"]
                or manifest.get("outside_loss_weight")
                != config["outside_loss_weight"]
                or manifest.get("pixel_loss_weight") != config["pixel_loss_weight"]
                or manifest.get("minimum_loss_reduction")
                != config["minimum_loss_reduction"]
                or manifest.get("destroyed_loss_weight")
                != config["destroyed_loss_weight"]
                or manifest.get("intact_loss_weight")
                != config["intact_loss_weight"]
                or manifest.get("destroyed_pixel_max_multiplier")
                != config["destroyed_pixel_max_multiplier"]
                or manifest.get("destroyed_pixel_area_start")
                != config["destroyed_pixel_area_start"]
                or manifest.get("destroyed_pixel_area_full")
                != config["destroyed_pixel_area_full"]
                or manifest.get("snapshot_policy") != config["snapshot_policy"]
                or manifest.get("supervision_timesteps")
                != config["supervision_timesteps"]
                or manifest.get("gradient_forwards")
                != replays * len(config["supervision_timesteps"])
                or manifest.get("seed") != config["seed"]
                or (final_mode and (
                    trainer_report.get("initial_validation") is not None
                    or trainer_report.get("final_validation") is not None
                    or trainer_report.get("validations") != []))):
            raise RuntimeError(f"locked trainer report changed: {name}")
        try:
            import torch
            checkpoint_payload = torch.load(
                checkpoint, map_location="cpu", weights_only=True)
        except Exception as error:
            raise RuntimeError(f"checkpoint cannot be reloaded: {name}") from error
        extra = checkpoint_payload.get("extra", {})
        expected_extra_keys = {
            "status", "purpose", "fixed_step", "supervision_timesteps",
            "validation", "pair_accumulation", "final_fit_mode",
            "initialization_policy", "blind_groups",
            "blind_group_payloads_indexed", "v41_locked_mode",
            "initial_module_sha256", "train_groups", "validation_groups",
            "source_manifest_sha256", "source_latents_sha256",
            "warmstart_sha256",
        }
        if (set(extra) != expected_extra_keys or extra.get("status") != "PASS"
                or extra.get("fixed_step") != replays
                or extra.get("supervision_timesteps")
                != config["supervision_timesteps"]
                or extra.get("validation") != (
                    None if final_mode else expected_validation.get("aggregate"))
                or extra.get("pair_accumulation") is not True
                or extra.get("final_fit_mode") is not final_mode
                or extra.get("initialization_policy") != "direct checkpoint restore"
                or extra.get("blind_groups")
                != [f"Z{index:02d}" for index in range(8)]
                or extra.get("blind_group_payloads_indexed") != []
                or extra.get("v41_locked_mode") is not True
                or extra.get("initial_module_sha256")
                != config["initial_module_sha256"]
                or extra.get("train_groups") != train_ids
                or extra.get("validation_groups") != eval_ids
                or extra.get("source_manifest_sha256")
                != dataset_summary["prepared_manifest_sha256"]
                or extra.get("source_latents_sha256")
                != dataset_summary["cached_latents_sha256"]
                or extra.get("warmstart_sha256")
                != FROZEN_MODEL_INPUTS["warmstart"]["sha256"]):
            raise RuntimeError(f"checkpoint run provenance changed: {name}")
        checkpoints[name] = run["checkpoint"]
    if checkpoints["final_fit"] != final_checkpoint_record:
        raise RuntimeError("frozen final checkpoint is not the all-16-group final fit")
    code = data.get("code", {})
    required_code = {
        "workflow", "trainer", "adapter", "latent_evaluator", "rgb_evaluator"}
    if set(code) != required_code:
        raise RuntimeError("training code provenance is incomplete")
    for name, code_record in code.items():
        if code_record.get("path") != EXPECTED_TRAINING_CODE_PATHS[name]:
            raise RuntimeError(f"unexpected training code path: {name}")
        artifact(code_record, f"training_code.{name}", seen)
    return data, checkpoints


def recompute_fold_metrics(
        fold_name: str, evaluation_groups: list[str], latent_path: Path,
        rgb_path: Path, *, expected_lineage: dict | None = None) -> dict:
    latent = load_json(latent_path)
    rgb = load_json(rgb_path)
    if (latent.get("schema") != "oasis_v41_latent_fold_evidence"
            or latent.get("schema_version") != 1
            or latent.get("groups") != evaluation_groups
            or rgb.get("schema") != "oasis_v41_rgb_fold_evidence"
            or rgb.get("schema_version") != 1
            or rgb.get("evaluation_groups") != evaluation_groups):
        raise RuntimeError(f"fold evidence identity changed: {fold_name}")
    if expected_lineage is not None:
        expected_keys = {
            "source_manifest_sha256", "source_latents_sha256",
            "baseline_checkpoint_sha256", "checkpoint_sha256",
            "reference_groups", "seed", "rgb_backend_path",
            "rgb_backend_sha256",
        }
        if set(expected_lineage) != expected_keys:
            raise RuntimeError(f"expected fold lineage schema changed: {fold_name}")
        backend = rgb.get("backend")
        expected_latent_fields = {
            "schema", "schema_version", "groups", "seed",
            "source_manifest_sha256", "source_latents_sha256",
            "baseline_checkpoint_sha256", "checkpoint_sha256",
            "loss_before", "loss_after", "comparisons",
        }
        expected_rgb_fields = {
            "schema", "schema_version", "evaluation_groups", "reference_groups",
            "source_manifest_sha256", "source_latents_sha256", "checkpoint_sha256",
            "backend", "comparisons",
        }
        if (set(latent) != expected_latent_fields or set(rgb) != expected_rgb_fields
                or latent.get("source_manifest_sha256")
                != expected_lineage["source_manifest_sha256"]
                or latent.get("source_latents_sha256")
                != expected_lineage["source_latents_sha256"]
                or latent.get("baseline_checkpoint_sha256")
                != expected_lineage["baseline_checkpoint_sha256"]
                or latent.get("checkpoint_sha256")
                != expected_lineage["checkpoint_sha256"]
                or latent.get("seed") != expected_lineage["seed"]
                or rgb.get("source_manifest_sha256")
                != expected_lineage["source_manifest_sha256"]
                or rgb.get("source_latents_sha256")
                != expected_lineage["source_latents_sha256"]
                or rgb.get("checkpoint_sha256")
                != expected_lineage["checkpoint_sha256"]
                or rgb.get("reference_groups")
                != expected_lineage["reference_groups"]
                or not isinstance(backend, dict)
                or set(backend) != {
                    "path", "sha256", "report_path", "report_sha256", "returncode"}
                or backend.get("path") != expected_lineage["rgb_backend_path"]
                or backend.get("sha256") != expected_lineage["rgb_backend_sha256"]
                or backend.get("returncode") not in (0, 2)):
            raise RuntimeError(f"fold evidence lineage changed: {fold_name}")
        backend_path = artifact(
            {"path": backend["path"], "sha256": backend["sha256"]},
            f"{fold_name}.rgb_backend")
        backend_report_path = artifact({
            "path": backend["report_path"], "sha256": backend["report_sha256"],
        }, f"{fold_name}.rgb_backend_report")
        backend_report = load_json(backend_report_path)
        expected_backend_returncode = (
            0 if backend_report.get("status") == "PASS" else 2)
        if (file_sha256(backend_path) != expected_lineage["rgb_backend_sha256"]
                or backend_report.get("schema")
                != "oasis_v41_rgb_backend_report"
                or backend_report.get("schema_version") != 1
                or backend_report.get("status") != "PASS"
                or backend.get("returncode") != 0
                or backend.get("returncode") != expected_backend_returncode
                or backend_report.get("checkpoint_sha256")
                != expected_lineage["checkpoint_sha256"]
                or backend_report.get("source_manifest_sha256")
                != expected_lineage["source_manifest_sha256"]
                or backend_report.get("source_latents_sha256")
                != expected_lineage["source_latents_sha256"]
                or backend_report.get("gate_scale")
                != POLICY["execution"]["rgb_evaluation"]["gate_scale"]
                or backend_report.get("base_seed")
                != POLICY["execution"]["rgb_evaluation"]["base_seed"]
                or backend_report.get("ddim_steps")
                != POLICY["execution"]["rgb_evaluation"]["ddim_steps"]
                or backend_report.get("context_frames")
                != POLICY["execution"]["rgb_evaluation"]["context_frames"]
                or backend_report.get("window_mode")
                != POLICY["execution"]["rgb_evaluation"]["window_mode"]
                or backend_report.get("sampler")
                != POLICY["execution"]["rgb_evaluation"]["sampler"]
                or backend_report.get("screen_mode")
                is not POLICY["execution"]["rgb_evaluation"]["screen_mode"]
                or backend_report.get("mean_mae_limit")
                != POLICY["execution"]["rgb_evaluation"]["mean_mae_limit"]
                or backend_report.get("max_destroyed_mae_limit")
                != POLICY["execution"]["rgb_evaluation"][
                    "maximum_destroyed_mae_limit"]
                or backend_report.get("evaluation_groups") != sorted(evaluation_groups)
                or backend_report.get("reference_groups")
                != sorted(expected_lineage["reference_groups"])):
            raise RuntimeError(f"RGB backend evidence changed: {fold_name}")
        projected = project_rgb_backend_comparisons(
            backend_report, evaluation_groups, fold_name)
        if rgb.get("comparisons") != projected:
            raise RuntimeError(
                f"RGB wrapper comparisons differ from backend: {fold_name}")
    before = [finite(value, f"{fold_name}.loss_before", nonnegative=True)
              for value in latent.get("loss_before", [])]
    after = [finite(value, f"{fold_name}.loss_after", nonnegative=True)
             for value in latent.get("loss_after", [])]
    if len(before) != 32 or len(after) != 32 or mean(before) <= 0.0:
        raise RuntimeError(f"invalid latent loss evidence: {fold_name}")
    latent_rows = latent.get("comparisons")
    rgb_rows = rgb.get("comparisons")
    if not isinstance(latent_rows, list) or not isinstance(rgb_rows, list):
        raise RuntimeError(f"comparison evidence is missing: {fold_name}")
    expected_states = {"intact", "destroyed"}
    expected_pair_ids = {
        f"{group_id}_{view_id}"
        for group_id in evaluation_groups for view_id in EXPECTED_VIEW_IDS}
    for label, rows in (("latent", latent_rows), ("rgb", rgb_rows)):
        expected_fields = (
            LATENT_COMPARISON_FIELDS if label == "latent"
            else RGB_COMPARISON_FIELDS)
        if (len(rows) != 32 or {row.get("group_id") for row in rows} != set(evaluation_groups)
                or Counter(row.get("group_id") for row in rows)
                != Counter({group_id: 4 for group_id in evaluation_groups})
                or {row.get("state") for row in rows} != expected_states
                or any(set(row) != expected_fields for row in rows)):
            raise RuntimeError(f"{label} comparison count/partition changed: {fold_name}")
        pairs = Counter((row.get("group_id"), row.get("pair_id")) for row in rows)
        if (len(pairs) != 16 or set(pairs.values()) != {2}
                or {pair_id for _, pair_id in pairs} != expected_pair_ids
                or any(pair_id not in {
                    f"{group_id}_{view_id}" for view_id in EXPECTED_VIEW_IDS}
                       for group_id, pair_id in pairs)
                or Counter(row.get("group_id") for row in rows)
                != Counter({group_id: 4 for group_id in evaluation_groups})):
            raise RuntimeError(f"{label} pair structure changed: {fold_name}")
        for pair in pairs:
            states = {row.get("state") for row in rows
                      if (row.get("group_id"), row.get("pair_id")) == pair}
            if states != expected_states:
                raise RuntimeError(f"{label} pair states changed: {fold_name} {pair}")
    latent_identities = {
        (row.get("group_id"), row.get("pair_id"), row.get("state"))
        for row in latent_rows}
    rgb_identities = {
        (row.get("group_id"), row.get("pair_id"), row.get("state"))
        for row in rgb_rows}
    if latent_identities != rgb_identities or len(latent_identities) != 32:
        raise RuntimeError(f"latent/RGB comparison identities differ: {fold_name}")

    latent_correct = []
    baseline_distances = []
    selected_distances = []
    by_state: dict[str, list[bool]] = defaultdict(list)
    by_group: dict[str, list[bool]] = defaultdict(list)
    group_margins: dict[str, list[float]] = defaultdict(list)
    for index, row in enumerate(latent_rows):
        baseline = finite(
            row.get("baseline_distance"),
            f"{fold_name}.latent[{index}].baseline", nonnegative=True)
        correct = finite(row.get("correct_distance"), f"{fold_name}.latent[{index}].correct",
                         nonnegative=True)
        wrong = finite(row.get("wrong_distance"), f"{fold_name}.latent[{index}].wrong",
                       nonnegative=True)
        win = correct < wrong
        baseline_distances.append(baseline)
        selected_distances.append(correct)
        latent_correct.append(win)
        by_state[row["state"]].append(win)
        by_group[row["group_id"]].append(win)
        group_margins[row["group_id"]].append(wrong - correct)
    if before != baseline_distances or after != selected_distances:
        raise RuntimeError(
            f"latent loss arrays differ from identity-bearing rows: {fold_name}")
    relative_reduction = (mean(before) - mean(after)) / mean(before)
    latent_metrics = {
        "relative_final_x0_loss_reduction": relative_reduction,
        "mean_retrieval_accuracy": sum(latent_correct) / len(latent_correct),
        "state_retrieval_accuracy": {
            state: sum(values) / len(values) for state, values in sorted(by_state.items())},
        "minimum_group_retrieval_accuracy": min(
            sum(values) / len(values) for values in by_group.values()),
        "minimum_group_correct_state_margin": min(
            mean(values) for values in group_margins.values()),
    }

    individual_wins = 0
    pair_values: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    inside_effects, outside_effects = [], []
    state_maes: dict[str, list[float]] = defaultdict(list)
    zero_rgb, zero_latent = True, True
    for index, row in enumerate(rgb_rows):
        correct = finite(row.get("correct_mask_mae"), f"{fold_name}.rgb[{index}].correct",
                         nonnegative=True)
        wrong = finite(row.get("wrong_mask_mae"), f"{fold_name}.rgb[{index}].wrong",
                       nonnegative=True)
        inside = finite(row.get("inside_effect"), f"{fold_name}.rgb[{index}].inside",
                        nonnegative=True)
        outside = finite(row.get("outside_effect"), f"{fold_name}.rgb[{index}].outside",
                         nonnegative=True)
        if max(correct, wrong, inside, outside) > 255.0:
            raise RuntimeError(f"RGB evidence exceeds physical range: {fold_name}[{index}]")
        individual_wins += int(correct < wrong)
        pair_values[(row["group_id"], row["pair_id"])].append((correct, wrong))
        state_maes[row["state"]].append(correct)
        inside_effects.append(inside)
        outside_effects.append(outside)
        zero_rgb &= row.get("zero_mask_rgb_bitwise_equal") is True
        zero_latent &= row.get("zero_mask_latent_bitwise_equal") is True
    pair_advantages = [
        sum(wrong for _, wrong in values) - sum(correct for correct, _ in values)
        for values in pair_values.values()]
    rgb_metrics = {
        "correct_pair_wins": sum(value > 0.0 for value in pair_advantages),
        "individual_state_wins": individual_wins,
        "mean_correct_pair_advantage": mean(pair_advantages),
        "mean_inside_outside_effect_ratio": (
            mean(inside_effects) / max(mean(outside_effects), 1.0e-12)),
        "mean_intact_mask_mae": mean(state_maes["intact"]),
        "mean_destroyed_mask_mae": mean(state_maes["destroyed"]),
        "maximum_destroyed_mask_mae": max(state_maes["destroyed"]),
        "zero_mask_rgb_bitwise_equal": zero_rgb,
        "zero_mask_latent_bitwise_equal": zero_latent,
    }
    latent_policy, rgb_policy = POLICY["latent"], POLICY["rgb"]
    passed = (
        latent_metrics["relative_final_x0_loss_reduction"]
            >= latent_policy["relative_final_x0_loss_reduction_min"]
        and latent_metrics["mean_retrieval_accuracy"]
            >= latent_policy["mean_retrieval_accuracy_min"]
        and min(latent_metrics["state_retrieval_accuracy"].values())
            >= latent_policy["each_state_retrieval_accuracy_min"]
        and latent_metrics["minimum_group_retrieval_accuracy"]
            >= latent_policy["minimum_group_retrieval_accuracy_min"]
        and latent_metrics["minimum_group_correct_state_margin"]
            > latent_policy["minimum_group_correct_state_margin_exclusive_min"]
        and rgb_metrics["correct_pair_wins"] >= rgb_policy["correct_pair_wins_min"]
        and rgb_metrics["individual_state_wins"] >= rgb_policy["individual_state_wins_min"]
        and rgb_metrics["mean_correct_pair_advantage"]
            > rgb_policy["mean_correct_pair_advantage_exclusive_min"]
        and rgb_metrics["mean_inside_outside_effect_ratio"]
            > rgb_policy["mean_inside_outside_effect_ratio_exclusive_min"]
        and rgb_metrics["mean_intact_mask_mae"] <= rgb_policy["mean_intact_mask_mae_max"]
        and rgb_metrics["mean_destroyed_mask_mae"]
            <= rgb_policy["mean_destroyed_mask_mae_max"]
        and rgb_metrics["maximum_destroyed_mask_mae"]
            <= rgb_policy["maximum_destroyed_mask_mae_max"]
        and rgb_metrics["zero_mask_rgb_bitwise_equal"]
            is rgb_policy["zero_mask_rgb_bitwise_equal"]
        and rgb_metrics["zero_mask_latent_bitwise_equal"]
            is rgb_policy["zero_mask_latent_bitwise_equal"])
    return {"pass": passed, "latent": latent_metrics, "rgb": rgb_metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--training-collection-lock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = load_json(args.plan.resolve(strict=True))
    collection_path = args.training_collection_lock.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    collection = load_json(collection_path)
    manifest = load_json(manifest_path)
    frozen_input_report = verify_frozen_model_inputs()
    if (plan.get("protocol", {}).get("training_selection_policy") != POLICY
            or plan.get("protocol", {}).get("frozen_model_inputs_root_sha256")
            != FROZEN_MODEL_INPUTS_ROOT_SHA256
            or plan.get("frozen_model_inputs") != FROZEN_MODEL_INPUTS
            or plan.get("frozen_model_inputs_root_sha256")
            != FROZEN_MODEL_INPUTS_ROOT_SHA256
            or collection.get("frozen_model_inputs") != FROZEN_MODEL_INPUTS
            or collection.get("frozen_model_inputs_root_sha256")
            != FROZEN_MODEL_INPUTS_ROOT_SHA256
            or frozen_input_report.get("frozen_model_inputs")
            != FROZEN_MODEL_INPUTS):
        raise RuntimeError("plan training-selection policy changed")
    train = [row for row in plan["groups"] if row.get("role") == "supplement_train"]
    blind = [row for row in plan["groups"] if row.get("role") == "sealed_blind"]
    folds = {
        fold: sorted(row["group_id"] for row in train if row["fold"] == fold)
        for fold in ("A", "B")}
    blind_ids = sorted(row["group_id"] for row in blind)
    expected_collection_record = {
        "path": str(collection_path.relative_to(ROOT)),
        "sha256": file_sha256(collection_path),
        "locked_root_sha256": collection["locked_root_sha256"],
    }
    if (collection.get("training_group_ids") != folds["A"] + folds["B"]
            or manifest.get("schema") != "oasis_v41_frozen_model_manifest"
            or manifest.get("schema_version") != 1
            or manifest.get("training_collection_lock") != expected_collection_record):
        raise RuntimeError("frozen manifest collection identity changed")
    main_seen: set[Path] = {manifest_path, collection_path}
    dataset_path = artifact(
        manifest.get("dataset_source_manifest"), "dataset_source_manifest", main_seen)
    provenance_path = artifact(
        manifest.get("training_provenance"), "training_provenance", main_seen)
    selection_path = artifact(
        manifest.get("selection_report"), "selection_report", main_seen)
    final_checkpoint = artifact(
        manifest.get("final_checkpoint"), "final_checkpoint", main_seen)
    dataset_summary = validate_dataset_manifest(
        dataset_path, manifest["dataset_source_manifest"], expected_collection_record,
        collection, folds, blind_ids, main_seen)
    provenance, checkpoints = validate_training_provenance(
        provenance_path, manifest["training_provenance"],
        manifest["dataset_source_manifest"], dataset_summary,
        folds, manifest["final_checkpoint"],
        main_seen)
    if dataset_summary["vae_model_input"] != provenance["model_inputs"]["vae"]:
        raise RuntimeError("cached latents are not bound to the frozen VAE")
    selection = load_json(selection_path)
    if (selection.get("schema") != "oasis_v41_selection_report"
            or selection.get("schema_version") != 1
            or selection.get("dataset_source_manifest")
            != manifest["dataset_source_manifest"]
            or selection.get("training_provenance") != manifest["training_provenance"]
            or selection.get("thresholds") != POLICY
            or selection.get("final_checkpoint") != manifest["final_checkpoint"]):
        raise RuntimeError("selection report identity or thresholds changed")
    fold_evidence = selection.get("fold_evidence", {})
    if set(fold_evidence) != {"A_to_B", "B_to_A"}:
        raise RuntimeError("selection fold evidence is incomplete")
    expected_directions = {
        "A_to_B": (folds["A"], folds["B"]),
        "B_to_A": (folds["B"], folds["A"]),
    }
    fold_metrics = {}
    evidence_seen: set[Path] = set(main_seen)
    for name, (train_ids, evaluation_ids) in expected_directions.items():
        evidence = fold_evidence[name]
        if (evidence.get("train_groups") != train_ids
                or evidence.get("evaluation_groups") != evaluation_ids
                or evidence.get("checkpoint") != checkpoints[name]):
            raise RuntimeError(f"selection fold identity changed: {name}")
        latent_path = artifact(
            evidence.get("latent_evidence"), f"{name}.latent_evidence", evidence_seen)
        rgb_path = artifact(
            evidence.get("rgb_evidence"), f"{name}.rgb_evidence", evidence_seen)
        fold_metrics[name] = recompute_fold_metrics(
            name, evaluation_ids, latent_path, rgb_path,
            expected_lineage={
                "source_manifest_sha256": dataset_summary[
                    "prepared_manifest_sha256"],
                "source_latents_sha256": dataset_summary[
                    "cached_latents_sha256"],
                "baseline_checkpoint_sha256": provenance[
                    "model_inputs"]["warmstart"]["sha256"],
                "checkpoint_sha256": checkpoints[name]["sha256"],
                "reference_groups": train_ids,
                "seed": provenance["configuration"]["seed"],
                "rgb_backend_path": "eval_token_mixing_v4_2_formal_rgb.py",
                "rgb_backend_sha256": file_sha256(
                    ROOT / "eval_token_mixing_v4_2_formal_rgb.py"),
            })
    if not all(value["pass"] for value in fold_metrics.values()):
        raise RuntimeError("at least one independently recomputed fold did not PASS")
    if checkpoint_parameter_count(
            final_checkpoint,
            expected_blind_groups=[f"Z{index:02d}" for index in range(8)]) != provenance["configuration"][
            "adapter_parameters"]:
        raise RuntimeError("final checkpoint parameter count changed")
    provenance_material = {
        "collection_lock_sha256": file_sha256(collection_path),
        "dataset": dataset_summary,
        "training_provenance_sha256": file_sha256(provenance_path),
        "selection_report_sha256": file_sha256(selection_path),
        "final_checkpoint_sha256": file_sha256(final_checkpoint),
        "fold_metrics": fold_metrics,
    }
    report = {
        "status": "PASS",
        "verification_scope": (
            "hash/schema/partition/checkpoint validation and metric recomputation from "
            "hashed per-comparison evidence; protocol-sealed, not cryptographically sealed"),
        "fold_metrics": fold_metrics,
        "runtime": {
            "python": platform.python_version(),
            "torch": __import__("torch").__version__,
        },
        "provenance_root_sha256": canonical_sha256(provenance_material),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
