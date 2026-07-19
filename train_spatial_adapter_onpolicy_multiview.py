"""Memory-bounded final-step DDIM refinement on paired two-view data.

The cache, train/validation split, and external holdout contract are supplied
explicitly.  This keeps the original g00-g11 experiment reproducible while
allowing the balanced v3 train pool to be screened without indexing its locked
formal holdout.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from einops import rearrange

from oasis_engine import SCALING, OasisEngine
from overfit_spatial_adapter_transition_pair import (
    region_losses,
    safe_grad_norm_and_clip,
)
from spatial_state_adapter import (
    MaskAwareTokenMixingInvariantSpatialStateAdapter,
    TokenMixingInvariantSpatialStateAdapter,
    TokenAwareSpatialStateAdapter,
    save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
    save_token_mixing_invariant_spatial_adapter_checkpoint,
    save_token_aware_invariant_spatial_adapter_checkpoint,
    warmstart_token_mixing_invariant_from_v3_checkpoint,
)
from train_spatial_adapter_onpolicy_ddim import (
    load_rgb_mask,
    load_rgb_tensor,
    predicted_x0,
    rollout_snapshots,
    select_rollout_snapshot,
    select_rollout_snapshots_by_timestep,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_SOURCE",
    "outputs/spatial_state_adapter_multiview_v1")
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_OUTPUT",
    "outputs/token_aware_invariant_v3_multiview_finalstep")
CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_INPUT",
    "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt")
FINAL_FIT_MODE = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_FINAL_FIT_MODE", "0") == "1"
V41_LOCKED_MODE = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_V41_LOCKED", "0") == "1"
V41_DATASET_ROOT = ROOT / "outputs/minecraft_collection_v4_1/training/dataset"
V41_WARMSTART = ROOT / "outputs/v41_frozen_inputs/warmstart_v4_k5_seed20260716.pt"
V41_WARMSTART_SHA256 = (
    "eb869223e04b341a618ef2c73827aa7a2f6f8fb9676a857b83169318e86a7ca8")
V41_INITIAL_MODULE_SHA256 = (
    "59af9246fc067a03e20fd42fb7a6c805ae1d0fc9b58a8ac047dd7cebebbf022a")


def discover_cache_groups(source: Path) -> tuple[str, ...]:
    manifest = source / "multiview_manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing multiview manifest: {manifest}")
    groups = tuple(dict.fromkeys(
        json.loads(line)["group_id"]
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line))
    if not groups:
        raise ValueError(f"empty multiview manifest: {manifest}")
    return groups


CACHE_GROUPS = discover_cache_groups(SOURCE)
_classic_cache = tuple(f"g{index:02d}" for index in range(12))
if set(_classic_cache) <= set(CACHE_GROUPS):
    DEFAULT_TRAIN_GROUPS = tuple(f"g{index:02d}" for index in range(8))
    DEFAULT_VALIDATION_GROUPS = tuple(f"g{index:02d}" for index in range(8, 12))
    DEFAULT_EXTERNAL_HOLDOUT_GROUPS = tuple(
        f"g{index:02d}" for index in range(12, 16))
else:
    split_at = max(1, len(CACHE_GROUPS) * 2 // 3)
    DEFAULT_TRAIN_GROUPS = CACHE_GROUPS[:split_at]
    DEFAULT_VALIDATION_GROUPS = CACHE_GROUPS[split_at:]
    DEFAULT_EXTERNAL_HOLDOUT_GROUPS = ()


def parse_groups(
        name: str, default: tuple[str, ...], *, allow_empty: bool = False,
) -> tuple[str, ...]:
    raw = os.environ.get(name)
    groups = default if raw is None else tuple(
        item.strip() for item in raw.split(",") if item.strip())
    if ((not groups and not allow_empty) or len(groups) != len(set(groups))):
        raise ValueError(f"{name} must contain unique nonempty groups")
    unknown = set(groups) - set(CACHE_GROUPS)
    if unknown:
        raise ValueError(f"{name} contains uncached groups: {sorted(unknown)}")
    return groups


def parse_external_holdout_groups() -> tuple[str, ...]:
    raw = os.environ.get("SPATIAL_ADAPTER_MULTIVIEW_EXTERNAL_HOLDOUT_GROUPS")
    groups = DEFAULT_EXTERNAL_HOLDOUT_GROUPS if raw is None else tuple(
        item.strip() for item in raw.split(",") if item.strip())
    if len(groups) != len(set(groups)):
        raise ValueError("external holdout groups must be unique")
    overlap = set(groups) & set(CACHE_GROUPS)
    if overlap:
        raise ValueError(
            f"external holdout groups are present in cache: {sorted(overlap)}")
    return groups


def validate_final_fit_partition(
        cache_groups: tuple[str, ...], train_groups: tuple[str, ...],
        validation_groups: tuple[str, ...], enabled: bool,
) -> None:
    if not enabled:
        return
    expected = {f"N{index:02d}" for index in range(16)}
    if (set(cache_groups) != expected or set(train_groups) != expected
            or validation_groups):
        raise ValueError(
            "final-fit mode requires the complete N00--N15 cache as training "
            "and an explicitly empty validation partition")


TRAIN_GROUPS = parse_groups(
    "SPATIAL_ADAPTER_MULTIVIEW_TRAIN_GROUPS",
    DEFAULT_TRAIN_GROUPS)
VALIDATION_GROUPS = parse_groups(
    "SPATIAL_ADAPTER_MULTIVIEW_VALIDATION_GROUPS",
    DEFAULT_VALIDATION_GROUPS, allow_empty=FINAL_FIT_MODE)
if set(TRAIN_GROUPS) & set(VALIDATION_GROUPS):
    raise ValueError("multiview train and validation groups must be disjoint")
validate_final_fit_partition(
    CACHE_GROUPS, TRAIN_GROUPS, VALIDATION_GROUPS, FINAL_FIT_MODE)
EXTERNAL_HOLDOUT_GROUPS = parse_external_holdout_groups()
ALL_GROUPS = CACHE_GROUPS + EXTERNAL_HOLDOUT_GROUPS
UNTOUCHED_GROUPS = tuple(
    group for group in ALL_GROUPS
    if group not in set(TRAIN_GROUPS + VALIDATION_GROUPS))
# Compatibility name used by the original static contract.  Only groups absent
# from the cache can be called blind to this training process.
BLIND_GROUPS = EXTERNAL_HOLDOUT_GROUPS
INNER_SPLIT = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_INNER_SPLIT", "0") == "1"
PAIR_ACCUMULATION = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_PAIR_ACCUMULATION", "0") == "1"
GRADIENT_DIAGNOSTICS = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_GRADIENT_DIAGNOSTICS", "0") == "1"
FREEZE_TOKEN_NORM_AFFINE = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_FREEZE_TOKEN_NORM_AFFINE", "0") == "1"
WARMSTART_V3 = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_WARMSTART_V3", "0") == "1"
MASK_AWARE_VISIBLE_CONTEXT = os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_MASK_AWARE_VISIBLE_CONTEXT", "0") == "1"
MIXER_KERNEL_SIZE = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_MIXER_KERNEL_SIZE", "3"))
STEPS = int(os.environ.get("SPATIAL_ADAPTER_MULTIVIEW_STEPS", "128"))
VALIDATE_EVERY = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_VALIDATE_EVERY", "64"))
LEARNING_RATE = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_LR", "0.00005"))
INITIAL_GATE = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_INITIAL_GATE", "0.2"))
OUTSIDE_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_OUTSIDE_LOSS_WEIGHT", "0.05"))
PIXEL_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_PIXEL_LOSS_WEIGHT", "1.0"))
MIN_LOSS_REDUCTION = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_MIN_LOSS_REDUCTION", "0.05"))
DESTROYED_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_LOSS_WEIGHT", "1.0"))
INTACT_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_INTACT_LOSS_WEIGHT", "1.0"))
DESTROYED_PIXEL_MAX_MULTIPLIER = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_MAX_MULTIPLIER", "1.0"))
DESTROYED_PIXEL_AREA_START = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_AREA_START", "0.050"))
DESTROYED_PIXEL_AREA_FULL = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_DESTROYED_PIXEL_AREA_FULL", "0.085"))
SNAPSHOT_POLICY = "final"
SUPERVISION_TIMESTEPS = tuple(int(value.strip()) for value in os.environ.get(
    "SPATIAL_ADAPTER_MULTIVIEW_SUPERVISION_TIMESTEPS", "99").split(",")
    if value.strip())
SEED = 20260716


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def record_state_class(record: dict) -> str:
    """Read V4.1 ``state`` while preserving audited historical manifests."""
    modern = record.get("state")
    historical = record.get("target_state_class")
    if (modern is not None and historical is not None and modern != historical):
        raise ValueError("manifest state and target_state_class disagree")
    value = modern if modern is not None else historical
    if value not in {"intact", "destroyed"}:
        raise ValueError(f"invalid paired state class: {value!r}")
    return value


def validate_v41_locked_configuration() -> None:
    if not V41_LOCKED_MODE:
        return
    expected_groups = {f"N{index:02d}" for index in range(16)}
    expected_blind = {f"Z{index:02d}" for index in range(8)}
    fold_mode = not FINAL_FIT_MODE
    valid_partition = (
        set(CACHE_GROUPS) == expected_groups
        and set(TRAIN_GROUPS) | set(VALIDATION_GROUPS) == expected_groups
        and not (set(TRAIN_GROUPS) & set(VALIDATION_GROUPS))
        and ((len(TRAIN_GROUPS) == 8 and len(VALIDATION_GROUPS) == 8)
             if fold_mode else
             (len(TRAIN_GROUPS) == 16 and len(VALIDATION_GROUPS) == 0)))
    if (SOURCE.resolve() != V41_DATASET_ROOT.resolve()
            or CHECKPOINT.resolve() != V41_WARMSTART.resolve()
            or not V41_WARMSTART.is_file() or V41_WARMSTART.is_symlink()
            or sha256(V41_WARMSTART) != V41_WARMSTART_SHA256
            or not valid_partition
            or set(EXTERNAL_HOLDOUT_GROUPS) != expected_blind
            or WARMSTART_V3 or MASK_AWARE_VISIBLE_CONTEXT or not PAIR_ACCUMULATION
            or not FREEZE_TOKEN_NORM_AFFINE or GRADIENT_DIAGNOSTICS
            or MIXER_KERNEL_SIZE != 5
            or STEPS != (128 if fold_mode else 256)
            or VALIDATE_EVERY != STEPS
            or INNER_SPLIT is not fold_mode
            or LEARNING_RATE != 0.00005
            or INITIAL_GATE != 0.2
            or OUTSIDE_LOSS_WEIGHT != 0.05
            or PIXEL_LOSS_WEIGHT != 1.0
            or MIN_LOSS_REDUCTION != 0.02
            or DESTROYED_LOSS_WEIGHT != 1.0
            or INTACT_LOSS_WEIGHT != 1.0
            or DESTROYED_PIXEL_MAX_MULTIPLIER != 1.0
            or DESTROYED_PIXEL_AREA_START != 0.05
            or DESTROYED_PIXEL_AREA_FULL != 0.085
            or SUPERVISION_TIMESTEPS != (299, 99)
            or SEED != 20260716):
        raise RuntimeError("V4.1 locked training configuration changed")


def cpu_state_dict(module: torch.nn.Module) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def destroyed_pixel_loss_multiplier(mask_mean: float, item: int,
                                    maximum: float, area_start: float,
                                    area_full: float) -> float:
    """Continuously emphasize RGB filling only for large destroyed masks."""
    if item != 0 or maximum == 1.0:
        return 1.0
    progress = min(1.0, max(0.0, (mask_mean - area_start) / (
        area_full - area_start)))
    return 1.0 + (maximum - 1.0) * progress


def top_parameter_gradient_stats(module: torch.nn.Module,
                                 limit: int = 8) -> list[dict]:
    """Attribute pre-clip gradient magnitude without mutating gradients."""
    rows = []
    for name, parameter in module.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().cpu().double()
        rows.append({
            "name": name,
            "l2_norm": float(grad.square().sum().sqrt()),
            "max_abs": float(grad.abs().max()),
            "elements": grad.numel(),
        })
    rows.sort(key=lambda row: row["l2_norm"], reverse=True)
    return rows[:limit]


def build_pairs(records: list[dict], selected_groups: tuple[str, ...] | None = None
                ) -> tuple[dict, dict]:
    selected_groups = selected_groups or TRAIN_GROUPS + VALIDATION_GROUPS
    selected = set(selected_groups)
    pairs: dict[str, dict[str, int]] = {}
    by_group: dict[str, list[str]] = {}
    for index, record in enumerate(records):
        group_id = record["group_id"]
        if group_id not in selected:
            continue
        pair_id = record["pair_id"]
        state_class = record_state_class(record)
        if state_class in pairs.setdefault(pair_id, {}):
            raise ValueError(f"duplicate state in pair: {pair_id}: {state_class}")
        pairs[pair_id][state_class] = index
        by_group.setdefault(group_id, [])
        if pair_id not in by_group[group_id]:
            by_group[group_id].append(pair_id)
    if set(by_group) != selected:
        raise ValueError(f"unexpected multiview groups: {sorted(by_group)}")
    for group_id, pair_ids in by_group.items():
        if len(pair_ids) != 2:
            raise ValueError(f"expected two views for {group_id}: {pair_ids}")
        pair_ids.sort()
    for pair_id, states in pairs.items():
        if set(states) != {"destroyed", "intact"}:
            raise ValueError(f"incomplete state pair: {pair_id}: {states}")
    return pairs, by_group


def pair_payload(cache: dict, records: list[dict], pairs: dict,
                 pair_id: str, device: torch.device) -> dict:
    state_indices = pairs[pair_id]
    pair = [state_indices["destroyed"], state_indices["intact"]]
    intact_index = state_indices["intact"]
    if any(float(value) != 0.0
           for value in cache["actions"][intact_index].tolist()):
        raise ValueError(f"stable paired action is not zero: {pair_id}")
    return {
        "pair_id": pair_id,
        "pair": pair,
        "prompt": records[intact_index]["rgb_path"],
        "targets": cache["latents"][pair][:, None].to(device),
        "states": cache["states"][pair][:, None].to(device),
        "patch_masks": cache["patch_masks"][pair][:, None].to(device),
        "latent_masks": cache["latent_masks"][pair][:, None].to(device),
    }


@torch.inference_mode()
def evaluate_groups(engine: OasisEngine, cache: dict, records: list[dict],
                    pairs: dict, by_group: dict,
                    group_ids: tuple[str, ...], seed: int) -> dict:
    reports = []
    for group_offset, group_id in enumerate(group_ids):
        correct_losses, swapped_losses = [], []
        correct_losses_by_state = [[], []]
        state_hits = [0, 0]
        view_reports = []
        for view_offset, pair_id in enumerate(by_group[group_id]):
            payload = pair_payload(cache, records, pairs, pair_id, engine.device)
            engine.reset(payload["prompt"])
            view_correct, view_swapped = [], []
            for item in range(2):
                rollout_seed = seed + 1000 * group_offset + 10 * view_offset + item
                _, correct = rollout_snapshots(
                    engine, payload["states"][item:item + 1],
                    payload["patch_masks"][item:item + 1], rollout_seed)
                _, swapped = rollout_snapshots(
                    engine, payload["states"][1 - item:2 - item],
                    payload["patch_masks"][item:item + 1], rollout_seed)
                target = payload["targets"][item:item + 1]
                mask = payload["latent_masks"][item:item + 1]
                correct_loss = float(region_losses(
                    (correct - target).square(), mask)[0].cpu())
                swapped_loss = float(region_losses(
                    (swapped - target).square(), mask)[0].cpu())
                correct_losses.append(correct_loss)
                swapped_losses.append(swapped_loss)
                correct_losses_by_state[item].append(correct_loss)
                view_correct.append(correct_loss)
                view_swapped.append(swapped_loss)
                state_hits[item] += int(correct_loss < swapped_loss)
            view_reports.append({
                "pair_id": pair_id,
                "final_x0_correct_mask_mse": sum(view_correct) / 2.0,
                "final_x0_swapped_mask_mse": sum(view_swapped) / 2.0,
                "correct_state_retrieval_accuracy": sum(
                    int(a < b) for a, b in zip(view_correct, view_swapped)) / 2.0,
            })
        comparisons_per_state = len(by_group[group_id])
        reports.append({
            "group_id": group_id,
            "final_x0_correct_mask_mse": sum(correct_losses) / len(correct_losses),
            "final_x0_swapped_mask_mse": sum(swapped_losses) / len(swapped_losses),
            "correct_state_margin": (
                sum(swapped_losses) - sum(correct_losses)) / len(correct_losses),
            "correct_state_retrieval_accuracy": sum(state_hits) / (2 * comparisons_per_state),
            "destroyed_state_retrieval_accuracy": state_hits[0] / comparisons_per_state,
            "intact_state_retrieval_accuracy": state_hits[1] / comparisons_per_state,
            "destroyed_state_correct_mask_mse": (
                sum(correct_losses_by_state[0]) / len(correct_losses_by_state[0])),
            "intact_state_correct_mask_mse": (
                sum(correct_losses_by_state[1]) / len(correct_losses_by_state[1])),
            "views": view_reports,
        })
    mean = lambda key: sum(item[key] for item in reports) / len(reports)
    aggregate = {
        key: mean(key) for key in (
            "final_x0_correct_mask_mse",
            "final_x0_swapped_mask_mse",
            "correct_state_margin",
            "correct_state_retrieval_accuracy",
            "destroyed_state_retrieval_accuracy",
            "intact_state_retrieval_accuracy",
            "destroyed_state_correct_mask_mse",
            "intact_state_correct_mask_mse",
        )
    }
    aggregate["minimum_group_retrieval_accuracy"] = min(
        item["correct_state_retrieval_accuracy"] for item in reports)
    aggregate["minimum_group_correct_state_margin"] = min(
        item["correct_state_margin"] for item in reports)
    aggregate["views"] = sum(len(item["views"]) for item in reports)
    return {"aggregate": aggregate, "groups": reports}


def eligibility(metrics: dict, initial: dict) -> tuple[bool, dict]:
    aggregate = metrics["aggregate"]
    baseline = initial["aggregate"]["final_x0_correct_mask_mse"]
    reduction = (baseline - aggregate["final_x0_correct_mask_mse"]) / max(
        baseline, 1e-12)
    checks = {
        "relative_final_x0_loss_reduction_at_least_threshold": (
            reduction >= MIN_LOSS_REDUCTION),
        "mean_retrieval_at_least_75pct": (
            aggregate["correct_state_retrieval_accuracy"] >= 0.75),
        "each_state_retrieval_at_least_75pct": min(
            aggregate["destroyed_state_retrieval_accuracy"],
            aggregate["intact_state_retrieval_accuracy"]) >= 0.75,
        "minimum_group_retrieval_at_least_50pct": (
            aggregate["minimum_group_retrieval_accuracy"] >= 0.50),
        "every_group_positive_margin": (
            aggregate["minimum_group_correct_state_margin"] > 0),
    }
    return all(checks.values()), {
        "relative_final_x0_loss_reduction": reduction,
        "checks": checks,
    }


def main() -> None:
    validate_v41_locked_configuration()
    if (MIXER_KERNEL_SIZE not in {3, 5}
            or STEPS <= 0 or STEPS > 4096 or STEPS % 2 != 0
            or VALIDATE_EVERY <= 0 or VALIDATE_EVERY > STEPS
            or VALIDATE_EVERY % 2 != 0
            or STEPS % VALIDATE_EVERY != 0
            or LEARNING_RATE <= 0 or not 0 <= OUTSIDE_LOSS_WEIGHT <= 1
            or PIXEL_LOSS_WEIGHT < 0 or not math.isfinite(INITIAL_GATE)
            or not 0 <= MIN_LOSS_REDUCTION <= 1
            or not math.isfinite(DESTROYED_LOSS_WEIGHT)
            or not math.isfinite(INTACT_LOSS_WEIGHT)
            or not 0 < DESTROYED_LOSS_WEIGHT <= 10
            or not 0 < INTACT_LOSS_WEIGHT <= 10
            or not 1 <= DESTROYED_PIXEL_MAX_MULTIPLIER <= 10
            or not 0 <= DESTROYED_PIXEL_AREA_START < DESTROYED_PIXEL_AREA_FULL <= 1
            or not SUPERVISION_TIMESTEPS
            or len(SUPERVISION_TIMESTEPS) != len(set(SUPERVISION_TIMESTEPS))
            or any(timestep < 0 or timestep > 999
                   for timestep in SUPERVISION_TIMESTEPS)):
        raise ValueError("invalid or non-preregistered multiview configuration")
    if not torch.backends.mps.is_available():
        raise RuntimeError("multiview refinement requires MPS")
    if (V41_LOCKED_MODE and OUTPUT.exists()
            and (not OUTPUT.is_dir() or any(OUTPUT.iterdir()))):
        raise RuntimeError("V4.1 trainer output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(
        SOURCE / "multiview_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    pairs, by_group = build_pairs(records, TRAIN_GROUPS + VALIDATION_GROUPS)
    train_pair_ids = [
        pair_id for group_id in TRAIN_GROUPS for pair_id in by_group[group_id]]

    torch.manual_seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    available_timesteps = tuple(
        int(engine.noise_range[index].item())
        for index in reversed(range(1, engine.ddim_steps + 1)))
    if any(timestep not in available_timesteps
           for timestep in SUPERVISION_TIMESTEPS):
        raise ValueError(
            f"supervision timesteps {SUPERVISION_TIMESTEPS} are not in "
            f"DDIM10 schedule {available_timesteps}")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    if WARMSTART_V3:
        warm_payload = torch.load(
            CHECKPOINT, map_location="cpu", weights_only=True)
        if warm_payload.get("format") != (
                "oasis_token_aware_invariant_spatial_state_adapter_v3"):
            raise ValueError("WARMSTART_V3 requires an invariant v3 checkpoint")
        adapter = engine.install_spatial_state_adapter(
            None,
            state_dim=int(warm_payload["state_dim"]),
            bottleneck=int(warm_payload["state_bottleneck"]),
            architecture=(
                "mask_aware_token_mixing_invariant_v5"
                if MASK_AWARE_VISIBLE_CONTEXT
                else "token_mixing_invariant_v4"),
            token_bottleneck=int(warm_payload["token_bottleneck"]),
            mixer_kernel_size=MIXER_KERNEL_SIZE)
        warmstart_token_mixing_invariant_from_v3_checkpoint(
            CHECKPOINT, adapter)
        initialization_policy = (
            "bitwise-equivalent v3-to-v5 zero-residual warm-start"
            if MASK_AWARE_VISIBLE_CONTEXT else
            "bitwise-equivalent v3-to-v4 zero-residual warm-start")
    else:
        adapter = engine.install_spatial_state_adapter(CHECKPOINT)
        initialization_policy = "direct checkpoint restore"
    if not isinstance(adapter, TokenAwareSpatialStateAdapter):
        raise TypeError("multiview refinement requires token-aware Adapter")
    if FREEZE_TOKEN_NORM_AFFINE:
        adapter.token_norm.requires_grad_(False)
    with torch.no_grad():
        checkpoint_gate = float(adapter.gate.cpu())
        adapter.gate.fill_(INITIAL_GATE)
    initial_module_sha256 = module_sha256(adapter)
    if V41_LOCKED_MODE and initial_module_sha256 != V41_INITIAL_MODULE_SHA256:
        raise RuntimeError("V4.1 direct-restored initial module changed")
    adapter.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in adapter.parameters()
         if parameter.requires_grad),
        lr=LEARNING_RATE, weight_decay=0.0)
    sampler = random.Random(SEED)
    initial_validation = None if FINAL_FIT_MODE else evaluate_groups(
        engine, cache, records, pairs, by_group,
        VALIDATION_GROUPS, SEED + 10_000)
    validations, curve = [], []
    started = time.perf_counter()
    global_step = 0
    optimizer_steps = 0
    cycle = 0

    def replay_item(payload: dict, rgb_targets: list[torch.Tensor],
                    rgb_mask: torch.Tensor, item: int, pair_offset: int,
                    backward_scale: float) -> list[dict]:
        nonlocal global_step
        global_step += 1
        trajectory_seed = SEED + global_step * 997 + pair_offset * 31 + cycle
        snapshots, _ = rollout_snapshots(
            engine, payload["states"][item:item + 1],
            payload["patch_masks"][item:item + 1], trajectory_seed)
        selected = select_rollout_snapshots_by_timestep(
            snapshots, SUPERVISION_TIMESTEPS)
        rows = []
        timestep_scale = backward_scale / len(selected)
        mask_mean = float(rgb_mask.mean().detach().cpu())
        pixel_multiplier = destroyed_pixel_loss_multiplier(
            mask_mean, item, DESTROYED_PIXEL_MAX_MULTIPLIER,
            DESTROYED_PIXEL_AREA_START, DESTROYED_PIXEL_AREA_FULL)
        for snapshot in selected:
            x_t = snapshot["x_t"]
            timestep = int(snapshot["timestep"])
            action = torch.zeros(1, 1, 25, device=engine.device)
            position = engine.pos_base + engine.latents.shape[1]
            velocity = engine._forward_one(
                x_t, timestep, action, position,
                spatial_state=payload["states"][item:item + 1],
                spatial_mask=payload["patch_masks"][item:item + 1])
            clean = predicted_x0(
                x_t, velocity, engine.alphas_cumprod, timestep)
            error = (clean - payload["targets"][item:item + 1]).square()
            inside_loss = region_losses(
                error, payload["latent_masks"][item:item + 1]).mean()
            outside_loss = region_losses(
                error, 1.0 - payload["latent_masks"][item:item + 1]).mean()
            decoded = (
                engine.vae.decode(rearrange(
                    clean, "b t c h w -> (b t) (h w) c") / SCALING)
                + 1.0) / 2.0
            pixel_error = (decoded - rgb_targets[item]).abs()
            pixel_loss = (pixel_error * rgb_mask).sum() / (
                rgb_mask.sum() * decoded.shape[1])
            loss = (
                inside_loss + OUTSIDE_LOSS_WEIGHT * outside_loss
                + PIXEL_LOSS_WEIGHT * pixel_multiplier * pixel_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite loss at step {global_step}, t={timestep}")
            (loss * timestep_scale).backward()
            rows.append({
                "item": item,
                "timestep": timestep,
                "loss": float(loss.detach().cpu()),
                "inside": float(inside_loss.detach().cpu()),
                "outside": float(outside_loss.detach().cpu()),
                "pixel": float(pixel_loss.detach().cpu()),
                "pixel_multiplier": pixel_multiplier,
                "mask_mean": mask_mean,
            })
        return rows

    def validate_if_due(payload: dict) -> None:
        if FINAL_FIT_MODE:
            return
        if global_step % VALIDATE_EVERY != 0 and global_step != STEPS:
            return
        metrics = evaluate_groups(
            engine, cache, records, pairs, by_group,
            VALIDATION_GROUPS, SEED + 10_000)
        is_eligible, details = eligibility(metrics, initial_validation)
        validation = {
            "step": global_step,
            "eligible": is_eligible,
            **details,
            **metrics,
        }
        validations.append(validation)
        print(json.dumps({"validation": validation}), flush=True)
        if global_step < STEPS:
            engine.reset(payload["prompt"])

    while global_step < STEPS:
        cycle += 1
        epoch_pairs = list(train_pair_ids)
        sampler.shuffle(epoch_pairs)
        for pair_offset, pair_id in enumerate(epoch_pairs):
            if global_step >= STEPS:
                break
            payload = pair_payload(cache, records, pairs, pair_id, engine.device)
            engine.reset(payload["prompt"])
            rgb_targets = [
                load_rgb_tensor(ROOT / records[index]["rgb_path"], engine.device)
                for index in payload["pair"]
            ]
            rgb_mask = load_rgb_mask(
                ROOT / records[payload["pair"][0]]["mask_path"], engine.device)
            state_order = [0, 1]
            sampler.shuffle(state_order)
            if PAIR_ACCUMULATION:
                optimizer.zero_grad(set_to_none=True)
                rows = []
                state_weights = {
                    0: DESTROYED_LOSS_WEIGHT,
                    1: INTACT_LOSS_WEIGHT,
                }
                weight_sum = sum(state_weights[item] for item in state_order)
                for item in state_order:
                    rows.extend(replay_item(
                        payload, rgb_targets, rgb_mask, item, pair_offset,
                        state_weights[item] / weight_sum))
                if GRADIENT_DIAGNOSTICS:
                    print(json.dumps({
                        "gradient_attribution": {
                            "step": global_step,
                            "pair_id": pair_id,
                            "top_parameters": top_parameter_gradient_stats(
                                adapter),
                        }
                    }), flush=True)
                gradient_norm, gradient_max, gradient_scale = (
                    safe_grad_norm_and_clip(adapter))
                if any(parameter.grad is not None
                       for parameter in engine.model.parameters()):
                    raise RuntimeError("frozen OASIS received gradients")
                if any(parameter.grad is not None
                       for parameter in engine.vae.parameters()):
                    raise RuntimeError("frozen VAE received gradients")
                optimizer.step()
                optimizer_steps += 1
                if global_step == 2 or global_step % 16 == 0:
                    log_row = {
                        "step": global_step,
                        "optimizer_step": optimizer_steps,
                        "pair_id": pair_id,
                        "target": "paired",
                        "destroyed_loss_weight": DESTROYED_LOSS_WEIGHT,
                        "intact_loss_weight": INTACT_LOSS_WEIGHT,
                        "timesteps": list(SUPERVISION_TIMESTEPS),
                        "loss": sum(row["loss"] for row in rows) / len(rows),
                        "inside_x0_loss": sum(
                            row["inside"] for row in rows) / len(rows),
                        "outside_x0_loss": sum(
                            row["outside"] for row in rows) / len(rows),
                        "masked_rgb_l1_loss": sum(
                            row["pixel"] for row in rows) / len(rows),
                        "mean_destroyed_pixel_multiplier": sum(
                            row["pixel_multiplier"] for row in rows
                            if row["item"] == 0) / sum(
                                1 for row in rows if row["item"] == 0),
                        "gradient_norm_before_clip": gradient_norm,
                        "gradient_max_abs_before_clip": gradient_max,
                        "gradient_clip_scale": gradient_scale,
                        "gate": float(adapter.gate.detach().cpu()),
                    }
                    curve.append(log_row)
                    print(json.dumps(log_row), flush=True)
                validate_if_due(payload)
            else:
                for item in state_order:
                    if global_step >= STEPS:
                        break
                    optimizer.zero_grad(set_to_none=True)
                    state_weight = (
                        DESTROYED_LOSS_WEIGHT if item == 0
                        else INTACT_LOSS_WEIGHT)
                    rows = replay_item(
                        payload, rgb_targets, rgb_mask, item, pair_offset,
                        state_weight)
                    if GRADIENT_DIAGNOSTICS:
                        print(json.dumps({
                            "gradient_attribution": {
                                "step": global_step,
                                "pair_id": pair_id,
                                "top_parameters": top_parameter_gradient_stats(
                                    adapter),
                            }
                        }), flush=True)
                    gradient_norm, gradient_max, gradient_scale = (
                        safe_grad_norm_and_clip(adapter))
                    if any(parameter.grad is not None
                           for parameter in engine.model.parameters()):
                        raise RuntimeError("frozen OASIS received gradients")
                    if any(parameter.grad is not None
                           for parameter in engine.vae.parameters()):
                        raise RuntimeError("frozen VAE received gradients")
                    optimizer.step()
                    optimizer_steps += 1
                    if global_step == 1 or global_step % 16 == 0:
                        log_row = {
                            "step": global_step,
                            "optimizer_step": optimizer_steps,
                            "pair_id": pair_id,
                            "target": record_state_class(
                                records[payload["pair"][item]]),
                            "timesteps": list(SUPERVISION_TIMESTEPS),
                            "loss": sum(row["loss"] for row in rows) / len(rows),
                            "inside_x0_loss": sum(
                                row["inside"] for row in rows) / len(rows),
                            "outside_x0_loss": sum(
                                row["outside"] for row in rows) / len(rows),
                            "masked_rgb_l1_loss": sum(
                                row["pixel"] for row in rows) / len(rows),
                            "pixel_multiplier": rows[0]["pixel_multiplier"],
                            "mask_mean": rows[0]["mask_mean"],
                            "gradient_norm_before_clip": gradient_norm,
                            "gradient_max_abs_before_clip": gradient_max,
                            "gradient_clip_scale": gradient_scale,
                            "gate": float(adapter.gate.detach().cpu()),
                        }
                        curve.append(log_row)
                        print(json.dumps(log_row), flush=True)
                    validate_if_due(payload)

    # The final scheduled validation is deterministic and already used the
    # frozen terminal weights. Reuse it instead of spending another complete
    # holdout pass and risking an accidental second evaluation protocol.
    if FINAL_FIT_MODE:
        final_validation = None
        is_eligible = True
        final_eligibility = {
            "not_applicable": "all-group final fit is never used for model selection",
        }
    elif validations and validations[-1]["step"] == STEPS:
        final_validation = {
            "aggregate": validations[-1]["aggregate"],
            "groups": validations[-1]["groups"],
        }
    else:
        final_validation = evaluate_groups(
            engine, cache, records, pairs, by_group,
            VALIDATION_GROUPS, SEED + 10_000)
    if not FINAL_FIT_MODE:
        is_eligible, final_eligibility = eligibility(
            final_validation, initial_validation)
    if FINAL_FIT_MODE and (global_step != 256 or optimizer_steps != 128):
        raise RuntimeError(
            "locked final-fit budget changed: "
            f"state_replays={global_step} optimizer_steps={optimizer_steps}")
    report = {
        "schema": "oasis_v41_locked_trainer_report" if V41_LOCKED_MODE else None,
        "schema_version": 1 if V41_LOCKED_MODE else None,
        "status": "PASS" if is_eligible else "NO_GO",
        "claim_boundary": (
            f"fixed-{STEPS}-state-replay paired-two-view "
            f"{'final-DDIM-step' if SUPERVISION_TIMESTEPS == (99,) else 'multi-DDIM-step'} "
            + ("all-16-group final fit without model selection"
               if FINAL_FIT_MODE else
               f"{'train-only inner-screen' if INNER_SPLIT else 'development'} "
               f"validation on {','.join(VALIDATION_GROUPS)}; RGB acceptance "
               "remains separate")),
        "selection_policy": f"fixed preregistered {STEPS} state replays",
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "final_eligibility": final_eligibility,
        "validations": validations,
        "curve": curve,
        "elapsed_seconds": time.perf_counter() - started,
        "manifest": {
            "architecture": (
                (f"mask_aware_token_mixing_invariant_v5_k"
                 f"{adapter.mixer_kernel_size}")
                if isinstance(
                    adapter,
                    MaskAwareTokenMixingInvariantSpatialStateAdapter)
                else f"token_mixing_invariant_v4_k{adapter.mixer_kernel_size}"
                if isinstance(adapter, TokenMixingInvariantSpatialStateAdapter)
                else "token_aware_invariant_v3"),
            "input_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "input_checkpoint_sha256": sha256(CHECKPOINT),
            "source_manifest_sha256": sha256(
                SOURCE / "multiview_manifest.jsonl"),
            "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
            "checkpoint_gate": checkpoint_gate,
            "initial_gate": INITIAL_GATE,
            "initialization_policy": initialization_policy,
            "mixer_kernel_size": (
                adapter.mixer_kernel_size
                if isinstance(adapter, TokenMixingInvariantSpatialStateAdapter)
                else None),
            "mask_aware_visible_context": isinstance(
                adapter, MaskAwareTokenMixingInvariantSpatialStateAdapter),
            "context_kernel_size": (
                adapter.context_kernel_size
                if isinstance(
                    adapter,
                    MaskAwareTokenMixingInvariantSpatialStateAdapter)
                else None),
            "initial_module_sha256": initial_module_sha256,
            "train_groups": list(TRAIN_GROUPS),
            "validation_groups": list(VALIDATION_GROUPS),
            "untouched_groups": list(UNTOUCHED_GROUPS),
            "blind_groups": list(BLIND_GROUPS),
            "external_holdout_groups": list(EXTERNAL_HOLDOUT_GROUPS),
            "unused_cached_groups": sorted(
                set(CACHE_GROUPS) - set(TRAIN_GROUPS + VALIDATION_GROUPS)),
            "blind_group_payloads_indexed": [],
            "historical_blindness_note": (
                "blind means absent from this cache and unused by this run; "
                "global historical pristine status depends on the dataset"),
            "train_pair_ids": train_pair_ids,
            "validation_pair_ids": [
                pair_id for group_id in VALIDATION_GROUPS
                for pair_id in by_group[group_id]],
            "steps": STEPS,
            "state_replays": global_step,
            "optimizer_steps": optimizer_steps,
            "pair_accumulation": PAIR_ACCUMULATION,
            "freeze_token_norm_affine": FREEZE_TOKEN_NORM_AFFINE,
            "final_fit_mode": FINAL_FIT_MODE,
            "optimizer_updates_per_paired_view": (
                optimizer_steps / len(train_pair_ids)),
            "validate_every": VALIDATE_EVERY,
            "learning_rate": LEARNING_RATE,
            "outside_loss_weight": OUTSIDE_LOSS_WEIGHT,
            "pixel_loss_weight": PIXEL_LOSS_WEIGHT,
            "minimum_loss_reduction": MIN_LOSS_REDUCTION,
            "destroyed_loss_weight": DESTROYED_LOSS_WEIGHT,
            "intact_loss_weight": INTACT_LOSS_WEIGHT,
            "destroyed_pixel_max_multiplier": (
                DESTROYED_PIXEL_MAX_MULTIPLIER),
            "destroyed_pixel_area_start": DESTROYED_PIXEL_AREA_START,
            "destroyed_pixel_area_full": DESTROYED_PIXEL_AREA_FULL,
            "snapshot_policy": (
                SNAPSHOT_POLICY if SUPERVISION_TIMESTEPS == (99,)
                else "explicit_equal_weight_timesteps"),
            "supervision_timesteps": list(SUPERVISION_TIMESTEPS),
            "gradient_forwards": global_step * len(SUPERVISION_TIMESTEPS),
            "seed": SEED,
            "trajectory_gradient_policy": (
                "exact DDIM10 trajectory under no_grad; timesteps "
                f"{SUPERVISION_TIMESTEPS} replayed sequentially with equal "
                "loss weight and one live gradient graph at a time; paired states "
                f"{'share one optimizer update' if PAIR_ACCUMULATION else 'update independently'}"),
        },
        "adapter_parameters": sum(
            parameter.numel() for parameter in adapter.parameters()),
        "trainable_adapter_parameters": sum(
            parameter.numel() for parameter in adapter.parameters()
            if parameter.requires_grad),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    checkpoint_extra = {
        "status": report["status"],
        "purpose": "paired-two-view DDIM refinement",
        "fixed_step": STEPS,
        "supervision_timesteps": list(SUPERVISION_TIMESTEPS),
        "validation": (
            None if final_validation is None else final_validation["aggregate"]),
        "pair_accumulation": PAIR_ACCUMULATION,
        "final_fit_mode": FINAL_FIT_MODE,
        "initialization_policy": initialization_policy,
        "blind_groups": list(BLIND_GROUPS),
        "blind_group_payloads_indexed": [],
        "v41_locked_mode": V41_LOCKED_MODE,
        "initial_module_sha256": initial_module_sha256,
        "train_groups": list(TRAIN_GROUPS),
        "validation_groups": list(VALIDATION_GROUPS),
        "source_manifest_sha256": sha256(
            SOURCE / "multiview_manifest.jsonl"),
        "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
        "warmstart_sha256": sha256(CHECKPOINT),
    }
    if isinstance(adapter, MaskAwareTokenMixingInvariantSpatialStateAdapter):
        save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
            OUTPUT / "onpolicy_multiview_adapter.pt", adapter,
            extra=checkpoint_extra)
    elif isinstance(adapter, TokenMixingInvariantSpatialStateAdapter):
        save_token_mixing_invariant_spatial_adapter_checkpoint(
            OUTPUT / "onpolicy_multiview_adapter.pt", adapter,
            extra=checkpoint_extra)
    else:
        save_token_aware_invariant_spatial_adapter_checkpoint(
            OUTPUT / "onpolicy_multiview_adapter.pt", adapter,
            extra=checkpoint_extra)
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS" and os.environ.get(
            "SPATIAL_ADAPTER_MULTIVIEW_ALLOW_NO_GO", "0") != "1":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
