"""Multi-group cached DDIM10 transition training for the spatial Adapter.

Train groups: g00-g07.  Validation/checkpoint selection: g08-g11.
Groups g12-g15 are deliberately never evaluated in this workflow.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from oasis_engine import OasisEngine
from overfit_spatial_adapter_transition_pair import (
    current_diffusion,
    region_losses,
    safe_grad_norm_and_clip,
    weighted_loss,
)
from spatial_state_adapter import save_spatial_adapter_checkpoint
from spatial_state_adapter import (
    OBJECT_VISUAL_STATE_FIELDS,
    TokenMixingInvariantSpatialStateAdapter,
    TokenAwareSpatialStateAdapter,
    save_token_mixing_invariant_spatial_adapter_checkpoint,
    save_token_aware_invariant_spatial_adapter_checkpoint,
    save_token_aware_spatial_adapter_checkpoint,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter"
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_OUTPUT",
    "outputs/spatial_adapter_multigroup_ddim10",
)
ARCHITECTURE = os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_ARCHITECTURE", "v1")
_input_checkpoint = os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_INPUT",
    ("none" if ARCHITECTURE != "v1"
     else "outputs/spatial_state_adapter/spatial_adapter_best.pt"),
)
INPUT_CHECKPOINT = (
    None if _input_checkpoint.lower() == "none" else ROOT / _input_checkpoint)


def group_list(environment_name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(environment_name)
    if raw is None:
        return default
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values or len(values) != len(set(values)):
        raise ValueError(f"invalid {environment_name}: {raw}")
    return values


ALL_GROUPS = tuple(f"g{index:02d}" for index in range(16))
TRAIN_GROUPS = group_list(
    "SPATIAL_ADAPTER_MULTIGROUP_TRAIN_GROUPS",
    tuple(f"g{index:02d}" for index in range(8)))
VALIDATION_GROUPS = group_list(
    "SPATIAL_ADAPTER_MULTIGROUP_VALIDATION_GROUPS",
    tuple(f"g{index:02d}" for index in range(8, 12)))
if set(TRAIN_GROUPS) & set(VALIDATION_GROUPS):
    raise ValueError("training and validation groups must be disjoint")
if not set(TRAIN_GROUPS + VALIDATION_GROUPS) <= set(ALL_GROUPS):
    raise ValueError("training/validation groups contain unknown ids")
UNTOUCHED_GROUPS = tuple(
    group for group in ALL_GROUPS
    if group not in set(TRAIN_GROUPS + VALIDATION_GROUPS))
INNER_SPLIT = os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_INNER_SPLIT", "0") == "1"
STATE_BOTTLENECK = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_STATE_BOTTLENECK", "128"))
TOKEN_BOTTLENECK = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_TOKEN_BOTTLENECK", "64"))
STATE_BALANCED_LOSS = os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_STATE_BALANCED_LOSS", "0") == "1"
EPOCHS = int(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_EPOCHS", "20"))
UPDATES_PER_GROUP = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_UPDATES_PER_GROUP", "8"))
VALIDATE_EVERY_EPOCHS = int(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_VALIDATE_EVERY", "4"))
LEARNING_RATE = float(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_LR", "0.0001"))
RANK_EVERY = int(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_RANK_EVERY", "4"))
RANK_WEIGHT = float(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_RANK_WEIGHT", "0.25"))
RANK_MARGIN = float(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_RANK_MARGIN", "0.005"))
LEAK_WEIGHT = float(os.environ.get("SPATIAL_ADAPTER_MULTIGROUP_LEAK_WEIGHT", "0.05"))
MIN_LOSS_REDUCTION = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_MIN_LOSS_REDUCTION", "0.05"))
MEAN_RETRIEVAL_THRESHOLD = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_MEAN_RETRIEVAL", "0.80"))
MIN_GROUP_RETRIEVAL_THRESHOLD = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_MIN_GROUP_RETRIEVAL", "0.70"))
MIN_STATE_RETRIEVAL_THRESHOLD = float(os.environ.get(
    "SPATIAL_ADAPTER_MULTIGROUP_MIN_STATE_RETRIEVAL", "0.0"))
SEED = 20260714
EXACT_DDIM10_TIMESTEPS = tuple(range(99, 1000, 100))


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


def build_groups(records: list[dict]) -> dict[str, dict[str, int]]:
    groups: dict[str, dict[str, int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(record["group_id"], {})[record["scenario"]] = index
    expected = {"break_revisit", "no_attack_revisit", "attack_miss"}
    if set(groups) != set(ALL_GROUPS):
        raise ValueError(f"unexpected group ids: {sorted(groups)}")
    for group_id, scenarios in groups.items():
        if set(scenarios) != expected:
            raise ValueError(f"incomplete scenario triplet: {group_id}")
    return groups


def pair_indices(groups: dict[str, dict[str, int]], group_id: str) -> list[int]:
    scenarios = groups[group_id]
    return [scenarios["break_revisit"], scenarios["no_attack_revisit"]]


def group_payload(cache: dict, records: list[dict], groups: dict, group_id: str,
                  device: torch.device) -> dict:
    pair = pair_indices(groups, group_id)
    intact_index = groups[group_id]["no_attack_revisit"]
    prompt = records[intact_index]["rgb_path"]
    if any(float(value) != 0.0 for value in cache["actions"][intact_index].tolist()):
        raise ValueError(f"stable prompt action is not zero: {group_id}")
    return {
        "pair": pair,
        "prompt": prompt,
        "targets": cache["latents"][pair][:, None].to(device),
        "states": cache["states"][pair][:, None].to(device),
        "patch_masks": cache["patch_masks"][pair][:, None].to(device),
        "latent_masks": cache["latent_masks"][pair][:, None].to(device),
    }


@torch.inference_mode()
def evaluate_pair_exact(engine: OasisEngine, payload: dict, seed: int) -> dict:
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    correct_losses, swapped_losses = [], []
    state_correct_losses = [[], []]
    state_swapped_losses = [[], []]
    state_hits = [0, 0]
    inside_effects, outside_effects = [], []
    hits = 0
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    for timestep in EXACT_DDIM10_TIMESTEPS:
        for item in range(2):
            x0 = payload["targets"][item:item + 1]
            current_t = torch.tensor([[timestep]], device=engine.device)
            noisy, target = current_diffusion(
                x0, current_t, engine.alphas_cumprod, generator)
            correct = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=payload["states"][item:item + 1],
                spatial_mask=payload["patch_masks"][item:item + 1])
            swapped = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=payload["states"][1 - item:2 - item],
                spatial_mask=payload["patch_masks"][item:item + 1])
            correct_region = region_losses(
                (correct - target).square(),
                payload["latent_masks"][item:item + 1])[0]
            swapped_region = region_losses(
                (swapped - target).square(),
                payload["latent_masks"][item:item + 1])[0]
            correct_value = float(correct_region.cpu())
            swapped_value = float(swapped_region.cpu())
            correct_losses.append(correct_value)
            swapped_losses.append(swapped_value)
            hit = int(correct_value < swapped_value)
            hits += hit
            state_hits[item] += hit
            state_correct_losses[item].append(correct_value)
            state_swapped_losses[item].append(swapped_value)
            effect = (correct - swapped).square()
            inside_effects.append(float(region_losses(
                effect, payload["latent_masks"][item:item + 1])[0].cpu()))
            outside_effects.append(float(region_losses(
                effect, 1.0 - payload["latent_masks"][item:item + 1])[0].cpu()))
    mean = lambda values: sum(values) / len(values)
    return {
        "masked_v_loss_correct": mean(correct_losses),
        "masked_v_loss_swapped": mean(swapped_losses),
        "correct_state_margin": mean(swapped_losses) - mean(correct_losses),
        "correct_state_retrieval_accuracy": hits / len(correct_losses),
        "destroyed_state_retrieval_accuracy": (
            state_hits[0] / len(state_correct_losses[0])),
        "intact_state_retrieval_accuracy": (
            state_hits[1] / len(state_correct_losses[1])),
        "destroyed_state_margin": (
            mean(state_swapped_losses[0]) - mean(state_correct_losses[0])),
        "intact_state_margin": (
            mean(state_swapped_losses[1]) - mean(state_correct_losses[1])),
        "state_effect_inside_mse": mean(inside_effects),
        "state_effect_outside_mse": mean(outside_effects),
        "state_effect_inside_outside_ratio": (
            mean(inside_effects) / max(mean(outside_effects), 1e-12)),
        "comparisons": len(correct_losses),
        "evaluation_timesteps": list(EXACT_DDIM10_TIMESTEPS),
    }


@torch.inference_mode()
def evaluate_groups(engine: OasisEngine, adapter, cache: dict, records: list[dict],
                    groups: dict, group_ids: tuple[str, ...], seed: int) -> dict:
    reports = []
    for offset, group_id in enumerate(group_ids):
        payload = group_payload(cache, records, groups, group_id, engine.device)
        engine.reset(payload["prompt"])
        metrics = evaluate_pair_exact(engine, payload, seed + offset)
        reports.append({"group_id": group_id, **metrics})
    keys = [
        "masked_v_loss_correct",
        "masked_v_loss_swapped",
        "correct_state_margin",
        "correct_state_retrieval_accuracy",
        "destroyed_state_retrieval_accuracy",
        "intact_state_retrieval_accuracy",
        "destroyed_state_margin",
        "intact_state_margin",
        "state_effect_inside_mse",
        "state_effect_outside_mse",
        "state_effect_inside_outside_ratio",
    ]
    aggregate = {
        key: sum(item[key] for item in reports) / len(reports)
        for key in keys
    }
    aggregate["groups"] = len(reports)
    aggregate["comparisons"] = sum(item["comparisons"] for item in reports)
    aggregate["minimum_group_retrieval_accuracy"] = min(
        item["correct_state_retrieval_accuracy"] for item in reports)
    aggregate["minimum_group_correct_state_margin"] = min(
        item["correct_state_margin"] for item in reports)
    return {"aggregate": aggregate, "groups": reports}


def cpu_state_dict(module) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


@torch.inference_mode()
def estimate_state_loss_balance(engine: OasisEngine, cache: dict,
                                records: list[dict], groups: dict) -> dict:
    """Estimate fixed inverse-loss scales using training groups only."""
    losses = [[], []]
    action = torch.zeros(1, 1, 25, device=engine.device)
    for offset, group_id in enumerate(TRAIN_GROUPS):
        payload = group_payload(cache, records, groups, group_id, engine.device)
        engine.reset(payload["prompt"])
        position = engine.pos_base + engine.latents.shape[1]
        generator = torch.Generator(device=engine.device).manual_seed(
            SEED + 3000 + offset)
        for timestep in EXACT_DDIM10_TIMESTEPS:
            for item in range(2):
                current_t = torch.tensor([[timestep]], device=engine.device)
                noisy, target = current_diffusion(
                    payload["targets"][item:item + 1], current_t,
                    engine.alphas_cumprod, generator)
                prediction = engine._forward_one(
                    noisy, timestep, action, position,
                    spatial_state=payload["states"][item:item + 1],
                    spatial_mask=payload["patch_masks"][item:item + 1])
                losses[item].append(float(weighted_loss(
                    prediction, target,
                    payload["latent_masks"][item:item + 1]).cpu()))
    means = [sum(values) / len(values) for values in losses]
    reference = sum(means) / 2.0
    scales = [reference / max(value, 1e-12) for value in means]
    if not all(math.isfinite(value) and value > 0 for value in means + scales):
        raise RuntimeError("invalid state-loss balance estimate")
    return {
        "source": "exact-DDIM10 training groups only",
        "destroyed_baseline_weighted_loss": means[0],
        "intact_baseline_weighted_loss": means[1],
        "reference_loss": reference,
        "destroyed_scale": scales[0],
        "intact_scale": scales[1],
    }


def validation_eligible(metrics: dict, baseline: dict) -> tuple[bool, dict]:
    aggregate = metrics["aggregate"]
    initial = baseline["aggregate"]
    reduction = (
        initial["masked_v_loss_correct"] - aggregate["masked_v_loss_correct"]
    ) / initial["masked_v_loss_correct"]
    checks = {
        "masked_loss_reduction_meets_threshold": reduction >= MIN_LOSS_REDUCTION,
        "mean_retrieval_accuracy_meets_threshold": (
            aggregate["correct_state_retrieval_accuracy"]
            >= MEAN_RETRIEVAL_THRESHOLD),
        "every_group_retrieval_accuracy_meets_threshold": (
            aggregate["minimum_group_retrieval_accuracy"]
            >= MIN_GROUP_RETRIEVAL_THRESHOLD),
        "destroyed_state_retrieval_meets_threshold": (
            aggregate["destroyed_state_retrieval_accuracy"]
            >= MIN_STATE_RETRIEVAL_THRESHOLD),
        "intact_state_retrieval_meets_threshold": (
            aggregate["intact_state_retrieval_accuracy"]
            >= MIN_STATE_RETRIEVAL_THRESHOLD),
        "every_group_positive_margin": (
            aggregate["minimum_group_correct_state_margin"] > 0),
        "effect_stronger_inside_mask": (
            aggregate["state_effect_inside_outside_ratio"] > 1.0),
    }
    return all(checks.values()), {
        "relative_masked_loss_reduction": reduction,
        "checks": checks,
    }


def main() -> None:
    if EPOCHS < 1 or UPDATES_PER_GROUP < 1 or VALIDATE_EVERY_EPOCHS < 1:
        raise ValueError("epoch/update/validation intervals must be positive")
    if RANK_EVERY < 1:
        raise ValueError("RANK_EVERY must be positive")
    if not torch.backends.mps.is_available():
        raise RuntimeError("multi-group cached training requires MPS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(
        SOURCE / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "canonical_manifest.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    groups = build_groups(records)
    if INNER_SPLIT:
        if any(records[groups[group_id]["break_revisit"]]["split"] != "train"
               for group_id in TRAIN_GROUPS + VALIDATION_GROUPS):
            raise ValueError("inner split may only use canonical training groups")
    else:
        for group_id in TRAIN_GROUPS:
            if records[groups[group_id]["break_revisit"]]["split"] != "train":
                raise ValueError(f"training split mismatch: {group_id}")
        for group_id in VALIDATION_GROUPS:
            if records[groups[group_id]["break_revisit"]]["split"] != "validation":
                raise ValueError(f"validation split mismatch: {group_id}")

    manifest = {
        "workflow": "multi-group cached exact-DDIM10 transition training",
        "date": "2026-07-14",
        "architecture": ARCHITECTURE,
        "input_checkpoint": (
            str(INPUT_CHECKPOINT.relative_to(ROOT)) if INPUT_CHECKPOINT else None),
        "input_checkpoint_sha256": (
            sha256(INPUT_CHECKPOINT) if INPUT_CHECKPOINT else None),
        "canonical_latents_sha256": sha256(SOURCE / "canonical_latents.pt"),
        "canonical_manifest_sha256": sha256(SOURCE / "canonical_manifest.jsonl"),
        "dataset_validation_sha256": sha256(
            ROOT / "datasets/minecraft_controlled_v2/validation.json"),
        "train_groups": list(TRAIN_GROUPS),
        "validation_groups": list(VALIDATION_GROUPS),
        "untouched_groups": list(UNTOUCHED_GROUPS),
        "inner_split": INNER_SPLIT,
        "untouched_policy": (
            "the shared CPU cache container includes all groups, but untouched "
            "group tensors are never indexed or transferred to the model"),
        "engine": {
            "context_frames": 8,
            "ddim_steps": 10,
            "sampler": "ddim",
            "window_mode": "exact",
            "evaluation_timesteps": list(EXACT_DDIM10_TIMESTEPS),
        },
        "optimization": {
            "epochs": EPOCHS,
            "updates_per_group": UPDATES_PER_GROUP,
            "total_updates": EPOCHS * len(TRAIN_GROUPS) * UPDATES_PER_GROUP,
            "learning_rate": LEARNING_RATE,
            "rank_every": RANK_EVERY,
            "rank_weight": RANK_WEIGHT,
            "rank_margin": RANK_MARGIN,
            "leak_weight": LEAK_WEIGHT,
            "seed": SEED,
            "state_bottleneck": STATE_BOTTLENECK,
            "token_bottleneck": (
                TOKEN_BOTTLENECK if ARCHITECTURE != "v1"
                else None),
            "state_feature_policy": (
                list(OBJECT_VISUAL_STATE_FIELDS)
                if ARCHITECTURE in {
                    "token_aware_invariant_v3",
                    "token_mixing_invariant_v4",
                } else "all"),
        },
        "rgb_acceptance_reserved_for_separate_validation": {
            "mean_intact_mask_mae_at_most": 20.0,
            "mean_destroyed_mask_mae_at_most": 20.0,
            "every_destroyed_mask_mae_at_most": 20.0,
            "zero_mask_rgb_and_latent_bitwise_neutral": True,
        },
        "diffusion_acceptance": {
            "minimum_relative_masked_loss_reduction": MIN_LOSS_REDUCTION,
            "minimum_mean_retrieval_accuracy": MEAN_RETRIEVAL_THRESHOLD,
            "minimum_every_group_retrieval_accuracy": (
                MIN_GROUP_RETRIEVAL_THRESHOLD),
            "minimum_destroyed_and_intact_retrieval_accuracy": (
                MIN_STATE_RETRIEVAL_THRESHOLD),
            "every_group_positive_margin": True,
            "effect_stronger_inside_mask": True,
        },
    }
    (OUTPUT / "workflow_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    # Seed immediately before Adapter construction so model loading or other
    # library initialization cannot consume and shift the Adapter RNG stream.
    torch.manual_seed(SEED)
    adapter = engine.install_spatial_state_adapter(
        INPUT_CHECKPOINT,
        architecture=ARCHITECTURE,
        bottleneck=STATE_BOTTLENECK,
        token_bottleneck=TOKEN_BOTTLENECK)
    manifest["adapter_initial_state_sha256"] = module_sha256(adapter)
    state_loss_balance = (
        estimate_state_loss_balance(engine, cache, records, groups)
        if STATE_BALANCED_LOSS else {
            "source": "disabled",
            "destroyed_scale": 1.0,
            "intact_scale": 1.0,
        })
    manifest["state_balanced_loss"] = state_loss_balance
    (OUTPUT / "workflow_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    adapter.train()
    engine.base_seed = 20260714
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator(device=engine.device).manual_seed(SEED)
    sampler = random.Random(SEED)

    initial_validation = evaluate_groups(
        engine, adapter, cache, records, groups, VALIDATION_GROUPS, SEED + 1000)
    validations = []
    curve = []
    best_eligible = None
    best_eligible_loss = float("inf")
    best_fallback = None
    best_fallback_loss = float("inf")
    global_step = 0
    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        epoch_groups = list(TRAIN_GROUPS)
        sampler.shuffle(epoch_groups)
        for group_id in epoch_groups:
            payload = group_payload(cache, records, groups, group_id, engine.device)
            engine.reset(payload["prompt"])
            action = torch.zeros(1, 1, 25, device=engine.device)
            position = engine.pos_base + engine.latents.shape[1]
            for local_update in range(UPDATES_PER_GROUP):
                global_step += 1
                item = (epoch + local_update + int(group_id[1:])) % 2
                x0 = payload["targets"][item:item + 1]
                schedule_index = int(torch.randint(
                    1, engine.ddim_steps + 1, (1,), device=engine.device,
                    generator=generator).item())
                timestep = int(engine.noise_range[schedule_index].item())
                current_t = torch.tensor([[timestep]], device=engine.device)
                noisy, target = current_diffusion(
                    x0, current_t, engine.alphas_cumprod, generator)
                optimizer.zero_grad(set_to_none=True)
                prediction = engine._forward_one(
                    noisy, timestep, action, position,
                    spatial_state=payload["states"][item:item + 1],
                    spatial_mask=payload["patch_masks"][item:item + 1])
                raw_reconstruction = weighted_loss(
                    prediction, target,
                    payload["latent_masks"][item:item + 1])
                reconstruction_scale = (
                    state_loss_balance["destroyed_scale"] if item == 0
                    else state_loss_balance["intact_scale"])
                reconstruction = raw_reconstruction * reconstruction_scale
                rank_loss = torch.zeros((), device=engine.device)
                leak_loss = torch.zeros((), device=engine.device)
                if global_step % RANK_EVERY == 0:
                    alternative = engine._forward_one(
                        noisy, timestep, action, position,
                        spatial_state=payload["states"][1 - item:2 - item],
                        spatial_mask=payload["patch_masks"][item:item + 1])
                    correct_region = region_losses(
                        (prediction - target).square(),
                        payload["latent_masks"][item:item + 1])
                    alternative_region = region_losses(
                        (alternative - target).square(),
                        payload["latent_masks"][item:item + 1])
                    rank_loss = torch.relu(
                        RANK_MARGIN + correct_region - alternative_region).mean()
                    leak_loss = region_losses(
                        (prediction - alternative).square(),
                        1.0 - payload["latent_masks"][item:item + 1]).mean()
                loss = (
                    reconstruction
                    + RANK_WEIGHT * rank_loss
                    + LEAK_WEIGHT * leak_loss
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite loss at step {global_step}, group {group_id}")
                loss.backward()
                gradient_norm, gradient_max, gradient_scale = (
                    safe_grad_norm_and_clip(adapter))
                if any(parameter.grad is not None for parameter in engine.model.parameters()):
                    raise RuntimeError("frozen OASIS received gradients")
                optimizer.step()
                if global_step == 1 or global_step % 40 == 0:
                    item_report = {
                        "step": global_step,
                        "epoch": epoch,
                        "group_id": group_id,
                        "target": records[payload["pair"][item]]["target_state_class"],
                        "loss": float(loss.detach().cpu()),
                        "reconstruction_loss": float(reconstruction.detach().cpu()),
                        "raw_reconstruction_loss": float(
                            raw_reconstruction.detach().cpu()),
                        "reconstruction_scale": reconstruction_scale,
                        "rank_loss": float(rank_loss.detach().cpu()),
                        "leak_loss": float(leak_loss.detach().cpu()),
                        "gradient_norm_before_clip": gradient_norm,
                        "gradient_max_abs_before_clip": gradient_max,
                        "gradient_clip_scale": gradient_scale,
                        "gate": float(adapter.gate.detach().cpu()),
                    }
                    curve.append(item_report)
                    print(json.dumps(item_report), flush=True)

        if epoch % VALIDATE_EVERY_EPOCHS == 0 or epoch == EPOCHS:
            metrics = evaluate_groups(
                engine, adapter, cache, records, groups,
                VALIDATION_GROUPS, SEED + 1000)
            eligible, eligibility = validation_eligible(
                metrics, initial_validation)
            validation = {
                "epoch": epoch,
                "step": global_step,
                "eligible": eligible,
                **eligibility,
                **metrics,
            }
            validations.append(validation)
            print(json.dumps({"validation": validation}), flush=True)
            state = cpu_state_dict(adapter)
            value = metrics["aggregate"]["masked_v_loss_correct"]
            if value < best_fallback_loss:
                best_fallback_loss = value
                best_fallback = (epoch, global_step, state)
            if eligible and value < best_eligible_loss:
                best_eligible_loss = value
                best_eligible = (epoch, global_step, state)

    selection = best_eligible if best_eligible is not None else best_fallback
    if selection is None:
        raise RuntimeError("training produced no candidate checkpoint")
    best_epoch, best_step, best_state = selection
    adapter.load_state_dict(best_state, strict=True)
    final_train = evaluate_groups(
        engine, adapter, cache, records, groups, TRAIN_GROUPS, SEED + 2000)
    final_validation = evaluate_groups(
        engine, adapter, cache, records, groups, VALIDATION_GROUPS, SEED + 1000)
    eligible, eligibility = validation_eligible(
        final_validation, initial_validation)
    status = "PASS" if eligible else "NO_GO"
    elapsed = time.perf_counter() - started
    report = {
        "status": status,
        "claim_boundary": (
            "cached exact-DDIM10 diffusion-space transition validation on "
            f"{','.join(VALIDATION_GROUPS)}; final RGB and temporal rollout "
            "require separate acceptance"),
        "selection_policy": (
            "lowest validation masked v-loss among threshold-eligible checkpoints"
            if best_eligible is not None
            else "fallback lowest validation masked v-loss; no eligible checkpoint"),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "initial_validation": initial_validation,
        "final_train": final_train,
        "final_validation": final_validation,
        "final_eligibility": eligibility,
        "validations": validations,
        "curve": curve,
        "elapsed_seconds": elapsed,
        "steps_per_second": global_step / max(elapsed, 1e-12),
        "manifest": manifest,
        "adapter_parameters": sum(
            parameter.numel() for parameter in adapter.parameters()),
        "untouched_group_payloads_indexed": [],
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    checkpoint_extra = {
        "status": status,
        "purpose": "multi-group exact-DDIM10 cached transition",
        "architecture": ARCHITECTURE,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "validation": final_validation["aggregate"],
        "untouched_groups": list(UNTOUCHED_GROUPS),
    }
    if ARCHITECTURE == "token_mixing_invariant_v4":
        if not isinstance(adapter, TokenMixingInvariantSpatialStateAdapter):
            raise TypeError("v4 architecture did not install the v4 Adapter")
        save_token_mixing_invariant_spatial_adapter_checkpoint(
            OUTPUT / "multigroup_adapter.pt", adapter, extra=checkpoint_extra)
    elif ARCHITECTURE == "token_aware_invariant_v3":
        save_token_aware_invariant_spatial_adapter_checkpoint(
            OUTPUT / "multigroup_adapter.pt", adapter, extra=checkpoint_extra)
    elif isinstance(adapter, TokenAwareSpatialStateAdapter):
        save_token_aware_spatial_adapter_checkpoint(
            OUTPUT / "multigroup_adapter.pt", adapter, extra=checkpoint_extra)
    else:
        save_spatial_adapter_checkpoint(
            OUTPUT / "multigroup_adapter.pt", adapter, extra=checkpoint_extra)
    print(json.dumps(report, indent=2))
    if status != "PASS" and os.environ.get(
            "SPATIAL_ADAPTER_MULTIGROUP_ALLOW_NO_GO", "0") != "1":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
