"""Memory-bounded on-policy DDIM refinement for spatial Adapter v3.

The frozen OASIS sampler first produces its own ten-step trajectory without a
gradient graph.  One sampled trajectory state is then replayed with gradients
and supervised through its implied clean x0.  This targets train/inference
exposure mismatch while retaining only one OASIS forward graph on a 16 GB Mac.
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
import numpy as np
from einops import rearrange
from PIL import Image

from oasis_engine import NOISE_ABS_MAX, SCALING, OasisEngine
from overfit_spatial_adapter_transition_pair import (
    region_losses,
    safe_grad_norm_and_clip,
)
from spatial_state_adapter import (
    TokenAwareSpatialStateAdapter,
    save_token_aware_invariant_spatial_adapter_checkpoint,
)
from train_spatial_adapter_multigroup_cached import (
    ALL_GROUPS,
    SOURCE,
    build_groups,
    group_list,
    group_payload,
    sha256,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_OUTPUT",
    "outputs/token_aware_invariant_v3_onpolicy")
CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_INPUT",
    "outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt")
TRAIN_GROUPS = group_list(
    "SPATIAL_ADAPTER_ONPOLICY_TRAIN_GROUPS",
    tuple(f"g{index:02d}" for index in range(8)))
VALIDATION_GROUPS = group_list(
    "SPATIAL_ADAPTER_ONPOLICY_VALIDATION_GROUPS",
    tuple(f"g{index:02d}" for index in range(8, 12)))
UNTOUCHED_GROUPS = tuple(
    group for group in ALL_GROUPS
    if group not in set(TRAIN_GROUPS + VALIDATION_GROUPS))
STEPS = int(os.environ.get("SPATIAL_ADAPTER_ONPOLICY_STEPS", "64"))
VALIDATE_EVERY = int(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_VALIDATE_EVERY", "32"))
LEARNING_RATE = float(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_LR", "0.00005"))
INITIAL_GATE = float(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_INITIAL_GATE", "0.2"))
MIN_RELATIVE_LOSS_REDUCTION = float(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_MIN_LOSS_REDUCTION", "0.05"))
OUTSIDE_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_OUTSIDE_LOSS_WEIGHT", "0.05"))
PIXEL_LOSS_WEIGHT = float(os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_PIXEL_LOSS_WEIGHT", "0.0"))
SNAPSHOT_POLICY = os.environ.get(
    "SPATIAL_ADAPTER_ONPOLICY_SNAPSHOT_POLICY", "cycle")
SEED = 20260715


def module_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def cpu_state_dict(module: torch.nn.Module) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def load_rgb_tensor(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.float32, copy=True)
    return torch.from_numpy(array).to(device).permute(2, 0, 1)[None] / 255.0


def load_rgb_mask(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("L"), dtype=np.float32, copy=True)
    return torch.from_numpy(array).to(device)[None, None] / 255.0


def predicted_x0(x_t: torch.Tensor, velocity: torch.Tensor,
                 alpha_cumprod: torch.Tensor, timestep: int) -> torch.Tensor:
    alpha = alpha_cumprod[timestep]
    return alpha.sqrt() * x_t - (1.0 - alpha).sqrt() * velocity


def select_rollout_snapshot(snapshots: list[dict], global_step: int,
                            policy: str) -> dict:
    """Select the only trajectory state that will retain a gradient graph."""
    if not snapshots or global_step < 1:
        raise ValueError("snapshot selection requires a non-empty rollout and step >= 1")
    if policy == "cycle":
        return snapshots[(global_step - 1) % len(snapshots)]
    if policy == "final":
        # rollout_snapshots is ordered from the noisiest DDIM state to the
        # last state.  Replaying its last element directly supervises the x0
        # that becomes the generated frame.
        return snapshots[-1]
    raise ValueError(f"unknown snapshot policy: {policy}")


def select_rollout_snapshots_by_timestep(
        snapshots: list[dict], timesteps: tuple[int, ...]) -> list[dict]:
    """Select an explicit, ordered set of DDIM states and fail on drift."""
    if not snapshots or not timesteps or len(timesteps) != len(set(timesteps)):
        raise ValueError("snapshot/timestep selection must be nonempty and unique")
    by_timestep = {int(snapshot["timestep"]): snapshot for snapshot in snapshots}
    missing = [timestep for timestep in timesteps if timestep not in by_timestep]
    if missing:
        raise ValueError(
            f"requested DDIM timesteps are unavailable: {missing}; "
            f"available={sorted(by_timestep, reverse=True)}")
    return [by_timestep[timestep] for timestep in timesteps]


@torch.no_grad()
def rollout_snapshots(engine: OasisEngine, state: torch.Tensor,
                      patch_mask: torch.Tensor, seed: int) -> tuple[list[dict], torch.Tensor]:
    """Run exact DDIM10 without mutating the engine's autoregressive state."""
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    x = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:], generator=generator,
        device=engine.device), -NOISE_ABS_MAX, NOISE_ABS_MAX)
    snapshots = []
    for index in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[index].item())
        next_timestep = int(engine.noise_range[index - 1].item())
        next_timestep = max(next_timestep, 0) if index > 1 else next_timestep
        snapshots.append({"timestep": timestep, "x_t": x.clone()})
        velocity = engine._forward_one(
            x, timestep, action, position,
            spatial_state=state, spatial_mask=patch_mask)
        clean = predicted_x0(x, velocity, engine.alphas_cumprod, timestep)
        if index == 1:
            x = clean
        else:
            alpha = engine.alphas_cumprod[timestep]
            next_alpha = engine.alphas_cumprod[next_timestep]
            noise = ((1.0 / alpha).sqrt() * x - clean) / (
                1.0 / alpha - 1.0).sqrt()
            x = next_alpha.sqrt() * clean + (1.0 - next_alpha).sqrt() * noise
    return snapshots, x


@torch.inference_mode()
def evaluate_groups(engine: OasisEngine, cache: dict, records: list[dict],
                    groups: dict, group_ids: tuple[str, ...], seed: int) -> dict:
    reports = []
    for offset, group_id in enumerate(group_ids):
        payload = group_payload(cache, records, groups, group_id, engine.device)
        engine.reset(payload["prompt"])
        correct_losses, swapped_losses = [], []
        state_hits = [0, 0]
        for item in range(2):
            rollout_seed = seed + 100 * offset + item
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
            state_hits[item] += int(correct_loss < swapped_loss)
        reports.append({
            "group_id": group_id,
            "final_x0_correct_mask_mse": sum(correct_losses) / 2.0,
            "final_x0_swapped_mask_mse": sum(swapped_losses) / 2.0,
            "correct_state_margin": (
                sum(swapped_losses) - sum(correct_losses)) / 2.0,
            "correct_state_retrieval_accuracy": sum(state_hits) / 2.0,
            "destroyed_state_retrieval_accuracy": float(state_hits[0]),
            "intact_state_retrieval_accuracy": float(state_hits[1]),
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
        )
    }
    aggregate["minimum_group_retrieval_accuracy"] = min(
        item["correct_state_retrieval_accuracy"] for item in reports)
    aggregate["minimum_group_correct_state_margin"] = min(
        item["correct_state_margin"] for item in reports)
    return {"aggregate": aggregate, "groups": reports}


def eligible(metrics: dict, initial: dict) -> tuple[bool, dict]:
    aggregate = metrics["aggregate"]
    baseline = initial["aggregate"]["final_x0_correct_mask_mse"]
    reduction = (
        baseline - aggregate["final_x0_correct_mask_mse"]
    ) / max(baseline, 1e-12)
    checks = {
        "relative_final_x0_loss_reduction": (
            reduction >= MIN_RELATIVE_LOSS_REDUCTION),
        "mean_retrieval_at_least_75pct": (
            aggregate["correct_state_retrieval_accuracy"] >= 0.75),
        "each_state_retrieval_at_least_75pct": (
            min(aggregate["destroyed_state_retrieval_accuracy"],
                aggregate["intact_state_retrieval_accuracy"]) >= 0.75),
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
    if (STEPS < 1 or VALIDATE_EVERY < 1 or LEARNING_RATE <= 0
            or not 0 <= OUTSIDE_LOSS_WEIGHT <= 1
            or not math.isfinite(PIXEL_LOSS_WEIGHT) or PIXEL_LOSS_WEIGHT < 0
            or not math.isfinite(INITIAL_GATE)
            or SNAPSHOT_POLICY not in {"cycle", "final"}):
        raise ValueError("invalid on-policy refinement configuration")
    if set(TRAIN_GROUPS) & set(VALIDATION_GROUPS):
        raise ValueError("training and validation groups must be disjoint")
    if not torch.backends.mps.is_available():
        raise RuntimeError("on-policy refinement requires MPS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(
        SOURCE / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "canonical_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    groups = build_groups(records)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    if not isinstance(adapter, TokenAwareSpatialStateAdapter):
        raise TypeError("on-policy refinement requires a token-aware Adapter")
    with torch.no_grad():
        checkpoint_gate = float(adapter.gate.cpu())
        adapter.gate.fill_(INITIAL_GATE)
    initial_module_sha256 = module_sha256(adapter)
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    sampler = random.Random(SEED)
    initial_validation = evaluate_groups(
        engine, cache, records, groups, VALIDATION_GROUPS, SEED + 10_000)
    validations = []
    curve = []
    best = None
    best_loss = float("inf")
    started = time.perf_counter()
    global_step = 0
    while global_step < STEPS:
        epoch_groups = list(TRAIN_GROUPS)
        sampler.shuffle(epoch_groups)
        for group_id in epoch_groups:
            if global_step >= STEPS:
                break
            payload = group_payload(
                cache, records, groups, group_id, engine.device)
            engine.reset(payload["prompt"])
            rgb_targets = [
                load_rgb_tensor(
                    ROOT / records[index]["rgb_path"], engine.device)
                for index in payload["pair"]
            ]
            rgb_mask = load_rgb_mask(
                ROOT / records[payload["pair"][0]]["mask_path"], engine.device)
            for _ in range(2):
                if global_step >= STEPS:
                    break
                global_step += 1
                item = (global_step + int(group_id[1:])) % 2
                trajectory_seed = SEED + global_step * 997 + int(group_id[1:])
                snapshots, _ = rollout_snapshots(
                    engine, payload["states"][item:item + 1],
                    payload["patch_masks"][item:item + 1], trajectory_seed)
                snapshot = select_rollout_snapshot(
                    snapshots, global_step, SNAPSHOT_POLICY)
                x_t = snapshot["x_t"]
                timestep = snapshot["timestep"]
                action = torch.zeros(1, 1, 25, device=engine.device)
                position = engine.pos_base + engine.latents.shape[1]
                optimizer.zero_grad(set_to_none=True)
                velocity = engine._forward_one(
                    x_t, timestep, action, position,
                    spatial_state=payload["states"][item:item + 1],
                    spatial_mask=payload["patch_masks"][item:item + 1])
                clean = predicted_x0(
                    x_t, velocity, engine.alphas_cumprod, timestep)
                error = (
                    clean - payload["targets"][item:item + 1]).square()
                inside_loss = region_losses(
                    error, payload["latent_masks"][item:item + 1]).mean()
                outside_loss = region_losses(
                    error, 1.0 - payload["latent_masks"][item:item + 1]).mean()
                loss = inside_loss + OUTSIDE_LOSS_WEIGHT * outside_loss
                pixel_loss = torch.zeros((), device=engine.device)
                if PIXEL_LOSS_WEIGHT > 0:
                    decoded = (
                        engine.vae.decode(rearrange(
                            clean, "b t c h w -> (b t) (h w) c") / SCALING)
                        + 1.0) / 2.0
                    pixel_error = (decoded - rgb_targets[item]).abs()
                    pixel_loss = (pixel_error * rgb_mask).sum() / (
                        rgb_mask.sum() * decoded.shape[1])
                    loss = loss + PIXEL_LOSS_WEIGHT * pixel_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite on-policy loss at step {global_step}")
                loss.backward()
                gradient_norm, gradient_max, gradient_scale = (
                    safe_grad_norm_and_clip(adapter))
                if any(parameter.grad is not None
                       for parameter in engine.model.parameters()):
                    raise RuntimeError("frozen OASIS received gradients")
                if any(parameter.grad is not None
                       for parameter in engine.vae.parameters()):
                    raise RuntimeError("frozen VAE received gradients")
                optimizer.step()
                if global_step == 1 or global_step % 16 == 0:
                    row = {
                        "step": global_step,
                        "group_id": group_id,
                        "target": records[payload["pair"][item]][
                            "target_state_class"],
                        "timestep": timestep,
                        "final_x0_loss": float(loss.detach().cpu()),
                        "inside_x0_loss": float(inside_loss.detach().cpu()),
                        "outside_x0_loss": float(outside_loss.detach().cpu()),
                        "masked_rgb_l1_loss": float(pixel_loss.detach().cpu()),
                        "gradient_norm_before_clip": gradient_norm,
                        "gradient_max_abs_before_clip": gradient_max,
                        "gradient_clip_scale": gradient_scale,
                        "gate": float(adapter.gate.detach().cpu()),
                    }
                    curve.append(row)
                    print(json.dumps(row), flush=True)

                if global_step % VALIDATE_EVERY == 0 or global_step == STEPS:
                    metrics = evaluate_groups(
                        engine, cache, records, groups, VALIDATION_GROUPS,
                        SEED + 10_000)
                    is_eligible, eligibility = eligible(
                        metrics, initial_validation)
                    validation = {
                        "step": global_step,
                        "eligible": is_eligible,
                        **eligibility,
                        **metrics,
                    }
                    validations.append(validation)
                    print(json.dumps({"validation": validation}), flush=True)
                    value = metrics["aggregate"]["final_x0_correct_mask_mse"]
                    if is_eligible and value < best_loss:
                        best_loss = value
                        best = (global_step, cpu_state_dict(adapter))
                    # Validation resets the shared engine to its own prompts.
                    # Restore the current training prompt before another local
                    # update so cached context can never cross group boundaries.
                    if global_step < STEPS:
                        engine.reset(payload["prompt"])

    if best is None:
        best = (global_step, cpu_state_dict(adapter))
        selection_policy = "final fallback; no threshold-eligible checkpoint"
    else:
        selection_policy = "lowest eligible validation final-x0 mask MSE"
    best_step, best_state = best
    adapter.load_state_dict(best_state, strict=True)
    final_validation = evaluate_groups(
        engine, cache, records, groups, VALIDATION_GROUPS, SEED + 10_000)
    is_eligible, final_eligibility = eligible(
        final_validation, initial_validation)
    report = {
        "status": "PASS" if is_eligible else "NO_GO",
        "claim_boundary": (
            "memory-bounded stop-gradient on-policy DDIM10 development "
            f"validation on {','.join(VALIDATION_GROUPS)}; RGB and temporal "
            "acceptance remain separate"),
        "selection_policy": selection_policy,
        "best_step": best_step,
        "initial_validation": initial_validation,
        "final_validation": final_validation,
        "final_eligibility": final_eligibility,
        "validations": validations,
        "curve": curve,
        "elapsed_seconds": time.perf_counter() - started,
        "manifest": {
            "date": "2026-07-15",
            "input_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "input_checkpoint_sha256": sha256(CHECKPOINT),
            "checkpoint_gate": checkpoint_gate,
            "initial_gate": INITIAL_GATE,
            "initial_module_sha256": initial_module_sha256,
            "train_groups": list(TRAIN_GROUPS),
            "validation_groups": list(VALIDATION_GROUPS),
            "untouched_groups": list(UNTOUCHED_GROUPS),
            "untouched_group_payloads_indexed": [],
            "steps": STEPS,
            "validate_every": VALIDATE_EVERY,
            "learning_rate": LEARNING_RATE,
            "loss": (
                "target-mask final-x0 MSE + outside_loss_weight * "
                "outside final-x0 MSE"),
            "outside_loss_weight": OUTSIDE_LOSS_WEIGHT,
            "pixel_loss_weight": PIXEL_LOSS_WEIGHT,
            "pixel_loss": "masked decoded RGB L1 through a frozen VAE",
            "snapshot_policy": SNAPSHOT_POLICY,
            "seed": SEED,
            "trajectory_gradient_policy": (
                "exact DDIM10 trajectory generated under no_grad; one "
                f"{SNAPSHOT_POLICY} trajectory state replayed with gradients"),
        },
        "adapter_parameters": sum(
            parameter.numel() for parameter in adapter.parameters()),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_token_aware_invariant_spatial_adapter_checkpoint(
        OUTPUT / "onpolicy_adapter.pt", adapter,
        extra={
            "status": report["status"],
            "purpose": "memory-bounded on-policy DDIM10 refinement",
            "best_step": best_step,
            "validation": final_validation["aggregate"],
            "untouched_groups": list(UNTOUCHED_GROUPS),
        })
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS" and os.environ.get(
            "SPATIAL_ADAPTER_ONPOLICY_ALLOW_NO_GO", "0") != "1":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
