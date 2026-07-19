"""Second controlled run: triplet augmentation plus sparse state ranking."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import torch

from dit import DiT_models
from spatial_state_adapter import GatedSpatialStateAdapter, save_spatial_adapter_checkpoint
from train_minecraft_spatial_adapter import build_groups, diffusion_example, evaluate
from utils import sigmoid_beta_schedule


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/spatial_state_adapter"
OASIS_CHECKPOINT = ROOT / "oasis500m.pt"
STEPS = 240
LEARNING_RATE = 1e-3
MASK_WEIGHT = 4.0
ATTACK_MISS_SAMPLE_WEIGHT = 0.5
RANK_EVERY = 4
RANK_WEIGHT = 0.25
RANK_MARGIN = 0.005
VALIDATE_EVERY = 40
SEED = 20260714


def region_losses(error, mask):
    numerator = (error * mask[:, :, None]).sum(dim=(1, 2, 3, 4))
    denominator = mask.sum(dim=(1, 2, 3)) * error.shape[2]
    return numerator / denominator


def weighted_losses(prediction, target, mask):
    weight = 1.0 + MASK_WEIGHT * mask[:, :, None]
    error = (prediction - target).square()
    numerator = (error * weight).sum(dim=(1, 2, 3, 4))
    denominator = weight.sum(dim=(1, 2, 3, 4)) * error.shape[2]
    return numerator / denominator


def validation_eligible(metrics, baseline):
    supervision = metrics["supervision"]
    control = metrics["negative_control"]
    reduction = (
        baseline["supervision"]["masked_v_loss_correct"]
        - supervision["masked_v_loss_correct"]
    ) / baseline["supervision"]["masked_v_loss_correct"]
    checks = {
        "masked_loss_reduction_at_least_5pct": reduction >= 0.05,
        "supervision_retrieval_at_least_70pct": supervision["correct_state_retrieval_accuracy"] >= 0.70,
        "negative_control_retrieval_at_least_70pct": control["correct_state_retrieval_accuracy"] >= 0.70,
        "positive_supervision_margin": supervision["correct_state_margin"] > 0,
        "effect_stronger_inside_mask": supervision["state_effect_inside_outside_ratio"] > 1.0,
    }
    return all(checks.values()), reduction, checks


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("training is configured for the local MPS device")
    device = torch.device("mps")
    cache = torch.load(OUTPUT / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (OUTPUT / "canonical_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    groups = build_groups(records)
    train_groups = [value for (split, _), value in sorted(groups.items()) if split == "train"]
    if len(train_groups) != 8:
        raise ValueError("v2 run requires eight isolated training groups")

    model = DiT_models["DiT-S/2"]()
    state_dict = torch.load(OASIS_CHECKPOINT, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=False)
    del state_dict
    real_missing = [key for key in incompatible.missing_keys if not key.endswith("rotary_emb.freqs")]
    if real_missing or incompatible.unexpected_keys:
        raise RuntimeError("OASIS checkpoint keys do not match DiT-S/2")
    model.requires_grad_(False).eval().to(device)
    torch.manual_seed(SEED)
    adapter = GatedSpatialStateAdapter(64, 1024, bottleneck=128).train().to(device)
    adapter.state_net.requires_grad_(False)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    alpha_cumprod = torch.cumprod(
        1.0 - sigmoid_beta_schedule(1000).float().to(device), dim=0
    )
    train_generator = torch.Generator(device=device).manual_seed(SEED)
    sampler = random.Random(SEED)

    baselines = {
        split: evaluate(
            model, adapter, cache, records, groups, split, alpha_cumprod,
            seed=SEED + {"train": 1, "validation": 2, "test": 3}[split],
        )
        for split in ("train", "validation", "test")
    }
    curve = []
    validations = []
    best_eligible = None
    best_eligible_loss = float("inf")
    best_fallback = None
    best_fallback_loss = float("inf")
    started = time.perf_counter()

    for step in range(1, STEPS + 1):
        scenarios = sampler.choice(train_groups)
        destroyed = scenarios["break_revisit"]
        intact = scenarios["no_attack_revisit"]
        attack_miss = scenarios["attack_miss"]
        indices = [destroyed, intact, attack_miss]
        alternatives = [intact, destroyed, destroyed]
        sample_weights = torch.tensor(
            [1.0, 1.0, ATTACK_MISS_SAMPLE_WEIGHT], device=device
        )
        x0 = cache["latents"][indices][:, None].to(device)
        actions = cache["actions"][indices][:, None].to(device)
        states = cache["states"][indices][:, None].to(device)
        alternative_states = cache["states"][alternatives][:, None].to(device)
        patch_masks = cache["patch_masks"][indices][:, None].to(device)
        masks = cache["latent_masks"][indices][:, None].to(device)

        optimizer.zero_grad(set_to_none=True)
        timesteps = torch.randint(
            50, 951, (len(indices), 1), device=device, generator=train_generator
        )
        x_t, target = diffusion_example(x0, timesteps, alpha_cumprod, train_generator)
        prediction = model(
            x_t, timesteps, actions,
            spatial_residual=adapter(states, patch_masks),
        )
        per_sample = weighted_losses(prediction, target, masks)
        reconstruction_loss = (per_sample * sample_weights).sum() / sample_weights.sum()
        rank_loss = torch.zeros((), device=device)
        if step % RANK_EVERY == 0:
            alternative = model(
                x_t, timesteps, actions,
                spatial_residual=adapter(alternative_states, patch_masks),
            )
            correct_region = region_losses((prediction - target).square(), masks)
            alternative_region = region_losses((alternative - target).square(), masks)
            rank_per_sample = torch.relu(
                RANK_MARGIN + correct_region - alternative_region
            )
            rank_loss = (rank_per_sample * sample_weights).sum() / sample_weights.sum()
        loss = reconstruction_loss + RANK_WEIGHT * rank_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0).cpu())
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("frozen DiT unexpectedly received gradients")
        optimizer.step()
        if step == 1:
            adapter.state_net.requires_grad_(True)

        if step == 1 or step % 10 == 0:
            item = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "reconstruction_loss": float(reconstruction_loss.detach().cpu()),
                "rank_loss": float(rank_loss.detach().cpu()),
                "gradient_norm_before_clip": gradient_norm,
                "gate": float(adapter.gate.detach().cpu()),
            }
            curve.append(item)
            print(json.dumps(item), flush=True)
        if step % VALIDATE_EVERY == 0:
            metrics = evaluate(
                model, adapter, cache, records, groups, "validation", alpha_cumprod,
                seed=SEED + 2,
            )
            eligible, reduction, checks = validation_eligible(
                metrics, baselines["validation"]
            )
            record = {
                "step": step,
                "eligible": eligible,
                "masked_v_loss_relative_reduction": reduction,
                "checks": checks,
                **metrics,
            }
            validations.append(record)
            print(json.dumps({"validation": record}), flush=True)
            state = copy.deepcopy(adapter.state_dict())
            value = metrics["supervision"]["masked_v_loss_correct"]
            if value < best_fallback_loss:
                best_fallback_loss = value
                best_fallback = (step, state)
            if eligible and value < best_eligible_loss:
                best_eligible_loss = value
                best_eligible = (step, state)

    torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    selection = best_eligible if best_eligible is not None else best_fallback
    selection_policy = (
        "lowest validation masked loss among threshold-eligible checkpoints"
        if best_eligible is not None
        else "fallback lowest validation masked loss; no threshold-eligible checkpoint"
    )
    if selection is None:
        raise RuntimeError("no checkpoint was produced")
    best_step, best_state = selection
    adapter.load_state_dict(best_state, strict=True)
    final = {
        split: evaluate(
            model, adapter, cache, records, groups, split, alpha_cumprod,
            seed=SEED + {"train": 1, "validation": 2, "test": 3}[split],
        )
        for split in ("train", "validation", "test")
    }
    reductions = {
        split: (
            baselines[split]["supervision"]["masked_v_loss_correct"]
            - final[split]["supervision"]["masked_v_loss_correct"]
        ) / baselines[split]["supervision"]["masked_v_loss_correct"]
        for split in ("train", "validation", "test")
    }
    acceptance = {
        "validation_checkpoint_was_threshold_eligible": best_eligible is not None,
        "test_masked_loss_reduction_at_least_5pct": reductions["test"] >= 0.05,
        "test_supervision_retrieval_at_least_70pct": final["test"]["supervision"]["correct_state_retrieval_accuracy"] >= 0.70,
        "test_negative_control_retrieval_at_least_70pct": final["test"]["negative_control"]["correct_state_retrieval_accuracy"] >= 0.70,
        "test_positive_supervision_margin": final["test"]["supervision"]["correct_state_margin"] > 0,
        "test_effect_stronger_inside_mask": final["test"]["supervision"]["state_effect_inside_outside_ratio"] > 1.0,
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    report = {
        "status": status,
        "experiment": "v2 triplet augmentation and sparse state-ranking loss",
        "claim_boundary": "small controlled engineering batch; held-out arena layouts, not natural Minecraft generalization",
        "adapter_parameters": sum(parameter.numel() for parameter in adapter.parameters()),
        "frozen_dit_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_groups": len(train_groups),
        "train_samples_per_group": 3,
        "attack_miss_sample_weight": ATTACK_MISS_SAMPLE_WEIGHT,
        "validation_and_test_negative_controls_used_for_optimization": 0,
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "mask_weight": MASK_WEIGHT,
        "rank_every": RANK_EVERY,
        "rank_weight": RANK_WEIGHT,
        "rank_margin": RANK_MARGIN,
        "selection_policy": selection_policy,
        "best_step": best_step,
        "baselines": baselines,
        "final": final,
        "masked_v_loss_relative_reduction": reductions,
        "acceptance": acceptance,
        "elapsed_seconds": elapsed,
        "steps_per_second": STEPS / elapsed,
        "curve": curve,
        "validations": validations,
        "known_backend_workaround": "PyTorch 2.12.1 MPS state_net frozen for first gate-only step",
    }
    (OUTPUT / "full_training_v2.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    save_spatial_adapter_checkpoint(
        OUTPUT / "full_candidate_adapter_v2.pt", adapter,
        extra={
            "status": status,
            "experiment": report["experiment"],
            "best_step": best_step,
            "validation": final["validation"],
            "test": final["test"],
        },
    )
    if status == "PASS":
        save_spatial_adapter_checkpoint(
            OUTPUT / "spatial_adapter_best.pt", adapter,
            extra={
                "status": status,
                "experiment": report["experiment"],
                "best_step": best_step,
                "claim_boundary": report["claim_boundary"],
            },
        )
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
