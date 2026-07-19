"""Train the <1M spatial BridgeState adapter with group-isolated evaluation."""
from __future__ import annotations

import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from dit import DiT_models
from spatial_state_adapter import GatedSpatialStateAdapter, save_spatial_adapter_checkpoint
from utils import sigmoid_beta_schedule


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/spatial_state_adapter"
OASIS_CHECKPOINT = ROOT / "oasis500m.pt"
STEPS = 320
PAIRS_PER_BATCH = 2
LEARNING_RATE = 1e-3
MASK_WEIGHT = 4.0
VALIDATE_EVERY = 40
EVAL_TIMESTEPS = (100, 300, 500, 700, 900)
SEED = 20260713


def diffusion_example(x0, timesteps, alpha_cumprod, generator):
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    alpha = alpha_cumprod[timesteps].reshape(x0.shape[0], 1, 1, 1, 1)
    x_t = alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise
    target = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * x0
    return x_t, target


def weighted_loss(prediction, target, mask):
    weight = 1.0 + MASK_WEIGHT * mask[:, :, None]
    error = (prediction - target).square()
    return (error * weight).sum() / (weight.sum() * error.shape[2])


def region_mse(error, mask):
    numerator = (error * mask[:, :, None]).sum().float().cpu()
    denominator = mask.sum().float().cpu() * error.shape[2]
    return float(numerator / denominator)


def build_groups(records):
    groups = defaultdict(dict)
    for index, record in enumerate(records):
        groups[(record["split"], record["group_id"])][record["scenario"]] = index
    expected = {"break_revisit", "no_attack_revisit", "attack_miss"}
    if any(set(scenarios) != expected for scenarios in groups.values()):
        raise ValueError("canonical manifest does not contain complete triplets")
    return groups


@torch.inference_mode()
def evaluate(model, adapter, cache, records, groups, split, alpha_cumprod, seed):
    adapter.eval()
    device = next(adapter.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    pairs = [value for (name, _), value in sorted(groups.items()) if name == split]
    sample_indices = []
    swapped_indices = []
    control_indices = []
    control_alternative_indices = []
    for scenarios in pairs:
        destroyed = scenarios["break_revisit"]
        intact = scenarios["no_attack_revisit"]
        control = scenarios["attack_miss"]
        sample_indices.extend([destroyed, intact])
        swapped_indices.extend([intact, destroyed])
        control_indices.append(control)
        control_alternative_indices.append(destroyed)

    def run(indices, alternatives):
        x0 = cache["latents"][indices][:, None].to(device)
        actions = cache["actions"][indices][:, None].to(device)
        states = cache["states"][indices][:, None].to(device)
        alternative_states = cache["states"][alternatives][:, None].to(device)
        patch_masks = cache["patch_masks"][indices][:, None].to(device)
        masks = cache["latent_masks"][indices][:, None].to(device)
        outside_masks = 1.0 - masks
        correct_inside, alternative_inside, correct_outside = [], [], []
        effect_inside, effect_outside = [], []
        hits = 0
        for timestep in EVAL_TIMESTEPS:
            timesteps = torch.full(
                (len(indices), 1), timestep, device=device, dtype=torch.long
            )
            x_t, target = diffusion_example(x0, timesteps, alpha_cumprod, generator)
            correct = model(
                x_t, timesteps, actions,
                spatial_residual=adapter(states, patch_masks),
            )
            alternative = model(
                x_t, timesteps, actions,
                spatial_residual=adapter(alternative_states, patch_masks),
            )
            correct_error = (correct - target).square()
            alternative_error = (alternative - target).square()
            effect = (correct - alternative).square()
            for item in range(len(indices)):
                inside = masks[item:item + 1]
                outside = outside_masks[item:item + 1]
                c_inside = region_mse(correct_error[item:item + 1], inside)
                a_inside = region_mse(alternative_error[item:item + 1], inside)
                correct_inside.append(c_inside)
                alternative_inside.append(a_inside)
                correct_outside.append(region_mse(correct_error[item:item + 1], outside))
                effect_inside.append(region_mse(effect[item:item + 1], inside))
                effect_outside.append(region_mse(effect[item:item + 1], outside))
                hits += int(c_inside < a_inside)
        mean = lambda values: sum(values) / len(values)
        inside_effect = mean(effect_inside)
        outside_effect = mean(effect_outside)
        return {
            "samples": len(indices),
            "comparisons": len(correct_inside),
            "masked_v_loss_correct": mean(correct_inside),
            "masked_v_loss_alternative": mean(alternative_inside),
            "correct_state_margin": mean(alternative_inside) - mean(correct_inside),
            "correct_state_retrieval_accuracy": hits / len(correct_inside),
            "outside_v_loss_correct": mean(correct_outside),
            "state_effect_inside_mse": inside_effect,
            "state_effect_outside_mse": outside_effect,
            "state_effect_inside_outside_ratio": inside_effect / max(outside_effect, 1e-12),
        }

    supervision = run(sample_indices, swapped_indices)
    negative_control = run(control_indices, control_alternative_indices)
    adapter.train()
    return {"supervision": supervision, "negative_control": negative_control}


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
    group_counts = {
        split: sum(name == split for name, _ in groups)
        for split in ("train", "validation", "test")
    }
    if group_counts != {"train": 8, "validation": 4, "test": 4}:
        raise ValueError(f"unexpected group-isolated split: {group_counts}")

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
    train_groups = [value for (split, _), value in sorted(groups.items()) if split == "train"]

    baselines = {
        split: evaluate(
            model, adapter, cache, records, groups, split, alpha_cumprod,
            seed=SEED + {"train": 1, "validation": 2, "test": 3}[split],
        )
        for split in ("train", "validation", "test")
    }
    curve = []
    validations = []
    best_state = None
    best_step = None
    best_validation_loss = float("inf")
    started = time.perf_counter()

    for step in range(1, STEPS + 1):
        selected = sampler.sample(train_groups, PAIRS_PER_BATCH)
        indices = []
        for scenarios in selected:
            indices.extend([scenarios["break_revisit"], scenarios["no_attack_revisit"]])
        x0 = cache["latents"][indices][:, None].to(device)
        actions = cache["actions"][indices][:, None].to(device)
        states = cache["states"][indices][:, None].to(device)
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
        loss = weighted_loss(prediction, target, masks)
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
            validation_loss = metrics["supervision"]["masked_v_loss_correct"]
            record = {"step": step, **metrics}
            validations.append(record)
            print(json.dumps({"validation": record}), flush=True)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_step = step
                best_state = copy.deepcopy(adapter.state_dict())

    torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("no validation checkpoint was produced")
    adapter.load_state_dict(best_state, strict=True)
    final_metrics = {
        split: evaluate(
            model, adapter, cache, records, groups, split, alpha_cumprod,
            seed=SEED + {"train": 1, "validation": 2, "test": 3}[split],
        )
        for split in ("train", "validation", "test")
    }
    reductions = {
        split: (
            baselines[split]["supervision"]["masked_v_loss_correct"]
            - final_metrics[split]["supervision"]["masked_v_loss_correct"]
        ) / baselines[split]["supervision"]["masked_v_loss_correct"]
        for split in ("train", "validation", "test")
    }
    acceptance = {
        "validation_masked_loss_reduction_at_least_5pct": reductions["validation"] >= 0.05,
        "validation_supervision_retrieval_at_least_70pct": final_metrics["validation"]["supervision"]["correct_state_retrieval_accuracy"] >= 0.70,
        "validation_negative_control_retrieval_at_least_70pct": final_metrics["validation"]["negative_control"]["correct_state_retrieval_accuracy"] >= 0.70,
        "validation_positive_margin": final_metrics["validation"]["supervision"]["correct_state_margin"] > 0,
        "validation_effect_stronger_inside_mask": final_metrics["validation"]["supervision"]["state_effect_inside_outside_ratio"] > 1.0,
        "test_supervision_retrieval_at_least_70pct": final_metrics["test"]["supervision"]["correct_state_retrieval_accuracy"] >= 0.70,
        "test_negative_control_retrieval_at_least_70pct": final_metrics["test"]["negative_control"]["correct_state_retrieval_accuracy"] >= 0.70,
        "test_positive_margin": final_metrics["test"]["supervision"]["correct_state_margin"] > 0,
        "test_effect_stronger_inside_mask": final_metrics["test"]["supervision"]["state_effect_inside_outside_ratio"] > 1.0,
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    report = {
        "status": status,
        "claim_boundary": "small controlled engineering batch; held-out arena layouts, not natural Minecraft generalization",
        "adapter_parameters": sum(parameter.numel() for parameter in adapter.parameters()),
        "frozen_dit_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "split_group_counts": group_counts,
        "train_supervision_samples": 16,
        "train_negative_controls_used_for_optimization": 0,
        "steps": STEPS,
        "pairs_per_batch": PAIRS_PER_BATCH,
        "learning_rate": LEARNING_RATE,
        "mask_weight": MASK_WEIGHT,
        "best_step_by_validation_masked_loss": best_step,
        "baselines": baselines,
        "final": final_metrics,
        "masked_v_loss_relative_reduction": reductions,
        "acceptance": acceptance,
        "elapsed_seconds": elapsed,
        "steps_per_second": STEPS / elapsed,
        "curve": curve,
        "validations": validations,
        "mps_memory_final": {
            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
        },
        "known_backend_workaround": "PyTorch 2.12.1 MPS state_net frozen for first gate-only step",
    }
    (OUTPUT / "full_training.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    save_spatial_adapter_checkpoint(
        OUTPUT / "full_candidate_adapter.pt", adapter,
        extra={
            "status": status,
            "best_step": best_step,
            "claim_boundary": report["claim_boundary"],
            "validation": final_metrics["validation"],
            "test": final_metrics["test"],
        },
    )
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
