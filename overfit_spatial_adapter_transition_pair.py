"""Go/No-Go: fit intact-context -> intact/destroyed one-step transitions."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from dit import DiT_models
from spatial_state_adapter import (
    GatedSpatialStateAdapter,
    load_spatial_adapter_checkpoint,
    save_spatial_adapter_checkpoint,
)
from utils import sigmoid_beta_schedule


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter"
INPUT_CHECKPOINT = SOURCE / "spatial_adapter_best.pt"
OUTPUT = ROOT / "outputs/spatial_adapter_transition_pair"
STEPS = 200
EVAL_TIMESTEPS = (100, 300, 500, 700, 900)


def current_diffusion(x0, timesteps, alpha_cumprod, generator):
    noise = torch.randn(x0.shape, device=x0.device, generator=generator)
    alpha = alpha_cumprod[timesteps].reshape(x0.shape[0], 1, 1, 1, 1)
    noisy = alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise
    target = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * x0
    return noisy, target


def region_losses(error, mask):
    numerator = (error * mask[:, :, None]).sum(dim=(1, 2, 3, 4))
    denominator = mask.sum(dim=(1, 2, 3)) * error.shape[2]
    return numerator / denominator


def weighted_loss(prediction, target, mask):
    weight = 1.0 + 4.0 * mask[:, :, None]
    return (prediction.sub(target).square() * weight).sum() / (
        weight.sum() * prediction.shape[2])


def safe_grad_norm_and_clip(module, max_norm=1.0):
    """Avoid float32 norm overflow in torch.clip_grad_norm_ on MPS."""
    total_sq = 0.0
    maximum = 0.0
    bad = []
    for name, parameter in module.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        if not torch.isfinite(grad).all():
            bad.append(name)
            continue
        cpu = grad.cpu().double()
        total_sq += float(cpu.square().sum())
        maximum = max(maximum, float(cpu.abs().max()))
    if bad:
        raise RuntimeError(f"non-finite Adapter gradients: {bad}")
    norm = math.sqrt(total_sq)
    scale = min(1.0, max_norm / max(norm, 1e-30))
    for parameter in module.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(scale)
    return norm, maximum, scale


def make_sequence(context, current_noisy, current_actions, current_states,
                  current_masks):
    batch = context.shape[0]
    latents = torch.cat([context, current_noisy], dim=1)
    actions = torch.cat([torch.zeros_like(current_actions), current_actions], dim=1)
    states = torch.cat([torch.zeros_like(current_states), current_states], dim=1)
    masks = torch.cat([
        torch.zeros(batch, 1, 9, 16, device=context.device), current_masks
    ], dim=1)
    return latents, actions, states, masks


@torch.inference_mode()
def evaluate(model, adapter, context, targets, actions, states, patch_masks,
             latent_masks, alpha_cumprod):
    generator = torch.Generator(device=context.device).manual_seed(7120714)
    correct_losses, swapped_losses = [], []
    inside_effects, outside_effects = [], []
    hits = 0
    swapped_states = states.flip(0)
    for timestep in EVAL_TIMESTEPS:
        timesteps = torch.full((targets.shape[0], 1), timestep,
                               device=context.device, dtype=torch.long)
        noisy, target = current_diffusion(targets, timesteps, alpha_cumprod, generator)
        sequence_t = torch.cat([
            torch.full_like(timesteps, 14), timesteps
        ], dim=1)
        latents, sequence_actions, sequence_states, sequence_masks = make_sequence(
            context, noisy, actions, states, patch_masks)
        correct = model(
            latents, sequence_t, sequence_actions,
            spatial_residual=adapter(sequence_states, sequence_masks),
        )[:, -1:]
        _, _, alternative_states, _ = make_sequence(
            context, noisy, actions, swapped_states, patch_masks)
        swapped = model(
            latents, sequence_t, sequence_actions,
            spatial_residual=adapter(alternative_states, sequence_masks),
        )[:, -1:]
        correct_region = region_losses((correct - target).square(), latent_masks)
        swapped_region = region_losses((swapped - target).square(), latent_masks)
        effect = (correct - swapped).square()
        inside = region_losses(effect, latent_masks)
        outside = region_losses(effect, 1.0 - latent_masks)
        for item in range(targets.shape[0]):
            c = float(correct_region[item].cpu())
            s = float(swapped_region[item].cpu())
            correct_losses.append(c)
            swapped_losses.append(s)
            hits += int(c < s)
            inside_effects.append(float(inside[item].cpu()))
            outside_effects.append(float(outside[item].cpu()))
    mean = lambda values: sum(values) / len(values)
    return {
        "masked_v_loss_correct": mean(correct_losses),
        "masked_v_loss_swapped": mean(swapped_losses),
        "correct_state_margin": mean(swapped_losses) - mean(correct_losses),
        "correct_state_retrieval_accuracy": hits / len(correct_losses),
        "state_effect_inside_mse": mean(inside_effects),
        "state_effect_outside_mse": mean(outside_effects),
        "state_effect_inside_outside_ratio": mean(inside_effects) / max(mean(outside_effects), 1e-12),
        "comparisons": len(correct_losses),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.backends.mps.is_available():
        raise RuntimeError("transition pair experiment requires MPS")
    device = torch.device("mps")
    cache = torch.load(SOURCE / "canonical_latents.pt", weights_only=True)
    records = [json.loads(line) for line in
               (SOURCE / "canonical_manifest.jsonl").read_text().splitlines() if line]
    scenarios = {
        record["scenario"]: index for index, record in enumerate(records)
        if record["group_id"] == "g00"
    }
    destroyed = scenarios["break_revisit"]
    intact = scenarios["no_attack_revisit"]
    pair = [destroyed, intact]

    model = DiT_models["DiT-S/2"]()
    state_dict = torch.load(ROOT / "oasis500m.pt", map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=False)
    del state_dict
    missing = [key for key in incompatible.missing_keys if not key.endswith("rotary_emb.freqs")]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError("OASIS checkpoint mismatch")
    model.requires_grad_(False).eval().to(device)
    adapter = GatedSpatialStateAdapter(64, 1024, bottleneck=128)
    load_spatial_adapter_checkpoint(INPUT_CHECKPOINT, adapter)
    adapter.train().to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=0.0)
    alpha_cumprod = torch.cumprod(
        1.0 - sigmoid_beta_schedule(1000).float().to(device), dim=0)
    generator = torch.Generator(device=device).manual_seed(20260715)

    targets = cache["latents"][pair][:, None].to(device)
    context = cache["latents"][intact][None, None].repeat(2, 1, 1, 1, 1).to(device)
    actions = cache["actions"][pair][:, None].to(device)
    states = cache["states"][pair][:, None].to(device)
    masks = cache["patch_masks"][pair][:, None].to(device)
    latent_masks = cache["latent_masks"][pair][:, None].to(device)
    initial = evaluate(
        model, adapter, context, targets, actions, states, masks, latent_masks,
        alpha_cumprod)

    curve = []
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        current_t = torch.randint(50, 951, (2, 1), device=device, generator=generator)
        noisy, target = current_diffusion(targets, current_t, alpha_cumprod, generator)
        sequence_t = torch.cat([torch.full_like(current_t, 14), current_t], dim=1)
        latents, sequence_actions, sequence_states, sequence_masks = make_sequence(
            context, noisy, actions, states, masks)
        prediction = model(
            latents, sequence_t, sequence_actions,
            spatial_residual=adapter(sequence_states, sequence_masks),
        )[:, -1:]
        reconstruction = weighted_loss(prediction, target, latent_masks)
        rank_loss = torch.zeros((), device=device)
        if step % 4 == 0:
            _, _, alternative_states, _ = make_sequence(
                context, noisy, actions, states.flip(0), masks)
            alternative = model(
                latents, sequence_t, sequence_actions,
                spatial_residual=adapter(alternative_states, sequence_masks),
            )[:, -1:]
            correct_region = region_losses((prediction - target).square(), latent_masks)
            alternative_region = region_losses((alternative - target).square(), latent_masks)
            rank_loss = torch.relu(0.005 + correct_region - alternative_region).mean()
        loss = reconstruction + 0.25 * rank_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        gradient_norm, gradient_max, gradient_scale = safe_grad_norm_and_clip(adapter)
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("frozen OASIS received gradients")
        optimizer.step()
        if step == 1 or step % 20 == 0:
            item = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "reconstruction_loss": float(reconstruction.detach().cpu()),
                "rank_loss": float(rank_loss.detach().cpu()),
                "gradient_norm_before_clip": gradient_norm,
                "gradient_max_abs_before_clip": gradient_max,
                "gradient_clip_scale": gradient_scale,
                "gate": float(adapter.gate.detach().cpu()),
            }
            curve.append(item)
            print(json.dumps(item), flush=True)

    torch.mps.synchronize()
    final = evaluate(
        model, adapter, context, targets, actions, states, masks, latent_masks,
        alpha_cumprod)
    reduction = (
        initial["masked_v_loss_correct"] - final["masked_v_loss_correct"]
    ) / initial["masked_v_loss_correct"]
    acceptance = {
        "masked_loss_reduction_at_least_10pct": reduction >= 0.10,
        "retrieval_accuracy_at_least_80pct": final["correct_state_retrieval_accuracy"] >= 0.80,
        "positive_correct_state_margin": final["correct_state_margin"] > 0,
        "effect_stronger_inside_mask": final["state_effect_inside_outside_ratio"] > 1.0,
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    report = {
        "status": status,
        "purpose": "one-pair transition-distribution Go/No-Go; not generalization",
        "context": "g00 intact clean latent at timestep 14",
        "targets": [records[index]["episode_id"] for index in pair],
        "steps": STEPS,
        "initial": initial,
        "final": final,
        "relative_loss_reduction": reduction,
        "acceptance": acceptance,
        "elapsed_seconds": time.perf_counter() - started,
        "curve": curve,
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save_spatial_adapter_checkpoint(
        OUTPUT / "transition_pair_adapter.pt", adapter,
        extra={"status": status, "purpose": report["purpose"], "metrics": final})
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
