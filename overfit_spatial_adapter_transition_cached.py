"""Transition Go/No-Go through the exact cached single-frame OasisEngine path."""
from __future__ import annotations

import json
import os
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


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter"
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_TRANSITION_OUTPUT",
    "outputs/spatial_adapter_transition_cached")
INPUT_CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_TRANSITION_INPUT",
    "outputs/spatial_state_adapter/spatial_adapter_best.pt")
STEPS = int(os.environ.get("SPATIAL_ADAPTER_TRANSITION_STEPS", "200"))
LEARNING_RATE = float(os.environ.get(
    "SPATIAL_ADAPTER_TRANSITION_LR", "0.001"))
INITIAL_GATE_SCALE = float(os.environ.get(
    "SPATIAL_ADAPTER_TRANSITION_GATE_SCALE", "1.0"))
TIMESTEP_MODE = os.environ.get(
    "SPATIAL_ADAPTER_TIMESTEP_MODE", "uniform_random")
if TIMESTEP_MODE == "exact_ddim10":
    EVAL_TIMESTEPS = tuple(range(99, 1000, 100))
elif TIMESTEP_MODE == "uniform_random":
    EVAL_TIMESTEPS = (100, 300, 500, 700, 900)
else:
    raise ValueError(f"unknown timestep mode: {TIMESTEP_MODE}")


@torch.inference_mode()
def evaluate(engine, adapter, targets, states, patch_masks, latent_masks, generator_seed):
    generator = torch.Generator(device=engine.device).manual_seed(generator_seed)
    correct_losses, swapped_losses = [], []
    inside_effects, outside_effects = [], []
    hits = 0
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    for timestep in EVAL_TIMESTEPS:
        for item in range(2):
            x0 = targets[item:item + 1]
            t = torch.tensor([[timestep]], device=engine.device)
            noisy, target = current_diffusion(x0, t, engine.alphas_cumprod, generator)
            correct = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=states[item:item + 1],
                spatial_mask=patch_masks[item:item + 1])
            swapped = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=states[1 - item:2 - item],
                spatial_mask=patch_masks[item:item + 1])
            correct_region = region_losses(
                (correct - target).square(), latent_masks[item:item + 1])[0]
            swapped_region = region_losses(
                (swapped - target).square(), latent_masks[item:item + 1])[0]
            c = float(correct_region.cpu())
            s = float(swapped_region.cpu())
            correct_losses.append(c)
            swapped_losses.append(s)
            hits += int(c < s)
            effect = (correct - swapped).square()
            inside_effects.append(float(region_losses(
                effect, latent_masks[item:item + 1])[0].cpu()))
            outside_effects.append(float(region_losses(
                effect, 1.0 - latent_masks[item:item + 1])[0].cpu()))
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
    cache = torch.load(SOURCE / "canonical_latents.pt", weights_only=True)
    records = [json.loads(line) for line in
               (SOURCE / "canonical_manifest.jsonl").read_text().splitlines() if line]
    scenarios = {
        record["scenario"]: index for index, record in enumerate(records)
        if record["group_id"] == "g00"
    }
    pair = [scenarios["break_revisit"], scenarios["no_attack_revisit"]]
    prompt = records[scenarios["no_attack_revisit"]]["rgb_path"]

    engine = OasisEngine(context_frames=8, ddim_steps=10,
                         window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    adapter = engine.install_spatial_state_adapter(INPUT_CHECKPOINT)
    with torch.no_grad():
        adapter.gate.mul_(INITIAL_GATE_SCALE)
    adapter.train()
    engine.base_seed = 7120715
    engine.reset(prompt)  # no-grad prompt K/V cache, identical to inference
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator(device=engine.device).manual_seed(20260716)

    targets = cache["latents"][pair][:, None].to(engine.device)
    states = cache["states"][pair][:, None].to(engine.device)
    patch_masks = cache["patch_masks"][pair][:, None].to(engine.device)
    latent_masks = cache["latent_masks"][pair][:, None].to(engine.device)
    initial = evaluate(
        engine, adapter, targets, states, patch_masks, latent_masks, 7120716)
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    curve = []
    started = time.perf_counter()

    for step in range(1, STEPS + 1):
        item = (step - 1) % 2
        x0 = targets[item:item + 1]
        if TIMESTEP_MODE == "exact_ddim10":
            schedule_index = int(torch.randint(
                1, engine.ddim_steps + 1, (1,), device=engine.device,
                generator=generator).item())
            current_t = torch.tensor(
                [[int(engine.noise_range[schedule_index].item())]],
                device=engine.device)
        else:
            current_t = torch.randint(
                50, 951, (1, 1), device=engine.device, generator=generator)
        noisy, target = current_diffusion(
            x0, current_t, engine.alphas_cumprod, generator)
        optimizer.zero_grad(set_to_none=True)
        prediction = engine._forward_one(
            noisy, int(current_t.item()), action, position,
            spatial_state=states[item:item + 1],
            spatial_mask=patch_masks[item:item + 1])
        reconstruction = weighted_loss(
            prediction, target, latent_masks[item:item + 1])
        rank_loss = torch.zeros((), device=engine.device)
        if step % 4 == 0:
            alternative = engine._forward_one(
                noisy, int(current_t.item()), action, position,
                spatial_state=states[1 - item:2 - item],
                spatial_mask=patch_masks[item:item + 1])
            correct_region = region_losses(
                (prediction - target).square(), latent_masks[item:item + 1])
            alternative_region = region_losses(
                (alternative - target).square(), latent_masks[item:item + 1])
            rank_loss = torch.relu(
                0.005 + correct_region - alternative_region).mean()
        loss = reconstruction + 0.25 * rank_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite cached transition loss at step {step}")
        loss.backward()
        gradient_norm, gradient_max, gradient_scale = safe_grad_norm_and_clip(adapter)
        if any(parameter.grad is not None for parameter in engine.model.parameters()):
            raise RuntimeError("frozen OASIS received gradients")
        optimizer.step()
        if step == 1 or step % 20 == 0:
            record = {
                "step": step,
                "target": records[pair[item]]["target_state_class"],
                "loss": float(loss.detach().cpu()),
                "reconstruction_loss": float(reconstruction.detach().cpu()),
                "rank_loss": float(rank_loss.detach().cpu()),
                "gradient_norm_before_clip": gradient_norm,
                "gradient_max_abs_before_clip": gradient_max,
                "gradient_clip_scale": gradient_scale,
                "gate": float(adapter.gate.detach().cpu()),
            }
            curve.append(record)
            print(json.dumps(record), flush=True)

    torch.mps.synchronize()
    final = evaluate(
        engine, adapter, targets, states, patch_masks, latent_masks, 7120716)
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
        "purpose": "one-pair cached transition Go/No-Go; not generalization",
        "path": "OasisEngine no-grad intact prompt K/V + differentiable current-frame query",
        "prompt": prompt,
        "targets": [records[index]["episode_id"] for index in pair],
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "initial_gate_scale": INITIAL_GATE_SCALE,
        "timestep_mode": TIMESTEP_MODE,
        "evaluation_timesteps": list(EVAL_TIMESTEPS),
        "initial": initial,
        "final": final,
        "relative_loss_reduction": reduction,
        "acceptance": acceptance,
        "elapsed_seconds": time.perf_counter() - started,
        "curve": curve,
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save_spatial_adapter_checkpoint(
        OUTPUT / "transition_cached_adapter.pt", adapter,
        extra={"status": status, "purpose": report["purpose"], "metrics": final})
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
