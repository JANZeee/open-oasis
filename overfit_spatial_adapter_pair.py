"""Two-image overfit gate before any full spatial-adapter training run."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from dit import DiT_models
from spatial_state_adapter import GatedSpatialStateAdapter, save_spatial_adapter_checkpoint
from utils import sigmoid_beta_schedule


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/spatial_state_adapter"
CHECKPOINT = ROOT / "oasis500m.pt"
STEPS = 120
LEARNING_RATE = 1e-3
MASK_WEIGHT = 4.0
EVAL_TIMESTEPS = (100, 300, 500, 700, 900)


def memory() -> dict[str, int]:
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
        "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
    }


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
    return float((error * mask[:, :, None]).sum().cpu() / (mask.sum().cpu() * error.shape[2]))


@torch.inference_mode()
def evaluate(model, adapter, x0, actions, states, patch_masks, latent_masks, alpha_cumprod):
    adapter.eval()
    generator = torch.Generator(device=x0.device).manual_seed(7120713)
    correct_masked, swapped_masked, correct_outside = [], [], []
    effect_inside, effect_outside = [], []
    retrieval_hits = 0
    comparisons = 0
    outside_mask = 1.0 - latent_masks
    swapped_states = states.flip(0)
    for timestep in EVAL_TIMESTEPS:
        timesteps = torch.full((x0.shape[0], 1), timestep, device=x0.device, dtype=torch.long)
        x_t, target = diffusion_example(x0, timesteps, alpha_cumprod, generator)
        correct = model(
            x_t, timesteps, actions,
            spatial_residual=adapter(states, patch_masks),
        )
        swapped = model(
            x_t, timesteps, actions,
            spatial_residual=adapter(swapped_states, patch_masks),
        )
        correct_error = (correct - target).square()
        swapped_error = (swapped - target).square()
        for item in range(x0.shape[0]):
            inside = latent_masks[item:item + 1]
            outside = outside_mask[item:item + 1]
            c_mask = region_mse(correct_error[item:item + 1], inside)
            s_mask = region_mse(swapped_error[item:item + 1], inside)
            correct_masked.append(c_mask)
            swapped_masked.append(s_mask)
            correct_outside.append(region_mse(correct_error[item:item + 1], outside))
            retrieval_hits += int(c_mask < s_mask)
            comparisons += 1
            effect = (correct[item:item + 1] - swapped[item:item + 1]).square()
            effect_inside.append(region_mse(effect, inside))
            effect_outside.append(region_mse(effect, outside))
    adapter.train()
    mean = lambda values: sum(values) / len(values)
    inside = mean(effect_inside)
    outside = mean(effect_outside)
    return {
        "masked_v_loss_correct": mean(correct_masked),
        "masked_v_loss_swapped": mean(swapped_masked),
        "correct_state_margin": mean(swapped_masked) - mean(correct_masked),
        "correct_state_retrieval_accuracy": retrieval_hits / comparisons,
        "outside_v_loss_correct": mean(correct_outside),
        "state_effect_inside_mse": inside,
        "state_effect_outside_mse": outside,
        "state_effect_inside_outside_ratio": inside / max(outside, 1e-12),
        "comparisons": comparisons,
    }


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("pair overfit is configured for the local MPS device")
    device = torch.device("mps")
    cache = torch.load(OUTPUT / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (OUTPUT / "canonical_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    pair = [
        i for i, record in enumerate(records)
        if record["group_id"] == "g00"
        and record["scenario"] in {"break_revisit", "no_attack_revisit"}
    ]
    pair.sort(key=lambda index: records[index]["scenario"])
    if len(pair) != 2:
        raise ValueError(f"expected one g00 counterfactual pair, got {pair}")

    model = DiT_models["DiT-S/2"]()
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=False)
    del state_dict
    real_missing = [key for key in incompatible.missing_keys if not key.endswith("rotary_emb.freqs")]
    if real_missing or incompatible.unexpected_keys:
        raise RuntimeError("OASIS checkpoint keys do not match DiT-S/2")
    model.requires_grad_(False).eval().to(device)
    torch.manual_seed(20260713)
    adapter = GatedSpatialStateAdapter(64, 1024, bottleneck=128).train().to(device)
    adapter.state_net.requires_grad_(False)  # one gate-only MPS-safe warmup step
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    alpha_cumprod = torch.cumprod(
        1.0 - sigmoid_beta_schedule(1000).float().to(device), dim=0
    )
    generator = torch.Generator(device=device).manual_seed(20260713)

    x0 = cache["latents"][pair][:, None].to(device)
    actions = cache["actions"][pair][:, None].to(device)
    states = cache["states"][pair][:, None].to(device)
    patch_masks = cache["patch_masks"][pair][:, None].to(device)
    latent_masks = cache["latent_masks"][pair][:, None].to(device)
    initial = evaluate(
        model, adapter, x0, actions, states, patch_masks, latent_masks, alpha_cumprod
    )

    curve = []
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        timesteps = torch.randint(
            50, 951, (x0.shape[0], 1), device=device, generator=generator
        )
        x_t, target = diffusion_example(x0, timesteps, alpha_cumprod, generator)
        prediction = model(
            x_t, timesteps, actions,
            spatial_residual=adapter(states, patch_masks),
        )
        loss = weighted_loss(prediction, target, latent_masks)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at step {step}")
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0).cpu())
        optimizer.step()
        if step == 1:
            adapter.state_net.requires_grad_(True)
        if step == 1 or step % 10 == 0 or step == STEPS:
            torch.mps.synchronize()
            item = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "gradient_norm_before_clip": gradient_norm,
                "gate": float(adapter.gate.detach().cpu()),
            }
            curve.append(item)
            print(json.dumps(item), flush=True)

    elapsed = time.perf_counter() - started
    final = evaluate(
        model, adapter, x0, actions, states, patch_masks, latent_masks, alpha_cumprod
    )
    reduction = (
        initial["masked_v_loss_correct"] - final["masked_v_loss_correct"]
    ) / initial["masked_v_loss_correct"]
    acceptance = {
        "masked_loss_relative_reduction_at_least_10pct": reduction >= 0.10,
        "correct_state_retrieval_accuracy_at_least_80pct": final["correct_state_retrieval_accuracy"] >= 0.80,
        "positive_correct_state_margin": final["correct_state_margin"] > 0,
        "state_effect_stronger_inside_mask": final["state_effect_inside_outside_ratio"] > 1.0,
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    report = {
        "status": status,
        "purpose": "capacity/conditioning sanity check on one pair; not a generalization result",
        "group_id": "g00",
        "sample_indices": pair,
        "episode_ids": [records[index]["episode_id"] for index in pair],
        "steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "mask_weight": MASK_WEIGHT,
        "timestep_range_inclusive": [50, 950],
        "evaluation_timesteps": list(EVAL_TIMESTEPS),
        "initial": initial,
        "final": final,
        "masked_v_loss_relative_reduction": reduction,
        "acceptance": acceptance,
        "elapsed_seconds": elapsed,
        "steps_per_second": STEPS / elapsed,
        "curve": curve,
        "memory_final": memory(),
        "known_backend_workaround": "PyTorch 2.12.1 MPS state_net frozen for first gate-only step",
    }
    (OUTPUT / "pair_overfit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if status == "PASS":
        save_spatial_adapter_checkpoint(
            OUTPUT / "pair_overfit_adapter.pt", adapter,
            extra={"purpose": report["purpose"], "group_id": "g00", "metrics": final},
        )
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
