"""Go/No-Go probe: backpropagate through frozen OASIS into the spatial adapter."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from dit import DiT_models
from spatial_state_adapter import GatedSpatialStateAdapter
from utils import sigmoid_beta_schedule


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/spatial_state_adapter"
CHECKPOINT = ROOT / "oasis500m.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory() -> dict[str, int] | None:
    if not torch.backends.mps.is_available():
        return None
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
        "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
    }


def grad_sum(parameters) -> float:
    values = [p.grad.detach().abs().sum().float().cpu() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum()) if values else 0.0


def make_diffusion_example(x0, timestep, alpha_cumprod, generator):
    t = torch.tensor([[timestep]], device=x0.device, dtype=torch.long)
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    alpha = alpha_cumprod[timestep].reshape(1, 1, 1, 1, 1)
    x_t = alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise
    v_target = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * x0
    return t, x_t, v_target


def weighted_v_loss(prediction, target, mask):
    weight = 1.0 + 4.0 * mask[:, :, None]
    error = (prediction - target).square()
    return (error * weight).sum() / (weight.sum() * error.shape[2])


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("this local-hardware probe requires MPS")
    device = torch.device("mps")
    cache = torch.load(OUTPUT / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (OUTPUT / "canonical_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    sample_index = next(
        i for i, record in enumerate(records)
        if record["split"] == "train" and record["scenario"] == "break_revisit"
    )

    loaded_started = time.perf_counter()
    model = DiT_models["DiT-S/2"]()
    state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state_dict, strict=False)
    del state_dict
    real_missing = [key for key in incompatible.missing_keys if not key.endswith("rotary_emb.freqs")]
    if real_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"OASIS checkpoint mismatch: missing={real_missing[:3]}, "
            f"unexpected={incompatible.unexpected_keys[:3]}"
        )
    model.requires_grad_(False).eval().to(device)
    adapter = GatedSpatialStateAdapter(64, 1024, bottleneck=128).train().to(device)
    # PyTorch 2.12.1 MPS can produce a spurious LayerNorm scale gradient when
    # an exactly-zero scalar gates the LayerNorm output (CPU correctly gives
    # zero). Warm the scalar gate for one step with the state network frozen,
    # then unfreeze it. This also makes the intended zero-gate curriculum
    # explicit instead of relying on backend algebraic cancellation.
    adapter.state_net.requires_grad_(False)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=0.0)
    alpha_cumprod = torch.cumprod(
        1.0 - sigmoid_beta_schedule(1000).float().to(device), dim=0
    )
    generator = torch.Generator(device=device).manual_seed(20260713)
    load_seconds = time.perf_counter() - loaded_started
    memory_after_load = memory()

    x0 = cache["latents"][sample_index][None, None].to(device)
    action = cache["actions"][sample_index][None, None].to(device)
    state = cache["states"][sample_index][None, None].to(device)
    patch_mask = cache["patch_masks"][sample_index][None, None].to(device)
    latent_mask = cache["latent_masks"][sample_index][None, None].to(device)

    timestep, x_t, target = make_diffusion_example(x0, 500, alpha_cumprod, generator)
    with torch.inference_mode():
        baseline = model(x_t, timestep, action)
        zero_residual = adapter(state, patch_mask)
        neutral = model(x_t, timestep, action, spatial_residual=zero_residual)
    neutral_equal = torch.equal(baseline, neutral)
    neutral_max_abs = float((baseline - neutral).abs().max().cpu())
    if not neutral_equal:
        raise RuntimeError(f"zero-gate pretrained neutrality failed: max_abs={neutral_max_abs}")
    del baseline, neutral, zero_residual

    optimizer.zero_grad(set_to_none=True)
    step1_started = time.perf_counter()
    prediction = model(x_t, timestep, action, spatial_residual=adapter(state, patch_mask))
    loss1 = weighted_v_loss(prediction, target, latent_mask)
    loss1.backward()
    if device.type == "mps":
        torch.mps.synchronize()
    step1_seconds = time.perf_counter() - step1_started
    gate_grad_step1 = float(adapter.gate.grad.detach().abs().cpu())
    net_grad_step1 = grad_sum(adapter.state_net.parameters())
    frozen_grad_step1 = grad_sum(model.parameters())
    if not (gate_grad_step1 > 0 and net_grad_step1 == 0 and frozen_grad_step1 == 0):
        raise RuntimeError(
            "first-step gradient invariant failed: "
            f"gate={gate_grad_step1}, net={net_grad_step1}, frozen={frozen_grad_step1}"
        )
    optimizer.step()
    gate_after_step1 = float(adapter.gate.detach().cpu())
    memory_after_step1 = memory()
    adapter.state_net.requires_grad_(True)
    del prediction, loss1, x_t, target, timestep

    optimizer.zero_grad(set_to_none=True)
    timestep, x_t, target = make_diffusion_example(x0, 350, alpha_cumprod, generator)
    step2_started = time.perf_counter()
    prediction = model(x_t, timestep, action, spatial_residual=adapter(state, patch_mask))
    loss2 = weighted_v_loss(prediction, target, latent_mask)
    loss2.backward()
    if device.type == "mps":
        torch.mps.synchronize()
    step2_seconds = time.perf_counter() - step2_started
    gate_grad_step2 = float(adapter.gate.grad.detach().abs().cpu())
    net_grad_step2 = grad_sum(adapter.state_net.parameters())
    frozen_grad_step2 = grad_sum(model.parameters())
    if not (gate_grad_step2 > 0 and net_grad_step2 > 0 and frozen_grad_step2 == 0):
        raise RuntimeError(
            "second-step gradient invariant failed: "
            f"gate={gate_grad_step2}, net={net_grad_step2}, frozen={frozen_grad_step2}"
        )
    optimizer.step()
    memory_after_step2 = memory()

    report = {
        "status": "PASS",
        "device": str(device),
        "precision": "float32",
        "sample_index": sample_index,
        "episode_id": records[sample_index]["episode_id"],
        "adapter_parameters": sum(p.numel() for p in adapter.parameters()),
        "frozen_dit_parameters": sum(p.numel() for p in model.parameters()),
        "zero_gate_pretrained_bitwise_neutral": neutral_equal,
        "zero_gate_pretrained_max_abs_difference": neutral_max_abs,
        "gate_grad_step1": gate_grad_step1,
        "state_net_grad_step1": net_grad_step1,
        "frozen_dit_grad_step1": frozen_grad_step1,
        "gate_after_step1": gate_after_step1,
        "mps_zero_gate_workaround": "state_net frozen for the first gate-only optimizer step, then unfrozen",
        "gate_grad_step2": gate_grad_step2,
        "state_net_grad_step2": net_grad_step2,
        "frozen_dit_grad_step2": frozen_grad_step2,
        "loss_step2": float(loss2.detach().cpu()),
        "load_seconds": load_seconds,
        "backward_step1_seconds": step1_seconds,
        "backward_step2_seconds": step2_seconds,
        "memory_after_load": memory_after_load,
        "memory_after_step1": memory_after_step1,
        "memory_after_step2": memory_after_step2,
        "oasis_checkpoint_sha256": sha256(CHECKPOINT),
    }
    (OUTPUT / "training_probe.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
