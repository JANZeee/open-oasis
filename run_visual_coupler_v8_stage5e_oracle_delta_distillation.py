"""Run the locked one-pair Visual Coupler v8 oracle-delta distillation."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5d_residual_head_smoke as stage5d


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5e_oracle_delta_distillation"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5E_ORACLE_DELTA_DISTILLATION_2026-07-29.md"
)
STAGE5C_REPORT = ROOT / "outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json"
STAGE5D_REPORT = ROOT / "outputs/visual_coupler_v8_stage5d_residual_head_smoke/report.json"
STAGE5D_CHECKPOINT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5d_residual_head_smoke/residual_head_smoke.pt"
)
PAIR_ID = "v7_t00_right_tick288"
SEED = 2026072901
UPDATES = 96
LEARNING_RATE = 0.02
REPRODUCTION_TOLERANCE = 1.0e-4


def reproduce_oracle_delta(
        engine, payload: dict, sparse: torch.Tensor) -> tuple[torch.Tensor, list[dict]]:
    """Re-run the locked Stage-5C optimizer and retain its local delta."""
    target_array = stage5a.load_rgb(payload["target_path"])
    target_rgb = torch.from_numpy(
        target_array.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb = stage5c.decode_tensor(engine, sparse).detach()
    masks = stage5c.pixel_masks(payload, engine.device)
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial, _ = stage5c.objective(
            engine, sparse, target_rgb, sparse_rgb,
            support, masks, raw_delta)
    curve.append({"step": 0, **initial})
    for step in range(1, stage5c.FORMAL_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = stage5c.objective(
            engine, sparse, target_rgb, sparse_rgb,
            support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite oracle loss at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid oracle gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = stage5c.objective(
                engine, sparse, target_rgb, sparse_rgb,
                support, masks, raw_delta)
        curve.append({"step": step, **parts})
    with torch.no_grad():
        delta = (
            stage5c.MAX_DELTA * torch.tanh(raw_delta) * support).detach()
    return delta, curve


def masked_delta_mse(
        prediction: torch.Tensor, target: torch.Tensor,
        support: torch.Tensor) -> torch.Tensor:
    weight = support[:, :, None].to(
        device=prediction.device, dtype=prediction.dtype)
    return (
        ((prediction - target).square() * weight).sum()
        / (weight.sum() * prediction.shape[2]).clamp_min(1.0))


def write_contact(path: Path, samples: tuple[tuple[str, np.ndarray], ...]) -> None:
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (width * len(samples), height + header), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for index, (label, array) in enumerate(samples):
        x = index * width
        canvas.paste(Image.fromarray(array), (x, header))
        draw.text((x + 8, 12), label, font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    stage5c_report = stage5a.read_json(STAGE5C_REPORT)
    stage5d_report = stage5a.read_json(STAGE5D_REPORT)
    if stage5c_report.get("status") != "PASS_V8_STAGE5C_DECODER_ORACLE":
        raise RuntimeError("Stage 5E requires accepted Stage 5C")
    if stage5d_report.get("status") != "NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE":
        raise RuntimeError("Stage 5E requires the locked Stage-5D NO_GO")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5E output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    payload = stage5a.payload_for_index(
        cache, records, pairs[PAIR_ID]["destroyed"], engine.device)
    sparse = stage5a.sparse_rollout(engine, payload, SEED).detach()
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest").detach()
    target_array = stage5a.load_rgb(payload["target_path"])
    region = stage5a.regions(payload)

    # Construct the head at the same point in the seeded Stage-5D procedure.
    head = stage5d.DecoderAwareLocalResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters

    zero_support = torch.zeros_like(support)
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            head(sparse, support), torch.zeros_like(sparse))
        head.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            head(sparse, zero_support), torch.zeros_like(sparse))
        head.gate.zero_()
    if not pre_zero_gate or not pre_zero_support:
        raise RuntimeError("pre-train neutrality failed")

    started = time.perf_counter()
    oracle_delta, oracle_curve = reproduce_oracle_delta(
        engine, payload, sparse)
    with torch.no_grad():
        oracle_rgb = stage5a.decode_rgb(engine, sparse + oracle_delta)
        sparse_rgb = stage5a.decode_rgb(engine, sparse)
    sparse_metrics = stage5a.metrics(sparse_rgb, target_array, region)
    oracle_metrics = stage5a.metrics(oracle_rgb, target_array, region)
    recorded_row = next(
        row for row in stage5c_report["rows"] if row["pair_id"] == PAIR_ID)
    recorded_oracle_metrics = recorded_row["optimized"]
    reproduction_difference = {
        metric: abs(oracle_metrics[metric] - recorded_oracle_metrics[metric])
        for metric in ("roi_mae", "boundary_mae", "outside_mae")
    }
    oracle_reproduced = all(
        value <= REPRODUCTION_TOLERANCE
        for value in reproduction_difference.values())
    if not oracle_reproduced:
        raise RuntimeError(
            f"Stage-5C oracle reproduction failed: {reproduction_difference}")

    optimizer = torch.optim.Adam(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        initial_loss = masked_delta_mse(
            head(sparse, support), oracle_delta, support)
    curve.append({"update": 0, "distillation_mse": float(initial_loss.cpu())})
    first_gradient_norm = None
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(sparse, support)
        loss = masked_delta_mse(prediction, oracle_delta, support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite distillation loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters()
            if parameter.grad is not None
        ]
        if not gradients or any(not torch.isfinite(value).all()
                                for value in gradients):
            raise RuntimeError(f"invalid distillation gradient at {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            updated_loss = masked_delta_mse(
                head(sparse, support), oracle_delta, support)
        curve.append({
            "update": update,
            "distillation_mse": float(updated_loss.cpu()),
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 24 == 0:
            print(json.dumps({
                "phase": "oracle_delta_distillation",
                "update": update,
                "distillation_mse": curve[-1]["distillation_mse"],
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    head.eval()
    with torch.no_grad():
        learned_delta = head(sparse, support)
        learned_rgb = stage5a.decode_rgb(engine, sparse + learned_delta)
        maximum_delta_inside = float(learned_delta.abs().max().cpu())
        maximum_delta_outside = float(
            (learned_delta * (1.0 - support[:, :, None])).abs().max().cpu())
        trained_gate = head.gate.detach().clone()
        head.gate.zero_()
        post_zero_gate = torch.equal(
            head(sparse, support), torch.zeros_like(sparse))
        head.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            head(sparse, zero_support), torch.zeros_like(sparse))
        flat_learned = (learned_delta * support[:, :, None]).reshape(-1)
        flat_oracle = (oracle_delta * support[:, :, None]).reshape(-1)
        cosine_similarity = float(F.cosine_similarity(
            flat_learned[None], flat_oracle[None], dim=1).cpu())

    learned_metrics = stage5a.metrics(learned_rgb, target_array, region)
    roi_gain = stage5a.relative_improvement(
        sparse_metrics["roi_mae"], learned_metrics["roi_mae"])
    boundary_gain = stage5a.relative_improvement(
        sparse_metrics["boundary_mae"], learned_metrics["boundary_mae"])
    oracle_roi_gain = stage5a.relative_improvement(
        sparse_metrics["roi_mae"], oracle_metrics["roi_mae"])
    oracle_boundary_gain = stage5a.relative_improvement(
        sparse_metrics["boundary_mae"], oracle_metrics["boundary_mae"])
    retained_roi = roi_gain / max(oracle_roi_gain, 1.0e-12)
    retained_boundary = boundary_gain / max(oracle_boundary_gain, 1.0e-12)
    outside_worsening = (
        learned_metrics["outside_mae"] - sparse_metrics["outside_mae"])
    mse_reduction = stage5a.relative_improvement(
        curve[0]["distillation_mse"], curve[-1]["distillation_mse"])

    direct_head = stage5d.DecoderAwareLocalResidualHead().to(
        engine.device).eval()
    direct_checkpoint = torch.load(
        STAGE5D_CHECKPOINT, map_location=engine.device, weights_only=True)
    direct_head.load_state_dict(direct_checkpoint["state_dict"], strict=True)
    with torch.no_grad():
        direct_rgb = stage5a.decode_rgb(
            engine, sparse + direct_head(sparse, support))

    checks = {
        "stage5c_oracle_reproduced_within_1e_4": oracle_reproduced,
        "distillation_mse_reduction_at_least_50pct": mse_reduction >= 50.0,
        "roi_improvement_at_least_25pct": roi_gain >= 25.0,
        "boundary_improvement_at_least_10pct": boundary_gain >= 10.0,
        "retains_at_least_35pct_oracle_roi_gain": retained_roi >= 0.35,
        "retains_at_least_35pct_oracle_boundary_gain": (
            retained_boundary >= 0.35),
        "outside_worsening_at_most_1": outside_worsening <= 1.0,
        "positive_first_gradient": first_gradient_norm is not None
        and first_gradient_norm > 0.0,
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
        "delta_zero_outside_support": maximum_delta_outside == 0.0,
        "delta_bounded": maximum_delta_inside <= stage5c.MAX_DELTA,
        "pre_train_zero_gate_neutral": pre_zero_gate,
        "pre_train_zero_support_neutral": pre_zero_support,
        "post_train_zero_gate_neutral": post_zero_gate,
        "post_train_zero_support_neutral": post_zero_support,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": combined_parameters < 1_000_000,
    }
    passed = all(checks.values())
    contact = OUTPUT / "oracle_delta_distillation_contact.png"
    write_contact(contact, (
        ("destroyed Minecraft target", target_array),
        ("Sparse input", sparse_rgb),
        ("Stage-5D direct RGB head", direct_rgb),
        ("Stage-5C decoder oracle", oracle_rgb),
        ("Stage-5E distilled head", learned_rgb),
    ))
    checkpoint = OUTPUT / "oracle_delta_distilled_head.pt"
    torch.save({
        "format": "visual_coupler_v8_stage5e_oracle_delta_distillation",
        "pair_id": PAIR_ID,
        "channels": 16,
        "width": stage5d.WIDTH,
        "max_delta": stage5c.MAX_DELTA,
        "state_dict": head.state_dict(),
    }, checkpoint)
    report = {
        "status": (
            "PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION"
            if passed else "NO_GO_V8_STAGE5E_ORACLE_DELTA_DISTILLATION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "single Train-only pair oracle-delta distillation; "
            "no generalization claim; no Dev/Test access"),
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": SEED,
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "oracle_steps": stage5c.FORMAL_STEPS,
            "oracle_learning_rate": stage5c.LEARNING_RATE,
        },
        "parameters": {
            "residual_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": combined_parameters,
        },
        "metrics": {
            "sparse": sparse_metrics,
            "stage5c_oracle_recorded": recorded_oracle_metrics,
            "stage5c_oracle_reproduced": oracle_metrics,
            "stage5d_direct_rgb_head": stage5d_report["metrics"]["learned"],
            "stage5e_distilled_head": learned_metrics,
        },
        "oracle_reproduction_absolute_difference": reproduction_difference,
        "effects": {
            "distillation_mse_reduction_pct": mse_reduction,
            "final_distillation_mse": curve[-1]["distillation_mse"],
            "delta_cosine_similarity": cosine_similarity,
            "roi_relative_improvement_vs_sparse_pct": roi_gain,
            "boundary_relative_improvement_vs_sparse_pct": boundary_gain,
            "outside_worsening_vs_sparse": outside_worsening,
            "retained_oracle_roi_gain_fraction": retained_roi,
            "retained_oracle_boundary_gain_fraction": retained_boundary,
            "maximum_delta_inside": maximum_delta_inside,
            "maximum_delta_outside": maximum_delta_outside,
            "trained_gate": float(trained_gate.cpu()),
            "first_gradient_norm": first_gradient_norm,
        },
        "oracle_curve": oracle_curve,
        "distillation_curve": curve,
        "checks": checks,
        "oasis_frozen": checks["oasis_frozen"],
        "vae_frozen": checks["vae_frozen"],
        "v7_frozen": checks["v7_frozen"],
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
        },
        "next_action": (
            "lock a small multi-sample Train-only oracle-delta distillation"
            if passed else
            "stop scaling; inspect conditioning or head capacity"),
        "claim_boundary": (
            "one-pair Train overfit with an offline oracle target; not a "
            "deployable, transferred or persistent-object result"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["parameters"],
        "effects": report["effects"],
        "checks": report["checks"],
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
