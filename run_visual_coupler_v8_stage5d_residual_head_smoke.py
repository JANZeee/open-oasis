"""Run the locked Train-only decoder-aware residual-head overfit smoke."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5d_residual_head_smoke"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5D_RESIDUAL_HEAD_SMOKE_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json"
PAIR_ID = "v7_t00_right_tick288"
SEED = 2026072901
WIDTH = 32
UPDATES = 96
LEARNING_RATE = 0.02
MAX_DELTA = 2.5


class DecoderAwareLocalResidualHead(nn.Module):
    """Predict a strictly local bounded correction from Sparse latent context."""

    def __init__(self, channels: int = 16, width: int = WIDTH):
        super().__init__()
        self.channels = int(channels)
        self.width = int(width)
        self.input = nn.Conv2d(self.channels + 1, self.width, 3, padding=1)
        self.context = nn.Conv2d(
            self.width, self.width, 3, padding=1, groups=self.width)
        self.output = nn.Conv2d(self.width, self.channels, 1)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
            self, latent: torch.Tensor,
            support: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 5:
            raise ValueError("latent must be [B,T,C,H,W]")
        if support.ndim != 4 or support.shape != (
                latent.shape[0], latent.shape[1],
                latent.shape[3], latent.shape[4]):
            raise ValueError("support must be [B,T,H,W]")
        batch, time, channels, height, width = latent.shape
        flat = latent.reshape(batch * time, channels, height, width)
        mask = support.reshape(batch * time, 1, height, width).to(
            device=latent.device, dtype=latent.dtype)
        hidden = F.silu(self.input(torch.cat([flat, mask], dim=1)))
        hidden = F.silu(hidden + self.context(hidden))
        raw = self.output(hidden)
        delta = (
            MAX_DELTA * torch.tanh(self.gate)
            * torch.tanh(raw) * mask)
        return delta.reshape(batch, time, channels, height, width)


def loss_and_parts(
        engine, head: DecoderAwareLocalResidualHead,
        sparse: torch.Tensor, support: torch.Tensor,
        target_rgb: torch.Tensor, sparse_rgb: torch.Tensor,
        masks: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict, torch.Tensor]:
    delta = head(sparse, support)
    decoded = stage5c.decode_tensor(engine, sparse + delta)
    roi = stage5c.masked_rgb_l1(decoded, target_rgb, masks["roi"])
    boundary = stage5c.masked_rgb_l1(
        decoded, target_rgb, masks["boundary"])
    outside = stage5c.masked_rgb_l1(
        decoded, sparse_rgb, masks["outside"])
    support_5d = support[:, :, None]
    delta_l2 = (
        (delta.square() * support_5d).sum()
        / (support_5d.sum() * delta.shape[2]).clamp_min(1.0))
    loss = (
        stage5c.LOSS_WEIGHTS["roi"] * roi
        + stage5c.LOSS_WEIGHTS["boundary"] * boundary
        + stage5c.LOSS_WEIGHTS["outside_preservation"] * outside
        + stage5c.LOSS_WEIGHTS["delta_l2"] * delta_l2)
    return loss, {
        "objective": float(loss.detach().cpu()),
        "roi_l1": float(roi.detach().cpu()),
        "boundary_l1": float(boundary.detach().cpu()),
        "outside_preservation_l1": float(outside.detach().cpu()),
        "delta_l2": float(delta_l2.detach().cpu()),
    }, delta


def write_contact(
        path: Path, target: np.ndarray, sparse: np.ndarray,
        feather: np.ndarray, learned: np.ndarray) -> None:
    images = (target, sparse, feather, learned)
    labels = (
        "destroyed Minecraft target", "Sparse input",
        "Stage-5B feather", "Stage-5D learned residual")
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (width * len(images), height + header), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for index, (label, array) in enumerate(zip(labels, images)):
        x = index * width
        canvas.paste(Image.fromarray(array), (x, header))
        draw.text((x + 8, 12), label, font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5C_DECODER_ORACLE":
        raise RuntimeError("Stage 5D requires the accepted Stage-5C oracle")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5D output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    payload = stage5a.payload_for_index(
        cache, records, pairs[PAIR_ID]["destroyed"], engine.device)
    sparse = stage5a.sparse_rollout(
        engine, payload, SEED).detach()
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest").detach()
    target_array = stage5a.load_rgb(payload["target_path"])
    target_rgb = torch.from_numpy(
        target_array.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb_tensor = stage5c.decode_tensor(engine, sparse).detach()
    masks = stage5c.pixel_masks(payload, engine.device)

    head = DecoderAwareLocalResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters

    zero_support = torch.zeros_like(support)
    with torch.no_grad():
        zero_gate_delta = head(sparse, support)
        if not torch.equal(zero_gate_delta, torch.zeros_like(zero_gate_delta)):
            raise RuntimeError("pre-train zero-gate neutrality failed")
        head.gate.fill_(0.5)
        zero_support_delta = head(sparse, zero_support)
        if not torch.equal(
                zero_support_delta, torch.zeros_like(zero_support_delta)):
            raise RuntimeError("pre-train zero-support neutrality failed")
        head.gate.zero_()

    optimizer = torch.optim.Adam(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial_parts, _ = loss_and_parts(
            engine, head, sparse, support, target_rgb,
            sparse_rgb_tensor, masks)
    curve.append({"update": 0, **initial_parts})
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = loss_and_parts(
            engine, head, sparse, support, target_rgb,
            sparse_rgb_tensor, masks)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite residual loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters()
            if parameter.grad is not None
        ]
        if not gradients or any(not torch.isfinite(value).all()
                                for value in gradients):
            raise RuntimeError(f"invalid residual gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = loss_and_parts(
                engine, head, sparse, support, target_rgb,
                sparse_rgb_tensor, masks)
        curve.append({
            "update": update,
            **parts,
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 24 == 0:
            print(json.dumps({
                "phase": "residual_head_smoke",
                "update": update,
                "objective": parts["objective"],
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    head.eval()
    with torch.no_grad():
        learned_delta = head(sparse, support)
        learned_latent = sparse + learned_delta
        learned_rgb = stage5a.decode_rgb(engine, learned_latent)
        sparse_rgb = stage5a.decode_rgb(engine, sparse)
        feather_alpha = stage5c.feather_alpha(payload)
        feather_latent = (
            sparse + feather_alpha[:, :, None]
            * (payload["target"] - sparse))
        feather_rgb = stage5a.decode_rgb(engine, feather_latent)
        maximum_delta_inside = float(learned_delta.abs().max().cpu())
        maximum_delta_outside = float(
            (learned_delta * (1.0 - support[:, :, None])).abs().max().cpu())
        trained_gate = head.gate.detach().clone()
        head.gate.zero_()
        post_train_zero_gate = torch.equal(
            head(sparse, support), torch.zeros_like(learned_delta))
        head.gate.copy_(trained_gate)
        post_train_zero_support = torch.equal(
            head(sparse, zero_support), torch.zeros_like(learned_delta))

    region = stage5a.regions(payload)
    sparse_metrics = stage5a.metrics(sparse_rgb, target_array, region)
    feather_metrics = stage5a.metrics(feather_rgb, target_array, region)
    learned_metrics = stage5a.metrics(learned_rgb, target_array, region)
    parent_row = next(
        row for row in parent["rows"] if row["pair_id"] == PAIR_ID)
    oracle_metrics = parent_row["optimized"]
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
    objective_reduction = stage5a.relative_improvement(
        curve[0]["objective"], curve[-1]["objective"])

    checks = {
        "roi_improvement_at_least_25pct": roi_gain >= 25.0,
        "boundary_improvement_at_least_10pct": boundary_gain >= 10.0,
        "retains_at_least_35pct_oracle_roi_gain": retained_roi >= 0.35,
        "retains_at_least_35pct_oracle_boundary_gain": (
            retained_boundary >= 0.35),
        "outside_worsening_at_most_1": outside_worsening <= 1.0,
        "objective_reduction_at_least_20pct": objective_reduction >= 20.0,
        "positive_first_gradient": first_gradient_norm is not None
        and first_gradient_norm > 0.0,
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
        "delta_zero_outside_support": maximum_delta_outside == 0.0,
        "delta_bounded": maximum_delta_inside <= MAX_DELTA,
        "pre_train_zero_gate_neutral": True,
        "pre_train_zero_support_neutral": True,
        "post_train_zero_gate_neutral": post_train_zero_gate,
        "post_train_zero_support_neutral": post_train_zero_support,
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
    contact = OUTPUT / "residual_head_contact.png"
    write_contact(
        contact, target_array, sparse_rgb, feather_rgb, learned_rgb)
    checkpoint = OUTPUT / "residual_head_smoke.pt"
    torch.save({
        "format": "visual_coupler_v8_stage5d_residual_head_smoke",
        "pair_id": PAIR_ID,
        "channels": 16,
        "width": WIDTH,
        "max_delta": MAX_DELTA,
        "state_dict": head.state_dict(),
    }, checkpoint)
    report = {
        "status": (
            "PASS_V8_STAGE5D_RESIDUAL_HEAD_SMOKE"
            if passed else "NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "single Train-only pair overfit; no generalization claim; "
            "no Dev/Test access"),
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": SEED,
            "width": WIDTH,
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "max_delta": MAX_DELTA,
            "loss_weights": stage5c.LOSS_WEIGHTS,
        },
        "parameters": {
            "residual_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": combined_parameters,
        },
        "metrics": {
            "sparse": sparse_metrics,
            "feather": feather_metrics,
            "stage5c_oracle": oracle_metrics,
            "learned": learned_metrics,
        },
        "effects": {
            "roi_relative_improvement_vs_sparse_pct": roi_gain,
            "boundary_relative_improvement_vs_sparse_pct": boundary_gain,
            "outside_worsening_vs_sparse": outside_worsening,
            "retained_oracle_roi_gain_fraction": retained_roi,
            "retained_oracle_boundary_gain_fraction": retained_boundary,
            "objective_reduction_pct": objective_reduction,
            "maximum_delta_inside": maximum_delta_inside,
            "maximum_delta_outside": maximum_delta_outside,
            "trained_gate": float(trained_gate.cpu()),
            "first_gradient_norm": first_gradient_norm,
        },
        "curve": curve,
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
            "lock one small multi-sample Train-only residual-head experiment"
            if passed else
            "stop scaling; inspect conditioning or capacity"),
        "claim_boundary": (
            "one-pair overfit learnability smoke only; not scene transfer, "
            "object persistence or deployable generalization"),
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
