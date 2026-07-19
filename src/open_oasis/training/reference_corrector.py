"""Train one tiny shared corrector for the fixed-f02 OASIS background bank.

Only the immediate destroyed reference is optimized.  The destroyed revisit is
the development view and gates the closed-loop run.  Frozen OASIS/VAE weights
and the v5 Visual Coupler are never updated; no sealed blind data is read.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import nn
from torch.nn import functional as F

from open_oasis.evaluation.closed_loop import (
    CHECKPOINT,
    KEY_STAGES,
    ROOT,
    SEED_BASE,
    frame_state_metrics,
    load_fixed_scene,
    region_mae,
)
from open_oasis.evaluation.latent_reference import (
    BASELINE_OUTPUT,
    MAXIMUM_OUTSIDE_EFFECT_MAE,
    MINIMUM_DESTROYED_MAE_REDUCTION,
    REFERENCE_STRENGTH,
    build_reference_bank,
    latent_mask_from_patch,
    run_active,
)
from open_oasis.oasis.engine import SCALING, _load_state_dict_reporting
from open_oasis.oasis.vae import VAE_models
from open_oasis.presentation.video_io import write_video


OUTPUT = ROOT / "outputs/visual_coupler_f02_reference_corrector_pilot"
TRAIN_FRAME_INDEX = 17
DEV_FRAME_INDEX = 30
UPDATES = 32
LEARNING_RATE = 0.005
MINIMUM_DEV_ROI_REDUCTION = 0.03
MAXIMUM_DEV_OUTSIDE_CHANGE = 2.0
OUTSIDE_LOSS_WEIGHT = 0.10
LATENT_REG_WEIGHT = 0.01


class MaskedLatentReferenceCorrector(nn.Module):
    """A 433-parameter local residual shared by all background references."""

    def __init__(self, channels: int = 16):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, latent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = latent.shape
        flat = latent.reshape(batch * time, channels, height, width)
        residual = self.pointwise(F.silu(self.depthwise(flat))).reshape_as(latent)
        weight = mask[:, :, None].to(device=latent.device, dtype=latent.dtype)
        return latent + torch.tanh(self.gate) * weight * residual


def decode(vae: nn.Module, latent: torch.Tensor) -> torch.Tensor:
    value = vae.decode(
        rearrange(latent, "b t c h w -> (b t) (h w) c") / SCALING)
    return ((value + 1.0) / 2.0).clamp(0.0, 1.0)


def pixel_l1(left: torch.Tensor, right: torch.Tensor,
             mask: torch.Tensor) -> torch.Tensor:
    return ((left - right).abs() * mask).sum() / (mask.sum() * 3.0)


def evaluate_reference(corrector, vae, latent, latent_mask, target,
                       pixel_mask, preserve_mask) -> dict:
    with torch.no_grad():
        original = decode(vae, latent)
        corrected = decode(vae, corrector(latent, latent_mask))
        return {
            "minecraft_roi_l1_before": float(
                pixel_l1(original, target, pixel_mask).cpu()),
            "minecraft_roi_l1_after": float(
                pixel_l1(corrected, target, pixel_mask).cpu()),
            "outside_teacher_l1": float(
                pixel_l1(corrected, original, preserve_mask).cpu()),
        }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "single_algorithm_variable": (
            "shared masked 3x3-depthwise/1x1-pointwise latent reference "
            "corrector trained on destroyed_now only"),
        "train_frame_index": TRAIN_FRAME_INDEX,
        "dev_frame_index": DEV_FRAME_INDEX,
        "updates": UPDATES,
        "learning_rate": LEARNING_RATE,
        "minimum_dev_roi_reduction": MINIMUM_DEV_ROI_REDUCTION,
        "maximum_dev_outside_change": MAXIMUM_DEV_OUTSIDE_CHANGE,
        "closed_loop_minimum_destroyed_mae_reduction": (
            MINIMUM_DESTROYED_MAE_REDUCTION),
        "closed_loop_maximum_outside_effect_mae": MAXIMUM_OUTSIDE_EFFECT_MAE,
        "reference_strength_unchanged": REFERENCE_STRENGTH,
        "seed": SEED_BASE,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(SEED_BASE)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED_BASE)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    reference_bank, _ = build_reference_bank()
    scene = load_fixed_scene()
    vae = VAE_models["vit-l-20-shallow-encoder"]()
    _load_state_dict_reporting(vae, ROOT / "vit-l-20.pt", "VAE-corrector")
    vae = vae.to(device).eval().requires_grad_(False)
    corrector = MaskedLatentReferenceCorrector().to(device)
    corrector_parameters = sum(p.numel() for p in corrector.parameters())
    v5_parameters = 160_593
    if v5_parameters + corrector_parameters >= 1_000_000:
        raise RuntimeError("combined Visual Coupler parameter budget exceeded")

    latent_mask = latent_mask_from_patch(scene.patch_mask).to(device)
    zero_mask = torch.zeros_like(latent_mask)
    probe = reference_bank[TRAIN_FRAME_INDEX].to(device)
    with torch.no_grad():
        if not torch.equal(corrector(probe, zero_mask), probe):
            raise RuntimeError("zero-mask corrector neutrality failed")
        if not torch.equal(corrector(probe, latent_mask), probe):
            raise RuntimeError("zero-gate corrector neutrality failed")

    target = torch.from_numpy(scene.gt_destroyed.copy()).to(
        device).permute(2, 0, 1)[None].float() / 255.0
    pixel_mask = torch.from_numpy(
        scene.pixel_mask.astype(np.float32)).to(device)[None, None]
    expanded = cv2.dilate(
        scene.pixel_mask.astype(np.uint8), np.ones((31, 31), np.uint8),
        iterations=1).astype(bool)
    preserve_mask = torch.from_numpy((~expanded).astype(np.float32)).to(
        device)[None, None]
    train_latent = reference_bank[TRAIN_FRAME_INDEX].to(device)
    dev_latent = reference_bank[DEV_FRAME_INDEX].to(device)
    optimizer = torch.optim.AdamW(
        corrector.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        original_rgb = decode(vae, train_latent)
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        corrected_latent = corrector(train_latent, latent_mask)
        corrected_rgb = decode(vae, corrected_latent)
        inside = pixel_l1(corrected_rgb, target, pixel_mask)
        outside = pixel_l1(corrected_rgb, original_rgb, preserve_mask)
        latent_reg = (corrected_latent - train_latent).square().mean()
        loss = (inside + OUTSIDE_LOSS_WEIGHT * outside
                + LATENT_REG_WEIGHT * latent_reg)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            corrector.parameters(), 1.0).detach().cpu())
        if any(parameter.grad is not None for parameter in vae.parameters()):
            raise RuntimeError("frozen VAE received gradients")
        optimizer.step()
        curve.append({
            "update": update,
            "loss": float(loss.detach().cpu()),
            "inside_l1": float(inside.detach().cpu()),
            "outside_l1": float(outside.detach().cpu()),
            "latent_reg": float(latent_reg.detach().cpu()),
            "gradient_norm_before_clip": grad_norm,
            "gate": float(corrector.gate.detach().cpu()),
        })
        if update in {1, 8, 16, 24, 32}:
            print(json.dumps(curve[-1]), flush=True)

    corrector.eval()
    train_eval = evaluate_reference(
        corrector, vae, train_latent, latent_mask, target, pixel_mask,
        preserve_mask)
    dev_eval = evaluate_reference(
        corrector, vae, dev_latent, latent_mask, target, pixel_mask,
        preserve_mask)
    dev_reduction = (
        dev_eval["minecraft_roi_l1_before"]
        - dev_eval["minecraft_roi_l1_after"]
    ) / dev_eval["minecraft_roi_l1_before"]
    dev_checks = {
        "dev_roi_reduction_at_least_preregistered": (
            dev_reduction >= MINIMUM_DEV_ROI_REDUCTION),
        "dev_outside_change_at_most_preregistered": (
            dev_eval["outside_teacher_l1"] <= MAXIMUM_DEV_OUTSIDE_CHANGE),
        "zero_gate_and_zero_mask_neutral": True,
    }
    checkpoint = OUTPUT / "reference_corrector.pt"
    torch.save({
        "format": "state_spine_visual_coupler_reference_corrector_v1",
        "parameters": corrector_parameters,
        "state_dict": corrector.state_dict(),
        "preregistration": preregistration,
    }, checkpoint)
    del vae
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    report = {
        "status": "NO_GO_DEV",
        "scope": "fixed f02; train destroyed_now, dev destroyed_revisit",
        "preregistration": preregistration,
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "v5_visual_coupler_parameters": v5_parameters,
            "reference_corrector_parameters": corrector_parameters,
            "combined_parameters": v5_parameters + corrector_parameters,
            "under_one_million": (
                v5_parameters + corrector_parameters < 1_000_000),
        },
        "training": {
            "seconds": time.perf_counter() - started,
            "train": train_eval,
            "dev": dev_eval,
            "dev_roi_reduction": dev_reduction,
            "checks": dev_checks,
            "curve": curve,
        },
        "closed_loop": None,
        "formal_holdout_accessed": False,
    }
    if all(dev_checks.values()):
        corrector = corrector.to(device).eval()

        @torch.no_grad()
        def transform(reference, mask):
            return corrector(
                reference.to(device), mask.to(device)).detach().cpu()

        result = run_active(reference_bank, reference_transform=transform)
        baseline_report = json.loads(
            (BASELINE_OUTPUT / "metrics.json").read_text(encoding="utf-8"))
        baseline_visual = baseline_report["per_episode"]["active"][0]["visual"]
        baseline_mean = mean(
            baseline_visual[stage]["destroyed_roi_mae"]
            for stage in ("destroyed_now", "destroyed_revisit"))
        current_mean = mean(
            result["visual"][stage]["destroyed_roi_mae"]
            for stage in ("destroyed_now", "destroyed_revisit"))
        reduction = (baseline_mean - current_mean) / baseline_mean
        outside_effect = {}
        for stage in KEY_STAGES:
            baseline = np.asarray(Image.open(
                BASELINE_OUTPUT / f"active_{stage}_world.png").convert("RGB"))
            outside_effect[stage] = region_mae(
                result["keyframes"][stage], baseline, ~expanded)
        maximum_destroyed_outside = max(
            outside_effect["destroyed_now"],
            outside_effect["destroyed_revisit"])
        intact_equal = all(np.array_equal(
            result["keyframes"][stage], np.asarray(Image.open(
                BASELINE_OUTPUT / f"active_{stage}_world.png").convert("RGB")))
            for stage in ("initial", "intact_revisit"))
        spine = result["state_spine"]
        closed_checks = {
            "destroyed_mae_reduction_at_least_preregistered": (
                reduction >= MINIMUM_DESTROYED_MAE_REDUCTION),
            "outside_effect_at_most_preregistered": (
                maximum_destroyed_outside <= MAXIMUM_OUTSIDE_EFFECT_MAE),
            "intact_path_bitwise_unchanged": intact_equal,
            "state_spine_pass": all(spine[key] for key in (
                "destroyed", "inventory_exactly_one",
                "destroyed_event_exactly_once", "state_version_correct")),
            "presentation_isolation": result["presentation_isolation"],
        }
        report["closed_loop"] = {
            "baseline_destroyed_roi_mae_mean": baseline_mean,
            "current_destroyed_roi_mae_mean": current_mean,
            "relative_destroyed_mae_reduction": reduction,
            "visual": result["visual"],
            "outside_effect_vs_v5": outside_effect,
            "maximum_destroyed_outside_effect": maximum_destroyed_outside,
            "oasis_seconds_per_frame_mean": result["oasis_seconds_mean"],
            "state_spine": spine,
            "checks": closed_checks,
        }
        report["status"] = (
            "PASS_PILOT" if all(closed_checks.values()) else "NO_GO_CLOSED_LOOP")
        for stage, frame in result["keyframes"].items():
            Image.fromarray(frame).save(
                OUTPUT / f"corrected_reference_{stage}_world.png")
        write_video(
            OUTPUT / "corrected_reference_world.mp4",
            np.stack(result["world_frames"]), fps=8)
        write_video(
            OUTPUT / "demo_corrected_reference_visual_coupler.mp4",
            np.stack(result["presentation_frames"]), fps=8)
        del result["engine"]

    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "train": train_eval,
        "dev": dev_eval,
        "dev_roi_reduction": dev_reduction,
        "closed_loop": report["closed_loop"],
    }, indent=2))


if __name__ == "__main__":
    main()
