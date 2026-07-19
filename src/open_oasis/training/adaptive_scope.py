"""Learn one bounded adaptive support mask for fixed-f02 de-occlusion.

The State Spine tombstone remains the exact authoritative mask.  This tiny
module may extend the latent-reference projection by at most two 18x32 latent
cells, and only where the current OASIS estimate disagrees with the clean
OASIS background reference.  Seeds 2026071500/1501 are training data; the
unseen ordinary seed 2026071502 is evaluated once after the checkpoint is
fixed.  No sealed blind data is read.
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
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F

from open_oasis.state_spine.runtime import ProxyBridgeRuntime
from open_oasis.evaluation.closed_loop import (
    KEY_STAGES,
    ROOT,
    create_engine,
    load_fixed_scene,
    projected_patch_mask,
    region_mae,
    run_episode,
    trajectory,
)
from open_oasis.evaluation.latent_reference import (
    MAXIMUM_OUTSIDE_EFFECT_MAE,
    MINIMUM_DESTROYED_MAE_REDUCTION,
    REFERENCE_STRENGTH,
    build_reference_bank,
    latent_mask_from_patch,
    run_active,
)
from open_oasis.oasis.engine import SCALING, _load_state_dict_reporting
from open_oasis.training.reference_corrector import (
    MaskedLatentReferenceCorrector,
)
from open_oasis.oasis.vae import VAE_models
from open_oasis.presentation.video_io import write_video


OUTPUT = ROOT / "outputs/visual_coupler_f02_adaptive_scope_seed_2026071502"
CORRECTOR_CHECKPOINT = (
    ROOT / "reproduction/fixed_f02/checkpoints/reference_corrector.pt")
TRAIN_SEEDS = (2026071500, 2026071501)
EVAL_SEED = 2026071502
DESTROYED_STAGES = ("destroyed_now", "destroyed_revisit")
STAGE_INDEX = {stage: index for index, (stage, _) in enumerate(trajectory())}
UPDATES = 32
LEARNING_RATE = 0.01
EVALUATION_REGION_DILATION = 91
MINIMUM_TRAIN_REGION_REDUCTION = 0.05
MAXIMUM_TRAIN_OUTSIDE_CHANGE = 2.0
HIGH_ERROR_THRESHOLD = 32
HIGH_ERROR_COMPONENT_MAX = 600
OUTSIDE_LOSS_WEIGHT = 0.10
AREA_LOSS_WEIGHT = 0.002
V5_PARAMETERS = 160_593


class BoundedAdaptiveReferenceScope(nn.Module):
    """225 parameters; exact tombstone plus learned <=2-cell support.

    The learned input is deliberately limited to geometry and a local
    disagreement signal.  It cannot move the authoritative tombstone and it
    cannot affect pixels beyond the 5x5 max-pooled latent support.
    """

    def __init__(self, hidden: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(2, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, 1, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.constant_(self.conv2.bias, -2.2)

    def forward(self, current: torch.Tensor, reference: torch.Tensor,
                exact_mask: torch.Tensor) -> torch.Tensor:
        batch, time, _, height, width = current.shape
        exact = exact_mask.reshape(batch * time, 1, height, width)
        disagreement = (reference - current).abs().mean(
            dim=2, keepdim=True).reshape(batch * time, 1, height, width)
        scale = disagreement.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        features = torch.cat((exact, (disagreement / scale).clamp_max(5.0)), dim=1)
        learned = torch.sigmoid(self.conv2(F.silu(self.conv1(features))))
        bounded = F.max_pool2d(exact, 5, stride=1, padding=2)
        support = exact + (bounded - exact).clamp_min(0.0) * learned
        return support.reshape(batch, time, 1, height, width).clamp(0.0, 1.0)


def decode(vae: nn.Module, latent: torch.Tensor) -> torch.Tensor:
    value = vae.decode(
        latent.permute(0, 1, 3, 4, 2).reshape(
            -1, latent.shape[-2] * latent.shape[-1], latent.shape[2]) / SCALING)
    return ((value + 1.0) / 2.0).clamp(0.0, 1.0)


def pixel_l1(left: torch.Tensor, right: torch.Tensor,
             mask: torch.Tensor) -> torch.Tensor:
    return ((left - right).abs() * mask).sum() / (mask.sum() * 3.0)


def projected_latent(current: torch.Tensor, reference: torch.Tensor,
                     support: torch.Tensor) -> torch.Tensor:
    return current + REFERENCE_STRENGTH * support * (reference - current)


def stage_masks(scene) -> dict[str, torch.Tensor]:
    spine = ProxyBridgeRuntime(target_block=2, selected_hotbar_slot=4)
    result = {}
    for stage, action in trajectory():
        transition = spine.step(action)
        if stage in DESTROYED_STAGES:
            patch = projected_patch_mask(scene, transition.snapshot)
            result[stage] = latent_mask_from_patch(patch)
    return result


@torch.no_grad()
def corrected_reference(corrector, reference, exact_mask, device):
    return corrector(
        reference.to(device), exact_mask.to(device)).detach()


def collect_training_samples(scene, corrector, device):
    masks = stage_masks(scene)
    samples = []
    for seed in TRAIN_SEEDS:
        print(f"[adaptive-scope] collect seed={seed}", flush=True)
        reference_bank, _ = build_reference_bank(seed)
        engine, _, _ = create_engine("active")
        episode = run_episode(engine, "active", seed, scene, keep_video=False)
        del engine
        for stage in DESTROYED_STAGES:
            exact = masks[stage].to(device)
            reference = corrected_reference(
                corrector, reference_bank[STAGE_INDEX[stage]], exact, device)
            samples.append({
                "seed": seed,
                "stage": stage,
                "current": episode["keylatents"][stage].to(device),
                "reference": reference,
                "exact": exact,
            })
        del episode, reference_bank
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return samples


@torch.no_grad()
def evaluate_training_samples(scope, vae, samples, target, region, preserve):
    rows = []
    for sample in samples:
        exact_latent = projected_latent(
            sample["current"], sample["reference"], sample["exact"])
        support = scope(
            sample["current"], sample["reference"], sample["exact"])
        adaptive_latent = projected_latent(
            sample["current"], sample["reference"], support)
        exact_rgb = decode(vae, exact_latent)
        adaptive_rgb = decode(vae, adaptive_latent)
        exact_l1 = float(pixel_l1(exact_rgb, target, region).cpu())
        adaptive_l1 = float(pixel_l1(adaptive_rgb, target, region).cpu())
        rows.append({
            "seed": sample["seed"],
            "stage": sample["stage"],
            "region_l1_exact": exact_l1,
            "region_l1_adaptive": adaptive_l1,
            "relative_reduction": (exact_l1 - adaptive_l1) / exact_l1,
            "outside_change_0_255": float(
                pixel_l1(adaptive_rgb, exact_rgb, preserve).cpu() * 255.0),
            "support_mean": float(support.mean().cpu()),
            "exact_mean": float(sample["exact"].mean().cpu()),
        })
    return rows


def largest_high_error_component(frame, target, region) -> int:
    error = np.max(np.abs(
        frame.astype(np.int16) - target.astype(np.int16)), axis=-1)
    binary = ((error >= HIGH_ERROR_THRESHOLD) & region).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def write_comparison_sheet(path: Path, baseline_frames, adaptive_frames):
    # Destroyed half of the 31-frame episode: seed-matched v5 above, adaptive below.
    indexes = list(range(17, 31))
    thumb_size = (192, 108)
    columns = 7
    groups = 2
    canvas = Image.new("RGB", (columns * thumb_size[0], groups * 2 * 126), "white")
    draw = ImageDraw.Draw(canvas)
    for group in range(groups):
        subset = indexes[group * columns:(group + 1) * columns]
        for row, (label, frames) in enumerate((
                ("seed-matched v5", baseline_frames),
                ("adaptive scope", adaptive_frames))):
            y = (group * 2 + row) * 126
            draw.text((3, y + 2), label, fill="black")
            for column, index in enumerate(subset):
                image = Image.fromarray(frames[index]).resize(thumb_size)
                canvas.paste(image, (column * thumb_size[0], y + 18))
                draw.text((column * thumb_size[0] + 3, y + 19), str(index), fill="white")
    canvas.save(path)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "single_algorithm_variable": (
            "225-parameter discrepancy-conditioned reference support, bounded "
            "to at most two latent cells around the exact State Spine tombstone"),
        "train_seeds": list(TRAIN_SEEDS),
        "evaluation_seed": EVAL_SEED,
        "updates": UPDATES,
        "learning_rate": LEARNING_RATE,
        "reference_strength_unchanged": REFERENCE_STRENGTH,
        "minimum_train_region_reduction": MINIMUM_TRAIN_REGION_REDUCTION,
        "maximum_train_outside_change_0_255": MAXIMUM_TRAIN_OUTSIDE_CHANGE,
        "minimum_eval_destroyed_mae_reduction": MINIMUM_DESTROYED_MAE_REDUCTION,
        "maximum_eval_outside_effect_mae": MAXIMUM_OUTSIDE_EFFECT_MAE,
        "high_error_threshold": HIGH_ERROR_THRESHOLD,
        "high_error_component_max": HIGH_ERROR_COMPONENT_MAX,
        "formal_holdout_accessed": False,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(TRAIN_SEEDS[0])
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(TRAIN_SEEDS[0])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    corrector_payload = torch.load(
        CORRECTOR_CHECKPOINT, map_location="cpu", weights_only=True)
    corrector = MaskedLatentReferenceCorrector().to(device).eval()
    corrector.load_state_dict(corrector_payload["state_dict"], strict=True)
    corrector.requires_grad_(False)
    scope = BoundedAdaptiveReferenceScope().to(device)
    scope_parameters = sum(parameter.numel() for parameter in scope.parameters())
    combined_parameters = (
        V5_PARAMETERS + int(corrector_payload["parameters"]) + scope_parameters)
    if combined_parameters >= 1_000_000:
        raise RuntimeError("combined Visual Coupler parameter budget exceeded")

    scene = load_fixed_scene()
    samples = collect_training_samples(scene, corrector, device)
    vae = VAE_models["vit-l-20-shallow-encoder"]()
    _load_state_dict_reporting(vae, ROOT / "vit-l-20.pt", "VAE-adaptive-scope")
    vae = vae.to(device).eval().requires_grad_(False)
    target = torch.from_numpy(scene.gt_destroyed.copy()).to(
        device).permute(2, 0, 1)[None].float() / 255.0
    evaluation_region_np = cv2.dilate(
        scene.pixel_mask.astype(np.uint8),
        np.ones((EVALUATION_REGION_DILATION, EVALUATION_REGION_DILATION), np.uint8),
        iterations=1).astype(bool)
    region = torch.from_numpy(evaluation_region_np.astype(np.float32)).to(
        device)[None, None]
    preserve = torch.from_numpy((~evaluation_region_np).astype(np.float32)).to(
        device)[None, None]

    # The authoritative mask is always retained, even before training.
    zero = torch.zeros_like(samples[0]["exact"])
    with torch.no_grad():
        zero_support = scope(samples[0]["current"], samples[0]["reference"], zero)
        if not torch.equal(zero_support, zero[:, :, None]):
            raise RuntimeError("zero-mask adaptive scope neutrality failed")
        bounded = F.max_pool2d(
            samples[0]["exact"].reshape(1, 1, 18, 32), 5, stride=1, padding=2)
        support = scope(
            samples[0]["current"], samples[0]["reference"], samples[0]["exact"])
        if torch.any(support.reshape_as(bounded) > bounded + 1e-6):
            raise RuntimeError("adaptive scope escaped its two-cell bound")

    optimizer = torch.optim.AdamW(
        scope.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        sample = samples[(update - 1) % len(samples)]
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            exact_latent = projected_latent(
                sample["current"], sample["reference"], sample["exact"])
            exact_rgb = decode(vae, exact_latent)
        support = scope(
            sample["current"], sample["reference"], sample["exact"])
        adaptive_latent = projected_latent(
            sample["current"], sample["reference"], support)
        adaptive_rgb = decode(vae, adaptive_latent)
        inside = pixel_l1(adaptive_rgb, target, region)
        outside = pixel_l1(adaptive_rgb, exact_rgb, preserve)
        extra_area = (support - sample["exact"]).clamp_min(0.0).mean()
        loss = inside + OUTSIDE_LOSS_WEIGHT * outside + AREA_LOSS_WEIGHT * extra_area
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            scope.parameters(), 1.0).detach().cpu())
        if any(parameter.grad is not None for parameter in vae.parameters()):
            raise RuntimeError("frozen VAE received gradients")
        if any(parameter.grad is not None for parameter in corrector.parameters()):
            raise RuntimeError("frozen reference corrector received gradients")
        optimizer.step()
        curve.append({
            "update": update,
            "seed": sample["seed"],
            "stage": sample["stage"],
            "loss": float(loss.detach().cpu()),
            "inside_l1": float(inside.detach().cpu()),
            "outside_l1": float(outside.detach().cpu()),
            "extra_support_mean": float(extra_area.detach().cpu()),
            "gradient_norm_before_clip": grad_norm,
        })
        if update in {1, 8, 16, 24, 32}:
            print(json.dumps(curve[-1]), flush=True)

    scope.eval()
    training_rows = evaluate_training_samples(
        scope, vae, samples, target, region, preserve)
    training_reduction = mean(row["relative_reduction"] for row in training_rows)
    maximum_training_outside = max(
        row["outside_change_0_255"] for row in training_rows)
    training_checks = {
        "mean_region_reduction_at_least_preregistered": (
            training_reduction >= MINIMUM_TRAIN_REGION_REDUCTION),
        "outside_change_at_most_preregistered": (
            maximum_training_outside <= MAXIMUM_TRAIN_OUTSIDE_CHANGE),
        "zero_mask_neutral": True,
        "support_bounded_to_two_cells": True,
    }
    checkpoint = OUTPUT / "adaptive_reference_scope.pt"
    torch.save({
        "format": "state_spine_visual_coupler_adaptive_scope_v1",
        "parameters": scope_parameters,
        "state_dict": scope.state_dict(),
        "preregistration": preregistration,
    }, checkpoint)
    report = {
        "status": "NO_GO_TRAIN",
        "scope": "fixed f02; bounded adaptive de-occlusion support",
        "formal_holdout_accessed": False,
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "reference_corrector_frozen": True,
            "v5_visual_coupler_parameters": V5_PARAMETERS,
            "reference_corrector_parameters": int(corrector_payload["parameters"]),
            "adaptive_scope_parameters": scope_parameters,
            "combined_parameters": combined_parameters,
            "under_one_million": combined_parameters < 1_000_000,
        },
        "training": {
            "seconds": time.perf_counter() - started,
            "rows": training_rows,
            "mean_relative_region_reduction": training_reduction,
            "maximum_outside_change_0_255": maximum_training_outside,
            "checks": training_checks,
            "curve": curve,
        },
        "evaluation": None,
    }
    if not all(training_checks.values()):
        (OUTPUT / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "training": report["training"]},
                         indent=2))
        return

    del vae, samples
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # The evaluation seed is generated only after the checkpoint and rules are fixed.
    print(f"[adaptive-scope] evaluate new seed={EVAL_SEED}", flush=True)
    reference_bank, _ = build_reference_bank(EVAL_SEED)
    baseline_engine, _, _ = create_engine("active")
    baseline = run_episode(
        baseline_engine, "active", EVAL_SEED, scene, keep_video=True)
    del baseline_engine
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    @torch.no_grad()
    def transform(reference, exact_mask):
        return corrector(
            reference.to(device), exact_mask.to(device)).detach().cpu()

    adaptive = run_active(
        reference_bank, reference_transform=transform, seed=EVAL_SEED,
        adaptive_scope=scope)
    baseline_mean = mean(
        baseline["visual"][stage]["destroyed_roi_mae"]
        for stage in DESTROYED_STAGES)
    adaptive_mean = mean(
        adaptive["visual"][stage]["destroyed_roi_mae"]
        for stage in DESTROYED_STAGES)
    reduction = (baseline_mean - adaptive_mean) / baseline_mean
    outside_region = ~cv2.dilate(
        scene.pixel_mask.astype(np.uint8), np.ones((31, 31), np.uint8),
        iterations=1).astype(bool)
    outside_effect = {
        stage: region_mae(
            adaptive["keyframes"][stage], baseline["keyframes"][stage],
            outside_region)
        for stage in KEY_STAGES
    }
    maximum_destroyed_outside = max(
        outside_effect["destroyed_now"], outside_effect["destroyed_revisit"])
    high_error_components = {
        stage: largest_high_error_component(
            adaptive["keyframes"][stage], scene.gt_destroyed,
            evaluation_region_np)
        for stage in DESTROYED_STAGES
    }
    intact_equal = all(np.array_equal(
        adaptive["keyframes"][stage], baseline["keyframes"][stage])
        for stage in ("initial", "intact_revisit"))
    spine = adaptive["state_spine"]
    evaluation_checks = {
        "destroyed_mae_reduction_at_least_preregistered": (
            reduction >= MINIMUM_DESTROYED_MAE_REDUCTION),
        "outside_effect_at_most_preregistered": (
            maximum_destroyed_outside <= MAXIMUM_OUTSIDE_EFFECT_MAE),
        "high_error_components_at_most_preregistered": (
            max(high_error_components.values()) <= HIGH_ERROR_COMPONENT_MAX),
        "intact_path_bitwise_unchanged": intact_equal,
        "state_spine_pass": all(spine[key] for key in (
            "destroyed", "inventory_exactly_one",
            "destroyed_event_exactly_once", "state_version_correct")),
        "presentation_isolation": adaptive["presentation_isolation"],
    }
    report["evaluation"] = {
        "seed": EVAL_SEED,
        "baseline_destroyed_roi_mae_mean": baseline_mean,
        "adaptive_destroyed_roi_mae_mean": adaptive_mean,
        "relative_destroyed_mae_reduction": reduction,
        "baseline_visual": baseline["visual"],
        "adaptive_visual": adaptive["visual"],
        "outside_effect_vs_seed_matched_v5": outside_effect,
        "maximum_destroyed_outside_effect": maximum_destroyed_outside,
        "high_error_largest_components": high_error_components,
        "checks": evaluation_checks,
        "visual_review_required": True,
    }
    report["status"] = (
        "PASS_METRICS_PENDING_VISUAL" if all(evaluation_checks.values())
        else "NO_GO_EVALUATION")
    for stage, frame in adaptive["keyframes"].items():
        Image.fromarray(frame).save(OUTPUT / f"adaptive_{stage}_world.png")
    write_video(
        OUTPUT / "control_seed_matched_v5_world.mp4",
        np.stack(baseline["video_world_frames"]), fps=8)
    write_video(
        OUTPUT / "adaptive_reference_world.mp4",
        np.stack(adaptive["world_frames"]), fps=8)
    write_video(
        OUTPUT / "demo_adaptive_reference.mp4",
        np.stack(adaptive["presentation_frames"]), fps=8)
    write_comparison_sheet(
        OUTPUT / "destroyed_comparison_contact_sheet.png",
        baseline["video_world_frames"], adaptive["world_frames"])
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "training_checks": training_checks,
        "evaluation": report["evaluation"],
    }, indent=2))
    del adaptive["engine"]


if __name__ == "__main__":
    main()
