#!/usr/bin/env python3
"""Train-only frozen-VAE latent-compositing barrier audit for H15.

This is deliberately *not* another Visual Coupler training run.  It asks a
small, falsifiable question before changing the architecture again:

    Does composing a version-matched reference and a query image in the frozen
    VAE latent grid itself create a boundary error that pixel-space composition
    followed by frozen-VAE re-encoding avoids?

Only accepted H15 Train-RQ records are read (three real Minecraft scenes,
36 same-lifecycle causal pure-yaw source/query pairs).  A frozen paired DDIM10
baseline is regenerated only to obtain the same base latent used by H15's
reference route; OASIS/VAE weights and the Visual Coupler remain untouched.
The existing H15 source-spec builder validates all Train RGB dimensions before
this script begins generation, but query RGB pixels are never used as a model
condition or VAE-encoded; they are loaded for Train-only scoring only after all
candidate output frames are written.

The audit compares five VAE-only constructions:

* ``current_token_mix``: H15's current fractional/area latent alpha convention;
* ``sdf_soft_token_mix``: a single mass-matched latent-grid SDF transition;
* ``pixel_compose_encode_raw``: decoded reference/base RGB composite followed
  by frozen-VAE encode/decode oracle;
* ``pixel_compose_encode_relocalized_map``: the raw oracle relocalized to the
  current map support;
* ``pixel_compose_encode_relocalized_lock``: the raw oracle relocalized to
  H15's expanded two-stream lock support.

The pixel-reencode variants are diagnostic lower bounds, not candidate runtime
methods: an encoder can alter nonlocal tokens, so their raw form cannot satisfy
H15's strict-locality contract.  The relocalized forms test whether any such
oracle advantage survives a legal local latent support.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import train_state_spine_h15_reference_boundary as h15
from trusted_multiview_reference import warp_rgb_pure_yaw


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h15_vae_compositing_barrier_audit_r1"
PROTOCOL = "state_spine_h15_vae_compositing_barrier_audit_20260825"
OUTSIDE_LIMIT = 1.0 / 255.0
ORACLE_INNER_IMPROVEMENT = 0.10
MIN_ORACLE_DIRECTION_FRACTION = 0.75
MIN_RELOCALIZED_GAIN_FRACTION = 0.50
CONTACT_QUERY_YAW = -9.0


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        raise TypeError(f"cannot serialize {type(value).__name__}")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=default) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_new_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(
            f"P0 audit output exists and is nonempty: {path}; choose a new path "
            "rather than overwriting an experiment")
    path.mkdir(parents=True, exist_ok=True)


def as_uint8(value: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(value), 0.0, 255.0).astype(np.uint8)


def latent_to_rgb_alpha(alpha: torch.Tensor) -> np.ndarray:
    """Upsample one latent alpha field only for its matched RGB oracle target."""
    if tuple(alpha.shape) != (1, 1, *h15.LATENT_SHAPE):
        raise ValueError("P0 alpha must be [1,1,18,32]")
    value = F.interpolate(
        alpha.detach().float().cpu(), size=h15.FRAME_SHAPE[:2],
        mode="bilinear", align_corners=False)[0, 0].numpy()
    if not np.isfinite(value).all():
        raise RuntimeError("P0 RGB alpha became non-finite")
    return np.clip(value, 0.0, 1.0)


def mass_matched_latent_sdf(alpha: torch.Tensor) -> torch.Tensor:
    """One deterministic latent-grid SDF transition with the original alpha mass.

    This is not a second feather-width sweep.  The binary support comes from
    the current H15 map, the distance field is computed once at the 18x32 grid,
    and the result is deterministically rescaled to the exact mass of H15's
    current fractional alpha.  It is therefore only an explanatory comparator.
    """
    if tuple(alpha.shape) != (1, 1, *h15.LATENT_SHAPE):
        raise ValueError("P0 current map alpha must be [1,1,18,32]")
    current = alpha.detach().float().cpu().numpy()[0, 0]
    binary = (current > 0.0).astype(np.uint8)
    if not bool(binary.any()) or bool(binary.all()):
        raise RuntimeError("P0 current map support is empty or full-grid")
    inside = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    signed = inside - outside
    # A one-token signed-distance ramp. This is intentionally fixed before
    # reading an outcome and never tuned per scene/state.
    soft = np.clip((signed + 1.0) / 2.0, 0.0, 1.0)
    desired_mass = float(current.sum())
    lo, hi = 0.0, 8.0
    # Monotonic bisection finds s with sum(min(1, s*soft)) == current mass.
    for _ in range(48):
        scale = (lo + hi) / 2.0
        if float(np.minimum(1.0, soft * scale).sum()) < desired_mass:
            lo = scale
        else:
            hi = scale
    result = np.minimum(1.0, soft * ((lo + hi) / 2.0)).astype(np.float32)
    if not np.isclose(float(result.sum()), desired_mass, atol=1.0e-4):
        raise RuntimeError("P0 mass-matched SDF mask did not converge")
    return torch.from_numpy(result)[None, None].to(alpha.device, dtype=alpha.dtype)


def compose_rgb(query: np.ndarray, reference: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    if (query.shape != h15.FRAME_SHAPE or reference.shape != h15.FRAME_SHAPE
            or alpha.shape != h15.FRAME_SHAPE[:2]):
        raise ValueError("P0 RGB composite shape mismatch")
    return as_uint8(
        (1.0 - alpha[..., None]) * query.astype(np.float32)
        + alpha[..., None] * reference.astype(np.float32))


def ring_masks(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Same fixed region definitions used for the H15 visual evaluation."""
    if mask.shape != h15.FRAME_SHAPE[:2] or not bool(mask.any()):
        raise RuntimeError("P0 analytic mask is invalid")
    value = torch.from_numpy(mask.astype(np.float32))[None, None]
    interior = (
        1.0 - F.max_pool2d(1.0 - value, 11, stride=1, padding=5)
    )[0, 0].numpy() > 0.999
    dilated_5 = F.max_pool2d(value, 11, stride=1, padding=5)[0, 0].numpy() > 0.0
    dilated_16 = F.max_pool2d(value, 33, stride=1, padding=16)[0, 0].numpy() > 0.0
    return {
        "roi": mask,
        "inner_0_5": mask & ~interior,
        "outer_0_5": dilated_5 & ~mask,
        "outer_5_16": dilated_16 & ~dilated_5,
        "far_outside": ~dilated_16,
    }


def _masked_mean(value: np.ndarray, mask: np.ndarray) -> float:
    if not bool(mask.any()):
        raise RuntimeError("P0 metric region is empty")
    return float(value[mask].mean())


def crossing_gradient_error(candidate: np.ndarray, intended: np.ndarray,
                            analytic_mask: np.ndarray) -> float:
    """L1 mismatch of RGB gradients on four-neighbour mask-crossing edges."""
    candidate_f = candidate.astype(np.float32) / 255.0
    intended_f = intended.astype(np.float32) / 255.0
    horizontal = analytic_mask[:, 1:] != analytic_mask[:, :-1]
    vertical = analytic_mask[1:, :] != analytic_mask[:-1, :]
    values: list[np.ndarray] = []
    if bool(horizontal.any()):
        candidate_delta = candidate_f[:, 1:] - candidate_f[:, :-1]
        intended_delta = intended_f[:, 1:] - intended_f[:, :-1]
        values.append(np.abs(candidate_delta - intended_delta)[horizontal])
    if bool(vertical.any()):
        candidate_delta = candidate_f[1:] - candidate_f[:-1]
        intended_delta = intended_f[1:] - intended_f[:-1]
        values.append(np.abs(candidate_delta - intended_delta)[vertical])
    if not values:
        raise RuntimeError("P0 mask has no crossing boundary edge")
    return float(np.concatenate(values, axis=0).mean())


def composition_metrics(candidate: np.ndarray, intended: np.ndarray,
                        baseline_reconstruction: np.ndarray,
                        analytic_mask: np.ndarray) -> dict[str, Any]:
    """Codec fidelity and decoded spill, without opening a query target RGB."""
    if any(value.shape != h15.FRAME_SHAPE for value in (
            candidate, intended, baseline_reconstruction)):
        raise RuntimeError("P0 decoded RGB shape changed")
    rings = ring_masks(analytic_mask)
    composition_error = (
        np.abs(candidate.astype(np.float32) - intended.astype(np.float32)) / 255.0)
    spill = (
        np.abs(candidate.astype(np.float32) - baseline_reconstruction.astype(np.float32)) / 255.0)
    result: dict[str, Any] = {}
    for name, region in rings.items():
        result[f"composition_{name}_mae"] = _masked_mean(composition_error, region)
        result[f"vs_baseline_recon_{name}_change_mae"] = _masked_mean(spill, region)
        result[f"{name}_pixels"] = int(region.sum())
    result["composition_cross_boundary_gradient_error"] = crossing_gradient_error(
        candidate, intended, analytic_mask)
    result["far_outside_change_below_1_over_255"] = (
        result["vs_baseline_recon_far_outside_change_mae"] <= OUTSIDE_LIMIT)
    return result


def query_target_metrics(candidate: np.ndarray, query_rgb: np.ndarray,
                         analytic_mask: np.ndarray) -> dict[str, Any]:
    """Train-only scene-fidelity score run after all output frames are written."""
    if candidate.shape != h15.FRAME_SHAPE or query_rgb.shape != h15.FRAME_SHAPE:
        raise RuntimeError("P0 target scoring RGB shape changed")
    rings = ring_masks(analytic_mask)
    error = np.abs(candidate.astype(np.float32) - query_rgb.astype(np.float32)) / 255.0
    return {
        f"raw_query_{name}_mae": _masked_mean(error, region)
        for name, region in rings.items()
    }


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def aggregate(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    selected = [row["methods"][method] for row in rows]
    result: dict[str, Any] = {"records": len(selected)}
    keys = sorted({key for row in selected for key, value in row.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)})
    for key in keys:
        result[f"mean_{key}"] = mean_or_none([
            float(row[key]) for row in selected if key in row and row[key] is not None])
    result["far_outside_pass_fraction"] = float(np.mean([
        bool(row["far_outside_change_below_1_over_255"]) for row in selected]))
    return result


def aggregate_by_version(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for version in (0, 1, 2):
        subset = [row for row in rows if int(row["version"]) == version]
        result[str(version)] = aggregate(subset, method)
    return result


def relative_reduction(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or baseline <= 0:
        return None
    return float((baseline - candidate) / baseline)


def save_rgb(path: Path, value: np.ndarray) -> None:
    if value.shape != h15.FRAME_SHAPE or value.dtype != np.uint8:
        raise ValueError(f"P0 cannot save unexpected RGB frame: {value.shape}/{value.dtype}")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(value).save(path)


def load_saved_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        value = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if value.shape != h15.FRAME_SHAPE:
        raise RuntimeError(f"P0 saved frame has wrong shape: {path}")
    return value


def compose_contact(rows: list[dict[str, Any]], output: Path) -> None:
    """Nine fixed Train examples: three scenes × three lifecycle versions."""
    selected: list[dict[str, Any]] = []
    for scene in h15.TRAIN_SCENE_IDS:
        for version in (0, 1, 2):
            candidates = [row for row in rows if row["scene_id"] == scene
                          and row["version"] == version
                          and math.isclose(row["query_yaw_offset_deg"], CONTACT_QUERY_YAW)]
            if len(candidates) != 1:
                raise RuntimeError("P0 contact selection no longer has one fixed pair")
            selected += candidates
    labels = [
        "warped R", "frozen base", "Train query (score only)",
        "current token", "SDF token", "pixel oracle raw", "oracle relocalized",
    ]
    scale = 0.25
    width, height = int(h15.FRAME_SHAPE[1] * scale), int(h15.FRAME_SHAPE[0] * scale)
    header, label_h = 22, 20
    canvas = Image.new("RGB", (width * len(labels), header + len(selected) * (height + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for column, label in enumerate(labels):
        draw.text((column * width + 2, 3), label, fill="black")
    for row_index, row in enumerate(selected):
        y = header + row_index * (height + label_h)
        paths = row["frame_paths"]
        frames = [
            load_saved_rgb(ROOT / paths["warped_reference"]),
            load_saved_rgb(ROOT / paths["frozen_baseline"]),
            load_saved_rgb(ROOT / paths["query_target"]),
            load_saved_rgb(ROOT / paths["current_token_mix"]),
            load_saved_rgb(ROOT / paths["sdf_soft_token_mix"]),
            load_saved_rgb(ROOT / paths["pixel_compose_encode_raw"]),
            load_saved_rgb(ROOT / paths["pixel_compose_encode_relocalized_lock"]),
        ]
        for column, frame in enumerate(frames):
            canvas.paste(
                Image.fromarray(frame).resize((width, height), Image.Resampling.NEAREST),
                (column * width, y))
        draw.text((2, y + height + 1),
                  f"{row['scene_id']} v{row['version']} q{row['query_yaw_offset_deg']:+.0f}",
                  fill="black")
    canvas.save(output)


def result_markdown(report: dict[str, Any]) -> str:
    overall = report["aggregate"]["overall"]
    comparisons = report["comparisons"]
    decision = report["decision"]
    lines = [
        "# P0 — Frozen-VAE Latent-Compositing Barrier Audit",
        "",
        f"**Date:** {report['date']}  ",
        f"**Decision:** **{decision['status']}**",
        "",
        "## Scope",
        "",
        "This is a Train-RQ-only frozen-model diagnostic. It regenerates a paired "
        "frozen DDIM10 base latent, but makes no OASIS/VAE weight update and no "
        "Coupler update. It reads no H12 data, Dev, or Test. The H15 source-spec "
        "builder validates Train RGB dimensions; query pixels are not used for a "
        "condition or VAE encode, and full RGB scoring happens after candidate "
        "outputs are written.",
        "",
        "## Mean VAE compositing fidelity",
        "",
        "| Method | Intended-composite ROI MAE | Inner 0–5 px MAE | Cross-boundary gradient error | Far-outside spill vs frozen base |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in report["methods"]:
        value = overall[method]
        lines.append(
            f"| {method} | {value['mean_composition_roi_mae']:.6f} | "
            f"{value['mean_composition_inner_0_5_mae']:.6f} | "
            f"{value['mean_composition_cross_boundary_gradient_error']:.6f} | "
            f"{value['mean_vs_baseline_recon_far_outside_change_mae']:.6f} |")
    lines += [
        "",
        "## Prespecified comparisons",
        "",
        f"- Raw RGB-composite/VAE oracle versus current token mix cross-boundary "
        f"reduction: {comparisons['raw_oracle_vs_current_cross_boundary_reduction']:.2%}.",
        f"- Fraction of the raw oracle gain retained after legal H15 lock relocalization: "
        f"{comparisons['relocalized_lock_gain_fraction_of_raw_oracle']:.2%}.",
        f"- Raw-oracle barrier gate: ≥{report['thresholds']['oracle_cross_boundary_reduction']:.0%} "
        f"improvement in ≥{report['thresholds']['oracle_direction_fraction']:.0%} of pairs: "
        f"{decision['oracle_barrier_gate_pass']}.",
        "",
        "## Interpretation boundary",
        "",
        decision["interpretation"],
        "",
        "The contact sheet is a fixed 3-scene × 3-lifecycle selection at query yaw −9°. "
        "It is an audit visualization rather than a rollout or a final model result.",
        "",
    ]
    return "\n".join(lines)


def run(output: Path, *, limit: int | None) -> dict[str, Any]:
    assert_new_output(output)
    plan, specs = h15.build_pair_specs()
    if limit is not None:
        if limit <= 0 or limit > len(specs):
            raise ValueError(f"--limit must be in [1,{len(specs)}]")
        specs = specs[:limit]
    if any(spec["train_only"] is not True for spec in specs):
        raise RuntimeError("P0 refuses a non-Train H15 source")
    engine: h15.OasisEngine | None = None
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        engine, _ = h15.make_engine(install_adapter=False)
        h15.assert_frozen(engine)
        generated_dir = output / "generated"
        for index, spec in enumerate(specs):
            source = h15.load_rgb(spec["source_rgb"])
            warped, validity = warp_rgb_pure_yaw(source, spec["yaw_delta_deg"])
            _, _, current_alpha = h15.mask_tensors(
                spec["query_mask"], engine.device,
                next(engine.vae.parameters()).dtype)
            valid_tensor = torch.from_numpy(np.ascontiguousarray(validity)).to(
                engine.device, dtype=current_alpha.dtype)[None, None]
            valid_latent = F.interpolate(valid_tensor, size=h15.LATENT_SHAPE, mode="area") >= 0.999
            current_alpha = current_alpha * valid_latent.to(current_alpha.dtype)
            sdf_alpha = mass_matched_latent_sdf(current_alpha)
            if not bool(torch.count_nonzero(current_alpha)) or not bool(torch.count_nonzero(sdf_alpha)):
                raise RuntimeError("P0 generated an empty compositing alpha")
            reference_latent = h15.encode_rgb(engine, warped)
            patch, support, _ = h15.mask_tensors(
                spec["query_mask"], engine.device, reference_latent.dtype)
            staged = {
                "reference": reference_latent,
                "state": torch.from_numpy(spec["query_state"]).to(
                    engine.device, dtype=reference_latent.dtype)[None, None],
                "patch": patch,
                "support": support,
                "map_mask": current_alpha,
                "pose": h15.pose_features(spec).to(
                    engine.device, dtype=reference_latent.dtype)[None, None],
                "action": spec["action"].to(
                    engine.device, dtype=reference_latent.dtype)[None],
            }
            rollout = h15.map_twostream_rollout(
                engine, staged, prompt=str(spec["source_rgb"].relative_to(ROOT)),
                sample_seed=20260825000 + index, use_coupler=False, save_snapshots=False)
            frozen_baseline = rollout["baseline"].to(
                engine.device, dtype=reference_latent.dtype)
            lock_support = ((current_alpha > 0)[:, :, None]
                            | h15.upsample_support(support))
            # These clean latent mixes are a codec diagnostic. H15 itself uses
            # a noisy x_t map; the paired frozen base makes the comparison
            # faithful to the actual source/base reference route without using
            # a query RGB as a condition.
            latents = {
                "current_token_mix": current_alpha[:, :, None] * reference_latent
                + (1.0 - current_alpha[:, :, None]) * frozen_baseline,
                "sdf_soft_token_mix": sdf_alpha[:, :, None] * reference_latent
                + (1.0 - sdf_alpha[:, :, None]) * frozen_baseline,
            }
            reference_rgb = h15.decode_uint8(engine, reference_latent)
            baseline_rgb = h15.decode_uint8(engine, frozen_baseline)
            rgb_alphas = {"current": latent_to_rgb_alpha(current_alpha),
                          "sdf": latent_to_rgb_alpha(sdf_alpha)}
            intended = {
                "current_token_mix": compose_rgb(baseline_rgb, reference_rgb, rgb_alphas["current"]),
                "sdf_soft_token_mix": compose_rgb(baseline_rgb, reference_rgb, rgb_alphas["sdf"]),
            }
            raw_oracle = h15.encode_rgb(engine, intended["current_token_mix"])
            latents["pixel_compose_encode_raw"] = raw_oracle
            latents["pixel_compose_encode_relocalized_map"] = torch.where(
                (current_alpha > 0)[:, :, None], raw_oracle, frozen_baseline)
            latents["pixel_compose_encode_relocalized_lock"] = torch.where(
                lock_support, raw_oracle, frozen_baseline)
            for name in ("pixel_compose_encode_raw", "pixel_compose_encode_relocalized_map",
                         "pixel_compose_encode_relocalized_lock"):
                intended[name] = intended["current_token_mix"]
            if not torch.equal(
                    latents["pixel_compose_encode_relocalized_map"][(current_alpha <= 0)[:, :, None].expand_as(frozen_baseline)],
                    frozen_baseline[(current_alpha <= 0)[:, :, None].expand_as(frozen_baseline)]):
                raise RuntimeError("P0 map-relocalized oracle lost exact token locality")
            if not torch.equal(
                    latents["pixel_compose_encode_relocalized_lock"][(~lock_support).expand_as(frozen_baseline)],
                    frozen_baseline[(~lock_support).expand_as(frozen_baseline)]):
                raise RuntimeError("P0 lock-relocalized oracle lost exact token locality")
            decoded = {name: h15.decode_uint8(engine, latent) for name, latent in latents.items()}
            record_methods = {
                name: composition_metrics(decoded[name], intended[name], baseline_rgb,
                                          spec["query_mask"])
                for name in decoded
            }
            frame_root = generated_dir / f"{index:02d}_{spec['pair_id']}"
            frame_paths: dict[str, str] = {}
            visual_frames = {
                "warped_reference": reference_rgb,
                "frozen_baseline": baseline_rgb,
                **decoded,
            }
            for name, frame in visual_frames.items():
                path = frame_root / f"{name}.png"
                save_rgb(path, frame)
                frame_paths[name] = str(path.relative_to(ROOT))
            row: dict[str, Any] = {
                "pair_id": spec["pair_id"],
                "scene_id": spec["scene_id"],
                "episode_id": spec["episode_id"],
                "version": int(spec["version"]),
                "state_name": spec["state_name"],
                "source_tick": int(spec["source_tick"]),
                "query_tick": int(spec["query_tick"]),
                "source_yaw_offset_deg": float(spec["source_yaw_offset_deg"]),
                "query_yaw_offset_deg": float(spec["query_yaw_offset_deg"]),
                "yaw_delta_deg": float(spec["yaw_delta_deg"]),
                "source_rgb_path": str(spec["source_rgb"].relative_to(ROOT)),
                "query_rgb_path": str(spec["query_rgb"].relative_to(ROOT)),
                "source_rgb_sha256": sha256(spec["source_rgb"]),
                "current_area_alpha_mass": float(current_alpha.sum().cpu()),
                "current_area_alpha_nonzero_tokens": int(torch.count_nonzero(current_alpha).item()),
                "binary_lock_tokens": int(torch.count_nonzero(current_alpha).item()),
                "sdf_alpha_mass": float(sdf_alpha.sum().cpu()),
                "sdf_alpha_nonzero_tokens": int(torch.count_nonzero(sdf_alpha).item()),
                "h15_map_support_tokens": int(rollout["map_support_tokens"]),
                "h15_lock_support_tokens": int(rollout["expanded_support_tokens"]),
                "methods": record_methods,
                "frame_paths": frame_paths,
            }
            rows.append(row)
            print(json.dumps({
                "phase": "vae_compositing_audit", "record": index + 1,
                "total": len(specs), "pair_id": spec["pair_id"],
                "current_cross_boundary": record_methods["current_token_mix"]["composition_cross_boundary_gradient_error"],
                "raw_oracle_cross_boundary": record_methods["pixel_compose_encode_raw"]["composition_cross_boundary_gradient_error"],
            }), flush=True)
            if (index + 1) % 4 == 0:
                gc.collect()
                torch.mps.empty_cache()

        generation_manifest = {
            "protocol": PROTOCOL,
            "status": "PASS_P0_FROZEN_GENERATION_COMPLETE_AWAITING_TRAIN_ONLY_SCORING",
            "records": len(rows),
            "query_rgb_pixels_used_for_condition": False,
            "query_rgb_vae_encoded": False,
            "query_rgb_dimension_validated_by_h15_source_builder": True,
            "query_rgb_used_for_condition": False,
            "h12_accessed": False,
            "dev_accessed": False,
            "test_accessed": False,
            "oasis_weights_changed": False,
            "vae_weights_changed": False,
            "visual_coupler_updated": False,
        }
        write_json(output / "generation_manifest.json", generation_manifest)

        # Only after every candidate PNG exists do we open the Train query RGB
        # for descriptive scene-fidelity scoring and contact visualization.
        for row, spec in zip(rows, specs):
            query = h15.load_rgb(spec["query_rgb"])
            row["query_rgb_sha256"] = sha256(spec["query_rgb"])
            query_path = generated_dir / f"{row['pair_id']}_target" / "query_target.png"
            save_rgb(query_path, query)
            row["frame_paths"]["query_target"] = str(query_path.relative_to(ROOT))
            reference = load_saved_rgb(ROOT / row["frame_paths"]["warped_reference"])
            rings = ring_masks(spec["query_mask"])
            direct_warp_error = np.abs(reference.astype(np.float32) - query.astype(np.float32)) / 255.0
            row["warped_reference_vs_query_roi_mae"] = _masked_mean(direct_warp_error, rings["roi"])
            row["warped_reference_vs_query_inner_0_5_mae"] = _masked_mean(
                direct_warp_error, rings["inner_0_5"])
            for method, path in row["frame_paths"].items():
                if method in {"warped_reference", "frozen_baseline", "query_target"}:
                    continue
                row["methods"][method].update(query_target_metrics(
                    load_saved_rgb(ROOT / path), query, spec["query_mask"]))

        methods = (
            "current_token_mix", "sdf_soft_token_mix", "pixel_compose_encode_raw",
            "pixel_compose_encode_relocalized_map", "pixel_compose_encode_relocalized_lock",
        )
        serial_rows = rows
        overall = {method: aggregate(serial_rows, method) for method in methods}
        by_version = {method: aggregate_by_version(serial_rows, method) for method in methods}
        raw_gain = relative_reduction(
            overall["current_token_mix"]["mean_composition_cross_boundary_gradient_error"],
            overall["pixel_compose_encode_raw"]["mean_composition_cross_boundary_gradient_error"])
        relocalized_gain = relative_reduction(
            overall["current_token_mix"]["mean_composition_cross_boundary_gradient_error"],
            overall["pixel_compose_encode_relocalized_lock"]["mean_composition_cross_boundary_gradient_error"])
        raw_direction = float(np.mean([
            row["methods"]["pixel_compose_encode_raw"]["composition_cross_boundary_gradient_error"]
            < row["methods"]["current_token_mix"]["composition_cross_boundary_gradient_error"]
            for row in serial_rows]))
        local_fraction = (
            None if raw_gain is None or raw_gain <= 0 or relocalized_gain is None
            else float(relocalized_gain / raw_gain))
        relocalized_query_roi_reduction = relative_reduction(
            overall["current_token_mix"]["mean_raw_query_roi_mae"],
            overall["pixel_compose_encode_relocalized_lock"]["mean_raw_query_roi_mae"])
        oracle_gate = bool(
            raw_gain is not None and raw_gain >= ORACLE_INNER_IMPROVEMENT
            and raw_direction >= MIN_ORACLE_DIRECTION_FRACTION)
        localizable = bool(
            oracle_gate and local_fraction is not None
            and local_fraction >= MIN_RELOCALIZED_GAIN_FRACTION
            and relocalized_query_roi_reduction is not None
            and relocalized_query_roi_reduction >= -0.02)
        if localizable:
            status = "PASS_P0_VAE_CODEC_BARRIER_DETECTED_AND_LOCALIZABLE"
            interpretation = (
                "The RGB-composite/VAE oracle beats the current token mix at the "
                "predeclared boundary gate, and a legal H15 support preserves at "
                "least half of that gain without material Train ROI regression. "
                "The next justified branch is VAE-safe local compositing, followed "
                "by a separate held-out sampler test; this is not a deployed result.")
        elif oracle_gate:
            status = "PASS_P0_VAE_CODEC_BARRIER_DETECTED_NOT_LOCALIZABLE"
            interpretation = (
                "The RGB-composite/VAE oracle reveals a material codec-compositing "
                "barrier, but the legal H15 support does not retain enough of that "
                "gain. A pixel-composition method would violate strict locality, so "
                "the next branch must change local representation/support rather "
                "than directly using the raw oracle.")
        else:
            status = "NO_GO_P0_NO_LARGE_VAE_CODEC_BARRIER"
            interpretation = (
                "This Train-only audit did not find the predeclared ≥10% raw "
                "RGB-composite/VAE oracle advantage in cross-boundary fidelity. "
                "The H15 failure should not be attributed mainly to token mixing "
                "or frozen-VAE compositing alone; prioritize visibility/geometry "
                "routing or DDIM-condition interaction before a PELC-style change.")
        report = {
            "protocol": PROTOCOL,
            "status": status if limit is None else "SMOKE_ONLY_P0_NOT_A_DECISION",
            "date": time.strftime("%Y-%m-%d"),
            "scope": {
                "accepted_h15_train_rq_only": True,
                "records": len(serial_rows),
                "expected_full_records": 36,
                "h12_accessed": False,
                "dev_accessed": False,
                "test_accessed": False,
                "oasis_ddim_forward_calls_estimate": len(serial_rows) * 20,
                "visual_coupler_updates": 0,
                "vae_frozen": True,
                "oasis_frozen": True,
                "query_rgb_dimension_validated_before_generation": True,
                "query_rgb_full_scoring_after_generation": True,
                "query_rgb_used_for_construction": False,
                "query_rgb_vae_encoded": False,
            },
            "source": {
                "h15_raw_plan": str((h15.RAW_CAPTURE / "plan.json").relative_to(ROOT)),
                "h15_raw_plan_sha256": sha256(h15.RAW_CAPTURE / "plan.json"),
                "train_scene_ids": list(h15.TRAIN_SCENE_IDS),
                "reference": "same-lifecycle causal pure-yaw RGB source warped before frozen VAE encode",
                "base": "same prompt/action/seed frozen paired DDIM10 baseline latent",
                "query": "same-session Train-RQ RGB; opened after generation for scoring only",
            },
            "methods": list(methods),
            "method_definitions": {
                "current_token_mix": "current H15 fractional map alpha clean-token mixing proxy on paired frozen DDIM baseline",
                "sdf_soft_token_mix": "mass-matched latent-grid SDF softening of current H15 map support",
                "pixel_compose_encode_raw": "decode frozen base/reference, RGB-compose by current map alpha, then frozen-VAE encode/decode; nonlocal oracle",
                "pixel_compose_encode_relocalized_map": "raw pixel oracle relocalized to current H15 map support",
                "pixel_compose_encode_relocalized_lock": "raw pixel oracle relocalized to H15 expanded map-plus-one-token lock support",
            },
            "thresholds": {
                "oracle_cross_boundary_reduction": ORACLE_INNER_IMPROVEMENT,
                "oracle_direction_fraction": MIN_ORACLE_DIRECTION_FRACTION,
                "relocalized_gain_fraction": MIN_RELOCALIZED_GAIN_FRACTION,
                "far_outside_spill_reference": OUTSIDE_LIMIT,
            },
            "aggregate": {
                "overall": overall,
                "by_lifecycle_version": by_version,
            },
            "comparisons": {
                "raw_oracle_vs_current_cross_boundary_reduction": raw_gain,
                "raw_oracle_direction_fraction": raw_direction,
                "relocalized_lock_vs_current_cross_boundary_reduction": relocalized_gain,
                "relocalized_lock_gain_fraction_of_raw_oracle": local_fraction,
                "relocalized_lock_vs_current_train_query_roi_reduction": relocalized_query_roi_reduction,
                "sdf_vs_current_cross_boundary_reduction": relative_reduction(
                    overall["current_token_mix"]["mean_composition_cross_boundary_gradient_error"],
                    overall["sdf_soft_token_mix"]["mean_composition_cross_boundary_gradient_error"]),
                "raw_oracle_far_outside_spill": overall["pixel_compose_encode_raw"]["mean_vs_baseline_recon_far_outside_change_mae"],
            },
            "decision": {
                "status": status,
                "oracle_barrier_gate_pass": oracle_gate,
                "relocalized_gate_pass": localizable,
                "interpretation": interpretation,
            },
            "records": serial_rows,
            "elapsed_seconds": time.perf_counter() - started,
            "artifacts": {
                "contact_sheet": "p0_vae_compositing_contact.png",
                "markdown": "P0_VAE_COMPOSITING_BARRIER_RESULT.md",
            },
        }
        write_json(output / "report.json", report)
        if len(rows) == 36:
            compose_contact(rows, output / "p0_vae_compositing_contact.png")
        (output / "P0_VAE_COMPOSITING_BARRIER_RESULT.md").write_text(
            result_markdown(report), encoding="utf-8")
        return report
    finally:
        if engine is not None:
            del engine
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Train-only smoke limit. Omit for the locked full 36-record audit.")
    args = parser.parse_args()
    report = run(args.output.resolve(), limit=args.limit)
    print(json.dumps({
        "status": report["status"], "output": str(args.output.resolve()),
        "records": report["scope"]["records"],
        "decision": report["decision"]["status"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
