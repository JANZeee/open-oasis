"""Fixed-checkpoint multiview RGB A/B on the v3 compositional holdout."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from oasis_engine import OasisEngine
from video_io import write_video


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_RGB_SOURCE",
    "outputs/spatial_state_adapter_multiview_v3_formal_cache")
FORMAL = ROOT / "outputs/token_mixing_invariant_v4_2_formal_latent"
CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_RGB_CHECKPOINT",
    "outputs/token_mixing_invariant_v4_2_formal_latent/"
    "onpolicy_multiview_adapter.pt")
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_RGB_OUTPUT",
    "outputs/token_mixing_invariant_v4_2_formal_rgb")
HOLDOUT_GROUPS = set(os.environ.get(
    "SPATIAL_ADAPTER_RGB_GROUPS",
    "f01,f05,f11,f15,f17,f21,f27,f31").split(","))
HOLDOUT_GROUPS.discard("")
REFERENCE_GROUPS = set(filter(None, os.environ.get(
    "SPATIAL_ADAPTER_RGB_REFERENCE_GROUPS", "").split(",")))
SCREEN_MODE = os.environ.get("SPATIAL_ADAPTER_RGB_SCREEN_MODE", "0") == "1"
GATE_SCALE = float(os.environ.get("SPATIAL_ADAPTER_RGB_GATE_SCALE", "1.0"))
MEAN_MAE_LIMIT = float(os.environ.get(
    "SPATIAL_ADAPTER_RGB_MEAN_MAE_LIMIT", "20.0"))
MAX_DESTROYED_MAE_LIMIT = float(os.environ.get(
    "SPATIAL_ADAPTER_RGB_MAX_DESTROYED_MAE_LIMIT", "20.0"))
FPS = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_state_class(record: dict) -> str:
    """Read V4.1 ``state`` and reject ambiguous historical compatibility."""
    modern = record.get("state")
    historical = record.get("target_state_class")
    if (modern is not None and historical is not None and modern != historical):
        raise ValueError("manifest state and target_state_class disagree")
    value = modern if modern is not None else historical
    if value not in {"intact", "destroyed"}:
        raise ValueError(f"invalid paired state class: {value!r}")
    return value


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    values = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weights = mask.astype(np.float32)[..., None]
    return float((values * weights).sum() / (weights.sum() * 3.0))


def labeled_tile(array: np.ndarray, label: str,
                 width: int = 320, height: int = 180) -> np.ndarray:
    image = Image.fromarray(array).resize(
        (width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height + 26), "black")
    canvas.paste(image, (0, 26))
    ImageDraw.Draw(canvas).text((8, 7), label, fill="white")
    return np.asarray(canvas)


def aggregate(items: list[dict]) -> dict | None:
    if not items:
        return None
    mean = lambda key: sum(item[key] for item in items) / len(items)
    pair_wins = sum(item["correct_pair_wins"] for item in items)
    state_wins = sum(
        int(item["intact_state_wins"]) + int(item["destroyed_state_wins"])
        for item in items)
    return {
        "pairs": len(items),
        "correct_pair_wins": pair_wins,
        "correct_pair_win_rate": pair_wins / len(items),
        "individual_state_wins": state_wins,
        "individual_state_comparisons": 2 * len(items),
        "individual_state_win_rate": state_wins / (2 * len(items)),
        "mean_correct_pair_mask_mae": mean("correct_pair_mask_mae"),
        "mean_swapped_pair_mask_mae": mean("swapped_pair_mask_mae"),
        "mean_correct_pair_advantage": (
            mean("swapped_pair_mask_mae") - mean("correct_pair_mask_mae")),
        "mean_state_effect_inside_mask_mae": mean(
            "state_effect_inside_mask_mae"),
        "mean_state_effect_outside_mask_mae": mean(
            "state_effect_outside_mask_mae"),
        "mean_state_effect_inside_outside_ratio": (
            mean("state_effect_inside_mask_mae")
            / max(mean("state_effect_outside_mask_mae"), 1.0e-12)),
        "mean_intact_correct_mask_mae": mean("intact_correct_mask_mae"),
        "mean_destroyed_correct_mask_mae": mean("destroyed_correct_mask_mae"),
        "max_destroyed_correct_mask_mae": max(
            item["destroyed_correct_mask_mae"] for item in items),
    }


def main() -> None:
    if (not HOLDOUT_GROUPS or not math.isfinite(GATE_SCALE)
            or GATE_SCALE < 0 or not math.isfinite(MEAN_MAE_LIMIT)
            or not math.isfinite(MAX_DESTROYED_MAE_LIMIT)
            or MEAN_MAE_LIMIT <= 0 or MAX_DESTROYED_MAE_LIMIT <= 0):
        raise ValueError("invalid RGB evaluation configuration")
    if SCREEN_MODE:
        if not REFERENCE_GROUPS or REFERENCE_GROUPS & HOLDOUT_GROUPS:
            raise RuntimeError("screen reference/evaluation groups must be disjoint")
    else:
        formal = json.loads((FORMAL / "formal_summary.json").read_text(
            encoding="utf-8"))
        merge = json.loads((SOURCE / "merge_report.json").read_text(
            encoding="utf-8"))
        if (formal.get("status") != "PASS"
                or formal.get("locked_pair_passes") != 4
                or set(merge["holdout_groups"]) != HOLDOUT_GROUPS):
            raise RuntimeError("formal latent gate/cache contract is not locked")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "status": "LOCKED_BEFORE_RGB_GENERATION",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "gate_scale": GATE_SCALE,
        "holdout_groups": sorted(HOLDOUT_GROUPS),
        "views_per_group": 2,
        "ddim_steps": 10,
        "base_seed": 7120713,
        "acceptance": {
            "zero_mask_rgb_and_latent_bitwise_neutral": True,
            "correct_pair_and_individual_state_win_rate_min": 0.75,
            "mean_correct_pair_advantage_min_exclusive": 0.0,
            "mean_inside_outside_effect_ratio_min_exclusive": 1.0,
            "mean_intact_and_destroyed_mask_mae_max": MEAN_MAE_LIMIT,
            "every_destroyed_mask_mae_max": MAX_DESTROYED_MAE_LIMIT,
        },
        "selection": (
            ("train-pool validation checkpoint; no formal holdout access"
             if SCREEN_MODE else
             "fixed latent-PASS checkpoint; RGB cannot select or modify weights")),
        "subgroups": (
            "all 16 pairs determine acceptance; prompt-novel, any-novel and "
            "fully-novel subsets are descriptive because only two pairs are "
            "fully image-novel"),
    }
    prereg_path = OUTPUT / "preregistration.json"
    prereg_path.write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    cache = torch.load(
        SOURCE / "multiview_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "multiview_manifest.jsonl").read_text(
            encoding="utf-8").splitlines() if line
    ]
    train_hashes = {
        record["rgb_sha256"] for record in records
        if (record["group_id"] in REFERENCE_GROUPS
            if REFERENCE_GROUPS else record["split"] == "train_pool")}
    pair_indices: dict[str, dict[str, int]] = defaultdict(dict)
    for index, record in enumerate(records):
        if record["group_id"] in HOLDOUT_GROUPS:
            state_class = record_state_class(record)
            if state_class in pair_indices[record["pair_id"]]:
                raise RuntimeError(
                    f"duplicate state in pair: {record['pair_id']}: {state_class}")
            pair_indices[record["pair_id"]][state_class] = index
    if len(pair_indices) != 2 * len(HOLDOUT_GROUPS) or any(
            set(states) != {"destroyed", "intact"}
            for states in pair_indices.values()):
        raise RuntimeError("formal holdout paired-view contract drifted")

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    trained_gate = float(adapter.gate.detach().cpu())
    active_gate = trained_gate * GATE_SCALE
    engine.base_seed = preregistration["base_seed"]

    def generate(prompt_path: str, state: torch.Tensor,
                 patch_mask: torch.Tensor, gate: float):
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt_path)
        engine.set_next_spatial_state_condition(state, patch_mask)
        result = engine.step(torch.zeros(25))
        return result["frame"], engine.latents[:, -1:].detach().cpu(), result

    reports = []
    contact_rows = []
    video_frames = []
    saved_latents = {}
    neutrality = None
    for pair_id in sorted(pair_indices):
        indices = pair_indices[pair_id]
        intact_index = indices["intact"]
        destroyed_index = indices["destroyed"]
        intact_record = records[intact_index]
        destroyed_record = records[destroyed_index]
        if intact_record["group_id"] != destroyed_record["group_id"]:
            raise RuntimeError(f"group mismatch in {pair_id}")
        prompt_relative = intact_record["rgb_path"]
        gt_intact = load_rgb(ROOT / intact_record["rgb_path"])
        gt_destroyed = load_rgb(ROOT / destroyed_record["rgb_path"])
        with Image.open(ROOT / intact_record["mask_path"]) as image:
            mask_u8 = np.asarray(image.convert("L"), dtype=np.uint8)
        mask = mask_u8 > 0
        outside = ~mask
        patch_mask = cache["patch_masks"][intact_index]
        if (torch.count_nonzero(cache["actions"][intact_index])
                or torch.count_nonzero(cache["actions"][destroyed_index])):
            raise RuntimeError(f"nonzero stable action: {pair_id}")

        baseline, baseline_latent, baseline_meta = generate(
            prompt_relative, cache["states"][intact_index], patch_mask, 0.0)
        if neutrality is None:
            neutral, neutral_latent, neutral_meta = generate(
                prompt_relative, cache["states"][intact_index],
                torch.zeros_like(patch_mask), active_gate)
            neutrality = {
                "pair_id": pair_id,
                "rgb_bitwise_equal": bool(np.array_equal(baseline, neutral)),
                "rgb_max_abs_difference": int(np.abs(
                    baseline.astype(np.int16) - neutral.astype(np.int16)).max()),
                "latent_bitwise_equal": bool(torch.equal(
                    baseline_latent, neutral_latent)),
                "latent_max_abs_difference": float(
                    (baseline_latent - neutral_latent).abs().max()),
                "baseline_seconds": baseline_meta["seconds_raw"],
                "neutral_seconds": neutral_meta["seconds_raw"],
            }
            Image.fromarray(neutral).save(OUTPUT / "neutral_zero_mask.png")
        generated_intact, intact_latent, intact_meta = generate(
            prompt_relative, cache["states"][intact_index],
            patch_mask, active_gate)
        generated_destroyed, destroyed_latent, destroyed_meta = generate(
            prompt_relative, cache["states"][destroyed_index],
            patch_mask, active_gate)
        diff = np.clip(np.abs(
            generated_intact.astype(np.int16)
            - generated_destroyed.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        mask_visual = np.zeros_like(gt_intact)
        mask_visual[..., 0] = mask_u8
        for suffix, image in (
                ("gt_intact", gt_intact), ("gt_destroyed", gt_destroyed),
                ("baseline", baseline), ("generated_intact", generated_intact),
                ("generated_destroyed", generated_destroyed),
                ("condition_diff_x4", diff), ("mask", mask_visual)):
            Image.fromarray(image).save(OUTPUT / f"{pair_id}_{suffix}.png")
        saved_latents[f"{pair_id}_baseline"] = baseline_latent
        saved_latents[f"{pair_id}_intact"] = intact_latent
        saved_latents[f"{pair_id}_destroyed"] = destroyed_latent

        intact_correct = region_mae(generated_intact, gt_intact, mask)
        intact_swapped = region_mae(generated_intact, gt_destroyed, mask)
        destroyed_correct = region_mae(generated_destroyed, gt_destroyed, mask)
        destroyed_swapped = region_mae(generated_destroyed, gt_intact, mask)
        correct_pair = (intact_correct + destroyed_correct) / 2.0
        swapped_pair = (intact_swapped + destroyed_swapped) / 2.0
        inside_effect = region_mae(generated_intact, generated_destroyed, mask)
        outside_effect = region_mae(generated_intact, generated_destroyed, outside)
        intact_novel = intact_record["rgb_sha256"] not in train_hashes
        destroyed_novel = destroyed_record["rgb_sha256"] not in train_hashes
        report = {
            "pair_id": pair_id,
            "group_id": intact_record["group_id"],
            "view_id": intact_record["view_id"],
            "target_block_id": intact_record["target_block_id"],
            "prompt_path": prompt_relative,
            "prompt_rgb_novel": intact_novel,
            "destroyed_target_rgb_novel": destroyed_novel,
            "any_rgb_novel": intact_novel or destroyed_novel,
            "fully_rgb_novel": intact_novel and destroyed_novel,
            "intact_correct_mask_mae": intact_correct,
            "intact_swapped_mask_mae": intact_swapped,
            "destroyed_correct_mask_mae": destroyed_correct,
            "destroyed_swapped_mask_mae": destroyed_swapped,
            "correct_pair_mask_mae": correct_pair,
            "swapped_pair_mask_mae": swapped_pair,
            "correct_pair_wins": correct_pair < swapped_pair,
            "intact_state_wins": intact_correct < intact_swapped,
            "destroyed_state_wins": destroyed_correct < destroyed_swapped,
            "state_effect_inside_mask_mae": inside_effect,
            "state_effect_outside_mask_mae": outside_effect,
            "state_effect_inside_outside_ratio": (
                inside_effect / max(outside_effect, 1e-12)),
            "baseline_intact_mask_mae": region_mae(
                baseline, gt_intact, mask),
            "baseline_destroyed_mask_mae": region_mae(
                baseline, gt_destroyed, mask),
            "generation_seconds": {
                "baseline": baseline_meta["seconds_raw"],
                "intact": intact_meta["seconds_raw"],
                "destroyed": destroyed_meta["seconds_raw"],
            },
        }
        reports.append(report)
        row = np.concatenate([
            labeled_tile(gt_intact, f"{pair_id} GT intact"),
            labeled_tile(baseline, "Original OASIS"),
            labeled_tile(generated_intact, "BridgeState: intact"),
            labeled_tile(generated_destroyed, "BridgeState: destroyed"),
            labeled_tile(gt_destroyed, "GT destroyed"),
            labeled_tile(diff, "|intact-destroyed| x4"),
        ], axis=1)
        contact_rows.append(row)
        video_frames.extend([row] * 5)
        print(json.dumps({
            "pair": pair_id,
            "correct_pair_wins": report["correct_pair_wins"],
            "fully_rgb_novel": report["fully_rgb_novel"],
        }), flush=True)

    all_metrics = aggregate(reports)
    subgroups = {
        "prompt_rgb_novel": aggregate([
            item for item in reports if item["prompt_rgb_novel"]]),
        "any_rgb_novel": aggregate([
            item for item in reports if item["any_rgb_novel"]]),
        "fully_rgb_novel": aggregate([
            item for item in reports if item["fully_rgb_novel"]]),
        "fully_rgb_overlapping": aggregate([
            item for item in reports
            if not item["prompt_rgb_novel"]
            and not item["destroyed_target_rgb_novel"]]),
    }
    acceptance = {
        "zero_mask_rgb_bitwise_neutral": neutrality["rgb_bitwise_equal"],
        "zero_mask_latent_bitwise_neutral": neutrality["latent_bitwise_equal"],
        "correct_pair_wins_at_least_75pct": (
            all_metrics["correct_pair_win_rate"] >= 0.75),
        "individual_state_wins_at_least_75pct": (
            all_metrics["individual_state_win_rate"] >= 0.75),
        "positive_mean_correct_pair_advantage": (
            all_metrics["mean_correct_pair_advantage"] > 0),
        "mean_rgb_effect_stronger_inside_mask": (
            all_metrics["mean_state_effect_inside_outside_ratio"] > 1.0),
        "mean_intact_mask_mae_within_limit": (
            all_metrics["mean_intact_correct_mask_mae"] <= MEAN_MAE_LIMIT),
        "mean_destroyed_mask_mae_within_limit": (
            all_metrics["mean_destroyed_correct_mask_mae"] <= MEAN_MAE_LIMIT),
        "every_destroyed_mask_mae_within_limit": (
            all_metrics["max_destroyed_correct_mask_mae"]
            <= MAX_DESTROYED_MAE_LIMIT),
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    contact = np.concatenate(contact_rows, axis=0)
    Image.fromarray(contact).save(OUTPUT / "formal_rgb_ab_contact_sheet.png")
    video_info = write_video(
        OUTPUT / "formal_rgb_ab_demo.mp4", np.stack(video_frames), fps=FPS)
    torch.save(saved_latents, OUTPUT / "generated_latents.pt")
    final = {
        "schema": "oasis_v41_rgb_backend_report",
        "schema_version": 1,
        "status": status,
        "claim_boundary": (
            f"one same-noise zero-action frame for each of {len(reports)} "
            f"paired views in {'a train-pool validation fold' if SCREEN_MODE else 'the controlled compositional holdout'}; "
            "not temporal evidence"),
        "preregistration": str(prereg_path.relative_to(ROOT)),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "source_manifest_sha256": sha256(
            SOURCE / "multiview_manifest.jsonl"),
        "source_latents_sha256": sha256(SOURCE / "multiview_latents.pt"),
        "trained_gate": trained_gate,
        "active_gate": active_gate,
        "gate_scale": GATE_SCALE,
        "base_seed": preregistration["base_seed"],
        "ddim_steps": 10,
        "context_frames": 8,
        "window_mode": "exact",
        "sampler": "ddim",
        "screen_mode": SCREEN_MODE,
        "evaluation_groups": sorted(HOLDOUT_GROUPS),
        "reference_groups": sorted(REFERENCE_GROUPS),
        "mean_mae_limit": MEAN_MAE_LIMIT,
        "max_destroyed_mae_limit": MAX_DESTROYED_MAE_LIMIT,
        "neutrality": neutrality,
        "pairs": reports,
        "aggregate": all_metrics,
        "novelty_subgroups_descriptive_only": subgroups,
        "acceptance": acceptance,
        "video": video_info,
        "artifacts": {
            "contact_sheet": "formal_rgb_ab_contact_sheet.png",
            "demo_video": "formal_rgb_ab_demo.mp4",
            "latents": "generated_latents.pt",
        },
        "next_gate": (
            "manual RGB review, then cross-8-frame rollout"
            if status == "PASS" else
            "stop before temporal evaluation and diagnose RGB failure"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
