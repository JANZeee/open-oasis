"""Same-noise RGB A/B for the trained spatial Adapter on held-out groups."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from oasis_engine import OasisEngine
from video_io import write_video


ROOT = Path(__file__).resolve().parent
TRAIN_OUTPUT = ROOT / "outputs/spatial_state_adapter"
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_OUTPUT", "outputs/spatial_adapter_rgb_ab")
CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_CHECKPOINT",
    "outputs/spatial_state_adapter/spatial_adapter_best.pt")
GATE_SCALE = float(os.environ.get("SPATIAL_ADAPTER_GATE_SCALE", "1.0"))
if not math.isfinite(GATE_SCALE) or GATE_SCALE < 0:
    raise ValueError("SPATIAL_ADAPTER_GATE_SCALE must be finite and nonnegative")
FPS = 10


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    values = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weights = mask.astype(np.float32)[..., None]
    return float((values * weights).sum() / (weights.sum() * 3.0))


def labeled_tile(array: np.ndarray, label: str, width=320, height=180) -> np.ndarray:
    image = Image.fromarray(array).resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height + 26), "black")
    canvas.paste(image, (0, 26))
    ImageDraw.Draw(canvas).text((8, 7), label, fill="white")
    return np.asarray(canvas)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(
        TRAIN_OUTPUT / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (TRAIN_OUTPUT / "canonical_manifest.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    by_group = {}
    for index, record in enumerate(records):
        by_group.setdefault(record["group_id"], {})[record["scenario"]] = index
    requested_groups = os.environ.get("SPATIAL_ADAPTER_GROUPS")
    if requested_groups:
        test_groups = [group.strip() for group in requested_groups.split(",") if group.strip()]
        missing = [group for group in test_groups if group not in by_group]
        if missing:
            raise ValueError(f"unknown requested groups: {missing}")
    else:
        test_groups = [
            group for group in sorted(by_group)
            if records[by_group[group]["break_revisit"]]["split"] == "test"
        ]
        if test_groups != ["g12", "g13", "g14", "g15"]:
            raise ValueError(f"unexpected held-out test groups: {test_groups}")
    if not test_groups:
        raise ValueError("no RGB A/B groups selected")

    engine = OasisEngine(
        context_frames=8,
        ddim_steps=10,
        window_mode="exact",
        sampler="ddim",
    )
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    trained_gate = float(adapter.gate.detach().cpu())
    active_gate = trained_gate * GATE_SCALE
    engine.base_seed = 7120713

    def generate(prompt_path, state, patch_mask, gate):
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt_path)
        engine.set_next_spatial_state_condition(state, patch_mask)
        result = engine.step(torch.zeros(25))
        return result["frame"], engine.latents[:, -1:].detach().cpu(), result

    group_reports = []
    rows = []
    video_frames = []
    saved_latents = {}
    neutrality = None
    for group_id in test_groups:
        scenarios = by_group[group_id]
        intact_index = scenarios["no_attack_revisit"]
        destroyed_index = scenarios["break_revisit"]
        intact_record = records[intact_index]
        destroyed_record = records[destroyed_index]
        prompt_relative = intact_record["rgb_path"]
        prompt_path = ROOT / prompt_relative
        gt_intact = load_rgb(prompt_path)
        gt_destroyed = load_rgb(ROOT / destroyed_record["rgb_path"])
        mask_u8 = np.asarray(
            Image.open(ROOT / intact_record["mask_path"]).convert("L"), dtype=np.uint8)
        mask = mask_u8 > 0
        outside = ~mask
        patch_mask = cache["patch_masks"][intact_index]
        action = cache["actions"][intact_index]
        if torch.count_nonzero(action):
            raise ValueError(f"held-out stable action is not zero: {group_id}")

        baseline, baseline_latent, baseline_meta = generate(
            prompt_relative, cache["states"][intact_index], patch_mask, 0.0)
        if neutrality is None:
            neutral, neutral_latent, neutral_meta = generate(
                prompt_relative, cache["states"][intact_index],
                torch.zeros_like(patch_mask), active_gate)
            neutrality = {
                "group_id": group_id,
                "rgb_bitwise_equal": bool(np.array_equal(baseline, neutral)),
                "rgb_max_abs_difference": int(np.abs(
                    baseline.astype(np.int16) - neutral.astype(np.int16)).max()),
                "latent_bitwise_equal": bool(torch.equal(baseline_latent, neutral_latent)),
                "latent_max_abs_difference": float(
                    (baseline_latent - neutral_latent).abs().max()),
                "baseline_seconds": baseline_meta["seconds_raw"],
                "neutral_seconds": neutral_meta["seconds_raw"],
            }
            Image.fromarray(neutral).save(OUTPUT / f"{group_id}_neutral_zero_mask.png")

        generated_intact, intact_latent, intact_meta = generate(
            prompt_relative, cache["states"][intact_index], patch_mask, active_gate)
        generated_destroyed, destroyed_latent, destroyed_meta = generate(
            prompt_relative, cache["states"][destroyed_index], patch_mask, active_gate)
        diff = np.clip(
            np.abs(generated_intact.astype(np.int16) - generated_destroyed.astype(np.int16)) * 4,
            0, 255).astype(np.uint8)
        mask_visual = np.zeros_like(gt_intact)
        mask_visual[..., 0] = mask_u8

        prefix = OUTPUT / group_id
        Image.fromarray(gt_intact).save(prefix.with_name(f"{group_id}_gt_intact.png"))
        Image.fromarray(gt_destroyed).save(prefix.with_name(f"{group_id}_gt_destroyed.png"))
        Image.fromarray(baseline).save(prefix.with_name(f"{group_id}_baseline.png"))
        Image.fromarray(generated_intact).save(prefix.with_name(f"{group_id}_generated_intact.png"))
        Image.fromarray(generated_destroyed).save(prefix.with_name(f"{group_id}_generated_destroyed.png"))
        Image.fromarray(diff).save(prefix.with_name(f"{group_id}_condition_diff_x4.png"))
        Image.fromarray(mask_visual).save(prefix.with_name(f"{group_id}_mask.png"))
        saved_latents[f"{group_id}_baseline"] = baseline_latent
        saved_latents[f"{group_id}_intact"] = intact_latent
        saved_latents[f"{group_id}_destroyed"] = destroyed_latent

        intact_correct = region_mae(generated_intact, gt_intact, mask)
        intact_swapped = region_mae(generated_intact, gt_destroyed, mask)
        destroyed_correct = region_mae(generated_destroyed, gt_destroyed, mask)
        destroyed_swapped = region_mae(generated_destroyed, gt_intact, mask)
        correct_pair = (intact_correct + destroyed_correct) / 2.0
        swapped_pair = (intact_swapped + destroyed_swapped) / 2.0
        inside_effect = region_mae(generated_intact, generated_destroyed, mask)
        outside_effect = region_mae(generated_intact, generated_destroyed, outside)
        report = {
            "group_id": group_id,
            "target_block_id": intact_record["target_block_id"],
            "prompt_path": prompt_relative,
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
            "state_effect_inside_outside_ratio": inside_effect / max(outside_effect, 1e-12),
            "baseline_intact_mask_mae": region_mae(baseline, gt_intact, mask),
            "baseline_destroyed_mask_mae": region_mae(baseline, gt_destroyed, mask),
            "generation_seconds": {
                "baseline": baseline_meta["seconds_raw"],
                "intact": intact_meta["seconds_raw"],
                "destroyed": destroyed_meta["seconds_raw"],
            },
        }
        group_reports.append(report)
        tiles = [
            labeled_tile(gt_intact, f"{group_id} GT intact"),
            labeled_tile(baseline, "Original OASIS"),
            labeled_tile(generated_intact, "BridgeState: intact"),
            labeled_tile(generated_destroyed, "BridgeState: destroyed"),
            labeled_tile(gt_destroyed, "GT destroyed"),
            labeled_tile(diff, "|intact-destroyed| x4"),
        ]
        row = np.concatenate(tiles, axis=1)
        rows.append(row)
        video_frames.extend([row] * 15)

    contact = np.concatenate(rows, axis=0)
    Image.fromarray(contact).save(OUTPUT / "heldout_rgb_ab_contact_sheet.png")
    video_info = write_video(
        OUTPUT / "heldout_rgb_ab_demo.mp4",
        np.stack(video_frames), fps=FPS)
    torch.save(saved_latents, OUTPUT / "generated_latents.pt")

    mean = lambda key: sum(item[key] for item in group_reports) / len(group_reports)
    pair_wins = sum(item["correct_pair_wins"] for item in group_reports)
    state_wins = sum(
        int(item["intact_state_wins"]) + int(item["destroyed_state_wins"])
        for item in group_reports)
    required_pair_wins = math.ceil(0.75 * len(group_reports))
    required_state_wins = math.ceil(0.75 * 2 * len(group_reports))
    aggregate = {
        "correct_pair_groups": pair_wins,
        "groups": len(group_reports),
        "individual_state_wins": state_wins,
        "individual_state_comparisons": 2 * len(group_reports),
        "mean_correct_pair_mask_mae": mean("correct_pair_mask_mae"),
        "mean_swapped_pair_mask_mae": mean("swapped_pair_mask_mae"),
        "mean_correct_pair_advantage": mean("swapped_pair_mask_mae") - mean("correct_pair_mask_mae"),
        "mean_state_effect_inside_mask_mae": mean("state_effect_inside_mask_mae"),
        "mean_state_effect_outside_mask_mae": mean("state_effect_outside_mask_mae"),
        "mean_state_effect_inside_outside_ratio": mean("state_effect_inside_outside_ratio"),
        "mean_intact_correct_mask_mae": mean("intact_correct_mask_mae"),
        "mean_destroyed_correct_mask_mae": mean("destroyed_correct_mask_mae"),
        "max_destroyed_correct_mask_mae": max(
            item["destroyed_correct_mask_mae"] for item in group_reports),
    }
    acceptance = {
        "zero_mask_rgb_bitwise_neutral": neutrality["rgb_bitwise_equal"],
        "zero_mask_latent_bitwise_neutral": neutrality["latent_bitwise_equal"],
        "correct_pair_wins_at_least_75pct": pair_wins >= required_pair_wins,
        "individual_state_wins_at_least_75pct": state_wins >= required_state_wins,
        "positive_mean_correct_pair_advantage": aggregate["mean_correct_pair_advantage"] > 0,
        "mean_rgb_effect_stronger_inside_mask": aggregate["mean_state_effect_inside_outside_ratio"] > 1.0,
        "mean_intact_mask_mae_at_most_20": (
            aggregate["mean_intact_correct_mask_mae"] <= 20.0),
        "mean_destroyed_mask_mae_at_most_20": (
            aggregate["mean_destroyed_correct_mask_mae"] <= 20.0),
        "every_destroyed_mask_mae_at_most_20": (
            aggregate["max_destroyed_correct_mask_mae"] <= 20.0),
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"
    report = {
        "status": status,
        "claim_boundary": "one generated zero-action frame per held-out group; not a temporal rollout result",
        "acceptance_policy": (
            "relative state retrieval plus a provisional absolute 20-RGB-MAE "
            "quality floor; future experiments must preregister this floor"),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "trained_gate": trained_gate,
        "gate_scale": GATE_SCALE,
        "active_gate": active_gate,
        "engine": {
            "context_frames": 8,
            "ddim_steps": 10,
            "window_mode": "exact",
            "sampler": "ddim",
            "base_seed": engine.base_seed,
        },
        "neutrality": neutrality,
        "groups": group_reports,
        "aggregate": aggregate,
        "acceptance": acceptance,
        "video": video_info,
        "artifacts": {
            "contact_sheet": "heldout_rgb_ab_contact_sheet.png",
            "demo_video": "heldout_rgb_ab_demo.mp4",
            "latents": "generated_latents.pt",
        },
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
