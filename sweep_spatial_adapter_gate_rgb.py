"""Diagnostic RGB sweep: determine whether the learned gate is merely too weak."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from oasis_engine import OasisEngine


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter"
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_SWEEP_OUTPUT", "outputs/spatial_adapter_gate_sweep")
CHECKPOINT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_CHECKPOINT",
    "outputs/spatial_state_adapter/spatial_adapter_best.pt")
GROUP_ID = os.environ.get("SPATIAL_ADAPTER_GROUP", "g12")
SCALES = tuple(float(value) for value in os.environ.get(
    "SPATIAL_ADAPTER_GATE_SCALES", "0,0.5,1,2,4,8").split(","))


def load_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def mae(left, right, mask):
    error = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weight = mask[..., None].astype(np.float32)
    return float((error * weight).sum() / (weight.sum() * 3.0))


def tile(array, label):
    image = Image.fromarray(array).resize((320, 180), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (320, 206), "black")
    canvas.paste(image, (0, 26))
    ImageDraw.Draw(canvas).text((8, 7), label, fill="white")
    return np.asarray(canvas)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(SOURCE / "canonical_latents.pt", weights_only=True)
    records = [json.loads(line) for line in
               (SOURCE / "canonical_manifest.jsonl").read_text().splitlines() if line]
    scenarios = {
        record["scenario"]: index for index, record in enumerate(records)
        if record["group_id"] == GROUP_ID
    }
    intact_index = scenarios["no_attack_revisit"]
    destroyed_index = scenarios["break_revisit"]
    intact_record = records[intact_index]
    destroyed_record = records[destroyed_index]
    prompt = intact_record["rgb_path"]
    gt_intact = load_rgb(ROOT / prompt)
    gt_destroyed = load_rgb(ROOT / destroyed_record["rgb_path"])
    mask = np.asarray(Image.open(ROOT / intact_record["mask_path"]).convert("L")) > 0
    outside = ~mask
    patch_mask = cache["patch_masks"][intact_index]

    engine = OasisEngine(context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    learned_gate = float(adapter.gate.detach().cpu())
    engine.base_seed = 7120713

    def generate(index, gate):
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt)
        engine.set_next_spatial_state_condition(cache["states"][index], patch_mask)
        return engine.step(torch.zeros(25))["frame"]

    intact_tiles, destroyed_tiles, reports = [], [], []
    for scale in SCALES:
        gate = learned_gate * scale
        generated_intact = generate(intact_index, gate)
        generated_destroyed = generate(destroyed_index, gate)
        Image.fromarray(generated_intact).save(
            OUTPUT / f"{GROUP_ID}_scale_{scale:g}_intact.png")
        Image.fromarray(generated_destroyed).save(
            OUTPUT / f"{GROUP_ID}_scale_{scale:g}_destroyed.png")
        intact_correct = mae(generated_intact, gt_intact, mask)
        intact_swapped = mae(generated_intact, gt_destroyed, mask)
        destroyed_correct = mae(generated_destroyed, gt_destroyed, mask)
        destroyed_swapped = mae(generated_destroyed, gt_intact, mask)
        inside = mae(generated_intact, generated_destroyed, mask)
        outside_value = mae(generated_intact, generated_destroyed, outside)
        reports.append({
            "scale": scale,
            "gate": gate,
            "intact_correct_mask_mae": intact_correct,
            "intact_swapped_mask_mae": intact_swapped,
            "destroyed_correct_mask_mae": destroyed_correct,
            "destroyed_swapped_mask_mae": destroyed_swapped,
            "both_states_win": intact_correct < intact_swapped and destroyed_correct < destroyed_swapped,
            "correct_pair_mask_mae": (intact_correct + destroyed_correct) / 2,
            "swapped_pair_mask_mae": (intact_swapped + destroyed_swapped) / 2,
            "inside_effect_mae": inside,
            "outside_effect_mae": outside_value,
            "inside_outside_ratio": inside / max(outside_value, 1e-12),
        })
        intact_tiles.append(tile(generated_intact, f"intact gate x{scale:g}"))
        destroyed_tiles.append(tile(generated_destroyed, f"destroyed gate x{scale:g}"))

    sheet = np.concatenate([
        np.concatenate(intact_tiles, axis=1),
        np.concatenate(destroyed_tiles, axis=1),
    ], axis=0)
    artifact = f"{GROUP_ID}_gate_sweep_contact_sheet.png"
    Image.fromarray(sheet).save(OUTPUT / artifact)
    best = min(reports, key=lambda item: item["correct_pair_mask_mae"])
    report = {
        "status": "DIAGNOSTIC_COMPLETE",
        "question": "can gate scaling alone make the destroyed state visually obey?",
        "group_id": GROUP_ID,
        "learned_gate": learned_gate,
        "scales": reports,
        "best_by_correct_pair_mask_mae": best,
        "any_scale_both_states_win": any(item["both_states_win"] for item in reports),
        "artifact": artifact,
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
