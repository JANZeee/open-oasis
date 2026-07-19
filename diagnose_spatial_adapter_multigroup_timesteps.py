"""Read-only exact-DDIM10 retrieval diagnosis on the locked validation groups."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from oasis_engine import OasisEngine
from overfit_spatial_adapter_transition_pair import current_diffusion, region_losses
from train_spatial_adapter_multigroup_cached import (
    EXACT_DDIM10_TIMESTEPS,
    SOURCE,
    VALIDATION_GROUPS,
    build_groups,
    group_payload,
    sha256,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_DIAGNOSIS_OUTPUT",
    "outputs/spatial_adapter_multigroup_diagnosis",
)
_base_checkpoint = os.environ.get(
    "SPATIAL_ADAPTER_DIAGNOSIS_BASE_CHECKPOINT",
    "outputs/spatial_state_adapter/spatial_adapter_best.pt")
CHECKPOINTS = {}
if _base_checkpoint.lower() != "none":
    CHECKPOINTS["base"] = ROOT / _base_checkpoint
CHECKPOINTS["trained"] = ROOT / os.environ.get(
    "SPATIAL_ADAPTER_DIAGNOSIS_CHECKPOINT",
    "outputs/spatial_adapter_multigroup_ddim10/multigroup_adapter.pt")
DIAGNOSIS_GROUPS = tuple(
    item.strip()
    for item in os.environ.get(
        "SPATIAL_ADAPTER_DIAGNOSIS_GROUPS",
        ",".join(VALIDATION_GROUPS)).split(",")
    if item.strip())
SEED = 20261714


@torch.inference_mode()
def diagnose_group(engine: OasisEngine, payload: dict, seed: int) -> dict:
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    rows = []
    for timestep in EXACT_DDIM10_TIMESTEPS:
        for item, state_name in enumerate(("destroyed", "intact")):
            current_t = torch.tensor([[timestep]], device=engine.device)
            noisy, target = current_diffusion(
                payload["targets"][item:item + 1], current_t,
                engine.alphas_cumprod, generator)
            correct = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=payload["states"][item:item + 1],
                spatial_mask=payload["patch_masks"][item:item + 1])
            swapped = engine._forward_one(
                noisy, timestep, action, position,
                spatial_state=payload["states"][1 - item:2 - item],
                spatial_mask=payload["patch_masks"][item:item + 1])
            correct_loss = float(region_losses(
                (correct - target).square(),
                payload["latent_masks"][item:item + 1])[0].cpu())
            swapped_loss = float(region_losses(
                (swapped - target).square(),
                payload["latent_masks"][item:item + 1])[0].cpu())
            rows.append({
                "timestep": timestep,
                "target_state": state_name,
                "correct_loss": correct_loss,
                "swapped_loss": swapped_loss,
                "margin": swapped_loss - correct_loss,
                "hit": correct_loss < swapped_loss,
            })
    return {"rows": rows}


def summarize(groups: list[dict]) -> dict:
    by_timestep = []
    for timestep in EXACT_DDIM10_TIMESTEPS:
        rows = [
            row for group in groups for row in group["rows"]
            if row["timestep"] == timestep
        ]
        by_timestep.append({
            "timestep": timestep,
            "retrieval_accuracy": sum(row["hit"] for row in rows) / len(rows),
            "mean_margin": sum(row["margin"] for row in rows) / len(rows),
            "comparisons": len(rows),
        })
    by_state = []
    for state_name in ("destroyed", "intact"):
        rows = [
            row for group in groups for row in group["rows"]
            if row["target_state"] == state_name
        ]
        by_state.append({
            "target_state": state_name,
            "retrieval_accuracy": sum(row["hit"] for row in rows) / len(rows),
            "mean_margin": sum(row["margin"] for row in rows) / len(rows),
            "mean_correct_loss": (
                sum(row["correct_loss"] for row in rows) / len(rows)),
            "mean_swapped_loss": (
                sum(row["swapped_loss"] for row in rows) / len(rows)),
            "comparisons": len(rows),
        })
    all_rows = [row for group in groups for row in group["rows"]]
    return {
        "overall_retrieval_accuracy": (
            sum(row["hit"] for row in all_rows) / len(all_rows)),
        "overall_mean_margin": (
            sum(row["margin"] for row in all_rows) / len(all_rows)),
        "by_timestep": by_timestep,
        "by_target_state": by_state,
    }


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("diagnosis requires MPS")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(
        SOURCE / "canonical_latents.pt", map_location="cpu", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "canonical_manifest.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    groups = build_groups(records)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    report = {
        "purpose": "read-only per-timestep diagnosis before any repair training",
        "diagnosis_groups": list(DIAGNOSIS_GROUPS),
        "untouched_groups_loaded": [],
        "timesteps": list(EXACT_DDIM10_TIMESTEPS),
        "checkpoints": {},
    }
    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():
        engine.install_spatial_state_adapter(checkpoint_path)
        group_reports = []
        for offset, group_id in enumerate(DIAGNOSIS_GROUPS):
            payload = group_payload(cache, records, groups, group_id, engine.device)
            engine.reset(payload["prompt"])
            diagnosed = diagnose_group(engine, payload, SEED + offset)
            group_reports.append({"group_id": group_id, **diagnosed})
        report["checkpoints"][checkpoint_name] = {
            "path": str(checkpoint_path.relative_to(ROOT)),
            "sha256": sha256(checkpoint_path),
            "summary": summarize(group_reports),
            "groups": group_reports,
        }
        print(json.dumps({
            "checkpoint": checkpoint_name,
            **report["checkpoints"][checkpoint_name]["summary"],
        }), flush=True)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
