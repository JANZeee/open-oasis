"""Locked 384-update Train-only Visual Coupler v7 main optimization."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from oasis_engine import OasisEngine
from overfit_spatial_adapter_transition_pair import (
    region_losses,
    safe_grad_norm_and_clip,
)
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
    load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
    save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
)
from train_visual_coupler_v7_smoke import (
    INITIAL_TRAIN_GATE,
    LEARNING_RATE,
    LOSS_WEIGHTS,
    PARAMETER_LIMIT,
    PROTOCOL_ID,
    REFERENCE_STRENGTH,
    RGB_PROBE_PAIR_IDS,
    SEED,
    TIMESTEPS,
    engine_neutrality,
    evaluate_probe,
    latent_regions,
    module_sha256,
    pair_index,
    pair_payload,
    predict_clean,
    rollout_snapshots_v7,
    sha256,
    write_probe_contact,
)


ROOT = Path(__file__).resolve().parent
ENDPOINT_SOURCE = ROOT / "outputs/visual_coupler_v7_train_cache"
TEMPORAL_SOURCE = ROOT / "outputs/visual_coupler_v7_temporal_cache"
OUTPUT = ROOT / "outputs/visual_coupler_v7_main_train"
UPDATES = 384
CHECKPOINT_UPDATES = (96, 192, 288, 384)
TEMPORAL_TIMESTEP = 99
TEMPORAL_WEIGHT = LOSS_WEIGHTS["temporal"]


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def endpoint_schedule(pair_ids: list[str]) -> list[str]:
    if len(pair_ids) != 192:
        raise RuntimeError(
            f"expected 192 endpoint pairs, got {len(pair_ids)}")
    schedule: list[str] = []
    for epoch in range(2):
        generator = np.random.default_rng(SEED + 10_000 + epoch)
        order = generator.permutation(len(pair_ids))
        schedule.extend(pair_ids[index] for index in order)
    if len(schedule) != UPDATES:
        raise RuntimeError("endpoint schedule length drifted")
    return schedule


def temporal_groups(records: list[dict]) -> dict[tuple[str, str], list[int]]:
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(records):
        groups.setdefault(
            (row["sequence_id"], row["state"]), []).append(index)
    for key, indices in groups.items():
        indices.sort(key=lambda index: records[index]["sequence_offset"])
        if (
                len(indices) != 4
                or [records[index]["sequence_offset"] for index in indices]
                != [0, 1, 2, 3]):
            raise RuntimeError(f"invalid temporal sequence: {key}")
    if len(groups) != 24:
        raise RuntimeError(
            f"expected 24 state-specific temporal groups, got {len(groups)}")
    return groups


def temporal_schedule(
        groups: dict[tuple[str, str], list[int]]
) -> list[dict]:
    units = []
    for key in sorted(groups):
        indices = groups[key]
        for left_offset in range(3):
            left = indices[left_offset]
            right = indices[left_offset + 1]
            units.append({
                "sequence_id": key[0],
                "state": key[1],
                "student_index": left,
                "teacher_index": right,
                "order": "forward",
            })
            units.append({
                "sequence_id": key[0],
                "state": key[1],
                "student_index": right,
                "teacher_index": left,
                "order": "reverse",
            })
    if len(units) != 144:
        raise RuntimeError(f"expected 144 temporal units, got {len(units)}")
    schedule: list[dict] = []
    cycle = 0
    while len(schedule) < UPDATES:
        generator = np.random.default_rng(SEED + 20_000 + cycle)
        order = generator.permutation(len(units))
        schedule.extend(dict(units[index]) for index in order)
        cycle += 1
    return schedule[:UPDATES]


def single_payload(
        cache: dict, records: list[dict],
        index: int, device: torch.device) -> dict:
    row = records[index]
    return {
        "record": row,
        "prompt": ROOT / row["prompt_rgb_path"],
        "targets": cache["target_latents"][index:index + 1, None].to(device),
        "references": cache[
            "reference_latents"][index:index + 1, None].to(device),
        "states": cache["states"][index:index + 1, None].to(device),
        "patch_masks": cache[
            "patch_masks"][index:index + 1, None].to(device),
        "latent_masks": cache[
            "latent_masks"][index:index + 1, None].to(device),
        "support_masks": cache[
            "support_masks"][index:index + 1, None].to(device),
        "poses": cache[
            "pose_features"][index:index + 1, None].to(device),
    }


def clean_from_payload(
        engine: OasisEngine, payload: dict,
        x_t: torch.Tensor, *, requires_grad: bool) -> torch.Tensor:
    engine.reset(str(payload["prompt"]))
    context = torch.enable_grad() if requires_grad else torch.no_grad()
    with context:
        return predict_clean(
            engine, x_t, TEMPORAL_TIMESTEP,
            payload["states"], payload["patch_masks"],
            payload["references"], payload["poses"],
            payload["support_masks"], payload["latent_masks"])


def independent_temporal_loss(
        engine: OasisEngine, temporal_cache: dict,
        temporal_records: list[dict], unit: dict,
        noise_seed: int) -> torch.Tensor:
    student = single_payload(
        temporal_cache, temporal_records,
        unit["student_index"], engine.device)
    teacher = single_payload(
        temporal_cache, temporal_records,
        unit["teacher_index"], engine.device)

    engine.reset(str(student["prompt"]))
    student_snapshots, _ = rollout_snapshots_v7(
        engine, student, 0, noise_seed)
    engine.reset(str(teacher["prompt"]))
    teacher_snapshots, _ = rollout_snapshots_v7(
        engine, teacher, 0, noise_seed)

    student_clean = clean_from_payload(
        engine, student, student_snapshots[TEMPORAL_TIMESTEP],
        requires_grad=True)
    teacher_clean = clean_from_payload(
        engine, teacher, teacher_snapshots[TEMPORAL_TIMESTEP],
        requires_grad=False)
    predicted_delta = student_clean - teacher_clean.detach()
    target_delta = student["targets"] - teacher["targets"]
    union_mask = torch.maximum(
        student["latent_masks"], teacher["latent_masks"])
    error = (predicted_delta - target_delta).square()
    loss = region_losses(error, union_mask).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite independent temporal loss")
    return loss


def mps_memory() -> dict[str, int | None]:
    result: dict[str, int | None] = {
        "current_allocated_bytes": None,
        "driver_allocated_bytes": None,
    }
    if not torch.backends.mps.is_available():
        return result
    if hasattr(torch.mps, "current_allocated_memory"):
        result["current_allocated_bytes"] = int(
            torch.mps.current_allocated_memory())
    if hasattr(torch.mps, "driver_allocated_memory"):
        result["driver_allocated_bytes"] = int(
            torch.mps.driver_allocated_memory())
    return result


def strict_checkpoint(
        path: Path,
        adapter: GeometryBoundedSceneConditionedVisualCoupler,
        update: int) -> dict:
    save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
        path, adapter,
        extra={
            "status": "UNSELECTED_V7_MAIN_CANDIDATE",
            "protocol_id": PROTOCOL_ID,
            "update": update,
            "selection_role": "candidate; Dev only",
            "train_metrics_must_not_select": True,
        })
    restored = GeometryBoundedSceneConditionedVisualCoupler(
        state_dim=adapter.state_dim,
        hidden_size=adapter.hidden_size,
        state_bottleneck=adapter.state_bottleneck,
        token_bottleneck=adapter.token_bottleneck,
        pose_dim=adapter.pose_dim,
        state_feature_indices=adapter.state_feature_indices,
        context_kernel_size=adapter.context_kernel_size)
    payload = (
        load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
            path, restored))
    strict = all(
        torch.equal(value.detach().cpu(), restored.state_dict()[name])
        for name, value in adapter.state_dict().items())
    if not strict or payload["extra"]["update"] != update:
        raise RuntimeError(f"checkpoint round-trip failed at update {update}")
    return {
        "update": update,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "strict_roundtrip": strict,
        "module_sha256": module_sha256(adapter),
    }


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 main output must be new or empty; do not overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint_root = OUTPUT / "checkpoints"
    checkpoint_root.mkdir()
    curve_path = OUTPUT / "curve.jsonl"

    endpoint_report = json.loads(
        (ENDPOINT_SOURCE / "report.json").read_text(encoding="utf-8"))
    temporal_report = json.loads(
        (TEMPORAL_SOURCE / "report.json").read_text(encoding="utf-8"))
    if endpoint_report.get("status") != "PASS_V7_TRAIN_CACHE":
        raise RuntimeError("endpoint Train cache is not PASS")
    if temporal_report.get("status") != "PASS_V7_TEMPORAL_CACHE":
        raise RuntimeError("temporal Train cache is not PASS")

    endpoint_cache = torch.load(
        ENDPOINT_SOURCE / "train_cache.pt",
        map_location="cpu", weights_only=True)
    temporal_cache = torch.load(
        TEMPORAL_SOURCE / "temporal_cache.pt",
        map_location="cpu", weights_only=True)
    endpoint_records = load_jsonl(
        ENDPOINT_SOURCE / "train_manifest.jsonl")
    temporal_records = load_jsonl(
        TEMPORAL_SOURCE / "temporal_manifest.jsonl")
    if (
            len(endpoint_records) != 384
            or len(temporal_records) != 96
            or any(
                row["split"] != "train"
                or row["scene_id"].startswith(("v7_d", "v7_x"))
                for row in endpoint_records + temporal_records)):
        raise RuntimeError("main run received non-Train records")
    if torch.count_nonzero(temporal_cache["actions"]).item() != 0:
        raise RuntimeError("temporal cache is not pose-only")

    endpoint_pairs = pair_index(endpoint_records)
    endpoint_run_order = endpoint_schedule(sorted(endpoint_pairs))
    dynamic_groups = temporal_groups(temporal_records)
    dynamic_run_order = temporal_schedule(dynamic_groups)

    if not torch.backends.mps.is_available():
        raise RuntimeError("v7 main training requires MPS")
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact",
        sampler="ddim", oasis_ckpt="oasis500m.pt",
        vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    adapter = engine.install_spatial_state_adapter(
        None, state_dim=64, bottleneck=128,
        architecture="geometry_bounded_scene_conditioned_v7",
        token_bottleneck=64, pose_dim=6)
    if not isinstance(
            adapter, GeometryBoundedSceneConditionedVisualCoupler):
        raise RuntimeError("wrong v7 Visual Coupler installed")
    parameters = sum(value.numel() for value in adapter.parameters())
    if parameters != 237_378 or parameters >= PARAMETER_LIMIT:
        raise RuntimeError(f"v7 parameter budget drifted: {parameters}")

    first_endpoint = pair_payload(
        endpoint_cache, endpoint_records, endpoint_pairs,
        endpoint_run_order[0], engine.device)
    initial_neutrality = engine_neutrality(
        engine, adapter, first_endpoint)
    if not all(initial_neutrality.values()):
        raise RuntimeError(
            f"initial v7 neutrality failed: {initial_neutrality}")
    initial_module = module_sha256(adapter)

    before_probe, before_images = evaluate_probe(
        engine, endpoint_cache, endpoint_records,
        endpoint_pairs, RGB_PROBE_PAIR_IDS)
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)

    optimizer.zero_grad(set_to_none=True)
    preflight_temporal = independent_temporal_loss(
        engine, temporal_cache, temporal_records,
        dynamic_run_order[0], SEED + 30_000)
    (TEMPORAL_WEIGHT * preflight_temporal).backward()
    preflight_gradient_norm, _, _ = safe_grad_norm_and_clip(adapter)
    if (
            float(preflight_temporal.detach().cpu()) <= 0.0
            or not math.isfinite(preflight_gradient_norm)
            or preflight_gradient_norm <= 0.0):
        raise RuntimeError("dynamic temporal gradient preflight failed")
    optimizer.zero_grad(set_to_none=True)

    curve = []
    candidates = []
    training_started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        update_started = time.perf_counter()
        pair_id = endpoint_run_order[update - 1]
        dynamic_unit = dynamic_run_order[update - 1]
        payload = pair_payload(
            endpoint_cache, endpoint_records,
            endpoint_pairs, pair_id, engine.device)
        optimizer.zero_grad(set_to_none=True)
        component_totals = {
            "roi": 0.0,
            "boundary": 0.0,
            "outside": 0.0,
            "state_rank": 0.0,
        }
        main_replays = 0
        for item in range(2):
            engine.reset(str(payload["prompt"]))
            snapshots, _ = rollout_snapshots_v7(
                engine, payload, item,
                SEED + update * 1_000 + item)
            swapped = 1 - item
            regions = latent_regions(payload, item)
            for timestep in TIMESTEPS:
                x_t = snapshots[timestep]
                correct = predict_clean(
                    engine, x_t, timestep,
                    payload["states"][item:item + 1],
                    payload["patch_masks"][item:item + 1],
                    payload["references"][item:item + 1],
                    payload["poses"][item:item + 1],
                    payload["support_masks"][item:item + 1],
                    payload["latent_masks"][item:item + 1])
                wrong = predict_clean(
                    engine, x_t, timestep,
                    payload["states"][swapped:swapped + 1],
                    payload["patch_masks"][item:item + 1],
                    payload["references"][swapped:swapped + 1],
                    payload["poses"][swapped:swapped + 1],
                    payload["support_masks"][item:item + 1],
                    payload["latent_masks"][item:item + 1])
                error = (
                    correct - payload["targets"][item:item + 1]).square()
                wrong_error = (
                    wrong - payload["targets"][item:item + 1]).square()
                roi = region_losses(error, regions["roi"]).mean()
                boundary = region_losses(
                    error, regions["boundary"]).mean()
                outside = region_losses(
                    error, regions["outside"]).mean()
                wrong_roi = region_losses(
                    wrong_error, regions["roi"]).mean()
                state_rank = F.softplus(roi - wrong_roi)
                main_loss = (
                    LOSS_WEIGHTS["roi"] * roi
                    + LOSS_WEIGHTS["boundary"] * boundary
                    + LOSS_WEIGHTS["outside"] * outside
                    + LOSS_WEIGHTS["state_rank"] * state_rank)
                if not torch.isfinite(main_loss):
                    raise RuntimeError(
                        f"non-finite main loss: update={update}, t={timestep}")
                (main_loss / (2 * len(TIMESTEPS))).backward()
                main_replays += 1
                for key, value in (
                        ("roi", roi), ("boundary", boundary),
                        ("outside", outside),
                        ("state_rank", state_rank)):
                    component_totals[key] += float(value.detach().cpu())

        temporal = independent_temporal_loss(
            engine, temporal_cache, temporal_records,
            dynamic_unit, SEED + 1_000_000 + update)
        (TEMPORAL_WEIGHT * temporal).backward()
        gradient_norm, gradient_max, gradient_scale = (
            safe_grad_norm_and_clip(adapter))
        if (
                not math.isfinite(gradient_norm)
                or gradient_norm <= 0.0
                or any(
                    parameter.grad is not None
                    for parameter in engine.model.parameters())
                or any(
                    parameter.grad is not None
                    for parameter in engine.vae.parameters())):
            raise RuntimeError(
                f"gradient ownership/finiteness failed at update {update}")
        optimizer.step()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        row = {
            "update": update,
            "endpoint_pair_id": pair_id,
            "temporal_sequence_id": dynamic_unit["sequence_id"],
            "temporal_state": dynamic_unit["state"],
            "temporal_order": dynamic_unit["order"],
            "mean_components": {
                key: value / main_replays
                for key, value in component_totals.items()},
            "temporal": float(temporal.detach().cpu()),
            "weighted_total_from_component_means": (
                LOSS_WEIGHTS["roi"]
                * component_totals["roi"] / main_replays
                + LOSS_WEIGHTS["boundary"]
                * component_totals["boundary"] / main_replays
                + LOSS_WEIGHTS["outside"]
                * component_totals["outside"] / main_replays
                + LOSS_WEIGHTS["state_rank"]
                * component_totals["state_rank"] / main_replays
                + TEMPORAL_WEIGHT * float(temporal.detach().cpu())),
            "gradient_norm_before_clip": gradient_norm,
            "gradient_max_abs_before_clip": gradient_max,
            "gradient_clip_scale": gradient_scale,
            "gate": float(adapter.gate.detach().cpu()),
            "update_seconds": time.perf_counter() - update_started,
            "mps_memory": mps_memory(),
        }
        curve.append(row)
        with curve_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        if update in CHECKPOINT_UPDATES:
            candidate = strict_checkpoint(
                checkpoint_root / f"visual_coupler_v7_u{update:03d}.pt",
                adapter, update)
            candidates.append(candidate)
        if update == 1 or update % 8 == 0:
            print(json.dumps({
                "update": update,
                "endpoint_pair_id": pair_id,
                "temporal": row["temporal"],
                "weighted_total": row[
                    "weighted_total_from_component_means"],
                "gradient_norm": gradient_norm,
                "gate": row["gate"],
                "update_seconds": row["update_seconds"],
                "checkpoint_saved": update in CHECKPOINT_UPDATES,
            }), flush=True)

    training_seconds = time.perf_counter() - training_started
    adapter.eval()
    after_probe, after_images = evaluate_probe(
        engine, endpoint_cache, endpoint_records,
        endpoint_pairs, RGB_PROBE_PAIR_IDS)
    contact_path = OUTPUT / "train_only_rgb_before_after.png"
    write_probe_contact(
        contact_path, before_images, after_images,
        before_label="before training", after_label="after training")

    final_gate = adapter.gate.detach().clone()
    final_module_before_neutrality = module_sha256(adapter)
    final_neutrality = engine_neutrality(
        engine, adapter, first_endpoint)
    with torch.no_grad():
        adapter.gate.copy_(final_gate)
    final_module_after_neutrality = module_sha256(adapter)
    if (
            not all(final_neutrality.values())
            or final_module_before_neutrality
            != final_module_after_neutrality):
        raise RuntimeError("final neutrality/weight restoration failed")

    checks = {
        "endpoint_train_cache_only": True,
        "temporal_train_cache_only": True,
        "dev_test_paths_not_indexed": not any(
            row["split"] != "train"
            or row["scene_id"].startswith(("v7_d", "v7_x"))
            for row in endpoint_records + temporal_records),
        "parameter_budget_below_one_million": parameters < PARAMETER_LIMIT,
        "all_updates_completed": len(curve) == UPDATES,
        "all_losses_finite": all(
            math.isfinite(value)
            for row in curve
            for value in (
                *row["mean_components"].values(),
                row["temporal"],
                row["weighted_total_from_component_means"])),
        "all_temporal_losses_positive": all(
            row["temporal"] > 0.0 for row in curve),
        "all_gradients_positive_finite": all(
            math.isfinite(row["gradient_norm_before_clip"])
            and row["gradient_norm_before_clip"] > 0.0
            for row in curve),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_weights_changed": module_sha256(adapter) != initial_module,
        "four_candidates_saved": len(candidates) == 4,
        "all_candidates_strict_roundtrip": all(
            row["strict_roundtrip"] for row in candidates),
        **{
            f"initial_{key}": value
            for key, value in initial_neutrality.items()},
        **{
            f"final_{key}": value
            for key, value in final_neutrality.items()},
    }
    status = (
        "PASS_V7_MAIN_TRAIN"
        if all(checks.values()) else "FAIL_V7_MAIN_TRAIN")
    report = {
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "scope": (
            "six Train scenes; 384-update optimization; "
            "no Dev/Test access or checkpoint selection"),
        "configuration": {
            "seed": SEED,
            "updates": UPDATES,
            "checkpoint_updates": list(CHECKPOINT_UPDATES),
            "timesteps": list(TIMESTEPS),
            "temporal_timestep": TEMPORAL_TIMESTEP,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "initial_train_gate": INITIAL_TRAIN_GATE,
            "reference_strength_all_ddim_steps": REFERENCE_STRENGTH,
            "loss_weights": LOSS_WEIGHTS,
            "endpoint_schedule": (
                "two independently seeded permutations of 192 Train pairs"),
            "temporal_schedule": (
                "seeded permutations of 144 ordered adjacent units, "
                "truncated/repeated to 384"),
            "temporal_semantics": (
                "teacher-forced pose-conditioned; independent prompts/DDIM; "
                "teacher stop-gradient; not action-conditioned"),
        },
        "parameters": {
            "visual_coupler_v7": parameters,
            "limit": PARAMETER_LIMIT,
        },
        "preflight": {
            "temporal_loss": float(preflight_temporal.detach().cpu()),
            "gradient_norm_before_clip": preflight_gradient_norm,
        },
        "checks": checks,
        "candidates": candidates,
        "training": {
            "elapsed_seconds": training_seconds,
            "updates_per_second": UPDATES / training_seconds,
            "curve_path": str(curve_path.relative_to(ROOT)),
            "first_update": curve[0],
            "last_update": curve[-1],
            "temporal_loss_range": [
                min(row["temporal"] for row in curve),
                max(row["temporal"] for row in curve),
            ],
            "temporal_loss_mean": (
                sum(row["temporal"] for row in curve) / len(curve)),
        },
        "train_only_rgb_diagnostic": {
            "before": before_probe,
            "after": after_probe,
            "relative_change": (
                after_probe["mean_roi_rgb_mae"]
                / before_probe["mean_roi_rgb_mae"] - 1.0),
            "selection_role": "none; diagnostic only",
            "contact_sheet": str(contact_path.relative_to(ROOT)),
        },
        "artifacts": {
            "endpoint_cache_report": str(
                (ENDPOINT_SOURCE / "report.json").relative_to(ROOT)),
            "temporal_cache_report": str(
                (TEMPORAL_SOURCE / "report.json").relative_to(ROOT)),
            "method_contract": (
                "research/VISUAL_COUPLER_V7_METHOD_CONTRACT_2026-07-28.md"),
            "temporal_amendment": (
                "research/"
                "VISUAL_COUPLER_V7_TEMPORAL_AMENDMENT_2026-07-28.md"),
            "contact_sheet": str(contact_path.relative_to(ROOT)),
        },
        "claim_boundary": (
            "PASS establishes a completed Train-only optimization and candidate "
            "set, not visual improvement, checkpoint selection, Dev transfer "
            "or Test performance"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": status,
        "elapsed_seconds": training_seconds,
        "candidate_updates": [
            row["update"] for row in candidates],
        "train_only_rgb_relative_change": report[
            "train_only_rgb_diagnostic"]["relative_change"],
        "temporal_loss_mean": report[
            "training"]["temporal_loss_mean"],
    }, ensure_ascii=False, indent=2))
    if status != "PASS_V7_MAIN_TRAIN":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
