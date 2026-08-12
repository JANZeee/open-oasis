#!/usr/bin/env python3
"""Render a compact H12 break -> turn -> place -> turn gameplay demo.

The world layer is deliberately restricted to frozen-OASIS outputs.  The
initial intact view is generated here with the same H12 version-selected noisy
map sampler used by the latest routing run; the destroyed and placed views are
the saved H12 r2 frozen-OASIS outputs.  No raw Minecraft target RGB, proxy
block, crack overlay, or traditional world object is placed in the video.

``HybridRenderer`` adds only the presentation layer (crosshair, hotbar, hand
and tool).  The two inventory updates in that HUD are replayed from the H12
State Spine event trace: break at t120 (0 -> 1) and place at t296 (1 -> 0).
The resulting video intentionally contains no title cards, labels, or
explanatory text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

import run_state_spine_h12_multianchor_map_routing as h12_map
from hybrid_renderer import HybridRenderer, HybridUIState
from state_spine_h11_replay import project_session
from video_io import probe_video, read_video, write_video


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_h12_break_place_hud_demo"
ROUTING_OUTPUT = ROOT / "outputs/state_spine_h12_multianchor_map_r2"
FPS = 12
DEMO_SEED_BASE = 2026081012 + 900_000

# ``HybridRenderer`` is a historical presentation layout.  These indices are
# visual slots only; H12's authoritative Java receipts remain physical slot 1
# (shovel) and physical slot 2 (dirt), recorded verbatim in the report.
PRESENTATION_SHOVEL_SLOT = 3
PRESENTATION_BLOCK_SLOT = 0
DIRT_INVENTORY = {2: 1}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_mp4(path: Path) -> np.ndarray:
    frames, _, _ = read_video(path)
    array = frames.numpy().astype(np.uint8, copy=False)
    if array.shape != (4, 360, 640, 3):
        raise RuntimeError(f"unexpected H12 visual artifact shape {array.shape}: {path}")
    return np.ascontiguousarray(array)


def build_v0_specs() -> tuple[
        dict[str, Any], list[dict[str, Any]], list[dict[str, Any]],
]:
    """Create v0 map routes from R RGB and E non-visual metadata only.

    H12's scored r2 artifact deliberately evaluates only v1/v2.  This helper
    produces the missing v0 *world-model output* for the presentation video;
    it never opens any evaluation RGB image or runs a metric.
    """
    reference, evaluation, _ = h12_map.h12_sources()
    (reference_session, _evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, _evaluation_rgb) = h12_map.assert_raw_contract(
         reference, evaluation)

    version = 0
    prompt_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
    action_start_tick = int(evaluation["center_calibration_ticks_by_version"][str(version)])
    ref_center_yaw = float(reference_ticks[prompt_tick]["player"]["yaw_deg"])
    eval_center_yaw = float(evaluation_ticks[action_start_tick]["player"]["yaw_deg"])

    specs: list[dict[str, Any]] = []
    for query_tick_raw in evaluation["anchor_ticks_by_version"][str(version)]:
        query_tick = int(query_tick_raw)
        query = evaluation_ticks[query_tick]["player"]
        query_offset = h12_map.wrapped_yaw_delta(
            float(query["yaw_deg"]), eval_center_yaw)
        source_tick, source_offset, residual = h12_map.choose_reference_anchor(
            reference, reference_ticks, version, query_offset)
        if source_tick > query_tick:
            raise RuntimeError("v0 demo map would select a future reference tick")
        if abs(float(residual)) > 3.001:
            raise RuntimeError(f"v0 demo map residual is too large: {residual}")
        source = reference_ticks[source_tick]["player"]
        if abs(h12_map.wrapped_yaw_delta(float(source["yaw_deg"]), ref_center_yaw)
               - float(source_offset)) > 1.0e-6:
            raise RuntimeError("v0 source yaw metadata is inconsistent")
        source_sidecar = h12_map.sidecar_path(reference_session, version, source_tick)
        sidecar = h12_map.read_json(source_sidecar)
        if int(sidecar.get("tracked_object_version", -1)) != version:
            raise RuntimeError("v0 map selected an incorrect lifecycle version")
        specs.append({
            "version": version,
            "state_name": "intact",
            "prompt_tick": prompt_tick,
            "prompt_rgb": reference_rgb[prompt_tick],
            "query_tick": query_tick,
            "query_yaw_offset_deg": float(query_offset),
            "map_source_tick": int(source_tick),
            "map_source_yaw_offset_deg": float(source_offset),
            "map_residual_yaw_deg": float(residual),
            "map_source_rgb": reference_rgb[source_tick],
            "map_source_sidecar": source_sidecar,
            "action_start_tick": action_start_tick,
            "source_yaw_deg": float(source["yaw_deg"]),
            "query_yaw_deg": float(query["yaw_deg"]),
        })
    if len(specs) != 4:
        raise AssertionError("H12 v0 demo expects four small-yaw queries")
    return reference, specs, evaluation_ticks


def make_v0_world_outputs(cache_path: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate or load four present-state frozen-OASIS frames."""
    manifest_path = cache_path.with_suffix(".json")
    if cache_path.is_file() and manifest_path.is_file():
        frames = np.load(cache_path)["frames"]
        manifest = read_json(manifest_path)
        if (frames.shape == (4, 360, 640, 3)
                and manifest.get("protocol") == "h12_v0_demo_noisy_map_v1"
                and manifest.get("oasis_frozen") is True
                and manifest.get("visual_coupler_enabled") is False):
            return frames.astype(np.uint8, copy=False), manifest["routes"]
        raise RuntimeError("refusing to reuse an incompatible v0 demo cache")

    if not torch.backends.mps.is_available():
        raise RuntimeError("H12 presentation generation requires local MPS")
    reference, specs, evaluation_ticks = build_v0_specs()
    engine = h12_map.OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    if engine.spatial_state_adapter is not None or engine.memory:
        raise RuntimeError("H12 presentation requires Coupler and WorldMem disabled")

    outputs: list[np.ndarray] = []
    routes: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        result = h12_map.generate_one(
            engine, spec, evaluation_ticks, condition="noisy_map",
            task_seed=DEMO_SEED_BASE + index)
        outputs.append(result["frame"])
        routes.append({
            "query_tick": int(spec["query_tick"]),
            "query_yaw_offset_deg": float(spec["query_yaw_offset_deg"]),
            "source_tick": int(spec["map_source_tick"]),
            "source_yaw_offset_deg": float(spec["map_source_yaw_offset_deg"]),
            "residual_yaw_deg": float(spec["map_residual_yaw_deg"]),
            "map_mask_coverage": float(result["map"]["map_mask_coverage"]),
            "source_rgb": str(spec["map_source_rgb"].relative_to(ROOT)),
            "source_sidecar": str(spec["map_source_sidecar"].relative_to(ROOT)),
        })
    frames = np.stack(outputs).astype(np.uint8, copy=False)
    if not np.isfinite(frames).all() or frames.shape != (4, 360, 640, 3):
        raise RuntimeError("v0 OASIS presentation output is invalid")
    np.savez_compressed(cache_path, frames=frames)
    manifest = {
        "protocol": "h12_v0_demo_noisy_map_v1",
        "reference_scene_contract_sha256": reference["scene_contract_sha256"],
        "oasis_frozen": True,
        "vae_frozen": True,
        "visual_coupler_enabled": False,
        "generated_map_writes": 0,
        "clean_x0_reference_enabled": False,
        "evaluation_rgb_opened": False,
        "routes": routes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return frames, routes


def assert_h12_interaction_contract() -> dict[str, Any]:
    """Replay the actual H12 session and extract the two authoritative events."""
    reference, _evaluation, _report = h12_map.h12_sources()
    session = ROOT / reference["session"]
    records = project_session(session)
    destroyed = records[120]
    placed = records[296]
    destroyed_events = [event.kind for event in destroyed.result.events]
    placed_events = [event.kind for event in placed.result.events]
    if destroyed_events != ["block_damaged", "block_destroyed"]:
        raise RuntimeError(f"unexpected H12 destroy events: {destroyed_events}")
    if placed_events != ["block_placed"]:
        raise RuntimeError(f"unexpected H12 place events: {placed_events}")
    if (destroyed.snapshot["inventory"] != {2: 1}
            or placed.snapshot["inventory"] != {}
            or destroyed.snapshot["object_lifecycle_version"] != 1
            or placed.snapshot["object_lifecycle_version"] != 2):
        raise RuntimeError("H12 State Spine inventory/lifecycle contract changed")

    raw_ticks = h12_map.h12.h11.load_jsonl(session / "ticks.jsonl")
    return {
        "source_session": str(session.relative_to(ROOT)),
        "destroy": {
            "tick": 120,
            "events": destroyed_events,
            "inventory_after": {str(k): int(v) for k, v in destroyed.snapshot["inventory"].items()},
            "object_lifecycle_version_after": 1,
            "receipt": raw_ticks[120]["interaction_receipt"],
        },
        "place": {
            "tick": 296,
            "events": placed_events,
            "inventory_after": {},
            "object_lifecycle_version_after": 2,
            "receipt": raw_ticks[296]["interaction_receipt"],
        },
    }


def compose_hud(
        renderer: HybridRenderer, world: np.ndarray, *, selected_slot: int,
        inventory: dict[int, int], frame_index: int, attack: bool = False,
        use: bool = False,
) -> np.ndarray:
    state = HybridUIState(
        selected_slot=selected_slot, attack=attack, use=use,
        inventory=dict(inventory))
    composed = renderer.compose(world, state, frame_index)
    # Traditional presentation may only alter its documented foreground/UI mask.
    allowed = renderer.allowed_mask().astype(bool)
    if not np.array_equal(composed[~allowed], world[~allowed]):
        raise RuntimeError("HUD compositor modified the OASIS world outside its allowed region")
    return composed


def add_frames(
        output: list[np.ndarray], renderer: HybridRenderer, world: np.ndarray,
        count: int, *, selected_slot: int, inventory: dict[int, int],
        attack: bool = False, use: bool = False,
) -> None:
    for _ in range(count):
        output.append(compose_hud(
            renderer, world, selected_slot=selected_slot, inventory=inventory,
            frame_index=len(output), attack=attack, use=use))


def quality_check(video_path: Path, expected_frames: int) -> dict[str, Any]:
    decoded, _, _ = read_video(video_path)
    array = decoded.numpy().astype(np.float32)
    if len(array) != expected_frames:
        raise RuntimeError(f"video frame count mismatch: {len(array)} != {expected_frames}")
    means = array.mean(axis=(1, 2))
    stds = array.std(axis=(1, 2, 3))
    green_dominance = means[:, 1] - (means[:, 0] + means[:, 2]) / 2.0
    quality = {
        "near_black_frames": int((array.mean(axis=(1, 2, 3)) < 2.0).sum()),
        "pure_green_suspects": int(((green_dominance > 80.0) & (stds < 25.0)).sum()),
        "minimum_frame_std": float(stds.min()),
    }
    if quality["near_black_frames"] or quality["pure_green_suspects"]:
        raise RuntimeError(f"H12 demo color QA failed: {quality}")
    return quality


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.force:
        raise RuntimeError(f"refusing to overwrite existing demo: {output}; pass --force")
    output.mkdir(parents=True, exist_ok=True)

    routing_report = read_json(ROUTING_OUTPUT / "report.json")
    if routing_report.get("protocol") != "state_spine_h12_multianchor_noisy_map_routing_v1":
        raise RuntimeError("expected the fixed H12 r2 routing artifact")
    if routing_report["information_boundary"].get("visual_coupler_enabled") is not False:
        raise RuntimeError("H12 r2 visual boundary changed")
    interaction = assert_h12_interaction_contract()
    v0_world, v0_routes = make_v0_world_outputs(output / "h12_v0_noisy_map_frames.npz")
    v1_world = read_mp4(ROUTING_OUTPUT / "h12_v1_noisy_map.mp4")
    v2_world = read_mp4(ROUTING_OUTPUT / "h12_v2_noisy_map.mp4")

    renderer = HybridRenderer(erase_generated=True)
    frames: list[np.ndarray] = []

    # 1) full block and empty inventory: frozen-OASIS present-state v0.
    add_frames(frames, renderer, v0_world[0], 12,
               selected_slot=PRESENTATION_SHOVEL_SLOT, inventory={})
    # 2) real correct-tool attack visual, followed by the v1 destroyed frame.
    add_frames(frames, renderer, v0_world[0], 5,
               selected_slot=PRESENTATION_SHOVEL_SLOT, inventory={}, attack=True)
    add_frames(frames, renderer, v1_world[0], 8,
               selected_slot=PRESENTATION_SHOVEL_SLOT, inventory=DIRT_INVENTORY,
               attack=True)
    # 3) small rightward camera turn while the destroyed state remains active.
    for world in v1_world[1:]:
        add_frames(frames, renderer, world, 6,
                   selected_slot=PRESENTATION_SHOVEL_SLOT, inventory=DIRT_INVENTORY)
    # 4) select the recovered dirt, use it once, and expose the v2 placed frame.
    add_frames(frames, renderer, v1_world[-1], 6,
               selected_slot=PRESENTATION_BLOCK_SLOT, inventory=DIRT_INVENTORY,
               use=True)
    add_frames(frames, renderer, v2_world[-1], 5,
               selected_slot=PRESENTATION_BLOCK_SLOT, inventory={}, use=True)
    # 5) a small turn back, retaining the placed object and empty inventory.
    for world in v2_world[-2::-1]:
        add_frames(frames, renderer, world, 6,
                   selected_slot=PRESENTATION_SHOVEL_SLOT, inventory={})
    add_frames(frames, renderer, v2_world[0], 8,
               selected_slot=PRESENTATION_SHOVEL_SLOT, inventory={})

    array = np.stack(frames)
    video_path = output / "state_spine_h12_break_place_hud_demo.mp4"
    video_info = write_video(video_path, array, fps=FPS)
    quality = quality_check(video_path, len(array))

    # The contact sheet is not part of the video.  It supports a quick visual
    # audit without adding any explanatory content to the requested demo.
    selected = [array[index] for index in (0, 13, 20, 38, 50, len(array) - 1)]
    thumbs = [cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
              for frame in selected]
    contact = np.concatenate([
        np.concatenate(thumbs[:3], axis=1),
        np.concatenate(thumbs[3:], axis=1),
    ], axis=0)
    Image.fromarray(contact).save(output / "contact_sheet.png")

    report = {
        "status": "DEMO_COMPLETE",
        "scope": (
            "Fixed H12 scene, one dirt target, one correct-tool break and one "
            "grounded placement. This is a compact presentation of state-verified "
            "events plus current frozen-OASIS visual artifacts, not a continuous "
            "generalized interaction rollout."
        ),
        "video_contains_no_titles_or_explanatory_text": True,
        "world_layer": {
            "generator": "frozen OASIS + H12 version-selected noisy local map condition",
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_enabled": False,
            "traditional_proxy_block_used": False,
            "traditional_world_block_overlay_used": False,
            "v0_present_frames": "new four-frame H12 v0 frozen-OASIS generation",
            "v1_destroyed_frames": str((ROUTING_OUTPUT / "h12_v1_noisy_map.mp4").relative_to(ROOT)),
            "v2_placed_frames": str((ROUTING_OUTPUT / "h12_v2_noisy_map.mp4").relative_to(ROOT)),
            "v0_routes": v0_routes,
            "reference_condition_note": (
                "H12 map routing is reference-conditioned; it is not a claim that "
                "the currently trained Coupler independently learned full persistence."
            ),
        },
        "state_spine": interaction,
        "presentation_layer": {
            "renderer": "HybridRenderer",
            "traditional_elements": ["crosshair", "hotbar", "tool/hand"],
            "feedback_into_oasis": False,
            "actual_h12_slots": {"break_tool": 1, "place_block": 2},
            "presentation_slot_mapping": {"shovel": 4, "dirt_block": 1},
            "inventory_display": "State Spine ledger: 0 -> 1 after break -> 0 after place",
        },
        "segments": [
            "present full block", "correct-tool attack / inventory +1",
            "destroyed small turn", "grounded place / inventory -1", "placed small turn",
        ],
        "video": video_info,
        "decoded_video": probe_video(video_path)[0],
        "frames": int(len(array)),
        "fps": FPS,
        "duration_seconds": len(array) / FPS,
        "quality": quality,
        "artifacts": {
            "video": video_path.name,
            "contact_sheet": "contact_sheet.png",
            "v0_world_cache": "h12_v0_noisy_map_frames.npz",
            "v0_manifest": "h12_v0_noisy_map_frames.json",
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "video": str(video_path),
        "frames": len(array), "seconds": report["duration_seconds"],
        "quality": quality,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
