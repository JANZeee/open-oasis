"""Fixed-scene State Spine--Visual Coupler closed-loop evaluation.

This is deliberately a narrow showcase, not a general Minecraft benchmark.
Historical Python names such as WorldBridge and spatial_state_adapter remain
unchanged for checkpoint/interface compatibility.

The target block is always part of the OASIS world frame. The presentation
copy may add the deterministic hand/tool/crosshair/hotbar, but it never draws a
proxy target block and is never fed back into OASIS or its latent history.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image

from bridge_runtime import ProxyBridgeRuntime
from hybrid_renderer import HybridRenderer, HybridUIState
from oasis_engine import OasisEngine
from video_io import write_video
from voxel_schema import KEY_IDX


ROOT = Path(__file__).resolve().parent
SCENE_SOURCES = (
    ROOT / "outputs/spatial_state_adapter_multiview_v3_train_pool",
    ROOT / "outputs/spatial_state_adapter_multiview_v3_formal_holdout",
)
# Historical import compatibility for fixed-f02 utilities.
SOURCE = SCENE_SOURCES[0]
CHECKPOINT = ROOT / os.environ.get(
    "STATE_SPINE_VISUAL_COUPLER_CHECKPOINT",
    "outputs/mask_aware_visible_context_v5_fold_b_to_a/"
    "onpolicy_multiview_adapter.pt")
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_visual_coupler_fixed_f02"
SEED_BASE = 2026071500
MODE_NAMES = ("active", "original_oasis", "coupler_off")
KEY_STAGES = ("initial", "intact_revisit", "destroyed_now", "destroyed_revisit")


@dataclass
class FixedScene:
    group_id: str
    split: str
    target_block_id: int
    selected_hotbar_slot: int
    prompt_path: Path
    destroyed_prompt_path: Path
    gt_intact: np.ndarray
    gt_destroyed: np.ndarray
    pixel_mask: np.ndarray
    patch_mask: torch.Tensor
    base_projection: dict
    mask_center_xy: tuple[float, float]


def action(**values: float) -> np.ndarray:
    result = np.zeros(25, np.float32)
    for name, value in values.items():
        result[KEY_IDX[name]] = value
    return result


def trajectory() -> list[tuple[str, np.ndarray]]:
    """Two 60-degree leave/return arcs around one centered attack."""
    steps = [("initial", action())]
    steps += [(f"turn_intact_{i + 1}", action(cameraY=.30)) for i in range(6)]
    steps += [(f"return_intact_{i + 1}", action(cameraY=-.30)) for i in range(6)]
    steps += [("intact_revisit", action())]
    steps += [(f"attack_{i + 1}", action(attack=1.0)) for i in range(3)]
    steps += [("destroyed_now", action())]
    steps += [(f"turn_destroyed_{i + 1}", action(cameraY=.30)) for i in range(6)]
    steps += [(f"return_destroyed_{i + 1}", action(cameraY=-.30)) for i in range(6)]
    steps += [("destroyed_revisit", action())]
    return steps


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def load_fixed_scene(group_id: str = "f02") -> FixedScene:
    source = None
    records = None
    for candidate in SCENE_SOURCES:
        candidate_records = [
            json.loads(line)
            for line in (candidate / "multiview_manifest.jsonl").read_text(
                encoding="utf-8").splitlines() if line
        ]
        if any(record["group_id"] == group_id
               for record in candidate_records):
            source, records = candidate, candidate_records
            break
    if source is None or records is None:
        raise RuntimeError(f"scene group {group_id!r} is unavailable")
    cache = torch.load(
        source / "multiview_latents.pt", map_location="cpu", weights_only=True)
    wanted = {}
    for index, record in enumerate(records):
        if record["pair_id"] == f"{group_id}_initial_clean":
            wanted[record["target_state_class"]] = (index, record)
    if set(wanted) != {"intact", "destroyed"}:
        raise RuntimeError(
            f"fixed {group_id} intact/destroyed pair is incomplete")
    intact_index, intact = wanted["intact"]
    _, destroyed = wanted["destroyed"]
    with Image.open(ROOT / intact["mask_path"]) as image:
        pixel_mask = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    ys, xs = np.where(pixel_mask)
    block_name = intact["target_block_id"]
    block_and_slot = {
        "minecraft:dirt": (2, 4),
        "minecraft:stone": (3, 6),
        "minecraft:oak_log": (4, 9),
    }
    if block_name not in block_and_slot:
        raise RuntimeError(f"unsupported fixed-scene target {block_name!r}")
    target_block_id, selected_hotbar_slot = block_and_slot[block_name]
    runtime = ProxyBridgeRuntime(
        target_block=target_block_id,
        selected_hotbar_slot=selected_hotbar_slot)
    return FixedScene(
        group_id=group_id,
        split=intact["split"],
        target_block_id=target_block_id,
        selected_hotbar_slot=selected_hotbar_slot,
        prompt_path=ROOT / intact["rgb_path"],
        destroyed_prompt_path=ROOT / destroyed["rgb_path"],
        gt_intact=_load_rgb(ROOT / intact["rgb_path"]),
        gt_destroyed=_load_rgb(ROOT / destroyed["rgb_path"]),
        pixel_mask=pixel_mask,
        patch_mask=cache["patch_masks"][intact_index].float(),
        base_projection=dict(runtime.last_transition.snapshot["target_projection"]),
        mask_center_xy=(float(xs.mean()), float(ys.mean())),
    )


def projected_patch_mask(scene: FixedScene, snapshot: dict) -> torch.Tensor:
    """Project the persistent target/tombstone mask along the fixed yaw arc."""
    projection = snapshot["target_projection"]
    if not projection.get("in_frustum", False):
        return torch.zeros_like(scene.patch_mask)
    base = scene.base_projection
    scale = float(np.clip(base["depth"] / max(projection["depth"], 1.0e-6), .5, 2.0))
    center_x, center_y = scene.mask_center_xy
    next_x = center_x + (projection["x"] - base["x"]) * 640.0 / 2.0
    next_y = center_y + (projection["y"] - base["y"]) * 360.0 / 2.0
    transform = np.array(
        [[scale, 0.0, next_x - scale * center_x],
         [0.0, scale, next_y - scale * center_y]], np.float32)
    moved = cv2.warpAffine(
        scene.pixel_mask.astype(np.float32), transform, (640, 360),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    patch = cv2.resize(moved, (16, 9), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.clip(patch, 0.0, 1.0)).float()


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    error = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weight = mask.astype(np.float32)[..., None]
    return float((error * weight).sum() / max(weight.sum() * 3.0, 1.0))


def frame_state_metrics(frame: np.ndarray, scene: FixedScene) -> dict:
    intact = region_mae(frame, scene.gt_intact, scene.pixel_mask)
    destroyed = region_mae(frame, scene.gt_destroyed, scene.pixel_mask)
    return {
        "intact_roi_mae": intact,
        "destroyed_roi_mae": destroyed,
        "classified_state": "intact" if intact < destroyed else "destroyed",
    }


def create_engine(mode: str) -> tuple[OasisEngine, float, int]:
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    trained_gate = 0.0
    parameter_count = 0
    if mode != "original_oasis":
        coupler = engine.install_spatial_state_adapter(CHECKPOINT)
        coupler.token_norm.requires_grad_(False)
        trained_gate = float(coupler.gate.detach().cpu())
        parameter_count = sum(parameter.numel() for parameter in coupler.parameters())
        engine.set_spatial_state_adapter_gate(
            trained_gate if mode == "active" else 0.0, recache=False)
        # State-aware WorldMem is part of the active/off paired inference path.
        # With gate=0 it deliberately ignores State Spine during retrieval.
        engine.memory = True
        engine.mem_min_gap = 8
        engine.mem_max_gain = .4
        engine.mem_yaw_thresh = 15.0
        engine.flow_pose = False
    else:
        engine.memory = False
    return engine, trained_gate, parameter_count


def _ui_state(snapshot: dict, attacking: bool) -> HybridUIState:
    return HybridUIState(
        selected_slot=int(snapshot["selected_hotbar_slot"]) - 1,
        attack=bool(attacking), inventory=dict(snapshot["inventory"]))


def run_episode(engine: OasisEngine, mode: str, seed: int, scene: FixedScene,
                keep_video: bool = False) -> dict:
    engine.base_seed = int(seed)
    engine.reset(str(scene.prompt_path))
    spine = (ProxyBridgeRuntime(target_block=2, selected_hotbar_slot=4)
             if mode != "original_oasis" else None)
    renderer = HybridRenderer() if keep_video and spine is not None else None
    world_frames = []
    presentation_frames = []
    keyframes = {}
    keylatents = {}
    oasis_seconds = []
    spine_ms = []
    state_trace = []
    destruction_events = 0
    version_ok = True
    previous_version = 0
    correct_attack_hits = []
    isolation_ok = True
    presentation_local = True

    for frame_index, (stage, act) in enumerate(trajectory()):
        transition = None
        pre_hit_target = None
        if spine is not None:
            if act[KEY_IDX["attack"]] > .5:
                hit = spine.last_transition.snapshot["center_hit"]
                pre_hit_target = (
                    hit["instance_id"] == spine.bridge.target_instance_id
                    and spine.last_transition.snapshot["target_present"])
                correct_attack_hits.append(bool(pre_hit_target))
            transition = spine.step(act)
            spine_ms.append(float(transition.result.step_ms))
            destruction_events += sum(
                event.kind == "block_destroyed" for event in transition.result.events)
            changed = bool(transition.result.events) or bool(
                act[KEY_IDX["cameraX"]] or act[KEY_IDX["cameraY"]])
            expected_version = previous_version + int(changed)
            version_ok &= transition.result.state_version == expected_version
            previous_version = transition.result.state_version
            patch_mask = projected_patch_mask(scene, transition.snapshot)
            engine.set_next_spatial_state_condition(transition.vector, patch_mask)

        result = engine.step(torch.from_numpy(act))
        oasis_seconds.append(float(result["seconds_raw"]))
        world = result["frame"].copy()
        latent = engine.latents[:, -1:].detach().cpu().clone()
        world_frames.append(world)
        if stage in KEY_STAGES:
            keyframes[stage] = world.copy()
            keylatents[stage] = latent

        if transition is not None:
            state_trace.append({
                "stage": stage,
                "target_present": bool(transition.snapshot["target_present"]),
                "break_progress": float(transition.snapshot["break_progress"]),
                "inventory": {str(k): int(v) for k, v in transition.snapshot["inventory"].items()},
                "state_version": int(transition.snapshot["state_version"]),
                "target_in_frustum": bool(
                    transition.snapshot["target_projection"].get("in_frustum", False)),
                "pre_attack_hit_target": pre_hit_target,
            })
        if keep_video:
            if renderer is None:
                presented = world.copy()
            else:
                latent_before = engine.latents[:, -1:].detach().cpu().clone()
                world_before = world.copy()
                presented = renderer.compose(
                    world, _ui_state(transition.snapshot, act[KEY_IDX["attack"]] > .5),
                    frame_index=frame_index)
                isolation_ok &= bool(np.array_equal(world, world_before))
                isolation_ok &= bool(torch.equal(
                    engine.latents[:, -1:].detach().cpu(), latent_before))
                changed_pixels = np.any(presented != world, axis=-1)
                presentation_local &= not np.any(
                    changed_pixels & (renderer.allowed_mask() == 0))
            presentation_frames.append(presented)

    if set(keyframes) != set(KEY_STAGES):
        raise RuntimeError(f"missing key stages: {set(KEY_STAGES) - set(keyframes)}")
    visual = {stage: frame_state_metrics(frame, scene)
              for stage, frame in keyframes.items()}
    report = {
        "seed": int(seed),
        "mode": mode,
        "oasis_seconds_mean": mean(oasis_seconds),
        "oasis_seconds_max": max(oasis_seconds),
        "visual": visual,
        "keyframes": keyframes,
        "keylatents": keylatents,
        "video_world_frames": world_frames if keep_video else None,
        "video_presentation_frames": presentation_frames if keep_video else None,
        "presentation_isolation": {
            "world_and_latent_unchanged": isolation_ok,
            "changes_confined_to_foreground_mask": presentation_local,
        } if keep_video and spine is not None else None,
    }
    if spine is not None:
        final = spine.last_transition.snapshot
        report["state_spine"] = {
            "correct_attack_center_hits": correct_attack_hits,
            "destroyed": not bool(final["target_present"]),
            "inventory_exactly_one": final["inventory"].get(2, 0) == 1,
            "destroyed_event_exactly_once": destruction_events == 1,
            "state_version_correct": bool(version_ok),
            "final_state_version": int(final["state_version"]),
            "step_ms_mean": mean(spine_ms),
            "step_ms_max": max(spine_ms),
            "trace": state_trace,
        }
    return report


def evaluate_negative_state_spine_controls(episodes: int) -> dict:
    """Fast authoritative controls; no OASIS generation is involved."""
    outcomes = {"off_center": [], "wrong_tool": [], "no_attack": []}
    all_ms = []
    for _ in range(episodes):
        spine = ProxyBridgeRuntime()
        for _ in range(6):
            result = spine.step(action(cameraY=.30)); all_ms.append(result.result.step_ms)
        for _ in range(3):
            result = spine.step(action(attack=1.0)); all_ms.append(result.result.step_ms)
        outcomes["off_center"].append(not spine.last_transition.snapshot["target_present"])

        spine = ProxyBridgeRuntime()
        result = spine.step(action(**{"hotbar.6": 1.0})); all_ms.append(result.result.step_ms)
        for _ in range(3):
            result = spine.step(action(attack=1.0)); all_ms.append(result.result.step_ms)
        outcomes["wrong_tool"].append(not spine.last_transition.snapshot["target_present"])

        spine = ProxyBridgeRuntime()
        for _ in range(3):
            result = spine.step(action()); all_ms.append(result.result.step_ms)
        outcomes["no_attack"].append(not spine.last_transition.snapshot["target_present"])
    total = sum(len(values) for values in outcomes.values())
    false_destructions = sum(sum(values) for values in outcomes.values())
    return {
        "episodes_per_control": episodes,
        "off_center_false_destruction_rate": mean(outcomes["off_center"]),
        "wrong_tool_false_destruction_rate": mean(outcomes["wrong_tool"]),
        "no_attack_false_destruction_rate": mean(outcomes["no_attack"]),
        "combined_false_destruction_rate": false_destructions / total,
        "state_spine_step_ms_mean": mean(all_ms),
        "state_spine_step_ms_max": max(all_ms),
    }


def serializable_episode(episode: dict) -> dict:
    return {key: value for key, value in episode.items()
            if key not in {"keyframes", "keylatents", "video_world_frames",
                           "video_presentation_frames"}}


def aggregate_mode(episodes: list[dict]) -> dict:
    aggregate = {
        "episodes": len(episodes),
        "intact_revisit_visible_rate": mean(
            item["visual"]["intact_revisit"]["classified_state"] == "intact"
            for item in episodes),
        "destroyed_revisit_missing_rate": mean(
            item["visual"]["destroyed_revisit"]["classified_state"] == "destroyed"
            for item in episodes),
        "destroyed_revisit_resurrection_rate": mean(
            item["visual"]["destroyed_revisit"]["classified_state"] == "intact"
            for item in episodes),
        "roi_state_win_rate": mean(
            ((item["visual"]["initial"]["classified_state"] == "intact")
             + (item["visual"]["intact_revisit"]["classified_state"] == "intact")
             + (item["visual"]["destroyed_now"]["classified_state"] == "destroyed")
             + (item["visual"]["destroyed_revisit"]["classified_state"] == "destroyed")) / 4
            for item in episodes),
        "destroyed_roi_mae_mean": mean(
            (item["visual"]["destroyed_now"]["destroyed_roi_mae"]
             + item["visual"]["destroyed_revisit"]["destroyed_roi_mae"]) / 2
            for item in episodes),
        "destroyed_revisit_roi_mae_mean": mean(
            item["visual"]["destroyed_revisit"]["destroyed_roi_mae"]
            for item in episodes),
        "oasis_seconds_per_frame_mean": mean(
            item["oasis_seconds_mean"] for item in episodes),
    }
    if "state_spine" in episodes[0]:
        aggregate.update({
            "correct_tool_destruction_rate": mean(
                item["state_spine"]["destroyed"] for item in episodes),
            "inventory_exactly_plus_one_rate": mean(
                item["state_spine"]["inventory_exactly_one"]
                and item["state_spine"]["destroyed_event_exactly_once"]
                for item in episodes),
            "state_version_correct_rate": mean(
                item["state_spine"]["state_version_correct"] for item in episodes),
            "center_hit_gate_rate": mean(
                all(item["state_spine"]["correct_attack_center_hits"])
                for item in episodes),
            "state_spine_step_ms_mean": mean(
                item["state_spine"]["step_ms_mean"] for item in episodes),
        })
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--modes", default=",".join(MODE_NAMES))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    modes = tuple(filter(None, (part.strip() for part in args.modes.split(","))))
    if args.episodes < 1 or any(mode not in MODE_NAMES for mode in modes):
        raise ValueError("invalid episodes or modes")
    args.output.mkdir(parents=True, exist_ok=True)
    scene = load_fixed_scene()
    negative = evaluate_negative_state_spine_controls(max(args.episodes, 20))
    mode_episodes = {}
    parameter_count = None
    trained_gate = None

    for mode in modes:
        engine, gate, count = create_engine(mode)
        if mode != "original_oasis":
            parameter_count = count
            trained_gate = gate
        reports = []
        for index in range(args.episodes):
            episode = run_episode(
                engine, mode, SEED_BASE + index, scene, keep_video=(index == 0))
            reports.append(episode)
            print(json.dumps({
                "mode": mode, "episode": index + 1, "episodes": args.episodes,
                "intact_revisit": episode["visual"]["intact_revisit"]["classified_state"],
                "destroyed_revisit": episode["visual"]["destroyed_revisit"]["classified_state"],
            }))
        mode_episodes[mode] = reports

        first = reports[0]
        frames = (first["video_presentation_frames"]
                  if first["video_presentation_frames"] is not None
                  else first["video_world_frames"])
        video_name = {
            "active": "demo_state_spine_visual_coupler.mp4",
            "original_oasis": "control_original_oasis.mp4",
            "coupler_off": "control_visual_coupler_off.mp4",
        }[mode]
        write_video(args.output / video_name, np.stack(frames), fps=8)
        for stage, frame in first["keyframes"].items():
            Image.fromarray(frame).save(args.output / f"{mode}_{stage}_world.png")
        del engine
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    aggregates = {mode: aggregate_mode(items)
                  for mode, items in mode_episodes.items()}
    outside_effect = None
    if "active" in mode_episodes and "coupler_off" in mode_episodes:
        outside = ~scene.pixel_mask
        inside_values = []
        outside_values = []
        for active, disabled in zip(
                mode_episodes["active"], mode_episodes["coupler_off"]):
            for stage in ("destroyed_now", "destroyed_revisit"):
                inside_values.append(region_mae(
                    active["keyframes"][stage], disabled["keyframes"][stage],
                    scene.pixel_mask))
                outside_values.append(region_mae(
                    active["keyframes"][stage], disabled["keyframes"][stage], outside))
        outside_effect = {
            "active_vs_coupler_off_inside_roi_mae": mean(inside_values),
            "active_vs_coupler_off_outside_roi_mae": mean(outside_values),
            "inside_outside_ratio": mean(inside_values) / max(mean(outside_values), 1.0e-12),
        }

    neutrality = None
    if all(mode in mode_episodes for mode in MODE_NAMES):
        raw = mode_episodes["original_oasis"][0]
        disabled = mode_episodes["coupler_off"][0]
        neutrality = {
            "zero_gate_rgb_bitwise_equal": bool(np.array_equal(
                raw["keyframes"]["initial"], disabled["keyframes"]["initial"])),
            "zero_gate_latent_bitwise_equal": bool(torch.equal(
                raw["keylatents"]["initial"], disabled["keylatents"]["initial"])),
        }
        engine, _, _ = create_engine("active")
        engine.memory = False
        engine.base_seed = SEED_BASE
        engine.reset(str(scene.prompt_path))
        spine = ProxyBridgeRuntime()
        transition = spine.step(action())
        engine.set_next_spatial_state_condition(
            transition.vector, torch.zeros_like(scene.patch_mask))
        zero_mask = engine.step(torch.zeros(25))
        zero_mask_latent = engine.latents[:, -1:].detach().cpu()
        neutrality.update({
            "zero_mask_rgb_bitwise_equal": bool(np.array_equal(
                raw["keyframes"]["initial"], zero_mask["frame"])),
            "zero_mask_latent_bitwise_equal": bool(torch.equal(
                raw["keylatents"]["initial"], zero_mask_latent)),
        })
        del engine

    full_run = args.episodes >= 20 and set(modes) == set(MODE_NAMES)
    report = {
        "status": "EVALUATED" if full_run else "PILOT",
        "scope": {
            "scene": "f02_initial_clean",
            "target": "single dirt block",
            "tool": "single shovel",
            "inventory": "single dirt slot",
            "trajectory": "two fixed 60-degree leave/return arcs",
            "claim_is_generalization": False,
        },
        "terminology": {
            "architecture": "State Spine-Visual Coupler Architecture",
            "compatibility": [
                "State Spine (formerly WorldBridge)",
                "Visual Coupler (formerly Spatial Adapter/State Adapter)",
            ],
        },
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_parameters": parameter_count,
            "visual_coupler_under_one_million": (
                parameter_count is not None and parameter_count < 1_000_000),
            "trained_gate": trained_gate,
        },
        "episodes": args.episodes,
        "modes": list(modes),
        "aggregate": aggregates,
        "negative_state_spine_controls": negative,
        "mask_outside_effect": outside_effect,
        "neutrality": neutrality,
        "presentation_isolation": (
            mode_episodes.get("active", [{}])[0].get("presentation_isolation")),
        "per_episode": {
            mode: [serializable_episode(item) for item in items]
            for mode, items in mode_episodes.items()
        },
        "strict_claim": (
            "在固定场景、单目标方块、单工具、单物品栏格和有限视角轨迹中，"
            "State Spine 通过 Visual Coupler 使冻结 OASIS 生成持久的方块破坏与回望一致性；"
            "传统渲染层负责精确的手部、工具和背包 UI。"),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "aggregate": aggregates,
        "negative_controls": negative, "neutrality": neutrality,
        "output": str(args.output),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
