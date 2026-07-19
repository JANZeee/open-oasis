"""Create a pure demo whose fixed center crosshair matches the target ray.

The generative world layer updates on the accepted intact/destroyed state
transition and holds the last accepted frame.  Traditional HUD/tool animation
continues at presentation FPS.  No target/crosshair translation is performed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bridge_runtime import ProxyBridgeRuntime
from eval_proxy_closed_loop import action
from make_integrated_interaction_demo import (
    FPS,
    ROOT,
    compose_world,
    load_rgb,
    transition_record,
)
from video_io import probe_video, read_video, write_video


SOURCE = ROOT / "outputs/spatial_adapter_centered_attack"
PERSISTENCE = ROOT / "outputs/spatial_adapter_centered_persistence"
OUTPUT = ROOT / "outputs/pure_interaction_demo_physically_aligned"
SCREEN_CENTER_SOURCE = (320, 180)
SCREEN_CENTER_OUTPUT = (480, 270)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    persistence_report = json.loads(
        (PERSISTENCE / "report.json").read_text(encoding="utf-8"))
    if source_report["status"] != "PASS":
        raise RuntimeError("center-aligned Adapter source is not an accepted PASS")
    if source_report["alignment"]["image_translation_applied"]:
        raise RuntimeError("translated source is forbidden in a physical-alignment demo")

    intact = load_rgb(SOURCE / "generated_intact.png")
    destroyed = load_rgb(SOURCE / "generated_destroyed.png")
    mask_rgb = load_rgb(SOURCE / "mask.png")
    target_mask = mask_rgb[..., 0] > 0
    cx, cy = SCREEN_CENTER_SOURCE
    if not target_mask[cy, cx]:
        raise AssertionError("fixed crosshair/raycast center is outside target mask")

    runtime = ProxyBridgeRuntime(target_block=2, selected_hotbar_slot=4)
    transitions = [runtime.last_transition]
    for _ in range(3):
        transitions.append(runtime.step(action(attack=True)))
    if [round(t.snapshot["break_progress"], 3) for t in transitions] != [0.0, 0.4, 0.8, 1.0]:
        raise AssertionError("unexpected authoritative damage progression")
    if transitions[-1].snapshot["target_present"]:
        raise AssertionError("target did not become absent after the third attack")
    if transitions[-1].snapshot["inventory"] != {2: 1}:
        raise AssertionError("inventory did not update exactly once")

    frames: list[np.ndarray] = []
    keyframes: dict[str, np.ndarray] = {}
    source_frame_index = 0
    particle_age = -1

    ready = compose_world(
        intact, transitions[0], source_frame_index, target_mask,
        False, "", show_labels=False)
    frames.extend([ready.copy() for _ in range(12)])
    keyframes["ready"] = ready

    for hit in range(1, 4):
        previous, current = transitions[hit - 1], transitions[hit]
        for local in range(12):
            transition = current if local >= 6 else previous
            target_destroyed = not transition.snapshot["target_present"]
            if target_destroyed and particle_age < 0:
                particle_age = 0
            frame = compose_world(
                destroyed if target_destroyed else intact,
                transition,
                source_frame_index,
                target_mask,
                True,
                "",
                particle_age=particle_age,
                show_labels=False,
            )
            frames.append(frame)
            if particle_age >= 0:
                particle_age += 1
            source_frame_index += 1
        if hit == 2:
            keyframes["damage_80"] = frames[-1]
        if hit == 3:
            keyframes["destroyed"] = frames[-1]

    # Low-compute asynchronous policy: hold the last accepted generated world
    # frame while the deterministic foreground continues to update at 12 FPS.
    for _ in range(42):
        frame = compose_world(
            destroyed,
            transitions[-1],
            source_frame_index,
            target_mask,
            False,
            "",
            particle_age=particle_age,
            show_labels=False,
        )
        frames.append(frame)
        particle_age += 1
        source_frame_index += 1
    keyframes["persistent_hold"] = frames[-1]

    array = np.stack(frames)
    video_path = OUTPUT / "pure_demo_physically_aligned.mp4"
    video_info = write_video(video_path, array, fps=FPS)
    for name, frame in keyframes.items():
        Image.fromarray(frame).save(OUTPUT / f"keyframe_{name}.png")
    thumbnails = [
        cv2.resize(keyframes[name], (480, 270), interpolation=cv2.INTER_AREA)
        for name in ("ready", "damage_80", "destroyed", "persistent_hold")
    ]
    contact = np.concatenate([
        np.concatenate(thumbnails[:2], axis=1),
        np.concatenate(thumbnails[2:], axis=1),
    ], axis=0)
    Image.fromarray(contact).save(OUTPUT / "contact_sheet.png")

    decoded, _, _ = read_video(video_path)
    decoded_np = decoded.numpy().astype(np.float32)
    channel_means = decoded_np.mean(axis=(1, 2))
    frame_stds = decoded_np.std(axis=(1, 2, 3))
    green_dominance = channel_means[:, 1] - (
        channel_means[:, 0] + channel_means[:, 2]) / 2
    quality = {
        "near_black_frames": int((decoded_np.mean(axis=(1, 2, 3)) < 2).sum()),
        "pure_green_suspects": int(((green_dominance > 80) & (frame_stds < 25)).sum()),
        "minimum_frame_std": float(frame_stds.min()),
    }
    if quality["near_black_frames"] or quality["pure_green_suspects"]:
        raise RuntimeError(f"decoded aligned demo failed color QA: {quality}")

    report = {
        "status": "DEMO_COMPLETE",
        "claim_boundary": (
            "physically screen-centered scripted single-scene demo; OASIS+Adapter "
            "supplies accepted intact/destroyed world frames, while the traditional "
            "foreground runs at 12 FPS and holds the latest accepted world frame"),
        "explanatory_text_removed": True,
        "physical_alignment": {
            "source_screen_center_xy": list(SCREEN_CENTER_SOURCE),
            "output_crosshair_xy": list(SCREEN_CENTER_OUTPUT),
            "crosshair_inside_target_mask_before_destruction": True,
            "authoritative_center_ray_hit": source_report["acceptance"][
                "authoritative_center_ray_hits_target"],
            "image_translation_applied": False,
            "crosshair_relocation_applied": False,
        },
        "world_update_policy": {
            "mode": "hold_last_accepted_adapter_frame",
            "reason": "ten-frame centered rollout is NO_GO under strict drift acceptance",
            "persistence_status": persistence_report["status"],
            "persistence_final_destroyed_mask_mae": persistence_report[
                "aggregate"]["final_destroyed_mask_mae"],
        },
        "duration_seconds": len(frames) / FPS,
        "frames": len(frames),
        "video": video_info,
        "decoded_video": probe_video(video_path)[0],
        "quality": quality,
        "authoritative_transitions": [transition_record(t) for t in transitions],
        "artifacts": {
            "video": video_path.name,
            "contact_sheet": "contact_sheet.png",
            "keyframes": sorted(path.name for path in OUTPUT.glob("keyframe_*.png")),
        },
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
