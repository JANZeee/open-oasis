"""Generate the interaction demo without explanatory titles or annotations."""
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
    PERSISTENCE,
    ROOT,
    SOURCE,
    compose_world,
    load_rgb,
    transition_record,
)
from video_io import probe_video, read_video, write_video


OUTPUT = ROOT / "outputs/pure_interaction_demo"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    if source_report["status"] != "PASS":
        raise RuntimeError("single-frame Adapter source is not an accepted PASS")

    intact = load_rgb(SOURCE / "g00_generated_intact.png")
    destroyed_frames = [
        load_rgb(PERSISTENCE / f"frame_{index:02d}_conditioned.png")
        for index in range(1, 11)
    ]
    target_mask = np.asarray(
        Image.open(SOURCE / "g00_mask.png").convert("L"), dtype=np.uint8) > 0

    runtime = ProxyBridgeRuntime(target_block=2, selected_hotbar_slot=4)
    transitions = [runtime.last_transition]
    for _ in range(3):
        transitions.append(runtime.step(action(attack=True)))
    if [round(t.snapshot["break_progress"], 3) for t in transitions] != [0.0, 0.4, 0.8, 1.0]:
        raise AssertionError("unexpected authoritative damage progression")
    if transitions[-1].snapshot["inventory"] != {2: 1}:
        raise AssertionError("inventory did not update exactly once")

    frames: list[np.ndarray] = []
    keyframes = {}
    global_index = 0
    particle_age = -1

    ready = compose_world(
        intact, transitions[0], global_index, target_mask, False, "",
        show_labels=False)
    frames.extend([ready.copy() for _ in range(12)])
    keyframes["ready"] = ready

    for hit in range(1, 4):
        previous, current = transitions[hit - 1], transitions[hit]
        for local in range(12):
            transition = current if local >= 6 else previous
            destroyed = not transition.snapshot["target_present"]
            if destroyed:
                world = destroyed_frames[0]
                if particle_age < 0:
                    particle_age = 0
            else:
                world = intact
            frame = compose_world(
                world, transition, global_index, target_mask, True, "",
                particle_age=particle_age, show_labels=False)
            frames.append(frame)
            if particle_age >= 0:
                particle_age += 1
            global_index += 1
        if hit == 2:
            keyframes["damage_80"] = frames[-1]
        if hit == 3:
            keyframes["destroyed"] = frames[-1]

    for index in range(42):
        source_index = min(9, index * 10 // 42)
        frame = compose_world(
            destroyed_frames[source_index], transitions[-1], global_index,
            target_mask, False, "", particle_age=particle_age,
            show_labels=False)
        frames.append(frame)
        particle_age += 1
        global_index += 1
    keyframes["persistent"] = frames[-1]

    array = np.stack(frames)
    video_path = OUTPUT / "pure_interaction_demo.mp4"
    video_info = write_video(video_path, array, fps=FPS)
    for name, frame in keyframes.items():
        Image.fromarray(frame).save(OUTPUT / f"keyframe_{name}.png")
    thumbnails = [
        cv2.resize(keyframes[name], (480, 270), interpolation=cv2.INTER_AREA)
        for name in ("ready", "damage_80", "destroyed", "persistent")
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
        raise RuntimeError(f"decoded pure demo failed color QA: {quality}")
    report = {
        "status": "DEMO_COMPLETE",
        "claim_boundary": (
            "scripted single-scene pure gameplay view; HUD, hand/tool, cracks "
            "and particles are traditional rendering; world intact/destroyed "
            "appearance comes from OASIS + spatial Adapter"),
        "explanatory_text_removed": True,
        "game_hud_retained": True,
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
