"""Build an honest integrated interaction demo from verified local artifacts.

The environment frames come from the frozen OASIS + trained spatial Adapter.
WorldBridge owns the scripted attack/damage/destroy/inventory transitions.
HUD, hand/tool, crack overlay and particles are traditional presentation-only
rendering and are never fed back into OASIS.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bridge_runtime import ProxyBridgeRuntime
from eval_proxy_closed_loop import action
from hybrid_renderer import HybridRenderer, HybridUIState
from video_io import probe_video, write_video


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_adapter_transition_ddim10_rgb"
PERSISTENCE = ROOT / "outputs/spatial_adapter_transition_ddim10_persistence"
CHECKPOINT = ROOT / "outputs/spatial_adapter_transition_ddim10/transition_cached_adapter.pt"
OUTPUT = ROOT / "outputs/integrated_interaction_demo"
FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"

FPS = 12
WIDTH, HEIGHT = 960, 540
SOURCE_WIDTH, SOURCE_HEIGHT = 640, 360

WHITE = (242, 246, 250)
MUTED = (176, 187, 198)
GREEN = (85, 223, 151)
YELLOW = (249, 196, 74)
RED = (255, 103, 103)
BLUE = (96, 174, 255)
DARK = (10, 15, 21)
PANEL = (18, 25, 34, 226)


@lru_cache(maxsize=None)
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def alpha_panel(image: Image.Image, box, radius=14, fill=PANEL, outline=None):
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)
    return Image.alpha_composite(image.convert("RGBA"), overlay)


def draw_text(draw: ImageDraw.ImageDraw, xy, value, size, fill=WHITE, anchor=None):
    draw.text(xy, str(value), font=font(size), fill=fill, anchor=anchor)


def title_card() -> np.ndarray:
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:] = DARK
    gradient = np.linspace(0, 24, HEIGHT, dtype=np.uint8)[:, None]
    canvas[:, :, 2] = np.clip(canvas[:, :, 2] + gradient, 0, 255)
    image = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(image)
    draw_text(draw, (WIDTH // 2, 80), "混合式交互 Demo", 43, WHITE, "mm")
    draw_text(draw, (WIDTH // 2, 128),
              "OASIS 环境 × WorldBridge 规则 × 传统精确前景", 24, BLUE, "mm")

    nodes = [
        (50, 210, 292, 365, "WorldBridge", "攻击 · 损坏 · 库存", GREEN),
        (359, 210, 601, 365, "空间 Adapter", "完整 / 消失状态", YELLOW),
        (668, 210, 910, 365, "传统渲染", "HUD · 手部 · 裂纹", BLUE),
    ]
    for x0, y0, x1, y1, heading, body, color in nodes:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=18,
                               fill=(21, 30, 41, 255), outline=color, width=3)
        draw_text(draw, ((x0 + x1) // 2, y0 + 48), heading, 25, color, "mm")
        draw_text(draw, ((x0 + x1) // 2, y0 + 94), body, 18, MUTED, "mm")
    draw.line((292, 287, 359, 287), fill=MUTED, width=3)
    draw.polygon([(350, 279), (359, 287), (350, 295)], fill=MUTED)
    draw.line((601, 287, 668, 287), fill=MUTED, width=3)
    draw.polygon([(659, 279), (668, 287), (659, 295)], fill=MUTED)
    draw_text(draw, (WIDTH // 2, 438),
              "当前范围：单个训练方块 · 两态视觉控制 · 脚本化动作", 18, MUTED, "mm")
    draw_text(draw, (WIDTH // 2, 477),
              "中间裂纹和工具动画属于传统层，不宣称由 OASIS 学得", 17, YELLOW, "mm")
    return np.asarray(image.convert("RGB"))


def crack_overlay(world: np.ndarray, target_mask: np.ndarray, progress: float) -> np.ndarray:
    if progress <= 0 or progress >= 1:
        return world.copy()
    output = world.copy()
    ys, xs = np.where(target_mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    crack = np.zeros_like(target_mask, dtype=np.uint8)
    branches = [
        ((cx, cy), (x0 + 10, y0 + 18), (x0 + 24, y0 + 8)),
        ((cx, cy), (x1 - 12, y0 + 25), (x1 - 5, y0 + 12)),
        ((cx, cy), (x0 + 22, y1 - 12), (x0 + 9, y1 - 5)),
        ((cx, cy), (x1 - 22, y1 - 20), (x1 - 8, y1 - 6)),
        ((cx - 3, cy + 4), (cx - 20, cy + 20), (cx - 4, y1 - 4)),
        ((cx + 4, cy - 2), (cx + 23, cy - 20), (x1 - 8, cy - 10)),
    ]
    count = max(1, min(len(branches), int(np.ceil(progress * len(branches)))))
    for points in branches[:count]:
        cv2.polylines(crack, [np.array(points, np.int32)], False, 255, 2,
                      lineType=cv2.LINE_AA)
    crack = (crack > 0) & target_mask
    output[crack] = np.array([42, 34, 28], np.uint8)
    return output


def particle_overlay(world: np.ndarray, target_mask: np.ndarray, age: int) -> np.ndarray:
    if age < 0 or age > 18:
        return world
    out = world.copy()
    ys, xs = np.where(target_mask)
    cx, cy = int(xs.mean()), int(ys.mean())
    velocities = [(-4, -6), (3, -7), (-6, -3), (6, -4), (-2, -8), (5, -2), (1, -5)]
    colors = [(91, 137, 61), (119, 82, 50), (151, 103, 60), (73, 116, 52)]
    for index, (vx, vy) in enumerate(velocities):
        x = cx + vx * age
        y = cy + vy * age + int(0.42 * age * age)
        size = max(2, 7 - age // 4)
        if 0 <= x < SOURCE_WIDTH and 0 <= y < SOURCE_HEIGHT:
            cv2.rectangle(out, (x - size, y - size), (x + size, y + size),
                          colors[index % len(colors)], -1)
    return out


def state_overlay(frame: np.ndarray, transition, caption: str, event: str = "") -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    image = alpha_panel(image, (18, 16, 390, 122), outline=(72, 91, 111, 255))
    image = alpha_panel(image, (662, 16, 942, 102), outline=(72, 91, 111, 255))
    draw = ImageDraw.Draw(image)
    snapshot = transition.snapshot
    present = bool(snapshot["target_present"])
    status = "PRESENT" if present else "DESTROYED"
    color = GREEN if present else RED
    progress = float(snapshot["break_progress"])
    inventory = sum(int(value) for value in snapshot["inventory"].values())
    draw_text(draw, (35, 29), "WorldBridge 权威状态", 18, WHITE)
    draw_text(draw, (35, 57), f"对象 #100  ·  {status}", 20, color)
    draw.rounded_rectangle((35, 90, 270, 106), radius=7, fill=(53, 62, 70, 255))
    fill_width = int(235 * progress)
    if fill_width:
        draw.rounded_rectangle((35, 90, 35 + fill_width, 106), radius=7,
                               fill=YELLOW if progress < 1 else GREEN)
    draw_text(draw, (282, 87), f"{int(round(progress * 100)):d}%", 16, WHITE)
    draw_text(draw, (680, 29), "环境：OASIS + Adapter", 16, BLUE)
    draw_text(draw, (680, 55), "HUD/手部/裂纹：传统层", 15, MUTED)
    draw_text(draw, (680, 78), f"库存：{inventory}", 16, GREEN if inventory else WHITE)
    if caption:
        image = alpha_panel(image, (230, 430, 730, 478), radius=12,
                            fill=(12, 17, 23, 205))
        draw = ImageDraw.Draw(image)
        draw_text(draw, (480, 454), caption, 19, WHITE, "mm")
    if event:
        image = alpha_panel(image, (325, 135, 635, 190), radius=13,
                            fill=(58, 29, 22, 224), outline=YELLOW)
        draw = ImageDraw.Draw(image)
        draw_text(draw, (480, 162), event, 22, YELLOW, "mm")
    return np.asarray(image.convert("RGB"))


def compose_world(world: np.ndarray, transition, source_frame_index: int,
                  target_mask: np.ndarray, attack: bool, caption: str,
                  event: str = "", particle_age: int = -1,
                  show_labels: bool = True) -> np.ndarray:
    snapshot = transition.snapshot
    layered = crack_overlay(world, target_mask, float(snapshot["break_progress"]))
    layered = particle_overlay(layered, target_mask, particle_age)
    renderer = compose_world.renderer
    ui_state = HybridUIState(
        selected_slot=snapshot["selected_hotbar_slot"] - 1,
        attack=attack,
        inventory=dict(snapshot["inventory"]),
    )
    presented = renderer.compose(layered, ui_state, source_frame_index)
    scaled = cv2.resize(presented, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    if not show_labels:
        return scaled
    return state_overlay(scaled, transition, caption, event)


compose_world.renderer = HybridRenderer(erase_generated=False)


def closing_card(intact: np.ndarray, destroyed: np.ndarray) -> np.ndarray:
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:] = DARK
    left = cv2.resize(intact, (430, 242), interpolation=cv2.INTER_AREA)
    right = cv2.resize(destroyed, (430, 242), interpolation=cv2.INTER_AREA)
    canvas[105:347, 35:465] = left
    canvas[105:347, 495:925] = right
    image = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(image)
    draw_text(draw, (WIDTH // 2, 49), "本次 Demo 验证了什么？", 31, WHITE, "mm")
    draw_text(draw, (250, 82), "交互前", 19, MUTED, "mm")
    draw_text(draw, (710, 82), "WorldBridge 销毁后", 19, GREEN, "mm")
    draw_text(draw, (55, 380), "✓  三次攻击 → 损坏 0.4 / 0.8 / 1.0", 19, GREEN)
    draw_text(draw, (55, 414), "✓  方块消失由训练后的 OASIS Adapter 表现", 19, GREEN)
    draw_text(draw, (55, 448), "✓  库存 +1、HUD、手部与裂纹由传统层精确呈现", 19, GREEN)
    draw_text(draw, (55, 492), "限制：单训练场景；长时 rollout 仍可能出现淡残影", 17, YELLOW)
    return np.asarray(image.convert("RGB"))


def transition_record(transition):
    snapshot = transition.snapshot
    return {
        "state_version": int(snapshot["state_version"]),
        "target_present": bool(snapshot["target_present"]),
        "break_progress": float(snapshot["break_progress"]),
        "inventory": {str(key): int(value) for key, value in snapshot["inventory"].items()},
        "events": [event.kind for event in transition.result.events],
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    persistence_report = json.loads(
        (PERSISTENCE / "report.json").read_text(encoding="utf-8"))
    if source_report["status"] != "PASS":
        raise RuntimeError("single-frame Adapter source is not an accepted PASS")
    if persistence_report["status"] != "NO_GO":
        raise RuntimeError("expected the known persistence limitation to remain explicit")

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
    if transitions[-1].snapshot["target_present"]:
        raise AssertionError("third correct-tool attack did not destroy target")
    if transitions[-1].snapshot["inventory"] != {2: 1}:
        raise AssertionError("destroy event did not update inventory exactly once")

    frames: list[np.ndarray] = []
    intro = title_card()
    frames.extend([intro.copy() for _ in range(18)])

    ready = compose_world(
        intact, transitions[0], 0, target_mask, False,
        "目标锁定：对象 #100 · 按住攻击键")
    frames.extend([ready.copy() for _ in range(12)])

    keyframes = {"intro": intro, "ready": ready}
    global_index = 0
    particle_age = -1
    for hit in range(1, 4):
        previous, current = transitions[hit - 1], transitions[hit]
        for local in range(12):
            impact = local >= 6
            transition = current if impact else previous
            destroyed = not transition.snapshot["target_present"]
            if destroyed:
                world = destroyed_frames[0]
                if particle_age < 0:
                    particle_age = 0
                event = "block_destroyed · 库存 +1" if local <= 8 else ""
                caption = "权威状态已提交：对象不存在"
            else:
                world = intact
                event = "block_damaged · +0.40" if impact and local <= 8 else ""
                caption = f"第 {hit} 次攻击 · WorldBridge 计算损坏"
            frame = compose_world(
                world, transition, global_index, target_mask, True, caption,
                event=event, particle_age=particle_age)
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
            target_mask, False,
            f"持续状态检查 · 生成帧 {source_index + 1}/10",
            particle_age=particle_age)
        frames.append(frame)
        particle_age += 1
        global_index += 1
    keyframes["persistent"] = frames[-1]

    ending = closing_card(intact, destroyed_frames[-1])
    frames.extend([ending.copy() for _ in range(18)])
    keyframes["summary"] = ending
    array = np.stack(frames)
    video_info = write_video(OUTPUT / "integrated_interaction_demo.mp4", array, fps=FPS)

    for name, image in keyframes.items():
        Image.fromarray(image).save(OUTPUT / f"keyframe_{name}.png")
    contact_order = [
        "intro", "ready", "damage_80",
        "destroyed", "persistent", "summary",
    ]
    thumbnails = [
        cv2.resize(keyframes[name], (320, 180), interpolation=cv2.INTER_AREA)
        for name in contact_order
    ]
    contact = np.concatenate([
        np.concatenate(thumbnails[:3], axis=1),
        np.concatenate(thumbnails[3:], axis=1),
    ], axis=0)
    Image.fromarray(contact).save(OUTPUT / "contact_sheet.png")

    decoded_info, first, last = probe_video(OUTPUT / "integrated_interaction_demo.mp4")
    if first is None or last is None or first.mean() < 2 or last.mean() < 2:
        raise RuntimeError("decoded demo contains an empty first or last frame")
    report = {
        "status": "DEMO_COMPLETE",
        "claim_boundary": (
            "scripted single-scene engineering demo; cracks, particles, HUD and "
            "viewmodel are traditional overlays; only intact/destroyed world "
            "appearance comes from OASIS + spatial Adapter"),
        "video": video_info,
        "decoded_video": decoded_info,
        "duration_seconds": len(frames) / FPS,
        "frames": len(frames),
        "source_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "source_single_frame_status": source_report["status"],
        "source_persistence_status": persistence_report["status"],
        "authoritative_transitions": [transition_record(t) for t in transitions],
        "layers": {
            "world": "frozen OASIS + trained g00 spatial Adapter outputs",
            "state_and_physics": "deterministic WorldBridge",
            "presentation": "HybridRenderer plus deterministic crack/particle overlays",
        },
        "artifacts": {
            "video": "integrated_interaction_demo.mp4",
            "contact_sheet": "contact_sheet.png",
            "keyframes": sorted(path.name for path in OUTPUT.glob("keyframe_*.png")),
        },
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
