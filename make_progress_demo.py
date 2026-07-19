"""Build a short, evidence-backed progress demo from existing artifacts."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_io import read_video, write_video


ROOT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_LIGHT = "/System/Library/Fonts/STHeiti Light.ttc"


def font(size, light=False):
    return ImageFont.truetype(FONT_LIGHT if light else FONT, size)


def card(title, lines, footer=None, accent=(76, 190, 157)):
    h, w = 360, 640
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array([16, 25, 42], np.float32)
    bottom = np.array([29, 45, 67], np.float32)
    arr = np.broadcast_to(top * (1 - yy) + bottom * yy, (h, w, 3)).copy().astype(np.uint8)
    im = Image.fromarray(arr).convert("RGBA")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((35, 30, 605, 330), radius=18, fill=(8, 14, 25, 190),
                        outline=(*accent, 255), width=2)
    d.rectangle((58, 64, 68, 115), fill=(*accent, 255))
    d.text((85, 62), title, font=font(30), fill=(245, 248, 252, 255))
    y = 133
    for line in lines:
        d.ellipse((69, y + 7, 77, y + 15), fill=(*accent, 255))
        d.text((91, y), line, font=font(19, light=True), fill=(220, 230, 239, 255))
        y += 39
    if footer:
        d.text((58, 296), footer, font=font(14, light=True), fill=(146, 166, 184, 255))
    return np.asarray(im.convert("RGB"))


def banner(frame, title, subtitle, tag=None):
    im = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle((0, 0, 640, 61), fill=(5, 10, 18, 205))
    d.text((16, 8), title, font=font(20), fill=(248, 250, 252, 255))
    d.text((16, 34), subtitle, font=font(13, light=True), fill=(177, 202, 220, 255))
    if tag:
        box = d.textbbox((0, 0), tag, font=font(13))
        tw = box[2] - box[0]
        d.rounded_rectangle((620 - tw - 18, 14, 628, 45), radius=8,
                            fill=(46, 157, 128, 230))
        d.text((620 - tw - 13, 20), tag, font=font(13), fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(im, overlay).convert("RGB"))


def bridge_frame(episodes, t):
    canvas = Image.new("RGB", (640, 360), (18, 28, 42))
    d = ImageDraw.Draw(canvas)
    d.text((18, 12), "WorldBridge：同一世界的三种反事实", font=font(22),
           fill=(245, 248, 252))
    d.text((18, 44), "动作 t 严格驱动状态 t+1；方块状态由确定性物理维护",
           font=font(13, light=True), fill=(166, 194, 214))
    labels = (("正确工具", "break"), ("错误工具", "wrong_tool"), ("不攻击", "no_attack"))
    positions = (16, 224, 432)
    for x, (label, key) in zip(positions, labels):
        data = episodes[key]
        tile = cv2.resize(data["rgb"][t], (192, 108), interpolation=cv2.INTER_NEAREST)
        tile_im = Image.fromarray(tile)
        canvas.paste(tile_im, (x, 92))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((x, 72, x + 192, 92), fill=(7, 12, 20))
        draw.text((x + 6, 73), label, font=font(13), fill=(235, 241, 247))
        # Exact center ray marker.
        draw.line((x + 92, 146, x + 100, 146), fill=(255, 255, 255), width=1)
        draw.line((x + 96, 142, x + 96, 150), fill=(255, 255, 255), width=1)
        present = bool(data["target_present"][t])
        progress = float(data["break_progress"][t])
        state_text = "目标存在" if present else "目标已破坏"
        color = (237, 192, 76) if present else (80, 205, 153)
        draw.text((x + 2, 211), state_text, font=font(15), fill=color)
        draw.text((x + 2, 237), f"破坏进度 {progress:.2f}", font=font(12, light=True),
                  fill=(188, 204, 218))
    phase = ("选择工具" if t < 5 else "攻击并更新状态" if t <= 10
             else "转出视野" if t <= 20 else "转回原视角")
    d.rounded_rectangle((18, 282, 622, 334), radius=10, fill=(8, 14, 24),
                        outline=(57, 91, 118), width=1)
    d.text((32, 293), f"阶段：{phase}", font=font(17), fill=(228, 235, 242))
    d.text((426, 299), f"frame {t:02d}/31", font=font(12), fill=(127, 159, 182))
    return np.asarray(canvas)


def main():
    outdir = ROOT / "outputs" / "progress_demo"
    outdir.mkdir(parents=True, exist_ok=True)
    hybrid = read_video(ROOT / "outputs/hybrid_overlay/hybrid.mp4")[0].numpy()
    episodes = {}
    for variant in ("break", "wrong_tool", "no_attack"):
        with np.load(ROOT / f"datasets/tiny_voxel_interactions_v1/episodes/scene00_{variant}.npz") as d:
            episodes[variant] = {k: d[k].copy() for k in d.files}

    frames = []
    title = card("混合式生成世界：已有成果", [
        "OASIS 生成环境，传统代码稳定渲染 HUD 与工具",
        "稀疏 latent 记忆支持转出视野后原路回望",
        "WorldBridge 维护可查询、不会复活的方块状态",
    ], "本视频全部来自当前仓库已有实验；无新增模型效果宣称")
    frames.extend([title] * 8)

    # Double-speed summary: departure → object out of view → keyframe return.
    indices = np.linspace(0, 61, 32, dtype=int)
    for idx in indices:
        if idx <= 20:
            phase = "转向：近景物体离开视野"
        elif idx < 58:
            phase = "沿视觉 yaw 关键帧记忆回转"
        else:
            phase = "返回起始视角"
        frames.append(banner(hybrid[idx], "生成环境 + 传统稳定前景",
                             phase, "HUD 稳定度 σ=0"))

    for t in range(32):
        frames.append(bridge_frame(episodes, t))

    result = card("当前验证结果", [
        "Bridge：1116 次状态转移，0 次不一致",
        "状态探针：3 个 seed 的破坏事件 F1 均为 1.0*",
        "OASIS 零门控 Adapter：10 步 rollout 逐位一致",
        "*仅代表 1.32MB 程序化小数据集，不代表真实世界泛化",
    ], "下一步：获取同步的真实 RGB / depth / voxel 数据后训练视觉服从", accent=(104, 168, 245))
    frames.extend([result] * 16)

    info = write_video(outdir / "demo.mp4", frames, fps=8)
    picks = [0, 16, 32, 47, 56, 70, len(frames) - 1]
    thumbs = [cv2.resize(frames[i], (320, 180)) for i in picks]
    contact = np.vstack([np.hstack(thumbs[:4]),
                         np.hstack(thumbs[4:] + [np.zeros_like(thumbs[0])])])
    cv2.imwrite(str(outdir / "contact.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    report = {
        "frames": len(frames), "fps": 8, "seconds": len(frames) / 8,
        "sources": ["outputs/hybrid_overlay/hybrid.mp4",
                    "datasets/tiny_voxel_interactions_v1/episodes/scene00_*.npz"],
        "video": info,
    }
    (outdir / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
