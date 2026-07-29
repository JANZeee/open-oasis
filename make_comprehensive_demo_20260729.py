"""Build a concise, claim-aware demo from the best verified local results.

The video deliberately separates three evidence levels:

1. the fixed-scene State Spine closed loop;
2. independently scored and causal ablation evidence;
3. the newer aligned-teacher upper bound and its not-yet-solved distillation.

It does not rerun OASIS and does not alter any experimental artifact.  All
captions are presentation-only and the exact inputs are recorded in the
generated manifest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable

import av
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/comprehensive_demo_20260729"
VIDEO = OUT / "state_spine_visual_coupler_complete_demo.mp4"
COVER = OUT / "state_spine_visual_coupler_complete_demo_cover.png"
CONTACT = OUT / "state_spine_visual_coupler_complete_demo_contact.png"
MANIFEST = OUT / "demo_manifest.json"

WIDTH = 1280
HEIGHT = 720
FPS = 12

BG = (10, 15, 23)
PANEL = (20, 28, 40)
PANEL_2 = (27, 37, 51)
WHITE = (244, 247, 251)
MUTED = (170, 183, 201)
TEAL = (73, 211, 190)
GREEN = (111, 224, 157)
BLUE = (103, 174, 255)
ORANGE = (255, 184, 108)
RED = (255, 108, 116)
LINE = (54, 70, 91)

CN_FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")
LATIN_FONT = Path("/System/Library/Fonts/HelveticaNeue.ttc")

SOURCES = {
    "closed_loop": ROOT / (
        "outputs/visual_coupler_f02_large_angle_object_transport_pilot/"
        "demo_large_angle_closed_loop.mp4"
    ),
    "official_compare": ROOT / (
        "outputs/official_oasis_large_angle_matched_baseline/"
        "comparison_full_system.mp4"
    ),
    "independent_gt": ROOT / (
        "outputs/visual_coupler_independent_test_gt_dense_confirm_v1/"
        "independent_gt_contact.png"
    ),
    "lifecycle_ablation": ROOT / (
        "outputs/visual_coupler_f02_key_ablation_20260723/"
        "lifecycle_invalidation_destroyed_revisit.png"
    ),
    "stage5w": ROOT / (
        "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/"
        "expanded_aligned_teacher_eval_tick318.png"
    ),
    "stage5x": ROOT / (
        "outputs/visual_coupler_v8_stage5x_expanded_teacher_distillation/"
        "expanded_teacher_distillation_eval_tick318.png"
    ),
}


def font(size: int, *, latin: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(LATIN_FONT if latin else CN_FONT), size)


F_TITLE = font(48)
F_H1 = font(36)
F_H2 = font(27)
F_BODY = font(22)
F_SMALL = font(17)
F_TINY = font(14)
F_NUM = font(38, latin=True)
F_NUM_SMALL = font(28, latin=True)


def canvas(color=BG) -> Image.Image:
    return Image.new("RGB", (WIDTH, HEIGHT), color)


def rounded(draw: ImageDraw.ImageDraw, box, radius=18, fill=PANEL, outline=None,
            width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline,
                           width=width)


def text_center(draw: ImageDraw.ImageDraw, xy, value: str, fnt, fill=WHITE):
    box = draw.textbbox((0, 0), value, font=fnt)
    x = xy[0] - (box[2] - box[0]) / 2
    y = xy[1] - (box[3] - box[1]) / 2
    draw.text((x, y), value, font=fnt, fill=fill)


def fit_image(img: Image.Image, box, *, contain=True,
              resample=Image.Resampling.LANCZOS) -> tuple[Image.Image, tuple[int, int]]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if contain:
        scale = min(bw / img.width, bh / img.height)
    else:
        scale = max(bw / img.width, bh / img.height)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    resized = img.resize(size, resample)
    return resized, (x0 + (bw - size[0]) // 2, y0 + (bh - size[1]) // 2)


def paste_fit(dst: Image.Image, src: Image.Image, box, *, contain=True,
              resample=Image.Resampling.LANCZOS):
    img, pos = fit_image(src, box, contain=contain, resample=resample)
    dst.paste(img, pos)


def top_bar(img: Image.Image, index: str, title: str, accent=TEAL,
            note: str | None = None):
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, WIDTH, 78), fill=(12, 18, 27))
    rounded(draw, (24, 20, 70, 58), radius=10, fill=accent)
    text_center(draw, (47, 39), index, F_SMALL, BG)
    draw.text((88, 18), title, font=F_H2, fill=WHITE)
    if note:
        box = draw.textbbox((0, 0), note, font=F_SMALL)
        draw.text((WIDTH - 28 - (box[2] - box[0]), 28), note,
                  font=F_SMALL, fill=MUTED)
    draw.line((0, 77, WIDTH, 77), fill=LINE, width=1)


def pill(draw: ImageDraw.ImageDraw, xy, value: str, color=TEAL,
         text_color=BG, fnt=F_SMALL, pad_x=13, pad_y=7):
    box = draw.textbbox((0, 0), value, font=fnt)
    w = box[2] - box[0] + pad_x * 2
    h = box[3] - box[1] + pad_y * 2
    x, y = xy
    rounded(draw, (x, y, x + w, y + h), radius=h // 2, fill=color)
    draw.text((x + pad_x, y + pad_y - 2), value, font=fnt, fill=text_color)
    return w, h


def wrap(draw: ImageDraw.ImageDraw, value: str, fnt, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in value:
        trial = current + char
        if draw.textbbox((0, 0), trial, font=fnt)[2] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def fade_edges(img: Image.Image, t: float, duration: float,
               fade: float = 0.35) -> Image.Image:
    alpha = min(1.0, t / fade, (duration - t) / fade)
    alpha = ease(max(0.0, alpha))
    if alpha >= 0.999:
        return img
    return Image.blend(Image.new("RGB", img.size, BG), img, alpha)


def decode_video(path: Path) -> tuple[list[Image.Image], float]:
    frames: list[Image.Image] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate)
        for frame in container.decode(video=0):
            frames.append(frame.to_image().convert("RGB"))
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return frames, rate


class H264Writer:
    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
        self.tmp.unlink(missing_ok=True)
        self.container = av.open(str(self.tmp), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("h264", rate=FPS)
        self.stream.width = WIDTH
        self.stream.height = HEIGHT
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "18", "preset": "medium"}
        self.frames = 0

    def add(self, img: Image.Image):
        if img.size != (WIDTH, HEIGHT):
            raise ValueError(img.size)
        frame = av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.tmp.replace(self.path)


def add_segment(writer: H264Writer, duration: float,
                render: Callable[[float, float], Image.Image]):
    count = round(duration * FPS)
    for i in range(count):
        t = i / FPS
        writer.add(fade_edges(render(t, duration), t, duration))


def title_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    draw = ImageDraw.Draw(img)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((690, -280, 1390, 420), fill=(30, 173, 157, 65))
    gd.ellipse((-260, 390, 420, 1010), fill=(70, 118, 255, 50))
    glow = glow.filter(ImageFilter.GaussianBlur(90))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(img)

    y = 178
    draw.text((78, y), "State Spine–Visual Coupler", font=F_TITLE, fill=WHITE)
    draw.text((80, y + 70), "完整成果演示", font=font(42), fill=TEAL)
    draw.text((80, y + 136), "在冻结生成式世界中，引入一丝可验证的确定性",
              font=F_H2, fill=MUTED)
    draw.line((80, y + 198, 1160, y + 198), fill=LINE, width=2)
    pill(draw, (80, y + 230), "固定场景", PANEL_2, WHITE)
    pill(draw, (207, y + 230), "单目标方块", PANEL_2, WHITE)
    pill(draw, (363, y + 230), "冻结 OASIS + VAE", PANEL_2, WHITE)
    pill(draw, (586, y + 230), "可重复闭环", TEAL, BG)
    draw.text((80, 646), "2026-07-29  |  本地 MacBook Pro M2 Pro",
              font=F_SMALL, fill=(110, 126, 147))
    return img


def architecture_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    top_bar(img, "01", "系统边界：状态负责事实，生成模型负责画面",
            note="State-authoritative hybrid system")
    draw = ImageDraw.Draw(img)
    boxes = [
        (32, 183, 225, 344, "玩家动作", "相机 · 攻击 · 工具", ORANGE),
        (267, 154, 504, 373, "State Spine", "命中 · 对象 · 破坏\n库存 · 版本", GREEN),
        (548, 154, 785, 373, "Visual Coupler", "状态条件 + 局部\n版本化视觉记忆", TEAL),
        (829, 154, 1071, 373, "冻结 OASIS", "+ VAE 生成世界画面", BLUE),
        (1113, 183, 1248, 344, "世界帧", "world", WHITE),
    ]
    reveal = min(len(boxes), max(1, int(t / 0.48) + 1))
    for i, (x0, y0, x1, y1, title, sub, color) in enumerate(boxes[:reveal]):
        rounded(draw, (x0, y0, x1, y1), radius=20, fill=PANEL,
                outline=color, width=3)
        text_center(draw, ((x0 + x1) // 2, y0 + 59), title, F_H2,
                    fill=color)
        for line_no, line in enumerate(sub.split("\n")):
            text_center(draw, ((x0 + x1) // 2, y0 + 113 + line_no * 29),
                        line, F_SMALL, fill=MUTED)
        if i and i < reveal:
            ax0 = boxes[i - 1][2] + 11
            ax1 = x0 - 11
            ay = (y0 + y1) // 2
            draw.line((ax0, ay, ax1, ay), fill=color, width=4)
            draw.polygon(((ax1, ay), (ax1 - 11, ay - 7),
                          (ax1 - 11, ay + 7)), fill=color)

    rounded(draw, (267, 424, 1071, 535), radius=18, fill=(15, 23, 34),
            outline=LINE, width=2)
    draw.text((292, 444), "传统前景只在最后合成", font=F_H2, fill=WHITE)
    draw.text((292, 489), "手部 · 工具 · 十字准星 · 物品栏；不反馈到 OASIS latent",
              font=F_BODY, fill=MUTED)
    pill(draw, (52, 591), "State Spine：0 参数", GREEN, BG)
    pill(draw, (303, 591), "Visual Coupler：161,251 参数", TEAL, BG)
    pill(draw, (681, 591), "OASIS + VAE：837.19M 冻结", BLUE, BG)
    draw.text((52, 659), "新增参数约为冻结生成栈的 0.0193%",
              font=F_SMALL, fill=MUTED)
    return img


def closed_loop_phase(index: int) -> tuple[str, str, tuple[int, int, int]]:
    if index == 0:
        return "初始：方块完整", "INTACT · inventory 0", GREEN
    if index <= 19:
        return "第一次转头：方块逐步离开视野", "State Spine 保留对象状态", BLUE
    if index <= 38:
        return "第一次回望：方块保持存在", "INTACT REVISIT", GREEN
    if index == 39:
        return "回望终点：同一对象仍在", "PERSISTENT PRESENCE", GREEN
    if index <= 42:
        return "十字准星命中 + 正确工具攻击", "RAY-GATED ATTACK", ORANGE
    if index == 43:
        return "权威破坏：事件仅一次，物品栏 +1", "DESTROYED · inventory 1", RED
    if index <= 62:
        return "第二次转头：保存 destroyed tombstone", "VERSIONED ABSENCE", BLUE
    if index <= 81:
        return "第二次回望：方块不应复活", "DESTROYED REVISIT", RED
    return "最终回望：保持消失", "NO RESURRECTION", GREEN


def add_closed_loop(writer: H264Writer):
    frames, rate = decode_video(SOURCES["closed_loop"])
    duration = len(frames) / rate
    count = round(duration * FPS)
    for i in range(count):
        t = i / FPS
        source_index = min(len(frames) - 1, int(t * rate))
        base = frames[source_index]
        img = canvas()
        title, state, accent = closed_loop_phase(source_index)
        top_bar(img, "02", title, accent=accent,
                note=f"闭环 {source_index + 1:02d}/83")
        paste_fit(img, base, (64, 78, 1216, 720), contain=True,
                  resample=Image.Resampling.BICUBIC)
        draw = ImageDraw.Draw(img)
        pill(draw, (84, 96), state, accent, BG)
        # Seven-part trajectory timeline.
        x0, x1, y = 84, 1196, 692
        draw.line((x0, y, x1, y), fill=(255, 255, 255, 110), width=4)
        progress = source_index / 82
        draw.line((x0, y, x0 + int((x1 - x0) * progress), y),
                  fill=accent, width=5)
        writer.add(fade_edges(img, t, duration, fade=0.25))


def add_official_compare(writer: H264Writer, duration=7.0):
    frames, _rate = decode_video(SOURCES["official_compare"])
    count = round(duration * FPS)
    for i in range(count):
        t = i / FPS
        source_index = min(len(frames) - 1,
                           round((len(frames) - 1) * i / max(count - 1, 1)))
        img = canvas()
        top_bar(img, "03", "同初始帧、同动作：原始 OASIS 与完整系统",
                accent=BLUE, note="DDIM10 · 8-frame context")
        paste_fit(img, frames[source_index], (0, 92, WIDTH, 528), contain=True,
                  resample=Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img)
        rounded(draw, (34, 548, 1246, 690), radius=18, fill=PANEL,
                outline=LINE, width=1)
        draw.text((62, 568), "原始 OASIS", font=F_BODY, fill=WHITE)
        draw.text((62, 608), "长程 rollout 出现明显整体漂移与条纹退化",
                  font=F_SMALL, fill=MUTED)
        draw.text((621, 568), "增强系统", font=F_BODY, fill=TEAL)
        draw.text((621, 608), "State Spine 闭合逻辑；局部记忆维持对象状态",
                  font=F_SMALL, fill=MUTED)
        draw.text((62, 654), "本机测得：官方全窗口 5.00 s/frame  →  缓存推理 1.68 s/frame",
                  font=F_SMALL, fill=GREEN)
        writer.add(fade_edges(img, t, duration, fade=0.3))


def independent_gt_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    top_bar(img, "04", "独立 Test GT：评分图像从未用于训练、reference 或推理输入",
            accent=GREEN, note="未见 OASIS 相机轨迹 · fixed f02")
    contact = Image.open(SOURCES["independent_gt"]).convert("RGB")
    paste_fit(img, contact, (18, 96, 1262, 500), contain=True,
              resample=Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img)
    metrics = [
        ("完整状态正确率", "33.3%  →  87.9%", GREEN),
        ("完整 ROI MAE", "54.14  →  31.74", TEAL),
        ("毁灭 ROI MAE", "22.88  →  17.94", TEAL),
        ("State Spine", "两路均精确", BLUE),
    ]
    for j, (label, value, color) in enumerate(metrics):
        x0 = 24 + j * 313
        rounded(draw, (x0, 522, x0 + 293, 674), radius=17, fill=PANEL,
                outline=LINE, width=1)
        draw.text((x0 + 18, 543), label, font=F_SMALL, fill=MUTED)
        draw.text((x0 + 18, 590), value, font=font(28), fill=color)
        if j in (1, 2):
            improvement = "-41.4%" if j == 1 else "-21.6%"
            draw.text((x0 + 19, 638), improvement, font=F_TINY, fill=GREEN)
    return img


def lifecycle_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    top_bar(img, "05", "关键消融：视觉记忆必须随对象生命周期版本失效",
            accent=ORANGE, note="唯一变量：lifecycle invalidation")
    source = Image.open(SOURCES["lifecycle_ablation"]).convert("RGB")
    paste_fit(img, source, (20, 102, 1260, 515), contain=True,
              resample=Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img)
    rounded(draw, (36, 545, 1244, 684), radius=18, fill=PANEL,
            outline=LINE, width=1)
    text_center(draw, (255, 586), "完整系统", F_BODY, TEAL)
    text_center(draw, (255, 635), "复活 0 / 29", font(28), GREEN)
    text_center(draw, (660, 586), "禁用版本失效", F_BODY, ORANGE)
    text_center(draw, (660, 635), "复活 28 / 29", font(28), RED)
    draw.line((866, 565, 866, 663), fill=LINE, width=2)
    draw.text((900, 571), "两路 State Spine 均正确", font=F_SMALL, fill=WHITE)
    draw.text((900, 610), "破坏一次 · 库存 +1 · version 正确",
              font=F_SMALL, fill=MUTED)
    draw.text((900, 647), "→ 视觉差异来自记忆版本机制",
              font=F_SMALL, fill=GREEN)
    return img


def contact_cell(sheet: Image.Image, row: int, column: int,
                 columns: int) -> Image.Image:
    cell_w = sheet.width // columns
    row_h = sheet.height // 12
    # Every source row has a 44 px label band followed by a 360 px image.
    header_h = row_h - 360
    return sheet.crop((column * cell_w, row * row_h + header_h,
                       (column + 1) * cell_w, (row + 1) * row_h))


def teacher_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    top_bar(img, "06", "最新机制验证：用对齐的 OASIS scene token 补全删除后的环境",
            accent=TEAL, note="Stage 5W · teacher/oracle upper bound")
    sheet = Image.open(SOURCES["stage5w"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    labels = [("Sparse OASIS", MUTED), ("Destroyed-prompt teacher", BLUE),
              ("Bounded local transport", TEAL)]
    for col, (label, color) in enumerate(labels):
        text_center(draw, (218 + col * 416, 108), label, F_SMALL, color)
    rows = [(1, "Scene t00 · right"), (4, "Scene t02 · left")]
    for ridx, (source_row, label) in enumerate(rows):
        y0 = 133 + ridx * 234
        for col in range(3):
            cell = contact_cell(sheet, source_row, col, 3)
            x0 = 18 + col * 416
            paste_fit(img, cell, (x0, y0, x0 + 400, y0 + 225), contain=True,
                      resample=Image.Resampling.LANCZOS)
        pill(draw, (30, y0 + 12), label, (12, 18, 27), WHITE, F_TINY, 10, 5)
    rounded(draw, (22, 612, 1258, 700), radius=16, fill=PANEL,
            outline=LINE, width=1)
    draw.text((48, 631), "72 / 72 pairs PASS", font=F_BODY, fill=GREEN)
    draw.text((331, 631), "ROI 误差降低 98.21%", font=F_BODY, fill=TEAL)
    draw.text((653, 631), "边界误差降低 90.39%", font=F_BODY, fill=TEAL)
    draw.text((1008, 631), "mask 外变化 0.155", font=F_SMALL, fill=MUTED)
    draw.text((48, 671), "严格边界：这是 Train-cache 内的局部 teacher 上限；Test 保持封存，不能表述为已学会泛化。",
              font=F_TINY, fill=ORANGE)
    return img


def learned_boundary_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    top_bar(img, "07", "学习化进展与当前边界：核心残影变少，边缘仍未学稳",
            accent=RED, note="Stage 5X · NO_GO")
    sheet = Image.open(SOURCES["stage5x"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    labels = [("Sparse", MUTED), ("OASIS teacher", BLUE),
              ("Local oracle", TEAL), ("Learned head", ORANGE)]
    for col, (label, color) in enumerate(labels):
        text_center(draw, (160 + col * 320, 110), label, F_SMALL, color)
    # t05-left clearly exposes the remaining border/texture problem.
    source_row = 10
    for col in range(4):
        cell = contact_cell(sheet, source_row, col, 4)
        x0 = 8 + col * 320
        paste_fit(img, cell, (x0, 137, x0 + 312, 313), contain=True,
                  resample=Image.Resampling.LANCZOS)
    rounded(draw, (32, 355, 1248, 661), radius=22, fill=PANEL,
            outline=LINE, width=1)
    cards = [
        (60, "5,777", "新增 residual-head 参数", TEAL),
        (364, "89.28%", "训练 delta MSE 降低", GREEN),
        (668, "57.47%", "eval ROI 平均改善", GREEN),
        (972, "0.12%", "eval 边界平均改善", RED),
    ]
    for x, value, label, color in cards:
        draw.text((x, 393), value, font=F_NUM, fill=color)
        draw.text((x, 449), label, font=F_SMALL, fill=MUTED)
    draw.line((60, 500, 1220, 500), fill=LINE, width=2)
    draw.text((60, 529), "结论：局部 teacher 证明机制可行；当前小头尚不能稳定复现边界融合，因此未接受 checkpoint。",
              font=F_BODY, fill=WHITE)
    draw.text((60, 583), "下一步应改进结构/边界感知，而不是继续声称 Visual Coupler 已独立获得通用记忆。",
              font=F_SMALL, fill=ORANGE)
    return img


def final_frame(t: float, duration: float) -> Image.Image:
    img = canvas()
    draw = ImageDraw.Draw(img)
    draw.text((64, 65), "当前可以严格成立的结论", font=F_H1, fill=TEAL)
    draw.text((66, 119), "What is verified today", font=F_SMALL, fill=MUTED)
    statements = [
        ("01", "State Spine 精确执行准星命中、单次破坏、库存 +1 与版本更新", GREEN),
        ("02", "3 个扩散 seed：状态 / 库存成功率 100%，destroyed 复活率 0%", GREEN),
        ("03", "冻结 OASIS 在固定场景闭环中服从完整 / destroyed 对象状态", TEAL),
        ("04", "独立 Test GT 与关键消融提供了非循环、因果证据", ORANGE),
        ("05", "零 gate / 零 mask：RGB 与 latent 逐位中性不回归", BLUE),
    ]
    for i, (num, statement, color) in enumerate(statements):
        y = 151 + i * 71
        rounded(draw, (62, y, 1218, y + 55), radius=14, fill=PANEL,
                outline=LINE, width=1)
        rounded(draw, (78, y + 8, 122, y + 47), radius=10, fill=color)
        text_center(draw, (100, y + 28), num, F_SMALL, BG)
        draw.text((145, y + 12), statement, font=F_BODY, fill=WHITE)
    rounded(draw, (62, 526, 1218, 647), radius=18, fill=(15, 23, 34),
            outline=(87, 112, 143), width=2)
    draw.text((86, 550), "边界：固定场景 · 单目标 · 有限视角轨迹",
              font=F_BODY, fill=ORANGE)
    draw.text((86, 590), "当前闭环依赖 reference-conditioned local transport；不是已学得的通用三维世界记忆。",
              font=F_SMALL, fill=MUTED)
    draw.text((64, 680), "State Spine–Visual Coupler Architecture",
              font=F_TINY, fill=(105, 123, 146))
    return img


def probe(path: Path) -> dict:
    count = 0
    first = last = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        info = {
            "codec": stream.codec_context.name,
            "pixel_format": stream.codec_context.pix_fmt,
            "width": stream.width,
            "height": stream.height,
            "fps": float(stream.average_rate),
        }
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            first = rgb if first is None else first
            last = rgb
            count += 1
    info["frames"] = count
    info["duration_seconds"] = count / info["fps"]
    info["first_frame_mean"] = float(first.mean())
    info["last_frame_mean"] = float(last.mean())
    return info


def make_contact(path: Path):
    picks = [0.6, 3.8, 8.0, 13.0, 19.0, 25.0, 30.0, 35.0,
             40.0, 44.0, 48.0]
    frames: list[Image.Image] = []
    with av.open(str(path)) as container:
        decoded = [f.to_image().convert("RGB") for f in container.decode(video=0)]
    for sec in picks:
        index = min(len(decoded) - 1, round(sec * FPS))
        thumb = decoded[index].resize((320, 180), Image.Resampling.LANCZOS)
        frame = Image.new("RGB", (320, 207), BG)
        frame.paste(thumb, (0, 0))
        d = ImageDraw.Draw(frame)
        d.text((9, 184), f"{sec:04.1f}s", font=F_TINY, fill=MUTED)
        frames.append(frame)
    columns = 4
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new("RGB", (columns * 320, rows * 207), BG)
    for i, frame in enumerate(frames):
        sheet.paste(frame, ((i % columns) * 320, (i // columns) * 207))
    sheet.save(CONTACT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(path) for path in SOURCES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing demo sources:\n" + "\n".join(missing))

    writer = H264Writer(VIDEO)
    try:
        add_segment(writer, 3.2, title_frame)
        add_segment(writer, 4.8, architecture_frame)
        add_closed_loop(writer)
        add_official_compare(writer, 7.0)
        add_segment(writer, 5.2, independent_gt_frame)
        add_segment(writer, 4.6, lifecycle_frame)
        add_segment(writer, 5.8, teacher_frame)
        add_segment(writer, 5.0, learned_boundary_frame)
        add_segment(writer, 5.0, final_frame)
    finally:
        writer.close()

    info = probe(VIDEO)
    if info["codec"] != "h264" or info["pixel_format"] != "yuv420p":
        raise RuntimeError(f"unexpected video format: {info}")
    if info["width"] != WIDTH or info["height"] != HEIGHT:
        raise RuntimeError(f"unexpected video dimensions: {info}")

    COVER.write_bytes(b"")
    cover = title_frame(1.0, 3.2)
    # Add a small visual proof strip to make the thumbnail result-oriented.
    closed, _ = decode_video(SOURCES["closed_loop"])
    proof = Image.new("RGB", (720, 135), PANEL)
    for j, idx in enumerate((0, 39, 43, 82)):
        tile = closed[idx].resize((180, 101), Image.Resampling.LANCZOS)
        proof.paste(tile, (j * 180, 0))
    pd = ImageDraw.Draw(proof)
    labels = ("完整", "回望仍在", "破坏 +1", "回望不复活")
    for j, label in enumerate(labels):
        text_center(pd, (j * 180 + 90, 119), label, F_TINY,
                    GREEN if j != 2 else ORANGE)
    cover.paste(proof, (480, 480))
    cover.save(COVER)
    make_contact(VIDEO)

    manifest = {
        "status": "PASS_COMPREHENSIVE_DEMO_RENDER",
        "output": str(VIDEO.relative_to(ROOT)),
        "cover": str(COVER.relative_to(ROOT)),
        "contact": str(CONTACT.relative_to(ROOT)),
        "video": info,
        "sources": {key: str(path.relative_to(ROOT)) for key, path in SOURCES.items()},
        "chapters": [
            "architecture and frozen boundary",
            "83-frame fixed-scene closed loop with traditional HUD",
            "official OASIS matched baseline",
            "independent Test-GT evaluation",
            "lifecycle invalidation causal ablation",
            "Stage 5W aligned OASIS teacher/local transport upper bound",
            "Stage 5X learned-head NO_GO boundary",
        ],
        "claim_boundary": (
            "Fixed scene, one target/tool/slot and limited camera trajectories. "
            "The Stage 5W result is a Train-cache teacher/oracle upper bound; "
            "Stage 5X did not produce an accepted learned checkpoint."
        ),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
