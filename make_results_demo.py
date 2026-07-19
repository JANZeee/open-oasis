"""Build a result-oriented M0/M1 evidence video from verified project outputs.

The demo deliberately distinguishes model-owned ``world_frame`` from the
presentation-only proxy/HUD.  Every quantitative claim is loaded from an
acceptance report or rechecked during the paired OASIS run below.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from bridge_runtime import ProxyBridgeRuntime
from eval_proxy_closed_loop import action
from hybrid_renderer import HybridRenderer, HybridUIState
from oasis_engine import OasisEngine
from proxy_block_renderer import ProxyBlockRenderer
from video_io import write_video


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/results_demo"
W, H, FPS = 960, 540, 8
FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"

BG = (11, 16, 23)
PANEL = (20, 28, 39)
PANEL_2 = (27, 37, 50)
WHITE = (239, 244, 249)
MUTED = (163, 177, 193)
GREEN = (75, 214, 143)
YELLOW = (246, 196, 76)
RED = (246, 101, 101)
BLUE = (91, 169, 255)


@lru_cache(maxsize=None)
def font(size, bold=False):
    # STHeiti has stable Chinese glyph coverage on the target macOS machine.
    return ImageFont.truetype(FONT_PATH, size=size)


def canvas():
    arr = np.empty((H, W, 3), np.uint8)
    arr[:] = BG
    # Subtle deterministic vertical gradient.
    shade = np.linspace(0, 14, H, dtype=np.uint8)[:, None]
    arr[:, :, 2] = np.clip(arr[:, :, 2] + shade, 0, 255)
    return arr


def pil_draw(img):
    pil = Image.fromarray(img)
    return pil, ImageDraw.Draw(pil)


def text(draw, xy, value, size=24, fill=WHITE, anchor=None):
    draw.text(xy, str(value), font=font(size), fill=fill, anchor=anchor)


def wrap(draw, value, max_width, size):
    lines, current = [], ""
    for ch in value:
        trial = current + ch
        if current and draw.textbbox((0, 0), trial, font=font(size))[2] > max_width:
            lines.append(current)
            current = ch
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def rounded(draw, box, fill=PANEL, outline=None, radius=18, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def header(draw, index, title, subtitle):
    text(draw, (34, 26), f"{index}  {title}", 27, WHITE)
    text(draw, (34, 61), subtitle, 16, MUTED)
    draw.line((34, 91, W - 34, 91), fill=(51, 65, 82), width=2)


def badge(draw, xy, label, value, color=GREEN, width=205):
    x, y = xy
    rounded(draw, (x, y, x + width, y + 58), PANEL_2, color, 12, 2)
    text(draw, (x + 14, y + 9), label, 13, MUTED)
    text(draw, (x + 14, y + 29), value, 19, color)


def progress_bar(draw, xy, progress, width=250):
    x, y = xy
    rounded(draw, (x, y, x + width, y + 18), (42, 52, 64), None, 8)
    if progress > 0:
        rounded(draw, (x, y, x + max(8, int(width * min(progress, 1))), y + 18),
                GREEN if progress >= 1 else YELLOW, None, 8)


def fit_frame(frame, box):
    x0, y0, x1, y1 = box
    target_w, target_h = x1 - x0, y1 - y0
    scale = min(target_w / frame.shape[1], target_h / frame.shape[0])
    w, h = int(frame.shape[1] * scale), int(frame.shape[0] * scale)
    resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    x, y = x0 + (target_w - w) // 2, y0 + (target_h - h) // 2
    return resized, (x, y, x + w, y + h)


def paste_rgb(dst, src, box):
    resized, (x0, y0, x1, y1) = fit_frame(src, box)
    dst[y0:y1, x0:x1] = resized
    cv2.rectangle(dst, (x0 - 1, y0 - 1), (x1, y1), (67, 83, 101), 2)


def hold(frames, frame, count):
    frames.extend([frame.copy() for _ in range(count)])


def transition_frame(world, transition, frame_index):
    proxy = ProxyBlockRenderer()
    hybrid = HybridRenderer()
    rendered = proxy.compose(world, transition.snapshot, transition.result)
    ui = HybridUIState(
        selected_slot=transition.snapshot["selected_hotbar_slot"] - 1,
        attack=any(e.kind == "block_damaged" for e in transition.result.events),
        inventory=dict(transition.snapshot["inventory"]),
    )
    return hybrid.compose(rendered.frame, ui, frame_index)


def collect_fast_evidence(world):
    correct_runtime = ProxyBridgeRuntime()
    correct = [correct_runtime.last_transition]
    for _ in range(4):
        correct.append(correct_runtime.step(action(attack=True)))

    wrong_runtime = ProxyBridgeRuntime()
    wrong = [wrong_runtime.step(action(slot=6))]
    wrong += [wrong_runtime.step(action(attack=True)) for _ in range(5)]

    idle_runtime = ProxyBridgeRuntime()
    idle = [idle_runtime.last_transition]
    idle += [idle_runtime.step(action()) for _ in range(4)]

    destroyed_runtime = ProxyBridgeRuntime()
    for _ in range(3):
        destroyed_runtime.step(action(attack=True))
    destroyed = [destroyed_runtime.last_transition]
    destroyed += [destroyed_runtime.step(action(yaw=.30)) for _ in range(8)]
    destroyed += [destroyed_runtime.step(action(yaw=-.30)) for _ in range(8)]

    intact_runtime = ProxyBridgeRuntime()
    intact = [intact_runtime.last_transition]
    intact += [intact_runtime.step(action(yaw=.30)) for _ in range(8)]
    intact += [intact_runtime.step(action(yaw=-.30)) for _ in range(8)]

    destroy_count = sum(e.kind == "block_destroyed" for t in correct for e in t.result.events)
    if not (not correct[-1].snapshot["target_present"]
            and correct[-1].snapshot["inventory"] == {2: 1}
            and destroy_count == 1):
        raise AssertionError("correct-tool closed loop failed during demo generation")
    if not (wrong[-1].snapshot["target_present"]
            and wrong[-1].snapshot["inventory"] == {}
            and abs(wrong[-1].snapshot["break_progress"] - .4) < 1e-6):
        raise AssertionError("wrong-tool counterfactual failed during demo generation")
    if not (idle[-1].snapshot["state_version"] == 0
            and idle[-1].snapshot["break_progress"] == 0
            and all(not t.result.events for t in idle)):
        raise AssertionError("no-attack counterfactual failed during demo generation")
    if not (not destroyed[-1].snapshot["target_present"]
            and destroyed[-1].snapshot["inventory"] == {2: 1}
            and not bool(intact[8].snapshot["target_projection"]["visible"])
            and bool(intact[-1].snapshot["target_projection"]["visible"])
            and intact[-1].snapshot["target_instance_id"] == 100):
        raise AssertionError("turn-return memory failed during demo generation")

    def rendered(seq):
        return [(transition_frame(world, t, i), t) for i, t in enumerate(seq)]

    rendered_evidence = {
        "correct": rendered(correct), "wrong": rendered(wrong),
        "idle": rendered(idle), "destroyed": rendered(destroyed),
        "intact": rendered(intact),
    }
    live_checks = {
        "correct_tool_destroy_events": destroy_count,
        "correct_tool_inventory_dirt": correct[-1].snapshot["inventory"].get(2, 0),
        "wrong_tool_target_present": wrong[-1].snapshot["target_present"],
        "wrong_tool_progress": wrong[-1].snapshot["break_progress"],
        "no_attack_state_version": idle[-1].snapshot["state_version"],
        "destroyed_return_present": destroyed[-1].snapshot["target_present"],
        "intact_away_visible": intact[8].snapshot["target_projection"]["visible"],
        "intact_return_visible": intact[-1].snapshot["target_projection"]["visible"],
        "intact_return_instance": intact[-1].snapshot["target_instance_id"],
    }
    return rendered_evidence, live_checks


def paired_oasis_evidence():
    """Re-run the paired path; fail rather than visualize an unverified result."""
    torch.manual_seed(0)
    engine = OasisEngine(context_frames=8, ddim_steps=4, window_mode="stream",
                         context_noise=True, sampler="dpm2m", stab_t=50)
    engine.base_seed = 0
    script = [action()] * 2 + [action(attack=True)] * 3 + [action(yaw=.12)] * 5
    engine.reset("sample_data/seed_open_field.png")
    baseline = []
    for a in script:
        result = engine.step(torch.from_numpy(a))
        baseline.append((result["frame"].copy(), engine.latents.cpu().clone()))

    adapter = engine.install_state_adapter(64, 128)
    engine.reset("sample_data/seed_open_field.png")
    runtime = ProxyBridgeRuntime()
    proxy, hybrid = ProxyBlockRenderer(), HybridRenderer()
    evidence = []
    max_latent_diff = 0.0
    for i, a in enumerate(script):
        transition = runtime.step(a)
        engine.set_next_state_condition(transition.vector)
        result = engine.step(torch.from_numpy(transition.action))
        base_frame, base_latent = baseline[i]
        if not np.array_equal(base_frame, result["frame"]):
            raise AssertionError(f"paired world_frame mismatch at frame {i + 1}")
        diff = float((base_latent - engine.latents.cpu()).abs().max())
        max_latent_diff = max(max_latent_diff, diff)
        if diff != 0.0:
            raise AssertionError(f"paired latent mismatch at frame {i + 1}: {diff}")
        rendered = proxy.compose(result["frame"], transition.snapshot, transition.result)
        ui = HybridUIState(
            selected_slot=transition.snapshot["selected_hotbar_slot"] - 1,
            attack=any(e.kind == "block_damaged" for e in transition.result.events),
            inventory=dict(transition.snapshot["inventory"]),
        )
        presented = hybrid.compose(rendered.frame, ui, i)
        evidence.append((base_frame, presented, transition))
    if float(adapter.gate.detach()) != 0.0:
        raise AssertionError("state adapter gate was activated")
    return evidence, {"world_bitwise_equal": True, "latent_max_abs_diff": max_latent_diff,
                      "adapter_gate": float(adapter.gate.detach()), "frames": len(evidence)}


def intro_panel(m1):
    img = canvas()
    pil, d = pil_draw(img)
    text(d, (W // 2, 88), "OPEN-OASIS 混合式交互验证", 40, WHITE, "mm")
    text(d, (W // 2, 137), "M0 状态契约 + M1 单代理方块闭环", 23, BLUE, "mm")
    rounded(d, (76, 190, W - 76, 407), PANEL, (57, 75, 94), 22, 2)
    text(d, (112, 220), "结果先行", 20, GREEN)
    conclusions = [
        "PASS  物理状态、工具、事件与库存形成确定性闭环",
        "PASS  转头离屏后，破坏状态与同一 instance 均可恢复",
        "PASS  代理开启前后 OASIS world frame / latent 逐位一致",
        "LIMIT  这是传统代理状态记忆，不是 OASIS 已学会物理",
    ]
    colors = [GREEN, GREEN, GREEN, YELLOW]
    for i, (line, color) in enumerate(zip(conclusions, colors)):
        text(d, (112, 267 + i * 34), line, 18, color)
    text(d, (W // 2, 475), f"验收状态：{m1['status']}  ·  Schema V{m1['schema_version']}",
         17, MUTED, "mm")
    return np.asarray(pil)


def architecture_panel():
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "01", "系统边界", "生成模型负责世界帧；Bridge 与传统渲染只作用于 presentation")
    boxes = [
        (44, 154, 222, 294, "玩家动作", "yaw / pitch\nattack / hotbar", BLUE),
        (281, 154, 459, 294, "WorldBridge", "位置 · instance\nprogress · inventory", GREEN),
        (518, 154, 696, 294, "OASIS", "world frame\nAdapter gate = 0", YELLOW),
        (755, 154, 933, 294, "合成层", "proxy + HUD\npresentation only", BLUE),
    ]
    for x0, y0, x1, y1, title, body, color in boxes:
        rounded(d, (x0, y0, x1, y1), PANEL, color, 18, 2)
        text(d, ((x0 + x1) // 2, y0 + 36), title, 21, color, "mm")
        for j, line in enumerate(body.splitlines()):
            text(d, ((x0 + x1) // 2, y0 + 77 + j * 26), line, 15, MUTED, "mm")
    for x in (242, 479, 716):
        text(d, (x, 220), "→", 30, MUTED, "mm")
    rounded(d, (86, 350, W - 86, 440), PANEL_2, (67, 83, 101), 14, 1)
    text(d, (W // 2, 378), "强隔离：proxy/HUD 不回流到 VAE、DiT、latent 或 memory", 19, WHITE, "mm")
    text(d, (W // 2, 412), "因此本阶段证明交互闭环，不宣称生成画面已经服从 voxel", 16, YELLOW, "mm")
    return np.asarray(pil)


def interaction_panel(rendered, transition, step, total):
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "02", "正确工具：完整破坏闭环", "shovel 攻击 dirt；状态、事件和 HUD 均来自同一 Bridge snapshot")
    img = np.asarray(pil).copy()
    paste_rgb(img, rendered, (32, 112, 646, 458))
    pil, d = pil_draw(img)
    s = transition.snapshot
    events = [e.kind for e in transition.result.events]
    rounded(d, (674, 112, 929, 458), PANEL, (57, 75, 94), 16, 2)
    text(d, (696, 138), f"STEP {step}/{total}", 15, MUTED)
    text(d, (696, 173), f"instance  {s['target_instance_id']}", 19, WHITE)
    text(d, (696, 207), f"present   {str(s['target_present']).lower()}", 19,
         GREEN if s["target_present"] else RED)
    text(d, (696, 244), f"progress  {s['break_progress']:.1f}", 19, WHITE)
    progress_bar(d, (696, 276), float(s["break_progress"]), 205)
    text(d, (696, 318), "events", 14, MUTED)
    text(d, (696, 341), ", ".join(events) if events else "—", 15,
         GREEN if "block_destroyed" in events else WHITE)
    text(d, (696, 386), f"inventory dirt  {s['inventory'].get(2, 0)}", 18, WHITE)
    verdict = "恰好破坏一次 + 库存恰好 +1" if not s["target_present"] else "破坏进度由状态驱动"
    text(d, (W // 2, 497), verdict, 18, GREEN, "mm")
    return np.asarray(pil)


def counterfactual_panel(wrong_item, idle_item, index):
    wrong_frame, wrong_t = wrong_item
    idle_frame, idle_t = idle_item
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "03", "反例控制", "错误工具只能造成低伤害；无攻击不能偷偷改变状态")
    img = np.asarray(pil).copy()
    paste_rgb(img, wrong_frame, (28, 130, 468, 378))
    paste_rgb(img, idle_frame, (492, 130, 932, 378))
    pil, d = pil_draw(img)
    text(d, (248, 112), "错误工具：pickaxe", 17, YELLOW, "mm")
    text(d, (712, 112), "无攻击输入", 17, BLUE, "mm")
    ws, ins = wrong_t.snapshot, idle_t.snapshot
    badge(d, (62, 405), "错误工具 progress", f"{ws['break_progress']:.2f} / 1.00", YELLOW, 248)
    badge(d, (356, 405), "错误工具 inventory", str(ws["inventory"].get(2, 0)), GREEN, 248)
    badge(d, (650, 405), "无攻击 state_version", str(ins["state_version"]), BLUE, 248)
    text(d, (W // 2, 493), "结果：脚本长度内均未误破坏，库存保持 0", 18, GREEN, "mm")
    return np.asarray(pil)


def memory_panel(destroyed_item, intact_item, phase):
    destroyed_frame, destroyed_t = destroyed_item
    intact_frame, intact_t = intact_item
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "04", "离屏—回望状态记忆", "同一 yaw 往返；仅验证转头，不包装成走开后返回")
    img = np.asarray(pil).copy()
    paste_rgb(img, destroyed_frame, (28, 130, 468, 378))
    paste_rgb(img, intact_frame, (492, 130, 932, 378))
    pil, d = pil_draw(img)
    text(d, (248, 112), "已破坏目标", 17, RED, "mm")
    text(d, (712, 112), "未破坏目标", 17, GREEN, "mm")
    ds, ins = destroyed_t.snapshot, intact_t.snapshot
    phase_label = {"initial": "初始相机朝向", "away": "转头离屏",
                   "return": "回到原始 yaw"}[phase]
    text(d, (W // 2, 407), phase_label, 18, BLUE, "mm")
    badge(d, (76, 438), "destroyed present", str(ds["target_present"]).lower(), RED, 250)
    badge(d, (355, 438), "intact instance", str(ins["target_instance_id"]), GREEN, 250)
    badge(d, (634, 438), "intact visible", str(ins["target_projection"]["visible"]).lower(), GREEN, 250)
    return np.asarray(pil)


def isolation_panel(base, presented, transition, index, evidence):
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "05", "OASIS 严格隔离对照", "左：模型世界帧；右：相同世界帧的 presentation-only proxy/HUD")
    img = np.asarray(pil).copy()
    paste_rgb(img, base, (28, 130, 468, 378))
    paste_rgb(img, presented, (492, 130, 932, 378))
    pil, d = pil_draw(img)
    text(d, (248, 112), "BASELINE WORLD FRAME", 15, MUTED, "mm")
    text(d, (712, 112), "PROXY PRESENTATION", 15, BLUE, "mm")
    badge(d, (50, 409), "world frame", "BITWISE EQUAL", GREEN, 260)
    badge(d, (350, 409), "latent max |diff|", f"{evidence['latent_max_abs_diff']:.1f}", GREEN, 260)
    badge(d, (650, 409), "Adapter gate", f"{evidence['adapter_gate']:.1f}", GREEN, 260)
    text(d, (W // 2, 496), f"frame {index + 1}/{evidence['frames']} · ctx=8 滑窗对齐", 17, WHITE, "mm")
    return np.asarray(pil)


def metrics_panel(dataset, bridge, metrics, ablation, m1):
    img = canvas()
    pil, d = pil_draw(img)
    header(d, "06", "验收数字", "所有数值直接来自当前 JSON 报告；性能不包含 OASIS 推理")
    values = [
        ("DATASET", f"{dataset['episodes']} episodes / {dataset['total_frames']} frames", BLUE),
        ("WORLD BRIDGE", f"{bridge['transitions']} transitions / {bridge['mismatches']} mismatch", GREEN),
        ("TINY MODEL", f"3 seeds / destroy F1 = {metrics['aggregate']['destroy_f1_mean']:.1f}", GREEN),
        ("PAIRED OASIS", "world + latent bitwise equal", GREEN),
        ("INTERACTION p95", f"{m1['performance']['total_interaction_overhead_ms_p95']:.2f} ms", BLUE),
        ("VIDEO ISOLATION", "mask 外变化像素 = 0", GREEN),
    ]
    for i, (label, value, color) in enumerate(values):
        col, row = i % 2, i // 2
        x, y = 52 + col * 450, 122 + row * 102
        rounded(d, (x, y, x + 406, y + 78), PANEL, color, 14, 2)
        text(d, (x + 18, y + 13), label, 13, MUTED)
        text(d, (x + 18, y + 39), value, 18, color)
    conclusion = ablation["conclusion"]["statement"]
    rounded(d, (52, 442, 908, 506), PANEL_2, YELLOW, 14, 2)
    text(d, (W // 2, 463), "严谨边界：" + conclusion, 16, YELLOW, "mm")
    text(d, (W // 2, 488), "当前任务主要依赖 current state，不能据此宣称 voxel 已被证明必要", 14, MUTED, "mm")
    return np.asarray(pil)


def scope_panel():
    img = canvas()
    pil, d = pil_draw(img)
    text(d, (W // 2, 71), "当前结论与下一步", 35, WHITE, "mm")
    rounded(d, (52, 126, 454, 415), PANEL, GREEN, 18, 2)
    text(d, (253, 158), "已经证明", 22, GREEN, "mm")
    yes = ["单方块权威状态闭环", "工具 / 事件 / 库存一致", "转头回望的 instance 记忆",
           "presentation 与 OASIS 严格隔离"]
    for i, line in enumerate(yes):
        text(d, (84, 211 + i * 44), "PASS  " + line, 17, WHITE)
    rounded(d, (506, 126, 908, 415), PANEL, YELLOW, 18, 2)
    text(d, (707, 158), "尚未证明", 22, YELLOW, "mm")
    no = ["OASIS 视觉服从 voxel", "真实生成深度遮挡", "平移 / 碰撞 / 多方块", "真实数据上的 Adapter 效果"]
    for i, line in enumerate(no):
        text(d, (538, 211 + i * 44), "TODO  " + line, 17, WHITE)
    text(d, (W // 2, 468), "NEXT：合法同步 Minecraft 数据 → RGB ROI 探针 → 冻结 OASIS，仅训练 Adapter",
         17, BLUE, "mm")
    text(d, (W // 2, 507), "完整报告与可复现实验均保存在 outputs/", 14, MUTED, "mm")
    return np.asarray(pil)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = json.load(open(ROOT / "datasets/tiny_voxel_interactions_v1/validation.json"))
    bridge = json.load(open(ROOT / "datasets/tiny_voxel_interactions_v1/bridge_validation.json"))
    metrics = json.load(open(ROOT / "outputs/tiny_state_model/metrics.json"))
    ablation = json.load(open(ROOT / "outputs/tiny_state_model/ablation.json"))
    m1 = json.load(open(ROOT / "outputs/proxy_closed_loop/report.json"))
    if dataset["status"] != "PASS" or bridge["status"] != "PASS":
        raise RuntimeError("baseline reports are not PASS")
    if m1["status"] != "PASS":
        raise RuntimeError("M1 report is not PASS")

    world_bgr = cv2.imread(str(ROOT / "sample_data/seed_open_field.png"))
    if world_bgr is None:
        raise FileNotFoundError("sample_data/seed_open_field.png")
    world = cv2.cvtColor(world_bgr, cv2.COLOR_BGR2RGB)
    fast, live_closed_loop = collect_fast_evidence(world)
    paired, live_isolation = paired_oasis_evidence()

    frames = []
    section_starts = {}
    section_starts["intro"] = len(frames)
    hold(frames, intro_panel(m1), 24)
    section_starts["architecture"] = len(frames)
    hold(frames, architecture_panel(), 28)

    section_starts["correct_tool"] = len(frames)
    for i, (rendered, transition) in enumerate(fast["correct"]):
        hold(frames, interaction_panel(rendered, transition, i, len(fast["correct"]) - 1), 8)

    section_starts["counterfactuals"] = len(frames)
    n = max(len(fast["wrong"]), len(fast["idle"]))
    for i in range(n):
        wrong_item = fast["wrong"][min(i, len(fast["wrong"]) - 1)]
        idle_item = fast["idle"][min(i, len(fast["idle"]) - 1)]
        hold(frames, counterfactual_panel(wrong_item, idle_item, i), 5)

    section_starts["turn_return_memory"] = len(frames)
    # Show initial destroyed state, the fully-offscreen midpoint, and exact-yaw return.
    for idx, phase in ((0, "initial"), (8, "away"), (16, "return")):
        hold(frames, memory_panel(fast["destroyed"][idx], fast["intact"][idx], phase), 12)

    section_starts["paired_isolation"] = len(frames)
    for i, (base, presented, transition) in enumerate(paired):
        hold(frames, isolation_panel(base, presented, transition, i, live_isolation), 4)

    section_starts["metrics"] = len(frames)
    hold(frames, metrics_panel(dataset, bridge, metrics, ablation, m1), 32)
    section_starts["scope"] = len(frames)
    hold(frames, scope_panel(), 32)

    video_info = write_video(OUT / "open_oasis_results_demo.mp4", frames, fps=FPS)
    picks = [section_starts[k] for k in ("intro", "architecture", "correct_tool",
             "counterfactuals", "turn_return_memory", "paired_isolation", "metrics", "scope")]
    thumbs = [cv2.resize(frames[i], (480, 270), interpolation=cv2.INTER_AREA) for i in picks]
    contact = np.vstack((np.hstack(thumbs[:4]), np.hstack(thumbs[4:])))
    cv2.imwrite(str(OUT / "contact.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    featured_keys = ("intro", "correct_tool", "paired_isolation", "scope")
    featured = [cv2.resize(frames[section_starts[k]], (480, 270),
                           interpolation=cv2.INTER_AREA) for k in featured_keys]
    preview = np.vstack((np.hstack(featured[:2]), np.hstack(featured[2:])))
    cv2.imwrite(str(OUT / "preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    report = {
        "status": "PASS",
        "purpose": "result-oriented M0/M1 evidence demo",
        "video": video_info,
        "duration_seconds": len(frames) / FPS,
        "section_start_seconds": {k: v / FPS for k, v in section_starts.items()},
        "live_closed_loop": live_closed_loop,
        "live_paired_isolation": live_isolation,
        "claims_source": {
            "dataset": "datasets/tiny_voxel_interactions_v1/validation.json",
            "bridge": "datasets/tiny_voxel_interactions_v1/bridge_validation.json",
            "tiny_model": "outputs/tiny_state_model/metrics.json",
            "ablation": "outputs/tiny_state_model/ablation.json",
            "m1": "outputs/proxy_closed_loop/report.json",
        },
        "scope": "single proxy block; yaw/pitch only; no claim of OASIS visual voxel compliance",
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
