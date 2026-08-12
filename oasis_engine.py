"""Oasis 交互引擎:KV 缓存 + 滚动上下文 + 可调 DDIM 步数。

加速原理(数学上无损,见 --selftest 验证):
  DiT 的时间注意力是因果的,且 DDIM 去噪循环内上下文帧的 latent、
  timestep(恒为 stabilization_level-1=14)、动作条件都不变
  → 上下文帧在每一层的激活(以及时间注意力的 K/V)跨去噪步恒定。
  于是把生成一帧的计算从「每 DDIM 步都前向整个 T 帧序列」改成:
    prefill  上下文帧整体前向一次,缓存每层时间注意力的 K/V(旋转后)
    step     每个 DDIM 步只前向正在去噪的那 1 帧,时间注意力用缓存 K/V
    extend   帧定稿后单帧前向一次,把它的 K/V 追加进缓存
  rotary 位置编码用绝对 offset(已验证 offset 语义与整窗前向逐位一致,
  且注意力分数平移不变,滑窗后 offset 持续增长不越界——相对距离 ≤ 窗口)。

上下文滑窗两种模式:
  exact   窗口满后每帧重新 prefill(慢一点但与官方逐位一致)
  stream  StreamingLLM 式:直接丢最老的 K/V,不重算后续帧
          (近似:留存帧的 K/V 仍含被丢帧的影响;质量目测无异,速度恒定)

用法:
    from oasis_engine import OasisEngine, make_action
    eng = OasisEngine(context_frames=8, ddim_steps=6)
    eng.reset("sample_data/sample_image_0.png")
    frame = eng.step(make_action(forward=1, yaw=0.1))   # HxWx3 uint8

自检(缓存路径 vs 官方全序列前向的数值等价):
    .venv/bin/python oasis_engine.py --selftest
"""
import time
from time import perf_counter as _pc
from pathlib import Path

import torch
from einops import rearrange
from torch.nn import functional as F

from dit import DiT_models
from utils import ACTION_KEYS, sigmoid_beta_schedule, load_prompt
from vae import VAE_models
from bridge_state import BRIDGE_STATE_SCHEMA_VERSION
from bridge_state_v2 import STATE_SPINE_V2_DIM, STATE_SPINE_V2_SCHEMA_VERSION
from state_condition_adapter import GatedStateConditionAdapter
from temporal_action_coupler import LowRankTemporalActionCoupler
from spatial_state_adapter import (
    GatedSpatialStateAdapter,
    GeometryBoundedSceneConditionedVisualCoupler,
    MaskAwareTokenMixingInvariantSpatialStateAdapter,
    OBJECT_VISUAL_STATE_INDICES,
    RowwiseSceneCompletionVisualCoupler,
    TokenMixingInvariantSpatialStateAdapter,
    TokenAwareSpatialStateAdapter,
    load_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint,
    load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
    load_rowwise_scene_completion_visual_coupler_checkpoint,
    load_spatial_adapter_checkpoint,
    load_token_mixing_invariant_spatial_adapter_checkpoint,
    load_token_aware_invariant_spatial_adapter_checkpoint,
    load_token_aware_spatial_adapter_checkpoint,
)

ROOT = Path(__file__).resolve().parent
KEY_IDX = {k: i for i, k in enumerate(ACTION_KEYS)}


def _load_state_dict_reporting(model, path, label):
    """Suffix-aware, key-checked weight loading (审计 E19)。
    .safetensors → safetensors 加载器;.pt/.pth → torch.load(weights_only)。
    不再用 strict=False 静默吞掉 missing/unexpected,而是显式报告;
    仅当"零 key 匹配"(拿错文件/改名当转换)时硬失败。"""
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, weights_only=True, map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    n_model = len(model.state_dict())
    # rotary_emb.freqs 是 init 时按公式重算的非持久 buffer,不入 checkpoint 属正常,
    # 不计作"缺失学习权重"(实测 selftest 逐位一致印证其无害)。
    real_missing = [k for k in res.missing_keys if not k.endswith("rotary_emb.freqs")]
    n_unexpected = len(res.unexpected_keys)
    matched = n_model - len(res.missing_keys)
    if matched == 0:
        raise RuntimeError(
            f"[ckpt] {label}: 0/{n_model} keys matched from {path} — 文件或格式不对"
            "(把 .safetensors 改名成 .pt 不会转换格式)。")
    if real_missing or n_unexpected:
        print(f"[ckpt] {label}: 匹配 {matched}/{n_model};缺失学习权重={len(real_missing)} "
              f"unexpected={n_unexpected}(首个:{(real_missing or res.unexpected_keys)[:2]})")
    else:
        skipped = len(res.missing_keys)
        note = f"(跳过 {skipped} 个重算 rotary buffer)" if skipped else ""
        print(f"[ckpt] {label}: 全部学习权重匹配{note}。")
SCALING = 0.07843137255
STABILIZATION = 15  # 官方 stabilization_level;上下文帧 timestep 恒为 15-1=14
NOISE_ABS_MAX = 20
# 位姿里程计常数。
# ⚠️ CAM_DEG_PER_UNIT=20 是 7/4 拍脑袋的光流粗校准,实测高估约 4×:动作 yaw=0.3
# 名义 6°/帧,但光流量到画面实际只转 ~1.5°/帧且十几帧后衰减到近 0(静止吸引子)。
# 旧版据此在"名义 360°"处触发记忆,而画面实际只转了 ~38° → 起始画面被硬糊到没转回
# 来的世界上 = 用户看到的"半圈暴力切换"。现改为 yaw/pitch 由光流实测驱动
# (_update_pose_from_flow):画面转多少就积多少,记忆只在画面真回到原点才触发。
# 该常数仅保留给 make_action 幅度语义,不再用于位姿积分。
CAM_DEG_PER_UNIT = 20.0
WALK_M_PER_FRAME = 0.216
SPRINT_M_PER_FRAME = 0.281
DEFAULT_FOV_DEG = 70.0  # Minecraft 默认 FOV;光流像素位移→视觉角度的换算基准
# H15 intentionally trains the reference-conditioned Visual Coupler only at
# these two DDIM10 noise levels.  Keeping this fixed here prevents the runtime
# path from silently becoming a different sampler-time conditioning protocol.
H15_REFERENCE_VISUAL_COUPLER_TIMESTEPS = frozenset((299, 99))


def make_action(forward=0, back=0, left=0, right=0, jump=0, attack=0, use=0,
                sprint=0, sneak=0, pitch=0.0, yaw=0.0):
    """键盘状态 -> VPT 25 维动作向量。
    pitch 正=低头, yaw 正=右转(即 utils.ACTION_KEYS 的 cameraX/cameraY,
    轴语义 2026-07-04 光流实测校准,勿信字面名)。幅度建议 ≤0.35(真实数据 p90≈0.37)。
    """
    v = torch.zeros(len(ACTION_KEYS))
    for name, val in [("forward", forward), ("back", back), ("left", left),
                      ("right", right), ("jump", jump), ("attack", attack),
                      ("use", use), ("sprint", sprint), ("sneak", sneak)]:
        v[KEY_IDX[name]] = float(bool(val))
    v[KEY_IDX["cameraX"]] = float(max(-1, min(1, pitch)))
    v[KEY_IDX["cameraY"]] = float(max(-1, min(1, yaw)))
    return v


class _BlockCache:
    """一个 DiT block 的时间注意力 K/V 缓存,[B*H*W, heads, T, d],旋转后。"""
    __slots__ = ("k", "v")

    def __init__(self):
        self.k = None
        self.v = None

    def append(self, k, v):
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)

    def drop_oldest(self):
        self.k, self.v = self.k[:, :, 1:], self.v[:, :, 1:]

    def drop_second(self):
        """锚帧模式:保住 slot0(锚),丢第二老的"""
        self.k = torch.cat([self.k[:, :, :1], self.k[:, :, 2:]], dim=2)
        self.v = torch.cat([self.v[:, :, :1], self.v[:, :, 2:]], dim=2)

    @property
    def length(self):
        return 0 if self.k is None else self.k.shape[2]


class OasisEngine:
    def __init__(self, context_frames=8, ddim_steps=6, window_mode="exact",
                 action_scale=1.0, context_noise=False, sampler="ddim",
                 anchor=False, stab_t=None, device=None,
                 oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt"):
        assert window_mode in ("exact", "stream")
        assert sampler in ("ddim", "dpm2m")
        # anchor:把 reset 时的真实首帧永久钉在窗口 slot0(StreamingT2V APM 思想)。
        # ⚠️ 实测失败:60 帧直方图漂移 0.690 vs 基线 0.486——锚帧与新场景失去时间
        # 连续性,模型把两者平均成糊。保留仅供实验,勿默认开
        self.anchor = anchor
        self.sampler = sampler
        # latent_renorm:⚠️ 两种模式实测都失败(full 发绿水洗,std 40帧后糊化),
        # 默认关闭,保留仅供后续实验。漂移的真正最优解就是默认配置本身:
        # stream + 少步(dpm2m4)+ context_noise,60 帧直方图漂移 0.49,
        # 是全部 12 组对照(anchor/renorm/exact/ddim10/ctx16/24)里最低的
        self.renorm_alpha = 0.0
        self.renorm_mode = "std"
        # 实验钩子(eval_rollout.py 用):
        # eps_scale:Epsilon Scaling(arXiv:2308.15321)——扩散模型的 ε 预测幅度
        # 系统性偏大是过曝/过锐化的直接来源,推理时 ε 除以 λ(1.005-1.02)回拉
        self.eps_scale = 1.0
        # lowpass_alpha:定稿 latent 的空间低通(α·blur + (1-α)·原),打断锐化反馈
        self.lowpass_alpha = 0.0
        # reproject_every:每 N 帧把 latent 走一遍 VAE decode→encode 往返,
        # 把漂出 VAE 流形的 latent 拉回图像流形(N=0 关闭)
        self.reproject_every = 0
        # color_anchor:回投时在像素域把通道均值/方差向 reset 参考帧软回拉
        # (α 混合)。治色调/主题慢漂移(紫色黄昏化);像素域色彩校正是良定义
        # 操作,不同于已失败的 latent 域 AdaIN。0=关闭
        self.color_anchor = 0.0
        self._ref_pix_stats = None  # (mean[3], std[3]) of reset frame
        self._ref_mean = None
        self._ref_std = None
        self.context_frames = context_frames  # 含正在生成的帧之前的最大上下文帧数
        self.ddim_steps = ddim_steps
        self.window_mode = window_mode
        # 动作嵌入线性放大 c = t_emb + s·a_emb(s>1 增强动作服从;
        # GameNGen 报告动作 CFG 无收益,故用单前向放大而非双前向)
        self.action_scale = action_scale
        # 官方 dynamic noising:上下文帧以 t=stab_t 的真实噪声参与(训练时上下文
        # 就带噪,推理喂全干净反而是分布外)。打破静止吸引子 + 抗误差累积。
        # stab_t 默认官方 14;调大(50-100)显著提升长程稳定性(200帧实验),
        # 代价是 still_flicker 升高(2.7→6.9)
        self.context_noise = context_noise
        self.stab_t = STABILIZATION - 1 if stab_t is None else stab_t
        self.nan_events = 0
        # WorldMem-lite:位姿索引的 latent replay。动作已知→积分出相机位姿→
        # 重访(位置近+朝向差小)时把历史干净 latent 的 K/V 注入注意力,
        # 给漂移的世界一个"这地方原来长这样"的锚。默认关闭。
        # 只在近重访注入是关键:避开 naive 锚帧翻车根因(轴向注意力对错位视角
        # 的锚帧会平均成糊);RoPE 位置重映射到 pos_new-1(相对距离=1,在分布内)
        self.memory = False
        self.mem_pos_thresh = 2.0     # 米,位置重合判定
        self.mem_yaw_thresh = 12.0    # 度,朝向差判定(窄窗:只在真正对齐起点时注入)
        self.mem_max = 400            # 记忆库上限帧
        self.mem_min_gap = 12         # 与当前帧至少隔这么多帧才算"重访"(排除刚路过的)
        self.mem_events = 0           # 累计触发注入的帧数
        self._mem_streak = 0          # 连续命中帧数(渐入用)
        # 渐入曲线拉长且封顶 mem_max_gain:满强度记忆会完全支配画面→冻结成历史帧、
        # 不再跟随转身,反而制造"转动→冻结"突刺。封顶让当前生成流始终主导运动,
        # 记忆只做软锚(实测 1.0 冻结、0.4-0.5 既锚又不冻)
        self.mem_max_gain = 1.0
        self._mem_ramp = [1.0]        # gain 纯由 yaw 软加权决定(时间 ramp 关);
                                      # 窄触发窗(mem_yaw_thresh=12)+高gain 优于宽窗低gain
        self.mem_lock = 8             # 检索锁定帧数(命中后锁同一记忆帧,防目标跳变)
        self.mem_inner_frac = 0.15    # 软 gain 内圈比例(dyaw<inner×thresh 时满强度)
        self._mem_lock_idx = None     # 当前锁定的记忆帧索引
        self._mem_lock_kv = None      # 锁定帧的 K/V 缓存(命中期复用,省一次前向+固定噪声)
        self.reproject_smooth = False # 每帧均摊 reproject(消周期抖动)
        self.reproject_beta = 0.5     # smooth 模式下 N 帧内的累计回拉强度(每帧 β 按周期换算)
        # reproject 越界诊断(审计建议):记录 color_anchor 后 clamp 前的像素范围
        self._reproj_img_min = 0.0
        self._reproj_img_max = 0.0
        self._reproj_clip_frac = 0.0
        # 模块级 profiling(审计 §10.1-2):profile=True 时 step() 分段计时。
        # MPS 是异步的,分段前必须 synchronize 才能量准 → 有开销,故默认关。
        self.profile = False
        self._timings = None
        # 周期性确定性 recache(审计 §3.3):>0 时每 N 帧对当前窗口重 prefill,
        # 清 stream 滑窗积累的隐藏递归污染。0=关闭(默认,保持原 stream 行为)。
        self.recache_every = 0
        self._recache_events = 0
        self._ctx_noise = None       # [1,T,16,18,32] 每帧固定的 context noise,与 latents 对齐
        self._mem_lat = None          # [N,16,18,32] 历史干净 latent
        self._mem_pose = None         # [N,3] (x, z, yaw_deg)
        self._mem_spatial_state = None  # [N,D] authoritative object state
        self._mem_spatial_mask = None   # [N,9,16] historical object ROI
        self._cam = None              # 当前相机 (x, z, yaw_deg, pitch_deg)
        # 光流驱动位姿:yaw/pitch 由画面实测转动积分,而非动作×常数(见文件头注释)。
        # flow_pose=False 时退回旧的常数航位推算(对照用)。
        self.flow_pose = True
        self.fov_deg = DEFAULT_FOV_DEG
        self._prev_gray = None        # 上一帧灰度图(光流测转动用)
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        # 拆分随机数流(审计 E06/E10):sample=新帧初始噪声,context=上下文加噪,
        # memory=记忆帧 stabilization 噪声。三者独立 → 开关某功能不再扰动其它随机量,
        # memory ON/OFF 因此是严格同噪声配对实验。种子在 reset() 里按 base_seed 派生。
        self.base_seed = 0
        self._g_sample = torch.Generator(device=self.device)
        self._g_context = torch.Generator(device=self.device)
        self._g_memory = torch.Generator(device=self.device)

        print(f"[engine] loading DiT-S/2 + VAE ({self.device}, fp32, "
              f"ctx={context_frames}, ddim={ddim_steps}, window={window_mode})…")
        self.model = DiT_models["DiT-S/2"]()
        _load_state_dict_reporting(self.model, ROOT / oasis_ckpt, "DiT")
        self.model = self.model.to(self.device).eval()
        self.vae = VAE_models["vit-l-20-shallow-encoder"]()
        _load_state_dict_reporting(self.vae, ROOT / vae_ckpt, "VAE")
        self.vae = self.vae.to(self.device).eval()

        betas = sigmoid_beta_schedule(1000).float().to(self.device)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.noise_range = torch.linspace(-1, 999, ddim_steps + 1)

        # 状态
        self.latents = None        # [1, T, 16, 18, 32] 当前窗口内的干净 latent
        self.actions = None        # [1, T, 25] 与 latents 对齐(a_t 作用于 z_t)
        self.pos_base = 0          # 窗口首帧的绝对 rotary 位置
        self.caches = [_BlockCache() for _ in self.model.blocks]
        self.frames_generated = 0
        # Optional structured-state adapter. It is installed explicitly and its
        # gate initializes to exactly zero, preserving the pretrained model.
        self.state_adapter = None
        self.temporal_action_coupler = None
        self.state_dim = 0
        self.state_conditions = None   # [1,T,state_dim], aligned with latents/actions
        self._next_state_condition = None
        # The Visual Coupler (historical spatial-state adapter API) is separate
        # from the earlier global condition adapter.  Its State Spine residual
        # is injected into 9x16 patch tokens.
        self.spatial_state_adapter = None
        self.spatial_state_dim = 0
        self.spatial_state_schema_version = None
        self.spatial_state_conditions = None  # [1,T,D]
        self.spatial_masks = None             # [1,T,9,16]
        self._next_spatial_state_condition = None
        self._next_spatial_mask = None
        # H15 is deliberately separate from the historical spatial queue.
        # It is an ephemeral current-DDIM-frame bundle and is never appended
        # to autoregressive state/mask history.
        self._next_reference_visual_coupler_condition = None
        # Optional fixed-scene de-occlusion reference used by the Visual
        # Coupler during DDIM sampling.  It is a latent-space constraint, not
        # an RGB overlay, and is consumed once by the next generated frame.
        # The default/zero-mask path is skipped exactly.
        self._next_latent_reference = None
        self._next_latent_reference_mask = None
        self._next_latent_reference_strength = 0.0
        self._next_latent_reference_scope = None
        self._next_latent_reference_corrector = None
        # A separate, noise-level-matched local map condition.  Unlike the
        # historical clean-x0 reference above, this is inserted into x_t
        # *before* the frozen OASIS forward pass.  It is intentionally queued
        # per output frame, read-only, and never written from generated frames.
        self._next_noisy_map_reference = None
        self._next_noisy_map_mask = None
        self._next_noisy_map_epsilon = None
        self._next_noisy_map_strength = 0.0
        # H13: opt-in paired DDIM diagnostic.  It is deliberately a separate
        # flag from the map itself: ordinary noisy-map callers keep their
        # historical one-stream behavior exactly.
        self._next_noisy_map_outside_lock = False

    # ------------------------------------------------------------ public API
    @torch.no_grad()
    def reset(self, prompt_path="sample_data/sample_image_0.png"):
        x = load_prompt(str(ROOT / prompt_path)).to(self.device)  # [1,1,3,360,640]
        B, T = x.shape[:2]
        x = rearrange(x, "b t c h w -> (b t) c h w")
        lat = self.vae.encode(x * 2 - 1).mean * SCALING
        lat = rearrange(lat, "(b t) (h w) c -> b t c h w", t=T, h=18, w=32)
        self.latents = lat
        self.actions = torch.zeros(1, T, len(ACTION_KEYS), device=self.device)
        self.state_conditions = (
            torch.zeros(1, T, self.state_dim, device=self.device)
            if (self.state_adapter is not None
                or self.temporal_action_coupler is not None)
            else None)
        self._next_state_condition = None
        self.spatial_state_conditions = (
            torch.zeros(1, T, self.spatial_state_dim, device=self.device)
            if self.spatial_state_adapter is not None else None)
        self.spatial_masks = (
            torch.zeros(1, T, 9, 16, device=self.device)
            if self.spatial_state_adapter is not None else None)
        self._next_spatial_state_condition = None
        self._next_spatial_mask = None
        self._next_reference_visual_coupler_condition = None
        self._next_latent_reference = None
        self._next_latent_reference_mask = None
        self._next_latent_reference_strength = 0.0
        self._next_latent_reference_scope = None
        self._next_latent_reference_corrector = None
        self._next_noisy_map_reference = None
        self._next_noisy_map_mask = None
        self._next_noisy_map_epsilon = None
        self._next_noisy_map_strength = 0.0
        self._next_noisy_map_outside_lock = False
        self.pos_base = 0
        self.frames_generated = 0
        # 每次 reset 从 base_seed 确定性派生三条独立流(偏移量任意但固定)
        self._g_sample.manual_seed(self.base_seed)
        self._g_context.manual_seed(self.base_seed + 10007)
        self._g_memory.manual_seed(self.base_seed + 20011)
        self._recache_events = 0
        # 初始 prompt 帧的固定 context noise(与 latents 对齐;后续每帧在 step 里追加)
        self._ctx_noise = (torch.randn(lat.shape, generator=self._g_context, device=self.device)
                           if self.context_noise else None)
        # 参考统计:reset 真实帧的通道均值/方差([1,1,C,1,1])
        self._ref_mean = lat.mean(dim=(0, 1, 3, 4), keepdim=True)
        self._ref_std = lat.std(dim=(0, 1, 3, 4), keepdim=True)
        # 像素域参考统计(color_anchor 用):reset 帧 decode 后的通道均值/方差
        with torch.no_grad():
            img0 = self.vae.decode(rearrange(lat, "b t c h w -> (b t) (h w) c") / SCALING)
        self._ref_pix_stats = (img0.mean(dim=(0, 2, 3), keepdim=True),
                               img0.std(dim=(0, 2, 3), keepdim=True))
        # 记忆库:reset 帧作为第 0 条(相机原点)
        self._cam = [0.0, 0.0, 0.0, 0.0]  # x, z, yaw_deg, pitch_deg
        self._mem_lat = lat[0, -1:].clone()  # [1,16,18,32]
        # 每条记忆帧固定一份 stabilization 噪声(审计 E06):写入时抽一次并存下,
        # 检索时复用 → 同一历史帧的 K/V 不再每次抖动。形状与 latent 对齐。
        self._mem_noise = torch.randn(lat[0, -1:].shape, generator=self._g_memory,
                                      device=self.device)
        self._mem_pose = torch.tensor([[0.0, 0.0, 0.0]], device=self.device)
        self._mem_spatial_state = (
            torch.zeros(1, self.spatial_state_dim, device=self.device,
                        dtype=self.latents.dtype)
            if self.spatial_state_adapter is not None else None)
        self._mem_spatial_mask = (
            torch.zeros(1, 9, 16, device=self.device, dtype=self.latents.dtype)
            if self.spatial_state_adapter is not None else None)
        self.mem_events = 0
        self._mem_streak = 0
        self._mem_lock_idx = None
        self._mem_lock_kv = None
        self._prev_gray = None
        self._prefill()
        frame0 = self._decode(self.latents[:, -1:])
        if self.flow_pose:
            import cv2
            self._prev_gray = cv2.cvtColor(frame0, cv2.COLOR_RGB2GRAY)
        return frame0

    def install_state_adapter(self, state_dim=64, bottleneck=128):
        """Install a zero-gated per-frame state adapter without altering DiT weights."""
        if state_dim < 1 or bottleneck < 1:
            raise ValueError("state_dim and bottleneck must be positive")
        hidden = self.model.x_embedder.proj.out_channels
        self.state_adapter = GatedStateConditionAdapter(
            state_dim, hidden, bottleneck).to(self.device).eval()
        self.state_dim = int(state_dim)
        if self.latents is not None:
            self.state_conditions = torch.zeros(
                self.latents.shape[0], self.latents.shape[1], self.state_dim,
                device=self.device, dtype=self.latents.dtype)
            # gate=0 is exactly neutral, so installing must not rebuild or perturb
            # existing caches. Use set_state_adapter_gate() before activation.
        return self.state_adapter

    def install_temporal_action_coupler(self, state_dim=29, rank=8):
        """Install a zero-gated low-rank residual on temporal AdaLN only."""
        if self.state_adapter is not None:
            raise RuntimeError(
                "global state adapter and temporal action coupler cannot "
                "share one state stream")
        hidden = self.model.x_embedder.proj.out_channels
        self.temporal_action_coupler = LowRankTemporalActionCoupler(
            state_dim=state_dim,
            hidden_size=hidden,
            num_layers=len(self.model.blocks),
            rank=rank,
        ).to(self.device).eval()
        self.state_dim = int(state_dim)
        if self.latents is not None:
            self.state_conditions = torch.zeros(
                self.latents.shape[0], self.latents.shape[1],
                self.state_dim, device=self.device,
                dtype=self.latents.dtype)
        return self.temporal_action_coupler

    @torch.no_grad()
    def set_temporal_action_coupler_gate(self, value, recache=True):
        if self.temporal_action_coupler is None:
            raise RuntimeError(
                "install_temporal_action_coupler() must be called first")
        value = float(value)
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError("temporal action coupler gate must be finite")
        self.temporal_action_coupler.gate.fill_(value)
        if recache and self.latents is not None:
            self._prefill()

    @torch.no_grad()
    def set_state_adapter_gate(self, value, recache=True):
        """Set adapter strength; recache history because downstream K/V depend on it."""
        if self.state_adapter is None:
            raise RuntimeError("install_state_adapter() must be called first")
        value = float(value)
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError("adapter gate must be finite")
        self.state_adapter.gate.fill_(value)
        if recache and self.latents is not None:
            self._prefill()

    def set_next_state_condition(self, state):
        """Queue state_(t+1) for the next generated/replayed frame."""
        if (self.state_adapter is None
                and self.temporal_action_coupler is None):
            raise RuntimeError(
                "install a state-conditioning module first")
        state = torch.as_tensor(state, device=self.device, dtype=self.latents.dtype)
        if state.ndim == 1:
            state = state[None, None]
        elif state.ndim == 2:
            state = state[:, None]
        expected = (1, 1, self.state_dim)
        if tuple(state.shape) != expected or not torch.isfinite(state).all():
            raise ValueError(f"expected finite state {expected}, got {tuple(state.shape)}")
        self._next_state_condition = state.clone()

    def _consume_next_state_condition(self):
        if (self.state_adapter is None
                and self.temporal_action_coupler is None):
            return None
        state = self._next_state_condition
        self._next_state_condition = None
        if state is None:
            state = torch.zeros(1, 1, self.state_dim, device=self.device,
                                dtype=self.latents.dtype)
        return state

    def install_spatial_state_adapter(self, checkpoint_path=None, state_dim=64,
                                      bottleneck=128, *, architecture="v1",
                                      token_bottleneck=64,
                                      mixer_kernel_size=3,
                                      pose_dim=6,
                                      state_feature_indices=None,
                                      state_schema_version=BRIDGE_STATE_SCHEMA_VERSION):
        """Install the patch-local Visual Coupler, optionally from a checkpoint.

        Existing history receives an all-zero spatial mask, so installation is
        neutral even when the loaded checkpoint has a non-zero trained gate.
        """
        if (state_dim < 1 or bottleneck < 1 or token_bottleneck < 1
                or mixer_kernel_size not in {3, 5}):
            raise ValueError("state_dim and bottleneck must be positive")
        if int(state_schema_version) < 1:
            raise ValueError("state_schema_version must be positive")
        hidden = self.model.x_embedder.proj.out_channels
        requested_state_feature_indices = (
            None if state_feature_indices is None
            else tuple(int(index) for index in state_feature_indices))
        payload = None
        if checkpoint_path is not None:
            path = Path(checkpoint_path)
            if not path.is_absolute():
                path = ROOT / path
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict) or "format" not in payload:
                raise ValueError("invalid spatial Adapter checkpoint")
            if payload["format"] == "oasis_token_aware_spatial_state_adapter_v2":
                architecture = "token_aware_v2"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
            elif payload["format"] == (
                    "oasis_token_aware_invariant_spatial_state_adapter_v3"):
                architecture = "token_aware_invariant_v3"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
            elif payload["format"] == (
                    "oasis_token_mixing_invariant_spatial_state_adapter_v4"):
                architecture = "token_mixing_invariant_v4"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
            elif payload["format"] == (
                    "oasis_mask_aware_token_mixing_invariant_spatial_state_adapter_v5"):
                architecture = "mask_aware_token_mixing_invariant_v5"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
            elif payload["format"] == (
                    "oasis_rowwise_scene_completion_visual_coupler_v6"):
                architecture = "rowwise_scene_completion_v6"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
            elif payload["format"] == (
                    "oasis_geometry_bounded_scene_conditioned_visual_coupler_v7"):
                architecture = "geometry_bounded_scene_conditioned_v7"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["state_bottleneck"])
                token_bottleneck = int(payload["token_bottleneck"])
                pose_dim = int(payload["pose_dim"])
            elif payload["format"] == "oasis_spatial_state_adapter_v1":
                architecture = "v1"
                state_dim = int(payload["state_dim"])
                bottleneck = int(payload["bottleneck"])
            else:
                raise ValueError(
                    f"unknown spatial Adapter checkpoint format: {payload['format']}")
        if architecture == "v1":
            adapter = GatedSpatialStateAdapter(
                state_dim, hidden, bottleneck=bottleneck)
            if checkpoint_path is not None:
                load_spatial_adapter_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "token_aware_v2":
            adapter = TokenAwareSpatialStateAdapter(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck)
            if checkpoint_path is not None:
                load_token_aware_spatial_adapter_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "token_aware_invariant_v3":
            feature_indices = (
                tuple(payload["state_feature_indices"])
                if payload is not None else (
                    requested_state_feature_indices
                    if requested_state_feature_indices is not None
                    else OBJECT_VISUAL_STATE_INDICES))
            adapter = TokenAwareSpatialStateAdapter(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck,
                state_feature_indices=feature_indices)
            if checkpoint_path is not None:
                load_token_aware_invariant_spatial_adapter_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "token_mixing_invariant_v4":
            feature_indices = (
                tuple(payload["state_feature_indices"])
                if payload is not None else (
                    requested_state_feature_indices
                    if requested_state_feature_indices is not None
                    else OBJECT_VISUAL_STATE_INDICES))
            mixer_kernel_size = (
                int(payload["mixer_kernel_size"])
                if payload is not None else mixer_kernel_size)
            adapter = TokenMixingInvariantSpatialStateAdapter(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck,
                state_feature_indices=feature_indices,
                mixer_kernel_size=mixer_kernel_size)
            if checkpoint_path is not None:
                load_token_mixing_invariant_spatial_adapter_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "mask_aware_token_mixing_invariant_v5":
            feature_indices = (
                tuple(payload["state_feature_indices"])
                if payload is not None else (
                    requested_state_feature_indices
                    if requested_state_feature_indices is not None
                    else OBJECT_VISUAL_STATE_INDICES))
            mixer_kernel_size = (
                int(payload["mixer_kernel_size"])
                if payload is not None else mixer_kernel_size)
            context_kernel_size = (
                int(payload["context_kernel_size"])
                if payload is not None else 5)
            adapter = MaskAwareTokenMixingInvariantSpatialStateAdapter(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck,
                state_feature_indices=feature_indices,
                mixer_kernel_size=mixer_kernel_size,
                context_kernel_size=context_kernel_size)
            if checkpoint_path is not None:
                load_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "rowwise_scene_completion_v6":
            feature_indices = (
                tuple(payload["state_feature_indices"])
                if payload is not None else (
                    requested_state_feature_indices
                    if requested_state_feature_indices is not None
                    else OBJECT_VISUAL_STATE_INDICES))
            mixer_kernel_size = (
                int(payload["mixer_kernel_size"])
                if payload is not None else mixer_kernel_size)
            context_kernel_size = (
                int(payload["context_kernel_size"])
                if payload is not None else 5)
            row_context_width = (
                int(payload["row_context_width"])
                if payload is not None else 5)
            adapter = RowwiseSceneCompletionVisualCoupler(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck,
                state_feature_indices=feature_indices,
                mixer_kernel_size=mixer_kernel_size,
                context_kernel_size=context_kernel_size,
                row_context_width=row_context_width)
            if checkpoint_path is not None:
                load_rowwise_scene_completion_visual_coupler_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        elif architecture == "geometry_bounded_scene_conditioned_v7":
            feature_indices = (
                tuple(payload["state_feature_indices"])
                if payload is not None else (
                    requested_state_feature_indices
                    if requested_state_feature_indices is not None
                    else OBJECT_VISUAL_STATE_INDICES))
            context_kernel_size = (
                int(payload["context_kernel_size"])
                if payload is not None else 5)
            adapter = GeometryBoundedSceneConditionedVisualCoupler(
                state_dim, hidden, state_bottleneck=bottleneck,
                token_bottleneck=token_bottleneck,
                pose_dim=pose_dim,
                state_feature_indices=feature_indices,
                context_kernel_size=context_kernel_size)
            if checkpoint_path is not None:
                load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
                    path, adapter, expected_schema_version=state_schema_version)
        else:
            raise ValueError(f"unknown spatial Adapter architecture: {architecture}")
        self.spatial_state_adapter = adapter.to(self.device).eval()
        self.spatial_state_dim = int(state_dim)
        self.spatial_state_schema_version = int(state_schema_version)
        if self.latents is not None:
            B, T = self.latents.shape[:2]
            self.spatial_state_conditions = torch.zeros(
                B, T, self.spatial_state_dim, device=self.device,
                dtype=self.latents.dtype)
            self.spatial_masks = torch.zeros(
                B, T, 9, 16, device=self.device, dtype=self.latents.dtype)
        return self.spatial_state_adapter

    @torch.no_grad()
    def set_spatial_state_adapter_gate(self, value, recache=True):
        if self.spatial_state_adapter is None:
            raise RuntimeError("install_spatial_state_adapter() must be called first")
        value = float(value)
        if not torch.isfinite(torch.tensor(value)):
            raise ValueError("spatial adapter gate must be finite")
        self.spatial_state_adapter.gate.fill_(value)
        if recache and self.latents is not None:
            self._prefill()

    def set_next_spatial_state_condition(self, state, patch_mask):
        """Queue authoritative state and a [9,16] target mask for the next frame."""
        if self._next_reference_visual_coupler_condition is not None:
            raise RuntimeError(
                "legacy spatial state and H15 reference Visual Coupler "
                "conditions cannot be queued for the same frame")
        if self.spatial_state_adapter is None:
            raise RuntimeError("install_spatial_state_adapter() must be called first")
        if self.latents is None:
            raise RuntimeError("reset() must be called before queuing spatial state")
        state = torch.as_tensor(state, device=self.device, dtype=self.latents.dtype)
        if state.ndim == 1:
            state = state[None, None]
        elif state.ndim == 2:
            state = state[:, None]
        expected_state = (1, 1, self.spatial_state_dim)
        if tuple(state.shape) != expected_state or not torch.isfinite(state).all():
            raise ValueError(
                f"expected finite spatial state {expected_state}, got {tuple(state.shape)}")
        mask = torch.as_tensor(
            patch_mask, device=self.device, dtype=self.latents.dtype)
        if mask.ndim == 2:
            mask = mask[None, None]
        elif mask.ndim == 3:
            mask = mask[:, None]
        expected_mask = (1, 1, 9, 16)
        if tuple(mask.shape) != expected_mask or not torch.isfinite(mask).all():
            raise ValueError(
                f"expected finite patch mask {expected_mask}, got {tuple(mask.shape)}")
        if torch.any(mask < 0) or torch.any(mask > 1):
            raise ValueError("spatial patch mask values must be in [0,1]")
        self._next_spatial_state_condition = state.clone()
        self._next_spatial_mask = mask.clone()

    def _consume_next_spatial_state_condition(self):
        if self.spatial_state_adapter is None:
            return None, None
        state = self._next_spatial_state_condition
        mask = self._next_spatial_mask
        self._next_spatial_state_condition = None
        self._next_spatial_mask = None
        if state is None:
            state = torch.zeros(
                1, 1, self.spatial_state_dim, device=self.device,
                dtype=self.latents.dtype)
        if mask is None:
            mask = torch.zeros(
                1, 1, 9, 16, device=self.device, dtype=self.latents.dtype)
        return state, mask

    def _require_h15_reference_visual_coupler(self):
        """Fail closed unless the installed module is the H15 v7 contract."""
        adapter = self.spatial_state_adapter
        if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
            raise RuntimeError(
                "H15 reference Visual Coupler conditioning requires the "
                "geometry_bounded_scene_conditioned_v7 adapter")
        if (self.spatial_state_dim != STATE_SPINE_V2_DIM
                or adapter.state_dim != STATE_SPINE_V2_DIM
                or self.spatial_state_schema_version
                != STATE_SPINE_V2_SCHEMA_VERSION):
            raise RuntimeError(
                "H15 reference Visual Coupler conditioning requires the "
                "72-D State Spine V2 schema")
        if adapter.pose_dim != 6:
            raise RuntimeError(
                "H15 reference Visual Coupler conditioning requires pose_dim=6")
        return adapter

    def set_next_reference_visual_coupler_condition(
            self, state72, target_patch_mask, reference_latent, pose6,
            support_patch_mask):
        """Queue one H15 v7 condition bundle for the next generated frame.

        The bundle is intentionally *not* a historical spatial condition.  It
        is read only by the current DDIM frame at the fixed H15 timesteps and
        the generated frame subsequently receives all-zero spatial history.
        This prevents reference RGB/latent, pose, and target state from being
        smuggled into later autoregressive context frames.
        """
        if self.latents is None:
            raise RuntimeError(
                "reset() must be called before queuing an H15 Visual Coupler condition")
        if (self._next_spatial_state_condition is not None
                or self._next_spatial_mask is not None):
            raise RuntimeError(
                "legacy spatial state and H15 reference Visual Coupler "
                "conditions cannot be queued for the same frame")
        self._require_h15_reference_visual_coupler()

        state = torch.as_tensor(
            state72, device=self.device, dtype=self.latents.dtype)
        if state.ndim == 1:
            state = state[None, None]
        elif state.ndim == 2:
            state = state[:, None]
        expected_state = (1, 1, STATE_SPINE_V2_DIM)
        if tuple(state.shape) != expected_state or not torch.isfinite(state).all():
            raise ValueError(
                f"expected finite H15 State Spine V2 state {expected_state}, "
                f"got {tuple(state.shape)}")
        if not bool(torch.all(
                state[..., 0] == float(STATE_SPINE_V2_SCHEMA_VERSION)).item()):
            raise ValueError(
                "H15 State Spine V2 state schema field must equal "
                f"{STATE_SPINE_V2_SCHEMA_VERSION}")

        target = torch.as_tensor(
            target_patch_mask, device=self.device, dtype=self.latents.dtype)
        support = torch.as_tensor(
            support_patch_mask, device=self.device, dtype=self.latents.dtype)
        if target.ndim == 2:
            target = target[None, None]
        elif target.ndim == 3:
            target = target[:, None]
        if support.ndim == 2:
            support = support[None, None]
        elif support.ndim == 3:
            support = support[:, None]
        expected_patch_mask = (1, 1, 9, 16)
        for name, value in (("target patch mask", target),
                            ("support patch mask", support)):
            if (tuple(value.shape) != expected_patch_mask
                    or not torch.isfinite(value).all()):
                raise ValueError(
                    f"expected finite H15 {name} {expected_patch_mask}, "
                    f"got {tuple(value.shape)}")
            if torch.any(value < 0) or torch.any(value > 1):
                raise ValueError(f"H15 {name} values must be in [0,1]")
        if torch.any(target > support + 1.0e-6):
            raise ValueError(
                "H15 support patch mask must contain target patch mask")

        reference = torch.as_tensor(
            reference_latent, device=self.device, dtype=self.latents.dtype)
        if reference.ndim == 3:
            reference = reference[None, None]
        elif reference.ndim == 4:
            reference = reference[:, None]
        expected_reference = (1, 1, *self.latents.shape[-3:])
        if (tuple(reference.shape) != expected_reference
                or not torch.isfinite(reference).all()):
            raise ValueError(
                "expected finite H15 reference latent "
                f"{expected_reference}, got {tuple(reference.shape)}")

        pose = torch.as_tensor(
            pose6, device=self.device, dtype=self.latents.dtype)
        if pose.ndim == 1:
            pose = pose[None, None]
        elif pose.ndim == 2:
            pose = pose[:, None]
        expected_pose = (1, 1, 6)
        if tuple(pose.shape) != expected_pose or not torch.isfinite(pose).all():
            raise ValueError(
                f"expected finite H15 pose {expected_pose}, got {tuple(pose.shape)}")

        self._next_reference_visual_coupler_condition = (
            state.clone(), target.clone(), reference.clone(), pose.clone(),
            support.clone())

    def _consume_next_reference_visual_coupler_condition(self):
        condition = self._next_reference_visual_coupler_condition
        self._next_reference_visual_coupler_condition = None
        return condition

    @staticmethod
    def _upsample_reference_visual_coupler_support(
            support_patch_mask, latent_like):
        """Nearest-upsample H15's [9,16] token support to latent resolution.

        The result is boolean because H13's outside lock is an exact branch
        selector, not a blend.  H15's one-token support ring therefore remains
        eligible for the candidate branch instead of being overwritten by the
        paired frozen baseline after a DDIM transition.
        """
        if support_patch_mask.ndim != 4:
            raise ValueError(
                "H15 support patch mask must be [B,T,9,16] for upsampling")
        if latent_like.ndim != 5:
            raise ValueError("H15 latent tensor must be [B,T,C,H,W]")
        batch, time, patch_h, patch_w = support_patch_mask.shape
        if (patch_h, patch_w) != (9, 16):
            raise ValueError("H15 support patch grid must be [9,16]")
        if tuple(latent_like.shape[:2]) != (batch, time):
            raise ValueError("H15 support and latent batch/time dimensions must match")
        latent_h, latent_w = latent_like.shape[-2:]
        if (latent_h, latent_w) != (18, 32):
            raise ValueError("H15 support upsampling requires OASIS [18,32] latents")
        support = F.interpolate(
            support_patch_mask.reshape(batch * time, 1, patch_h, patch_w),
            size=(latent_h, latent_w), mode="nearest")
        return (support.reshape(batch, time, 1, latent_h, latent_w) > 0)

    def set_next_latent_reference(self, reference, latent_mask, strength=1.0,
                                  adaptive_scope=None, clean_corrector=None):
        """Queue one clean background latent for masked DDIM data consistency.

        This fixed-scene pilot follows the same principle as diffusion
        inpainting: OASIS still predicts every denoising step, while the clean
        estimate inside the authoritative tombstone mask is softly projected
        toward an OASIS-generated background reference.  No RGB pixels are
        composited and nothing is persisted unless the caller queues it again.
        """
        if self.latents is None:
            raise RuntimeError("reset() must be called before queuing a latent reference")
        reference = torch.as_tensor(
            reference, device=self.device, dtype=self.latents.dtype)
        if reference.ndim == 3:
            reference = reference[None, None]
        elif reference.ndim == 4:
            reference = reference[:, None]
        expected_reference = (1, 1, *self.latents.shape[-3:])
        if (tuple(reference.shape) != expected_reference
                or not torch.isfinite(reference).all()):
            raise ValueError(
                "expected finite latent reference "
                f"{expected_reference}, got {tuple(reference.shape)}")
        latent_mask = torch.as_tensor(
            latent_mask, device=self.device, dtype=self.latents.dtype)
        if latent_mask.ndim == 2:
            latent_mask = latent_mask[None, None, None]
        elif latent_mask.ndim == 3:
            latent_mask = latent_mask[None, None]
        elif latent_mask.ndim == 4:
            latent_mask = latent_mask[:, None]
        expected_mask = (1, 1, 1, *self.latents.shape[-2:])
        strength = float(strength)
        if (tuple(latent_mask.shape) != expected_mask
                or not torch.isfinite(latent_mask).all()):
            raise ValueError(
                f"expected finite latent mask {expected_mask}, "
                f"got {tuple(latent_mask.shape)}")
        if torch.any(latent_mask < 0) or torch.any(latent_mask > 1):
            raise ValueError("latent reference mask values must be in [0,1]")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("latent reference strength must be in [0,1]")
        if clean_corrector is not None and not callable(clean_corrector):
            raise ValueError("clean_corrector must be callable")
        self._next_latent_reference = reference.clone()
        self._next_latent_reference_mask = latent_mask.clone()
        self._next_latent_reference_strength = strength
        self._next_latent_reference_scope = adaptive_scope
        self._next_latent_reference_corrector = clean_corrector

    def _consume_next_latent_reference(self):
        reference = self._next_latent_reference
        mask = self._next_latent_reference_mask
        strength = self._next_latent_reference_strength
        adaptive_scope = self._next_latent_reference_scope
        clean_corrector = self._next_latent_reference_corrector
        self._next_latent_reference = None
        self._next_latent_reference_mask = None
        self._next_latent_reference_strength = 0.0
        self._next_latent_reference_scope = None
        self._next_latent_reference_corrector = None
        if (reference is None or mask is None or strength == 0.0):
            return None
        if (not bool(torch.count_nonzero(mask).item())
                and clean_corrector is None):
            return None
        return (
            reference, mask, strength, adaptive_scope,
            clean_corrector)

    def set_next_noisy_map_reference(
            self, clean_map, latent_mask, epsilon, strength=1.0,
            outside_lock=False):
        """Queue one local, noise-matched map condition for the next frame.

        At each DDIM noise level ``t`` the condition reconstructs
        ``q_t(clean_map, epsilon)`` and replaces only the authoritative local
        mask in the current noisy sample *before* the frozen OASIS forward
        pass.  This is deliberately distinct from :meth:`set_next_latent_reference`,
        whose historical API projects a clean x0 estimate after OASIS has
        predicted it.  A zero-strength or zero-mask condition is consumed as
        ``None`` and is exactly bitwise neutral.

        ``epsilon`` is supplied by the caller rather than sampled internally:
        this keeps paired OASIS/map experiments on the same engine sample RNG
        stream and makes one fixed map-noise realization persist through all
        DDIM steps of the output frame.  ``outside_lock=True`` is reserved for
        the H13 paired DDIM diagnostic: it runs a same-noise frozen baseline
        branch and copies that branch back outside the nonzero map support
        after every transition.  It is not part of ordinary noisy-map routing.
        """
        if self.latents is None:
            raise RuntimeError("reset() must be called before queuing a noisy map reference")
        if self.sampler != "ddim":
            raise RuntimeError(
                "noise-matched map references are defined only for the DDIM "
                "sampler")
        clean_map = torch.as_tensor(
            clean_map, device=self.device, dtype=self.latents.dtype)
        epsilon = torch.as_tensor(
            epsilon, device=self.device, dtype=self.latents.dtype)
        if clean_map.ndim == 3:
            clean_map = clean_map[None, None]
        elif clean_map.ndim == 4:
            clean_map = clean_map[:, None]
        if epsilon.ndim == 3:
            epsilon = epsilon[None, None]
        elif epsilon.ndim == 4:
            epsilon = epsilon[:, None]
        expected_reference = (1, 1, *self.latents.shape[-3:])
        if (tuple(clean_map.shape) != expected_reference
                or tuple(epsilon.shape) != expected_reference
                or not torch.isfinite(clean_map).all()
                or not torch.isfinite(epsilon).all()):
            raise ValueError(
                "expected finite noisy-map clean/epsilon tensors of shape "
                f"{expected_reference}, got {tuple(clean_map.shape)} and "
                f"{tuple(epsilon.shape)}")
        latent_mask = torch.as_tensor(
            latent_mask, device=self.device, dtype=self.latents.dtype)
        if latent_mask.ndim == 2:
            latent_mask = latent_mask[None, None, None]
        elif latent_mask.ndim == 3:
            latent_mask = latent_mask[None, None]
        elif latent_mask.ndim == 4:
            latent_mask = latent_mask[:, None]
        expected_mask = (1, 1, 1, *self.latents.shape[-2:])
        strength = float(strength)
        if (tuple(latent_mask.shape) != expected_mask
                or not torch.isfinite(latent_mask).all()):
            raise ValueError(
                f"expected finite noisy-map mask {expected_mask}, "
                f"got {tuple(latent_mask.shape)}")
        if torch.any(latent_mask < 0) or torch.any(latent_mask > 1):
            raise ValueError("noisy-map mask values must be in [0,1]")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("noisy-map strength must be in [0,1]")
        if not isinstance(outside_lock, bool):
            raise ValueError("noisy-map outside_lock must be a bool")
        self._next_noisy_map_reference = clean_map.clone()
        self._next_noisy_map_mask = latent_mask.clone()
        self._next_noisy_map_epsilon = epsilon.clone()
        self._next_noisy_map_strength = strength
        self._next_noisy_map_outside_lock = outside_lock

    def _consume_next_noisy_map_reference(self):
        reference = self._next_noisy_map_reference
        mask = self._next_noisy_map_mask
        epsilon = self._next_noisy_map_epsilon
        strength = self._next_noisy_map_strength
        outside_lock = self._next_noisy_map_outside_lock
        self._next_noisy_map_reference = None
        self._next_noisy_map_mask = None
        self._next_noisy_map_epsilon = None
        self._next_noisy_map_strength = 0.0
        self._next_noisy_map_outside_lock = False
        if (reference is None or mask is None or epsilon is None
                or strength == 0.0 or not bool(torch.count_nonzero(mask).item())):
            return None
        return reference, mask, epsilon, strength, outside_lock

    @staticmethod
    def _apply_noisy_map_reference(x_t, noisy_map_reference, alpha_t):
        """Apply q_t(map) only to the requested local noisy-latent region.

        ``None`` returns the original tensor object, which keeps the disabled
        path bitwise-identical to ordinary OASIS sampling.
        """
        if noisy_map_reference is None:
            return x_t
        reference, mask, epsilon, strength = noisy_map_reference[:4]
        if not torch.isfinite(alpha_t):
            raise ValueError("noisy-map alpha must be finite")
        map_xt = alpha_t.sqrt() * reference + (1.0 - alpha_t).sqrt() * epsilon
        return x_t + mask * strength * (map_xt - x_t)

    @staticmethod
    def _apply_noisy_map_outside_lock(candidate, baseline, support_mask):
        """Keep a conditioned DDIM stream only within a boolean map support.

        This helper is used exclusively by the H13 paired sampler.  It does
        not blend RGB or project clean ``x0`` estimates: after each transition
        it selects candidate latent cells where the noisy-map condition has
        support and the same-noise frozen-OASIS baseline everywhere else.
        ``torch.where`` gives an exact latent equality outside the support.
        """
        if candidate.shape != baseline.shape:
            raise ValueError("outside-lock candidate/baseline shapes must match")
        if support_mask.dtype is not torch.bool:
            raise ValueError("outside-lock support mask must be bool")
        try:
            support = support_mask.expand_as(candidate)
        except RuntimeError as error:
            raise ValueError("outside-lock support cannot broadcast to latent") from error
        return torch.where(support, candidate, baseline)

    @staticmethod
    def _apply_latent_reference(
            x_start, latent_reference, timestep=None):
        """Project a clean DDIM estimate; `None` is exactly bitwise neutral."""
        if latent_reference is None:
            return x_start
        # Keep the original three-item internal contract valid for historical
        # tests and callers.  The optional fourth item is the only new path.
        if len(latent_reference) == 3:
            reference, mask, strength = latent_reference
            adaptive_scope = None
            clean_corrector = None
        elif len(latent_reference) == 4:
            reference, mask, strength, adaptive_scope = latent_reference
            clean_corrector = None
        else:
            (reference, mask, strength, adaptive_scope,
             clean_corrector) = latent_reference
        if adaptive_scope is not None:
            mask = adaptive_scope(x_start, reference, mask)
            if (mask.shape != latent_reference[1].shape
                    or not torch.isfinite(mask).all()
                    or torch.any(mask < 0) or torch.any(mask > 1)):
                raise ValueError("adaptive latent reference scope is invalid")
        weight = mask * strength
        projected = x_start + weight * (reference - x_start)
        if clean_corrector is None:
            return projected
        corrected = clean_corrector(
            projected, reference, mask, timestep)
        if (corrected.shape != projected.shape
                or not torch.isfinite(corrected).all()):
            raise ValueError("latent clean corrector returned invalid output")
        return corrected

    def _integrate_pose(self, action_vec):
        """把一帧动作积分进相机位姿(航位推算)。返回更新后的 (x,z,yaw,pitch)。
        yaw>0=右转;前进沿当前朝向;左右为侧移。单位:米/度。
        flow_pose=True 时 yaw/pitch 不在这里积分(留给 _update_pose_from_flow
        用画面实测转动更新),此处仅按当前朝向积分平移;flow_pose=False 退回纯常数航推。"""
        a = action_vec
        x, z, yaw, pitch = self._cam
        if not self.flow_pose:
            yaw = (yaw + float(a[KEY_IDX["cameraY"]]) * CAM_DEG_PER_UNIT) % 360.0
            pitch = max(-90.0, min(90.0, pitch + float(a[KEY_IDX["cameraX"]]) * CAM_DEG_PER_UNIT))
        step = SPRINT_M_PER_FRAME if a[KEY_IDX["sprint"]] > 0 else WALK_M_PER_FRAME
        import math
        rad = math.radians(yaw)
        fwd = float(a[KEY_IDX["forward"]]) - float(a[KEY_IDX["back"]])
        strafe = float(a[KEY_IDX["right"]]) - float(a[KEY_IDX["left"]])
        # yaw=0 面向 +z;右手系:前进(+z 分量 cos,+x 分量 sin),侧移垂直
        x += step * (fwd * math.sin(rad) + strafe * math.cos(rad))
        z += step * (fwd * math.cos(rad) - strafe * math.sin(rad))
        self._cam = [x, z, yaw, pitch]
        return self._cam

    def _update_pose_from_flow(self, frame_rgb, action_vec):
        """用画面实测转动更新 yaw/pitch(flow_pose 模式)。
        相机纯旋转时画面整体平移:水平中位光流 dx→yaw,垂直 dy→pitch。
        换算基准 fov_deg:px_per_deg = 帧宽/fov。只在动作请求转动时测(省算力+避噪声),
        且用动作符号消歧光流方向(右转 yaw=+cameraY,画面左移 dx<0)。"""
        import cv2
        import numpy as np
        if self._prev_gray is None:
            self._prev_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            return
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        cy = float(action_vec[KEY_IDX["cameraY"]])  # yaw 请求
        cx = float(action_vec[KEY_IDX["cameraX"]])  # pitch 请求
        if abs(cy) > 1e-3 or abs(cx) > 1e-3:
            flow = cv2.calcOpticalFlowFarneback(self._prev_gray, gray, None,
                                                0.5, 3, 21, 3, 5, 1.2, 0)
            h, w = gray.shape
            px_per_deg_h = w / self.fov_deg
            px_per_deg_v = h / (self.fov_deg * h / w)  # 垂直 FOV≈水平×h/w
            if abs(cy) > 1e-3:
                dx = float(np.median(flow[..., 0]))
                # 右转(cy>0)画面左移(dx<0):yaw 增量 = -dx/px_per_deg
                dyaw = -dx / px_per_deg_h
                # 只信与动作同向的分量(消抖:反向光流多为生成噪声)
                if (dyaw > 0) == (cy > 0):
                    self._cam[2] = (self._cam[2] + dyaw) % 360.0
            if abs(cx) > 1e-3:
                dy = float(np.median(flow[..., 1]))
                dpitch = dy / px_per_deg_v  # 低头(cx>0)画面下移(dy>0)
                if (dpitch > 0) == (cx > 0):
                    self._cam[3] = max(-90.0, min(90.0, self._cam[3] + dpitch))
        self._prev_gray = gray

    def _mark(self, label, since):
        """profiling:同步 MPS 后记录 [since→now] 到 self._timings[label],返回新的 now。
        MPS 异步,不 sync 量到的是 enqueue 时间而非执行时间(审计强调)。"""
        if not self.profile:
            return since
        if self.device.type == "mps":
            torch.mps.synchronize()
        now = _pc()
        self._timings[label] = self._timings.get(label, 0.0) + (now - since)
        return now

    @torch.no_grad()
    def step(self, action_vec):
        """action_vec: [25] -> 生成下一帧,返回 dict(frame, seconds, ...)"""
        t0 = time.time()
        self._timings = {} if self.profile else None
        tp = _pc() if self.profile else None
        act = action_vec.to(self.device).view(1, 1, -1)
        self.actions = torch.cat([self.actions, act], dim=1)
        state_cond = self._consume_next_state_condition()
        if state_cond is not None:
            self.state_conditions = torch.cat([self.state_conditions, state_cond], dim=1)
        spatial_state, spatial_mask = self._consume_next_spatial_state_condition()
        if spatial_state is not None:
            self.spatial_state_conditions = torch.cat(
                [self.spatial_state_conditions, spatial_state], dim=1)
            self.spatial_masks = torch.cat([self.spatial_masks, spatial_mask], dim=1)
        h15_reference_visual_coupler = (
            self._consume_next_reference_visual_coupler_condition())
        if h15_reference_visual_coupler is not None:
            # Revalidate at consumption time so an adapter replacement between
            # queue and step cannot turn an H15 bundle into a generic adapter
            # condition.  `spatial_state`/`spatial_mask` above remain zero and
            # are the only values persisted into historical context.
            self._require_h15_reference_visual_coupler()
            if (bool(torch.count_nonzero(spatial_state).item())
                    or bool(torch.count_nonzero(spatial_mask).item())):
                raise RuntimeError(
                    "H15 reference Visual Coupler condition must not append "
                    "nonzero spatial history")
        latent_reference = self._consume_next_latent_reference()
        noisy_map_reference = self._consume_next_noisy_map_reference()
        if latent_reference is not None and noisy_map_reference is not None:
            raise RuntimeError(
                "clean-x0 latent reference and noisy-map reference cannot be "
                "combined in one generated frame")
        noisy_map_outside_lock = bool(
            noisy_map_reference is not None
            and len(noisy_map_reference) == 5
            and noisy_map_reference[4])
        outside_lock_support = None
        outside_lock_trace = []
        if noisy_map_outside_lock:
            # This is intentionally a narrow H13 diagnostic: both streams
            # must share the same immutable prompt cache and the same sampled
            # initial noise.  Any extra generator-side intervention would
            # break the meaning of the baseline lock.
            h15_bundle_allowed = h15_reference_visual_coupler is not None
            if (self.sampler != "ddim" or self.memory or self.anchor
                    or self.state_adapter is not None
                    or self.temporal_action_coupler is not None
                    or (self.spatial_state_adapter is not None
                        and not h15_bundle_allowed)):
                raise RuntimeError(
                    "noisy-map outside lock requires plain frozen DDIM OASIS "
                    "or the explicit H15 v7 Visual Coupler bundle")
            if (self.renorm_alpha != 0.0 or self.lowpass_alpha != 0.0
                    or self.reproject_every != 0 or self.color_anchor != 0.0):
                raise RuntimeError(
                    "noisy-map outside lock forbids post-DDIM latent transforms")
            outside_lock_support = noisy_map_reference[1] > 0
            if h15_reference_visual_coupler is not None:
                # The candidate's one-token H15 boundary ring is a legitimate
                # local write region.  Do not let the H13 exact outside lock
                # overwrite it merely because the noisy-map support is smaller.
                outside_lock_support = (
                    outside_lock_support
                    | self._upsample_reference_visual_coupler_support(
                        h15_reference_visual_coupler[4], self.latents[:, -1:]))
            if not bool(torch.count_nonzero(outside_lock_support).item()):
                raise RuntimeError("noisy-map outside lock requires nonempty support")

        # 记忆:积分位姿 + 近重访检索(只在真正回望时付代价,其余帧零开销)
        mem_kv = None
        mem_gain = 1.0
        if self.memory:
            self._integrate_pose(action_vec)
            T_ctx0 = self.latents.shape[1]
            # A zero-gated Visual Coupler is a strict control: State Spine must not
            # alter memory selection when its visual path is disabled.  With
            # a non-zero gate, matching object state prevents an intact memory
            # frame from being replayed after authoritative destruction.
            memory_state = None
            if (spatial_state is not None
                    and self.spatial_state_adapter is not None
                    and bool(torch.count_nonzero(
                        self.spatial_state_adapter.gate).item())):
                memory_state = spatial_state
            retr = self._retrieve_memory(
                self.pos_base + T_ctx0, spatial_state=memory_state)
            if retr is not None:
                mem_kv, soft_gain = retr
                self.mem_events += 1
                # 渐入(时间 ramp)× 软 yaw 加权(空间)× 封顶:三者取最紧的约束
                r = self._mem_ramp
                ramp = r[self._mem_streak] if self._mem_streak < len(r) else self.mem_max_gain
                mem_gain = min(ramp, soft_gain * self.mem_max_gain)
                self._mem_streak += 1
            else:
                self._mem_streak = 0

        T_ctx = self.latents.shape[1]
        pos_new = self.pos_base + T_ctx  # 新帧的绝对 rotary 位置
        # 该帧的条件向量(timestep 逐 DDIM 步变化,动作固定)
        # 用独立 sample 流抽初始噪声(审计 E10):memory 是否触发不影响这一序列,
        # 保证 ON/OFF 除记忆注入外逐帧同噪声。
        chunk = torch.clamp(torch.randn(1, 1, *self.latents.shape[-3:],
                                        generator=self._g_sample, device=self.device),
                            -NOISE_ABS_MAX, NOISE_ABS_MAX)
        x = chunk
        x_baseline = chunk.clone() if noisy_map_outside_lock else None
        ac = self.alphas_cumprod
        prev_x0, h_prev = None, None  # dpm2m 多步状态
        for idx in reversed(range(1, self.ddim_steps + 1)):
            t_cur = int(self.noise_range[idx].item())
            t_next = int(self.noise_range[idx - 1].item())
            t_next = max(t_next, 0) if idx > 1 else t_next
            if (h15_reference_visual_coupler is not None
                    and t_cur in H15_REFERENCE_VISUAL_COUPLER_TIMESTEPS):
                (ddim_spatial_state, ddim_spatial_mask,
                 ddim_reference_latent, ddim_pose_features,
                 ddim_support_mask) = h15_reference_visual_coupler
            else:
                # Outside H15's fixed timesteps use the ordinary queued state
                # (which is all zero for H15) and no reference/pose/support.
                ddim_spatial_state = spatial_state
                ddim_spatial_mask = spatial_mask
                ddim_reference_latent = None
                ddim_pose_features = None
                ddim_support_mask = None
            if noisy_map_outside_lock:
                # Paired baseline stream: it shares prompt cache, action,
                # position, timesteps and initial noise with the map stream.
                # `_forward_one` is cache read-only during DDIM, so executing
                # the two forwards serially does not create a second context.
                v_baseline = self._forward_one(
                    x_baseline, t_cur, act, pos_new, mem_kv=None,
                    mem_gain=1.0, state_cond=None, spatial_state=None,
                    spatial_mask=None, apply_spatial_adapter=False)
                if self.eps_scale != 1.0 and ac[t_cur] > 1e-2:
                    eps_baseline = (
                        (1 - ac[t_cur]).sqrt() * x_baseline
                        + ac[t_cur].sqrt() * v_baseline) / self.eps_scale
                    x_start_baseline = (
                        x_baseline - (1 - ac[t_cur]).sqrt() * eps_baseline
                    ) / ac[t_cur].sqrt()
                else:
                    x_start_baseline = (
                        ac[t_cur].sqrt() * x_baseline
                        - (1 - ac[t_cur]).sqrt() * v_baseline)
                x_noise_baseline = (
                    (1 / ac[t_cur]).sqrt() * x_baseline - x_start_baseline
                ) / (1 / ac[t_cur] - 1).sqrt()
                if idx == 1:
                    x_baseline_next = x_start_baseline
                else:
                    x_baseline_next = (
                        ac[t_next].sqrt() * x_start_baseline
                        + x_noise_baseline * (1 - ac[t_next]).sqrt())

                x_candidate_input = self._apply_noisy_map_reference(
                    x, noisy_map_reference, ac[t_cur])
                v_candidate = self._forward_one(
                    x_candidate_input, t_cur, act, pos_new, mem_kv=None,
                    mem_gain=1.0, state_cond=None,
                    spatial_state=ddim_spatial_state,
                    spatial_mask=ddim_spatial_mask,
                    spatial_reference_latent=ddim_reference_latent,
                    spatial_pose_features=ddim_pose_features,
                    spatial_support_mask=ddim_support_mask)
                if self.eps_scale != 1.0 and ac[t_cur] > 1e-2:
                    eps_candidate = (
                        (1 - ac[t_cur]).sqrt() * x_candidate_input
                        + ac[t_cur].sqrt() * v_candidate) / self.eps_scale
                    x_start_candidate = (
                        x_candidate_input
                        - (1 - ac[t_cur]).sqrt() * eps_candidate
                    ) / ac[t_cur].sqrt()
                else:
                    x_start_candidate = (
                        ac[t_cur].sqrt() * x_candidate_input
                        - (1 - ac[t_cur]).sqrt() * v_candidate)
                x_noise_candidate = (
                    (1 / ac[t_cur]).sqrt() * x_candidate_input
                    - x_start_candidate
                ) / (1 / ac[t_cur] - 1).sqrt()
                if idx == 1:
                    x_candidate_next = x_start_candidate
                else:
                    x_candidate_next = (
                        ac[t_next].sqrt() * x_start_candidate
                        + x_noise_candidate * (1 - ac[t_next]).sqrt())

                support = outside_lock_support.expand_as(x_candidate_next)
                outside = ~support
                pre_lock_delta = torch.abs(x_candidate_next - x_baseline_next)
                # The post-lock invariant is intentionally mechanical.  These
                # pre-lock diagnostics prove whether the map branch actually
                # induced a DiT-side difference before the lock was applied.
                pre_lock_outside = pre_lock_delta[outside]
                pre_lock_inside = pre_lock_delta[support]
                x = self._apply_noisy_map_outside_lock(
                    x_candidate_next, x_baseline_next, outside_lock_support)
                x_baseline = x_baseline_next
                outside_equal = bool(torch.equal(x[outside], x_baseline[outside]))
                if not outside_equal:
                    raise RuntimeError(
                        "noisy-map outside lock lost exact baseline equality")
                outside_lock_trace.append({
                    "ddim_index": int(idx),
                    "timestep": t_cur,
                    "outside_latent_bitwise_equal": outside_equal,
                    "pre_lock_outside_mean_abs": float(pre_lock_outside.mean().item()),
                    "pre_lock_outside_changed_fraction": float(
                        (pre_lock_outside != 0).float().mean().item()),
                    "pre_lock_inside_mean_abs": float(pre_lock_inside.mean().item()),
                    "pre_lock_inside_changed_fraction": float(
                        (pre_lock_inside != 0).float().mean().item()),
                })
                continue
            # Noise-level-matched local map consistency is applied before the
            # frozen OASIS forward pass.  The queued map/epsilon pair is
            # immutable throughout this output frame and is never appended to
            # the autoregressive context except through OASIS' ordinary x0.
            x = self._apply_noisy_map_reference(
                x, noisy_map_reference, ac[t_cur])
            v = self._forward_one(x, t_cur, act, pos_new, mem_kv=mem_kv,
                                  mem_gain=mem_gain, state_cond=state_cond,
                                  spatial_state=ddim_spatial_state,
                                  spatial_mask=ddim_spatial_mask,
                                  spatial_reference_latent=ddim_reference_latent,
                                  spatial_pose_features=ddim_pose_features,
                                  spatial_support_mask=ddim_support_mask)
            if self.eps_scale != 1.0 and ac[t_cur] > 1e-2:
                # v-param 关系:ε = √(1−ᾱ)·x_t + √ᾱ·v;缩 ε 后重算 x_start。
                # 仅低噪声步应用:高噪声步 ᾱ→0,重算除以 √ᾱ 会把扰动放大数百倍
                eps = (1 - ac[t_cur]).sqrt() * x + ac[t_cur].sqrt() * v
                eps = eps / self.eps_scale
                x_start = (x - (1 - ac[t_cur]).sqrt() * eps) / ac[t_cur].sqrt()
            else:
                x_start = ac[t_cur].sqrt() * x - (1 - ac[t_cur]).sqrt() * v
            x_start = self._apply_latent_reference(
                x_start, latent_reference, t_cur)
            if self.sampler == "ddim":
                x_noise = ((1 / ac[t_cur]).sqrt() * x - x_start) / (1 / ac[t_cur] - 1).sqrt()
                if idx == 1:
                    x = x_start  # alpha_next=1
                else:
                    x = ac[t_next].sqrt() * x_start + x_noise * (1 - ac[t_next]).sqrt()
            else:  # DPM-Solver++(2M),数据预测形式;一阶步与 DDIM 等价
                lam_cur = 0.5 * torch.log(ac[t_cur] / (1 - ac[t_cur]))
                if idx == 1:  # 收尾到干净:σ→0 极限下 x = D
                    if prev_x0 is not None and h_prev is not None:
                        pass  # 最后一步用一阶(二阶外推在终点易过冲)
                    x = x_start
                else:
                    lam_next = 0.5 * torch.log(ac[t_next] / (1 - ac[t_next]))
                    h = lam_next - lam_cur
                    if prev_x0 is None or h_prev is None:
                        D = x_start
                    else:
                        r = h_prev / h
                        D = (1 + 1 / (2 * r)) * x_start - (1 / (2 * r)) * prev_x0
                    sig_cur, sig_next = (1 - ac[t_cur]).sqrt(), (1 - ac[t_next]).sqrt()
                    x = (sig_next / sig_cur) * x - ac[t_next].sqrt() * torch.expm1(-h) * D
                    h_prev = h
                prev_x0 = x_start

        tp = self._mark(f"denoise_{self.ddim_steps}step", tp)

        paired_baseline_latent = None
        paired_baseline_frame = None
        if noisy_map_outside_lock:
            if not torch.isfinite(x_baseline).all():
                raise RuntimeError("noisy-map outside-lock baseline became non-finite")
            baseline_final = torch.clamp(x_baseline, -NOISE_ABS_MAX, NOISE_ABS_MAX)
            paired_baseline_latent = baseline_final.detach().float().cpu().clone()
            paired_baseline_frame = self._decode(baseline_final)

        # 数值保险:NaN/发散的帧会永久污染自回归(也可能让 VAE decode 假死)
        if not torch.isfinite(x).all():
            self.nan_events += 1
            x = torch.nan_to_num(x, nan=0.0, posinf=NOISE_ABS_MAX, neginf=-NOISE_ABS_MAX)
        x = torch.clamp(x, -NOISE_ABS_MAX, NOISE_ABS_MAX)

        # 统计再校准(AdaIN 式):向 reset 参考帧的通道均值/方差软回拉,
        # 抗自回归漂移(色偏/过锐化累积)。α=0.1 时 60 帧漂移显著下降,内容不受扰
        if self.renorm_alpha > 0:
            m = x.mean(dim=(0, 1, 3, 4), keepdim=True)
            s = x.std(dim=(0, 1, 3, 4), keepdim=True)
            a = self.renorm_alpha
            if self.renorm_mode == "std":
                x_norm = (x - m) / (s + 1e-6) * self._ref_std + m  # 只缩方差,均值不动
            else:
                x_norm = (x - m) / (s + 1e-6) * self._ref_std + self._ref_mean
            x = (1 - a) * x + a * x_norm

        if self.lowpass_alpha > 0:
            # 3x3 平均模糊的空间低通,按 α 混合(抗过锐化累积)
            B, T, C, Hh, Ww = x.shape
            blur = F.avg_pool2d(x.view(B * T * C, 1, Hh, Ww), 3, stride=1, padding=1)
            x = (1 - self.lowpass_alpha) * x + self.lowpass_alpha * blur.view(B, T, C, Hh, Ww)

        # reproject:VAE decode→encode 往返把漂出流形的 latent 拉回图像流形。
        # 「周期」与「强度」解耦(审计 E14):
        #   smooth=False → 每 reproject_every 帧触发一次,全量替换(period 语义真实)。
        #   smooth=True  → 每帧都往返,但按 per-frame β 均摊,消 N 帧周期锯齿。
        #     β_each 由 period 换算:1-(1-β_period)^(1/N),使不同 --reproject-every
        #     在 smooth 下有真实区别(旧实现固定 0.5,让 period 参数变成 no-op)。
        do_reproj = (self.reproject_every > 0 and
                     (self.reproject_smooth or
                      (self.frames_generated + 1) % self.reproject_every == 0))
        if do_reproj:
            z = rearrange(x, "b t c h w -> (b t) (h w) c")
            img = self.vae.decode(z / SCALING)  # [1,3,H,W], 值域 ~[-1,1]
            tp = self._mark("reproj_decode", tp)
            if self.color_anchor > 0 and self._ref_pix_stats is not None:
                rm, rs = self._ref_pix_stats
                m = img.mean(dim=(0, 2, 3), keepdim=True)
                s = img.std(dim=(0, 2, 3), keepdim=True)
                matched = (img - m) / (s + 1e-6) * rs + rm
                img = (1 - self.color_anchor) * img + self.color_anchor * matched
            # color_anchor 用 std 匹配可能把像素推出 VAE 训练值域 [-1,1](审查 §2.4):
            # 越界值直接 encode 会引入异常。clamp 回合法域,并记录越界程度供诊断。
            self._reproj_img_min = float(img.min().item())
            self._reproj_img_max = float(img.max().item())
            self._reproj_clip_frac = float(((img < -1.0) | (img > 1.0)).float().mean().item())
            img = torch.clamp(img, -1.0, 1.0)
            z2 = self.vae.encode(img).mean * SCALING
            z2 = rearrange(z2, "(b t) (h w) c -> b t c h w", t=1, h=x.shape[-2], w=x.shape[-1])
            if self.reproject_smooth:
                beta_each = 1.0 - (1.0 - self.reproject_beta) ** (1.0 / self.reproject_every)
                x = (1 - beta_each) * x + beta_each * z2
            else:
                x = z2
            tp = self._mark("reproj_encode", tp)

        # 帧定稿:并入状态,extend/slide 缓存
        self.latents = torch.cat([self.latents, x], dim=1)
        # 为这帧抽一份固定 context noise 并与 latent 同步维护(审计 §10.5):
        # extend 与后续 recache 都复用它,保证 recache 是确定性的。
        ctx_n = (torch.randn(x.shape, generator=self._g_context, device=self.device)
                 if self.context_noise else None)
        if self.context_noise:
            self._ctx_noise = torch.cat([self._ctx_noise, ctx_n], dim=1)
        # H15's full state/reference/pose/support bundle is not carried here:
        # only the all-zero ordinary spatial condition is appended alongside
        # the finalized latent, keeping all later context frames independent.
        self._extend_cache(
            x, act, pos_new, noise=ctx_n, state_cond=state_cond,
            spatial_state=spatial_state, spatial_mask=spatial_mask)
        tp = self._mark("extend_cache", tp)
        # 记忆库追加(干净 latent + 当前位姿);超上限丢最老
        if self.memory:
            self._mem_lat = torch.cat([self._mem_lat, x[0].detach()], dim=0)
            # 为这条记忆帧固定一份 stabilization 噪声(与 latent 同步维护)
            n = torch.randn(x[0].shape, generator=self._g_memory, device=self.device)
            self._mem_noise = torch.cat([self._mem_noise, n], dim=0)
            p = torch.tensor([[self._cam[0], self._cam[1], self._cam[2]]], device=self.device)
            self._mem_pose = torch.cat([self._mem_pose, p], dim=0)
            if self._mem_spatial_state is not None:
                self._mem_spatial_state = torch.cat(
                    [self._mem_spatial_state, spatial_state[0].detach()], dim=0)
                self._mem_spatial_mask = torch.cat(
                    [self._mem_spatial_mask, spatial_mask[0].detach()], dim=0)
            if len(self._mem_lat) > self.mem_max:
                self._mem_lat = self._mem_lat[1:]
                self._mem_noise = self._mem_noise[1:]
                self._mem_pose = self._mem_pose[1:]
                if self._mem_spatial_state is not None:
                    self._mem_spatial_state = self._mem_spatial_state[1:]
                    self._mem_spatial_mask = self._mem_spatial_mask[1:]
        if self.latents.shape[1] > self.context_frames:
            if self.anchor:
                # 保 slot0(真实锚帧),丢第二老;位置重编号为连续 0..T-1,
                # rotary 位置变了必须重 prefill(锚模式固定走 exact 成本)
                self.latents = torch.cat([self.latents[:, :1], self.latents[:, 2:]], dim=1)
                self.actions = torch.cat([self.actions[:, :1], self.actions[:, 2:]], dim=1)
                if self.state_conditions is not None:
                    self.state_conditions = torch.cat(
                        [self.state_conditions[:, :1], self.state_conditions[:, 2:]], dim=1)
                if self.spatial_state_conditions is not None:
                    self.spatial_state_conditions = torch.cat(
                        [self.spatial_state_conditions[:, :1],
                         self.spatial_state_conditions[:, 2:]], dim=1)
                    self.spatial_masks = torch.cat(
                        [self.spatial_masks[:, :1], self.spatial_masks[:, 2:]], dim=1)
                if self.context_noise:
                    self._ctx_noise = torch.cat([self._ctx_noise[:, :1], self._ctx_noise[:, 2:]], dim=1)
                self.pos_base = 0
                self._prefill()
            else:
                self.latents = self.latents[:, 1:]
                self.actions = self.actions[:, 1:]
                if self.state_conditions is not None:
                    self.state_conditions = self.state_conditions[:, 1:]
                if self.spatial_state_conditions is not None:
                    self.spatial_state_conditions = self.spatial_state_conditions[:, 1:]
                    self.spatial_masks = self.spatial_masks[:, 1:]
                if self.context_noise:
                    self._ctx_noise = self._ctx_noise[:, 1:]
                self.pos_base += 1
                if self.window_mode == "exact":
                    self._prefill()
                else:  # stream:直接丢最老的 K/V(近似)
                    for c in self.caches:
                        c.drop_oldest()
        # 周期性确定性 recache(审计 §3.3):stream 模式下每 recache_every 帧,
        # 用当前窗口 + 固定 context noise 重新 prefill 一次,清掉滑窗积累的隐藏递归污染。
        # 依赖固定 context noise(上面维护的 _ctx_noise),否则会引入随机混杂。
        if (self.recache_every > 0 and self.window_mode == "stream"
                and not self.anchor and self.frames_generated > 0
                and (self.frames_generated + 1) % self.recache_every == 0):
            self._prefill()
            self._recache_events += 1
        self.frames_generated += 1
        tp = self._mark("slide_window", tp)

        if self.device.type == "mps":
            torch.mps.synchronize()
        frame = self._decode(x)
        tp = self._mark("output_decode", tp)
        # 光流实测转动 → 更新 yaw/pitch(位姿由画面驱动,而非动作×常数)。
        # 用刚生成的这帧与上一帧的光流;下一 step 的记忆检索即用此更新后的朝向。
        if self.memory and self.flow_pose:
            self._update_pose_from_flow(frame, action_vec)
        return {"frame": frame, "seconds": round(time.time() - t0, 2),
                "seconds_raw": time.time() - t0,   # 未 round,供 profiling 精确统计
                "context_len": self.latents.shape[1],
                "yaw": round(self._cam[2], 1) if self._cam else None,
                "n": self.frames_generated,
                # reproject 越界诊断(仅本帧发生 reproject 时更新,否则沿用上次)
                "reproj_img_min": self._reproj_img_min,
                "reproj_img_max": self._reproj_img_max,
                "reproj_clip_frac": self._reproj_clip_frac,
                "timings": dict(self._timings) if self._timings else None,
                "noisy_map_outside_lock": noisy_map_outside_lock,
                "outside_lock_step_trace": outside_lock_trace,
                "paired_baseline_latent": paired_baseline_latent,
                "paired_baseline_frame": paired_baseline_frame}

    # -------------------------------------------------------------- internals
    def _cond(self, t_scalar, act, T, state_cond=None):
        """timestep+action -> 每帧条件向量 c [1, T, D]"""
        m = self.model
        t = torch.full((1, T), t_scalar, dtype=torch.long, device=self.device)
        c = m.t_embedder(rearrange(t, "b t -> (b t)"))
        c = rearrange(c, "(b t) d -> b t d", t=T)
        c = c + self.action_scale * m.external_cond(act)
        if self.state_adapter is not None:
            if state_cond is None:
                state_cond = torch.zeros(c.shape[0], T, self.state_dim,
                                         device=c.device, dtype=c.dtype)
            c = c + self.state_adapter(state_cond)
        return c

    def _embed(
            self, x, spatial_state=None, spatial_mask=None,
            spatial_reference_latent=None, spatial_pose_features=None,
            spatial_support_mask=None, apply_spatial_adapter=True):
        """latent [1,T,16,18,32] -> patch 嵌入 [1,T,9,16,D]"""
        m = self.model
        T = x.shape[1]
        h = m.x_embedder(rearrange(x, "b t c h w -> (b t) c h w"))
        h = rearrange(h, "(b t) h w d -> b t h w d", t=T)
        if apply_spatial_adapter and self.spatial_state_adapter is not None:
            if spatial_state is None:
                spatial_state = torch.zeros(
                    h.shape[0], T, self.spatial_state_dim,
                    device=h.device, dtype=h.dtype)
            if spatial_mask is None:
                spatial_mask = torch.zeros(
                    h.shape[0], T, h.shape[2], h.shape[3],
                    device=h.device, dtype=h.dtype)
            if isinstance(
                    self.spatial_state_adapter,
                    GeometryBoundedSceneConditionedVisualCoupler):
                if spatial_reference_latent is None:
                    reference_h = torch.zeros_like(h)
                else:
                    reference_h = m.x_embedder(rearrange(
                        spatial_reference_latent,
                        "b t c h w -> (b t) c h w"))
                    reference_h = rearrange(
                        reference_h, "(b t) h w d -> b t h w d", t=T)
                if spatial_pose_features is None:
                    spatial_pose_features = torch.zeros(
                        h.shape[0], T,
                        self.spatial_state_adapter.pose_dim,
                        device=h.device, dtype=h.dtype)
                if spatial_support_mask is None:
                    spatial_support_mask = spatial_mask
                residual = self.spatial_state_adapter(
                    h, spatial_state, spatial_mask, reference_h,
                    spatial_pose_features, spatial_support_mask)
            elif isinstance(self.spatial_state_adapter,
                            TokenAwareSpatialStateAdapter):
                residual = self.spatial_state_adapter(
                    h, spatial_state, spatial_mask)
            else:
                residual = self.spatial_state_adapter(
                    spatial_state, spatial_mask)
            h = h + residual
        return h

    def _block_forward(
            self, blk, x, c, cache, pos_offset, update_cache,
            mem=None, record=None, mem_gain=1.0,
            temporal_condition_residual=None):
        """单个 DiT block,时间注意力接缓存。x: [1,T,H,W,D], pos_offset: 窗口内首帧绝对位置。
        update_cache=True 时把本次的 K/V 追加进缓存(prefill/extend);
        False 时只读缓存(去噪 step,K/V 为 cat(cache, self) 但不落盘)。
        mem=(mem_k,mem_v):WorldMem-lite 记忆帧的已旋转 K/V,拼进注意力(不落盘)。
        record 非空时把本帧旋转后的 (k,v) 追加进去(供记忆帧 K/V 提取复用)。"""
        B, T, H, W, D = x.shape
        s = blk.s_adaLN_modulation(c).chunk(6, dim=-1)
        x = x + _gate(blk.s_attn(_mod(blk.s_norm1(x), s[0], s[1])), s[2])
        x = x + _gate(blk.s_mlp(_mod(blk.s_norm2(x), s[3], s[4])), s[5])

        temporal_c = (
            c if temporal_condition_residual is None
            else c + temporal_condition_residual)
        t6 = blk.t_adaLN_modulation(temporal_c).chunk(6, dim=-1)
        h_in = _mod(blk.t_norm1(x), t6[0], t6[1])
        attn = blk.t_attn
        q, k, v = attn.to_qkv(h_in).chunk(3, dim=-1)
        q = rearrange(q, "B T H W (h d) -> (B H W) h T d", h=attn.heads)
        k = rearrange(k, "B T H W (h d) -> (B H W) h T d", h=attn.heads)
        v = rearrange(v, "B T H W (h d) -> (B H W) h T d", h=attn.heads)
        rot = attn.rotary_emb
        q = rot.rotate_queries_or_keys(q, rot.freqs, offset=pos_offset)
        k = rot.rotate_queries_or_keys(k, rot.freqs, offset=pos_offset)
        if record is not None:
            record.append((k, v))
        k_all, v_all = k, v
        if cache.length:
            k_all = torch.cat([cache.k, k_all], dim=2)
            v_all = torch.cat([cache.v, v_all], dim=2)
        attn_mask = None
        if mem is not None:
            # 记忆 K/V 拼在最前(注意力对 key 顺序不变,位置全在 RoPE 里)
            n_mem = mem[0].shape[2]
            k_all = torch.cat([mem[0], k_all], dim=2)
            v_all = torch.cat([mem[1], v_all], dim=2)
            if mem_gain < 1.0:
                # 渐入:对记忆 key 的注意力 logits 加 log(gain) 偏置(gain=1→0 偏置)。
                # 消除记忆命中首帧的画面硬跳变。T==1 故 is_causal 已关,可传 mask
                import math
                bias = torch.zeros(k_all.shape[2], device=k_all.device, dtype=q.dtype)
                bias[:n_mem] = math.log(max(mem_gain, 1e-4))
                attn_mask = bias[None, :]  # 广播到 (…, T_q=1, T_k)
        if update_cache:
            cache.append(k, v)
        # 因果:块内 T>1 时需要 mask;T==1(去噪 step / 记忆提取)天然只看历史
        out = F.scaled_dot_product_attention(q.contiguous(), k_all.contiguous(),
                                             v_all.contiguous(),
                                             attn_mask=attn_mask,
                                             is_causal=(T > 1 and attn_mask is None))
        # is_causal 在 q 短于 k 时按右对齐语义处理(torch>=2.1: bottom-right);
        # prefill 时 cache 为空、q=k 同长,普通因果;step 时 T=1 无需 mask
        out = rearrange(out, "(B H W) h T d -> B T H W (h d)", B=B, H=H, W=W)
        out = attn.to_out(out)
        x = x + _gate(out, t6[2])
        x = x + _gate(blk.t_mlp(_mod(blk.t_norm2(x), t6[3], t6[4])), t6[5])
        return x

    def _run_stack(self, x_lat, t_scalar, act, pos_offset, update_cache,
                   mem_kv=None, records=None, mem_gain=1.0, state_cond=None,
                   spatial_state=None, spatial_mask=None,
                   spatial_reference_latent=None,
                   spatial_pose_features=None,
                   spatial_support_mask=None, apply_spatial_adapter=True):
        m = self.model
        T = x_lat.shape[1]
        x = self._embed(
            x_lat, spatial_state=spatial_state, spatial_mask=spatial_mask,
            spatial_reference_latent=spatial_reference_latent,
            spatial_pose_features=spatial_pose_features,
            spatial_support_mask=spatial_support_mask,
            apply_spatial_adapter=apply_spatial_adapter)
        c = self._cond(t_scalar, act, T, state_cond=state_cond)
        temporal_residuals = (
            self.temporal_action_coupler(state_cond)
            if (self.temporal_action_coupler is not None
                and state_cond is not None)
            else None)
        for i, (blk, cache) in enumerate(zip(m.blocks, self.caches)):
            x = self._block_forward(blk, x, c, cache, pos_offset, update_cache,
                                    mem=(mem_kv[i] if mem_kv is not None else None),
                                    record=(records[i] if records is not None else None),
                                    mem_gain=mem_gain,
                                    temporal_condition_residual=(
                                        temporal_residuals[:, :, i]
                                        if temporal_residuals is not None
                                        else None))
        x = m.final_layer(x, c)
        x = rearrange(x, "b t h w d -> (b t) h w d")
        x = m.unpatchify(x)
        return rearrange(x, "(b t) c h w -> b t c h w", t=T)

    def _mem_kv_for(self, idx, pos_new):
        """算出记忆库第 idx 帧的 per-block 已旋转 K/V(RoPE 位置=pos_new-1)。
        用该帧写入时固定的噪声(审计 E06),使记忆表示确定、不随检索抖动。"""
        mem_lat = self._mem_lat[idx:idx + 1][None]  # [1,1,16,18,32]
        fixed_noise = self._mem_noise[idx:idx + 1][None]
        records = [[] for _ in self.caches]
        zero_act = torch.zeros(1, 1, len(ACTION_KEYS), device=self.device)
        spatial_state = (
            self._mem_spatial_state[idx:idx + 1][None]
            if self._mem_spatial_state is not None else None)
        spatial_mask = (
            self._mem_spatial_mask[idx:idx + 1][None]
            if self._mem_spatial_mask is not None else None)
        self._run_stack(
            self._stab(mem_lat, noise=fixed_noise), self.stab_t, zero_act,
            max(pos_new - 1, 0), update_cache=False, records=records,
            state_cond=None, spatial_state=spatial_state,
            spatial_mask=spatial_mask)
        return [(r[0][0], r[0][1]) for r in records]

    def _retrieve_memory(self, pos_new, spatial_state=None):
        """近重访检索。返回 (mem_kv, soft_gain) 或 None。

        两个防抖机制(消除光流突刺的关键):
        - 检索锁定(hysteresis):命中后锁定同一记忆帧 mem_lock 帧不重选,
          避免每帧检索到不同历史帧→注入目标跳变→光流乱跳(实测主因)。
          锁定期间只要位置仍在放宽阈值内(1.5×)就沿用,离开才释放。
        - 软距离加权 gain:gain 随"接近程度"连续从 0 升到 1,而非硬阈值突开,
          让记忆淡入淡出。gain = clamp((thresh - dist)/(thresh - inner), 0, 1)。
        """
        if self._mem_lat is None or len(self._mem_lat) <= self.mem_min_gap:
            self._mem_lock_idx = None
            return None
        cx, cz, cyaw, _ = self._cam
        cand = self._mem_pose[:-self.mem_min_gap]
        if len(cand) == 0:
            self._mem_lock_idx = None
            return None
        dx = cand[:, 0] - cx
        dz = cand[:, 1] - cz
        dist = torch.sqrt(dx * dx + dz * dz)
        dyaw = torch.abs(((cand[:, 2] - cyaw + 180.0) % 360.0) - 180.0)
        state_match = torch.ones_like(dist, dtype=torch.bool)
        if self._mem_spatial_state is not None and spatial_state is not None:
            current = spatial_state[0, 0]
            indices = torch.tensor(
                OBJECT_VISUAL_STATE_INDICES, device=self.device,
                dtype=torch.long)
            historical = self._mem_spatial_state[:-self.mem_min_gap]
            state_match = torch.all(
                torch.index_select(historical, -1, indices)
                == torch.index_select(current, -1, indices), dim=-1)

        # 锁定复用:上一帧锁的记忆帧若仍在放宽阈值内,继续用它(不换目标→不跳变)
        lock = self._mem_lock_idx
        reuse = (lock is not None and lock < len(cand) and
                 dist[lock] < self.mem_pos_thresh * 1.5 and
                 dyaw[lock] < self.mem_yaw_thresh * 1.5 and
                 state_match[lock])
        if reuse:
            best = lock
        else:
            ok = ((dist < self.mem_pos_thresh)
                  & (dyaw < self.mem_yaw_thresh) & state_match)
            if not ok.any():
                self._mem_lock_idx = None
                self._mem_lock_kv = None
                return None
            score = dist + dyaw / self.mem_yaw_thresh * self.mem_pos_thresh
            score[~ok] = 1e9
            best = int(torch.argmin(score).item())
            self._mem_lock_idx = best
            self._mem_lock_kv = None  # 换了目标,重算 K/V

        # 软 gain 落 yaw(纯转身 dist≡0,必须用朝向差):dyaw<inner×thresh 满强度,
        # 到 1.5×thresh 线性降到 0,实现记忆随视角连续淡入淡出
        dy = float(dyaw[best].item())
        inner = self.mem_yaw_thresh * self.mem_inner_frac
        outer = self.mem_yaw_thresh * 1.5
        soft = 1.0 if dy <= inner else max(0.0, (outer - dy) / (outer - inner))
        # ⚠️ 不能缓存 K/V:K/V 里烧进了 RoPE 旋转(位置 pos_new-1),而 pos_new 每帧变,
        # 缓存重用会让记忆帧停在旧位置→相对距离错→注入失效。每帧按当前 pos_new 重算。
        # 锁定的是「选哪一帧」(防目标跳变),不是「缓存其 K/V」。
        return self._mem_kv_for(best, pos_new), float(min(1.0, soft))

    def _stab(self, lat, noise=None):
        """context_noise 开启时把干净 latent 加噪到 t=stab_t(diffusion forcing 训练分布)。
        noise 给定时用该固定噪声(记忆帧确定性,审计 E06);否则从 context 流抽
        (审计 E10,与 sample 流隔离)。"""
        if not self.context_noise:
            return lat
        ac = self.alphas_cumprod[self.stab_t]
        if noise is None:
            noise = torch.randn(lat.shape, generator=self._g_context, device=self.device)
        return ac.sqrt() * lat + (1 - ac).sqrt() * noise

    def _prefill(self):
        for c in self.caches:
            c.k = c.v = None
        # 用每帧固定的 context noise 加噪整窗(审计 §10.5):同一 latent 无论
        # extend 时还是后续 recache 时,加的都是同一份噪声 → recache 不引入随机混杂。
        self._run_stack(self._stab(self.latents, noise=self._ctx_noise), self.stab_t,
                        self.actions, self.pos_base, update_cache=True,
                        state_cond=self.state_conditions,
                        spatial_state=self.spatial_state_conditions,
                        spatial_mask=self.spatial_masks)

    def _forward_one(self, x_last, t_scalar, act, pos, mem_kv=None, mem_gain=1.0,
                     state_cond=None, spatial_state=None, spatial_mask=None,
                     spatial_reference_latent=None,
                     spatial_pose_features=None,
                     spatial_support_mask=None, apply_spatial_adapter=True):
        return self._run_stack(x_last, t_scalar, act, pos, update_cache=False,
                               mem_kv=mem_kv, mem_gain=mem_gain,
                               state_cond=state_cond,
                               spatial_state=spatial_state,
                               spatial_mask=spatial_mask,
                               spatial_reference_latent=(
                                   spatial_reference_latent),
                               spatial_pose_features=spatial_pose_features,
                               spatial_support_mask=spatial_support_mask,
                               apply_spatial_adapter=apply_spatial_adapter)

    def _extend_cache(self, x_new, act, pos, noise=None, state_cond=None,
                      spatial_state=None, spatial_mask=None):
        self._run_stack(self._stab(x_new, noise=noise), self.stab_t, act, pos,
                        update_cache=True, state_cond=state_cond,
                        spatial_state=spatial_state,
                        spatial_mask=spatial_mask)

    def _decode(self, lat):
        z = rearrange(lat, "b t c h w -> (b t) (h w) c")
        img = (self.vae.decode(z / SCALING) + 1) / 2
        img = rearrange(img, "(b t) c h w -> b t h w c", t=1)
        return (torch.clamp(img, 0, 1)[0, 0] * 255).byte().cpu().numpy()

    @torch.no_grad()
    def replace_latest_from_rgb(self, frame_rgb):
        """实验性 loop-closure 钩子：用校正后的 RGB 替换最新 latent 并重建缓存。

        只适合低频、高置信的历史视角重访。每次都会执行一次 VAE encode 和整窗
        prefill；若逐帧调用，会重现已知的 VAE 往返损失与性能问题。
        """
        if self.latents is None or self.latents.shape[1] == 0:
            raise RuntimeError("engine must be reset before replacing the latest frame")
        import numpy as np
        if not isinstance(frame_rgb, np.ndarray) or frame_rgb.shape != (360, 640, 3):
            raise ValueError(f"expected RGB uint8 [360,640,3], got {getattr(frame_rgb, 'shape', None)}")
        x = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(
            self.device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        lat = self.vae.encode(x * 2 - 1).mean * SCALING
        lat = rearrange(lat, "b (h w) c -> b 1 c h w", h=18, w=32)
        self.latents[:, -1:] = lat
        if self.memory and self._mem_lat is not None and len(self._mem_lat):
            self._mem_lat[-1:] = lat[0]
        # 最新 latent 变了，所有深层 K/V 都必须重算；固定 context noise 保证确定性。
        self._prefill()
        return self._decode(lat)

    @torch.no_grad()
    def replace_latest_latent(self, latent):
        """实验性轨迹记忆钩子：用已存 clean latent 替换最新状态并 recache。"""
        if self.latents is None:
            raise RuntimeError("engine must be reset before replacing the latest latent")
        expected = (1, 1, *self.latents.shape[-3:])
        if tuple(latent.shape) != expected:
            raise ValueError(f"expected latent {expected}, got {tuple(latent.shape)}")
        latent = latent.to(self.device, dtype=self.latents.dtype).clone()
        self.latents[:, -1:] = latent
        if self.memory and self._mem_lat is not None and len(self._mem_lat):
            self._mem_lat[-1:] = latent[0]
        self._prefill()
        return self._decode(latent)

    @torch.no_grad()
    def step_replay_latent(self, latent, action_vec):
        """把历史 clean latent 作为一个新时间步回放，不执行扩散去噪。

        用于“沿刚走过的相机轨迹原路返回”的短期 episodic memory。仍会按当前
        动作和新 RoPE 位置计算一次 K/V、维护 context noise/RNG/滑窗，因此回放
        结束后可继续正常生成。当前实验实现不与 anchor/raw-KV memory 叠加。
        """
        if self._next_reference_visual_coupler_condition is not None:
            raise RuntimeError(
                "H15 reference Visual Coupler conditions are valid only for "
                "the current DDIM OasisEngine.step() frame")
        if self.memory or self.anchor:
            raise RuntimeError("latent replay currently requires memory=False and anchor=False")
        expected = (1, 1, *self.latents.shape[-3:])
        if tuple(latent.shape) != expected:
            raise ValueError(f"expected latent {expected}, got {tuple(latent.shape)}")
        t0 = time.time()
        latent = latent.to(self.device, dtype=self.latents.dtype).clone()
        act = action_vec.to(self.device).view(1, 1, -1)
        self.actions = torch.cat([self.actions, act], dim=1)
        state_cond = self._consume_next_state_condition()
        if state_cond is not None:
            self.state_conditions = torch.cat([self.state_conditions, state_cond], dim=1)
        spatial_state, spatial_mask = self._consume_next_spatial_state_condition()
        if spatial_state is not None:
            self.spatial_state_conditions = torch.cat(
                [self.spatial_state_conditions, spatial_state], dim=1)
            self.spatial_masks = torch.cat([self.spatial_masks, spatial_mask], dim=1)
        pos_new = self.pos_base + self.latents.shape[1]
        # 与正常 step 对齐 sample RNG，保证回放结束后的自由生成仍可做配对实验。
        torch.randn(1, 1, *self.latents.shape[-3:], generator=self._g_sample,
                    device=self.device)
        self.latents = torch.cat([self.latents, latent], dim=1)
        ctx_n = (torch.randn(latent.shape, generator=self._g_context, device=self.device)
                 if self.context_noise else None)
        if self.context_noise:
            self._ctx_noise = torch.cat([self._ctx_noise, ctx_n], dim=1)
        self._extend_cache(
            latent, act, pos_new, noise=ctx_n, state_cond=state_cond,
            spatial_state=spatial_state, spatial_mask=spatial_mask)
        if self.latents.shape[1] > self.context_frames:
            self.latents = self.latents[:, 1:]
            self.actions = self.actions[:, 1:]
            if self.state_conditions is not None:
                self.state_conditions = self.state_conditions[:, 1:]
            if self.spatial_state_conditions is not None:
                self.spatial_state_conditions = self.spatial_state_conditions[:, 1:]
                self.spatial_masks = self.spatial_masks[:, 1:]
            if self.context_noise:
                self._ctx_noise = self._ctx_noise[:, 1:]
            self.pos_base += 1
            if self.window_mode == "exact":
                self._prefill()
            else:
                for cache in self.caches:
                    cache.drop_oldest()
        if (self.recache_every > 0 and self.window_mode == "stream"
                and self.frames_generated > 0
                and (self.frames_generated + 1) % self.recache_every == 0):
            self._prefill()
            self._recache_events += 1
        self.frames_generated += 1
        if self.device.type == "mps":
            torch.mps.synchronize()
        frame = self._decode(latent)
        seconds = time.time() - t0
        return {"frame": frame, "seconds": round(seconds, 2),
                "seconds_raw": seconds, "context_len": self.latents.shape[1],
                "n": self.frames_generated, "replay": True}


def _mod(x, shift, scale):
    while shift.dim() < x.dim():
        shift, scale = shift.unsqueeze(-2), scale.unsqueeze(-2)
    return x * (1 + scale) + shift


def _gate(x, g):
    while g.dim() < x.dim():
        g = g.unsqueeze(-2)
    return g * x


# ------------------------------------------------------------------ selftest
@torch.no_grad()
def selftest():
    """缓存单帧路径 vs 官方整序列前向:同输入下 v 预测应逐位一致(fp32 ~1e-5)。"""
    eng = OasisEngine(context_frames=8, ddim_steps=4)
    dev = eng.device
    torch.manual_seed(0)
    T = 5
    lat = torch.randn(1, T, 16, 18, 32, device=dev) * 0.5
    acts = torch.randn(1, T, 25, device=dev) * 0.1
    t_noise = 500

    # 官方路径:整序列前向,上下文 t=14,末帧 t=500
    t_full = torch.full((1, T), STABILIZATION - 1, dtype=torch.long, device=dev)
    t_full[0, -1] = t_noise
    v_ref = eng.model(lat, t_full, acts)[:, -1:]

    # 缓存路径:prefill 前 T-1 帧,再单帧 step
    eng.latents, eng.actions, eng.pos_base = lat[:, :-1], acts[:, :-1], 0
    eng._prefill()
    v_cached = eng._forward_one(lat[:, -1:], t_noise, acts[:, -1:], T - 1)

    diff = (v_ref - v_cached).abs().max().item()
    rel = diff / v_ref.abs().max().item()
    print(f"[selftest] max abs diff = {diff:.3e}  (rel {rel:.3e})")
    assert diff < 1e-3, "缓存路径与官方前向不一致!"
    print("[selftest] PASS — KV 缓存路径与官方整序列前向数值等价")
    print("[selftest] 覆盖范围:仅 exact 基础 cached single-frame 路径(context_noise=False,"
          "无 memory/reproject/color_anchor)。stream 丢弃、上下文加噪、记忆注入、VAE 回投、"
          "多次滑窗累计误差均不在本测试范围内(审计 E22)。")

    # 速度对比(粗测):整序列 vs 单帧
    import time as _t
    for name, fn in [("full-seq fwd", lambda: eng.model(lat, t_full, acts)),
                     ("cached 1-frame fwd", lambda: eng._forward_one(
                         lat[:, -1:], t_noise, acts[:, -1:], T - 1))]:
        fn()
        torch.mps.synchronize() if dev.type == "mps" else None
        t0 = _t.time()
        for _ in range(3):
            fn()
        torch.mps.synchronize() if dev.type == "mps" else None
        print(f"[selftest] {name}: {(_t.time() - t0) / 3:.3f}s")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
