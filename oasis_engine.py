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
from pathlib import Path

import torch
from einops import rearrange
from torch.nn import functional as F

from dit import DiT_models
from utils import ACTION_KEYS, sigmoid_beta_schedule, load_prompt
from vae import VAE_models

ROOT = Path(__file__).resolve().parent
KEY_IDX = {k: i for i, k in enumerate(ACTION_KEYS)}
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
        self.reproject_smooth = False # 每帧半强度均摊 reproject(消周期抖动)
        self.reproject_beta = 0.5     # 均摊比例(≈1/reproject_every)
        self._mem_lat = None          # [N,16,18,32] 历史干净 latent
        self._mem_pose = None         # [N,3] (x, z, yaw_deg)
        self._cam = None              # 当前相机 (x, z, yaw_deg, pitch_deg)
        # 光流驱动位姿:yaw/pitch 由画面实测转动积分,而非动作×常数(见文件头注释)。
        # flow_pose=False 时退回旧的常数航位推算(对照用)。
        self.flow_pose = True
        self.fov_deg = DEFAULT_FOV_DEG
        self._prev_gray = None        # 上一帧灰度图(光流测转动用)
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

        print(f"[engine] loading DiT-S/2 + VAE ({self.device}, fp32, "
              f"ctx={context_frames}, ddim={ddim_steps}, window={window_mode})…")
        self.model = DiT_models["DiT-S/2"]()
        self.model.load_state_dict(torch.load(ROOT / oasis_ckpt, weights_only=True,
                                              map_location="cpu"), strict=False)
        self.model = self.model.to(self.device).eval()
        self.vae = VAE_models["vit-l-20-shallow-encoder"]()
        self.vae.load_state_dict(torch.load(ROOT / vae_ckpt, weights_only=True,
                                            map_location="cpu"))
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
        self.pos_base = 0
        self.frames_generated = 0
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
        self._mem_pose = torch.tensor([[0.0, 0.0, 0.0]], device=self.device)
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

    @torch.no_grad()
    def step(self, action_vec):
        """action_vec: [25] -> 生成下一帧,返回 dict(frame, seconds, ...)"""
        t0 = time.time()
        act = action_vec.to(self.device).view(1, 1, -1)
        self.actions = torch.cat([self.actions, act], dim=1)

        # 记忆:积分位姿 + 近重访检索(只在真正回望时付代价,其余帧零开销)
        mem_kv = None
        mem_gain = 1.0
        if self.memory:
            self._integrate_pose(action_vec)
            T_ctx0 = self.latents.shape[1]
            retr = self._retrieve_memory(self.pos_base + T_ctx0)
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
        chunk = torch.clamp(torch.randn(1, 1, *self.latents.shape[-3:], device=self.device),
                            -NOISE_ABS_MAX, NOISE_ABS_MAX)
        x = chunk
        ac = self.alphas_cumprod
        prev_x0, h_prev = None, None  # dpm2m 多步状态
        for idx in reversed(range(1, self.ddim_steps + 1)):
            t_cur = int(self.noise_range[idx].item())
            t_next = int(self.noise_range[idx - 1].item())
            t_next = max(t_next, 0) if idx > 1 else t_next
            v = self._forward_one(x, t_cur, act, pos_new, mem_kv=mem_kv, mem_gain=mem_gain)
            if self.eps_scale != 1.0 and ac[t_cur] > 1e-2:
                # v-param 关系:ε = √(1−ᾱ)·x_t + √ᾱ·v;缩 ε 后重算 x_start。
                # 仅低噪声步应用:高噪声步 ᾱ→0,重算除以 √ᾱ 会把扰动放大数百倍
                eps = (1 - ac[t_cur]).sqrt() * x + ac[t_cur].sqrt() * v
                eps = eps / self.eps_scale
                x_start = (x - (1 - ac[t_cur]).sqrt() * eps) / ac[t_cur].sqrt()
            else:
                x_start = ac[t_cur].sqrt() * x - (1 - ac[t_cur]).sqrt() * v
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

        # reproject:原每 N 帧一次全量校正会造成 N 帧周期抖动(隔帧 VAE 往返+色彩替换)。
        # reproject_smooth=True 时改为「每帧半强度均摊」——每帧都往返但只按 β 混合回,
        # 消除周期锯齿(实测 reproject_every=2 贡献 +3 光流突刺,均摊后消失)。
        do_reproj = (self.reproject_every > 0 and
                     (self.reproject_smooth or
                      (self.frames_generated + 1) % self.reproject_every == 0))
        if do_reproj:
            z = rearrange(x, "b t c h w -> (b t) (h w) c")
            img = self.vae.decode(z / SCALING)  # [1,3,H,W], 值域 ~[-1,1]
            if self.color_anchor > 0 and self._ref_pix_stats is not None:
                rm, rs = self._ref_pix_stats
                m = img.mean(dim=(0, 2, 3), keepdim=True)
                s = img.std(dim=(0, 2, 3), keepdim=True)
                matched = (img - m) / (s + 1e-6) * rs + rm
                img = (1 - self.color_anchor) * img + self.color_anchor * matched
            z2 = self.vae.encode(img).mean * SCALING
            z2 = rearrange(z2, "(b t) (h w) c -> b t c h w", t=1, h=x.shape[-2], w=x.shape[-1])
            if self.reproject_smooth:
                # 每帧只回拉 reproject_beta 比例(1/N 均摊,累积效果≈每 N 帧全量但无周期)
                x = (1 - self.reproject_beta) * x + self.reproject_beta * z2
            else:
                x = z2

        # 帧定稿:并入状态,extend/slide 缓存
        self.latents = torch.cat([self.latents, x], dim=1)
        self._extend_cache(x, act, pos_new)
        # 记忆库追加(干净 latent + 当前位姿);超上限丢最老
        if self.memory:
            self._mem_lat = torch.cat([self._mem_lat, x[0].detach()], dim=0)
            p = torch.tensor([[self._cam[0], self._cam[1], self._cam[2]]], device=self.device)
            self._mem_pose = torch.cat([self._mem_pose, p], dim=0)
            if len(self._mem_lat) > self.mem_max:
                self._mem_lat = self._mem_lat[1:]
                self._mem_pose = self._mem_pose[1:]
        if self.latents.shape[1] > self.context_frames:
            if self.anchor:
                # 保 slot0(真实锚帧),丢第二老;位置重编号为连续 0..T-1,
                # rotary 位置变了必须重 prefill(锚模式固定走 exact 成本)
                self.latents = torch.cat([self.latents[:, :1], self.latents[:, 2:]], dim=1)
                self.actions = torch.cat([self.actions[:, :1], self.actions[:, 2:]], dim=1)
                self.pos_base = 0
                self._prefill()
            else:
                self.latents = self.latents[:, 1:]
                self.actions = self.actions[:, 1:]
                self.pos_base += 1
                if self.window_mode == "exact":
                    self._prefill()
                else:  # stream:直接丢最老的 K/V(近似)
                    for c in self.caches:
                        c.drop_oldest()
        self.frames_generated += 1

        if self.device.type == "mps":
            torch.mps.synchronize()
        frame = self._decode(x)
        # 光流实测转动 → 更新 yaw/pitch(位姿由画面驱动,而非动作×常数)。
        # 用刚生成的这帧与上一帧的光流;下一 step 的记忆检索即用此更新后的朝向。
        if self.memory and self.flow_pose:
            self._update_pose_from_flow(frame, action_vec)
        return {"frame": frame, "seconds": round(time.time() - t0, 2),
                "context_len": self.latents.shape[1],
                "yaw": round(self._cam[2], 1) if self._cam else None,
                "n": self.frames_generated}

    # -------------------------------------------------------------- internals
    def _cond(self, t_scalar, act, T):
        """timestep+action -> 每帧条件向量 c [1, T, D]"""
        m = self.model
        t = torch.full((1, T), t_scalar, dtype=torch.long, device=self.device)
        c = m.t_embedder(rearrange(t, "b t -> (b t)"))
        c = rearrange(c, "(b t) d -> b t d", t=T)
        return c + self.action_scale * m.external_cond(act)

    def _embed(self, x):
        """latent [1,T,16,18,32] -> patch 嵌入 [1,T,9,16,D]"""
        m = self.model
        T = x.shape[1]
        h = m.x_embedder(rearrange(x, "b t c h w -> (b t) c h w"))
        return rearrange(h, "(b t) h w d -> b t h w d", t=T)

    def _block_forward(self, blk, x, c, cache, pos_offset, update_cache,
                       mem=None, record=None, mem_gain=1.0):
        """单个 DiT block,时间注意力接缓存。x: [1,T,H,W,D], pos_offset: 窗口内首帧绝对位置。
        update_cache=True 时把本次的 K/V 追加进缓存(prefill/extend);
        False 时只读缓存(去噪 step,K/V 为 cat(cache, self) 但不落盘)。
        mem=(mem_k,mem_v):WorldMem-lite 记忆帧的已旋转 K/V,拼进注意力(不落盘)。
        record 非空时把本帧旋转后的 (k,v) 追加进去(供记忆帧 K/V 提取复用)。"""
        B, T, H, W, D = x.shape
        s = blk.s_adaLN_modulation(c).chunk(6, dim=-1)
        x = x + _gate(blk.s_attn(_mod(blk.s_norm1(x), s[0], s[1])), s[2])
        x = x + _gate(blk.s_mlp(_mod(blk.s_norm2(x), s[3], s[4])), s[5])

        t6 = blk.t_adaLN_modulation(c).chunk(6, dim=-1)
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
                   mem_kv=None, records=None, mem_gain=1.0):
        m = self.model
        T = x_lat.shape[1]
        x = self._embed(x_lat)
        c = self._cond(t_scalar, act, T)
        for i, (blk, cache) in enumerate(zip(m.blocks, self.caches)):
            x = self._block_forward(blk, x, c, cache, pos_offset, update_cache,
                                    mem=(mem_kv[i] if mem_kv is not None else None),
                                    record=(records[i] if records is not None else None),
                                    mem_gain=mem_gain)
        x = m.final_layer(x, c)
        x = rearrange(x, "b t h w d -> (b t) h w d")
        x = m.unpatchify(x)
        return rearrange(x, "(b t) c h w -> b t c h w", t=T)

    def _mem_kv_for(self, idx, pos_new):
        """算出记忆库第 idx 帧的 per-block 已旋转 K/V(RoPE 位置=pos_new-1)。"""
        mem_lat = self._mem_lat[idx:idx + 1][None]  # [1,1,16,18,32]
        records = [[] for _ in self.caches]
        zero_act = torch.zeros(1, 1, len(ACTION_KEYS), device=self.device)
        self._run_stack(self._stab(mem_lat), self.stab_t, zero_act,
                        max(pos_new - 1, 0), update_cache=False, records=records)
        return [(r[0][0], r[0][1]) for r in records]

    def _retrieve_memory(self, pos_new):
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

        # 锁定复用:上一帧锁的记忆帧若仍在放宽阈值内,继续用它(不换目标→不跳变)
        lock = self._mem_lock_idx
        reuse = (lock is not None and lock < len(cand) and
                 dist[lock] < self.mem_pos_thresh * 1.5 and
                 dyaw[lock] < self.mem_yaw_thresh * 1.5)
        if reuse:
            best = lock
        else:
            ok = (dist < self.mem_pos_thresh) & (dyaw < self.mem_yaw_thresh)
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

    def _stab(self, lat):
        """context_noise 开启时把干净 latent 加噪到 t=stab_t(diffusion forcing 训练分布)"""
        if not self.context_noise:
            return lat
        ac = self.alphas_cumprod[self.stab_t]
        return ac.sqrt() * lat + (1 - ac).sqrt() * torch.randn_like(lat)

    def _prefill(self):
        for c in self.caches:
            c.k = c.v = None
        self._run_stack(self._stab(self.latents), self.stab_t, self.actions,
                        self.pos_base, update_cache=True)

    def _forward_one(self, x_last, t_scalar, act, pos, mem_kv=None, mem_gain=1.0):
        return self._run_stack(x_last, t_scalar, act, pos, update_cache=False,
                               mem_kv=mem_kv, mem_gain=mem_gain)

    def _extend_cache(self, x_new, act, pos):
        self._run_stack(self._stab(x_new), self.stab_t, act, pos, update_cache=True)

    def _decode(self, lat):
        z = rearrange(lat, "b t c h w -> (b t) (h w) c")
        img = (self.vae.decode(z / SCALING) + 1) / 2
        img = rearrange(img, "(b t) c h w -> b t h w c", t=1)
        return (torch.clamp(img, 0, 1)[0, 0] * 255).byte().cpu().numpy()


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
