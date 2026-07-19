"""轻量 yaw 关键帧 latent 记忆，用于短期原路回转。"""
from bisect import bisect_right

import cv2
import numpy as np
import torch

from oasis_engine import DEFAULT_FOV_DEG


def visual_yaw_step(prev_rgb, cur_rgb):
    """用静态世界区域的中位光流估计相邻帧视觉 yaw（度）。"""
    prev = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    cur = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    h, w = prev.shape
    roi = flow[int(h * 0.08):int(h * 0.78), int(w * 0.08):int(w * 0.82), 0]
    return -float(np.median(roi)) / (w / DEFAULT_FOV_DEG)


class YawKeyframeMemory:
    """按累计视觉 yaw 保存稀疏 latent，并在相邻关键帧间线性插值。"""

    def __init__(self, interval=3):
        if interval < 1:
            raise ValueError("keyframe interval must be >= 1")
        self.interval = interval
        self.clear()

    def clear(self):
        self.yaws = []
        self.latents = []
        self.step_degrees = []
        self.steps = 0
        self.base_action_magnitude = 0.0

    def start(self, latent, action_magnitude):
        self.clear()
        self.yaws = [0.0]
        self.latents = [latent.detach().clone()]
        self.base_action_magnitude = abs(float(action_magnitude))

    def record_step(self, delta_deg, latent, force=False):
        if not self.latents:
            raise RuntimeError("memory must be started before recording")
        delta = max(0.0, abs(float(delta_deg)))
        self.step_degrees.append(delta)
        self.steps += 1
        progress = float(sum(self.step_degrees))
        if self.steps % self.interval == 0 or force:
            if progress > self.yaws[-1] + 1e-5:
                self.yaws.append(progress)
                self.latents.append(latent.detach().clone())
            elif force:
                self.latents[-1] = latent.detach().clone()
        return progress

    def finalize(self, latent):
        progress = float(sum(self.step_degrees))
        if not self.yaws or progress > self.yaws[-1] + 1e-5:
            self.yaws.append(progress)
            self.latents.append(latent.detach().clone())
        else:
            self.latents[-1] = latent.detach().clone()
        return progress

    @property
    def max_yaw(self):
        return self.yaws[-1] if self.yaws else 0.0

    @property
    def memory_mb(self):
        return sum(x.numel() * x.element_size() for x in self.latents) / (1024 ** 2)

    @property
    def median_step_deg(self):
        good = [x for x in self.step_degrees if x > 0.02]
        return float(np.median(good)) if good else 0.0

    def step_size_for_action(self, action_magnitude):
        base = max(self.base_action_magnitude, 1e-6)
        return self.median_step_deg * abs(float(action_magnitude)) / base

    def sample(self, target_yaw):
        if not self.latents:
            raise RuntimeError("cannot sample empty memory")
        target = float(np.clip(target_yaw, self.yaws[0], self.yaws[-1]))
        if target <= self.yaws[0]:
            return self.latents[0].clone()
        if target >= self.yaws[-1]:
            return self.latents[-1].clone()
        hi = bisect_right(self.yaws, target)
        lo = hi - 1
        span = max(self.yaws[hi] - self.yaws[lo], 1e-6)
        alpha = (target - self.yaws[lo]) / span
        return torch.lerp(self.latents[lo], self.latents[hi], alpha)
