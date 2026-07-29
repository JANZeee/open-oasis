"""Zero-gated Visual Coupler from State Spine state to frozen OASIS tokens."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from bridge_state import (
    BRIDGE_STATE_SCHEMA_VERSION,
    FIELD_INDEX,
)


# Location is already supplied by the spatial mask and appearance is available
# in the local OASIS token.  Keep only authoritative object properties whose
# visual meaning should transfer across cameras/arenas.  In particular, camera
# pose, projected coordinates, instance ids, hit depth and state_version are
# deliberately excluded: with only one camera height per training fold they are
# nuisance shortcuts rather than evidence about the desired object state.
OBJECT_VISUAL_STATE_FIELDS = (
    "target_block_air",
    "target_block_grass",
    "target_block_dirt",
    "target_block_stone",
    "target_block_wood",
    "target_block_sand",
    "target_present",
    "break_progress",
)
OBJECT_VISUAL_STATE_INDICES = tuple(
    FIELD_INDEX[name] for name in OBJECT_VISUAL_STATE_FIELDS)


class GatedSpatialStateAdapter(nn.Module):
    """Produce a localized residual for DiT patch embeddings.

    `state` is [B,T,state_dim] (or [B,state_dim]); `spatial_mask` is
    [B,T,H,W] (or [B,H,W]). The initial gate is exactly zero, so installing the
    module is bitwise neutral before training.
    """

    def __init__(self, state_dim: int, hidden_size: int, bottleneck: int = 128):
        super().__init__()
        if state_dim < 1 or hidden_size < 1 or bottleneck < 1:
            raise ValueError("adapter dimensions must be positive")
        self.state_dim = int(state_dim)
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.state_net = nn.Sequential(
            nn.LayerNorm(self.state_dim),
            nn.Linear(self.state_dim, self.bottleneck),
            nn.SiLU(),
            nn.Linear(self.bottleneck, self.hidden_size),
        )
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, state: torch.Tensor, spatial_mask: torch.Tensor) -> torch.Tensor:
        if state.ndim == 2:
            state = state[:, None]
        if spatial_mask.ndim == 3:
            spatial_mask = spatial_mask[:, None]
        if state.ndim != 3 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected state [B,T,{self.state_dim}], got {tuple(state.shape)}"
            )
        if spatial_mask.ndim != 4 or spatial_mask.shape[:2] != state.shape[:2]:
            raise ValueError(
                "expected spatial_mask [B,T,H,W] aligned with state, got "
                f"{tuple(spatial_mask.shape)} vs {tuple(state.shape)}"
            )
        if not torch.isfinite(state).all() or not torch.isfinite(spatial_mask).all():
            raise ValueError("state and spatial_mask must be finite")
        if torch.any(spatial_mask < 0) or torch.any(spatial_mask > 1):
            raise ValueError("spatial_mask values must be in [0,1]")
        vector = self.state_net(state)
        mask = spatial_mask.to(device=vector.device, dtype=vector.dtype)
        return torch.tanh(self.gate) * mask[..., None] * vector[:, :, None, None, :]


class TokenAwareSpatialStateAdapter(nn.Module):
    """Low-rank BridgeState modulation of the current local OASIS tokens.

    Unlike :class:`GatedSpatialStateAdapter`, the residual depends on both the
    authoritative state and the token being edited.  This lets a single small
    Adapter learn a content-dependent operation such as removing different
    block materials while the frozen OASIS layers provide scene context.
    """

    def __init__(self, state_dim: int, hidden_size: int, *,
                 state_bottleneck: int = 128, token_bottleneck: int = 64,
                 state_feature_indices: tuple[int, ...] | None = None):
        super().__init__()
        if min(state_dim, hidden_size, state_bottleneck, token_bottleneck) < 1:
            raise ValueError("adapter dimensions must be positive")
        self.state_dim = int(state_dim)
        self.hidden_size = int(hidden_size)
        self.state_bottleneck = int(state_bottleneck)
        self.token_bottleneck = int(token_bottleneck)
        if state_feature_indices is None:
            state_feature_indices = tuple(range(self.state_dim))
        state_feature_indices = tuple(int(index) for index in state_feature_indices)
        if (not state_feature_indices
                or len(state_feature_indices) != len(set(state_feature_indices))
                or any(index < 0 or index >= self.state_dim
                       for index in state_feature_indices)):
            raise ValueError("state_feature_indices must be unique in-range indices")
        self.state_feature_indices = state_feature_indices
        self.register_buffer(
            "_state_feature_index",
            torch.tensor(state_feature_indices, dtype=torch.long),
            persistent=False)
        active_state_dim = len(state_feature_indices)
        self.state_net = nn.Sequential(
            nn.LayerNorm(active_state_dim),
            nn.Linear(active_state_dim, self.state_bottleneck),
            nn.SiLU(),
            nn.Linear(self.state_bottleneck, 2 * self.token_bottleneck),
        )
        self.token_norm = nn.LayerNorm(self.hidden_size)
        self.token_down = nn.Linear(
            self.hidden_size, self.token_bottleneck, bias=False)
        self.token_up = nn.Linear(
            self.token_bottleneck, self.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens: torch.Tensor, state: torch.Tensor,
                spatial_mask: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 5 or tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                "expected tokens [B,T,H,W,hidden_size], got "
                f"{tuple(tokens.shape)}")
        if state.ndim == 2:
            state = state[:, None]
        if spatial_mask.ndim == 3:
            spatial_mask = spatial_mask[:, None]
        if state.ndim != 3 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected state [B,T,{self.state_dim}], got {tuple(state.shape)}")
        if tokens.shape[:2] != state.shape[:2]:
            raise ValueError("tokens and state batch/time dimensions must match")
        if spatial_mask.ndim != 4 or spatial_mask.shape != tokens.shape[:4]:
            raise ValueError(
                "spatial_mask must match token [B,T,H,W] dimensions, got "
                f"{tuple(spatial_mask.shape)} vs {tuple(tokens.shape[:4])}")
        if (not torch.isfinite(tokens).all() or not torch.isfinite(state).all()
                or not torch.isfinite(spatial_mask).all()):
            raise ValueError("tokens, state and spatial_mask must be finite")
        if torch.any(spatial_mask < 0) or torch.any(spatial_mask > 1):
            raise ValueError("spatial_mask values must be in [0,1]")

        active_state = torch.index_select(
            state, dim=-1, index=self._state_feature_index)
        scale, shift = self.state_net(active_state).chunk(2, dim=-1)
        scale = torch.tanh(scale)[:, :, None, None, :]
        shift = torch.tanh(shift)[:, :, None, None, :]
        local = self.token_down(self.token_norm(tokens))
        # Subtract the unconditioned path so the learned residual represents a
        # state-dependent transformation rather than a second token MLP.
        conditioned = F.silu(local * (1.0 + scale) + shift) - F.silu(local)
        residual = self.token_up(conditioned)
        mask = spatial_mask.to(device=residual.device, dtype=residual.dtype)
        return torch.tanh(self.gate) * mask[..., None] * residual


class TokenMixingInvariantSpatialStateAdapter(TokenAwareSpatialStateAdapter):
    """Invariant v4 Adapter with one-token spatial context.

    The v3 Adapter transforms each patch independently.  This variant mixes a
    3x3 neighborhood in the low-rank token bottleneck before applying the same
    authoritative-state FiLM modulation.  It may therefore read surrounding
    ground/context while the returned residual remains strictly confined to
    ``spatial_mask``.  OASIS and its patch embeddings remain frozen.
    """

    def __init__(self, state_dim: int, hidden_size: int, *,
                 state_bottleneck: int = 128, token_bottleneck: int = 64,
                 state_feature_indices: tuple[int, ...] = (
                     OBJECT_VISUAL_STATE_INDICES),
                 mixer_kernel_size: int = 3):
        if mixer_kernel_size not in {3, 5}:
            raise ValueError("mixer_kernel_size must be 3 or 5")
        super().__init__(
            state_dim, hidden_size,
            state_bottleneck=state_bottleneck,
            token_bottleneck=token_bottleneck,
            state_feature_indices=state_feature_indices)
        self.mixer_kernel_size = int(mixer_kernel_size)
        self.spatial_depthwise = nn.Conv2d(
            self.token_bottleneck, self.token_bottleneck,
            kernel_size=self.mixer_kernel_size,
            padding=self.mixer_kernel_size // 2,
            groups=self.token_bottleneck,
            bias=False)
        self.spatial_pointwise = nn.Conv2d(
            self.token_bottleneck, self.token_bottleneck,
            kernel_size=1, bias=False)
        # The v4 mixer is a residual branch.  Start it at exactly zero so a v3
        # checkpoint can be transplanted without changing its output at any
        # gate value; training can then add spatial context only when useful.
        nn.init.zeros_(self.spatial_pointwise.weight)

    def mix_token_context(
            self, local_channels: torch.Tensor,
            spatial_mask_channels: torch.Tensor) -> torch.Tensor:
        del spatial_mask_channels
        return local_channels + self.spatial_pointwise(
            F.silu(self.spatial_depthwise(local_channels)))

    def forward(self, tokens: torch.Tensor, state: torch.Tensor,
                spatial_mask: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 5 or tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                "expected tokens [B,T,H,W,hidden_size], got "
                f"{tuple(tokens.shape)}")
        if state.ndim == 2:
            state = state[:, None]
        if spatial_mask.ndim == 3:
            spatial_mask = spatial_mask[:, None]
        if state.ndim != 3 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected state [B,T,{self.state_dim}], got {tuple(state.shape)}")
        if tokens.shape[:2] != state.shape[:2]:
            raise ValueError("tokens and state batch/time dimensions must match")
        if spatial_mask.ndim != 4 or spatial_mask.shape != tokens.shape[:4]:
            raise ValueError(
                "spatial_mask must match token [B,T,H,W] dimensions, got "
                f"{tuple(spatial_mask.shape)} vs {tuple(tokens.shape[:4])}")
        if (not torch.isfinite(tokens).all() or not torch.isfinite(state).all()
                or not torch.isfinite(spatial_mask).all()):
            raise ValueError("tokens, state and spatial_mask must be finite")
        if torch.any(spatial_mask < 0) or torch.any(spatial_mask > 1):
            raise ValueError("spatial_mask values must be in [0,1]")

        active_state = torch.index_select(
            state, dim=-1, index=self._state_feature_index)
        scale, shift = self.state_net(active_state).chunk(2, dim=-1)
        scale = torch.tanh(scale)[:, :, None, None, :]
        shift = torch.tanh(shift)[:, :, None, None, :]
        local = self.token_down(self.token_norm(tokens))
        batch, time, height, width, channels = local.shape
        local_channels = local.permute(0, 1, 4, 2, 3).reshape(
            batch * time, channels, height, width)
        mask_channels = spatial_mask.reshape(
            batch * time, 1, height, width).to(
                device=local_channels.device, dtype=local_channels.dtype)
        mixed_channels = self.mix_token_context(
            local_channels, mask_channels)
        mixed = mixed_channels.reshape(
            batch, time, channels, height, width).permute(0, 1, 3, 4, 2)
        conditioned = (
            F.silu(mixed * (1.0 + scale) + shift) - F.silu(mixed))
        residual = self.token_up(conditioned)
        mask = spatial_mask.to(device=residual.device, dtype=residual.dtype)
        return torch.tanh(self.gate) * mask[..., None] * residual


class MaskAwareTokenMixingInvariantSpatialStateAdapter(
        TokenMixingInvariantSpatialStateAdapter):
    """v5 Adapter that supplies an explicit unoccluded scene candidate.

    The learned v4 mixer sees the occluding object and the surrounding scene in
    the same feature map.  This branch instead forms a normalized local average
    from ``1 - spatial_mask`` only, so fully covered object tokens cannot leak
    into the background candidate.  A zero-initialized 1x1 projection makes a
    v3/v4 warm start exactly unchanged until training uses this information.
    The final residual is still written only inside the authoritative mask.
    """

    def __init__(self, state_dim: int, hidden_size: int, *,
                 state_bottleneck: int = 128, token_bottleneck: int = 64,
                 state_feature_indices: tuple[int, ...] = (
                     OBJECT_VISUAL_STATE_INDICES),
                 mixer_kernel_size: int = 5,
                 context_kernel_size: int = 5):
        if context_kernel_size != 5:
            raise ValueError("mask-aware context kernel is fixed at 5")
        super().__init__(
            state_dim, hidden_size,
            state_bottleneck=state_bottleneck,
            token_bottleneck=token_bottleneck,
            state_feature_indices=state_feature_indices,
            mixer_kernel_size=mixer_kernel_size)
        self.context_kernel_size = int(context_kernel_size)
        self.context_pointwise = nn.Conv2d(
            self.token_bottleneck, self.token_bottleneck,
            kernel_size=1, bias=False)
        nn.init.zeros_(self.context_pointwise.weight)

    def mix_token_context(
            self, local_channels: torch.Tensor,
            spatial_mask_channels: torch.Tensor) -> torch.Tensor:
        mixed = super().mix_token_context(
            local_channels, spatial_mask_channels)
        visibility = 1.0 - spatial_mask_channels
        radius = self.context_kernel_size // 2
        numerator = F.avg_pool2d(
            local_channels * visibility,
            kernel_size=self.context_kernel_size, stride=1, padding=radius)
        denominator = F.avg_pool2d(
            visibility,
            kernel_size=self.context_kernel_size, stride=1, padding=radius)
        scene_context = numerator / denominator.clamp_min(1.0e-6)
        scene_context = torch.where(
            denominator > 0.0, scene_context, torch.zeros_like(scene_context))
        return mixed + self.context_pointwise(
            F.silu(scene_context - local_channels))


class RowwiseSceneCompletionVisualCoupler(
        MaskAwareTokenMixingInvariantSpatialStateAdapter):
    """v6 fixed-scene completion branch for authoritative destruction.

    In the flat f02 scene, the unoccluded background is horizontally
    stationary within each token row.  When State Spine marks the object as
    destroyed, this branch reads only visible left/right tokens from that row
    and moves masked token embeddings toward their normalized scene candidate.
    Intact state, zero mask, zero main gate, or zero completion gate is exactly
    neutral.  The v5 path and all frozen OASIS weights remain unchanged.
    """

    def __init__(self, *args, row_context_width: int = 5, **kwargs):
        if row_context_width != 5:
            raise ValueError("row-wise context width is fixed at 5")
        super().__init__(*args, **kwargs)
        self.row_context_width = int(row_context_width)
        self.completion_gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens: torch.Tensor, state: torch.Tensor,
                spatial_mask: torch.Tensor) -> torch.Tensor:
        base = super().forward(tokens, state, spatial_mask)
        if state.ndim == 2:
            state = state[:, None]
        if spatial_mask.ndim == 3:
            spatial_mask = spatial_mask[:, None]
        batch, time, height, width, channels = tokens.shape
        token_channels = tokens.permute(0, 1, 4, 2, 3).reshape(
            batch * time, channels, height, width)
        visibility = (1.0 - spatial_mask).reshape(
            batch * time, 1, height, width).to(
                device=tokens.device, dtype=tokens.dtype)
        radius = self.row_context_width // 2
        numerator = F.avg_pool2d(
            token_channels * visibility,
            kernel_size=(1, self.row_context_width), stride=1,
            padding=(0, radius))
        denominator = F.avg_pool2d(
            visibility, kernel_size=(1, self.row_context_width), stride=1,
            padding=(0, radius))
        candidate = numerator / denominator.clamp_min(1.0e-6)
        candidate = torch.where(
            denominator > 0, candidate, torch.zeros_like(candidate))
        completion = (candidate - token_channels).reshape(
            batch, time, channels, height, width).permute(0, 1, 3, 4, 2)
        destroyed = (1.0 - state[..., FIELD_INDEX["target_present"]]).clamp(
            0.0, 1.0)
        mask = spatial_mask.to(device=tokens.device, dtype=tokens.dtype)
        direct = (
            torch.tanh(self.gate) * torch.tanh(self.completion_gate)
            * destroyed[:, :, None, None, None]
            * mask[..., None] * completion)
        return base + direct


class GeometryBoundedSceneConditionedVisualCoupler(nn.Module):
    """v7 scene/reference fusion with a deterministic one-token write bound.

    The module jointly reads current noisy OASIS patch tokens, a
    State-Spine-selected aligned reference, visible scene context,
    authoritative object fields and explicit pose features.  The learned
    residual is multiplied by ``support_mask`` last, so learned weights cannot
    write outside the projected object plus its declared one-token ring.
    """

    def __init__(
            self, state_dim: int, hidden_size: int, *,
            state_bottleneck: int = 128, token_bottleneck: int = 64,
            pose_dim: int = 6,
            state_feature_indices: tuple[int, ...] = (
                OBJECT_VISUAL_STATE_INDICES),
            context_kernel_size: int = 5):
        super().__init__()
        if min(
                state_dim, hidden_size, state_bottleneck, token_bottleneck,
                pose_dim) < 1:
            raise ValueError("v7 Visual Coupler dimensions must be positive")
        if context_kernel_size != 5:
            raise ValueError("v7 scene context kernel is fixed at 5")
        state_feature_indices = tuple(
            int(index) for index in state_feature_indices)
        if (not state_feature_indices
                or len(state_feature_indices) != len(
                    set(state_feature_indices))
                or any(index < 0 or index >= state_dim
                       for index in state_feature_indices)):
            raise ValueError(
                "state_feature_indices must be unique in-range indices")
        self.state_dim = int(state_dim)
        self.hidden_size = int(hidden_size)
        self.state_bottleneck = int(state_bottleneck)
        self.token_bottleneck = int(token_bottleneck)
        self.pose_dim = int(pose_dim)
        self.state_feature_indices = state_feature_indices
        self.context_kernel_size = int(context_kernel_size)
        self.register_buffer(
            "_state_feature_index",
            torch.tensor(state_feature_indices, dtype=torch.long),
            persistent=False)

        self.scene_norm = nn.LayerNorm(
            self.hidden_size, elementwise_affine=False)
        self.reference_norm = nn.LayerNorm(
            self.hidden_size, elementwise_affine=False)
        self.scene_down = nn.Linear(
            self.hidden_size, self.token_bottleneck, bias=False)
        self.reference_down = nn.Linear(
            self.hidden_size, self.token_bottleneck, bias=False)
        self.context_depthwise = nn.Conv2d(
            self.token_bottleneck, self.token_bottleneck,
            kernel_size=self.context_kernel_size,
            padding=self.context_kernel_size // 2,
            groups=self.token_bottleneck,
            bias=False)
        self.context_pointwise = nn.Conv2d(
            self.token_bottleneck, self.token_bottleneck,
            kernel_size=1, bias=False)
        self.fusion = nn.Sequential(
            nn.Linear(3 * self.token_bottleneck, self.token_bottleneck),
            nn.SiLU(),
            nn.Linear(self.token_bottleneck, self.token_bottleneck),
        )
        active_condition_dim = len(state_feature_indices) + self.pose_dim
        self.condition = nn.Sequential(
            nn.Linear(active_condition_dim, self.state_bottleneck),
            nn.SiLU(),
            nn.Linear(
                self.state_bottleneck,
                2 * self.token_bottleneck + 1),
        )
        self.token_up = nn.Linear(
            self.token_bottleneck, self.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
            self, tokens: torch.Tensor, state: torch.Tensor,
            spatial_mask: torch.Tensor, reference_tokens: torch.Tensor,
            pose_features: torch.Tensor,
            support_mask: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 5 or tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                "expected tokens [B,T,H,W,hidden_size], got "
                f"{tuple(tokens.shape)}")
        if reference_tokens.shape != tokens.shape:
            raise ValueError(
                "reference_tokens must match current tokens, got "
                f"{tuple(reference_tokens.shape)} vs {tuple(tokens.shape)}")
        if state.ndim == 2:
            state = state[:, None]
        if pose_features.ndim == 2:
            pose_features = pose_features[:, None]
        if spatial_mask.ndim == 3:
            spatial_mask = spatial_mask[:, None]
        if support_mask.ndim == 3:
            support_mask = support_mask[:, None]
        if state.shape != (*tokens.shape[:2], self.state_dim):
            raise ValueError(
                f"expected state [B,T,{self.state_dim}], got "
                f"{tuple(state.shape)}")
        if pose_features.shape != (*tokens.shape[:2], self.pose_dim):
            raise ValueError(
                f"expected pose [B,T,{self.pose_dim}], got "
                f"{tuple(pose_features.shape)}")
        if spatial_mask.shape != tokens.shape[:4]:
            raise ValueError("spatial_mask must match token grid")
        if support_mask.shape != tokens.shape[:4]:
            raise ValueError("support_mask must match token grid")
        tensors = (
            tokens, reference_tokens, state, pose_features,
            spatial_mask, support_mask)
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("v7 Visual Coupler inputs must be finite")
        if (torch.any(spatial_mask < 0) or torch.any(spatial_mask > 1)
                or torch.any(support_mask < 0)
                or torch.any(support_mask > 1)):
            raise ValueError("v7 masks must be in [0,1]")
        if torch.any(spatial_mask > support_mask + 1.0e-6):
            raise ValueError("support_mask must contain spatial_mask")

        scene = self.scene_down(self.scene_norm(tokens))
        reference = self.reference_down(
            self.reference_norm(reference_tokens))
        batch, time, height, width, rank = scene.shape
        scene_channels = scene.permute(0, 1, 4, 2, 3).reshape(
            batch * time, rank, height, width)
        visibility = (1.0 - spatial_mask).reshape(
            batch * time, 1, height, width).to(
                device=scene.device, dtype=scene.dtype)
        radius = self.context_kernel_size // 2
        numerator = F.avg_pool2d(
            scene_channels * visibility,
            kernel_size=self.context_kernel_size,
            stride=1, padding=radius)
        denominator = F.avg_pool2d(
            visibility, kernel_size=self.context_kernel_size,
            stride=1, padding=radius)
        context_channels = numerator / denominator.clamp_min(1.0e-6)
        context_channels = torch.where(
            denominator > 0.0, context_channels,
            torch.zeros_like(context_channels))
        context_channels = context_channels + self.context_pointwise(
            F.silu(self.context_depthwise(
                context_channels - scene_channels)))
        context = context_channels.reshape(
            batch, time, rank, height, width).permute(0, 1, 3, 4, 2)

        fused = self.fusion(torch.cat([scene, reference, context], dim=-1))
        active_state = torch.index_select(
            state, dim=-1, index=self._state_feature_index)
        conditioning = self.condition(
            torch.cat([active_state, pose_features], dim=-1))
        scale, shift, coefficient = torch.split(
            conditioning,
            [self.token_bottleneck, self.token_bottleneck, 1],
            dim=-1)
        scale = torch.tanh(scale)[:, :, None, None]
        shift = torch.tanh(shift)[:, :, None, None]
        coefficient = torch.sigmoid(coefficient)[:, :, None, None]
        conditioned = (
            F.silu(fused * (1.0 + scale) + shift) - F.silu(fused))
        residual = self.token_up(conditioned)
        support = support_mask.to(
            device=residual.device, dtype=residual.dtype)
        return (
            torch.tanh(self.gate) * coefficient
            * support[..., None] * residual)


def save_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: GatedSpatialStateAdapter,
    *,
    schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
    extra: dict | None = None,
) -> None:
    torch.save(
        {
            "format": "oasis_spatial_state_adapter_v1",
            "schema_version": int(schema_version),
            "state_dim": adapter.state_dim,
            "hidden_size": adapter.hidden_size,
            "bottleneck": adapter.bottleneck,
            "state_dict": adapter.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: GatedSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "schema_version",
        "state_dim",
        "hidden_size",
        "bottleneck",
        "state_dict",
        "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid spatial adapter checkpoint structure")
    expected = {
        "format": "oasis_spatial_state_adapter_v1",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "bottleneck": adapter.bottleneck,
    }
    for key, value in expected.items():
        if payload[key] != value:
            raise ValueError(
                f"spatial adapter checkpoint {key} mismatch: {payload[key]} != {value}"
            )
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def save_token_aware_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenAwareSpatialStateAdapter,
    *,
    schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
    extra: dict | None = None,
) -> None:
    if adapter.state_feature_indices != tuple(range(adapter.state_dim)):
        raise ValueError(
            "v2 checkpoint format requires all BridgeState fields; use the "
            "invariant v3 checkpoint writer for a feature-selected Adapter")
    torch.save(
        {
            "format": "oasis_token_aware_spatial_state_adapter_v2",
            "schema_version": int(schema_version),
            "state_dim": adapter.state_dim,
            "hidden_size": adapter.hidden_size,
            "state_bottleneck": adapter.state_bottleneck,
            "token_bottleneck": adapter.token_bottleneck,
            "state_dict": adapter.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_token_aware_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenAwareSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "schema_version",
        "state_dim",
        "hidden_size",
        "state_bottleneck",
        "token_bottleneck",
        "state_dict",
        "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid token-aware spatial adapter checkpoint structure")
    expected = {
        "format": "oasis_token_aware_spatial_state_adapter_v2",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
    }
    for key, value in expected.items():
        if payload[key] != value:
            raise ValueError(
                f"token-aware spatial adapter checkpoint {key} mismatch: "
                f"{payload[key]} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def save_token_aware_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenAwareSpatialStateAdapter,
    *,
    schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
    extra: dict | None = None,
) -> None:
    torch.save(
        {
            "format": "oasis_token_aware_invariant_spatial_state_adapter_v3",
            "schema_version": int(schema_version),
            "state_dim": adapter.state_dim,
            "hidden_size": adapter.hidden_size,
            "state_bottleneck": adapter.state_bottleneck,
            "token_bottleneck": adapter.token_bottleneck,
            "state_feature_indices": adapter.state_feature_indices,
            "state_dict": adapter.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_token_aware_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenAwareSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "schema_version",
        "state_dim",
        "hidden_size",
        "state_bottleneck",
        "token_bottleneck",
        "state_feature_indices",
        "state_dict",
        "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid token-aware invariant Adapter checkpoint structure")
    expected = {
        "format": "oasis_token_aware_invariant_spatial_state_adapter_v3",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
    }
    for key, value in expected.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != value:
            raise ValueError(
                f"token-aware invariant Adapter checkpoint {key} mismatch: "
                f"{actual} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def warmstart_token_mixing_invariant_from_v3_checkpoint(
    path: str | Path,
    adapter: TokenMixingInvariantSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    """Transplant a v3 Adapter into v4 with exactly equivalent initial output."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "schema_version",
        "state_dim",
        "hidden_size",
        "state_bottleneck",
        "token_bottleneck",
        "state_feature_indices",
        "state_dict",
        "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid v3 warm-start checkpoint structure")
    expected = {
        "format": "oasis_token_aware_invariant_spatial_state_adapter_v3",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
    }
    for key, value in expected.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != value:
            raise ValueError(
                f"v3 warm-start checkpoint {key} mismatch: {actual} != {value}")
    result = adapter.load_state_dict(payload["state_dict"], strict=False)
    expected_missing = {
        "spatial_depthwise.weight",
        "spatial_pointwise.weight",
    }
    if isinstance(adapter, MaskAwareTokenMixingInvariantSpatialStateAdapter):
        expected_missing.add("context_pointwise.weight")
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise ValueError(
            "v3 warm-start state keys mismatch: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    if torch.count_nonzero(adapter.spatial_pointwise.weight).item() != 0:
        raise AssertionError("v4 residual mixer must remain zero after v3 warm-start")
    if (isinstance(adapter, MaskAwareTokenMixingInvariantSpatialStateAdapter)
            and torch.count_nonzero(adapter.context_pointwise.weight).item() != 0):
        raise AssertionError(
            "v5 visible-context residual must remain zero after v3 warm-start")
    return payload


def save_token_mixing_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenMixingInvariantSpatialStateAdapter,
    *,
    schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
    extra: dict | None = None,
) -> None:
    torch.save(
        {
            "format": "oasis_token_mixing_invariant_spatial_state_adapter_v4",
            "schema_version": int(schema_version),
            "state_dim": adapter.state_dim,
            "hidden_size": adapter.hidden_size,
            "state_bottleneck": adapter.state_bottleneck,
            "token_bottleneck": adapter.token_bottleneck,
            "state_feature_indices": adapter.state_feature_indices,
            "mixer_kernel_size": adapter.mixer_kernel_size,
            "state_dict": adapter.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_token_mixing_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: TokenMixingInvariantSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format",
        "schema_version",
        "state_dim",
        "hidden_size",
        "state_bottleneck",
        "token_bottleneck",
        "state_feature_indices",
        "mixer_kernel_size",
        "state_dict",
        "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid token-mixing invariant Adapter checkpoint structure")
    expected = {
        "format": "oasis_token_mixing_invariant_spatial_state_adapter_v4",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
        "mixer_kernel_size": adapter.mixer_kernel_size,
    }
    for key, value in expected.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != value:
            raise ValueError(
                f"token-mixing invariant Adapter checkpoint {key} mismatch: "
                f"{actual} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def save_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: MaskAwareTokenMixingInvariantSpatialStateAdapter,
    *,
    schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
    extra: dict | None = None,
) -> None:
    torch.save(
        {
            "format": "oasis_mask_aware_token_mixing_invariant_spatial_state_adapter_v5",
            "schema_version": int(schema_version),
            "state_dim": adapter.state_dim,
            "hidden_size": adapter.hidden_size,
            "state_bottleneck": adapter.state_bottleneck,
            "token_bottleneck": adapter.token_bottleneck,
            "state_feature_indices": adapter.state_feature_indices,
            "mixer_kernel_size": adapter.mixer_kernel_size,
            "context_kernel_size": adapter.context_kernel_size,
            "state_dict": adapter.state_dict(),
            "extra": dict(extra or {}),
        },
        path,
    )


def load_mask_aware_token_mixing_invariant_spatial_adapter_checkpoint(
    path: str | Path,
    adapter: MaskAwareTokenMixingInvariantSpatialStateAdapter,
    *,
    expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format", "schema_version", "state_dim", "hidden_size",
        "state_bottleneck", "token_bottleneck", "state_feature_indices",
        "mixer_kernel_size", "context_kernel_size", "state_dict", "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid mask-aware token-mixing Adapter checkpoint structure")
    expected = {
        "format": "oasis_mask_aware_token_mixing_invariant_spatial_state_adapter_v5",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
        "mixer_kernel_size": adapter.mixer_kernel_size,
        "context_kernel_size": adapter.context_kernel_size,
    }
    for key, value in expected.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != value:
            raise ValueError(
                f"mask-aware token-mixing Adapter {key} mismatch: "
                f"{actual} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def warmstart_rowwise_scene_completion_from_v5_checkpoint(
        path: str | Path, adapter: RowwiseSceneCompletionVisualCoupler) -> dict:
    """Restore v5 exactly while leaving the new completion gate at zero."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != (
            "oasis_mask_aware_token_mixing_invariant_spatial_state_adapter_v5"):
        raise ValueError("row-wise completion warm-start requires a v5 checkpoint")
    result = adapter.load_state_dict(payload["state_dict"], strict=False)
    if result.missing_keys != ["completion_gate"] or result.unexpected_keys:
        raise ValueError(
            "v5-to-v6 warm-start mismatch: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    if torch.count_nonzero(adapter.completion_gate):
        raise AssertionError("completion gate warm-start must be zero")
    return payload


def save_rowwise_scene_completion_visual_coupler_checkpoint(
        path: str | Path, adapter: RowwiseSceneCompletionVisualCoupler, *,
        schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
        extra: dict | None = None) -> None:
    torch.save({
        "format": "oasis_rowwise_scene_completion_visual_coupler_v6",
        "schema_version": int(schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
        "mixer_kernel_size": adapter.mixer_kernel_size,
        "context_kernel_size": adapter.context_kernel_size,
        "row_context_width": adapter.row_context_width,
        "state_dict": adapter.state_dict(),
        "extra": dict(extra or {}),
    }, path)


def load_rowwise_scene_completion_visual_coupler_checkpoint(
        path: str | Path, adapter: RowwiseSceneCompletionVisualCoupler, *,
        expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format", "schema_version", "state_dim", "hidden_size",
        "state_bottleneck", "token_bottleneck", "state_feature_indices",
        "mixer_kernel_size", "context_kernel_size", "row_context_width",
        "state_dict", "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid row-wise Visual Coupler checkpoint structure")
    expected = {
        "format": "oasis_rowwise_scene_completion_visual_coupler_v6",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "state_feature_indices": adapter.state_feature_indices,
        "mixer_kernel_size": adapter.mixer_kernel_size,
        "context_kernel_size": adapter.context_kernel_size,
        "row_context_width": adapter.row_context_width,
    }
    for key, value in expected.items():
        actual = tuple(payload[key]) if key == "state_feature_indices" else payload[key]
        if actual != value:
            raise ValueError(
                f"row-wise Visual Coupler {key} mismatch: {actual} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload


def save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
        path: str | Path,
        adapter: GeometryBoundedSceneConditionedVisualCoupler, *,
        schema_version: int = BRIDGE_STATE_SCHEMA_VERSION,
        extra: dict | None = None) -> None:
    torch.save({
        "format": (
            "oasis_geometry_bounded_scene_conditioned_visual_coupler_v7"),
        "schema_version": int(schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "pose_dim": adapter.pose_dim,
        "state_feature_indices": adapter.state_feature_indices,
        "context_kernel_size": adapter.context_kernel_size,
        "state_dict": adapter.state_dict(),
        "extra": dict(extra or {}),
    }, path)


def load_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
        path: str | Path,
        adapter: GeometryBoundedSceneConditionedVisualCoupler, *,
        expected_schema_version: int = BRIDGE_STATE_SCHEMA_VERSION) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format", "schema_version", "state_dim", "hidden_size",
        "state_bottleneck", "token_bottleneck", "pose_dim",
        "state_feature_indices", "context_kernel_size", "state_dict", "extra",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid v7 Visual Coupler checkpoint structure")
    expected = {
        "format": (
            "oasis_geometry_bounded_scene_conditioned_visual_coupler_v7"),
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "state_bottleneck": adapter.state_bottleneck,
        "token_bottleneck": adapter.token_bottleneck,
        "pose_dim": adapter.pose_dim,
        "state_feature_indices": adapter.state_feature_indices,
        "context_kernel_size": adapter.context_kernel_size,
    }
    for key, expected_value in expected.items():
        actual = (
            tuple(payload[key])
            if key == "state_feature_indices" else payload[key])
        if actual != expected_value:
            raise ValueError(
                f"v7 Visual Coupler {key} mismatch: "
                f"{actual} != {expected_value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload
