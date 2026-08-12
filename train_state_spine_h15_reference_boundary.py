#!/usr/bin/env python3
"""Train-only H15 reference-conditioned boundary-residual Visual Coupler.

H15 is deliberately narrower than the historical reference-transport work.
It reads *only* the three accepted real-Minecraft Train-RQ sessions captured
under ``state_spine_boundary_residual_h15_20260811``.  A same-lifecycle,
nearby-yaw source RGB image is pure-yaw warped and VAE encoded as an immutable
local reference.  Frozen OASIS receives the reference only through a noisy
``x_t`` map and a paired two-stream outside lock.  The v7 Visual Coupler then
learns a residual strictly inside the projected target plus one token ring.

The script has no Dev/Test generation or scoring path.  In particular it does
not read any historical H12 evaluation RGB, H15 Dev RGB, or a held-out target.
``--stage all`` performs one 24-update plumbing smoke run and one independent
96-update fixed-budget main run; neither run selects an epoch from Dev.

The two supervised DDIM levels are fixed to t={299,99}.  There is no clean-x0
replacement: the local reference is only inserted as a noise-level-matched
map before each frozen OASIS denoising forward.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

from bridge_state_v2 import (
    FIELD_INDEX_V2,
    STATE_SPINE_V2_DIM,
    STATE_SPINE_V2_SCHEMA_VERSION,
)
from oasis_engine import NOISE_ABS_MAX, SCALING, OasisEngine
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
    save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint,
)
from state_spine_h11_replay import project_session
from trusted_multiview_reference import warp_rgb_pure_yaw
from utils import ACTION_KEYS


ROOT = Path(__file__).resolve().parent
RAW_CAPTURE = ROOT / "outputs/state_spine_h15_boundary_residual_capture"
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h15_reference_boundary_train"
EXPECTED_PROTOCOL = "state_spine_boundary_residual_h15_20260811"
EXPECTED_CAPTURE_STATUS = "PASS_H15_RAW_TRAIN_RQ_AND_DEV_RE_CAPTURE"
TRAIN_SCENE_IDS = (
    "h15_tr_dirt_rq",
    "h15_tr_oak_log_rq",
    "h15_tr_stone_rq",
)
FRAME_SHAPE = (360, 640, 3)
PATCH_SHAPE = (9, 16)
LATENT_SHAPE = (18, 32)
TIMESTEPS = (299, 99)
SMOKE_UPDATES = 24
MAIN_UPDATES = 96
LEARNING_RATE = 5.0e-5
INITIAL_GATE = 0.15
MAX_GRAD_NORM = 1.0
PARAMETER_LIMIT = 1_000_000
SEED = 20260811015
MAP_STRENGTH = 1.0
CAMERA_INDICES = {15, 16}
LOSS_WEIGHTS = {
    "inner_boundary": 1.00,
    "target_roi": 0.35,
    "outer_preserve_to_map": 0.25,
    "residual_norm": 0.02,
}

# These are explicit State Spine V2 semantic fields, copied from the repaired
# H11 V2 selector rather than silently falling back to V1's 64-D indices.
H15_VISUAL_STATE_FIELDS = (
    "target_block_air", "target_block_grass", "target_block_dirt",
    "target_block_stone", "target_block_wood", "target_block_sand",
    "target_present", "break_progress",
    "event_block_damaged", "event_block_destroyed", "event_block_placed",
    "object_visual_intact", "object_visual_destroyed", "object_visual_placed",
    "phase_attack_transition", "phase_placement_transition",
    "placement_support_valid", "placement_slot_selected",
    "placement_inventory_available", "placement_item_matches_target",
)
H15_VISUAL_STATE_INDICES = tuple(
    FIELD_INDEX_V2[name] for name in H15_VISUAL_STATE_FIELDS)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_sha256(module: torch.nn.Module, *, include_gate: bool = True) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if not include_gate and (name == "gate" or name.endswith("_gate")):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def release_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def require_mps() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "H15 fixed-budget training is intentionally restricted to the "
            "local MPS runtime; CPU fallback would change the recorded protocol")


def assert_empty_or_new(path: Path, *, purpose: str) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(
            f"{purpose} output already exists and is nonempty: {path}; "
            "preserve the old run and choose a new --output path")
    path.mkdir(parents=True, exist_ok=True)


def wrap_degrees(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        value = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    if value.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected H15 RGB shape {value.shape}: {path}")
    return value


def exact_rgb_paths(session: Path) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for row in read_jsonl(session / "rgb.jsonl"):
        tick = int(row["latest_tick_index"])
        path = session / str(row["path"])
        if tick in paths or not path.is_file():
            raise RuntimeError(f"invalid H15 RGB index at t{tick}: {session}")
        # Validate dimensions now: training must not accept a resized capture.
        load_rgb(path)
        paths[tick] = path
    return paths


def aggregate_controller_action(
        raw_ticks: list[dict[str, Any]], source_tick: int,
        query_tick: int) -> torch.Tensor:
    """Aggregate only the causal source->query controller interval."""
    if not 0 <= source_tick < query_tick < len(raw_ticks):
        raise ValueError("invalid H15 source/query action interval")
    action = np.zeros(len(ACTION_KEYS), dtype=np.float32)
    rows = raw_ticks[source_tick + 1:query_tick + 1]
    if len(rows) != query_tick - source_tick:
        raise RuntimeError("truncated H15 action interval")
    for row in rows:
        value = np.asarray(row.get("controller_action_25d"), dtype=np.float32)
        if value.shape != (len(ACTION_KEYS),) or not np.isfinite(value).all():
            raise RuntimeError("invalid H15 controller action")
        for index in range(len(ACTION_KEYS)):
            if index in CAMERA_INDICES:
                action[index] += value[index]
            else:
                action[index] = max(action[index], value[index])
    expected_pitch = sum(
        float(row["camera_command"]["pitch_delta_deg"]) for row in rows) / 40.0
    expected_yaw = sum(
        float(row["camera_command"]["yaw_delta_deg"]) for row in rows) / 40.0
    if not (
            np.isclose(action[15], expected_pitch, atol=1.0e-6)
            and np.isclose(action[16], expected_yaw, atol=1.0e-6)):
        raise RuntimeError("H15 controller action disagrees with camera commands")
    return torch.from_numpy(action)


def source_plan() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return exactly the accepted Train-RQ metadata; never open Dev sessions."""
    plan = read_json(RAW_CAPTURE / "plan.json")
    report = read_json(RAW_CAPTURE / "report.json")
    if (plan.get("protocol") != EXPECTED_PROTOCOL
            or plan.get("status") != EXPECTED_CAPTURE_STATUS
            or report.get("status") != EXPECTED_CAPTURE_STATUS):
        raise RuntimeError("H15 raw capture plan/report is not accepted")
    boundary = plan.get("information_boundary", {})
    if any(boundary.get(key) is not False for key in (
            "h12_sessions_accessed", "test_accessed", "oasis_or_vae_called",
            "visual_coupler_training_performed", "latent_cache_built")):
        raise RuntimeError("H15 raw capture information boundary changed")
    episodes = [
        row for row in plan.get("episodes", [])
        if row.get("split") == "train" and row.get("capture_role") == "train"
    ]
    if len(episodes) != len(TRAIN_SCENE_IDS):
        raise RuntimeError("H15 requires exactly three Train-RQ sessions")
    if tuple(sorted(row.get("scene_id") for row in episodes)) != tuple(sorted(TRAIN_SCENE_IDS)):
        raise RuntimeError("H15 Train-RQ scene set changed")
    for episode in episodes:
        if (episode.get("status") != "PASS"
                or episode.get("scenario") != "correct_tool_break_place"
                or episode.get("ground_target") is not True):
            raise RuntimeError("H15 Train-RQ episode failed its contract")
        raw_qa = read_json(
            RAW_CAPTURE / "raw_qa" / "revision_2"
            / f"{episode['episode_id']}.json")
        if raw_qa.get("pass") is not True:
            raise RuntimeError(f"H15 raw QA did not pass: {episode['episode_id']}")
    return plan, sorted(episodes, key=lambda value: str(value["scene_id"]))


def validate_train_session(
        episode: dict[str, Any], session: Path,
        raw_ticks: list[dict[str, Any]], projected: list[Any]) -> None:
    manifest = read_json(session / "manifest.json")
    if (manifest.get("complete") is not True
            or manifest.get("controlled_protocol") != EXPECTED_PROTOCOL
            or manifest.get("controlled_scene_id") != episode["scene_id"]):
        raise RuntimeError(f"invalid H15 train recorder manifest: {session}")
    if len(raw_ticks) != 640 or len(projected) != 640:
        raise RuntimeError("H15 Train-RQ session does not have 640 contiguous ticks")
    if any(bool(row.get("paused", False)) for row in raw_ticks):
        raise RuntimeError("H15 Train-RQ contains paused ticks")
    for index, (raw, record) in enumerate(zip(raw_ticks, projected)):
        if (int(raw.get("index", -1)) != index
                or int(record.raw_tick_index) != index):
            raise RuntimeError("H15 raw/projected index alignment changed")
        vector = record.state.pack()
        if (vector.shape != (STATE_SPINE_V2_DIM,)
                or vector.dtype != np.float32
                or not np.isfinite(vector).all()
                or vector[0] != float(STATE_SPINE_V2_SCHEMA_VERSION)):
            raise RuntimeError("invalid H15 State Spine V2 projection")


def select_source(
        sources: list[dict[str, Any]], query: dict[str, Any]) -> dict[str, Any]:
    """Nearest preceding source; lower yaw wins an exact distance tie."""
    source = min(
        sources,
        key=lambda row: (
            abs(float(query["yaw_offset_deg"]) - float(row["yaw_offset_deg"])),
            float(row["yaw_offset_deg"])))
    if int(source["tick"]) >= int(query["tick"]):
        raise RuntimeError("H15 source reference is not causally before query")
    if abs(float(query["yaw_offset_deg"]) - float(source["yaw_offset_deg"])) > 3.001:
        raise RuntimeError("H15 nearest source residual exceeds fixed 3 degree bound")
    return source


def build_pair_specs() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the locked 3 scenes x 3 lifecycle states x 4 query yaw grid."""
    plan, episodes = source_plan()
    specs: list[dict[str, Any]] = []
    for scene_index, episode in enumerate(episodes):
        session = ROOT / str(episode["session"])
        if not session.is_dir():
            raise FileNotFoundError(session)
        raw_ticks = read_jsonl(session / "ticks.jsonl")
        projected = project_session(session)
        validate_train_session(episode, session, raw_ticks, projected)
        rgb_by_tick = exact_rgb_paths(session)
        table = episode.get("yaw_anchor_table")
        if not isinstance(table, dict):
            raise RuntimeError("H15 Train-RQ yaw anchor table is missing")
        for version in (0, 1, 2):
            anchors = list(table.get(str(version), []))
            sources = [row for row in anchors if row.get("partition") == "source"]
            queries = [row for row in anchors if row.get("partition") == "query"]
            if ([float(row["yaw_offset_deg"]) for row in sources]
                    != [-12.0, -6.0, 0.0, 6.0, 12.0]
                    or [float(row["yaw_offset_deg"]) for row in queries]
                    != [-9.0, -3.0, 3.0, 9.0]):
                raise RuntimeError("H15 Train-RQ yaw grid changed")
            for query in queries:
                source = select_source(sources, query)
                source_tick, query_tick = int(source["tick"]), int(query["tick"])
                source_raw, query_raw = raw_ticks[source_tick], raw_ticks[query_tick]
                source_projected, query_projected = (
                    projected[source_tick], projected[query_tick])
                source_state = source_projected.snapshot
                query_state = query_projected.snapshot
                expected_present = version != 1
                expected_visual = {
                    0: "stable_intact", 1: "stable_destroyed", 2: "stable_placed",
                }[version]
                for state in (source_state, query_state):
                    if (int(state["object_lifecycle_version"]) != version
                            or bool(state["target_present"]) is not expected_present
                            or state["object_visual_state"] != expected_visual):
                        raise RuntimeError("H15 source/query lifecycle mismatch")
                source_player, query_player = source_raw["player"], query_raw["player"]
                if (not np.allclose(
                        source_player["eye_position"], query_player["eye_position"],
                        atol=1.0e-6)
                        or not math.isclose(
                            float(source_player["pitch_deg"]),
                            float(query_player["pitch_deg"]), abs_tol=1.0e-6)):
                    raise RuntimeError("H15 source/query pair is not a pure yaw camera pair")
                yaw_delta = wrap_degrees(
                    float(query_player["yaw_deg"]) - float(source_player["yaw_deg"]))
                if not math.isclose(
                        yaw_delta,
                        float(query["yaw_offset_deg"]) - float(source["yaw_offset_deg"]),
                        abs_tol=1.0e-4):
                    raise RuntimeError("H15 yaw metadata disagrees with raw camera pose")
                if source_tick not in rgb_by_tick or query_tick not in rgb_by_tick:
                    raise RuntimeError("H15 source/query RGB anchor is missing")
                source_mask, source_geometry = cube_mask(source_raw)
                query_mask, query_geometry = cube_mask(query_raw)
                if (not source_geometry["visible"] or not query_geometry["visible"]
                        or not int(source_mask.sum()) or not int(query_mask.sum())):
                    raise RuntimeError("H15 authoritative target aperture is not visible")
                source_sidecar = session / f"scene_voxels_v{version:03d}_t{source_tick:03d}.json"
                query_sidecar = session / f"scene_voxels_v{version:03d}_t{query_tick:03d}.json"
                for sidecar in (source_sidecar, query_sidecar):
                    if not sidecar.is_file():
                        raise FileNotFoundError(sidecar)
                    payload = read_json(sidecar)
                    if int(payload.get("tracked_object_version", -1)) != version:
                        raise RuntimeError("H15 selected a sidecar from a stale lifecycle")
                specs.append({
                    "pair_id": (
                        f"{episode['scene_id']}_v{version}_"
                        f"src{source_tick:03d}_qry{query_tick:03d}"),
                    "scene_id": episode["scene_id"],
                    "scene_index": scene_index,
                    "episode_id": episode["episode_id"],
                    "session": session,
                    "version": version,
                    "state_name": expected_visual.removeprefix("stable_"),
                    "source_tick": source_tick,
                    "query_tick": query_tick,
                    "source_yaw_offset_deg": float(source["yaw_offset_deg"]),
                    "query_yaw_offset_deg": float(query["yaw_offset_deg"]),
                    "source_yaw_deg": float(source_player["yaw_deg"]),
                    "query_yaw_deg": float(query_player["yaw_deg"]),
                    "yaw_delta_deg": yaw_delta,
                    "source_rgb": rgb_by_tick[source_tick],
                    "query_rgb": rgb_by_tick[query_tick],
                    "source_raw": source_raw,
                    "query_raw": query_raw,
                    "query_state": query_projected.state.pack(),
                    "source_mask": source_mask.astype(bool),
                    "query_mask": query_mask.astype(bool),
                    "source_geometry": source_geometry,
                    "query_geometry": query_geometry,
                    "action": aggregate_controller_action(
                        raw_ticks, source_tick, query_tick),
                    "source_sidecar": source_sidecar,
                    "query_sidecar": query_sidecar,
                    "train_only": True,
                })
    if len(specs) != 36:
        raise RuntimeError(f"H15 requires 36 Train-RQ causal pairs, got {len(specs)}")
    counts = {}
    for spec in specs:
        counts[spec["scene_id"]] = counts.get(spec["scene_id"], 0) + 1
    if set(counts.values()) != {12}:
        raise RuntimeError("H15 Train-RQ does not contribute 12 pairs per scene")
    return plan, specs


def ring_masks(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 5px inner-boundary and 0--16px outer preservation rings."""
    if mask.shape != FRAME_SHAPE[:2] or not np.any(mask):
        raise RuntimeError("invalid H15 analytic RGB ROI")
    binary = torch.from_numpy(mask.astype(np.float32))[None, None]
    interior = (
        1.0 - F.max_pool2d(1.0 - binary, 11, stride=1, padding=5)
    )[0, 0].numpy() > 0.999
    dilated_16 = F.max_pool2d(
        binary, 33, stride=1, padding=16)[0, 0].numpy() > 0.0
    inner = mask & ~interior
    outer = dilated_16 & ~mask
    if not np.any(inner) or not np.any(outer):
        raise RuntimeError("H15 boundary/outer ring is empty")
    return inner, outer


def mask_tensors(mask: np.ndarray, device: torch.device, dtype: torch.dtype) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor]:
    """Authoritative ROI -> target patch, one-token support, latent map mask."""
    value = torch.from_numpy(mask.astype(np.float32))[None, None].to(
        device=device, dtype=dtype)
    patch = F.interpolate(value, size=PATCH_SHAPE, mode="area")
    latent = F.interpolate(value, size=LATENT_SHAPE, mode="area")
    support = F.max_pool2d(
        (patch > 0).to(dtype), kernel_size=3, stride=1, padding=1)
    if (float(patch.sum()) <= 0.0 or float(latent.sum()) <= 0.0
            or torch.any(patch > support + 1.0e-6)):
        raise RuntimeError("invalid H15 projected target/support masks")
    return patch, support, latent


@torch.no_grad()
def encode_rgb(engine: OasisEngine, rgb: np.ndarray) -> torch.Tensor:
    if rgb.shape != FRAME_SHAPE or rgb.dtype != np.uint8:
        raise ValueError("H15 VAE encoder expects uint8 640x360 RGB")
    image = torch.from_numpy(np.ascontiguousarray(rgb)).to(
        engine.device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    latent = engine.vae.encode(image * 2.0 - 1.0).mean * SCALING
    latent = rearrange(latent, "b (h w) c -> b 1 c h w", h=18, w=32)
    if tuple(latent.shape) != (1, 1, 16, *LATENT_SHAPE) or not torch.isfinite(latent).all():
        raise RuntimeError("invalid H15 frozen VAE reference latent")
    return latent


def pose_features(spec: dict[str, Any]) -> torch.Tensor:
    query_bbox = spec["query_geometry"].get("bbox")
    source_bbox = spec["source_geometry"].get("bbox")
    if query_bbox is None or source_bbox is None:
        raise RuntimeError("H15 pose feature lacks analytic target bbox")
    query_area = (query_bbox[2] - query_bbox[0]) * (query_bbox[3] - query_bbox[1])
    source_area = (source_bbox[2] - source_bbox[0]) * (source_bbox[3] - source_bbox[1])
    if min(query_area, source_area) <= 0:
        raise RuntimeError("H15 pose feature has empty projected target area")
    center_x = (query_bbox[0] + query_bbox[2]) / 2.0
    center_y = (query_bbox[1] + query_bbox[3]) / 2.0
    values = np.asarray([
        float(np.clip(spec["yaw_delta_deg"] / 180.0, -1.0, 1.0)),
        0.0,  # pure-yaw protocol: source/query pitch is contractually equal.
        float(np.clip(math.log2(query_area / source_area) / 2.0, -1.0, 1.0)),
        2.0 * center_x / FRAME_SHAPE[1] - 1.0,
        2.0 * center_y / FRAME_SHAPE[0] - 1.0,
        1.0,
    ], dtype=np.float32)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise RuntimeError("invalid H15 pose features")
    return torch.from_numpy(values)


def make_engine(*, install_adapter: bool) -> tuple[OasisEngine, GeometryBoundedSceneConditionedVisualCoupler | None]:
    require_mps()
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False).eval()
    engine.vae.requires_grad_(False).eval()
    if (engine.memory or engine.anchor or engine.state_adapter is not None
            or engine.temporal_action_coupler is not None
            or engine.context_noise or engine.renorm_alpha != 0.0
            or engine.lowpass_alpha != 0.0 or engine.reproject_every != 0
            or engine.color_anchor != 0.0 or engine.eps_scale != 1.0
            or engine.ddim_steps != 10 or engine.sampler != "ddim"):
        raise RuntimeError("H15 requires plain frozen exact-window DDIM10 OASIS")
    if not set(TIMESTEPS).issubset({int(value) for value in engine.noise_range.tolist()}):
        raise RuntimeError("H15 DDIM10 schedule lacks t={299,99}")
    adapter: GeometryBoundedSceneConditionedVisualCoupler | None = None
    if install_adapter:
        adapter = engine.install_spatial_state_adapter(
            None, state_dim=STATE_SPINE_V2_DIM, bottleneck=128,
            architecture="geometry_bounded_scene_conditioned_v7",
            token_bottleneck=64, pose_dim=6,
            state_feature_indices=H15_VISUAL_STATE_INDICES,
            state_schema_version=STATE_SPINE_V2_SCHEMA_VERSION)
        if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
            raise RuntimeError("H15 did not install the v7 GeometryBounded Visual Coupler")
        if (adapter.state_dim != STATE_SPINE_V2_DIM
                or adapter.state_feature_indices != H15_VISUAL_STATE_INDICES
                or adapter.pose_dim != 6):
            raise RuntimeError("H15 Visual Coupler schema/selector changed")
        if sum(value.numel() for value in adapter.parameters()) >= PARAMETER_LIMIT:
            raise RuntimeError("H15 Visual Coupler violates <1M parameter limit")
    assert_frozen(engine)
    return engine, adapter


def assert_frozen(engine: OasisEngine) -> None:
    if any(parameter.requires_grad for parameter in engine.model.parameters()):
        raise RuntimeError("H15 OASIS must be frozen")
    if any(parameter.requires_grad for parameter in engine.vae.parameters()):
        raise RuntimeError("H15 VAE must be frozen")


def zero_initialize_output(adapter: GeometryBoundedSceneConditionedVisualCoupler) -> None:
    """Active gate, exactly zero initial residual, and non-dead output gradient."""
    with torch.no_grad():
        adapter.token_up.weight.zero_()
        adapter.gate.fill_(INITIAL_GATE)
    if float(adapter.gate.detach().cpu()) == 0.0:
        raise RuntimeError("H15 active-zero output initialization accidentally zeroed gate")


def predicted_x0(
        x_t: torch.Tensor, velocity: torch.Tensor,
        alphas_cumprod: torch.Tensor, timestep: int) -> torch.Tensor:
    alpha = alphas_cumprod[int(timestep)]
    return alpha.sqrt() * x_t - (1.0 - alpha).sqrt() * velocity


def ddim_transition(
        engine: OasisEngine, x_t: torch.Tensor, velocity: torch.Tensor,
        timestep: int, next_timestep: int, *, final: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The plain eps_scale=1 DDIM update used by the H15 cached map snapshot."""
    if engine.eps_scale != 1.0:
        raise RuntimeError("H15 cached snapshot assumes eps_scale == 1")
    clean = predicted_x0(x_t, velocity, engine.alphas_cumprod, timestep)
    if final:
        return clean, clean
    alpha = engine.alphas_cumprod[int(timestep)]
    next_alpha = engine.alphas_cumprod[int(next_timestep)]
    noise = ((1.0 / alpha).sqrt() * x_t - clean) / (
        1.0 / alpha - 1.0).sqrt()
    return next_alpha.sqrt() * clean + (1.0 - next_alpha).sqrt() * noise, clean


def upsample_support(support_patch: torch.Tensor) -> torch.Tensor:
    if tuple(support_patch.shape) != (1, 1, *PATCH_SHAPE):
        raise ValueError("H15 support patch must be [1,1,9,16]")
    return F.interpolate(support_patch, size=LATENT_SHAPE, mode="nearest")[:, :, None] > 0


def payload_at(cache: dict[str, torch.Tensor], index: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "reference": cache["reference_latents"][index:index + 1, None].to(device),
        "state": cache["states"][index:index + 1, None].to(device),
        "patch": cache["patch_masks"][index:index + 1, None].to(device),
        "support": cache["support_masks"][index:index + 1, None].to(device),
        "map_mask": cache["map_masks"][index:index + 1, None].to(device),
        "pose": cache["poses"][index:index + 1, None].to(device),
        "action": cache["actions"][index:index + 1].to(device),
        "target": (
            cache["target_rgbs"][index:index + 1].to(device, dtype=torch.float32)
            / 255.0)[:, None],
        "roi": cache["roi_masks"][index:index + 1, None, None].to(device),
        "inner": cache["inner_masks"][index:index + 1, None, None].to(device),
        "outer": cache["outer_masks"][index:index + 1, None, None].to(device),
    }


def full_condition_kwargs(payload: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "spatial_state": payload["state"],
        "spatial_mask": payload["patch"],
        "spatial_reference_latent": payload["reference"],
        "spatial_pose_features": payload["pose"],
        "spatial_support_mask": payload["support"],
    }


@torch.no_grad()
def map_twostream_rollout(
        engine: OasisEngine, payload: dict[str, torch.Tensor], *,
        prompt: str, sample_seed: int, use_coupler: bool,
        zero_gate: bool = False, zero_support: bool = False,
        save_snapshots: bool = False) -> dict[str, Any]:
    """No-grad map-only/two-stream rollout used only to construct H15 inputs.

    The candidate retains the map support plus the declared Coupler support;
    the paired baseline remains plain frozen OASIS.  ``use_coupler=False`` is
    therefore the required expanded-support map-only control.  This function
    never applies a clean-x0 reference transform.
    """
    engine.base_seed = int(sample_seed)
    engine.reset(prompt)
    action = payload["action"].view(1, 1, -1)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(int(sample_seed))
    x_candidate = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:], generator=generator,
        device=engine.device), -NOISE_ABS_MAX, NOISE_ABS_MAX)
    x_baseline = x_candidate.clone()
    epsilon_generator = torch.Generator(device=engine.device).manual_seed(
        int(sample_seed) + 991)
    epsilon = torch.randn(
        payload["reference"].shape, generator=epsilon_generator,
        device=engine.device, dtype=engine.latents.dtype)
    noisy_map = (payload["reference"], payload["map_mask"], epsilon, MAP_STRENGTH)
    lock_support = (payload["map_mask"] > 0)[:, :, None] | upsample_support(payload["support"])
    if not bool(lock_support.any()):
        raise RuntimeError("H15 expanded two-stream support is empty")
    snapshots: dict[int, dict[str, torch.Tensor]] = {}
    trace: list[dict[str, Any]] = []
    original_gate = None
    if zero_gate:
        if engine.spatial_state_adapter is None:
            raise RuntimeError("H15 zero-gate audit requires installed Coupler")
        original_gate = float(engine.spatial_state_adapter.gate.detach().cpu())
        engine.spatial_state_adapter.gate.zero_()
    try:
        for step in reversed(range(1, engine.ddim_steps + 1)):
            timestep = int(engine.noise_range[step].item())
            next_timestep = int(engine.noise_range[step - 1].item())
            next_timestep = max(next_timestep, 0) if step > 1 else next_timestep
            v_baseline = engine._forward_one(
                x_baseline, timestep, action, position,
                spatial_state=None, spatial_mask=None,
                apply_spatial_adapter=False)
            x_baseline_next, _ = ddim_transition(
                engine, x_baseline, v_baseline, timestep, next_timestep,
                final=(step == 1))
            x_input = engine._apply_noisy_map_reference(
                x_candidate, noisy_map, engine.alphas_cumprod[timestep])
            kwargs: dict[str, Any] = {"apply_spatial_adapter": False}
            if use_coupler and timestep in TIMESTEPS:
                if zero_support:
                    zero_patch = torch.zeros_like(payload["patch"])
                    kwargs = {
                        "spatial_state": payload["state"],
                        "spatial_mask": zero_patch,
                        "spatial_reference_latent": payload["reference"],
                        "spatial_pose_features": payload["pose"],
                        "spatial_support_mask": zero_patch,
                    }
                else:
                    kwargs = full_condition_kwargs(payload)
            velocity = engine._forward_one(
                x_input, timestep, action, position, **kwargs)
            x_candidate_next, map_x0 = ddim_transition(
                engine, x_input, velocity, timestep, next_timestep,
                final=(step == 1))
            if save_snapshots and timestep in TIMESTEPS:
                snapshots[timestep] = {
                    "x": x_input.detach().float().cpu().clone(),
                    "map_x0": map_x0.detach().float().cpu().clone(),
                }
            before_lock = torch.abs(x_candidate_next - x_baseline_next)
            x_candidate = engine._apply_noisy_map_outside_lock(
                x_candidate_next, x_baseline_next, lock_support)
            x_baseline = x_baseline_next
            outside = ~lock_support.expand_as(x_candidate)
            if not torch.equal(x_candidate[outside], x_baseline[outside]):
                raise RuntimeError("H15 two-stream outside lock lost exact equality")
            trace.append({
                "timestep": timestep,
                "outside_latent_bitwise_equal": True,
                "pre_lock_inside_mean_abs": float(
                    before_lock[lock_support.expand_as(before_lock)].mean().cpu()),
                "pre_lock_outside_mean_abs": float(
                    before_lock[outside].mean().cpu()),
            })
    finally:
        if original_gate is not None:
            engine.spatial_state_adapter.gate.fill_(original_gate)
    if set(TIMESTEPS) - set(snapshots) and save_snapshots:
        raise RuntimeError("H15 cached map rollout lacks t=299 or t=99 snapshot")
    final = torch.clamp(x_candidate, -NOISE_ABS_MAX, NOISE_ABS_MAX)
    baseline = torch.clamp(x_baseline, -NOISE_ABS_MAX, NOISE_ABS_MAX)
    if not torch.isfinite(final).all() or not torch.isfinite(baseline).all():
        raise RuntimeError("H15 map/two-stream rollout became non-finite")
    return {
        "candidate": final.detach().float().cpu().clone(),
        "baseline": baseline.detach().float().cpu().clone(),
        "snapshots": snapshots,
        "trace": trace,
        "expanded_support_tokens": int(lock_support.sum().item()),
        "map_support_tokens": int((payload["map_mask"] > 0).sum().item()),
    }


@torch.no_grad()
def decode_uint8(engine: OasisEngine, latent: torch.Tensor) -> np.ndarray:
    return engine._decode(latent.to(device=engine.device, dtype=engine.latents.dtype))


def decode_differentiable(engine: OasisEngine, latent: torch.Tensor) -> torch.Tensor:
    """Frozen VAE decode that preserves gradient to the Coupler residual."""
    decoded = (engine.vae.decode(
        rearrange(latent, "b t c h w -> (b t) (h w) c") / SCALING) + 1.0) / 2.0
    return rearrange(decoded, "(b t) c h w -> b t c h w", b=latent.shape[0], t=latent.shape[1])


def make_cache(output: Path) -> dict[str, Any]:
    """Build the train-only 36-pair VAE/map/two-stream cache exactly once."""
    plan, specs = build_pair_specs()
    engine: OasisEngine | None = None
    try:
        engine, _ = make_engine(install_adapter=False)
        tensor_rows: dict[str, list[torch.Tensor]] = {
            "reference_latents": [], "states": [], "patch_masks": [],
            "support_masks": [], "map_masks": [], "poses": [], "actions": [],
            "target_rgbs": [], "roi_masks": [], "inner_masks": [],
            "outer_masks": [],
            "snapshot_x_t299": [], "snapshot_x_t99": [],
            "snapshot_map_x0_t299": [], "snapshot_map_x0_t99": [],
        }
        records: list[dict[str, Any]] = []
        started = time.perf_counter()
        for index, spec in enumerate(specs):
            source_rgb = load_rgb(spec["source_rgb"])
            query_rgb = load_rgb(spec["query_rgb"])
            warped_rgb, validity = warp_rgb_pure_yaw(source_rgb, spec["yaw_delta_deg"])
            reference = encode_rgb(engine, warped_rgb)
            patch, support, latent_roi = mask_tensors(
                spec["query_mask"], engine.device, reference.dtype)
            valid = torch.from_numpy(np.ascontiguousarray(validity)).to(
                engine.device, dtype=reference.dtype)[None, None]
            valid_latent = F.interpolate(valid, size=LATENT_SHAPE, mode="area") >= 0.999
            map_mask = latent_roi * valid_latent.to(latent_roi.dtype)
            if not bool(torch.count_nonzero(map_mask).item()):
                raise RuntimeError(f"H15 map mask is empty: {spec['pair_id']}")
            state = torch.from_numpy(spec["query_state"]).to(
                engine.device, dtype=torch.float32)
            if (tuple(state.shape) != (STATE_SPINE_V2_DIM,)
                    or state[0].item() != float(STATE_SPINE_V2_SCHEMA_VERSION)):
                raise RuntimeError("H15 cached state is not 72-D V2")
            pose = pose_features(spec).to(engine.device)
            target_rgb_mask = spec["query_mask"].astype(bool)
            inner_mask, outer_mask = ring_masks(target_rgb_mask)
            staged = {
                "reference": reference,
                "state": state[None, None].to(dtype=reference.dtype),
                "patch": patch,
                "support": support,
                "map_mask": map_mask,
                "pose": pose[None, None].to(dtype=reference.dtype),
                "action": spec["action"].to(engine.device, dtype=reference.dtype)[None],
            }
            rollout = map_twostream_rollout(
                engine, staged, prompt=str(spec["source_rgb"].relative_to(ROOT)),
                sample_seed=SEED + 10_000 + index,
                use_coupler=False, save_snapshots=True)
            if len(rollout["trace"]) != 10:
                raise RuntimeError("H15 map cache did not execute all DDIM10 transitions")
            for key, value in (
                    ("reference_latents", reference[0, 0].cpu()),
                    ("states", state.cpu()),
                    ("patch_masks", patch[0, 0].cpu()),
                    ("support_masks", support[0, 0].cpu()),
                    ("map_masks", map_mask[0, 0].cpu()),
                    ("poses", pose.cpu()),
                    ("actions", spec["action"].cpu()),
                    ("target_rgbs", torch.from_numpy(query_rgb).permute(2, 0, 1)),
                    ("roi_masks", torch.from_numpy(target_rgb_mask)),
                    ("inner_masks", torch.from_numpy(inner_mask)),
                    ("outer_masks", torch.from_numpy(outer_mask)),
                    ("snapshot_x_t299", rollout["snapshots"][299]["x"][0, 0]),
                    ("snapshot_x_t99", rollout["snapshots"][99]["x"][0, 0]),
                    ("snapshot_map_x0_t299", rollout["snapshots"][299]["map_x0"][0, 0]),
                    ("snapshot_map_x0_t99", rollout["snapshots"][99]["map_x0"][0, 0])):
                tensor_rows[key].append(value.contiguous().cpu())
            records.append({
                "record_index": index,
                "pair_id": spec["pair_id"],
                "split": "train",
                "scene_id": spec["scene_id"],
                "episode_id": spec["episode_id"],
                "version": int(spec["version"]),
                "state_name": spec["state_name"],
                "source_tick": int(spec["source_tick"]),
                "query_tick": int(spec["query_tick"]),
                "source_yaw_offset_deg": float(spec["source_yaw_offset_deg"]),
                "query_yaw_offset_deg": float(spec["query_yaw_offset_deg"]),
                "yaw_delta_deg": float(spec["yaw_delta_deg"]),
                "source_rgb_path": str(spec["source_rgb"].relative_to(ROOT)),
                "query_rgb_path": str(spec["query_rgb"].relative_to(ROOT)),
                "source_rgb_sha256": sha256(spec["source_rgb"]),
                "query_rgb_sha256": sha256(spec["query_rgb"]),
                "source_sidecar_path": str(spec["source_sidecar"].relative_to(ROOT)),
                "query_sidecar_path": str(spec["query_sidecar"].relative_to(ROOT)),
                "analytic_roi_pixels": int(target_rgb_mask.sum()),
                "analytic_inner_boundary_pixels": int(inner_mask.sum()),
                "analytic_outer_preserve_pixels": int(outer_mask.sum()),
                "map_mask_mass": float(map_mask.sum().cpu()),
                "map_mask_coverage": float(map_mask.mean().cpu()),
                "expanded_support_tokens": int(rollout["expanded_support_tokens"]),
                "map_support_tokens": int(rollout["map_support_tokens"]),
                "pure_yaw_reference_warp": True,
                "train_only": True,
                "snapshot_seed": SEED + 10_000 + index,
            })
            print(json.dumps({
                "phase": "build_cache", "record": index + 1,
                "total": len(specs), "pair_id": spec["pair_id"],
                "map_mask_coverage": records[-1]["map_mask_coverage"],
            }), flush=True)
            if (index + 1) % 4 == 0:
                release_mps()
        cache = {key: torch.stack(value, dim=0) for key, value in tensor_rows.items()}
        expected_shapes = {
            "reference_latents": (36, 16, *LATENT_SHAPE),
            "states": (36, STATE_SPINE_V2_DIM),
            "patch_masks": (36, *PATCH_SHAPE),
            "support_masks": (36, *PATCH_SHAPE),
            "map_masks": (36, *LATENT_SHAPE),
            "poses": (36, 6),
            "actions": (36, len(ACTION_KEYS)),
            "target_rgbs": (36, 3, *FRAME_SHAPE[:2]),
            "roi_masks": (36, *FRAME_SHAPE[:2]),
            "inner_masks": (36, *FRAME_SHAPE[:2]),
            "outer_masks": (36, *FRAME_SHAPE[:2]),
            "snapshot_x_t299": (36, 16, *LATENT_SHAPE),
            "snapshot_x_t99": (36, 16, *LATENT_SHAPE),
            "snapshot_map_x0_t299": (36, 16, *LATENT_SHAPE),
            "snapshot_map_x0_t99": (36, 16, *LATENT_SHAPE),
        }
        for key, shape in expected_shapes.items():
            if tuple(cache[key].shape) != shape or not torch.isfinite(cache[key].float()).all():
                raise RuntimeError(f"invalid H15 cache tensor {key}: {tuple(cache[key].shape)}")
        if not torch.all(cache["states"][:, 0] == float(STATE_SPINE_V2_SCHEMA_VERSION)):
            raise RuntimeError("H15 cache contains a non-V2 state")
        if torch.any(cache["patch_masks"] > cache["support_masks"] + 1.0e-6):
            raise RuntimeError("H15 cache support mask no longer contains target mask")
        torch.save({
            "format": "state_spine_h15_train_rq_reference_boundary_cache_v1",
            "protocol": EXPECTED_PROTOCOL,
            "state_schema_version": STATE_SPINE_V2_SCHEMA_VERSION,
            "state_dim": STATE_SPINE_V2_DIM,
            "timesteps": TIMESTEPS,
            "loss_weights": LOSS_WEIGHTS,
            "state_feature_indices": H15_VISUAL_STATE_INDICES,
            "tensors": cache,
        }, output / "train_cache.pt")
        write_json(output / "train_records.json", {"records": records})
        report = {
            "status": "PASS_H15_TRAIN_RQ_REFERENCE_BOUNDARY_CACHE",
            "protocol": EXPECTED_PROTOCOL,
            "scope": (
                "Train-only cache: 3 new H15 Train-RQ sessions, same-lifecycle "
                "causal source/query pairs, pure-yaw frozen-VAE reference, noisy-map "
                "DDIM10/two-stream snapshots. No Dev/Test RGB is read."),
            "train_scenes": list(TRAIN_SCENE_IDS),
            "records": len(records),
            "records_per_scene": 12,
            "records_per_lifecycle_version": {
                str(version): sum(row["version"] == version for row in records)
                for version in (0, 1, 2)},
            "query_yaws_deg": [-9.0, -3.0, 3.0, 9.0],
            "source_yaws_deg": [-12.0, -6.0, 0.0, 6.0, 12.0],
            "state_schema_version": STATE_SPINE_V2_SCHEMA_VERSION,
            "state_dim": STATE_SPINE_V2_DIM,
            "state_feature_fields": list(H15_VISUAL_STATE_FIELDS),
            "supervised_timesteps": list(TIMESTEPS),
            "reference_condition": (
                "same-lifecycle causal source RGB, pure-yaw warp, frozen VAE encode"),
            "snapshot_sampler": (
                "full DDIM10 noisy-x_t map with two-stream outside lock; "
                "S_H15 = map support union one-token Coupler support; no clean-x0 replacement"),
            "oasis_frozen": True,
            "vae_frozen": True,
            "h12_sessions_accessed": False,
            "dev_rgb_opened": False,
            "test_accessed": False,
            "source_plan_sha256": sha256(RAW_CAPTURE / "plan.json"),
            "source_report_sha256": sha256(RAW_CAPTURE / "report.json"),
            "elapsed_seconds": time.perf_counter() - started,
            "artifacts": {"cache": "train_cache.pt", "records": "train_records.json"},
        }
        write_json(output / "cache_report.json", report)
        return report
    finally:
        if engine is not None:
            del engine
        release_mps()


def load_cache(output: Path) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], dict[str, Any]]:
    cache_path = output / "train_cache.pt"
    records_path = output / "train_records.json"
    report_path = output / "cache_report.json"
    if not (cache_path.is_file() and records_path.is_file() and report_path.is_file()):
        raise RuntimeError("H15 Train-only cache is missing; run --stage build-cache first")
    report = read_json(report_path)
    if report.get("status") != "PASS_H15_TRAIN_RQ_REFERENCE_BOUNDARY_CACHE":
        raise RuntimeError("H15 cache report is not passing")
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    required = {
        "format", "protocol", "state_schema_version", "state_dim", "timesteps",
        "loss_weights", "state_feature_indices", "tensors",
    }
    if (not isinstance(payload, dict) or set(payload) != required
            or payload["format"] != "state_spine_h15_train_rq_reference_boundary_cache_v1"
            or payload["protocol"] != EXPECTED_PROTOCOL
            or payload["state_schema_version"] != STATE_SPINE_V2_SCHEMA_VERSION
            or payload["state_dim"] != STATE_SPINE_V2_DIM
            or tuple(payload["timesteps"]) != TIMESTEPS
            or tuple(payload["state_feature_indices"]) != H15_VISUAL_STATE_INDICES):
        raise RuntimeError("H15 Train-only cache schema changed")
    records = read_json(records_path).get("records")
    if not isinstance(records, list) or len(records) != 36:
        raise RuntimeError("H15 cache does not contain exactly 36 train records")
    if any(row.get("split") != "train" or row.get("train_only") is not True for row in records):
        raise RuntimeError("H15 cache leaked a non-Train record")
    if any("h12" in json.dumps(row).lower() or "dev" in str(row.get("scene_id", "")).lower()
           for row in records):
        raise RuntimeError("H15 cache contains forbidden historical/Dev metadata")
    tensors = payload["tensors"]
    if not isinstance(tensors, dict):
        raise RuntimeError("H15 cache tensors missing")
    if int(tensors["states"].shape[0]) != 36:
        raise RuntimeError("H15 cache tensor count differs from records")
    return tensors, records, report


def training_schedule(total_records: int, updates: int) -> list[tuple[int, int]]:
    if total_records != 36:
        raise RuntimeError("H15 fixed schedule assumes 36 Train-RQ records")
    full = [(index, timestep) for index in range(total_records) for timestep in TIMESTEPS]
    if updates == SMOKE_UPDATES:
        # Smoke is an import/gradient chain check only: 12 deterministic pairs
        # at both fixed levels.  It is never used for checkpoint selection.
        result = full[:SMOKE_UPDATES]
    elif updates == MAIN_UPDATES:
        # Every causal record appears at both levels once (72 updates); the
        # remaining 24 are a fixed, predeclared repeat of the first two
        # scene blocks.  No loss/Dev-dependent sampling is permitted.
        result = full + full[:MAIN_UPDATES - len(full)]
    else:
        raise ValueError("H15 schedule permits only fixed 24 or 96 update budgets")
    if len(result) != updates:
        raise AssertionError("H15 schedule length mismatch")
    if updates == MAIN_UPDATES and not set(full).issubset(set(result)):
        raise RuntimeError("H15 main schedule lost a record/timestep presentation")
    return result


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 5 or mask.ndim != 5:
        raise ValueError("H15 masked RGB loss expects [B,T,C,H,W] and [B,T,1,H,W]")
    if values.shape[:2] != mask.shape[:2] or values.shape[-2:] != mask.shape[-2:]:
        raise ValueError("H15 loss tensor/mask shape mismatch")
    if not bool(mask.any()):
        raise RuntimeError("H15 loss mask is empty")
    return (values * mask).sum() / (mask.sum() * values.shape[2]).clamp_min(1.0)


def safe_grad_norm_and_clip(adapter: torch.nn.Module) -> tuple[float, float, float]:
    parameters = [value for value in adapter.parameters() if value.grad is not None]
    if not parameters:
        return 0.0, 0.0, 1.0
    norm_sq = sum(float(value.grad.detach().float().square().sum().cpu()) for value in parameters)
    norm = math.sqrt(norm_sq)
    maximum = max(float(value.grad.detach().abs().max().cpu()) for value in parameters)
    if not math.isfinite(norm) or not math.isfinite(maximum):
        raise RuntimeError("H15 Coupler gradient is non-finite")
    scale = min(1.0, MAX_GRAD_NORM / max(norm, 1.0e-12))
    if scale < 1.0:
        torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
    return norm, maximum, scale


@torch.no_grad()
def full_neutrality_audit(
        engine: OasisEngine, adapter: GeometryBoundedSceneConditionedVisualCoupler,
        cache: dict[str, torch.Tensor], records: list[dict[str, Any]], *,
        include_active_zero_output: bool) -> dict[str, Any]:
    """Full DDIM10 RGB+latent checks around the expanded-support map-only path."""
    payload = payload_at(cache, 0, engine.device)
    prompt = records[0]["source_rgb_path"]
    sample_seed = SEED + 77_777
    adapter.eval()
    map_only = map_twostream_rollout(
        engine, payload, prompt=prompt, sample_seed=sample_seed,
        use_coupler=False)
    zero_gate = map_twostream_rollout(
        engine, payload, prompt=prompt, sample_seed=sample_seed,
        use_coupler=True, zero_gate=True)
    zero_support = map_twostream_rollout(
        engine, payload, prompt=prompt, sample_seed=sample_seed,
        use_coupler=True, zero_support=True)
    results: dict[str, Any] = {}
    map_frame = decode_uint8(engine, map_only["candidate"])
    for name, item in (("zero_gate", zero_gate), ("zero_support", zero_support)):
        frame = decode_uint8(engine, item["candidate"])
        results[name] = {
            "latent_bitwise": torch.equal(map_only["candidate"], item["candidate"]),
            "rgb_bitwise": bool(np.array_equal(map_frame, frame)),
        }
    if include_active_zero_output:
        active_zero = map_twostream_rollout(
            engine, payload, prompt=prompt, sample_seed=sample_seed,
            use_coupler=True)
        frame = decode_uint8(engine, active_zero["candidate"])
        results["active_zero_output"] = {
            "latent_bitwise": torch.equal(map_only["candidate"], active_zero["candidate"]),
            "rgb_bitwise": bool(np.array_equal(map_frame, frame)),
        }
    if not all(all(value.values()) for value in results.values()):
        raise RuntimeError(f"H15 neutrality failed: {results}")
    return {
        "expanded_support_map_only_definition": "map support union one-token Coupler support",
        "probe_pair_id": records[0]["pair_id"],
        "checks": results,
    }


def train_one_update(
        engine: OasisEngine, adapter: GeometryBoundedSceneConditionedVisualCoupler,
        cache: dict[str, torch.Tensor], records: list[dict[str, Any]], *,
        index: int, timestep: int, update: int,
        optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    if timestep not in TIMESTEPS:
        raise RuntimeError("H15 requested a non-preregistered timestep")
    payload = payload_at(cache, index, engine.device)
    engine.base_seed = SEED + 90_000 + update
    engine.reset(records[index]["source_rgb_path"])
    snapshot_key = f"snapshot_x_t{timestep}"
    map_key = f"snapshot_map_x0_t{timestep}"
    x_t = cache[snapshot_key][index:index + 1, None].to(
        engine.device, dtype=engine.latents.dtype)
    map_x0 = cache[map_key][index:index + 1, None].to(
        engine.device, dtype=engine.latents.dtype)
    optimizer.zero_grad(set_to_none=True)
    captured: list[torch.Tensor] = []
    hook = adapter.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output))
    try:
        velocity = engine._forward_one(
            x_t, timestep, payload["action"].view(1, 1, -1),
            engine.pos_base + engine.latents.shape[1], **full_condition_kwargs(payload))
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("H15 Coupler hook did not capture exactly one residual")
    predicted = predicted_x0(x_t, velocity, engine.alphas_cumprod, timestep)
    decoded = decode_differentiable(engine, predicted).clamp(0.0, 1.0)
    with torch.no_grad():
        map_rgb = decode_differentiable(engine, map_x0).clamp(0.0, 1.0)
    absolute = torch.abs(decoded - payload["target"])
    l_inner = masked_mean(absolute, payload["inner"].to(dtype=absolute.dtype))
    l_roi = masked_mean(absolute, payload["roi"].to(dtype=absolute.dtype))
    l_outer = masked_mean(
        torch.abs(decoded - map_rgb), payload["outer"].to(dtype=absolute.dtype))
    l_residual = captured[0].square().mean()
    loss = (
        LOSS_WEIGHTS["inner_boundary"] * l_inner
        + LOSS_WEIGHTS["target_roi"] * l_roi
        + LOSS_WEIGHTS["outer_preserve_to_map"] * l_outer
        + LOSS_WEIGHTS["residual_norm"] * l_residual)
    if not torch.isfinite(loss):
        raise RuntimeError("H15 loss is non-finite")
    loss.backward()
    if any(value.grad is not None for value in engine.model.parameters()):
        raise RuntimeError("frozen OASIS received H15 gradients")
    if any(value.grad is not None for value in engine.vae.parameters()):
        raise RuntimeError("frozen VAE received H15 gradients")
    grad_norm, grad_max, grad_scale = safe_grad_norm_and_clip(adapter)
    if grad_norm <= 0.0:
        raise RuntimeError("H15 Coupler gradient vanished; active-zero setup is invalid")
    optimizer.step()
    return {
        "update": int(update),
        "record_index": int(index),
        "pair_id": records[index]["pair_id"],
        "scene_id": records[index]["scene_id"],
        "version": int(records[index]["version"]),
        "supervised_ddim_timestep": int(timestep),
        "loss": float(loss.detach().cpu()),
        "inner_boundary_l1": float(l_inner.detach().cpu()),
        "target_roi_l1": float(l_roi.detach().cpu()),
        "outer_preserve_to_map_l1": float(l_outer.detach().cpu()),
        "residual_l2": float(l_residual.detach().cpu()),
        "residual_abs_mean": float(captured[0].detach().abs().mean().cpu()),
        "gradient_norm_before_clip": grad_norm,
        "gradient_max_abs_before_clip": grad_max,
        "gradient_clip_scale": grad_scale,
        "gate": float(adapter.gate.detach().cpu()),
    }


def train_fixed_budget(
        output: Path, *, cache: dict[str, torch.Tensor], records: list[dict[str, Any]],
        updates: int, label: str) -> dict[str, Any]:
    """Run a fresh fixed initialization; no Dev is read or used for selection."""
    if label not in {"smoke", "main"}:
        raise ValueError("H15 run label must be smoke or main")
    expected_updates = SMOKE_UPDATES if label == "smoke" else MAIN_UPDATES
    if updates != expected_updates:
        raise ValueError("H15 fixed-budget run received the wrong update count")
    engine: OasisEngine | None = None
    adapter: GeometryBoundedSceneConditionedVisualCoupler | None = None
    try:
        torch.manual_seed(SEED)
        torch.mps.manual_seed(SEED)
        engine, adapter = make_engine(install_adapter=True)
        zero_initialize_output(adapter)
        parameter_count = sum(value.numel() for value in adapter.parameters())
        initial_sha = module_sha256(adapter)
        initial_non_gate_sha = module_sha256(adapter, include_gate=False)
        initial_checkpoint = output / f"visual_coupler_h15_{label}_active_zero_output.pt"
        save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
            initial_checkpoint, adapter,
            schema_version=STATE_SPINE_V2_SCHEMA_VERSION,
            extra={
                "protocol": EXPECTED_PROTOCOL,
                "run": label,
                "scope": "active gate + zero token_up output initialization",
                "reference_policy": "same-lifecycle pure-yaw train source only",
                "state_fields": list(H15_VISUAL_STATE_FIELDS),
            })
        initial_neutrality = full_neutrality_audit(
            engine, adapter, cache, records, include_active_zero_output=True)
        adapter.train()
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
        schedule = training_schedule(len(records), updates)
        curve: list[dict[str, Any]] = []
        started = time.perf_counter()
        for update, (record_index, timestep) in enumerate(schedule, start=1):
            row = train_one_update(
                engine, adapter, cache, records, index=record_index,
                timestep=timestep, update=update, optimizer=optimizer)
            curve.append(row)
            print(json.dumps({"phase": label, **row}), flush=True)
            if update % 4 == 0:
                release_mps()
        elapsed = time.perf_counter() - started
        adapter.eval()
        final_sha = module_sha256(adapter)
        final_non_gate_sha = module_sha256(adapter, include_gate=False)
        if final_sha == initial_sha or final_non_gate_sha == initial_non_gate_sha:
            raise RuntimeError("H15 Coupler learned no non-gate parameters")
        if not any(row["residual_abs_mean"] > 0.0 for row in curve):
            raise RuntimeError("H15 trained Coupler never emitted a nonzero local residual")
        final_neutrality = full_neutrality_audit(
            engine, adapter, cache, records, include_active_zero_output=False)
        checkpoint = output / f"visual_coupler_h15_{label}_{updates:03d}.pt"
        save_geometry_bounded_scene_conditioned_visual_coupler_checkpoint(
            checkpoint, adapter,
            schema_version=STATE_SPINE_V2_SCHEMA_VERSION,
            extra={
                "protocol": EXPECTED_PROTOCOL,
                "run": label,
                "updates": updates,
                "learning_rate": LEARNING_RATE,
                "supervised_timesteps": list(TIMESTEPS),
                "state_fields": list(H15_VISUAL_STATE_FIELDS),
                "reference_policy": (
                    "same-lifecycle causal Train-RQ RGB, pure-yaw warp, frozen VAE; "
                    "no clean-x0 replacement"),
                "snapshot_policy": (
                    "map-only expanded-support two-stream DDIM10 no-grad snapshot; "
                    "one differentiable current-frame replay"),
                "checkpoint_selection": "fixed final update only; no Dev access",
            })
        report = {
            "status": (
                "PASS_H15_TRAIN_ONLY_SMOKE" if label == "smoke"
                else "PASS_H15_TRAIN_ONLY_FIXED96"),
            "protocol": EXPECTED_PROTOCOL,
            "scope": (
                "Train-only fixed-budget H15 Coupler optimization. This report is "
                "not a visual quality claim and contains no Dev/Test result."),
            "run": label,
            "updates": updates,
            "learning_rate": LEARNING_RATE,
            "loss_weights": LOSS_WEIGHTS,
            "supervised_timesteps": list(TIMESTEPS),
            "schedule": {
                "records": len(records),
                "main_covers_all_record_timestep_pairs": label == "main",
                "fixed_extra_presentations": 0 if label == "smoke" else 24,
            },
            "state_schema_version": STATE_SPINE_V2_SCHEMA_VERSION,
            "state_dim": STATE_SPINE_V2_DIM,
            "state_feature_fields": list(H15_VISUAL_STATE_FIELDS),
            "state_feature_indices": list(H15_VISUAL_STATE_INDICES),
            "visual_coupler_parameters": parameter_count,
            "parameter_limit": PARAMETER_LIMIT,
            "initial_gate": INITIAL_GATE,
            "active_zero_output_initialization": "gate=0.15, token_up.weight=0",
            "oasis_frozen": True,
            "vae_frozen": True,
            "no_clean_x0_replacement": True,
            "two_stream_snapshot": (
                "noisy map + outside lock using map support union one-token Coupler support"),
            "h12_sessions_accessed": False,
            "dev_rgb_opened": False,
            "test_accessed": False,
            "initial_module_sha256": initial_sha,
            "initial_non_gate_module_sha256": initial_non_gate_sha,
            "final_module_sha256": final_sha,
            "final_non_gate_module_sha256": final_non_gate_sha,
            "initial_neutrality": initial_neutrality,
            "final_neutrality": final_neutrality,
            "train_seconds": elapsed,
            "curve": curve,
            "artifacts": {
                "initial_active_zero_checkpoint": initial_checkpoint.name,
                "fixed_final_checkpoint": checkpoint.name,
                "train_cache": "train_cache.pt",
                "train_records": "train_records.json",
            },
        }
        write_json(output / f"{label}_report.json", report)
        if label == "main":
            write_json(output / "report.json", report)
        return report
    finally:
        if adapter is not None:
            del adapter
        if engine is not None:
            del engine
        release_mps()


def inspect() -> dict[str, Any]:
    """Data-only preflight that deliberately never loads OASIS or VAE."""
    _plan, specs = build_pair_specs()
    return {
        "status": "PASS_H15_TRAIN_RQ_PREFLIGHT",
        "protocol": EXPECTED_PROTOCOL,
        "records": len(specs),
        "scenes": sorted({row["scene_id"] for row in specs}),
        "versions": sorted({int(row["version"]) for row in specs}),
        "query_yaws_deg": sorted({float(row["query_yaw_offset_deg"]) for row in specs}),
        "source_yaws_used_deg": sorted({float(row["source_yaw_offset_deg"]) for row in specs}),
        "oasis_or_vae_called": False,
        "h12_sessions_accessed": False,
        "dev_rgb_opened": False,
        "test_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("inspect", "build-cache", "smoke", "train", "all"),
        default="all", help="H15 train-only stage; default runs the fixed full protocol")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="new H15 output directory (historical outputs are never overwritten)")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if args.stage == "inspect":
        print(json.dumps(inspect(), indent=2, ensure_ascii=False))
        return
    if args.stage in {"build-cache", "all"}:
        assert_empty_or_new(output, purpose="H15 cache")
        cache_report = make_cache(output)
        print(json.dumps({"phase": "cache", "status": cache_report["status"]}, indent=2))
    else:
        if not output.is_dir():
            raise RuntimeError("H15 cache output directory does not exist")
    cache, records, _cache_report = load_cache(output)
    if args.stage in {"smoke", "all"}:
        if (output / "smoke_report.json").exists():
            raise RuntimeError("H15 smoke report already exists; choose a new output")
        report = train_fixed_budget(
            output, cache=cache, records=records,
            updates=SMOKE_UPDATES, label="smoke")
        print(json.dumps({"phase": "smoke", "status": report["status"]}, indent=2))
    if args.stage in {"train", "all"}:
        if (output / "report.json").exists():
            raise RuntimeError("H15 main report already exists; choose a new output")
        report = train_fixed_budget(
            output, cache=cache, records=records,
            updates=MAIN_UPDATES, label="main")
        print(json.dumps({"phase": "main", "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
