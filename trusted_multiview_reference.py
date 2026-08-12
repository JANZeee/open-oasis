"""Read-only P13-E calibrated RGB reference bank for frozen OASIS.

The bank is built only from P13-E0 calibration sessions.  Generated OASIS
frames are never appended, so a hallucinated transport frame cannot become a
future memory reference.  A reference is selected by authoritative lifecycle
version and nearest recorded yaw; only the residual (at most 15 degrees for
the current 30-degree bank spacing) is geometrically warped.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

from oasis_engine import SCALING
from run_state_spine_p6_geometry_warp import HORIZONTAL_FOV_DEG


ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = ROOT / "outputs/state_spine_p13e_multiview_calibration_dev/report.json"


def warp_rgb_pure_yaw(frame: np.ndarray, yaw_delta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Warp a calibration RGB view to a nearby pure-yaw view.

    The map matches P6c's pinhole convention but executes before VAE encoding.
    ``valid`` identifies pixels with an in-bounds source ray; invalid RGB is
    never used as a direct latent constraint.
    """
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected uint8 HxWx3 RGB, got {frame.shape}/{frame.dtype}")
    height, width = frame.shape[:2]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    y_dst, x_dst = np.meshgrid(ys, xs, indexing="ij")
    tan_h = math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
    delta = math.radians(float(yaw_delta_deg))
    source_x_camera = math.cos(delta) * (x_dst * tan_h) + math.sin(delta)
    source_z_camera = -math.sin(delta) * (x_dst * tan_h) + math.cos(delta)
    safe_z = np.where(np.abs(source_z_camera) > 1.0e-6, source_z_camera, 1.0e-6)
    source_x = source_x_camera / (safe_z * tan_h)
    source_y = y_dst / safe_z
    valid = (
        (source_z_camera > 0.0)
        & (source_x >= -1.0) & (source_x <= 1.0)
        & (source_y >= -1.0) & (source_y <= 1.0)
    )
    map_x = ((source_x + 1.0) * (width - 1) / 2.0).astype(np.float32)
    map_y = ((source_y + 1.0) * (height - 1) / 2.0).astype(np.float32)
    # Replication prevents zero-padding from contaminating neighbouring valid
    # VAE receptive fields. The mask still excludes physically unseen rays.
    warped = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    return warped, valid.astype(np.float32)


def _encode_rgb(engine, frame: np.ndarray) -> torch.Tensor:
    if frame.shape != (360, 640, 3):
        raise ValueError(f"expected 360x640 reference RGB, got {frame.shape}")
    value = torch.from_numpy(np.ascontiguousarray(frame)).to(
        engine.device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    latent = engine.vae.encode(value * 2.0 - 1.0).mean * SCALING
    return rearrange(latent, "b (h w) c -> b 1 c h w", h=18, w=32)


def _latent_valid_mask(engine, valid: np.ndarray) -> torch.Tensor:
    value = torch.from_numpy(np.ascontiguousarray(valid)).to(
        engine.device, dtype=engine.latents.dtype)[None, None]
    downsampled = F.interpolate(value, size=engine.latents.shape[-2:], mode="area")
    # A latent token is constrained only when its full source footprint was
    # visible. The one-token boundary is intentionally handed to OASIS.
    return (downsampled >= 0.999).to(engine.latents.dtype)[:, None]


class TrustedMultiviewReferenceBank:
    """Lifecycle-versioned, immutable P13-E calibration references."""

    def __init__(self, report_path: Path = DEFAULT_CALIBRATION) -> None:
        self.report_path = Path(report_path)
        report = json.loads(self.report_path.read_text())
        if report.get("status") != "PASS_TRUSTED_MULTIVIEW_CALIBRATION":
            raise RuntimeError("trusted multiview calibration is not passing")
        if report.get("test_accessed") is not False or report.get("future_dev_eval_rgb_or_latent_used") is not False:
            raise RuntimeError("trusted calibration information boundary is invalid")
        self._entries: dict[int, list[dict]] = {}
        for version, state in ((0, "intact"), (1, "destroyed")):
            payload = report["states"][state]
            if payload["report"]["pass"] is not True:
                raise RuntimeError(f"{state} calibration did not pass")
            session = ROOT / payload["report"]["session"]
            entries = []
            for anchor in payload["anchors"]:
                path = session / anchor["rgb_path"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                entries.append({
                    "state": state,
                    "version": version,
                    "yaw_deg": float(anchor["expected_relative_yaw_deg"]),
                    "rgb_path": path,
                    "rgb": np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8),
                })
            if not entries:
                raise RuntimeError(f"missing {state} anchors")
            self._entries[version] = entries
        self.write_count = 0
        self._cache: dict[tuple[int, float], dict] = {}

    def nearest_entry(self, version: int, yaw_deg: float) -> tuple[dict, float]:
        if version not in self._entries:
            raise ValueError(f"unsupported lifecycle version {version}")
        entry = min(self._entries[version], key=lambda item: abs(float(yaw_deg) - item["yaw_deg"]))
        residual = float(yaw_deg) - entry["yaw_deg"]
        if abs(residual) > 15.5:
            raise RuntimeError(f"nearest-anchor residual too large: {residual:.3f} degrees")
        return entry, residual

    @torch.no_grad()
    def reference_for(self, engine, version: int, yaw_deg: float) -> dict:
        entry, residual = self.nearest_entry(version, yaw_deg)
        key = (version, round(float(yaw_deg), 6))
        cached = self._cache.get(key)
        if cached is None:
            warped_rgb, valid = warp_rgb_pure_yaw(entry["rgb"], residual)
            reference = _encode_rgb(engine, warped_rgb)
            mask = _latent_valid_mask(engine, valid)
            cached = {
                "reference": reference.detach().clone(),
                "mask": mask.detach().clone(),
                "anchor_yaw_deg": entry["yaw_deg"],
                "residual_yaw_deg": residual,
                "anchor_rgb_path": str(entry["rgb_path"].relative_to(ROOT)),
                "state": entry["state"],
                "valid_fraction": float(mask.mean().cpu()),
            }
            self._cache[key] = cached
        return {
            **{key: value for key, value in cached.items() if key not in {"reference", "mask"}},
            "reference": cached["reference"].clone(),
            "mask": cached["mask"].clone(),
        }

    def metadata(self) -> dict:
        return {
            "report": str(self.report_path.relative_to(ROOT)),
            "versions": {
                str(version): [
                    {"yaw_deg": item["yaw_deg"], "rgb_path": str(item["rgb_path"].relative_to(ROOT))}
                    for item in entries
                ] for version, entries in self._entries.items()
            },
            "generated_reference_writes": self.write_count,
            "residual_limit_deg": 15.5,
            "transport": "nearest trusted RGB anchor + residual pure-yaw RGB warp + frozen VAE encode",
        }
