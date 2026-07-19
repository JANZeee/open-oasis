"""Presentation-only renderer for the M1 single proxy block."""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np


BLOCK_COLORS = {
    1: (92, 145, 65), 2: (126, 91, 57), 3: (125, 130, 134),
    4: (142, 102, 60), 5: (205, 191, 126),
}


@dataclass
class ProxyRenderResult:
    frame: np.ndarray
    mask: np.ndarray
    render_ms: float
    visible: bool
    instance_id: int
    bbox: tuple | None


class ProxyBlockRenderer:
    """Conservative z-order approximation; no generated-scene depth is claimed."""

    occlusion_mode = "traditional_proxy_foreground_approximation"

    def __init__(self, width=640, height=360):
        self.width, self.height = int(width), int(height)
        if (self.width, self.height) != (640, 360):
            raise ValueError("M1 proxy renderer is calibrated for 640x360")

    def compose(self, world_frame, snapshot, bridge_result):
        if world_frame.shape != (self.height, self.width, 3) or world_frame.dtype != np.uint8:
            raise ValueError("expected uint8 world frame [360,640,3]")
        t0 = perf_counter()
        source = world_frame.copy()
        out = world_frame.copy()
        mask = np.zeros((self.height, self.width), np.uint8)
        projection = snapshot["target_projection"]
        visible = bool(snapshot["target_present"] and projection["visible"])
        bbox = None
        if visible:
            px = int(round((float(projection["x"]) + 1) * 0.5 * (self.width - 1)))
            py = int(round((float(projection["y"]) + 1) * 0.5 * (self.height - 1)))
            depth = max(float(projection["depth"]), 0.2)
            focal = self.height / (2 * np.tan(np.deg2rad(float(snapshot["camera"][5])) / 2))
            size = int(np.clip(round(focal / depth), 24, 140))
            half = size // 2
            x0, y0, x1, y1 = px - half, py - half, px + half, py + half
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(self.width - 1, x1), min(self.height - 1, y1)
            if x1 > x0 and y1 > y0:
                bbox = (x0, y0, x1, y1)
                base = np.array(BLOCK_COLORS[int(snapshot["target_block"])], np.int16)
                top = tuple(map(int, np.clip(base + 28, 0, 255)))
                side = tuple(map(int, np.clip(base - 25, 0, 255)))
                front = tuple(map(int, base))
                bevel = max(3, size // 7)
                front_poly = np.array([[x0, y0 + bevel], [x1 - bevel, y0 + bevel],
                                       [x1 - bevel, y1], [x0, y1]], np.int32)
                top_poly = np.array([[x0, y0 + bevel], [x0 + bevel, y0],
                                     [x1, y0], [x1 - bevel, y0 + bevel]], np.int32)
                side_poly = np.array([[x1 - bevel, y0 + bevel], [x1, y0],
                                      [x1, y1 - bevel], [x1 - bevel, y1]], np.int32)
                for poly, color in ((front_poly, front), (top_poly, top), (side_poly, side)):
                    cv2.fillPoly(out, [poly], color)
                    cv2.fillPoly(mask, [poly], 255)
                cv2.polylines(out, [front_poly, top_poly, side_poly], True, (38, 31, 25), 2)
                progress = float(snapshot["break_progress"])
                stages = int(np.floor(progress * 5 + 1e-6))
                for stage in range(stages):
                    dx = int((stage - 2) * size * 0.11)
                    cv2.line(out, (px + dx, py - half // 3),
                             (px - dx // 2, py + half // 3), (52, 42, 34), 2)
                    cv2.line(mask, (px + dx, py - half // 3),
                             (px - dx // 2, py + half // 3), 255, 3)
                if any(event.kind == "block_damaged" for event in bridge_result.events):
                    cv2.rectangle(out, (x0, y0), (x1, y1), (235, 216, 126), 2)
                    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, 2)
                # OpenCV polygon/line thickness extends outside the filled faces.
                # Return a conservative geometry mask that explicitly covers it.
                mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        if not np.array_equal(world_frame, source):
            raise AssertionError("proxy compose mutated the model-owned world frame")
        return ProxyRenderResult(out, mask, (perf_counter() - t0) * 1000,
                                 visible, int(snapshot["target_instance_id"]), bbox)
