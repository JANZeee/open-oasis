"""Deterministic Minecraft-style foreground compositor.

OASIS owns only ``world_rgb``.  This module removes the unstable generated
HUD/viewmodel from the *presentation copy* and draws exact, state-driven UI and
first-person foreground.  The composed image must never be fed back into the
world model.
"""
from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np

from open_oasis.state_spine.voxel_schema import HOTBAR_ITEMS


@dataclass
class HybridUIState:
    selected_slot: int = 3
    health: int = 10
    hunger: int = 10
    attack: bool = False
    use: bool = False
    inventory: dict = field(default_factory=dict)


class HybridRenderer:
    """Pixel-stable HUD + viewmodel renderer for 640x360 Oasis frames."""

    ITEMS = HOTBAR_ITEMS

    def __init__(self, width=640, height=360, erase_generated=True):
        if (width, height) != (640, 360):
            raise ValueError("the current hybrid layout is calibrated for 640x360")
        self.width = width
        self.height = height
        self.erase_generated = erase_generated
        self._mask = self._make_foreground_mask()
        self.last_ms = 0.0

    def _make_foreground_mask(self):
        mask = np.zeros((self.height, self.width), np.uint8)
        # Generated label/hearts/hunger/hotbar region.
        cv2.rectangle(mask, (218, 292), (425, 359), 255, -1)
        # Generated right-hand/tool region.  Keep the upper-left edge diagonal so
        # less real world content is discarded.
        hand = np.array([[548, 264], [639, 262], [639, 359], [492, 359], [522, 320]], np.int32)
        cv2.fillConvexPoly(mask, hand, 255)
        return mask

    @property
    def mask(self):
        return self._mask.copy()

    def clean_presentation_copy(self, world_rgb):
        """Remove generated foreground without modifying the model-owned frame."""
        out = np.ascontiguousarray(world_rgb.copy())
        if self.erase_generated:
            # TELEA is only presentation-side. The large hand hole is subsequently
            # covered by the deterministic viewmodel, so its texture need not be exact.
            out = cv2.inpaint(out, self._mask, 3, cv2.INPAINT_TELEA)
        return out

    @staticmethod
    def _pixel_rect(img, xyxy, color, outline=(24, 24, 24), thickness=1):
        x0, y0, x1, y1 = xyxy
        cv2.rectangle(img, (x0, y0), (x1, y1), outline, -1)
        cv2.rectangle(img, (x0 + thickness, y0 + thickness),
                      (x1 - thickness, y1 - thickness), color, -1)

    @staticmethod
    def _heart(img, x, y, full=True):
        dark = (32, 20, 24)
        color = (218, 38, 49) if full else (70, 54, 58)
        pts = np.array([[x, y + 2], [x + 2, y], [x + 4, y], [x + 5, y + 2],
                        [x + 6, y], [x + 8, y], [x + 10, y + 2], [x + 10, y + 5],
                        [x + 5, y + 10], [x, y + 5]], np.int32)
        cv2.fillPoly(img, [pts], dark)
        inner = pts.copy()
        inner[:, 0] = x + ((inner[:, 0] - x) * 8 // 10) + 1
        inner[:, 1] = y + ((inner[:, 1] - y) * 8 // 10) + 1
        cv2.fillPoly(img, [inner], color)

    @staticmethod
    def _drumstick(img, x, y, full=True):
        color = (151, 78, 35) if full else (67, 55, 48)
        cv2.circle(img, (x + 6, y + 4), 4, (35, 24, 20), -1)
        cv2.circle(img, (x + 6, y + 4), 3, color, -1)
        cv2.line(img, (x + 3, y + 7), (x, y + 10), (35, 24, 20), 3)
        cv2.line(img, (x + 3, y + 7), (x, y + 10), (205, 173, 126), 1)

    def _draw_item_icon(self, img, item, x, y):
        if item == "block":
            self._pixel_rect(img, (x + 4, y + 4, x + 15, y + 15), (92, 139, 60))
            cv2.line(img, (x + 5, y + 7), (x + 14, y + 7), (126, 174, 79), 2)
        elif item == "torch":
            cv2.line(img, (x + 5, y + 16), (x + 13, y + 5), (105, 67, 35), 3)
            cv2.rectangle(img, (x + 11, y + 2), (x + 16, y + 7), (244, 178, 47), -1)
        elif item == "food":
            cv2.circle(img, (x + 10, y + 10), 7, (180, 55, 39), -1)
            cv2.line(img, (x + 11, y + 3), (x + 14, y), (72, 115, 49), 2)
        elif item == "map":
            self._pixel_rect(img, (x + 3, y + 4, x + 16, y + 15), (201, 185, 127))
            cv2.line(img, (x + 7, y + 5), (x + 7, y + 14), (78, 126, 82), 1)
        elif item == "bow":
            cv2.ellipse(img, (x + 9, y + 10), (6, 9), 0, -70, 70, (121, 75, 38), 2)
            cv2.line(img, (x + 12, y + 2), (x + 12, y + 18), (205, 205, 190), 1)
        elif item != "empty":
            # sword / shovel / pickaxe share a stable diagonal handle.
            cv2.line(img, (x + 4, y + 17), (x + 13, y + 6), (83, 54, 32), 3)
            if item == "sword":
                cv2.line(img, (x + 12, y + 7), (x + 17, y + 1), (198, 205, 207), 4)
            elif item == "shovel":
                cv2.ellipse(img, (x + 15, y + 4), (4, 5), 35, 0, 360, (176, 184, 185), -1)
            else:
                cv2.line(img, (x + 10, y + 5), (x + 18, y + 7), (176, 184, 185), 4)

    def _draw_hud(self, img, state):
        # Crosshair: white with a dark one-pixel shadow, exact screen-space anchor.
        cx, cy = self.width // 2, self.height // 2
        cv2.line(img, (cx - 5, cy), (cx + 5, cy), (28, 28, 28), 3)
        cv2.line(img, (cx, cy - 5), (cx, cy + 5), (28, 28, 28), 3)
        cv2.line(img, (cx - 5, cy), (cx + 5, cy), (238, 238, 238), 1)
        cv2.line(img, (cx, cy - 5), (cx, cy + 5), (238, 238, 238), 1)

        bar_x, bar_y, slot = 221, 337, 22
        # Opaque backing guarantees generated glyphs never leak through.
        cv2.rectangle(img, (bar_x - 3, 314), (bar_x + slot * 9 + 9, 359), (20, 20, 20), -1)
        for i in range(10):
            self._heart(img, bar_x + i * 10, 316, i < state.health)
            self._drumstick(img, bar_x + 104 + i * 10, 316, i < state.hunger)
        for i, item in enumerate(self.ITEMS):
            x = bar_x + i * slot
            selected = i == state.selected_slot
            border = (245, 245, 245) if selected else (73, 73, 73)
            cv2.rectangle(img, (x, bar_y), (x + 21, bar_y + 21), border, -1)
            cv2.rectangle(img, (x + 2, bar_y + 2), (x + 19, bar_y + 19), (35, 35, 35), -1)
            self._draw_item_icon(img, item, x + 1, bar_y + 1)
            if i == 0:
                count = sum(int(v) for k, v in state.inventory.items() if int(k) != 0)
                if count:
                    cv2.putText(img, str(count), (x + 11, bar_y + 19),
                                cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 255), 1)
        label = self.ITEMS[state.selected_slot].upper()
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 0.8, 1)[0]
        tx = self.width // 2 - size[0] // 2
        cv2.putText(img, label, (tx + 1, 307), cv2.FONT_HERSHEY_PLAIN, 0.8, (20, 20, 20), 2)
        cv2.putText(img, label, (tx, 306), cv2.FONT_HERSHEY_PLAIN, 0.8, (240, 240, 240), 1)

    def _draw_viewmodel(self, img, state, frame_index):
        # Deterministic animation: no wall-clock dependence, so recorded pixels are reproducible.
        attack_phase = (frame_index % 6) / 5.0 if state.attack else 0.0
        use_phase = 1.0 if state.use else 0.0
        swing = int(round(22 * np.sin(np.pi * attack_phase)))
        lift = int(round(8 * use_phase))
        ox, oy = swing, lift

        # Blocky sleeve and hand cover the presentation-side inpaint region.
        sleeve = np.array([[548 + ox, 312 - oy], [604 + ox, 289 - oy],
                           [639, 315], [639, 359], [574 + ox, 359]], np.int32)
        hand = np.array([[525 + ox, 292 - oy], [563 + ox, 280 - oy],
                         [601 + ox, 318 - oy], [576 + ox, 347 - oy],
                         [540 + ox, 327 - oy]], np.int32)
        cv2.fillPoly(img, [sleeve], (60, 96, 131))
        cv2.polylines(img, [sleeve], True, (27, 42, 58), 2)
        cv2.fillPoly(img, [hand], (181, 128, 88))
        cv2.polylines(img, [hand], True, (76, 50, 35), 2)
        cv2.line(img, (535 + ox, 306 - oy), (574 + ox, 294 - oy), (214, 157, 109), 3)

        item = self.ITEMS[state.selected_slot]
        if item in ("sword", "shovel", "pickaxe", "torch", "axe"):
            x0, y0 = 557 + ox, 307 - oy
            x1, y1 = 600 + ox, 237 - oy
            cv2.line(img, (x0, y0), (x1, y1), (44, 29, 20), 9)
            cv2.line(img, (x0, y0), (x1, y1), (113, 73, 39), 5)
            if item == "shovel":
                cv2.ellipse(img, (604 + ox, 229 - oy), (12, 16), 35, 0, 360,
                            (171, 180, 184), -1)
                cv2.ellipse(img, (604 + ox, 229 - oy), (12, 16), 35, 0, 360,
                            (64, 68, 70), 2)
            elif item == "sword":
                cv2.line(img, (598 + ox, 240 - oy), (623 + ox, 202 - oy),
                         (195, 205, 210), 12)
                cv2.line(img, (598 + ox, 240 - oy), (623 + ox, 202 - oy),
                         (239, 244, 245), 5)
            elif item == "pickaxe":
                cv2.line(img, (586 + ox, 226 - oy), (624 + ox, 236 - oy),
                         (178, 187, 189), 9)
            elif item == "axe":
                cv2.rectangle(img, (590 + ox, 218 - oy), (620 + ox, 238 - oy),
                              (171, 180, 184), -1)
                cv2.rectangle(img, (590 + ox, 218 - oy), (620 + ox, 238 - oy),
                              (64, 68, 70), 2)
            else:
                cv2.rectangle(img, (594 + ox, 218 - oy), (610 + ox, 238 - oy),
                              (240, 157, 37), -1)

    def compose(self, world_rgb, state=None, frame_index=0):
        if world_rgb.shape != (self.height, self.width, 3) or world_rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 [360,640,3], got {world_rgb.shape}/{world_rgb.dtype}")
        state = state or HybridUIState()
        if not 0 <= state.selected_slot < len(self.ITEMS):
            raise ValueError("selected_slot must be in [0, 8]")
        t0 = perf_counter()
        out = self.clean_presentation_copy(world_rgb)
        self._draw_hud(out, state)
        self._draw_viewmodel(out, state, int(frame_index))
        self.last_ms = (perf_counter() - t0) * 1000.0
        return out

    def allowed_mask(self):
        """Conservative set of pixels presentation UI/viewmodel is allowed to modify."""
        mask = self._mask.copy()
        cv2.rectangle(mask, (218, 292), (429, 359), 255, -1)
        cx, cy = self.width // 2, self.height // 2
        cv2.rectangle(mask, (cx - 7, cy - 7), (cx + 7, cy + 7), 255, -1)
        cv2.rectangle(mask, (480, 190), (639, 359), 255, -1)
        return mask
