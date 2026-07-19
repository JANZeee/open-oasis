"""Build Figure 1 from authentic frames of the supplied OASIS interaction video."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FRAME_DIR = Path("/private/tmp/oasis-frames")
OUT = ROOT / "outputs/state_spine_visual_coupler_v1_20260716/figures/figure1_state_spine_visual_coupler"
ASSETS = OUT / "assets"

# Crop tightly to the visual content (including the small footer annotations).
W, H = 496.063, 117.0  # points
MARGIN, GAP = 4.0, 5.0
PANEL_W = (W - 2 * MARGIN - 5 * GAP) / 6
PANEL_H, PANEL_Y = 37.0, 68.0

DARK = "#202326"
GRAY = "#73777C"
LIGHT_GRAY = "#D8DADD"
BLUE = "#557A99"
BLUE_FILL = "#EAF1F6"
ORANGE = "#B8733E"
ORANGE_FILL = "#F8EDE4"
GREEN = "#4F8061"
WHITE = "#FFFFFF"

PANELS = [
    ("000", "(a) Intact", "Object: present"),
    ("019", "(b) Turn Away", "Object: outside view"),
    ("039", "(c) Intact Revisit", "Object: present, same identity"),
    ("041", "(d) Valid Hit", "Hit = true; damage \\u2192 1"),
    ("043", "(e) Destroyed", "destroy \\u2192 inventory +1"),
    ("082", "(f) Destroyed Revisit: No Resurrection", "Object: absent"),
]


def panel_x(i: int) -> float:
    return MARGIN + i * (PANEL_W + GAP)


def rgb(hex_color: str) -> HexColor:
    return HexColor(hex_color)


def crop_source_frames() -> dict[str, Path]:
    """Crop all frames identically to remove the native HUD while preserving the world."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    cropped: dict[str, Path] = {}
    for index, _, _ in PANELS:
        source = FRAME_DIR / f"frame_{index}.png"
        if not source.exists():
            raise FileNotFoundError(f"Missing extracted source frame: {source}")
        image = Image.open(source).convert("RGB")
        # Native 640x360 video HUD begins below this crop in all selected frames.
        image = image.crop((0, 0, 640, 282))
        destination = ASSETS / f"frame_{index}_world_crop.png"
        image.save(destination, optimize=True)
        cropped[index] = destination
    return cropped


def arrow_pdf(c: canvas.Canvas, x1: float, y: float, x2: float, color: str = GRAY) -> None:
    c.setStrokeColor(rgb(color))
    c.setFillColor(rgb(color))
    c.setLineWidth(0.55)
    c.line(x1, y, x2 - 2.2, y)
    c.line(x2 - 2.2, y, x2 - 4.1, y + 1.25)
    c.line(x2 - 2.2, y, x2 - 4.1, y - 1.25)


def state_label_pdf(c: canvas.Canvas, x: float, y: float, panel: int, default: str) -> None:
    """Draw the two transition labels with a vector arrow (Type 1 Times lacks U+2192)."""
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Roman", 5.15)
    if panel not in {3, 4}:
        c.drawCentredString(x, y, default)
        return
    left, right = (("Hit = true; damage", "1") if panel == 3 else ("destroy", "inventory +1"))
    left_w = pdfmetrics.stringWidth(left, "Times-Roman", 5.15)
    right_w = pdfmetrics.stringWidth(right, "Times-Roman", 5.15)
    arrow_w = 7.2
    start = x - (left_w + arrow_w + right_w) / 2
    c.drawString(start, y, left)
    arrow_pdf(c, start + left_w + 1.2, y + 1.55, start + left_w + arrow_w - 0.7, DARK)
    c.drawString(start + left_w + arrow_w, y, right)


def crosshair_pdf(c: canvas.Canvas, cx: float, cy: float) -> None:
    c.setStrokeColor(rgb("#F7F7F7"))
    c.setLineWidth(1.15)
    for a, b in [(6.0, 2.2), (-6.0, -2.2)]:
        c.line(cx + a, cy, cx + b, cy)
        c.line(cx, cy + a, cx, cy + b)
    c.setStrokeColor(rgb(DARK))
    c.setLineWidth(0.45)
    for a, b in [(6.0, 2.2), (-6.0, -2.2)]:
        c.line(cx + a, cy, cx + b, cy)
        c.line(cx, cy + a, cx, cy + b)


def hud_pdf(c: canvas.Canvas, x: float, y: float, kind: str) -> None:
    """Small conventional-rendering cue; it never covers the generated target."""
    c.setStrokeColor(rgb(DARK))
    c.setLineWidth(0.45)
    c.setFillColor(rgb(WHITE))
    c.roundRect(x, y, 18.0, 5.8, 0.8, fill=1, stroke=1)
    if kind == "tool":
        c.setFillColor(rgb(ORANGE_FILL))
        c.rect(x + 0.8, y + 0.8, 4.1, 4.1, fill=1, stroke=0)
        c.setFillColor(rgb(DARK))
        c.setFont("Times-Roman", 4.25)
        c.drawString(x + 6.0, y + 1.35, "tool selected")
    else:
        c.setFillColor(rgb(BLUE_FILL))
        c.rect(x + 0.8, y + 0.8, 4.1, 4.1, fill=1, stroke=0)
        c.setFillColor(rgb(GREEN))
        c.setFont("Times-Bold", 5.0)
        c.drawString(x + 6.0, y + 1.1, "+1")
        c.setFillColor(rgb(DARK))
        c.setFont("Times-Roman", 4.15)
        c.drawString(x + 11.3, y + 1.35, "inv.")


def check_pdf(c: canvas.Canvas, x: float, y: float, label: str) -> None:
    c.setFillColor(rgb(GREEN))
    c.circle(x, y, 3.0, fill=1, stroke=0)
    c.setStrokeColor(rgb(WHITE))
    c.setLineWidth(0.75)
    c.line(x - 1.3, y, x - 0.25, y - 1.0)
    c.line(x - 0.25, y - 1.0, x + 1.55, y + 1.25)
    c.setFillColor(rgb(GREEN))
    c.setFont("Times-Roman", 4.75)
    c.drawString(x + 4.0, y - 1.65, label)


def make_pdf(crops: dict[str, Path]) -> Path:
    path = OUT / "figure1_state_spine_visual_coupler.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
    c.setTitle("State Spine - Visual Coupler Figure 1")
    c.setAuthor("Open OASIS experiment")
    c.setFillColor(rgb(WHITE))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    # Six equally cropped, authentic world frames.
    for i, (index, title, state) in enumerate(PANELS):
        x = panel_x(i)
        c.drawImage(ImageReader(str(crops[index])), x, PANEL_Y, width=PANEL_W, height=PANEL_H, mask="auto")
        c.setStrokeColor(rgb(DARK))
        c.setLineWidth(0.5)
        c.rect(x, PANEL_Y, PANEL_W, PANEL_H, fill=0, stroke=1)
        c.setFillColor(rgb(DARK))
        c.setFont("Times-Bold", 5.45 if i != 5 else 4.55)
        c.drawCentredString(x + PANEL_W / 2, PANEL_Y + PANEL_H + 4.0, title)
        state_label_pdf(c, x + PANEL_W / 2, PANEL_Y - 7.4, i, state)

    # Temporal arrows - thin and intentionally quiet.
    for i in range(5):
        arrow_pdf(c, panel_x(i) + PANEL_W + 0.8, PANEL_Y + PANEL_H / 2, panel_x(i + 1) - 0.8)

    # Highlight the two revisit checks without changing generated pixels.
    check_pdf(c, panel_x(2) + 4.7, PANEL_Y + PANEL_H - 4.8, "persistent presence")
    check_pdf(c, panel_x(5) + 4.7, PANEL_Y + PANEL_H - 4.8, "persistent absence")

    # Stable traditional render overlay only at interaction steps.
    # Frame 041's target center in crop coordinates is approximately (316, 188).
    x_hit = panel_x(3)
    crosshair_pdf(c, x_hit + PANEL_W * 316 / 640, PANEL_Y + PANEL_H * (1 - 188 / 282))

    # Minimal system attribution band.
    band_y, band_h = 21.0, 29.5
    c.setStrokeColor(rgb(LIGHT_GRAY))
    c.setLineWidth(0.55)
    c.line(MARGIN, band_y + band_h, W - MARGIN, band_y + band_h)
    c.line(MARGIN, band_y, W - MARGIN, band_y)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Roman", 6.55)
    c.drawCentredString(44, band_y + 17.4, "Action + camera")
    arrow_pdf(c, 76.0, band_y + 17.8, 94.0, ORANGE)

    c.setFillColor(rgb(ORANGE_FILL))
    c.setStrokeColor(rgb(ORANGE))
    c.roundRect(96, band_y + 8.5, 98, 18.5, 2.4, fill=1, stroke=1)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Bold", 7.45)
    c.drawCentredString(145, band_y + 19.2, "State Spine")
    c.setFont("Times-Roman", 5.45)
    c.drawCentredString(145, band_y + 11.8, "authoritative object state")
    arrow_pdf(c, 196.0, band_y + 17.8, 214.0, BLUE)

    c.setFillColor(rgb(BLUE_FILL))
    c.setStrokeColor(rgb(BLUE))
    c.roundRect(216, band_y + 8.5, 142, 18.5, 2.4, fill=1, stroke=1)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Bold", 7.25)
    c.drawCentredString(287, band_y + 19.2, "Visual Coupler")
    c.setFont("Times-Roman", 5.05)
    c.drawCentredString(287, band_y + 11.8, "version-matched local memory")
    arrow_pdf(c, 360.0, band_y + 17.8, 378.0, BLUE)

    c.setFillColor(rgb(BLUE_FILL))
    c.setStrokeColor(rgb(BLUE))
    c.roundRect(380, band_y + 8.5, 108, 18.5, 2.4, fill=1, stroke=1)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Bold", 7.15)
    c.drawCentredString(434, band_y + 19.2, "Frozen OASIS")
    c.setFont("Times-Roman", 5.2)
    c.drawCentredString(434, band_y + 11.8, "generated world frame")

    c.setFillColor(rgb(GRAY))
    c.setFont("Times-Italic", 5.35)
    c.drawRightString(W - MARGIN, 6.0, "Traditional rendering: crosshair, hand, tool, and inventory UI")
    c.setFillColor(rgb(GREEN))
    c.setFont("Times-Roman", 5.35)
    c.drawString(MARGIN, 6.0, "green: verified persistence / inventory +1")
    c.showPage()
    c.save()
    return path


def svg_image_data(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def svg_text(x: float, y: float, value: str, size: float, *, bold: bool = False, anchor: str = "middle", color: str = DARK, italic: bool = False) -> str:
    weight = "700" if bold else "400"
    style = "font-style:italic;" if italic else ""
    return f'<text x="{x:.3f}" y="{y:.3f}" text-anchor="{anchor}" font-family="Times New Roman, Times, serif" font-size="{size:.3f}" font-weight="{weight}" fill="{color}" style="{style}">{escape(value)}</text>'


def svg_arrow(x1: float, y: float, x2: float, color: str = GRAY) -> str:
    return (f'<path d="M {x1:.3f} {y:.3f} L {x2 - 2.2:.3f} {y:.3f} M {x2 - 4.1:.3f} {y + 1.25:.3f} L {x2 - 2.2:.3f} {y:.3f} L {x2 - 4.1:.3f} {y - 1.25:.3f}" '
            f'fill="none" stroke="{color}" stroke-width="0.55" stroke-linecap="round" stroke-linejoin="round"/>')


def svg_state_label(x: float, y: float, panel: int, default: str) -> str:
    if panel not in {3, 4}:
        return svg_text(x, y, default, 5.15)
    left, right = (("Hit = true; damage", "1") if panel == 3 else ("destroy", "inventory +1"))
    # A small vector arrow avoids font-dependent Unicode-arrow substitution.
    # Approximate advance is sufficient here because this is an editable SVG.
    left_w, right_w, arrow_w = len(left) * 2.47, len(right) * 2.47, 7.2
    start = x - (left_w + arrow_w + right_w) / 2
    return (svg_text(start, y, left, 5.15, anchor="start")
            + svg_arrow(start + left_w + 1.2, y - 1.55, start + left_w + arrow_w - .7, DARK)
            + svg_text(start + left_w + arrow_w, y, right, 5.15, anchor="start"))


def svg_hud(x: float, y: float, kind: str) -> str:
    if kind == "tool":
        content = (f'<rect x="{x + .8:.3f}" y="{y + .8:.3f}" width="4.1" height="4.1" fill="{ORANGE_FILL}"/>'
                   + svg_text(x + 6.0, y + 4.45, "tool selected", 4.25, anchor="start"))
    else:
        content = (f'<rect x="{x + .8:.3f}" y="{y + .8:.3f}" width="4.1" height="4.1" fill="{BLUE_FILL}"/>'
                   + svg_text(x + 6.0, y + 4.65, "+1", 5.0, bold=True, anchor="start", color=GREEN)
                   + svg_text(x + 11.3, y + 4.45, "inv.", 4.15, anchor="start"))
    return f'<g><rect x="{x:.3f}" y="{y:.3f}" width="18" height="5.8" rx="0.8" fill="white" stroke="{DARK}" stroke-width="0.45"/>{content}</g>'


def svg_check(x: float, y: float, label: str) -> str:
    return (f'<g><circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{GREEN}"/>'
            f'<path d="M {x - 1.3:.3f} {y:.3f} L {x - .25:.3f} {y - 1:.3f} L {x + 1.55:.3f} {y + 1.25:.3f}" fill="none" stroke="white" stroke-width="0.75"/>'
            + svg_text(x + 4, y + 1.65, label, 4.75, anchor="start", color=GREEN) + "</g>")


def make_svg(crops: dict[str, Path]) -> Path:
    path = OUT / "figure1_state_spine_visual_coupler.svg"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="175mm" height="66.5mm" viewBox="0 0 {W:.3f} {H:.3f}">',
        f'<rect width="{W:.3f}" height="{H:.3f}" fill="white"/>',
    ]
    # SVG uses top-left coordinates; map PDF y positions using H - y.
    for i, (index, title, state) in enumerate(PANELS):
        x = panel_x(i)
        y = H - PANEL_Y - PANEL_H
        data = svg_image_data(crops[index])
        parts.append(f'<image x="{x:.3f}" y="{y:.3f}" width="{PANEL_W:.3f}" height="{PANEL_H:.3f}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{data}"/>')
        parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{PANEL_W:.3f}" height="{PANEL_H:.3f}" fill="none" stroke="{DARK}" stroke-width="0.5"/>')
        parts.append(svg_text(x + PANEL_W / 2, H - (PANEL_Y + PANEL_H + 4.0), title, 5.45 if i != 5 else 4.55, bold=True))
        parts.append(svg_state_label(x + PANEL_W / 2, H - (PANEL_Y - 7.4), i, state))
    for i in range(5):
        parts.append(svg_arrow(panel_x(i) + PANEL_W + .8, H - (PANEL_Y + PANEL_H / 2), panel_x(i + 1) - .8))
    # revisit checks
    parts.append(svg_check(panel_x(2) + 4.7, H - (PANEL_Y + PANEL_H - 4.8), "persistent presence"))
    parts.append(svg_check(panel_x(5) + 4.7, H - (PANEL_Y + PANEL_H - 4.8), "persistent absence"))
    # crosshair on frame d
    cx = panel_x(3) + PANEL_W * 316 / 640
    cy = H - (PANEL_Y + PANEL_H * (1 - 188 / 282))
    for color, width in [("#F7F7F7", 1.15), (DARK, .45)]:
        parts.append(f'<path d="M {cx - 6:.3f} {cy:.3f} L {cx - 2.2:.3f} {cy:.3f} M {cx + 2.2:.3f} {cy:.3f} L {cx + 6:.3f} {cy:.3f} M {cx:.3f} {cy - 6:.3f} L {cx:.3f} {cy - 2.2:.3f} M {cx:.3f} {cy + 2.2:.3f} L {cx:.3f} {cy + 6:.3f}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    parts.append(svg_hud(panel_x(3) + 2, H - (PANEL_Y + 2 + 5.8), "tool"))
    parts.append(svg_hud(panel_x(4) + 2, H - (PANEL_Y + 2 + 5.8), "inventory"))
    # attribution band
    by, bh = H - 55.0 - 29.5, 29.5
    parts.append(f'<path d="M {MARGIN} {by:.3f} H {W - MARGIN:.3f} M {MARGIN} {by + bh:.3f} H {W - MARGIN:.3f}" stroke="{LIGHT_GRAY}" stroke-width="0.55"/>')
    parts.append(svg_text(44, by + 17.4, "Action + camera", 6.55))
    parts.append(svg_arrow(76, by + 17.8, 94, ORANGE))
    def node(x: float, width: float, fill: str, stroke: str, title: str, subtitle: str, title_size: float, subtitle_size: float) -> None:
        parts.append(f'<rect x="{x}" y="{by + 8.5:.3f}" width="{width}" height="18.5" rx="2.4" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(svg_text(x + width / 2, by + 19.2, title, title_size, bold=True))
        parts.append(svg_text(x + width / 2, by + 11.8, subtitle, subtitle_size))
    node(96, 98, ORANGE_FILL, ORANGE, "State Spine", "authoritative object state", 7.45, 5.45)
    parts.append(svg_arrow(196, by + 17.8, 214, BLUE))
    node(216, 142, BLUE_FILL, BLUE, "Visual Coupler", "version-matched local memory", 7.25, 5.05)
    parts.append(svg_arrow(360, by + 17.8, 378, BLUE))
    node(380, 108, BLUE_FILL, BLUE, "Frozen OASIS", "generated world frame", 7.15, 5.2)
    parts.append(svg_text(W - MARGIN, H - 40.2, "Traditional rendering: crosshair, hand, tool, and inventory UI", 5.35, anchor="end", color=GRAY, italic=True))
    parts.append(svg_text(MARGIN, H - 40.2, "green: verified persistence / inventory +1", 5.35, anchor="start", color=GREEN))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    crops = crop_source_frames()
    pdf = make_pdf(crops)
    svg = make_svg(crops)
    print(pdf)
    print(svg)


if __name__ == "__main__":
    main()
