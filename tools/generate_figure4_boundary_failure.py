"""Build an honest single-column boundary-failure figure from real world frames."""
from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "outputs/state_spine_visual_coupler_v1_20260716"
CANONICAL = ROOT / "outputs/visual_coupler_f02_large_angle_object_transport_pilot/turn_intact_19_world.png"
BOUNDARY = ROOT / "outputs/visual_coupler_f02_large_angle_object_transport_pilot_turn19_cam0p27/turn_intact_19_world.png"
OUTPUT = PACKAGE / "figures/figure4_boundary_failure"
ASSETS = OUTPUT / "assets"

WIDTH, HEIGHT = 246.0, 151.0  # Single column: 8.68 cm x 5.33 cm.
MARGIN, GAP = 5.0, 8.0
CELL_W = (WIDTH - 2 * MARGIN - GAP) / 2
CELL_H = CELL_W / (640.0 / 360.0)
TOP = 25.0
LEFT_X = MARGIN
RIGHT_X = LEFT_X + CELL_W + GAP
GREEN, RED, DARK, GREY = "#4c8065", "#b94d45", "#272c2e", "#626a6d"
FONT_REGULAR = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
FONT_BOLD = Path("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf")


def data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def text_svg(x: float, y: float, value: str, size: float, color: str,
             weight: str = "normal", anchor: str = "start") -> str:
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="Times New Roman, Times, serif" '
            f'font-size="{size:.2f}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}">{html.escape(value)}</text>')


def load_images() -> tuple[Image.Image, Image.Image]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    canonical = Image.open(CANONICAL).convert("RGB")
    boundary = Image.open(BOUNDARY).convert("RGB")
    if canonical.size != boundary.size or canonical.size != (640, 360):
        raise RuntimeError("expected matched 640x360 generated-world frames")
    canonical.save(ASSETS / "canonical_turn_intact_19_world.png")
    boundary.save(ASSETS / "boundary_turn_intact_19_world.png")
    return canonical, boundary


def marker_svg(x: float, y: float, color: str, label: str) -> list[str]:
    return [
        f'<circle cx="{x:.2f}" cy="{y - 1.8:.2f}" r="1.5" fill="{color}"/>',
        text_svg(x + 4.3, y, label, 5.8, color),
    ]


def build_svg(canonical: Image.Image, boundary: Image.Image) -> None:
    # Reported target-like boundary component is [0, 172, 64, 60].  The box
    # is expanded vertically to encompass all visible residual texture.
    box_x = RIGHT_X + CELL_W * (3 / 640)
    box_y = TOP + CELL_H * (96 / 360)
    box_w = CELL_W * (65 / 640)
    box_h = CELL_H * (138 / 360)
    arrow_end_x, arrow_end_y = box_x + box_w, box_y + box_h * 0.34
    arrow_start_x, arrow_start_y = RIGHT_X + CELL_W * 0.54, TOP + CELL_H * 0.19
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.2f}pt" height="{HEIGHT:.2f}pt" '
        f'viewBox="0 0 {WIDTH:.2f} {HEIGHT:.2f}">',
        '<rect width="100%" height="100%" fill="white"/>',
        text_svg(LEFT_X, 8.5, "(a) Canonical trajectory", 7.1, DARK, "bold"),
        text_svg(LEFT_X + CELL_W, 8.5, "PASS", 6.3, GREEN, "bold", "end"),
        text_svg(LEFT_X, 17.0, "camera action 0.30; total rotation 83.6 degrees", 5.4, GREY),
        text_svg(RIGHT_X, 8.5, "(b) Boundary perturbation", 7.1, DARK, "bold"),
        text_svg(RIGHT_X + CELL_W, 8.5, "NO-GO", 6.3, RED, "bold", "end"),
        text_svg(RIGHT_X, 17.0, "camera action 0.27; total rotation 75.2 degrees", 5.4, GREY),
        f'<image x="{LEFT_X:.2f}" y="{TOP:.2f}" width="{CELL_W:.2f}" height="{CELL_H:.2f}" '
        f'href="{data_uri(canonical)}" preserveAspectRatio="none"/>',
        f'<rect x="{LEFT_X:.2f}" y="{TOP:.2f}" width="{CELL_W:.2f}" height="{CELL_H:.2f}" '
        'fill="none" stroke="#262b2d" stroke-width="0.55"/>',
        f'<image x="{RIGHT_X:.2f}" y="{TOP:.2f}" width="{CELL_W:.2f}" height="{CELL_H:.2f}" '
        f'href="{data_uri(boundary)}" preserveAspectRatio="none"/>',
        f'<rect x="{RIGHT_X:.2f}" y="{TOP:.2f}" width="{CELL_W:.2f}" height="{CELL_H:.2f}" '
        'fill="none" stroke="#262b2d" stroke-width="0.55"/>',
        f'<rect x="{box_x:.2f}" y="{box_y:.2f}" width="{box_w:.2f}" height="{box_h:.2f}" '
        f'fill="none" stroke="{RED}" stroke-width="0.85"/>',
        f'<line x1="{arrow_start_x:.2f}" y1="{arrow_start_y:.2f}" x2="{arrow_end_x:.2f}" '
        f'y2="{arrow_end_y:.2f}" stroke="{RED}" stroke-width="0.65"/>',
        f'<path d="M {arrow_end_x:.2f} {arrow_end_y:.2f} l 3 -1.4 l -1.5 3 z" fill="{RED}"/>',
        text_svg(arrow_start_x - 1.0, arrow_start_y - 2.2, "residual target texture", 5.5, RED, "normal", "middle"),
    ]
    content += marker_svg(LEFT_X, TOP + CELL_H + 12.0, GREEN, "State Spine: out of frustum")
    content += marker_svg(LEFT_X, TOP + CELL_H + 21.0, GREEN, "Generated target: absent")
    content += marker_svg(RIGHT_X, TOP + CELL_H + 12.0, RED, "State Spine: out of frustum")
    divider = TOP + CELL_H + 30.0
    content += [
        f'<line x1="{MARGIN}" y1="{divider:.2f}" x2="{WIDTH - MARGIN}" y2="{divider:.2f}" '
        'stroke="#c8cccd" stroke-width="0.5"/>',
        text_svg(MARGIN, divider + 11.0, "Only camera action changes: 0.30 -> 0.27 (83.6 -> 75.2 degrees).", 5.6, GREY),
        text_svg(MARGIN, divider + 20.0, "Boundary residual retained; excluded from the main success claim.", 5.6, RED),
        '</svg>',
    ]
    (OUTPUT / "figure4_boundary_failure.svg").write_text("\n".join(content), encoding="utf-8")


def build_pdf(canonical: Image.Image, boundary: Image.Image) -> None:
    pdf = canvas.Canvas(str(OUTPUT / "figure4_boundary_failure.pdf"), pagesize=(WIDTH, HEIGHT))
    pdf.setTitle("Figure 4: Boundary failure")

    def py(top: float) -> float:
        return HEIGHT - top

    def title(x: float, label: str, status: str, color: str, sub: str) -> None:
        pdf.setFillColor(HexColor(DARK)); pdf.setFont("Times-Bold", 7.1)
        pdf.drawString(x, py(8.5), label)
        pdf.setFillColor(HexColor(color)); pdf.setFont("Times-Bold", 6.3)
        pdf.drawRightString(x + CELL_W, py(8.5), status)
        pdf.setFillColor(HexColor(GREY)); pdf.setFont("Times-Roman", 5.4)
        pdf.drawString(x, py(17.0), sub)

    title(LEFT_X, "(a) Canonical trajectory", "PASS", GREEN,
          "camera action 0.30; total rotation 83.6 degrees")
    title(RIGHT_X, "(b) Boundary perturbation", "NO-GO", RED,
          "camera action 0.27; total rotation 75.2 degrees")
    for x, image in ((LEFT_X, canonical), (RIGHT_X, boundary)):
        pdf.drawImage(ImageReader(image), x, HEIGHT - TOP - CELL_H, CELL_W, CELL_H, mask="auto")
        pdf.setStrokeColor(HexColor("#262b2d")); pdf.setLineWidth(0.55)
        pdf.rect(x, HEIGHT - TOP - CELL_H, CELL_W, CELL_H, stroke=1, fill=0)

    box_x = RIGHT_X + CELL_W * (3 / 640); box_y = TOP + CELL_H * (96 / 360)
    box_w = CELL_W * (65 / 640); box_h = CELL_H * (138 / 360)
    pdf.setStrokeColor(HexColor(RED)); pdf.setLineWidth(0.85)
    pdf.rect(box_x, HEIGHT - box_y - box_h, box_w, box_h, stroke=1, fill=0)
    sx, sy = RIGHT_X + CELL_W * 0.54, TOP + CELL_H * 0.19
    ex, ey = box_x + box_w, box_y + box_h * 0.34
    pdf.setLineWidth(0.65); pdf.line(sx, py(sy), ex, py(ey))
    arrow = pdf.beginPath()
    arrow.moveTo(ex, py(ey))
    arrow.lineTo(ex + 3.0, py(ey - 1.4))
    arrow.lineTo(ex + 1.5, py(ey + 1.6))
    arrow.close()
    pdf.setFillColor(HexColor(RED)); pdf.drawPath(arrow, stroke=0, fill=1)
    pdf.setFillColor(HexColor(RED)); pdf.setFont("Times-Roman", 5.5)
    pdf.drawCentredString(sx - 1.0, py(sy - 2.2), "residual target texture")

    def marker(x: float, y: float, color: str, label: str) -> None:
        pdf.setFillColor(HexColor(color)); pdf.circle(x, py(y - 1.8), 1.5, stroke=0, fill=1)
        pdf.setFont("Times-Roman", 5.8); pdf.drawString(x + 4.3, py(y), label)

    marker(LEFT_X, TOP + CELL_H + 12.0, GREEN, "State Spine: out of frustum")
    marker(LEFT_X, TOP + CELL_H + 21.0, GREEN, "Generated target: absent")
    marker(RIGHT_X, TOP + CELL_H + 12.0, RED, "State Spine: out of frustum")
    divider = TOP + CELL_H + 30.0
    pdf.setStrokeColor(HexColor("#c8cccd")); pdf.setLineWidth(0.5)
    pdf.line(MARGIN, py(divider), WIDTH - MARGIN, py(divider))
    pdf.setFillColor(HexColor(GREY)); pdf.setFont("Times-Roman", 5.6)
    pdf.drawString(MARGIN, py(divider + 11.0), "Only camera action changes: 0.30 -> 0.27 (83.6 -> 75.2 degrees).")
    pdf.setFillColor(HexColor(RED))
    pdf.drawString(MARGIN, py(divider + 20.0), "Boundary residual retained; excluded from the main success claim.")
    pdf.showPage(); pdf.save()


def build_png(canonical: Image.Image, boundary: Image.Image) -> None:
    scale = 4
    result = Image.new("RGB", (round(WIDTH * scale), round(HEIGHT * scale)), "white")
    draw = ImageDraw.Draw(result)
    regular = ImageFont.truetype(str(FONT_REGULAR), round(5.8 * scale))
    bold = ImageFont.truetype(str(FONT_BOLD), round(7.1 * scale))
    status = ImageFont.truetype(str(FONT_BOLD), round(6.3 * scale))
    sub = ImageFont.truetype(str(FONT_REGULAR), round(5.4 * scale))

    def xy(x: float, y: float) -> tuple[int, int]: return round(x * scale), round(y * scale)
    def panel_title(x: float, label: str, stat: str, color: str, subtitle: str) -> None:
        draw.text(xy(x, 2.0), label, fill=DARK, font=bold)
        draw.text(xy(x + CELL_W, 2.0), stat, fill=color, font=status, anchor="ra")
        draw.text(xy(x, 12.0), subtitle, fill=GREY, font=sub)
    panel_title(LEFT_X, "(a) Canonical trajectory", "PASS", GREEN,
                "camera action 0.30; total rotation 83.6 degrees")
    panel_title(RIGHT_X, "(b) Boundary perturbation", "NO-GO", RED,
                "camera action 0.27; total rotation 75.2 degrees")
    for x, image in ((LEFT_X, canonical), (RIGHT_X, boundary)):
        tile = image.resize((round(CELL_W * scale), round(CELL_H * scale)), Image.Resampling.LANCZOS)
        result.paste(tile, xy(x, TOP))
        draw.rectangle((*xy(x, TOP), *xy(x + CELL_W, TOP + CELL_H)), outline="#262b2d", width=round(0.55 * scale))
    box_x = RIGHT_X + CELL_W * (3 / 640); box_y = TOP + CELL_H * (96 / 360)
    box_w = CELL_W * (65 / 640); box_h = CELL_H * (138 / 360)
    draw.rectangle((*xy(box_x, box_y), *xy(box_x + box_w, box_y + box_h)), outline=RED, width=round(0.85 * scale))
    sx, sy = RIGHT_X + CELL_W * 0.54, TOP + CELL_H * 0.19
    ex, ey = box_x + box_w, box_y + box_h * 0.34
    draw.line([xy(sx, sy), xy(ex, ey)], fill=RED, width=round(0.65 * scale))
    draw.polygon([xy(ex, ey), xy(ex + 3.0, ey - 1.4), xy(ex + 1.5, ey + 1.6)], fill=RED)
    draw.text(xy(sx - 1.0, sy - 8.0), "residual target texture", fill=RED, font=regular, anchor="ma")
    def marker(x: float, y: float, color: str, label: str) -> None:
        cx, cy = xy(x, y - 1.8); r = round(1.5 * scale)
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=color)
        draw.text(xy(x + 4.3, y - 6.0), label, fill=color, font=regular)
    marker(LEFT_X, TOP + CELL_H + 12.0, GREEN, "State Spine: out of frustum")
    marker(LEFT_X, TOP + CELL_H + 21.0, GREEN, "Generated target: absent")
    marker(RIGHT_X, TOP + CELL_H + 12.0, RED, "State Spine: out of frustum")
    divider = TOP + CELL_H + 30.0
    draw.line([xy(MARGIN, divider), xy(WIDTH - MARGIN, divider)], fill="#c8cccd", width=round(0.5 * scale))
    draw.text(xy(MARGIN, divider + 4.0), "Only camera action changes: 0.30 -> 0.27 (83.6 -> 75.2 degrees).", fill=GREY, font=regular)
    draw.text(xy(MARGIN, divider + 13.0), "Boundary residual retained; excluded from the main success claim.", fill=RED, font=regular)
    result.save(OUTPUT / "figure4_boundary_failure_300dpi.png", dpi=(300, 300))


def write_latex() -> None:
    latex = r"""\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/figure4_boundary_failure/figure4_boundary_failure.pdf}
  \caption{Boundary failure under a camera-trajectory perturbation. Under the
  canonical trajectory, the target is visually absent after leaving the view.
  When only the camera-action magnitude is changed, a small target-like texture
  remains at the image boundary although State Spine reports the target outside
  the frustum. This failure is retained and excluded from the main success claim.}
  \label{fig:boundary}
\end{figure}
"""
    (OUTPUT / "figure4_latex.tex").write_text(latex, encoding="utf-8")


def main() -> None:
    canonical, boundary = load_images()
    build_svg(canonical, boundary)
    build_pdf(canonical, boundary)
    build_png(canonical, boundary)
    write_latex()


if __name__ == "__main__":
    main()
