"""Build Figure 3 from real frames of the canonical four-way ablation video.

The source video is a 2x2 comparison: Original OASIS / State Spine only /
endpoint recall / continuous object transport.  This script extracts five
trajectory stages, crops the four generated-world panels with a common crop,
and produces editable SVG, vector-text PDF, and a 300-dpi PNG preview.
"""
from __future__ import annotations

import base64
import html
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "outputs/state_spine_visual_coupler_v1_20260716"
VIDEO = PACKAGE / "videos/ablation_4way_full_path.mp4"
EXTRACTOR = ROOT / "tools/extract_video_frames.swift"
OUTPUT = PACKAGE / "figures/figure3_ablation"
ASSETS = OUTPUT / "assets"

# Frame numbering follows the 83-action canonical trajectory:
# return_intact_10, intact_revisit, destroyed_now, return_destroyed_10,
# destroyed_revisit.  The shared initial frame is not repeated.
COLUMNS = (
    (29, ("Mid intact", "return")),
    (39, ("Intact revisit",)),
    (43, ("Destroyed now",)),
    (73, ("Mid destroyed", "return")),
    (82, ("Destroyed revisit",)),
)
ROWS = (
    ("A", "Original OASIS", "no State Spine", "#3f464a", (0, 33)),
    ("B", "State Spine only", "authoritative state", "#b8733e", (480, 33)),
    ("C", "Endpoint recall", "endpoint-only", "#4e789e", (0, 338)),
    ("D", "Full transport", "continuous transport", "#4d8064", (480, 338)),
)

# Cropping removes the video labels and footer while preserving identical
# landscape aspect ratio for every condition and stage.
CROP_W, CROP_H = 480, 213
WIDTH, HEIGHT = 496.0, 216.0  # 17.5 cm x 7.62 cm
MARGIN, LABEL_W, GRID_GAP = 5.0, 82.0, 4.0
GRID_X = MARGIN + LABEL_W + 5.0
GRID_W = WIDTH - GRID_X - MARGIN
CELL_W = (GRID_W - GRID_GAP * (len(COLUMNS) - 1)) / len(COLUMNS)
CELL_H = CELL_W / (CROP_W / CROP_H)
GRID_TOP = 25.0
ROW_GAP = 4.0
GRID_BOTTOM = GRID_TOP + len(ROWS) * CELL_H + (len(ROWS) - 1) * ROW_GAP

FONT_REGULAR = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
FONT_BOLD = Path("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf")


def extract_frames() -> None:
    """Invoke the repository's AVFoundation extractor on real video frames."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["swift", str(EXTRACTOR), str(VIDEO), str(ASSETS),
         *(str(index) for index, _ in COLUMNS)],
        cwd=ROOT, check=True,
    )


def crop_panels() -> dict[tuple[int, int], Image.Image]:
    panels: dict[tuple[int, int], Image.Image] = {}
    for column, (frame_index, _) in enumerate(COLUMNS):
        frame_path = ASSETS / f"frame_{frame_index:03d}.png"
        frame = Image.open(frame_path).convert("RGB")
        for row, (_, _, _, _, (x, y)) in enumerate(ROWS):
            tile = frame.crop((x, y, x + CROP_W, y + CROP_H))
            tile.save(ASSETS / f"panel_r{row}_c{column}.png")
            panels[row, column] = tile
    return panels


def svg_text(x: float, y: float, text: str, size: float, fill: str,
             weight: str = "normal", anchor: str = "start") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Times New Roman, Times, serif" '
        f'font-size="{size:.2f}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{html.escape(text)}</text>'
    )


def image_data_uri(image: Image.Image) -> str:
    payload = BytesIO()
    image.save(payload, format="PNG")
    return "data:image/png;base64," + base64.b64encode(payload.getvalue()).decode()


def build_svg(panels: dict[tuple[int, int], Image.Image]) -> None:
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.2f}pt" '
        f'height="{HEIGHT:.2f}pt" viewBox="0 0 {WIDTH:.2f} {HEIGHT:.2f}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for column, (_, lines) in enumerate(COLUMNS):
        center = GRID_X + column * (CELL_W + GRID_GAP) + CELL_W / 2
        for offset, line in enumerate(lines):
            elements.append(svg_text(center, 8.5 + offset * 7.0, line, 6.6,
                                     "#202426", weight="bold", anchor="middle"))
    for row, (letter, title, subtitle, color, _) in enumerate(ROWS):
        y = GRID_TOP + row * (CELL_H + ROW_GAP)
        elements.extend([
            f'<rect x="{GRID_X - 3.0:.2f}" y="{y:.2f}" width="1.8" '
            f'height="{CELL_H:.2f}" fill="{color}"/>',
            svg_text(MARGIN, y + CELL_H * 0.44, f"{letter}. {title}", 7.0,
                     color, weight="bold"),
            svg_text(MARGIN + 8.0, y + CELL_H * 0.64, subtitle, 5.5,
                     "#5f6668"),
        ])
        for column in range(len(COLUMNS)):
            x = GRID_X + column * (CELL_W + GRID_GAP)
            border = color if row >= 2 else "#7e8588"
            uri = image_data_uri(panels[row, column])
            elements.extend([
                f'<image x="{x:.2f}" y="{y:.2f}" width="{CELL_W:.2f}" '
                f'height="{CELL_H:.2f}" href="{uri}" preserveAspectRatio="none"/>',
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{CELL_W:.2f}" '
                f'height="{CELL_H:.2f}" fill="none" stroke="{border}" '
                f'stroke-width="{0.7 if row >= 2 else 0.45:.2f}"/>',
            ])
    elements.extend([
        f'<line x1="{MARGIN}" y1="{GRID_BOTTOM + 7:.2f}" x2="{WIDTH - MARGIN}" '
        f'y2="{GRID_BOTTOM + 7:.2f}" stroke="#c8cccd" stroke-width="0.5"/>',
        svg_text(MARGIN, GRID_BOTTOM + 18, "A = B world pixels by construction; B changes authoritative state only.",
                 5.9, "#4d5355"),
        svg_text(MARGIN, GRID_BOTTOM + 27, "C: endpoint-aligned recall; D: continuous local latent transport for intermediate returns.",
                 5.9, "#3f6e88"),
        svg_text(MARGIN, GRID_BOTTOM + 36,
                 "Canonical seed 2026071502; OASIS-generated world frames only; no hand, tool, crosshair, or inventory overlay.",
                 5.5, "#5e6568"),
        '</svg>',
    ])
    (OUTPUT / "figure3_ablation.svg").write_text("\n".join(elements), encoding="utf-8")


def draw_pdf(panels: dict[tuple[int, int], Image.Image]) -> None:
    pdf = canvas.Canvas(str(OUTPUT / "figure3_ablation.pdf"), pagesize=(WIDTH, HEIGHT))
    pdf.setTitle("Figure 3: Canonical-seed four-way ablation")

    def y_pdf(top_y: float) -> float:
        return HEIGHT - top_y

    for column, (_, lines) in enumerate(COLUMNS):
        center = GRID_X + column * (CELL_W + GRID_GAP) + CELL_W / 2
        pdf.setFillColor(HexColor("#202426"))
        pdf.setFont("Times-Bold", 6.6)
        for offset, line in enumerate(lines):
            pdf.drawCentredString(center, y_pdf(8.5 + offset * 7.0), line)
    for row, (letter, title, subtitle, color, _) in enumerate(ROWS):
        top = GRID_TOP + row * (CELL_H + ROW_GAP)
        pdf.setFillColor(HexColor(color))
        pdf.rect(GRID_X - 3.0, HEIGHT - top - CELL_H, 1.8, CELL_H, stroke=0, fill=1)
        pdf.setFont("Times-Bold", 7.0)
        pdf.drawString(MARGIN, y_pdf(top + CELL_H * 0.44), f"{letter}. {title}")
        pdf.setFillColor(HexColor("#5f6668"))
        pdf.setFont("Times-Roman", 5.5)
        pdf.drawString(MARGIN + 8.0, y_pdf(top + CELL_H * 0.64), subtitle)
        for column in range(len(COLUMNS)):
            x = GRID_X + column * (CELL_W + GRID_GAP)
            pdf.drawImage(ImageReader(panels[row, column]), x, HEIGHT - top - CELL_H,
                          width=CELL_W, height=CELL_H, mask="auto")
            pdf.setStrokeColor(HexColor(color if row >= 2 else "#7e8588"))
            pdf.setLineWidth(0.7 if row >= 2 else 0.45)
            pdf.rect(x, HEIGHT - top - CELL_H, CELL_W, CELL_H, stroke=1, fill=0)
    pdf.setStrokeColor(HexColor("#c8cccd"))
    pdf.setLineWidth(0.5)
    pdf.line(MARGIN, y_pdf(GRID_BOTTOM + 7), WIDTH - MARGIN, y_pdf(GRID_BOTTOM + 7))
    footer = (
        ("A = B world pixels by construction; B changes authoritative state only.", "#4d5355", 5.9),
        ("C: endpoint-aligned recall; D: continuous local latent transport for intermediate returns.", "#3f6e88", 5.9),
        ("Canonical seed 2026071502; OASIS-generated world frames only; no hand, tool, crosshair, or inventory overlay.", "#5e6568", 5.5),
    )
    for index, (text, color, size) in enumerate(footer):
        pdf.setFillColor(HexColor(color))
        pdf.setFont("Times-Roman", size)
        pdf.drawString(MARGIN, y_pdf(GRID_BOTTOM + 18 + 9 * index), text)
    pdf.showPage()
    pdf.save()


def draw_png(panels: dict[tuple[int, int], Image.Image]) -> None:
    scale = 4
    canvas_image = Image.new("RGB", (round(WIDTH * scale), round(HEIGHT * scale)), "white")
    draw = ImageDraw.Draw(canvas_image)
    regular = ImageFont.truetype(str(FONT_REGULAR), round(5.9 * scale))
    bold = ImageFont.truetype(str(FONT_BOLD), round(7.0 * scale))
    header = ImageFont.truetype(str(FONT_BOLD), round(6.6 * scale))
    tiny = ImageFont.truetype(str(FONT_REGULAR), round(5.5 * scale))

    def xy(x: float, y: float) -> tuple[int, int]:
        return round(x * scale), round(y * scale)

    for column, (_, lines) in enumerate(COLUMNS):
        center = GRID_X + column * (CELL_W + GRID_GAP) + CELL_W / 2
        for offset, line in enumerate(lines):
            draw.text(xy(center, 2.0 + offset * 7.0), line, fill="#202426",
                      font=header, anchor="ma")
    for row, (letter, title, subtitle, color, _) in enumerate(ROWS):
        top = GRID_TOP + row * (CELL_H + ROW_GAP)
        draw.rectangle((*xy(GRID_X - 3.0, top), *xy(GRID_X - 1.2, top + CELL_H)), fill=color)
        draw.text(xy(MARGIN, top + CELL_H * 0.26), f"{letter}. {title}", fill=color, font=bold)
        draw.text(xy(MARGIN + 8.0, top + CELL_H * 0.53), subtitle, fill="#5f6668", font=tiny)
        for column in range(len(COLUMNS)):
            x = GRID_X + column * (CELL_W + GRID_GAP)
            tile = panels[row, column].resize((round(CELL_W * scale), round(CELL_H * scale)), Image.Resampling.LANCZOS)
            canvas_image.paste(tile, xy(x, top))
            draw.rectangle((*xy(x, top), *xy(x + CELL_W, top + CELL_H)),
                           outline=color if row >= 2 else "#7e8588",
                           width=round((0.7 if row >= 2 else 0.45) * scale))
    draw.line([xy(MARGIN, GRID_BOTTOM + 7), xy(WIDTH - MARGIN, GRID_BOTTOM + 7)],
              fill="#c8cccd", width=round(0.5 * scale))
    footer = (
        ("A = B world pixels by construction; B changes authoritative state only.", "#4d5355", regular),
        ("C: endpoint-aligned recall; D: continuous local latent transport for intermediate returns.", "#3f6e88", regular),
        ("Canonical seed 2026071502; OASIS-generated world frames only; no hand, tool, crosshair, or inventory overlay.", "#5e6568", tiny),
    )
    for index, (text, color, font) in enumerate(footer):
        draw.text(xy(MARGIN, GRID_BOTTOM + 12 + 9 * index), text, fill=color, font=font)
    canvas_image.save(OUTPUT / "figure3_ablation_300dpi.png", dpi=(300, 300))


def write_latex() -> None:
    latex = r"""\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/figure3_ablation/figure3_ablation.pdf}
  \caption{Canonical-seed four-way ablation over the interaction trajectory.
  Original OASIS and State Spine only share identical generated world pixels by
  construction; State Spine only changes authoritative state. Endpoint recall
  improves aligned revisits but exhibits intermediate return-path drift.
  Continuous, version-matched local latent transport improves the complete
  visible trajectory.}
  \label{fig:ablation}
\end{figure*}
"""
    (OUTPUT / "figure3_latex.tex").write_text(latex, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    extract_frames()
    panels = crop_panels()
    build_svg(panels)
    draw_pdf(panels)
    draw_png(panels)
    write_latex()


if __name__ == "__main__":
    main()
