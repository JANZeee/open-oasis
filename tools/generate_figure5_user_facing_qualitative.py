"""Build Figure 5: the final user-facing qualitative interaction result.

All world pixels are authentic crops from the canonical full-transport video
already archived with Figure 1.  Only the small bottom inventory strip is a
deterministic, conventional-rendering overlay.  The native hand, tool, and
crosshair remain visible in the supplied video frames.
"""

from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/state_spine_visual_coupler_v1_20260716/figures/figure5_user_facing_qualitative"
ASSETS = OUT / "assets"
NATIVE_FRAME_CACHE = ASSETS / "authentic_native_video_frames"
# One-time frame extraction from the supplied canonical MP4.  When the figure
# is regenerated, the immutable cached copies above are used instead.
NATIVE_FRAME_IMPORT = Path("/private/tmp/figure5-video-native")

# 17.5 cm wide; intentionally compact while keeping the HUD legible in print.
W, H = 496.063, 266.0  # points
MARGIN, GAP_X = 10.0, 12.0
PANEL_W = (W - 2 * MARGIN - 2 * GAP_X) / 3
PANEL_H = PANEL_W * 360 / 640
TOP_Y, BOTTOM_Y = 161.0, 52.0

DARK = "#222426"
GRAY = "#697078"
LIGHT_GRAY = "#D8DCDF"
BLUE = "#557A99"
BLUE_FILL = "#EAF1F6"
ORANGE = "#B8733E"
GREEN = "#4F8061"
GREEN_FILL = "#EDF5EF"
HUD_BG = "#252A2E"
HUD_SLOT = "#F4F5F3"
HUD_EMPTY = "#ADB3B7"
WHITE = "#FFFFFF"

PANELS = [
    ("000", "(a) Target acquired", "OASIS target: present; inventory = 0", 0, False),
    ("019", "(b) Turn away", "OASIS target: outside view; inventory = 0", 0, False),
    ("039", "(c) Intact revisit", "OASIS target: present; inventory = 0", 0, False),
    ("041", "(d) Crosshair-aligned strike", "State Spine: valid hit", 0, True),
    ("043", "(e) Destroyed; inventory +1", "OASIS target: absent; inventory = 1", 1, False),
    ("082", "(f) Destroyed revisit", "State Spine: absent; inventory = 1; no resurrection", 1, False),
]


def rgb(value: str) -> HexColor:
    return HexColor(value)


def px(i: int) -> float:
    return MARGIN + (i % 3) * (PANEL_W + GAP_X)


def py(i: int) -> float:
    return TOP_Y if i < 3 else BOTTOM_Y


def copy_sources() -> dict[str, Path]:
    """Cache and use the complete authentic video frames, including native HUD."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    NATIVE_FRAME_CACHE.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for index, *_ in PANELS:
        cached = NATIVE_FRAME_CACHE / f"frame_{index}.png"
        imported = NATIVE_FRAME_IMPORT / f"frame_{index}.png"
        if not cached.exists():
            if not imported.exists():
                raise FileNotFoundError(
                    "Missing canonical full-frame cache. Extract frames 000, 019, 039, "
                    "041, 043, and 082 from seed_2026071502_full_transport.mp4 first."
                )
            shutil.copy2(imported, cached)
        dst = ASSETS / f"frame_{index}_user_view.png"
        shutil.copy2(cached, dst)
        paths[index] = dst
    return paths


def arrow_pdf(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, color: str = GRAY) -> None:
    """A quiet, font-independent thin arrow."""
    c.setStrokeColor(rgb(color))
    c.setFillColor(rgb(color))
    c.setLineWidth(0.6)
    c.line(x1, y1, x2, y2)
    # The local layout uses horizontal and vertical arrows only.
    if abs(y2 - y1) < abs(x2 - x1):
        s = 1 if x2 >= x1 else -1
        c.line(x2, y2, x2 - 3.1 * s, y2 + 1.65)
        c.line(x2, y2, x2 - 3.1 * s, y2 - 1.65)
    else:
        s = 1 if y2 >= y1 else -1
        c.line(x2, y2, x2 - 1.65, y2 - 3.1 * s)
        c.line(x2, y2, x2 + 1.65, y2 - 3.1 * s)


def inventory_pdf(c: canvas.Canvas, x: float, y: float, quantity: int) -> None:
    """Traditional bottom inventory UI; it is deliberately never world geometry."""
    hud_w, hud_h = 50.0, 9.6
    c.setFillColor(rgb(HUD_BG))
    c.setStrokeColor(rgb("#0E1012"))
    c.setLineWidth(0.45)
    c.roundRect(x, y, hud_w, hud_h, 1.25, fill=1, stroke=1)
    # Four slots: tool selected, target-item slot, and two neutral slots.
    for j in range(4):
        sx = x + 3.0 + j * 11.4
        c.setFillColor(rgb(ORANGE if j == 0 else HUD_SLOT))
        c.setStrokeColor(rgb(WHITE if j == 0 else HUD_EMPTY))
        c.setLineWidth(0.38)
        c.rect(sx, y + 2.05, 7.35, 5.5, fill=1, stroke=1)
    # A small neutral inventory item glyph is allowed only inside the UI slot.
    if quantity:
        c.setFillColor(rgb("#8A775B"))
        c.rect(x + 15.5, y + 3.0, 4.6, 3.6, fill=1, stroke=0)
        c.setFillColor(rgb(GREEN))
        c.setFont("Times-Bold", 5.3)
        c.drawRightString(x + 25.0, y + 1.75, "1")
    else:
        c.setFillColor(rgb(HUD_EMPTY))
        c.setFont("Times-Roman", 4.2)
        c.drawCentredString(x + 19.2, y + 3.05, "0")


def draw_panel_pdf(c: canvas.Canvas, i: int, image_path: Path) -> None:
    index, title, state, quantity, hit = PANELS[i]
    x, y = px(i), py(i)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Bold", 7.3 if i != 3 else 6.75)
    c.drawCentredString(x + PANEL_W / 2, y + PANEL_H + 7.7, title)
    c.drawImage(ImageReader(str(image_path)), x, y, width=PANEL_W, height=PANEL_H, mask="auto")
    c.setStrokeColor(rgb(DARK))
    c.setLineWidth(0.65)
    c.rect(x, y, PANEL_W, PANEL_H, fill=0, stroke=1)

    c.setFillColor(rgb(ORANGE if hit else (GREEN if quantity else GRAY)))
    c.setFont("Times-Roman", 5.35 if i != 5 else 4.85)
    c.drawCentredString(x + PANEL_W / 2, y - 8.1, state)


def make_pdf(images: dict[str, Path]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "figure5_user_facing_qualitative.pdf"
    c = canvas.Canvas(str(out), pagesize=(W, H), pageCompression=1)
    c.setTitle("Figure 5 - User-facing qualitative interaction result")
    c.setAuthor("Open OASIS experiment")
    c.setFillColor(rgb(WHITE))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    for i, (index, *_rest) in enumerate(PANELS):
        draw_panel_pdf(c, i, images[index])

    # Temporal arrows stay outside both text and world images.
    for i in (0, 1, 3, 4):
        arrow_pdf(c, px(i) + PANEL_W + 2.4, py(i) + PANEL_H / 2,
                  px(i + 1) - 2.4, py(i + 1) + PANEL_H / 2)
    # Panel letters give the row-to-row continuation; a long wraparound arrow
    # would cross the status labels and make the figure read like a flowchart.

    # Small attribution key; no in-figure title.
    y = 13.0
    c.setFillColor(rgb(BLUE))
    c.rect(MARGIN, y - 2.2, 4.5, 4.5, fill=1, stroke=0)
    c.setFillColor(rgb(DARK))
    c.setFont("Times-Roman", 6.05)
    c.drawString(MARGIN + 6.7, y - 1.15, "Frozen OASIS generated world")
    c.setFillColor(rgb(GRAY))
    c.rect(156.0, y - 2.2, 4.5, 4.5, fill=1, stroke=0)
    c.setFillColor(rgb(DARK))
    c.drawString(162.7, y - 1.15, "traditional UI: crosshair, hand, tool, inventory")
    c.setFillColor(rgb(GREEN))
    c.circle(393.0, y, 2.25, fill=1, stroke=0)
    c.setFillColor(rgb(DARK))
    c.drawString(398.0, y - 1.15, "verified state event")
    c.showPage()
    c.save()
    return out


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


TIMES = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
TIMES_BOLD = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def draw_inventory_raster(d: ImageDraw.ImageDraw, x: int, y: int, scale: float, quantity: int) -> None:
    w, h = int(50 * scale), int(9.6 * scale)
    d.rounded_rectangle((x, y, x + w, y + h), radius=max(2, int(1.25 * scale)), fill=HUD_BG, outline="#0E1012", width=max(1, int(.45 * scale)))
    for j in range(4):
        sx = x + int((3 + j * 11.4) * scale)
        fill = ORANGE if j == 0 else HUD_SLOT
        outline = WHITE if j == 0 else HUD_EMPTY
        d.rectangle((sx, y + int(2.05 * scale), sx + int(7.35 * scale), y + int(7.55 * scale)), fill=fill, outline=outline, width=max(1, int(.38 * scale)))
    if quantity:
        d.rectangle((x + int(15.5 * scale), y + int(3 * scale), x + int(20.1 * scale), y + int(6.6 * scale)), fill="#8A775B")
        d.text((x + int(21.5 * scale), y + int(.2 * scale)), "1", fill=GREEN, font=font(TIMES_BOLD, int(5.3 * scale)), anchor="la")
    else:
        d.text((x + int(19.2 * scale), y + int(1.0 * scale)), "0", fill=HUD_EMPTY, font=font(TIMES, int(4.2 * scale)), anchor="ma")


def make_png(images: dict[str, Path]) -> Path:
    """Raster companion at 300 dpi, drawn directly to avoid PDF rasterizers."""
    scale = 300 / 72
    sw, sh = int(round(W * scale)), int(round(H * scale))
    out = Image.new("RGB", (sw, sh), WHITE)
    d = ImageDraw.Draw(out)
    def q(v: float) -> int: return int(round(v * scale))
    # PDF uses a lower-left origin; Pillow uses an upper-left origin.
    def sy(v: float) -> int: return q(H - v)
    for i, (index, title, state, quantity, hit) in enumerate(PANELS):
        x, y_pdf = q(px(i)), py(i)
        pw, ph = q(PANEL_W), q(PANEL_H)
        title_font = font(TIMES_BOLD, q(7.3 if i != 3 else 6.75))
        d.text((x + pw // 2, sy(y_pdf + PANEL_H + 7.7)), title, font=title_font, fill=DARK, anchor="ms")
        im = fit_image(Image.open(images[index]), (pw, ph))
        y = sy(y_pdf + PANEL_H)
        out.paste(im, (x, y))
        d.rectangle((x, y, x + pw, y + ph), outline=DARK, width=q(.65))
        color = ORANGE if hit else (GREEN if quantity else GRAY)
        d.text((x + pw // 2, sy(y_pdf - 8.1)), state, font=font(TIMES, q(5.35 if i != 5 else 4.85)), fill=color, anchor="ms")
    # arrows
    def arr(x1: float, y1: float, x2: float, y2: float):
        d.line((q(x1), sy(y1), q(x2), sy(y2)), fill=GRAY, width=q(.6))
        if abs(y2-y1) < abs(x2-x1):
            s = 1 if x2 >= x1 else -1
            d.line((q(x2),sy(y2),q(x2-3.1*s),sy(y2+1.65)),fill=GRAY,width=q(.6)); d.line((q(x2),sy(y2),q(x2-3.1*s),sy(y2-1.65)),fill=GRAY,width=q(.6))
    for i in (0,1,3,4): arr(px(i)+PANEL_W+2.4,py(i)+PANEL_H/2,px(i+1)-2.4,py(i+1)+PANEL_H/2)
    y=13; d.rectangle((q(MARGIN),sy(y+2.3),q(MARGIN+4.5),sy(y-2.2)),fill=BLUE); d.text((q(MARGIN+6.7),sy(y-1.15)),"Frozen OASIS generated world",font=font(TIMES,q(6.05)),fill=DARK,anchor="ls")
    d.rectangle((q(156),sy(y+2.3),q(160.5),sy(y-2.2)),fill=GRAY); d.text((q(162.7),sy(y-1.15)),"traditional UI: crosshair, hand, tool, inventory",font=font(TIMES,q(6.05)),fill=DARK,anchor="ls")
    d.ellipse((q(390.75),sy(y+2.25),q(395.25),sy(y-2.25)),fill=GREEN); d.text((q(398),sy(y-1.15)),"verified state event",font=font(TIMES,q(6.05)),fill=DARK,anchor="ls")
    path=OUT / "figure5_user_facing_qualitative_300dpi.png"; out.save(path, dpi=(300,300)); return path


def svg_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def svg_text(x: float, y: float, value: str, size: float, *, bold: bool = False, anchor: str = "middle", color: str = DARK) -> str:
    # The parent SVG group has the PDF lower-left coordinate transform.  Flip
    # each text run back so glyphs remain upright in the SVG coordinate system.
    return (f'<text x="{x:.3f}" y="{-y:.3f}" transform="scale(1,-1)" text-anchor="{anchor}" '
            f'font-family="Times New Roman, Times, serif" font-size="{size:.3f}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(value)}</text>')


def svg_inventory(x: float, y: float, quantity: int) -> str:
    parts=[f'<rect x="{x:.3f}" y="{y:.3f}" width="50" height="9.6" rx="1.25" fill="{HUD_BG}" stroke="#0E1012" stroke-width=".45"/>']
    for j in range(4):
        sx=x+3+j*11.4; fill=ORANGE if j==0 else HUD_SLOT; stroke=WHITE if j==0 else HUD_EMPTY
        parts.append(f'<rect x="{sx:.3f}" y="{y+2.05:.3f}" width="7.35" height="5.5" fill="{fill}" stroke="{stroke}" stroke-width=".38"/>')
    if quantity:
        parts.append(f'<rect x="{x+15.5:.3f}" y="{y+3:.3f}" width="4.6" height="3.6" fill="#8A775B"/>')
        parts.append(svg_text(x+25,y+5.2,"1",5.3,bold=True,anchor="end",color=GREEN))
    else:
        parts.append(svg_text(x+19.2,y+5.8,"0",4.2,color=HUD_EMPTY))
    return "".join(parts)


def svg_arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    parts=[f'M {x1:.3f} {y1:.3f} L {x2:.3f} {y2:.3f}']
    if abs(y2-y1)<abs(x2-x1):
        s=1 if x2>=x1 else -1; parts += [f'M {x2:.3f} {y2:.3f} L {x2-3.1*s:.3f} {y2+1.65:.3f}',f'M {x2:.3f} {y2:.3f} L {x2-3.1*s:.3f} {y2-1.65:.3f}']
    return f'<path d="{" ".join(parts)}" fill="none" stroke="{GRAY}" stroke-width=".6" stroke-linecap="round" stroke-linejoin="round"/>'


def make_svg(images: dict[str, Path]) -> Path:
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.3f}pt" height="{H:.3f}pt" viewBox="0 0 {W:.3f} {H:.3f}">',f'<rect width="{W:.3f}" height="{H:.3f}" fill="{WHITE}"/>',f'<g transform="translate(0,{H:.3f}) scale(1,-1)">']
    for i,(index,title,state,quantity,hit) in enumerate(PANELS):
        x,y=px(i),py(i); data=svg_image(images[index])
        parts.append(svg_text(x+PANEL_W/2,y+PANEL_H+7.7,title,7.3 if i !=3 else 6.75,bold=True))
        # Undo the parent vertical flip for the raster world frame itself.
        parts.append(f'<image x="{x:.3f}" y="{-y-PANEL_H:.3f}" width="{PANEL_W:.3f}" height="{PANEL_H:.3f}" transform="scale(1,-1)" href="data:image/png;base64,{data}" preserveAspectRatio="none"/>')
        parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{PANEL_W:.3f}" height="{PANEL_H:.3f}" fill="none" stroke="{DARK}" stroke-width=".65"/>')
        col=ORANGE if hit else (GREEN if quantity else GRAY);parts.append(svg_text(x+PANEL_W/2,y-8.1,state,5.35 if i!=5 else 4.85,color=col))
    for i in (0,1,3,4): parts.append(svg_arrow(px(i)+PANEL_W+2.4,py(i)+PANEL_H/2,px(i+1)-2.4,py(i+1)+PANEL_H/2))
    parts += [f'<rect x="{MARGIN}" y="10.8" width="4.5" height="4.5" fill="{BLUE}"/>',svg_text(MARGIN+6.7,11.85,"Frozen OASIS generated world",6.05,anchor="start"),f'<rect x="156" y="10.8" width="4.5" height="4.5" fill="{GRAY}"/>',svg_text(162.7,11.85,"traditional UI: crosshair, hand, tool, inventory",6.05,anchor="start"),f'<circle cx="393" cy="13" r="2.25" fill="{GREEN}"/>',svg_text(398,11.85,"verified state event",6.05,anchor="start"),'</g></svg>']
    out=OUT / "figure5_user_facing_qualitative.svg";out.write_text("\n".join(parts),encoding="utf-8");return out


def make_latex() -> Path:
    text = r'''\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/figure5_user_facing_qualitative/figure5_user_facing_qualitative.pdf}
  \caption{User-facing qualitative result for the full state-authoritative interaction loop. Authentic Frozen OASIS world frames are shown together with the deterministic traditional rendering layer for the crosshair, hand, tool, and bottom inventory. The player reacquires the intact target after turning away, performs a crosshair-aligned tool strike, receives exactly one inventory item when the generated target disappears, and revisits the location without resurrection.}
  \label{fig:user-facing-qualitative}
\end{figure*}
'''
    out=OUT / "figure5_latex.tex";out.write_text(text,encoding="utf-8");return out


if __name__ == "__main__":
    images=copy_sources()
    print(make_pdf(images))
    print(make_svg(images))
    print(make_png(images))
    print(make_latex())
