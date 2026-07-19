"""Create Figure 2: State Spine - Visual Coupler technical system overview.

The diagram distinguishes state authority, conditioned visual generation, and
presentation-only UI.  It deliberately shows VAE encoding only at
initialization; later context updates are latent-to-latent autoregressive
updates from frozen OASIS generation.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/state_spine_visual_coupler_v1_20260716/figures"
PDF = OUT / "system_overview.pdf"
SVG = OUT / "system_overview.svg"
LATEX = OUT / "figure2_latex.tex"

W, H = 496.063, 230.0  # 17.5 cm x 8.11 cm
M = 5.0
DARK, GRAY, LIGHT = "#202326", "#6F767C", "#D8DADD"
STATE, STATE_FILL = "#4F8061", "#EDF5EF"
BLUE, BLUE_FILL = "#557A99", "#EAF1F6"
PRESENT_FILL, WHITE = "#F7F8F9", "#FFFFFF"


def C(value: str) -> HexColor:
    return HexColor(value)


def arrow_pdf(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float,
              color: str = GRAY, dashed: bool = False) -> None:
    c.saveState()
    c.setStrokeColor(C(color)); c.setFillColor(C(color)); c.setLineWidth(0.68)
    if dashed:
        c.setDash(2.0, 1.35)
    c.line(x1, y1, x2, y2)
    c.setDash()
    dx, dy = x2 - x1, y2 - y1
    norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    length, half = 3.15, 1.36
    bx, by = x2 - length * ux, y2 - length * uy
    p = c.beginPath(); p.moveTo(x2, y2)
    p.lineTo(bx + half * px, by + half * py)
    p.lineTo(bx - half * px, by - half * py)
    p.close(); c.drawPath(p, fill=1, stroke=0)
    c.restoreState()


def route_pdf(c: canvas.Canvas, points: list[tuple[float, float]], color: str,
              dashed: bool = False) -> None:
    c.saveState(); c.setStrokeColor(C(color)); c.setLineWidth(0.68)
    if dashed:
        c.setDash(2.0, 1.35)
    for a, b in zip(points, points[1:-1]):
        c.line(*a, *b)
    c.restoreState()
    arrow_pdf(c, *points[-2], *points[-1], color, dashed=dashed)


def label_pdf(c: canvas.Canvas, x: float, y: float, value: str, size: float,
              *, bold: bool = False, color: str = DARK, center: bool = True) -> None:
    c.setFillColor(C(color)); c.setFont("Times-Bold" if bold else "Times-Roman", size)
    if center:
        c.drawCentredString(x, y, value)
    else:
        c.drawString(x, y, value)


def box_pdf(c: canvas.Canvas, x: float, y: float, w: float, h: float, *,
            stroke: str, fill: str, title: str, subtitle: list[str] | None = None,
            title_size: float = 6.5, subtitle_size: float = 4.5) -> None:
    c.setStrokeColor(C(stroke)); c.setFillColor(C(fill)); c.setLineWidth(0.9)
    c.roundRect(x, y, w, h, 2.6, fill=1, stroke=1)
    lines = subtitle or []
    title_y = y + h * (0.59 if lines else 0.45)
    label_pdf(c, x + w / 2, title_y, title, title_size, bold=True)
    for i, line in enumerate(lines):
        label_pdf(c, x + w / 2, y + h * 0.285 - i * (subtitle_size + 0.75), line, subtitle_size)


def diamond_pdf(c: canvas.Canvas, cx: float, cy: float, rx: float, ry: float, *,
                title: str = "Version", subtitle: str = "match") -> None:
    c.setStrokeColor(C(STATE)); c.setFillColor(C(STATE_FILL)); c.setLineWidth(0.9)
    p = c.beginPath(); p.moveTo(cx, cy + ry); p.lineTo(cx + rx, cy)
    p.lineTo(cx, cy - ry); p.lineTo(cx - rx, cy); p.close()
    c.drawPath(p, fill=1, stroke=1)
    label_pdf(c, cx, cy + 1.9, title, 5.35, bold=True)
    label_pdf(c, cx, cy - 5.55, subtitle, 4.45)


# Publication geometry (PDF coordinates, lower-left origin).
ACTION = (5, 134, 60, 44)
SPINE = (72, 134, 78, 44)
SNAPSHOT = (158, 134, 86, 44)
COUPLER = (251, 134, 78, 44)
OASIS = (336, 134, 101, 44)
WORLD = (445, 134, 46, 44)
MATCH = (205, 198, 25, 13)
REFERENCES = (240, 185, 95, 26)
TRANSPORT = (350, 185, 112, 26)
INITIAL = (6, 65, 72, 28)
ENCODER = (92, 65, 96, 28)
CONTEXT = (202, 65, 82, 28)
GENERATED = (300, 65, 100, 28)
PRESENTED = (370, 22, 121, 28)


def draw_boxes_pdf(c: canvas.Canvas) -> None:
    box_pdf(c, *ACTION, stroke=GRAY, fill=PRESENT_FILL, title="Player Action",
            subtitle=["camera / move / attack", "tool selection"], title_size=6.3, subtitle_size=4.35)
    box_pdf(c, *SPINE, stroke=STATE, fill=STATE_FILL, title="State Spine",
            subtitle=["deterministic; no parameters", "hit / damage / inventory"], title_size=7.7, subtitle_size=4.45)
    box_pdf(c, *SNAPSHOT, stroke=STATE, fill="#F6FAF7", title="State Snapshot",
            subtitle=["identity / presence / version", "projection / mask"], title_size=6.1, subtitle_size=4.35)
    box_pdf(c, *COUPLER, stroke=BLUE, fill=BLUE_FILL, title="Visual Coupler",
            subtitle=["lightweight state", "conditioning"], title_size=6.55, subtitle_size=4.45)
    box_pdf(c, *OASIS, stroke=BLUE, fill=BLUE_FILL, title="Frozen OASIS DiT + VAE Decoder",
            subtitle=["frozen weights", "world synthesis"], title_size=5.75, subtitle_size=4.3)
    box_pdf(c, *WORLD, stroke=BLUE, fill="#F4F8FB", title="World Frame",
            subtitle=["generated"], title_size=5.4, subtitle_size=4.25)
    diamond_pdf(c, *MATCH)
    box_pdf(c, *REFERENCES, stroke=BLUE, fill=BLUE_FILL, title="Versioned Latent References",
            subtitle=["intact identity /", "destroyed background"], title_size=4.65, subtitle_size=4.1)
    box_pdf(c, *TRANSPORT, stroke=BLUE, fill=BLUE_FILL, title="Local Transport",
            subtitle=["version-matched local latent", "projection / mask"], title_size=5.65, subtitle_size=4.0)
    box_pdf(c, *INITIAL, stroke=BLUE, fill="#F4F8FB", title="Initial Frame",
            subtitle=["one-time input"], title_size=5.8, subtitle_size=4.3)
    box_pdf(c, *ENCODER, stroke=BLUE, fill=BLUE_FILL, title="Frozen VAE Encoder",
            subtitle=["initialization only"], title_size=5.75, subtitle_size=4.35)
    box_pdf(c, *CONTEXT, stroke=BLUE, fill="#F4F8FB", title="Latent Context",
            subtitle=["persistent latent history"], title_size=5.8, subtitle_size=4.1)
    box_pdf(c, *GENERATED, stroke=BLUE, fill=BLUE_FILL, title="OASIS-generated latent",
            subtitle=["updates context"], title_size=5.4, subtitle_size=4.2)
    box_pdf(c, *PRESENTED, stroke=GRAY, fill=PRESENT_FILL, title="Presented Frame",
            subtitle=["world + traditional hand, tool, crosshair, inventory", "presentation only; no feedback"],
            title_size=6.1, subtitle_size=3.95)


def draw_connections_pdf(c: canvas.Canvas) -> None:
    # State-authoritative main branch.
    arrow_pdf(c, 67, 156, 70, 156, STATE)
    arrow_pdf(c, 152, 156, 156, 156, STATE)
    arrow_pdf(c, 246, 156, 249, 156, STATE)
    arrow_pdf(c, 331, 156, 340, 156, BLUE)
    arrow_pdf(c, 439, 156, 448, 156, BLUE)

    # Action conditions also enter the frozen generator directly.
    route_pdf(c, [(35, 180), (35, 223), (340, 223), (340, 180), (348, 176)], BLUE)
    label_pdf(c, 188, 225.4, "camera / movement / attack conditions", 4.75, color=BLUE)

    # Versioned local latent branch and direct state projection/mask input.
    arrow_pdf(c, 201, 180, 205, 183, STATE)
    arrow_pdf(c, 232, 198, 238, 198, BLUE)
    arrow_pdf(c, 337, 198, 348, 198, BLUE)
    route_pdf(c, [(244, 156), (244, 182), (344, 182), (344, 198), (352, 198)], STATE)
    label_pdf(c, 294, 176.8, "projection / mask", 4.45, color=STATE)
    arrow_pdf(c, 406, 183, 386, 180, BLUE)

    # Initialization-only encoder path; subsequent updates remain in latent space.
    arrow_pdf(c, 80, 79, 90, 79, BLUE)
    arrow_pdf(c, 190, 79, 200, 79, BLUE)
    arrow_pdf(c, 298, 79, 286, 79, BLUE)
    arrow_pdf(c, 386, 132, 350, 95, BLUE)
    route_pdf(c, [(286, 79), (292, 79), (292, 113), (332, 113), (332, 153), (339, 153)], BLUE)

    # Presentation is strictly downstream of the generated world frame.
    arrow_pdf(c, 468, 132, 468, 52, GRAY)


def make_pdf() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF), pagesize=(W, H), pageCompression=1)
    c.setTitle("Figure 2 - State Spine Visual Coupler system overview")
    c.setAuthor("Open OASIS experiment")
    c.setFillColor(C(WHITE)); c.rect(0, 0, W, H, fill=1, stroke=0)
    draw_boxes_pdf(c)
    draw_connections_pdf(c)
    c.setStrokeColor(C(LIGHT)); c.setLineWidth(0.55); c.line(M, 17, W - M, 17)
    label_pdf(c, M, 6.1, "Green: authoritative state", 4.9, color=STATE, center=False)
    label_pdf(c, 148, 6.1, "Blue: conditioned visual / latent stream", 4.9, color=BLUE, center=False)
    c.setFillColor(C(GRAY)); c.setFont("Times-Roman", 4.9)
    c.drawRightString(W - M, 6.1, "Gray: presentation only; never feeds back")
    c.showPage(); c.save()


def svg_text(x: float, y_pdf: float, value: str, size: float, *, bold: bool = False,
             color: str = DARK, anchor: str = "middle") -> str:
    return (f'<text x="{x:.3f}" y="{H-y_pdf:.3f}" text-anchor="{anchor}" '
            f'font-family="Times New Roman, Times, serif" font-size="{size:.3f}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(value)}</text>')


def svg_box(x: float, y: float, w: float, h: float, *, stroke: str, fill: str,
            title: str, subtitle: list[str] | None = None, title_size: float = 6.5,
            subtitle_size: float = 4.5) -> str:
    lines = subtitle or []
    parts = [f'<rect x="{x:.3f}" y="{H-y-h:.3f}" width="{w:.3f}" height="{h:.3f}" rx="2.6" fill="{fill}" stroke="{stroke}" stroke-width=".9"/>']
    parts.append(svg_text(x + w/2, y + h*(.59 if lines else .45), title, title_size, bold=True))
    for i, line in enumerate(lines):
        parts.append(svg_text(x+w/2, y+h*.285-i*(subtitle_size+.75), line, subtitle_size))
    return "".join(parts)


def svg_diamond(cx: float, cy: float, rx: float, ry: float) -> str:
    y = H - cy
    return (f'<path d="M {cx:.3f} {y-ry:.3f} L {cx+rx:.3f} {y:.3f} L {cx:.3f} {y+ry:.3f} L {cx-rx:.3f} {y:.3f} Z" fill="{STATE_FILL}" stroke="{STATE}" stroke-width=".9"/>'
            + svg_text(cx, cy+1.9, "Version", 5.35, bold=True)
            + svg_text(cx, cy-5.55, "match", 4.45))


def svg_arrow(x1: float, y1: float, x2: float, y2: float, color: str, *, dashed: bool = False) -> str:
    marker = "state" if color == STATE else ("blue" if color == BLUE else "gray")
    dash = ' stroke-dasharray="2 1.35"' if dashed else ""
    return (f'<path d="M {x1:.3f} {H-y1:.3f} L {x2:.3f} {H-y2:.3f}" fill="none" stroke="{color}" stroke-width=".68"{dash} marker-end="url(#{marker})"/>')


def svg_route(points: list[tuple[float, float]], color: str, *, dashed: bool = False) -> str:
    marker = "state" if color == STATE else ("blue" if color == BLUE else "gray")
    dash = ' stroke-dasharray="2 1.35"' if dashed else ""
    body = " ".join(f"{x:.3f},{H-y:.3f}" for x, y in points)
    return f'<polyline points="{body}" fill="none" stroke="{color}" stroke-width=".68"{dash} marker-end="url(#{marker})"/>'


def make_svg() -> None:
    """Editable SVG companion with geometry matched to the PDF master."""
    OUT.mkdir(parents=True, exist_ok=True)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="175mm" height="81.1mm" viewBox="0 0 {W:.3f} {H:.3f}">',
         '<defs>',
         f'<marker id="state" markerWidth="6" markerHeight="6" refX="5.2" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{STATE}"/></marker>',
         f'<marker id="blue" markerWidth="6" markerHeight="6" refX="5.2" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{BLUE}"/></marker>',
         f'<marker id="gray" markerWidth="6" markerHeight="6" refX="5.2" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{GRAY}"/></marker>',
         '</defs>', f'<rect width="{W:.3f}" height="{H:.3f}" fill="white"/>']
    boxes = [
        (*ACTION, GRAY, PRESENT_FILL, "Player Action", ["camera / move / attack", "tool selection"], 6.3, 4.35),
        (*SPINE, STATE, STATE_FILL, "State Spine", ["deterministic; no parameters", "hit / damage / inventory"], 7.7, 4.45),
        (*SNAPSHOT, STATE, "#F6FAF7", "State Snapshot", ["identity / presence / version", "projection / mask"], 6.1, 4.35),
        (*COUPLER, BLUE, BLUE_FILL, "Visual Coupler", ["lightweight state", "conditioning"], 6.55, 4.45),
        (*OASIS, BLUE, BLUE_FILL, "Frozen OASIS DiT + VAE Decoder", ["frozen weights", "world synthesis"], 5.75, 4.3),
        (*WORLD, BLUE, "#F4F8FB", "World Frame", ["generated"], 5.4, 4.25),
        (*REFERENCES, BLUE, BLUE_FILL, "Versioned Latent References", ["intact identity /", "destroyed background"], 4.65, 4.1),
        (*TRANSPORT, BLUE, BLUE_FILL, "Local Transport", ["version-matched local latent", "projection / mask"], 5.65, 4.0),
        (*INITIAL, BLUE, "#F4F8FB", "Initial Frame", ["one-time input"], 5.8, 4.3),
        (*ENCODER, BLUE, BLUE_FILL, "Frozen VAE Encoder", ["initialization only"], 5.75, 4.35),
        (*CONTEXT, BLUE, "#F4F8FB", "Latent Context", ["persistent latent history"], 5.8, 4.1),
        (*GENERATED, BLUE, BLUE_FILL, "OASIS-generated latent", ["updates context"], 5.4, 4.2),
        (*PRESENTED, GRAY, PRESENT_FILL, "Presented Frame", ["world + traditional hand, tool, crosshair, inventory", "presentation only; no feedback"], 6.1, 3.95),
    ]
    for x,y,w,h,stroke,fill,title,sub,ts,ss in boxes:
        s.append(svg_box(x,y,w,h,stroke=stroke,fill=fill,title=title,subtitle=sub,title_size=ts,subtitle_size=ss))
    s.append(svg_diamond(*MATCH))
    edges = [(67,156,70,156,STATE),(152,156,156,156,STATE),(246,156,249,156,STATE),(331,156,340,156,BLUE),(439,156,448,156,BLUE),
             (201,180,205,183,STATE),(232,198,238,198,BLUE),(337,198,348,198,BLUE),(406,183,386,180,BLUE),
             (80,79,90,79,BLUE),(190,79,200,79,BLUE),(298,79,286,79,BLUE),(386,132,350,95,BLUE),(468,132,468,52,GRAY)]
    for x1,y1,x2,y2,col in edges:
        s.append(svg_arrow(x1,y1,x2,y2,col))
    s.append(svg_route([(35,180),(35,223),(340,223),(340,180),(348,176)],BLUE))
    s.append(svg_route([(244,156),(244,182),(344,182),(344,198),(352,198)],STATE))
    s.append(svg_route([(286,79),(292,79),(292,113),(332,113),(332,153),(339,153)],BLUE))
    s.append(svg_text(188,225.4,"camera / movement / attack conditions",4.75,color=BLUE))
    s.append(svg_text(294,176.8,"projection / mask",4.45,color=STATE))
    s.append(f'<path d="M {M} {H-17:.3f} H {W-M:.3f}" stroke="{LIGHT}" stroke-width=".55"/>')
    s.append(svg_text(M,6.1,"Green: authoritative state",4.9,color=STATE,anchor="start"))
    s.append(svg_text(148,6.1,"Blue: conditioned visual / latent stream",4.9,color=BLUE,anchor="start"))
    s.append(svg_text(W-M,6.1,"Gray: presentation only; never feeds back",4.9,color=GRAY,anchor="end"))
    s.append('</svg>')
    SVG.write_text("\n".join(s), encoding="utf-8")


def make_latex() -> None:
    LATEX.write_text(r'''\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/system_overview.pdf}
  \caption{System overview. Player actions condition both the deterministic State Spine and frozen OASIS generation. State Spine supplies the authoritative object state, version, projection, and mask; the Visual Coupler and version-matched local latent transport condition the frozen OASIS DiT and VAE decoder. The frozen VAE encoder is used only to initialize latent context, which is subsequently updated by OASIS-generated latents. Hand, tool, crosshair, and inventory UI are composed only after world generation and never feed back into it.}
  \label{fig:system-overview}
\end{figure*}
''', encoding="utf-8")


if __name__ == "__main__":
    make_pdf()
    make_svg()
    make_latex()
    print(PDF)
    print(SVG)
