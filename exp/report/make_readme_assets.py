#!/usr/bin/env python3
"""Generate theme-aware (light/dark) editorial SVGs for the Craniotomy GitHub README.

Zero third-party dependencies. Palette mirrors exp/report/make_final_figs.py:
Deep Pine (#1B3A34), Vermilion (#D94E1F), and Sage (#5C8D7B).
"""

from pathlib import Path
import math

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEMES = {
    "light": {
        "bg": "#F8F7F4",
        "panel": "#FFFFFF",
        "border": "#E2DFD7",
        "ink": "#1B3A34",
        "text": "#1F2328",
        "muted": "#59636E",
        "accent": "#D94E1F",
        "accent_soft": "#FBECE6",
        "sage": "#4E7F6E",
        "sage_soft": "#E6F0EC",
        "bar_bg": "#E7E5DE",
        "sq_light": "#F2F0E9",
        "sq_dark": "#DCE3DF",
        "white_piece_fill": "#FFFFFF",
        "white_piece_stroke": "#1B3A34",
        "white_piece_text": "#1B3A34",
        "black_piece_fill": "#1B3A34",
        "black_piece_stroke": "#1B3A34",
        "black_piece_text": "#F8F7F4",
    },
    "dark": {
        "bg": "#11161C",
        "panel": "#161C24",
        "border": "#26303A",
        "ink": "#DDECE7",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "accent": "#F06A3B",
        "accent_soft": "#321D17",
        "sage": "#72AD99",
        "sage_soft": "#192B26",
        "bar_bg": "#212A33",
        "sq_light": "#1E262E",
        "sq_dark": "#151C22",
        "white_piece_fill": "#E6EDF3",
        "white_piece_stroke": "#E6EDF3",
        "white_piece_text": "#11161C",
        "black_piece_fill": "#1B3A34",
        "black_piece_stroke": "#72AD99",
        "black_piece_text": "#E6EDF3",
    },
}

SERIF = "Georgia, 'Times New Roman', ui-serif, serif"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def sq_xy(bx: float, by: float, sq: float, alg: str) -> tuple[float, float]:
    col = ord(alg[0]) - ord("a")
    row = 8 - int(alg[1])
    return bx + col * sq, by + row * sq


def draw_board(
    bx: float,
    by: float,
    sq: float,
    pieces: list[tuple[str, str, str]],
    t: dict,
    labels: bool = True,
    highlights: list[tuple[str, str, bool]] | None = None,
) -> str:
    """Render a crisp 8x8 board with geometric piece tokens (no OS-dependent chess emoji)."""
    out = []
    size = sq * 8
    out.append(
        f'<rect x="{bx - 1}" y="{by - 1}" width="{size + 2}" height="{size + 2}" '
        f'rx="4" fill="{t["border"]}" />'
    )
    for r in range(8):
        for c in range(8):
            fill = t["sq_light"] if (r + c) % 2 == 0 else t["sq_dark"]
            out.append(
                f'<rect x="{bx + c * sq}" y="{by + r * sq}" width="{sq}" height="{sq}" fill="{fill}" />'
            )

    if highlights:
        for alg, color, dashed in highlights:
            x, y = sq_xy(bx, by, sq, alg)
            dash = ' stroke-dasharray="3,2"' if dashed else ""
            out.append(
                f'<rect x="{x + 1.5}" y="{y + 1.5}" width="{sq - 3}" height="{sq - 3}" '
                f'rx="3" fill="none" stroke="{color}" stroke-width="2"{dash} />'
            )

    if labels:
        for i, fch in enumerate("abcdefgh"):
            out.append(
                f'<text x="{bx + i * sq + sq / 2}" y="{by + size + 13}" text-anchor="middle" '
                f'font-family="{MONO}" font-size="9" fill="{t["muted"]}">{fch}</text>'
            )
        for i in range(8):
            out.append(
                f'<text x="{bx - 8}" y="{by + i * sq + sq / 2 + 3}" text-anchor="end" '
                f'font-family="{MONO}" font-size="9" fill="{t["muted"]}">{8 - i}</text>'
            )

    rad = sq * 0.36
    fsize = round(sq * 0.44, 1)
    for color, kind, alg in pieces:
        x, y = sq_xy(bx, by, sq, alg)
        cx, cy = x + sq / 2, y + sq / 2
        if color == "W":
            fill, stroke, tcol = t["white_piece_fill"], t["white_piece_stroke"], t["white_piece_text"]
        else:
            fill, stroke, tcol = t["black_piece_fill"], t["black_piece_stroke"], t["black_piece_text"]
        out.append(
            f'<circle cx="{cx}" cy="{cy}" r="{rad}" fill="{fill}" stroke="{stroke}" stroke-width="1.25" />'
            f'<text x="{cx}" y="{cy + fsize * 0.35}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="{fsize}" font-weight="700" fill="{tcol}">{kind}</text>'
        )
    return "\n  ".join(out)


def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str) -> str:
    ang = math.atan2(y2 - y1, x2 - x1)
    hl = 7.5
    p1 = (x2 - hl * math.cos(ang - 0.45), y2 - hl * math.sin(ang - 0.45))
    p2 = (x2 - hl * math.cos(ang + 0.45), y2 - hl * math.sin(ang + 0.45))
    ex, ey = x2 - (hl * 0.6) * math.cos(ang), y2 - (hl * 0.6) * math.sin(ang)
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
        f'stroke="{color}" stroke-width="2" stroke-dasharray="3,2" />'
        f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}" />'
    )


def make_hero(t: dict) -> str:
    g127129 = [
        ("W", "K", "f3"), ("W", "B", "e2"),
        ("W", "p", "a4"), ("W", "p", "b5"), ("W", "p", "g3"), ("W", "p", "h4"),
        ("B", "K", "d7"), ("B", "B", "b6"),
        ("B", "p", "a7"), ("B", "p", "e3"), ("B", "p", "f5"), ("B", "p", "g5"), ("B", "p", "h6"),
    ]
    layers_svg = []
    acc_widths = [38, 39, 41, 45, 50, 62, 59, 57]
    for idx in range(8):
        y = 186 - idx * 20
        is_l5 = idx == 5
        fill = t["accent"] if is_l5 else t["bar_bg"]
        lcol = t["accent"] if is_l5 else t["muted"]
        fw = "700" if is_l5 else "500"
        layers_svg.append(
            f'<text x="646" y="{y + 10}" text-anchor="end" font-family="{MONO}" '
            f'font-size="9.5" font-weight="{fw}" fill="{lcol}">L{idx}</text>'
            f'<rect x="654" y="{y}" width="{acc_widths[idx]}" height="12" rx="2.5" fill="{fill}" />'
        )
    curves = [
        f'<path d="M 720 92 C 738 92, 738 {ty}, 756 {ty}" fill="none" '
        f'stroke="{t["accent"]}" stroke-width="1.2" stroke-opacity="{op}" />'
        for ty, op in [(54, 0.35), (86, 0.65), (122, 0.85), (158, 0.55), (190, 0.30)]
    ]
    board = draw_board(760, 42, 20, g127129, t, labels=False)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 256" width="100%" role="img" aria-label="Craniotomy: Auditing Supervised Activation Verbalizers and Round-Trip Consistency in chess-GPT">
  <rect x="1" y="1" width="958" height="254" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1.2" />
  <rect x="44" y="40" width="38" height="3.5" rx="1.75" fill="{t["accent"]}" />

  <text x="92" y="45" font-family="{MONO}" font-size="10.5" font-weight="600" letter-spacing="1.6" fill="{t["sage"]}">AIST4010 / ESTR4140 · MECHANISTIC INTERPRETABILITY</text>
  <text x="44" y="108" font-family="{SERIF}" font-size="50" font-weight="700" letter-spacing="-0.8" fill="{t["ink"]}">Craniotomy</text>
  <text x="44" y="144" font-family="{SANS}" font-size="16" fill="{t["muted"]}">Auditing supervised activation verbalizers and round-trip</text>
  <text x="44" y="166" font-family="{SANS}" font-size="16" fill="{t["muted"]}">consistency under exact chess ground truth in chess-GPT.</text>

  <line x1="44" y1="196" x2="590" y2="196" stroke="{t["border"]}" stroke-width="1" />
  <text x="44" y="220" font-family="{MONO}" font-size="11" fill="{t["muted"]}">YANG WENYU  <tspan fill="{t["accent"]}">·</tspan>  CHESS-GPT 25.7M  <tspan fill="{t["accent"]}">·</tspan>  QWEN2.5 0.5B–7B  <tspan fill="{t["accent"]}">·</tspan>  71,495 POSITIONS</text>

  <line x1="612" y1="32" x2="612" y2="224" stroke="{t["border"]}" stroke-width="1" />
  <text x="654" y="34" font-family="{MONO}" font-size="9.5" letter-spacing="1.1" fill="{t["muted"]}">RESID_POST</text>
  {"  ".join(layers_svg)}
  {"  ".join(curves)}
  {board}
  <text x="840" y="220" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{t["muted"]}">G127129 · m51 · <tspan fill="{t["sage"]}" font-weight="700">13/13 EXACT</tspan></text>
</svg>
'''


def make_kpis(t: dict) -> str:
    cards = [
        ("95.2%", "CLAIM PRECISION", "0.5B + Bo8 · [94.8, 95.6]", t["accent"], t["accent"]),
        ("51.2%", "EXACT FULL BOARD", "+7.8 pp Bo8 (vs. 60.9% probe)", t["ink"], t["sage"]),
        ("92.3%", "VERBALIZER-SIDE MISSES", "against 98.8% L5 CE probe", t["ink"], t["sage"]),
        ("+7.8 pp", "TEST-TIME SELECTION", "80% of oracle · beats maj-8", t["ink"], t["accent"]),
    ]
    parts = []
    w, gap = 228, 16
    for i, (num, label, sub, num_col, bar_col) in enumerate(cards):
        x = i * (w + gap)
        parts.append(
            f'<rect x="{x + 0.6}" y="1" width="{w - 1.2}" height="122" rx="10" '
            f'fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1.2" />'
            f'<rect x="{x + 20}" y="18" width="28" height="3" rx="1.5" fill="{bar_col}" />'
            f'<text x="{x + 20}" y="64" font-family="{SANS}" font-size="34" font-weight="700" '
            f'letter-spacing="-0.8" fill="{num_col}">{num}</text>'
            f'<text x="{x + 20}" y="86" font-family="{MONO}" font-size="10.2" font-weight="700" '
            f'letter-spacing="0.9" fill="{t["text"]}">{label}</text>'
            f'<text x="{x + 20}" y="105" font-family="{SANS}" font-size="11.5" fill="{t["muted"]}">{sub}</text>'
        )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 124" width="100%" role="img" aria-label="Headline results: 95.2% claim precision, 51.2% exact board, 92.3% verbalizer-side errors, +7.8 pp Best-of-8 test-time selection lift">
  {"  ".join(parts)}
</svg>
'''


def make_readout(t: dict) -> str:
    g144112 = [
        ("W", "K", "g1"), ("W", "Q", "f8"), ("W", "N", "f1"),
        ("W", "p", "d5"), ("W", "p", "e6"), ("W", "p", "g3"),
        ("B", "K", "a7"), ("B", "Q", "h5"), ("B", "B", "e4"),
        ("B", "p", "a6"), ("B", "p", "b7"),
    ]
    g74427 = [
        ("W", "K", "g1"), ("W", "Q", "f3"),
        ("W", "p", "a4"), ("W", "p", "e5"), ("W", "p", "g3"),
        ("B", "K", "e6"), ("B", "R", "c2"), ("B", "N", "d5"),
        ("B", "p", "g7"),
    ]

    sq = 25
    b1_x, b1_y = 32, 66
    b2_x, b2_y = 522, 66

    board1 = draw_board(
        b1_x, b1_y, sq, g144112, t, labels=True,
        highlights=[("f1", t["sage"], False), ("e2", t["accent"], True)],
    )
    f1x, f1y = sq_xy(b1_x, b1_y, sq, "f1")
    e2x, e2y = sq_xy(b1_x, b1_y, sq, "e2")
    arrow = draw_arrow(f1x + 5, f1y + 5, e2x + sq - 4, e2y + sq - 4, t["accent"])

    board2 = draw_board(
        b2_x, b2_y, sq, g74427, t, labels=True,
        highlights=[("d5", t["accent"], False)],
    )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 302" width="100%" role="img" aria-label="Qualitative Layer-5 readouts: G144112 spatial near-miss and G74427 Best-of-8 rescue">
  <!-- Panel A -->
  <rect x="1" y="1" width="468" height="300" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1.2" />
  <text x="24" y="28" font-family="{MONO}" font-size="10" font-weight="700" letter-spacing="1.2" fill="{t["accent"]}">CASE A · SPATIAL NEAR-MISS</text>
  <text x="24" y="48" font-family="{SANS}" font-size="14" font-weight="600" fill="{t["ink"]}">G144112 · Move 49 · 11 pieces</text>
  {board1}
  {arrow}
  <text x="254" y="84" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">CONDITIONING</text>
  <text x="254" y="101" font-family="{SANS}" font-size="12.5" fill="{t["text"]}">Single Layer-5 vector (no PGN)</text>

  <text x="254" y="130" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">0.5B VERBALIZER OUTPUT</text>
  <text x="254" y="147" font-family="{SANS}" font-size="12.5" fill="{t["text"]}">10/11 pieces + material exact</text>
  <text x="254" y="165" font-family="{MONO}" font-size="12" font-weight="700" fill="{t["accent"]}">Nf1 → Ne2 (dist = 1)</text>

  <text x="254" y="194" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">DUAL-PROBE CHECK</text>
  <text x="254" y="211" font-family="{SANS}" font-size="12.5" fill="{t["text"]}">CE probe right on f1 &amp; e2</text>

  <rect x="254" y="236" width="188" height="28" rx="6" fill="{t["accent_soft"]}" />
  <text x="348" y="254" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{t["accent"]}">VERBALIZER-SIDE ERROR</text>

  <!-- Panel B -->
  <rect x="491" y="1" width="468" height="300" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1.2" />
  <text x="514" y="28" font-family="{MONO}" font-size="10" font-weight="700" letter-spacing="1.2" fill="{t["sage"]}">CASE B · BEST-OF-8 RESCUE</text>
  <text x="514" y="48" font-family="{SANS}" font-size="14" font-weight="600" fill="{t["ink"]}">G74427 · Move 40 · 9 pieces</text>
  {board2}
  <text x="744" y="84" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">GREEDY DECODING</text>
  <text x="744" y="101" font-family="{MONO}" font-size="12" fill="{t["muted"]}">Predicts <tspan fill="{t["accent"]}" font-weight="700">Bd5</tspan> (piece mismatch)</text>

  <text x="744" y="130" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">TEST-TIME RERANK (K=8)</text>
  <text x="744" y="147" font-family="{MONO}" font-size="11.5" fill="{t["text"]}">argmin ‖Recon(t) − z‖²</text>
  <text x="744" y="165" font-family="{SANS}" font-size="12" fill="{t["muted"]}">Frozen mean-pool reconstructor</text>

  <text x="744" y="194" font-family="{MONO}" font-size="9.5" font-weight="700" letter-spacing="0.9" fill="{t["muted"]}">RERANKED OUTPUT</text>
  <text x="744" y="211" font-family="{MONO}" font-size="12" font-weight="700" fill="{t["sage"]}">Recovers Nd5 · 9/9 exact</text>

  <rect x="744" y="236" width="188" height="28" rx="6" fill="{t["sage_soft"]}" />
  <text x="838" y="254" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{t["sage"]}">EXACT BOARD (NO ORACLE)</text>
</svg>
'''


def main() -> None:
    for mode, theme in THEMES.items():
        (OUT_DIR / f"hero-{mode}.svg").write_text(make_hero(theme), encoding="utf-8")
        (OUT_DIR / f"kpis-{mode}.svg").write_text(make_kpis(theme), encoding="utf-8")
        (OUT_DIR / f"readout-{mode}.svg").write_text(make_readout(theme), encoding="utf-8")
    print(f"Wrote 6 theme-aware SVGs to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
