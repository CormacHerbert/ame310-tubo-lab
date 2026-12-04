"""Visual theme: palette, temperature colour map and the Plotly template.

Colour theory: the base is a cool, dark triad (black / navy / purple) and the
stand-out accents are the warm complements (orange, yellow, pink). The same ramp
encodes temperature everywhere in the app: cold gas is deep blue, warming through
purple and pink to orange, with the hottest exhaust in yellow, the way a glowing
body shifts colour as it heats.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go
import plotly.io as pio

BLACK = "#05050F"
NAVY = "#0B0B2B"
NAVY_2 = "#13133F"
PANEL = "#10103A"
PURPLE = "#6C2BD9"
VIOLET = "#9B5CFF"
ORANGE = "#FF8C1A"
YELLOW = "#FFD23F"
PINK = "#FF3E9A"
CYAN = "#4CC9F0"
TEXT = "#ECEAF8"
MUTED = "#A9A6C9"
GRID = "rgba(155, 92, 255, 0.16)"
GOOD = "#3DDC97"
WARN = YELLOW
BAD = "#FF4D6D"

# Temperature colour ramp (position on a logarithmic temperature scale, colour)
T_MIN, T_MAX = 200.0, 1300.0
TEMP_STOPS = [
    (0.00, "#0B1E6B"),  # deep blue  (cold, high-altitude air)
    (0.22, "#2E2A9E"),  # indigo
    (0.42, "#7A2DC4"),  # purple     (compressed charge)
    (0.60, "#FF3E9A"),  # pink
    (0.80, "#FF8C1A"),  # orange     (exhaust)
    (1.00, "#FFD23F"),  # yellow     (hottest exhaust)
]
PLOTLY_TEMP_SCALE = [[p, c] for p, c in TEMP_STOPS]


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def temp_fraction(T: float) -> float:
    """Position of temperature T [K] on the log scale, clipped to [0, 1]."""
    T = min(max(T, T_MIN), T_MAX)
    return math.log(T / T_MIN) / math.log(T_MAX / T_MIN)


def temp_color(T: float, alpha: float | None = None) -> str:
    x = temp_fraction(T)
    for (p0, c0), (p1, c1) in zip(TEMP_STOPS, TEMP_STOPS[1:]):
        if x <= p1:
            f = 0.0 if p1 == p0 else (x - p0) / (p1 - p0)
            r0, g0, b0 = _hex_to_rgb(c0)
            r1, g1, b1 = _hex_to_rgb(c1)
            r, g, b = (round(r0 + f * (r1 - r0)), round(g0 + f * (g1 - g0)), round(b0 + f * (b1 - b0)))
            return f"rgba({r},{g},{b},{alpha})" if alpha is not None else f"#{r:02x}{g:02x}{b:02x}"
    return TEMP_STOPS[-1][1]


def plotly_template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,11,43,0.55)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(size=16, color=TEXT), x=0.0, xanchor="left"),
        colorway=[ORANGE, PINK, YELLOW, CYAN, VIOLET, GOOD, "#F15BB5", "#FEE440"],
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(155,92,255,0.4)", ticks="outside",
                   tickcolor="rgba(155,92,255,0.4)"),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="rgba(155,92,255,0.4)", ticks="outside",
                   tickcolor="rgba(155,92,255,0.4)"),
        legend=dict(bgcolor="rgba(11,11,43,0.6)", bordercolor="rgba(155,92,255,0.3)", borderwidth=1),
        hoverlabel=dict(bgcolor=NAVY_2, bordercolor=VIOLET, font=dict(color=TEXT)),
        margin=dict(l=60, r=20, t=50, b=50),
    )
    return t


pio.templates["turbolab"] = plotly_template()
pio.templates.default = "plotly_dark+turbolab"
