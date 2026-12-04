"""Plotly figures. Every plotted number comes from a solved operating point or a sweep."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from turbolab.engine.reference_engine import TIO540
from turbolab.system.limits import lycoming_max_map_inHg
from turbolab.thermo.properties import P_REF
from turbolab.thermo.units import HP, INHG, K_to_F
from turbolab.viz import theme
from turbolab.viz.theme import (BAD, CYAN, GOOD, MUTED, NAVY_2, ORANGE, PINK, PLOTLY_TEMP_SCALE, TEXT, VIOLET, YELLOW,
                                temp_color)

STATION_ORDER = ["1", "2", "3", "4", "5", "6", "7"]
STATION_NAMES = {"1": "1 ambient", "2": "2 compressor exit", "3": "3 intake manifold", "4": "4 turbine inlet",
                 "5": "5 turbine exit", "6": "6 wastegate exit", "7": "7 tailpipe"}


def _layout(fig: go.Figure, title: str | None = None, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(template="plotly_dark+turbolab", height=height, title=title, **kw)
    return fig


def _s(gas, T, p):
    """Specific entropy [kJ/(kg K)] at (T, p)."""
    return (gas.s0(T) - gas.R * np.log(p / P_REF)) / 1e3


# ---------------------------------------------------------------------------------------
# T-s diagrams
# ---------------------------------------------------------------------------------------
SUB = {"1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇"}


def ts_diagram(sol, title: str = "T–s diagram of the turbocharger loop", height: int = 620,
               other=None, other_name: str = "Case B", name: str = "Case A") -> go.Figure:
    """Process paths on T–s axes. With `other`, a second case is overlaid (dashed lines, diamond markers); the
    legend then lists each process once and toggles it in both cases."""
    fig = go.Figure()
    if not sol.running:
        return _layout(fig, "Engine stopped: no process to plot", height)
    g = sol.gas
    st = sol.stations
    Tgrid = np.linspace(205.0, 1300.0, 200)
    # isobars of the (first) case; stations at the same pressure share one line and one label
    groups: dict[float, list[str]] = {}
    for k in (("1", "2", "3", "4") if sol.turbocharged else ("1", "3", "4")):
        groups.setdefault(round(st[k].p, 0), []).append(k)
    for i, (p, ks) in enumerate(groups.items()):
        lab = " = ".join(f"p{SUB[k]}" for k in ks)
        fig.add_trace(go.Scatter(x=_s(g, Tgrid, p), y=Tgrid, mode="lines", line=dict(color="rgba(169,166,201,0.35)",
                                 width=1, dash="dot"), name=f"isobar {lab} = {p / INHG:.1f} in. Hg",
                                 hoverinfo="name", showlegend=False))
        Ty = 1290.0 - 42.0 * i  # staggered so labels of nearly equal pressures (p₂, p₃) do not overlap
        fig.add_annotation(x=float(_s(g, Ty, p)), y=Ty, text=lab, showarrow=False,
                           font=dict(color=MUTED, size=11), xanchor="left", xshift=3)
    shown: set[str] = set()
    compare = other is not None and other.running
    _add_process_traces(fig, sol, name if compare else None, primary=True, shown=shown)
    if compare:
        _add_process_traces(fig, other, other_name, primary=False, shown=shown)
    fig.update_xaxes(title=dict(text="specific entropy s  [kJ/(kg·K)],  s = s°(T) − R ln(p / 1 bar)", standoff=8),
                     automargin=True)
    fig.update_yaxes(title="temperature T  [K]")
    return _layout(fig, title, height, legend=dict(orientation="h", yanchor="top", y=-0.24, x=0,
                                                   font=dict(size=11)),
                   margin=dict(l=60, r=30, t=50 if title else 20, b=20))


def _add_process_traces(fig, sol, case: str | None, primary: bool, shown: set[str]) -> None:
    """Add one case's process lines and states. Each process is one legend group, so a legend entry
    toggles that process in every case; only the first case to draw it puts it in the legend."""
    g = sol.gas
    st = sol.stations
    S = {k: _s(g, s.T, s.p) for k, s in st.items()}
    T = {k: s.T for k, s in st.items()}
    op = 1.0 if primary else 0.6
    dash_rev = None if primary else "dash"          # isentropic paths and the intercooler
    dash_irr = "dash" if primary else "dashdot"     # straight lines joining actual end states

    def line(key, label, xs, ys, color, width, dash=None, legend=True):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash),
                                 opacity=op, name=label, legendgroup=key,
                                 showlegend=legend and key not in shown,
                                 hovertemplate=(f"{case}: " if case else "") + label + "<extra></extra>"))
        if legend:
            shown.add(key)

    if sol.turbocharged:
        c, t = sol.comp, sol.turb
        s2s = _s(g, c.T2s, st["2"].p)
        s5s = _s(g, t.T5s, st["5"].p)
        line("comp_s", "1→2s isentropic compression", [S["1"], s2s], [T["1"], c.T2s], CYAN, 2, dash_rev)
        line("comp", "1→2 compressor (end states)", [S["1"], S["2"]], [T["1"], T["2"]], VIOLET, 3, dash_irr)
        # intercooler: cooling with the pressure drop spread linearly along the path
        f = np.linspace(0, 1, 30)
        Tic = T["2"] + f * (T["3"] - T["2"])
        pic = st["2"].p + f * (st["3"].p - st["2"].p)
        line("ic", "2→3 intercooler", _s(g, Tic, pic), Tic, PINK, 3, dash_rev)
        line("eng", "3→4 engine (boundary model)", [S["3"], S["4"]], [T["3"], T["4"]],
             "rgba(169,166,201,0.6)", 1.5, "dot")
        line("turb_s", "4→5s isentropic expansion", [S["4"], s5s], [T["4"], t.T5s], YELLOW, 2, dash_rev)
        line("turb", "4→5 turbine (end states)", [S["4"], S["5"]], [T["4"], T["5"]], ORANGE, 3, dash_irr)
        pts = ["1", "2", "3", "4", "5"]
        if sol.m_wg + sol.m_leak > 0:  # with the gate shut (and no leak), state 6 carries no flow: not drawn
            line("wg", "4→6 wastegate throttle (h = const)", [S["4"], S["6"]], [T["4"], T["6"]], BAD, 2.5,
                 dash_rev)
            line("mix", "5, 6 → 7 tailpipe mixing", [S["6"], S["7"]], [T["6"], T["7"]], MUTED, 1.5, dash_rev,
                 legend=False)
            pts.append("6")
        line("mix", "5, 6 → 7 tailpipe mixing", [S["5"], S["7"]], [T["5"], T["7"]], MUTED, 1.5, dash_rev)
        pts.append("7")
        if sol.Q_ic > 0:
            line("ram", "c→c′ ram air through the intercooler", [S["c_in"], S["c_out"]], [T["c_in"], T["c_out"]],
                 GOOD, 2, dash_rev)
        extra_x, extra_y, extra_t = [s2s, s5s], [c.T2s, t.T5s], ["2s", "5s"]
    else:
        line("eng_na", "1→4 engine, naturally aspirated (boundary model)", [S["1"], S["4"]], [T["1"], T["4"]],
             "rgba(169,166,201,0.6)", 1.5, "dot")
        pts = ["1", "4"]
        extra_x, extra_y, extra_t = [], [], []
    xs = [S[k] for k in pts] + list(extra_x)
    ys = [T[k] for k in pts] + list(extra_y)
    labels = pts + extra_t
    sym = "circle" if primary else "diamond"
    states = f"{case}: states" if case else "states (2s, 5s: isentropic exit)"
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=labels, textposition="top left" if primary else "bottom right",
        textfont=dict(color=TEXT if primary else MUTED, size=13 if primary else 11),
        marker=dict(size=[13] * len(pts) + [8] * len(extra_t), color=ys, colorscale=PLOTLY_TEMP_SCALE,
                    cmin=200, cmax=1300, line=dict(color="#05050f", width=1.5), opacity=op,
                    symbol=[sym] * len(pts) + [f"{sym}-open"] * len(extra_t)),
        name=states, legendgroup=f"states_{case}",
        hovertemplate=(f"{case}<br>" if case else "") + "state %{text}<br>T = %{y:.1f} K<br>"
                      "s = %{x:.4f} kJ/(kg·K)<extra></extra>"))


def ts_turbomachinery(sol, height: int = 420) -> go.Figure:
    """Zoomed T–s views of the compressor and the turbine with isobars."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Compressor 1 → 2", "Turbine 4 → 5"), horizontal_spacing=0.1)
    if not (sol.running and sol.turbocharged):
        return _layout(fig, "No turbocharger operating", height)
    g = sol.gas
    st = sol.stations
    c, t = sol.comp, sol.turb
    for col, (ka, kb, Ts, Tlo, Thi, colr) in enumerate([("1", "2", c.T2s, st["1"].T - 15, st["2"].T + 25, VIOLET),
                                                         ("4", "5", t.T5s, st["5"].T - 30, st["4"].T + 25, ORANGE)], 1):
        Tg = np.linspace(Tlo, Thi, 80)
        for k in (ka, kb):
            fig.add_trace(go.Scatter(x=_s(g, Tg, st[k].p), y=Tg, mode="lines", showlegend=False,
                                     line=dict(color="rgba(169,166,201,0.4)", dash="dot", width=1),
                                     hovertemplate=f"isobar p = {st[k].p / INHG:.2f} in. Hg<extra></extra>"), row=1, col=col)
        sa, sb = _s(g, st[ka].T, st[ka].p), _s(g, st[kb].T, st[kb].p)
        ss = _s(g, Ts, st[kb].p)
        fig.add_trace(go.Scatter(x=[sa, ss], y=[st[ka].T, Ts], mode="lines+markers", line=dict(color=CYAN, width=2),
                                 marker=dict(size=8), showlegend=False,
                                 hovertemplate="isentropic<br>T = %{y:.1f} K<extra></extra>"), row=1, col=col)
        fig.add_trace(go.Scatter(x=[sa, sb], y=[st[ka].T, st[kb].T], mode="lines+markers+text",
                                 text=[ka, kb], textposition="top left", line=dict(color=colr, width=3, dash="dash"),
                                 marker=dict(size=11, color=[st[ka].T, st[kb].T], colorscale=PLOTLY_TEMP_SCALE, cmin=200,
                                             cmax=1300), showlegend=False,
                                 hovertemplate="T = %{y:.1f} K<br>s = %{x:.4f}<extra></extra>"), row=1, col=col)
        fig.add_annotation(x=ss, y=Ts, text=f"{kb}s", showarrow=False, xanchor="right", font=dict(color=CYAN),
                           row=1, col=col)
        fig.update_xaxes(title_text="s [kJ/(kg·K)]", row=1, col=col)
    fig.update_yaxes(title_text="T [K]", row=1, col=1)
    dTc = st["2"].T - c.T2s
    dTt = st["5"].T - t.T5s
    fig.add_annotation(text=f"η_c = {sol.effective['eta_c']:.2f}: T₂ − T₂ₛ = {dTc:.1f} K", x=0.0, y=-0.25,
                       xref="paper", yref="paper", showarrow=False, font=dict(color=MUTED), xanchor="left")
    fig.add_annotation(text=f"η_t = {sol.effective['eta_t']:.2f}: T₅ − T₅ₛ = {dTt:.1f} K", x=1.0, y=-0.25,
                       xref="paper", yref="paper", showarrow=False, font=dict(color=MUTED), xanchor="right")
    return _layout(fig, None, height, margin=dict(l=60, r=20, t=40, b=80))


# ---------------------------------------------------------------------------------------
# energy flow
# ---------------------------------------------------------------------------------------
def energy_sankey(sol, height: int = 480) -> go.Figure:
    """First-law energy flow, enthalpies referenced to ambient temperature (h0 = h(T1))."""
    if not sol.running:
        return _layout(go.Figure(), "Engine stopped", height)
    g = sol.gas
    st = sol.stations
    eng = sol.eng
    h0 = g.h(sol.T1)
    kw = 1e-3
    exh = eng.m_e * (g.h(st["4"].T) - h0)
    tail = eng.m_e * (g.h(st["7"].T) - h0)
    charge = eng.m_a * (g.h(st["3"].T) - h0)
    labels = ["Fuel energy ṁf·LHV", "Charge-air enthalpy (from compressor)", "Engine", "Brake power → propeller",
              "Heat to cooling air & oil", "Unburned fuel (rich mixture)", "Exhaust enthalpy at turbine inlet",
              "Turbine shaft work", "Compressor work", "Bearing friction", "Tailpipe enthalpy → atmosphere",
              "Intercooler heat → ram air", "Returned to engine as charge-air enthalpy"]
    colors = [YELLOW, VIOLET, "#7a76c8", GOOD, PINK, "#8c89b3", ORANGE, YELLOW, CYAN, BAD, "#ff7a45", GOOD, VIOLET]
    links = [(0, 2, eng.Q_fuel), (2, 3, eng.P_b), (2, 4, eng.Q_loss), (2, 5, eng.Q_unburned), (2, 6, exh)]
    if sol.turbocharged:
        links += [(1, 2, charge), (6, 7, sol.W_t), (6, 10, tail), (7, 8, sol.W_c), (7, 9, sol.bearing_loss),
                  (8, 11, sol.Q_ic), (8, 12, sol.W_c - sol.Q_ic)]
    else:
        links += [(6, 10, tail)]
    src, tgt, val, lcol = [], [], [], []
    for a, b, v in links:
        if v * kw < 1e-3:
            continue
        src.append(a)
        tgt.append(b)
        val.append(v * kw)
        c = colors[b].lstrip("#")
        lcol.append(f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},0.35)")
    fig = go.Figure(go.Sankey(
        arrangement="snap", valueformat=".1f", valuesuffix=" kW",
        node=dict(label=labels, color=colors, pad=18, thickness=16, line=dict(color="#05050f", width=0.5)),
        link=dict(source=src, target=tgt, value=val, color=lcol)))
    return _layout(fig, "Energy flow (first law, enthalpy referenced to ambient T₁)", height,
                   font=dict(size=12, color=TEXT))


# ---------------------------------------------------------------------------------------
# station data, gauges, second law
# ---------------------------------------------------------------------------------------
def station_bars(sol, height: int = 380) -> go.Figure:
    st = sol.stations
    keys = STATION_ORDER
    names = [STATION_NAMES[k] for k in keys]
    Ts = [st[k].T for k in keys]
    ps = [st[k].p / INHG for k in keys]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Temperature", "Pressure"), horizontal_spacing=0.1)
    fig.add_trace(go.Bar(x=names, y=Ts, marker=dict(color=[temp_color(t) for t in Ts]),
                         text=[f"{t:.0f} K<br>{K_to_F(t):.0f} °F" for t in Ts], textposition="outside",
                         hovertemplate="%{x}<br>T = %{y:.1f} K<extra></extra>", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=ps, marker=dict(color=[temp_color(t) for t in Ts]),
                         text=[f"{p:.1f}" for p in ps], textposition="outside",
                         hovertemplate="%{x}<br>p = %{y:.2f} in. Hg<extra></extra>", showlegend=False), row=1, col=2)
    fig.update_yaxes(title_text="T [K]", row=1, col=1, range=[0, max(Ts) * 1.18])
    fig.update_yaxes(title_text="p [in. Hg]", row=1, col=2, range=[0, max(ps) * 1.18])
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, None, height, margin=dict(l=60, r=20, t=40, b=90))


def gauges(sol, height: int = 230) -> go.Figure:
    run = sol.running
    map_inhg = sol.map_Pa / INHG if run else sol.p1 / INHG
    tit = K_to_F(sol.T4) if run else K_to_F(sol.T1)
    t3 = K_to_F(sol.stations["3"].T)
    pw = sol.P_b / HP
    fig = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])

    def gauge(value, title, rng, limit, steps, suffix, col, fmt=".1f"):
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=value, number=dict(suffix=suffix, valueformat=fmt, font=dict(size=26, color=TEXT)),
            title=dict(text=title, font=dict(size=13, color=MUTED)),
            gauge=dict(axis=dict(range=rng, tickcolor=MUTED, tickfont=dict(color=MUTED, size=10)),
                       bar=dict(color=BAD if (limit is not None and value > limit) else ORANGE, thickness=0.28),
                       bgcolor=NAVY_2, borderwidth=1, bordercolor="rgba(155,92,255,0.4)", steps=steps,
                       threshold=dict(line=dict(color=BAD, width=4), thickness=0.85, value=limit) if limit else None)),
            row=1, col=col)

    gauge(map_inhg, "Manifold pressure [in. Hg]", [10, 50], TIO540.rated_map_inHg,
          [dict(range=[10, 42], color="rgba(61,220,151,0.13)")], "", 1)
    gauge(tit, "Turbine inlet temp. [°F]", [0, 2000], TIO540.max_tit_F,
          [dict(range=[1700, 1750], color="rgba(255,210,63,0.25)")], "", 2, ".0f")
    gauge(t3, "Induction air temp. [°F]", [-60, 450], TIO540.max_induction_air_F,
          [dict(range=[-60, 400], color="rgba(76,201,240,0.10)")], "", 3, ".0f")
    gauge(pw, "Brake power [hp]", [0, 420], None, [dict(range=[0, 350], color="rgba(108,43,217,0.18)")], "", 4, ".0f")
    return _layout(fig, None, height, margin=dict(l=25, r=25, t=50, b=10))


def entropy_bars(sol, height: int = 360) -> go.Figure:
    sg = sol.s_gen()
    names = list(sg)
    vals = [sg[k] for k in names]
    T0 = sol.T1
    xd = [T0 * v / 1e3 for v in vals]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Entropy generation Ṡ_gen [W/K]",
                                                        f"Exergy destroyed T₀·Ṡ_gen [kW] (T₀ = {T0:.0f} K)"))
    cols = [VIOLET, PINK, ORANGE, BAD, YELLOW][:len(names)]
    # three significant figures: the mixer and a nearly shut wastegate generate very little entropy
    fig.add_trace(go.Bar(x=names, y=vals, marker_color=cols, text=[f"{v:.3g}" for v in vals], textposition="outside",
                         hovertemplate="%{x}<br>Ṡ_gen = %{y:.4g} W/K<extra></extra>", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=xd, marker_color=cols, text=[f"{v:.3g}" for v in xd], textposition="outside",
                         hovertemplate="%{x}<br>T₀·Ṡ_gen = %{y:.4g} kW<extra></extra>", showlegend=False), row=1, col=2)
    top = max(vals + [1e-9])
    fig.update_yaxes(range=[min(0, min(vals + [0])) * 1.2, top * 1.25], row=1, col=1)
    fig.update_yaxes(range=[0, max(xd + [1e-9]) * 1.25], row=1, col=2)
    return _layout(fig, None, height, margin=dict(l=60, r=20, t=50, b=60))


def work_heat_bars(sol, height: int = 340) -> go.Figure:
    """Turbocharger-side transfer rates. Brake power (an order of magnitude larger) is left out so the
    turbocharger terms stay readable; it is in the KPIs and the energy-flow diagram."""
    items = [("Turbine work Ẇt", sol.W_t, ORANGE), ("Compressor work Ẇc", sol.W_c, VIOLET),
             ("Bearing friction (1 − ηm)Ẇt", sol.bearing_loss, BAD), ("Intercooler heat Q̇ic", sol.Q_ic, PINK),
             ("Engine pumping loss (p₄ − p₃)V̇", sol.eng.W_pump if sol.eng else 0.0, CYAN)]
    vals = [i[1] / 1e3 for i in items]
    fig = go.Figure(go.Bar(x=[i[0] for i in items], y=vals, marker_color=[i[2] for i in items],
                           text=[f"{v:.2f}" for v in vals], textposition="outside",
                           hovertemplate="%{x}<br>%{y:.3f} kW<extra></extra>"))
    fig.update_yaxes(title="kW", range=[min(0.0, min(vals)) * 1.2, max(vals + [1e-9]) * 1.18])
    return _layout(fig, "Turbocharger work and heat transfer rates", height)


# ---------------------------------------------------------------------------------------
# sweeps
# ---------------------------------------------------------------------------------------
def line_plot(x, series: list[tuple[str, np.ndarray, str]], xlabel: str, ylabel: str, title: str | None = None,
              height: int = 380, markers: bool = True, vlines: list[tuple[float, str]] | None = None,
              hlines: list[tuple[float, str]] | None = None, y2: list[tuple[str, np.ndarray, str]] | None = None,
              y2label: str | None = None) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": bool(y2)}]])
    for name, y, color in series:
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers" if markers else "lines",
                                 line=dict(color=color, width=3), marker=dict(size=6)), secondary_y=False)
    for name, y, color in (y2 or []):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers" if markers else "lines",
                                 line=dict(color=color, width=2, dash="dash"), marker=dict(size=5)), secondary_y=True)
    for xv, lab in (vlines or []):
        fig.add_vline(x=xv, line=dict(color=YELLOW, dash="dot", width=2), annotation_text=lab,
                      annotation_font_color=YELLOW)
    for yv, lab in (hlines or []):
        fig.add_hline(y=yv, line=dict(color=BAD, dash="dash", width=1.5), annotation_text=lab,
                      annotation_font_color=BAD, annotation_position="top left")
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel, secondary_y=False)
    if y2:
        fig.update_yaxes(title_text=y2label, secondary_y=True, showgrid=False, tickmode="auto")
    return _layout(fig, title, height, legend=dict(orientation="h", y=1.12, x=0))


def altitude_overview(tc, na=None, ca_ft: float | None = None, height: int = 460) -> go.Figure:
    """Manifold pressure and brake power vs altitude (turbocharged vs naturally aspirated)."""
    z = tc.values
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Manifold pressure", "Brake power"), horizontal_spacing=0.1)
    fig.add_trace(go.Scatter(x=z, y=tc.series("map_inHg"), name="turbocharged (model)", line=dict(color=ORANGE, width=3)),
                  row=1, col=1)
    lim = [lycoming_max_map_inHg(v) for v in z]
    zl = [v for v, l in zip(z, lim) if l is not None]
    fig.add_trace(go.Scatter(x=zl, y=[l for l in lim if l is not None], name="Lycoming max MAP (Fig. 3-2)",
                             line=dict(color=YELLOW, dash="dot", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=z, y=tc.series("p1_inHg"), name="ambient p₁", line=dict(color=CYAN, dash="dash", width=2)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=z, y=tc.series("P_b_hp"), name="turbocharged power", line=dict(color=PINK, width=3)),
                  row=1, col=2)
    if na is not None:
        fig.add_trace(go.Scatter(x=na.values, y=na.series("P_b_hp"), name="naturally aspirated power",
                                 line=dict(color=VIOLET, width=3, dash="dash")), row=1, col=2)
    if ca_ft:
        for col in (1, 2):
            fig.add_vline(x=ca_ft, line=dict(color=YELLOW, width=1.5, dash="dot"), row=1, col=col)
        fig.add_annotation(x=ca_ft, y=1.02, yref="paper", xref="x", text=f"critical altitude {ca_ft:,.0f} ft",
                           showarrow=False, font=dict(color=YELLOW, size=11))
    fig.update_xaxes(title_text="pressure altitude [ft]")
    fig.update_yaxes(title_text="in. Hg", row=1, col=1)
    fig.update_yaxes(title_text="hp", row=1, col=2)
    return _layout(fig, None, height, legend=dict(orientation="h", y=-0.2))


# ---------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------
def compare_stations(a, b, name_a="Case A", name_b="Case B", height: int = 400) -> go.Figure:
    keys = STATION_ORDER
    names = [STATION_NAMES[k] for k in keys]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Temperature [K]", "Pressure [in. Hg]"), horizontal_spacing=0.1)
    for sol, nm, col in ((a, name_a, ORANGE), (b, name_b, VIOLET)):
        fig.add_trace(go.Bar(x=names, y=[sol.stations[k].T for k in keys], name=nm, marker_color=col,
                             legendgroup=nm), row=1, col=1)
        fig.add_trace(go.Bar(x=names, y=[sol.stations[k].p / INHG for k in keys], name=nm, marker_color=col,
                             legendgroup=nm, showlegend=False), row=1, col=2)
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, None, height, legend=dict(orientation="h", y=1.15), margin=dict(l=60, r=20, t=60, b=90))


def compare_energy(a, b, name_a="Case A", name_b="Case B", height: int = 400) -> go.Figure:
    """Energy transfer rates of two cases. Turbocharger terms and engine terms differ by an order of
    magnitude, so they get separate panels (each with its own kW scale)."""
    def turbo(s):
        return [s.W_t / 1e3, s.W_c / 1e3, s.bearing_loss / 1e3, s.Q_ic / 1e3,
                (s.eng.W_pump if s.eng else 0) / 1e3]

    def engine(s):
        return [s.P_b / 1e3, (s.eng.Q_loss if s.eng else 0) / 1e3, (s.eng.Q_fuel if s.eng else 0) / 1e3]
    n_turbo = ["Turbine work", "Compressor work", "Bearing friction", "Intercooler heat", "Pumping loss"]
    n_eng = ["Brake power", "Heat to cooling air & oil", "Fuel energy"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.08,
                        subplot_titles=("Turbocharger and intercooler [kW]", "Engine [kW]"))
    for s, nm, colr in ((a, name_a, ORANGE), (b, name_b, VIOLET)):
        for col, names, v in ((1, n_turbo, turbo(s)), (2, n_eng, engine(s))):
            fig.add_trace(go.Bar(x=names, y=v, name=nm, marker_color=colr, legendgroup=nm, showlegend=col == 1,
                                 text=[f"{x:.1f}" for x in v], textposition="outside",
                                 hovertemplate=f"{nm}<br>%{{x}}: %{{y:.2f}} kW<extra></extra>"), row=1, col=col)
    for col, f in ((1, turbo), (2, engine)):
        vals = f(a) + f(b)
        fig.update_yaxes(range=[min(0.0, min(vals)) * 1.2, max(vals + [1e-9]) * 1.18], row=1, col=col)
    fig.update_layout(barmode="group")
    return _layout(fig, None, height, legend=dict(orientation="h", y=1.16), margin=dict(l=60, r=20, t=70, b=60))


def compare_efficiency(a, b, name_a="Case A", name_b="Case B", height: int = 360) -> go.Figure:
    def vals(s):
        e = s.effective
        return [100 * e.get("eta_c", 0), 100 * e.get("eta_t", 0), 100 * s.turbo_efficiency,
                100 * (s.eng.eta_brake_thermal if s.eng else 0), 100 * s.P_b / (TIO540.rated_power_hp * HP)]
    names = ["η_c", "η_t (effective)", "η_c·η_t·η_m", "Brake thermal efficiency", "Power, % of rated"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=vals(a), name=name_a, marker_color=ORANGE, text=[f"{v:.1f}" for v in vals(a)],
                         textposition="outside"))
    fig.add_trace(go.Bar(x=names, y=vals(b), name=name_b, marker_color=VIOLET, text=[f"{v:.1f}" for v in vals(b)],
                         textposition="outside"))
    fig.update_yaxes(title="%")
    fig.update_layout(barmode="group")
    return _layout(fig, "Efficiency and overall performance", height, legend=dict(orientation="h", y=1.15))
