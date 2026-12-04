"""Investigations: the seven planned parameter studies plus a custom sweep builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from turbolab.investigations import INVESTIGATIONS, TITLES
from turbolab.system.sweeps import QUANTITIES
from turbolab.ui import style
from turbolab.ui.state import DEFAULTS, inputs_from, persist, sweep_cached
from turbolab.viz import plots
from turbolab.viz.theme import CYAN, ORANGE, PINK, VIOLET, YELLOW

# parameter: (label, min, max, default range, unit scale shown -> Inputs value)
PARAMS = {
    "altitude_ft": ("Pressure altitude [ft]", 0.0, 30_000.0, (0.0, 25_000.0), 1.0),
    "isa_dev_K": ("ISA deviation [°C]", -30.0, 40.0, (0.0, 30.0), 1.0),
    "rpm": ("Engine speed [rpm]", 1800.0, 2500.0, (2000.0, 2500.0), 1.0),
    "phi": ("Equivalence ratio φ", 0.80, 1.75, (0.90, 1.70), 1.0),
    "map_target_inHg": ("Target MAP [in. Hg] (automatic wastegate)", 20.0, 45.0, (25.0, 42.0), 1.0),
    "wastegate_opening": ("Wastegate opening [%] (manual wastegate)", 0.0, 100.0, (0.0, 100.0), 0.01),
    "ic_effectiveness": ("Intercooler effectiveness ε", 0.0, 0.95, (0.0, 0.95), 1.0),
    "ram_air_ratio": ("Ram-air / charge-air ratio", 0.2, 3.0, (0.3, 3.0), 1.0),
    "ic_dp_frac": ("Intercooler pressure drop [%]", 0.0, 10.0, (0.0, 10.0), 0.01),
    "eta_c": ("Compressor efficiency η_c", 0.50, 1.00, (0.60, 0.85), 1.0),
    "eta_t": ("Turbine effective efficiency η_t", 0.25, 1.00, (0.30, 0.60), 1.0),
    "eta_m": ("Shaft mechanical efficiency η_m", 0.80, 1.00, (0.85, 1.00), 1.0),
    "eta_v": ("Volumetric efficiency η_v", 0.70, 1.00, (0.75, 0.95), 1.0),
    "turbine_area_factor": ("Turbine area factor (× stock)", 0.60, 1.50, (0.70, 1.30), 1.0),
}
COLORS = [ORANGE, PINK, CYAN, VIOLET, YELLOW, "#3DDC97"]


def render() -> None:
    style.inject(240.0, 1100.0)
    st.markdown("## Investigations")
    st.caption("Seven parameter studies of the turbocharger loop. Every finding below is generated from the computed "
               "results, so the numbers always match the plots. Results are cached after the first run.")
    keys = list(INVESTIGATIONS) + ["custom"]
    choice = st.segmented_control("Investigation", keys, default="altitude", key="inv_choice",
                                  format_func=lambda k: TITLES.get(k, "+ Custom sweep"), label_visibility="collapsed")
    choice = choice or "altitude"
    if choice == "custom":
        _custom()
        return
    with st.spinner("Solving the parameter study (each point is a full steady-state solution)..."):
        inv = INVESTIGATIONS[choice]()
    st.markdown(f"### {inv.title}")
    st.markdown(f"**Question.** {inv.question}")
    st.markdown(f"**Set-up.** {inv.setup}")
    with st.container(border=True):
        st.markdown("**Findings**")
        for f in inv.findings:
            st.markdown(f"- {f}")
    figs = inv.figures
    # the first figure full width, the rest in pairs
    fig0, cap0 = figs[0]
    st.plotly_chart(fig0, key=f"inv_{choice}_0")
    if cap0:
        st.caption(cap0)
    for i in range(1, len(figs), 2):
        cols = st.columns(2)
        for j, (col, (fig, cap)) in enumerate(zip(cols, figs[i:i + 2])):
            with col:
                st.plotly_chart(fig, key=f"inv_{choice}_{i + j}")
                if cap:
                    st.caption(cap)
    if inv.table is not None:
        with st.expander("Data table", icon=":material/table:"):
            st.dataframe(inv.table, hide_index=True)
            st.download_button("Download CSV", inv.table.to_csv(index=False).encode("utf-8"),
                               file_name=f"investigation_{choice}.csv", mime="text/csv", icon=":material/download:")


def _custom() -> None:
    st.markdown("### Custom sweep")
    st.markdown("Vary one parameter, keep the rest fixed, and plot any of the recorded quantities.")
    c1, c2 = st.columns([1, 1])
    base_src = c1.radio("Fixed settings", ["Free Play lab", "Default rated point"], horizontal=True, key="inv_c_base",
                        help="'Free Play lab' uses the current sidebar settings of the Free Play page.")
    vals = dict(persist("lab")) if base_src == "Free Play lab" else dict(DEFAULTS)
    param = c2.selectbox("Swept parameter", list(PARAMS), format_func=lambda k: PARAMS[k][0], key="inv_c_param")
    lab, lo, hi, rng, scale = PARAMS[param]
    c3, c4 = st.columns([3, 1])
    step = (hi - lo) / 200
    r = c3.slider("Range", lo, hi, rng, step=step, key=f"inv_c_rng_{param}")
    n = c4.number_input("Points", 3, 61, 21, 1, key="inv_c_n")
    ys = st.multiselect("Quantities to plot", list(QUANTITIES), default=["map_inHg", "P_b_hp"],
                        format_func=lambda k: QUANTITIES[k][0], key="inv_c_y", max_selections=6)
    base = inputs_from(vals).with_(engine_running=True)
    if param == "wastegate_opening":
        base = base.with_(wastegate_mode="manual")
    if param == "map_target_inHg":
        base = base.with_(wastegate_mode="auto")
    x_show = np.linspace(r[0], r[1], int(n))
    x_model = tuple(float(v) for v in x_show * scale)
    if not ys:
        st.info("Pick at least one quantity.")
        return
    res = sweep_cached(base, param, x_model)
    units: dict[str, list] = {}
    for k in ys:
        unit = QUANTITIES[k][0].rsplit("[", 1)[-1].rstrip("]") if "[" in QUANTITIES[k][0] else QUANTITIES[k][0]
        units.setdefault(unit, []).append(k)
    groups = list(units.items())
    left = groups[0]
    right = groups[1:] if len(groups) > 1 else []
    series = [(QUANTITIES[k][0], res.series(k), COLORS[i % len(COLORS)]) for i, k in enumerate(left[1])]
    y2 = [(QUANTITIES[k][0], res.series(k), COLORS[(len(series) + i) % len(COLORS)])
          for i, k in enumerate([k for _, ks in right for k in ks])]
    fig = plots.line_plot(x_show, series, lab, left[0], None, height=460, y2=y2 or None,
                          y2label=" / ".join(u for u, _ in right) if right else None)
    st.plotly_chart(fig, key="inv_custom_plot")
    bad = int(np.count_nonzero(~res.ok))
    if bad:
        st.warning(f"{bad} point(s) have no steady solution (left blank): {res.messages[int(np.argmax(~res.ok))]}")
    status = pd.Series(res.status).value_counts().to_dict()
    st.caption("Controller status over the sweep: " + ", ".join(f"{k}: {v}" for k, v in status.items()))
    df = pd.DataFrame({lab: x_show} | {QUANTITIES[k][0]: res.series(k) for k in ys} | {"status": res.status})
    with st.expander("Data table", icon=":material/table:"):
        st.dataframe(df, hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"sweep_{param}.csv",
                           mime="text/csv", icon=":material/download:")


__all__ = ["render"]
