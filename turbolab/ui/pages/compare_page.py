"""Comparison Mode: two complete operating cases side by side."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from turbolab.system.sweeps import QUANTITIES
from turbolab.ui import style
from turbolab.ui.controls import operating_controls
from turbolab.ui.state import inputs_from, reset_controls, set_control, solve_cached, sweep_cached
from turbolab.viz import plots
from turbolab.viz.schematic import engine_diagram
from turbolab.viz.theme import ORANGE, VIOLET

NS_A, NS_B = "cmpA", "cmpB"

# name: (label, changes to case A, changes to case B); every other control at its default
PRESETS = {
    "altitude": ("Sea level vs 20,000 ft (controller at 42 in. Hg)", {}, {"altitude_ft": 20_000.0}),
    "na": ("Turbocharged vs naturally aspirated at 15,000 ft", {"altitude_ft": 15_000.0},
           {"altitude_ft": 15_000.0, "turbocharged": False}),
    "ic": ("Intercooler in service vs bypassed (7,000 ft, ISA +25 °C)", {"altitude_ft": 7_000.0, "isa_dev_K": 25.0},
           {"altitude_ft": 7_000.0, "isa_dev_K": 25.0, "intercooler_on": False}),
    "mixture": ("Full rich vs peak TIT (10,000 ft, 2400 rpm, 32 in. Hg)",
                {"altitude_ft": 10_000.0, "rpm": 2400.0, "map_target_inHg": 32.0},
                {"altitude_ft": 10_000.0, "rpm": 2400.0, "map_target_inHg": 32.0, "phi": 1.0}),
    "cp": ("Variable cₚ (NASA) vs constant cₚ (cold-air standard), rated point", {}, {"property_model": "constant"}),
    "eff": ("Stock vs higher-efficiency turbocharger at 20,000 ft", {"altitude_ft": 20_000.0},
            {"altitude_ft": 20_000.0, "eta_c": 0.78, "eta_t": 0.46}),
    "speed": ("2500 rpm vs 2200 rpm at 32 in. Hg, 12,000 ft",
              {"altitude_ft": 12_000.0, "map_target_inHg": 32.0, "phi": 1.0},
              {"altitude_ft": 12_000.0, "map_target_inHg": 32.0, "phi": 1.0, "rpm": 2200.0}),
}

ROW_KEYS = ["map_inHg", "P_b_hp", "pr", "wastegate_pct", "p4_inHg", "back_ratio", "T1_F", "T2_F", "T3_F", "TIT_F",
            "T7_F", "m_a", "rho3", "W_c_kW", "W_t_kW", "Q_ic_kW", "W_pump_hp", "fuel_gph", "bsfc", "eta_bth",
            "S_gen_total"]


def _apply_preset(key: str) -> None:
    _, a, b = PRESETS[key]
    for ns, changes in ((NS_A, a), (NS_B, b)):
        reset_controls(ns)
        for k, v in changes.items():
            set_control(ns, k, v)


def _value(sol, key):
    try:
        v = float(QUANTITIES[key][1](sol))
    except (ZeroDivisionError, TypeError, AttributeError):
        return float("nan")
    return v


def render() -> None:
    style.inject(250.0, 1000.0)
    if f"_persist_{NS_A}" not in st.session_state and f"_persist_{NS_B}" not in st.session_state:
        _apply_preset(next(iter(PRESETS)))  # first visit: open on a meaningful comparison, not two equal cases
    st.markdown("## Comparison Mode")
    st.caption("Set up two complete operating cases and compare pressures, temperatures, mass flows, energy transfers, "
               "work, efficiencies and overall performance. Start from a preset or set every control yourself. "
               f"The page opens with the first preset loaded ({PRESETS[next(iter(PRESETS))][0]}).")
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    pkey = c1.selectbox("Preset comparison", list(PRESETS), format_func=lambda k: PRESETS[k][0], key="cmp_preset")
    c2.button("Load preset", icon=":material/download:", on_click=_apply_preset, args=(pkey,), width="stretch",
              type="primary")

    ca, cb = st.columns(2, gap="large")
    ca.markdown(f"<h4 style='color:{ORANGE};margin:0'>Case A settings</h4>", unsafe_allow_html=True)
    cb.markdown(f"<h4 style='color:{VIOLET};margin:0'>Case B settings</h4>", unsafe_allow_html=True)
    va = operating_controls(NS_A, container=ca.container(height=430, border=True), compact=True)
    vb = operating_controls(NS_B, container=cb.container(height=430, border=True), compact=True)
    st.caption("Scroll inside each panel for all controls.")
    ia, ib = inputs_from(va), inputs_from(vb)
    sa, ea = solve_cached(ia)
    sb, eb = solve_cached(ib)

    da, db = st.columns(2, gap="medium")
    with da:
        st.markdown(f"<b style='color:{ORANGE}'>Case A</b>", unsafe_allow_html=True)
        if sa is not None:
            engine_diagram(sa, key="cmp_diag_a")
        else:
            st.error(f"Case A has no steady operating point: {ea}")
    with db:
        st.markdown(f"<b style='color:{VIOLET}'>Case B</b>", unsafe_allow_html=True)
        if sb is not None:
            engine_diagram(sb, key="cmp_diag_b")
        else:
            st.error(f"Case B has no steady operating point: {eb}")
    if sa is None or sb is None:
        return
    if ia == ib:
        st.info("The two cases are identical: change a control in Case B (or load a preset).", icon=":material/info:")

    tabs = st.tabs([":material/table: Side-by-side table", ":material/bar_chart: Stations",
                    ":material/bolt: Energy transfer", ":material/percent: Efficiency",
                    ":material/thermostat: T–s overlay", ":material/landscape: Over altitude"])
    with tabs[0]:
        rows = []
        for k in ROW_KEYS:
            a, b = _value(sa, k), _value(sb, k)
            d = b - a if np.isfinite(a) and np.isfinite(b) else float("nan")
            if np.isfinite(d) and abs(d) <= 1e-9 * max(abs(a), abs(b), 1e-30):
                d = 0.0  # equal to solver precision
            # a percentage change is meaningful only on an absolute scale (not for °F temperatures)
            rel = (100 * d / abs(a) if np.isfinite(d) and abs(a) > 1e-12 and not k.endswith("_F")
                   else float("nan"))
            rows.append({"Quantity": QUANTITIES[k][0], "Case A": a, "Case B": b, "B − A": d, "Change [%]": rel})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, height=35 * (len(rows) + 1) + 3,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in
                                    ("Case A", "Case B", "B − A")} |
                     {"Change [%]": st.column_config.NumberColumn(format="%+.2f")})
        st.caption(f"Controller: A = {sa.control.get('status', 'n/a')}, B = {sb.control.get('status', 'n/a')}. "
                   "Change [%] is relative to Case A; it is left blank for °F temperatures, which are not on an "
                   "absolute scale (compare the station table in kelvin instead).")
    with tabs[1]:
        st.plotly_chart(plots.compare_stations(sa, sb), key="cmp_st")
    with tabs[2]:
        st.plotly_chart(plots.compare_energy(sa, sb), key="cmp_en")
    with tabs[3]:
        st.plotly_chart(plots.compare_efficiency(sa, sb), key="cmp_eff")
        st.caption("η_c·η_t·η_m is the overall turbocharger efficiency ṁ_a(h₂ₛ − h₁)/[ṁ_t(h₄ − h₅ₛ)]; it equals the "
                   "product of the three component efficiencies because of the shaft balance η_m Ẇ_t = Ẇ_c.")
    with tabs[4]:
        st.plotly_chart(plots.ts_diagram(sa, other=sb, name="Case A", other_name="Case B",
                                         title="T–s diagram: Case A (bright, circles) and Case B (faded, dashed, "
                                               "diamonds)"), key="cmp_ts")
        st.caption("The dotted isobars are Case A's. Each legend entry hides or shows that process in both cases.")
    with tabs[5]:
        st.markdown("Both cases swept from sea level to 25,000 ft with all other settings unchanged.")
        if st.button("Compute altitude sweeps", icon=":material/play_arrow:", key="cmp_alt_btn") or \
                st.session_state.get("_cmp_alt_key") == (ia, ib):
            st.session_state["_cmp_alt_key"] = (ia, ib)
            z = tuple(np.linspace(0.0, 25_000.0, 26))
            ra = sweep_cached(ia.with_(engine_running=True), "altitude_ft", z)
            rb = sweep_cached(ib.with_(engine_running=True), "altitude_ft", z)
            x = np.array(z)
            cc1, cc2 = st.columns(2)
            cc1.plotly_chart(plots.line_plot(x, [("Case A", ra.series("map_inHg"), ORANGE),
                                                 ("Case B", rb.series("map_inHg"), VIOLET)],
                                             "altitude [ft]", "in. Hg", "Manifold pressure"), key="cmp_alt1")
            cc2.plotly_chart(plots.line_plot(x, [("Case A", ra.series("P_b_hp"), ORANGE),
                                                 ("Case B", rb.series("P_b_hp"), VIOLET)],
                                             "altitude [ft]", "hp", "Brake power"), key="cmp_alt2")
            cc3, cc4 = st.columns(2)
            cc3.plotly_chart(plots.line_plot(x, [("Case A", ra.series("T3_F"), ORANGE),
                                                 ("Case B", rb.series("T3_F"), VIOLET)],
                                             "altitude [ft]", "°F", "Induction air T₃"), key="cmp_alt3")
            cc4.plotly_chart(plots.line_plot(x, [("Case A", ra.series("bsfc"), ORANGE),
                                                 ("Case B", rb.series("bsfc"), VIOLET)],
                                             "altitude [ft]", "lb/(hp·h)", "BSFC"), key="cmp_alt4")
            bad = int(np.count_nonzero(~ra.ok) + np.count_nonzero(~rb.ok))
            if bad:
                st.warning(f"{bad} point(s) had no steady solution and are left blank.")


__all__ = ["render"]
