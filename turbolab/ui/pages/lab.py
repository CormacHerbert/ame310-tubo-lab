"""Free Play laboratory: every control, the live diagram and all supporting plots."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from turbolab.engine.reference_engine import TIO540
from turbolab.game.scoring import operating_point_review
from turbolab.system.limits import evaluate_alerts
from turbolab.system.sweeps import QUANTITIES
from turbolab.thermo.units import HP, INHG, K_to_F, bsfc_si_to_lb_hp_h, kgps_to_gph
from turbolab.ui import style
from turbolab.ui.controls import operating_controls
from turbolab.ui.inspector import render_inspector
from turbolab.ui.state import critical_altitude_cached, inputs_from, persist, set_control, solve_cached, sweep_cached
from turbolab.validation.checks import all_passed, run_checks, worst_residual
from turbolab.viz import plots
from turbolab.viz.schematic import engine_diagram

NS = "lab"
CLIMB_STEP_FT = 500.0


def kpis(sol) -> dict:
    if not sol.running:
        return {"MAP [in. Hg]": sol.p1 / INHG, "Brake power [hp]": 0.0, "TIT [°F]": K_to_F(sol.T1),
                "Induction air [°F]": K_to_F(sol.T1), "Pressure ratio": 1.0, "Wastegate [%]": float("nan"),
                "Fuel flow [gal/h]": 0.0, "BSFC [lb/hp·h]": float("nan")}
    return {
        "MAP [in. Hg]": sol.map_Pa / INHG,
        "Brake power [hp]": sol.P_b / HP,
        "TIT [°F]": K_to_F(sol.T4),
        "Induction air [°F]": K_to_F(sol.stations["3"].T),
        "Pressure ratio": sol.comp.pressure_ratio if sol.comp else 1.0,
        "Wastegate [%]": 100 * sol.wastegate_opening if sol.turbocharged else float("nan"),
        "Fuel flow [gal/h]": kgps_to_gph(sol.m_f),
        "BSFC [lb/hp·h]": bsfc_si_to_lb_hp_h(sol.eng.bsfc) if sol.P_b > 0 else float("nan"),
    }


FMT = {"MAP [in. Hg]": "{:.2f}", "Brake power [hp]": "{:.0f}", "TIT [°F]": "{:,.0f}", "Induction air [°F]": "{:.0f}",
       "Pressure ratio": "{:.2f}", "Wastegate [%]": "{:.0f}", "Fuel flow [gal/h]": "{:.1f}", "BSFC [lb/hp·h]": "{:.3f}"}
INVERSE = {"TIT [°F]", "Induction air [°F]", "BSFC [lb/hp·h]"}  # a decrease is favourable
NORMAL = {"Brake power [hp]"}  # an increase is favourable; the rest are neutral (grey)


def _climb_panel(vals: dict) -> None:
    cs = st.session_state.setdefault("_lab_climb", {"running": False, "start": None})
    with st.container(border=True):
        c0, c1, c2, c3, c4 = st.columns([2.2, 1.6, 1, 1, 1], vertical_alignment="bottom")
        target = c0.slider("Quasi-steady climb to [ft]", 0, 30_000, 25_000, 500, key="lab_climb_target")
        c1.markdown(f"<span class='tl-muted'>Now {vals['altitude_ft']:,.0f} ft · each tick = new steady state "
                    f"{CLIMB_STEP_FT:,.0f} ft higher</span>", unsafe_allow_html=True)
        if c2.button("Run", icon=":material/play_arrow:", width="stretch", disabled=cs["running"]):
            cs["running"] = True
            if cs["start"] is None:
                cs["start"] = vals["altitude_ft"]
            st.rerun()
        if c3.button("Pause", icon=":material/pause:", width="stretch", disabled=not cs["running"]):
            cs["running"] = False
            st.rerun()
        if c4.button("Reset", icon=":material/replay:", width="stretch"):
            cs["running"] = False
            if cs["start"] is not None:
                st.session_state["_lab_pending_alt"] = cs["start"]
            cs["start"] = None
            st.rerun()
    if cs["running"]:
        @st.fragment(run_every=1.2)
        def _ticker():
            # The fragment body also runs during every full rerun; advance only once per tick interval.
            now = time.time()
            if now - cs.get("last", 0.0) < 1.0:
                return
            cs["last"] = now
            z = persist(NS)["altitude_ft"]
            if z >= target:
                cs["running"] = False
            else:
                st.session_state["_lab_pending_alt"] = min(target, z + CLIMB_STEP_FT)
            st.rerun()
        _ticker()


def render() -> None:
    if "_lab_pending_alt" in st.session_state:
        set_control(NS, "altitude_ft", float(st.session_state.pop("_lab_pending_alt")))
    with st.sidebar:
        st.markdown("### :material/science: Lab controls")
        vals = operating_controls(NS, container=st.sidebar)
    inp = inputs_from(vals)
    sol, err = solve_cached(inp)
    style.inject(*(_heat(sol) if sol else (288.15, 900.0)))
    st.markdown("## Free Play Lab")
    st.caption("Change any control in the sidebar: the steady-state model is re-solved and the diagram, gauges and "
               "plots update. Click components and the numbered stations for values and equations.")
    _climb_panel(vals)
    if err:
        st.error(f"**No steady operating point.** {err}", icon=":material/error:")
        st.info("A turbocharger runaway means the turbine produces more power than the compressor can absorb at any "
                "pressure ratio up to 10: open the wastegate, lower η_t, or enlarge the turbine nozzle area.",
                icon=":material/lightbulb:")
        return

    # alerts
    for a in evaluate_alerts(sol):
        fn = {"danger": st.error, "warning": st.warning}.get(a.level, st.info)
        fn(f"**{a.title}.** {a.message}", icon=":material/warning:" if a.level != "info" else ":material/info:")

    # KPI row with change since the previous operating point
    cur = kpis(sol)
    hist = st.session_state.setdefault("_lab_hist", {"inp": None, "prev": None, "cur": None})
    if hist["inp"] != inp:
        hist["prev"], hist["cur"], hist["inp"] = hist["cur"], cur, inp
    prev = hist["prev"]
    # two rows of four, so every label is readable at laptop widths
    cols = st.columns(4) + st.columns(4)
    for col, (k, v) in zip(cols, cur.items()):
        d = None
        if prev is not None and np.isfinite(v) and np.isfinite(prev.get(k, np.nan)) and abs(v - prev[k]) > 1e-9:
            d = FMT[k].format(v - prev[k])
            if float(d.replace(",", "")) == 0.0:  # change smaller than the displayed precision
                d = None
            elif not d.startswith("-"):
                d = "+" + d
        col.metric(k, FMT[k].format(v) if np.isfinite(v) else "—", d,
                   delta_color="inverse" if k in INVERSE else "normal" if k in NORMAL else "off")
    if prev is not None:
        st.caption("Small figures under the values: change since your previous setting. Green = favourable "
                   "(more power, lower TIT, cooler charge, lower BSFC), red = unfavourable, grey = neither.")

    sel_key = "_lab_selected"
    selected = engine_diagram(sol, key="lab_diagram", selected=st.session_state.get(sel_key))
    st.session_state[sel_key] = selected
    render_inspector(sol, selected)
    st.markdown("")
    tabs = st.tabs([":material/speed: Gauges & stations", ":material/thermostat: T–s diagram",
                    ":material/bolt: Energy flow", ":material/recycling: Second law",
                    ":material/landscape: Altitude performance", ":material/table: State tables",
                    ":material/fact_check: Feedback & checks"])
    with tabs[0]:
        st.plotly_chart(plots.gauges(sol), key="lab_gauges")
        st.plotly_chart(plots.station_bars(sol), key="lab_bars")
    with tabs[1]:
        st.plotly_chart(plots.ts_diagram(sol), key="lab_ts")
        st.caption("Solid cyan/yellow lines: isentropic (reversible) compression and expansion to the same exit pressure. "
                   "Dashed lines join the actual end states (the real path is not a line: only end states are known for "
                   "an irreversible adiabatic process). Dotted grey: isobars; the turbine, wastegate and tailpipe all "
                   "discharge to ambient, so p₅ = p₆ = p₇ = p₁. The engine (3→4) is a boundary model, not a single "
                   "thermodynamic process. Click a legend entry to hide or show that process.")
        st.plotly_chart(plots.ts_turbomachinery(sol), key="lab_ts2")
    with tabs[2]:
        st.plotly_chart(plots.energy_sankey(sol), key="lab_sankey")
        if sol.running:
            g = sol.gas
            h0 = g.h(sol.T1)
            out = (sol.P_b + sol.eng.Q_loss + sol.eng.Q_unburned + sol.Q_ic + sol.bearing_loss
                   + sol.m_e * (g.h(sol.stations["7"].T) - h0))
            st.caption(f"Whole-system first law: fuel energy {sol.eng.Q_fuel / 1e3:,.2f} kW = outputs {out / 1e3:,.2f} kW "
                       f"(relative difference {(sol.eng.Q_fuel - out) / sol.eng.Q_fuel:.1e}).")
            if sol.turbocharged:
                st.plotly_chart(plots.work_heat_bars(sol), key="lab_work")
                st.caption(f"Shaft balance: η_m·Ẇ_t = {(sol.W_t - sol.bearing_loss) / 1e3:.3f} kW and "
                           f"Ẇ_c = {sol.W_c / 1e3:.3f} kW. Brake power ({sol.P_b / 1e3:,.1f} kW) is left off this "
                           "chart so the turbocharger terms stay readable.")
    with tabs[3]:
        if sol.running and sol.turbocharged:
            st.plotly_chart(plots.entropy_bars(sol), key="lab_sgen")
            st.markdown("Every adiabatic device generates entropy (Ṡ_gen ≥ 0). Multiplying by the dead-state "
                        "temperature T₀ = T₁ gives the work potential (exergy) destroyed, the Gouy–Stodola theorem. "
                        "The wastegate is a pure throttle: whatever it bypasses loses its ability to do work.")
        else:
            st.info("Second-law analysis needs the turbocharger running.")
    with tabs[4]:
        _altitude_tab(inp)
    with tabs[5]:
        _tables(sol)
    with tabs[6]:
        _feedback(sol)


def _heat(sol) -> tuple[float, float]:
    if not sol.running:
        return sol.T1, sol.T1 + 60
    return sol.T1, sol.T4


def _altitude_tab(inp) -> None:
    st.markdown("Steady operating points from sea level to 25,000 ft with the current settings, compared with the "
                "same engine without a turbocharger.")
    auto = st.toggle("Update automatically when controls change", value=False, key="lab_alt_auto",
                     help="Each sweep solves 52 operating points (about one second).")
    key = st.session_state.get("_lab_alt_key")
    if auto or st.button("Compute altitude sweep", icon=":material/play_arrow:") or key == inp:
        st.session_state["_lab_alt_key"] = inp
        z = tuple(np.linspace(0.0, 25_000.0, 26))
        base = inp.with_(engine_running=True)
        tc = sweep_cached(base.with_(turbocharged=True), "altitude_ft", z)
        na = sweep_cached(base.with_(turbocharged=False), "altitude_ft", z)
        ca = critical_altitude_cached(base.with_(turbocharged=True)) if base.wastegate_mode == "auto" else None
        ca_ft = ca["value_ft"] if ca and ca["status"] == "ok" else None
        if not tc.ok.all():
            st.warning(f"No steady state at {np.count_nonzero(~tc.ok)} altitude(s): "
                       f"{tc.messages[int(np.argmax(~tc.ok))]}")
        st.plotly_chart(plots.altitude_overview(tc, na, ca_ft), key="lab_alt1")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plots.line_plot(tc.values, [("wastegate opening", tc.series("wastegate_pct"), "#FF8C1A")],
                                            "altitude [ft]", "%", "Wastegate opening",
                                            y2=[("pressure ratio", tc.series("pr"), "#9B5CFF")], y2label="p₂/p₁"),
                            key="lab_alt2")
        with c2:
            st.plotly_chart(plots.line_plot(tc.values, [("T₂ compressor exit", tc.series("T2_F"), "#FF3E9A"),
                                                        ("T₃ induction air", tc.series("T3_F"), "#4CC9F0")],
                                            "altitude [ft]", "°F", "Charge-air temperatures",
                                            hlines=[(TIO540.max_induction_air_F, "induction limit 400 °F")]),
                            key="lab_alt3")
        if ca is not None:
            if ca["status"] == "ok":
                msg = f"{ca['value_ft']:,.0f} ft (wastegate fully closed above it; manifold pressure then falls)"
            else:
                msg = ca["message"]
            st.caption(f"Critical altitude for the {inp.map_target_inHg:.1f} in. Hg target: {msg}.")
        else:
            st.caption("Manual wastegate: the opening is held fixed over the sweep, so there is no critical altitude "
                       "(switch to the automatic controller to find it).")


def _tables(sol) -> None:
    rows = []
    R = sol.gas.R
    for k, s in sol.stations.items():
        rows.append({"Station": k, "Description": s.name, "T [K]": s.T, "T [°F]": K_to_F(s.T), "p [kPa]": s.p / 1e3,
                     "p [in. Hg]": s.p / INHG, "ρ [kg/m³]": s.p / (R * s.T), "ṁ [kg/s]": s.mdot,
                     "h [kJ/kg]": s.h / 1e3, "s [kJ/(kg·K)]": s.s / 1e3})
    st.markdown(f"**Station states** (h and s from the {sol.gas.name} property model; only differences are "
                "physically meaningful, because the reference state is arbitrary)")
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f" if c in ("ṁ [kg/s]", "ρ [kg/m³]",
                                                                                         "s [kJ/(kg·K)]") else "%.2f")
                                for c in rows[0] if c not in ("Station", "Description")})
    if sol.running and sol.turbocharged:
        dev = [
            {"Device": "Compressor", "Inlet → exit": "1 → 2", "ṁ [kg/s]": sol.m_a, "Work [kW]": -sol.W_c / 1e3,
             "Heat [kW]": 0.0, "Ṡ_gen [W/K]": sol.comp.S_gen, "Efficiency": f"η_c = {sol.effective['eta_c']:.3f}"},
            {"Device": "Intercooler (charge side)", "Inlet → exit": "2 → 3", "ṁ [kg/s]": sol.m_a, "Work [kW]": 0.0,
             "Heat [kW]": -sol.Q_ic / 1e3, "Ṡ_gen [W/K]": sol.ic.S_gen, "Efficiency": f"ε = {sol.effective['eps']:.3f}"},
            {"Device": "Turbine", "Inlet → exit": "4 → 5", "ṁ [kg/s]": sol.m_t, "Work [kW]": sol.W_t / 1e3,
             "Heat [kW]": 0.0, "Ṡ_gen [W/K]": sol.turb.S_gen, "Efficiency": f"η_t = {sol.effective['eta_t']:.3f}"},
            {"Device": "Wastegate", "Inlet → exit": "4 → 6", "ṁ [kg/s]": sol.m_wg + sol.m_leak, "Work [kW]": 0.0,
             "Heat [kW]": 0.0, "Ṡ_gen [W/K]": sol.wg.S_gen, "Efficiency": "throttle"},
            {"Device": "Tailpipe mixer", "Inlet → exit": "5 + 6 → 7", "ṁ [kg/s]": sol.m_e, "Work [kW]": 0.0,
             "Heat [kW]": 0.0, "Ṡ_gen [W/K]": sol.mix.S_gen, "Efficiency": "—"},
        ]
        st.markdown("**Devices** (work > 0 produced, heat > 0 added to the device's stream)")
        st.dataframe(pd.DataFrame(dev), hide_index=True,
                     column_config={"ṁ [kg/s]": st.column_config.NumberColumn(format="%.4f"),
                                    "Work [kW]": st.column_config.NumberColumn(format="%.3f"),
                                    "Heat [kW]": st.column_config.NumberColumn(format="%.3f"),
                                    "Ṡ_gen [W/K]": st.column_config.NumberColumn(format="%.3f")})
        st.caption("The intercooler's Ṡ_gen includes both streams (charge air and ram air): the heat transfer is "
                   "internal to the heat exchanger, so only the sum is a device entropy generation.")


def _feedback(sol) -> None:
    st.markdown("**Engineering review of this operating point**")
    icons = {"good": ":material/check_circle:", "note": ":material/info:", "bad": ":material/cancel:"}
    for level, msg in operating_point_review(sol):
        st.markdown(f"{icons[level]} {msg}")
    checks = run_checks(sol)
    if checks:
        ok = all_passed(checks)
        st.markdown(f"**Conservation and second-law checks:** {'all passed' if ok else 'FAILED'} · "
                    f"worst balance residual {worst_residual(checks):.1e} (tolerance 1e-8)")
        st.dataframe(pd.DataFrame([{"Group": c.group, "Check": c.name, "Residual": f"{c.residual:.2e}",
                                    "Criterion": c.criterion, "Pass": "✅" if c.passed else "❌"} for c in checks]),
                     hide_index=True)


__all__ = ["render", "QUANTITIES"]
