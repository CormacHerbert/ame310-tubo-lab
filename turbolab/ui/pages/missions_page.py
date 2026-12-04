"""Mission Mode: five engineering challenges with physics-based scoring."""

from __future__ import annotations

import random
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from turbolab.engine.reference_engine import TIO540
from turbolab.game import missions as M
from turbolab.system.config import CALIBRATION, FAULTS, Inputs
from turbolab.thermo.units import HP, INHG, K_to_F, bsfc_si_to_lb_hp_h, kgps_to_gph
from turbolab.ui import style
from turbolab.ui.state import solve_cached, sweep_cached
from turbolab.viz import plots
from turbolab.viz.schematic import engine_diagram
from turbolab.viz.theme import BAD, CYAN, GOOD, ORANGE, PINK, VIOLET, YELLOW

PHI_FR = CALIBRATION.phi_full_rich  # exact calibrated full-rich mixture (slider shows it as 1.69)


@lru_cache(maxsize=1)
def _economy_optimum():
    return M.economy_optimum()


@lru_cache(maxsize=64)
def _critical_eval(taf: float):
    return M.evaluate_critical(taf)


@lru_cache(maxsize=8)
def _climb_reference():
    return M.climb_reference_schedule()


def _log(key: str, score: float, complete: bool) -> None:
    log = st.session_state.setdefault("_mission_log", {})
    best = log.get(key)
    if best is None or score > best["score"]:
        log[key] = {"score": score, "complete": complete, "time": time.strftime("%H:%M:%S")}


def show_result(res, key: str) -> None:
    _log(key, res.score, res.complete)
    with st.container(border=True):
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        c1.markdown(f"<div class='tl-grade'>{res.score:.0f}/100</div>", unsafe_allow_html=True)
        c1.markdown(f"**{res.grade}** · {'objective met' if res.complete else 'objective not met'}")
        c2.progress(min(1.0, res.score / 100.0))
        rows = [{"Criterion": c.name, "Measured": c.value, "Requirement": c.target,
                 "Sub-score": "pass/fail" if c.sub_score is None else f"{100 * c.sub_score:.0f} %",
                 "Weight": "gate" if c.sub_score is None else f"{c.weight:.0%}",
                 "Result": "✅" if (c.passed if c.sub_score is None else c.sub_score >= 0.999) else
                 ("⚠️" if c.sub_score is not None and c.sub_score > 0 else "❌")} for c in res.criteria]
        c2.dataframe(pd.DataFrame(rows), hide_index=True)
        notes = [c.explanation for c in res.criteria if c.explanation]
        if res.feedback or notes:
            st.markdown("**Engineering debrief**")
            for f in res.feedback:
                st.markdown(f"- {f}")
            with st.expander("How each criterion is measured"):
                for c in res.criteria:
                    if c.explanation:
                        st.markdown(f"- **{c.name}:** {c.explanation}")


def render() -> None:
    style.inject(250.0, 1050.0)
    st.markdown("## Mission Mode")
    st.caption("Each mission is scored from engineering quantities (tracking error, limit margins, fuel consumption, "
               "back-pressure), never from arbitrary points. Hard operating limits are pass/fail gates.")
    keys = list(M.MISSIONS)
    choice = st.segmented_control("Mission", keys, format_func=lambda k: M.MISSIONS[k].title, default="climb",
                                  key="mission_choice", label_visibility="collapsed")
    choice = choice or "climb"
    m = M.MISSIONS[choice]
    with st.container(border=True):
        st.markdown(f"<span class='tl-pill'>{m.challenge}</span>", unsafe_allow_html=True)
        st.markdown(f"### {m.title}")
        st.markdown(m.briefing)
        c1, c2 = st.columns(2)
        c1.markdown("**Objectives**\n" + "\n".join(f"- {o}" for o in m.objectives))
        c2.markdown("**Your controls**\n" + "\n".join(f"- {o}" for o in m.controls))
    {"climb": _climb, "critical": _critical, "hotday": _hotday, "trouble": _trouble, "economy": _economy}[choice]()
    log = st.session_state.get("_mission_log", {})
    if log:
        st.markdown("#### Mission log (best score this session)")
        st.dataframe(pd.DataFrame([{"Mission": M.MISSIONS[k].title, "Best score": f"{v['score']:.0f}",
                                    "Objective met": "yes" if v["complete"] else "no", "At": v["time"]}
                                   for k, v in log.items()]), hide_index=True)


# ---------------------------------------------------------------------------------------
# 1. Climb to Cruise
# ---------------------------------------------------------------------------------------
def _climb() -> None:
    cs = st.session_state.setdefault("_m_climb", {"running": False, "i": 0, "records": [], "last": 0.0})
    alts = M.climb_altitudes()
    done = cs["i"] >= len(alts)
    left, right = st.columns([1, 2])
    with left:
        st.slider("Wastegate opening [%]", 0, 100, 50, 1, key="m_climb_wg",
                  help="0 = closed: all exhaust drives the turbine.")
        w = st.session_state["m_climb_wg"] / 100.0
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Run", icon=":material/play_arrow:", disabled=cs["running"] or done, width="stretch"):
            cs["running"] = True
            st.rerun()
        if b2.button("Pause", icon=":material/pause:", disabled=not cs["running"], width="stretch"):
            cs["running"] = False
            st.rerun()
        if b3.button("Step", icon=":material/skip_next:", disabled=cs["running"] or done, width="stretch"):
            _climb_advance(cs, alts, w)
            st.rerun()
        if b4.button("Reset", icon=":material/replay:", width="stretch"):
            st.session_state["_m_climb"] = {"running": False, "i": 0, "records": [], "last": 0.0}
            st.rerun()
        z_now = alts[min(cs["i"], len(alts) - 1)]
        preview = M.climb_point(float(z_now), w)
        st.metric("Altitude (next point)" if not done else "Altitude", f"{z_now:,.0f} ft")
        st.metric("Manifold pressure at this opening", f"{preview['map_inHg']:.2f} in. Hg",
                  f"{preview['map_inHg'] - M.CLIMB_TARGET_INHG:+.2f} vs target", delta_color="off")
        st.caption(f"Points recorded: {len(cs['records'])}/{len(alts)} · one point every 2 s while running.")
    with right:
        sol, err = solve_cached(M.CLIMB_BASE.with_(altitude_ft=float(z_now), wastegate_opening=w))
        if sol is not None:
            engine_diagram(sol, key="m_climb_diag")
        else:
            st.error(err)
    fig = go.Figure()
    fig.add_hrect(y0=M.CLIMB_TARGET_INHG - 1, y1=M.CLIMB_TARGET_INHG + 1, fillcolor="rgba(61,220,151,0.12)",
                  line_width=0)
    fig.add_hline(y=M.CLIMB_TARGET_INHG, line=dict(color=GOOD, dash="dash"), annotation_text="target 38 in. Hg")
    fig.add_hline(y=42.0, line=dict(color=BAD, dash="dot"), annotation_text="limit 42")
    if cs["records"]:
        r = cs["records"]
        fig.add_trace(go.Scatter(x=[p["altitude_ft"] for p in r], y=[p["map_inHg"] for p in r], mode="lines+markers",
                                 name="your MAP", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=[p["altitude_ft"] for p in r], y=[100 * p["opening"] for p in r], name="your gate [%]",
                                 yaxis="y2", line=dict(color=VIOLET, dash="dot")))
    if done:
        ref = _climb_reference()
        fig.add_trace(go.Scatter(x=[a for a, _ in ref], y=[100 * w_ for _, w_ in ref], name="automatic controller gate [%]",
                                 yaxis="y2", line=dict(color=CYAN, dash="dash")))
    fig.update_layout(template="plotly_dark+turbolab", height=360, xaxis=dict(title="altitude [ft]", range=[-500, 20_500]),
                      yaxis=dict(title="MAP [in. Hg]", range=[20, 50]),
                      yaxis2=dict(title="gate [%]", overlaying="y", side="right", range=[0, 100], dtick=20, showgrid=False),
                      legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, key="m_climb_chart")
    if cs["running"]:
        @st.fragment(run_every=2.0)
        def _tick():
            now = time.time()
            if now - cs["last"] < 1.8:
                return
            cs["last"] = now
            _climb_advance(cs, alts, st.session_state["m_climb_wg"] / 100.0)
            st.rerun()
        _tick()
    if done:
        cs["running"] = False
        show_result(M.evaluate_climb(cs["records"]), "climb")


def _climb_advance(cs, alts, w) -> None:
    if cs["i"] < len(alts):
        cs["records"].append(M.climb_point(float(alts[cs["i"]]), w))
        cs["i"] += 1
    if cs["i"] >= len(alts):
        cs["running"] = False


# ---------------------------------------------------------------------------------------
# 2. Critical Altitude
# ---------------------------------------------------------------------------------------
def _critical() -> None:
    taf = st.slider("Turbine effective nozzle area (× stock)", 0.70, 1.30, 1.00, 0.01, key="m_crit_taf",
                    help="1.00 = the calibrated stock turbine.")
    if st.button("Evaluate this turbine", icon=":material/rule:", type="primary"):
        st.session_state["_m_crit_done"] = round(taf, 2)
    done = st.session_state.get("_m_crit_done")
    if done is None:
        st.info("Set a turbine size and evaluate it. The evaluation finds the critical altitude by Brent's method on "
                "the closed-wastegate manifold pressure.")
        return
    res, info = _critical_eval(done)
    st.markdown(f"Evaluated turbine area factor **{done:.2f}**")
    z = tuple(np.arange(0.0, 30_001.0, 1000.0))
    mine = sweep_cached(Inputs(wastegate_mode="manual", wastegate_opening=0.0, turbine_area_factor=done), "altitude_ft", z)
    stock = sweep_cached(Inputs(wastegate_mode="manual", wastegate_opening=0.0), "altitude_ft", z)
    fig = plots.line_plot(np.array(z), [("closed-gate MAP, your turbine", mine.series("map_inHg"), ORANGE),
                                        ("closed-gate MAP, stock turbine", stock.series("map_inHg"), VIOLET)],
                          "altitude [ft]", "MAP [in. Hg]", "Turbocharger capacity (wastegate fully closed)",
                          vlines=[(M.CRIT_TARGET_FT, "target")], hlines=[(42.0, "rated 42 in. Hg")])
    st.plotly_chart(fig, key="m_crit_plot")
    if not mine.ok.all():
        st.caption(f"No closed-gate steady state at {np.count_nonzero(~mine.ok)} altitude(s) (turbocharger runaway: the "
                   "turbine would over-boost without the wastegate).")
    show_result(res, "critical")


# ---------------------------------------------------------------------------------------
# 3. Hot Day Departure
# ---------------------------------------------------------------------------------------
def _hotday() -> None:
    c1, c2, c3 = st.columns(3)
    mapt = c1.slider("Target MAP [in. Hg]", 30.0, 45.0, 42.0, 0.1, key="m_hot_map")
    rpm = c1.slider("Engine speed [rpm]", 2000, 2500, 2500, 50, key="m_hot_rpm")
    phi = c2.slider("Mixture φ", 0.85, 1.75, PHI_FR, 0.01, key="m_hot_phi")
    ic_on = c2.toggle("Intercooler in service", value=True, key="m_hot_icon")
    eps = c3.slider("Intercooler effectiveness ε", 0.0, 0.95, 0.65, 0.01, key="m_hot_eps", disabled=not ic_on)
    ram = c3.slider("Ram-air / charge-air ratio", 0.2, 3.0, 1.5, 0.05, key="m_hot_ram", disabled=not ic_on)
    inp = M.HOT_BASE.with_(map_target_inHg=mapt, rpm=float(rpm), phi=phi, intercooler_on=ic_on, ic_effectiveness=eps,
                           ram_air_ratio=ram)
    sol, err = solve_cached(inp)
    if err:
        st.error(err)
        return
    k = st.columns(5)
    k[0].metric("Brake power", f"{sol.P_b / HP:.1f} hp", f"{sol.P_b / HP - M.HOT_POWER_TARGET_HP:+.1f} vs target",
                delta_color="normal")
    k[1].metric("MAP", f"{sol.map_Pa / INHG:.2f} in. Hg")
    k[2].metric("Induction air T₃", f"{K_to_F(sol.stations['3'].T):.0f} °F")
    k[3].metric("TIT", f"{K_to_F(sol.T4):,.0f} °F")
    k[4].metric("Density altitude", f"{M.density_altitude_ft(sol.amb):,.0f} ft")
    engine_diagram(sol, key="m_hot_diag")
    if st.button("Release brakes: evaluate take-off", icon=":material/flight_takeoff:", type="primary"):
        st.session_state["_m_hot_eval"] = inp
    if st.session_state.get("_m_hot_eval") is not None:
        res, _ = M.evaluate_hotday(st.session_state["_m_hot_eval"])
        show_result(res, "hotday")


# ---------------------------------------------------------------------------------------
# 4. Troubleshooter
# ---------------------------------------------------------------------------------------
def _trouble() -> None:
    ts = st.session_state.setdefault("_m_trouble", None)
    new = st.button("New aircraft (new hidden fault)", icon=":material/casino:")
    if ts is None or new:
        prev = ts["fault"] if ts else None
        rng = random.Random(time.time_ns())
        options = [f for f in M.TROUBLE_FAULTS if f != prev]
        ts = {"fault": rng.choice(options), "guesses": []}
        st.session_state["_m_trouble"] = ts
    fault = ts["fault"]
    solved = fault in ts["guesses"]
    inp = M.TROUBLE_BASE.with_(fault="none" if solved else fault)
    sol, err = solve_cached(inp)
    left, right = st.columns([1.05, 1.4])
    with left:
        st.markdown("**Station readings** (test condition: 10,000 ft ISA, 2500 rpm, full rich, controller at 38 in. Hg)")
        rows = M.trouble_readings("none" if solved else fault)
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=420)
        st.caption("Tip: compressor isentropic efficiency can be inferred from readings: η_c ≈ (T₂ₛ − T₁)/(T₂ − T₁) with "
                   "T₂ₛ = T₁(p₂/p₁)^((γ−1)/γ). Wastegate opening is visible on the diagram.")
    with right:
        if sol is not None:
            engine_diagram(sol, key="m_trouble_diag", mask=not solved)
    if not solved:
        opts = M.TROUBLE_FAULTS
        guess = st.selectbox("Diagnosis", opts, format_func=lambda f: FAULTS[f], key="m_trouble_guess")
        if st.button("Order this repair", icon=":material/handyman:", type="primary"):
            if guess in ts["guesses"]:
                st.warning("That repair has already been done.")
            else:
                ts["guesses"].append(guess)
                st.rerun()
        wrong = [g for g in ts["guesses"] if g != fault]
        if wrong:
            st.warning("Repairs done without effect: " + "; ".join(FAULTS[g] for g in wrong))
    else:
        st.success(f"Fault found and repaired: **{FAULTS[fault]}**. The readings and diagram now show the healthy engine.")
        show_result(M.evaluate_trouble(fault, ts["guesses"]), "trouble")


# ---------------------------------------------------------------------------------------
# 5. Economy Cruise
# ---------------------------------------------------------------------------------------
def _economy() -> None:
    c1, c2, c3 = st.columns(3)
    rpm = c1.slider("Engine speed [rpm]", 2200, 2500, 2400, 50, key="m_eco_rpm")
    mapt = c2.slider("Target MAP [in. Hg]", 20.0, 42.0, 30.0, 0.1, key="m_eco_map")
    phi = c3.slider("Mixture φ", 0.80, 1.75, PHI_FR, 0.01, key="m_eco_phi")
    inp = M.ECO_BASE.with_(rpm=float(rpm), map_target_inHg=mapt, phi=phi)
    sol, err = solve_cached(inp)
    if err:
        st.error(err)
        return
    k = st.columns(5)
    p = sol.P_b / HP
    k[0].metric("Brake power", f"{p:.1f} hp", f"{p - M.ECO_POWER_HP:+.1f} vs 210", delta_color="off")
    k[1].metric("BSFC", f"{bsfc_si_to_lb_hp_h(sol.eng.bsfc):.4f}" if sol.P_b > 0 else "—")
    k[2].metric("Fuel flow", f"{kgps_to_gph(sol.m_f):.2f} gal/h")
    k[3].metric("TIT", f"{K_to_F(sol.T4):,.0f} °F")
    k[4].metric("Brake thermal efficiency", f"{100 * sol.eng.eta_brake_thermal:.1f} %")
    engine_diagram(sol, key="m_eco_diag")
    if st.button("Lock in cruise setting: evaluate", icon=":material/eco:", type="primary"):
        st.session_state["_m_eco_eval"] = inp
    if st.session_state.get("_m_eco_eval") is not None:
        with st.spinner("Finding the best achievable BSFC for comparison..."):
            opt = _economy_optimum()
        res, _ = M.evaluate_economy(st.session_state["_m_eco_eval"], opt)
        show_result(res, "economy")


__all__ = ["render", "TIO540", "YELLOW", "PINK"]
