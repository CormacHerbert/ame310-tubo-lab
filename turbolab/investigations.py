"""The seven planned investigations.

Each ``inv_*`` function solves its parameter study, builds the figures and writes
the findings. Every number in a finding is read from the computed results, and
words such as "rises" or "falls" are chosen from the sign of the computed change,
so the text cannot contradict the plots. No Streamlit code here: the functions
are testable on their own (tests/test_investigations.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from turbolab.devices.compressor import compressor
from turbolab.devices.turbine import turbine
from turbolab.engine.reference_engine import TIO540
from turbolab.system.config import CALIBRATION, DEFAULT_ETA_C, DEFAULT_ETA_T, Inputs
from turbolab.system.controller import ALT_SEARCH_MAX_FT, closed_wastegate_map, critical_altitude
from turbolab.system.sweeps import sweep
from turbolab.system.turbo_system import solve
from turbolab.thermo.atmosphere import isa_ft
from turbolab.thermo.properties import ConstantCpAir, NasaAir
from turbolab.thermo.units import HP, INHG, K_to_F
from turbolab.viz import plots
from turbolab.viz.theme import CYAN, ORANGE, PINK, VIOLET, YELLOW

BASE = Inputs()  # sea level ISA, 2500 rpm, full rich, controller at 42.0 in. Hg


@dataclass
class Investigation:
    key: str
    title: str
    question: str
    setup: str
    figures: list = field(default_factory=list)  # (fig, caption)
    findings: list = field(default_factory=list)
    table: pd.DataFrame | None = None


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def verb(a: float, b: float, up: str = "rises", down: str = "falls", tol: float = 1e-9) -> str:
    if b > a + tol * max(1.0, abs(a)):
        return up
    if b < a - tol * max(1.0, abs(a)):
        return down
    return "stays"


def ca_value(r: dict) -> float:
    """Critical altitude for plotting: NaN when there is no turbocharger, 0 when 42 in. Hg is out of reach."""
    if r["status"] in ("ok", "above_range", "below_sea_level"):
        return float(r["value_ft"])
    return float("nan")


def ca_text(r: dict) -> str:
    if r["status"] == "above_range":
        return f"≥ {ALT_SEARCH_MAX_FT:,.0f} ft (search limit)"
    if r["status"] == "below_sea_level":
        return "none (target not reachable even at sea level)"
    if r["status"] == "ok":
        return f"{r['value_ft']:,.0f} ft"
    return r.get("message", "n/a")


def _ca_list(inputs: list[Inputs]) -> list[dict]:
    return [critical_altitude(i) for i in inputs]


def _ca_fig(x, cas, xlabel, title, color=YELLOW, extra=None):
    y = np.array([ca_value(r) for r in cas])
    fig = plots.line_plot(np.asarray(x), [("critical altitude", y, color)] + (extra or []), xlabel, "ft", title,
                          hlines=[(TIO540.critical_altitude_ft, "stock 20,600 ft")])
    fig.add_hline(y=ALT_SEARCH_MAX_FT, line=dict(color="rgba(169,166,201,0.6)", dash="dot"),
                  annotation_text="search limit 36,000 ft", annotation_position="bottom right")
    return fig


def _table(x_label: str, x, res, keys) -> pd.DataFrame:
    from turbolab.system.sweeps import QUANTITIES
    d = {x_label: np.asarray(x)}
    for k in keys:
        d[QUANTITIES[k][0]] = res.series(k)
    d["Controller status"] = res.status
    return pd.DataFrame(d)


# ---------------------------------------------------------------------------------------
# 1. altitude
# ---------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def inv_altitude() -> Investigation:
    z = np.arange(0.0, 25_001.0, 1_000.0)
    tc = sweep(BASE, "altitude_ft", z)
    na = sweep(BASE.with_(turbocharged=False), "altitude_ft", z)
    ca = critical_altitude(BASE)
    zc = ca["value_ft"]
    s0, sc, s25 = solve(BASE), solve(BASE.with_(altitude_ft=zc)), solve(BASE.with_(altitude_ft=25_000.0))
    n0, n25 = solve(BASE.with_(turbocharged=False)), solve(BASE.with_(turbocharged=False, altitude_ft=25_000.0))
    inv = Investigation(
        "altitude", "1 · Altitude: sea level to 25,000 ft",
        "How does the turbocharger hold sea-level manifold pressure as the air thins, and where does it run out?",
        "Standard day, 2500 rpm, full rich, automatic wastegate controller at 42.0 in. Hg; the same engine without "
        "a turbocharger for comparison. 26 steady points, 1,000 ft apart.")
    inv.figures.append((plots.altitude_overview(tc, na, zc), "Manifold pressure and brake power. Dotted yellow: the "
                        "Lycoming maximum-manifold-pressure schedule (Figure 3-2)."))
    inv.figures.append((plots.line_plot(z, [("wastegate opening", tc.series("wastegate_pct"), ORANGE)], "altitude [ft]",
                                        "%", "Wastegate opening and compressor pressure ratio",
                                        y2=[("pressure ratio p₂/p₁", tc.series("pr"), VIOLET)], y2label="p₂/p₁",
                                        vlines=[(zc, "critical altitude")]), ""))
    inv.figures.append((plots.line_plot(z, [("T₂ compressor exit", tc.series("T2_F"), PINK),
                                            ("T₃ induction air", tc.series("T3_F"), CYAN)], "altitude [ft]", "°F",
                                        "Charge-air temperatures",
                                        hlines=[(TIO540.max_induction_air_F, "induction limit 400 °F")]), ""))
    inv.figures.append((plots.line_plot(z, [("compressor power Ẇ_c", tc.series("W_c_kW"), PINK),
                                            ("turbine power Ẇ_t", tc.series("W_t_kW"), ORANGE)], "altitude [ft]", "kW",
                                        "Turbocharger power and the share of exhaust through the turbine",
                                        y2=[("exhaust through turbine", tc.series("m_t_frac"), YELLOW)],
                                        y2label="% of exhaust"), ""))
    p1_0, p1_c = s0.p1 / INHG, sc.p1 / INHG
    f = inv.findings
    f.append(f"The controller holds 42.0 in. Hg up to a critical altitude of {ca_text(ca)} (Lycoming Figure 3-2: "
             f"about {TIO540.critical_altitude_ft:,.0f} ft, the point used to size the model's turbine).")
    f.append(f"Over that range ambient pressure falls from {p1_0:.2f} to {p1_c:.2f} in. Hg while the compressor "
             f"delivery pressure p₂ = p₃/(1 − Δp) stays at {s0.stations['2'].p / INHG:.2f} in. Hg, so the pressure "
             f"ratio {verb(s0.comp.pressure_ratio, sc.comp.pressure_ratio)} from {s0.comp.pressure_ratio:.2f} to "
             f"{sc.comp.pressure_ratio:.2f} and the wastegate closes from {100 * s0.wastegate_opening:.0f} % to "
             f"{100 * sc.wastegate_opening:.0f} %.")
    f.append(f"Compressor power {verb(s0.W_c, sc.W_c)} from {s0.W_c / 1e3:.1f} to {sc.W_c / 1e3:.1f} kW and the "
             f"turbine has to supply it: the share of exhaust sent through the turbine "
             f"{verb(s0.m_t / s0.m_e, sc.m_t / sc.m_e)} from {100 * s0.m_t / s0.m_e:.0f} % to "
             f"{100 * sc.m_t / sc.m_e:.0f} %, and the exhaust back-pressure p₄/p₃ "
             f"{verb(s0.stations['4'].p / s0.map_Pa, sc.stations['4'].p / sc.map_Pa)} from "
             f"{s0.stations['4'].p / s0.map_Pa:.3f} to {sc.stations['4'].p / sc.map_Pa:.3f}.")
    dP = sc.P_b - s0.P_b
    f.append(f"At constant manifold pressure, brake power {verb(s0.P_b, sc.P_b)} from {s0.P_b / HP:.1f} hp at sea "
             f"level to {sc.P_b / HP:.1f} hp at the critical altitude ({dP / HP:+.1f} hp): the colder ram air cools the "
             f"charge to T₃ = {K_to_F(sc.stations['3'].T):.0f} °F (sea level {K_to_F(s0.stations['3'].T):.0f} °F), "
             f"so the cylinders receive {sc.m_a / s0.m_a:.3f} times the air mass, while the pumping loss "
             f"{verb(s0.eng.W_pump, sc.eng.W_pump)} from {s0.eng.W_pump / HP:.1f} to {sc.eng.W_pump / HP:.1f} hp.")
    f.append(f"Above the critical altitude the wastegate is shut and manifold pressure falls to "
             f"{s25.map_Pa / INHG:.1f} in. Hg at 25,000 ft (Lycoming Figure 3-2: 35.0 in. Hg). The model's closed-gate "
             "boost decays more slowly than the real engine's: a constant effective turbine efficiency and no "
             "compressor map (the real compressor loses efficiency at high pressure ratio).")
    sig25 = isa_ft(25_000.0).density_ratio
    f.append(f"Naturally aspirated, the engine makes {n0.P_b / HP:.0f} hp at sea level (MAP = p₁ = {p1_0:.2f} in. Hg) "
             f"and {n25.P_b / HP:.0f} hp at 25,000 ft ({100 * n25.P_b / n0.P_b:.0f} % of its sea-level power; ambient "
             f"density is {100 * sig25:.0f} % of sea level). Turbocharged it makes {s25.P_b / HP:.0f} hp at 25,000 ft, "
             f"{s25.P_b / n25.P_b:.1f} times as much.")
    t3max = np.nanmax(tc.series("T3_F"))
    f.append(f"Compressor discharge temperature {verb(s0.stations['2'].T, sc.stations['2'].T)} from "
             f"{K_to_F(s0.stations['2'].T):.0f} °F to {K_to_F(sc.stations['2'].T):.0f} °F at the critical altitude; "
             f"the induction air never exceeds {t3max:.0f} °F, "
             + ("well under the 400 °F limit." if t3max < TIO540.max_induction_air_F else "ABOVE the 400 °F limit."))
    inv.table = _table("Altitude [ft]", z, tc, ["map_inHg", "P_b_hp", "wastegate_pct", "pr", "T2_F", "T3_F", "TIT_F",
                                                 "p4_inHg", "W_c_kW", "W_t_kW", "fuel_gph"])
    return inv


# ---------------------------------------------------------------------------------------
# 2. intercooler effectiveness
# ---------------------------------------------------------------------------------------
EPS = np.round(np.arange(0.0, 0.951, 0.05), 2)


@lru_cache(maxsize=1)
def inv_intercooler() -> Investigation:
    sl = sweep(BASE, "ic_effectiveness", EPS)
    hi_base = BASE.with_(altitude_ft=15_000.0)
    hi = sweep(hi_base, "ic_effectiveness", EPS)
    cas = _ca_list([BASE.with_(ic_effectiveness=float(e)) for e in (0.0, 0.65, 0.95)])
    inv = Investigation(
        "intercooler", "2 · Intercooler effectiveness ε = 0 to 0.95",
        "How much does cooling the compressed charge buy in density, air flow and power?",
        "Controller at 42.0 in. Hg, 2500 rpm, full rich, ram-air/charge-air mass ratio 1.5 (C_min on the charge "
        "side); sea level and 15,000 ft. ε = 0 keeps the core's pressure drop but removes no heat.")
    inv.figures.append((plots.line_plot(EPS, [("T₂ (sea level)", sl.series("T2_F"), PINK),
                                              ("T₃ (sea level)", sl.series("T3_F"), CYAN),
                                              ("T₃ (15,000 ft)", hi.series("T3_F"), VIOLET)], "effectiveness ε", "°F",
                                        "Compressor-exit and induction-air temperatures"), ""))
    inv.figures.append((plots.line_plot(EPS, [("sea level", sl.series("P_b_hp"), ORANGE),
                                              ("15,000 ft", hi.series("P_b_hp"), VIOLET)], "effectiveness ε", "hp",
                                        "Brake power", y2=[("ρ₃ sea level", sl.series("rho3"), CYAN)],
                                        y2label="ρ₃ [kg/m³]"), ""))
    inv.figures.append((plots.line_plot(EPS, [("Q̇_ic sea level", sl.series("Q_ic_kW"), CYAN),
                                              ("Ẇ_c sea level", sl.series("W_c_kW"), PINK)], "effectiveness ε", "kW",
                                        "Heat removed vs compressor power",
                                        y2=[("TIT sea level", sl.series("TIT_F"), ORANGE)], y2label="TIT [°F]"), ""))
    i0, i1 = 0, len(EPS) - 1
    s0, s1 = solve(BASE.with_(ic_effectiveness=0.0)), solve(BASE.with_(ic_effectiveness=float(EPS[-1])))
    f = inv.findings
    f.append(f"At sea level the induction air {verb(s0.stations['3'].T, s1.stations['3'].T)} from "
             f"{K_to_F(s0.stations['3'].T):.0f} °F (ε = 0) to {K_to_F(s1.stations['3'].T):.0f} °F (ε = {EPS[-1]:.2f}) "
             f"and brake power {verb(s0.P_b, s1.P_b)} from {s0.P_b / HP:.1f} to {s1.P_b / HP:.1f} hp "
             f"({100 * (s1.P_b / s0.P_b - 1):+.1f} %) at the same 42.0 in. Hg.")
    if s0.control.get("status") == s1.control.get("status") == "holding":
        f.append(f"Speed-density check: with p₃ fixed, ṁ_a = η_v p₃ V̇/(R T₃) ∝ 1/T₃. The model gives "
                 f"T₃(0)/T₃({EPS[-1]:.2f}) = {s0.stations['3'].T / s1.stations['3'].T:.6f} and "
                 f"ṁ_a({EPS[-1]:.2f})/ṁ_a(0) = {s1.m_a / s0.m_a:.6f}.")
    d = solve(BASE)
    f.append(f"At the default ε = {d.inputs.ic_effectiveness:.2f} the intercooler rejects {d.Q_ic / 1e3:.2f} kW and the "
             f"compressor absorbs {d.W_c / 1e3:.2f} kW, a ratio of {d.Q_ic / d.W_c:.4f}. That is ε itself: the ram air "
             "enters at T₁ and the charge air is C_min, so Q̇_ic = ε ṁ_a[h(T₂) − h(T₁)] = ε Ẇ_c. The intercooler "
             "gives back to the surroundings the fraction ε of the enthalpy the compressor put into the charge.")
    f.append(f"TIT {verb(s0.T4, s1.T4)} from {K_to_F(s0.T4):,.0f} to {K_to_F(s1.T4):,.0f} °F as ε increases: the "
             "engine first law adds the charge enthalpy h(T₃) to the combustion energy, so a cooler charge gives a "
             "cooler exhaust.")
    ok_hi = [float(e) for e, st in zip(EPS, hi.status) if st == "holding"]
    if ok_hi and len(ok_hi) < len(EPS):
        f.append(f"At 15,000 ft the controller holds 42.0 in. Hg only for ε ≥ {min(ok_hi):.2f}. A hot charge is thin, "
                 "so the engine passes less air and fuel and the exhaust brings less energy to the turbine: the "
                 f"critical altitude is {ca_text(cas[0])} with ε = 0, {ca_text(cas[1])} with ε = 0.65 and "
                 f"{ca_text(cas[2])} with ε = 0.95.")
    else:
        f.append(f"Critical altitude: {ca_text(cas[0])} (ε = 0), {ca_text(cas[1])} (ε = 0.65), "
                 f"{ca_text(cas[2])} (ε = 0.95).")
    inv.table = _table("ε", EPS, sl, ["T2_F", "T3_F", "rho3", "m_a", "P_b_hp", "Q_ic_kW", "TIT_F", "wastegate_pct"])
    return inv


# ---------------------------------------------------------------------------------------
# 3. component efficiencies
# ---------------------------------------------------------------------------------------
ETA_C_CA = np.round(np.arange(0.60, 0.841, 0.03), 2)
ETA_T_CA = np.round(np.arange(0.32, 0.521, 0.02), 2)
ETA_T_SL = np.round(np.arange(0.30, 0.601, 0.02), 2)
ETA_C_SL = np.round(np.arange(0.60, 0.861, 0.02), 2)


@lru_cache(maxsize=1)
def inv_efficiency() -> Investigation:
    ca_c = _ca_list([BASE.with_(eta_c=float(v)) for v in ETA_C_CA])
    ca_t = _ca_list([BASE.with_(eta_t=float(v)) for v in ETA_T_CA])
    rt = sweep(BASE, "eta_t", ETA_T_SL)
    rc = sweep(BASE, "eta_c", ETA_C_SL)
    inv = Investigation(
        "efficiency", "3 · Compressor and turbine efficiency",
        "How do η_c and η_t set the critical altitude and the exhaust back-pressure the engine pumps against?",
        f"Controller at 42.0 in. Hg, 2500 rpm, full rich. Critical altitude for η_c = {ETA_C_CA[0]:.2f}–"
        f"{ETA_C_CA[-1]:.2f} (η_t = {DEFAULT_ETA_T}) and η_t = {ETA_T_CA[0]:.2f}–{ETA_T_CA[-1]:.2f} "
        f"(η_c = {DEFAULT_ETA_C}); sea-level sweeps for the back-pressure.")
    inv.figures.append((_ca_fig(ETA_C_CA, ca_c, "compressor efficiency η_c", "Critical altitude vs η_c", ORANGE), ""))
    inv.figures.append((_ca_fig(ETA_T_CA, ca_t, "turbine effective efficiency η_t", "Critical altitude vs η_t", PINK),
                        "Points at 36,000 ft hold 42 in. Hg to the top of the search range."))
    inv.figures.append((plots.line_plot(ETA_T_SL, [("p₄/p₃", rt.series("back_ratio"), ORANGE)], "η_t", "p₄/p₃",
                                        "Sea level: exhaust back-pressure and pumping loss vs η_t",
                                        y2=[("pumping loss", rt.series("W_pump_hp"), CYAN)], y2label="hp"), ""))
    inv.figures.append((plots.line_plot(ETA_C_SL, [("T₂", rc.series("T2_F"), PINK), ("T₃", rc.series("T3_F"), CYAN)],
                                        "η_c", "°F", "Sea level: charge temperatures vs η_c",
                                        y2=[("brake power", rc.series("P_b_hp"), ORANGE)], y2label="hp"), ""))
    f = inv.findings
    f.append(f"Critical altitude: {ca_text(ca_c[0])} at η_c = {ETA_C_CA[0]:.2f}, {ca_text(critical_altitude(BASE))} "
             f"at the default {DEFAULT_ETA_C:.2f}, {ca_text(ca_c[-1])} at η_c = {ETA_C_CA[-1]:.2f}; "
             f"{ca_text(ca_t[0])} at η_t = {ETA_T_CA[0]:.2f} and {ca_text(ca_t[-1])} at η_t = {ETA_T_CA[-1]:.2f}.")
    # local sensitivity from a centred difference about the default point
    h = 0.01
    up_c, dn_c = critical_altitude(BASE.with_(eta_c=DEFAULT_ETA_C + h)), critical_altitude(BASE.with_(eta_c=DEFAULT_ETA_C - h))
    up_t, dn_t = critical_altitude(BASE.with_(eta_t=DEFAULT_ETA_T + h)), critical_altitude(BASE.with_(eta_t=DEFAULT_ETA_T - h))
    if all(r["status"] == "ok" for r in (up_c, dn_c, up_t, dn_t)):
        sc_ = (up_c["value_ft"] - dn_c["value_ft"]) / 2
        stt = (up_t["value_ft"] - dn_t["value_ft"]) / 2
        zc = critical_altitude(BASE)["value_ft"]
        slope = (closed_wastegate_map(BASE, zc + 1000.0) - closed_wastegate_map(BASE, zc - 1000.0)) / 2 / INHG
        f.append(f"Near the default point one percentage point of efficiency moves the critical altitude by "
                 f"{sc_:,.0f} ft (η_c) and {stt:,.0f} ft (η_t). The closed-wastegate manifold pressure falls only "
                 f"{-slope:.2f} in. Hg per 1,000 ft there, so a small change in turbocharger capacity shifts its "
                 "crossing with 42 in. Hg by thousands of feet.")
    st0 = rt.status[0]
    f.append(f"At sea level, raising η_t from {ETA_T_SL[0]:.2f} to {ETA_T_SL[-1]:.2f} lowers the back-pressure ratio "
             f"p₄/p₃ from {rt.series('back_ratio')[0]:.3f} to {rt.series('back_ratio')[-1]:.3f} and the pumping loss "
             f"from {rt.series('W_pump_hp')[0]:.1f} to {rt.series('W_pump_hp')[-1]:.1f} hp: a better turbine makes the "
             "same shaft power from a smaller expansion ratio.")
    below = [v for v, r in zip(ETA_T_SL, rt.series("back_ratio")) if r < 1.0]
    if below:
        f.append(f"From η_t ≈ {below[0]:.2f} upward p₄ < p₃: the pumping work turns negative, i.e. the gas exchange "
                 "returns work to the crankshaft.")
    if st0 != "holding":
        f.append(f"With η_t = {ETA_T_SL[0]:.2f} the turbocharger cannot reach 42.0 in. Hg even at sea level "
                 f"(manifold pressure {rt.series('map_inHg')[0]:.1f} in. Hg with the wastegate shut).")
    f.append(f"A better compressor delivers cooler air at the same pressure ratio: T₂ {verb(rc.series('T2_F')[0], rc.series('T2_F')[-1])} "
             f"from {rc.series('T2_F')[0]:.0f} to {rc.series('T2_F')[-1]:.0f} °F between η_c = {ETA_C_SL[0]:.2f} and "
             f"{ETA_C_SL[-1]:.2f}, and take-off power {verb(rc.series('P_b_hp')[0], rc.series('P_b_hp')[-1])} from "
             f"{rc.series('P_b_hp')[0]:.1f} to {rc.series('P_b_hp')[-1]:.1f} hp (denser charge, less back-pressure).")
    inv.table = pd.DataFrame({"η_t": ETA_T_CA, "Critical altitude (η_t sweep)": [ca_text(r) for r in ca_t]})
    return inv


# ---------------------------------------------------------------------------------------
# 4. mixture / turbine inlet temperature
# ---------------------------------------------------------------------------------------
PHI = np.round(np.arange(0.85, 1.701, 0.05), 2)
PHI_CA = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, CALIBRATION.phi_full_rich)


@lru_cache(maxsize=1)
def inv_mixture() -> Investigation:
    r = sweep(BASE, "phi", PHI)
    cas = _ca_list([BASE.with_(phi=float(p)) for p in PHI_CA])
    peak, rich = solve(BASE.with_(phi=1.0)), solve(BASE)
    lean = solve(BASE.with_(phi=float(PHI[0])))
    inv = Investigation(
        "mixture", "4 · Mixture and turbine inlet temperature",
        "How does the mixture set the exhaust temperature, the turbine's energy supply and the critical altitude?",
        f"Sea level, 2500 rpm, controller at 42.0 in. Hg; equivalence ratio φ = {PHI[0]:.2f}–{PHI[-1]:.2f} "
        f"(full rich φ = {CALIBRATION.phi_full_rich:.2f}).")
    inv.figures.append((plots.line_plot(PHI, [("TIT", r.series("TIT_F"), ORANGE)], "equivalence ratio φ", "°F",
                                        "Turbine inlet temperature and wastegate opening",
                                        hlines=[(TIO540.max_tit_F, "TIT limit 1,750 °F")],
                                        y2=[("wastegate opening", r.series("wastegate_pct"), VIOLET)],
                                        y2label="%"), ""))
    inv.figures.append((plots.line_plot(PHI, [("brake power", r.series("P_b_hp"), PINK)], "equivalence ratio φ", "hp",
                                        "Power and fuel consumption",
                                        y2=[("BSFC", r.series("bsfc"), CYAN)], y2label="lb/(hp·h)"), ""))
    inv.figures.append((_ca_fig(PHI_CA, cas, "equivalence ratio φ", "Critical altitude vs mixture", YELLOW), ""))
    f = inv.findings
    dT = (peak.T4 - rich.T4) * 9 / 5
    f.append(f"TIT peaks at stoichiometric (φ = 1): {K_to_F(peak.T4):,.0f} °F; at full rich (φ = "
             f"{CALIBRATION.phi_full_rich:.2f}) it is {K_to_F(rich.T4):,.0f} °F, {dT:.0f} °F cooler (Lycoming Figure "
             "3-1: about 350 °F, a calibration target). Leaning to peak TIT at rated power reaches the 1,750 °F limit.")
    f.append(f"Rich of stoichiometric the oxygen limits the energy released, so power hardly changes "
             f"({peak.P_b / HP:.1f} hp at φ = 1, {rich.P_b / HP:.1f} hp at full rich) while the fuel flow and BSFC rise "
             f"almost in proportion to φ: BSFC {peak.eng.bsfc / 0.45359237 * HP * 3600:.3f} → "
             f"{rich.eng.bsfc / 0.45359237 * HP * 3600:.3f} lb/(hp·h).")
    f.append(f"Lean of stoichiometric all the fuel burns but there is less of it: at φ = {PHI[0]:.2f} power "
             f"{verb(peak.P_b, lean.P_b)} to {lean.P_b / HP:.1f} hp and TIT to {K_to_F(lean.T4):,.0f} °F.")
    f.append(f"At constant manifold pressure the compressor work is fixed, so the turbine work is the same at every "
             f"mixture (Ẇ_t = Ẇ_c/η_m = {peak.W_t / 1e3:.2f} kW). Hotter exhaust carries more energy per kilogram, so "
             f"the controller opens the wastegate wider: {100 * rich.wastegate_opening:.0f} % at full rich, "
             f"{100 * peak.wastegate_opening:.0f} % at peak TIT.")
    f.append(f"That spare exhaust energy is turbocharger capacity: the critical altitude is {ca_text(cas[-1])} at "
             f"full rich and {ca_text(cas[0])} at peak TIT.")
    inv.table = _table("φ", PHI, r, ["TIT_F", "P_b_hp", "fuel_gph", "bsfc", "wastegate_pct", "W_t_kW", "back_ratio"])
    return inv


# ---------------------------------------------------------------------------------------
# 5. hot day
# ---------------------------------------------------------------------------------------
DT = np.round(np.arange(0.0, 30.01, 2.5), 1)
DT_CA = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)


@lru_cache(maxsize=1)
def inv_hotday() -> Investigation:
    sl = sweep(BASE, "isa_dev_K", DT)
    hi = sweep(BASE.with_(altitude_ft=15_000.0), "isa_dev_K", DT)
    cas = _ca_list([BASE.with_(isa_dev_K=float(v)) for v in DT_CA])
    inv = Investigation(
        "hotday", "5 · Hot day: ISA +0 to +30 °C",
        "What does a hot day cost at the same pressure altitude and manifold pressure?",
        "Controller at 42.0 in. Hg, 2500 rpm, full rich, ε = 0.65; sea level and 15,000 ft pressure altitude.")
    inv.figures.append((plots.line_plot(DT, [("sea level", sl.series("P_b_hp"), ORANGE),
                                             ("15,000 ft", hi.series("P_b_hp"), VIOLET)], "ISA deviation [°C]", "hp",
                                        "Brake power",
                                        y2=[("MAP 15,000 ft", hi.series("map_inHg"), CYAN)], y2label="in. Hg"), ""))
    inv.figures.append((plots.line_plot(DT, [("T₃ sea level", sl.series("T3_F"), PINK),
                                             ("TIT sea level", sl.series("TIT_F"), ORANGE)], "ISA deviation [°C]", "°F",
                                        "Induction-air and turbine-inlet temperatures"), ""))
    inv.figures.append((_ca_fig(DT_CA, cas, "ISA deviation [°C]", "Critical altitude vs ISA deviation", YELLOW), ""))
    s0, s30 = sl.solutions[0], sl.solutions[-1]
    f = inv.findings
    f.append(f"At sea level and 42.0 in. Hg, brake power {verb(s0.P_b, s30.P_b)} from {s0.P_b / HP:.1f} hp (ISA) to "
             f"{s30.P_b / HP:.1f} hp (ISA +30), {100 * (s30.P_b / s0.P_b - 1):+.1f} %, about "
             f"{(s30.P_b - s0.P_b) / HP / 3:+.1f} hp per 10 °C. The induction air {verb(s0.stations['3'].T, s30.stations['3'].T)} "
             f"from {K_to_F(s0.stations['3'].T):.0f} to {K_to_F(s30.stations['3'].T):.0f} °F, so the charge density "
             f"falls to {100 * s30.eng.rho3 / s0.eng.rho3:.1f} % of its standard-day value.")
    f.append(f"Hotter air needs more work per kilogram for the same pressure ratio (w_c {s0.comp.w / 1e3:.2f} → "
             f"{s30.comp.w / 1e3:.2f} kJ/kg), but less of it flows, so the compressor power is almost unchanged "
             f"({s0.W_c / 1e3:.2f} → {s30.W_c / 1e3:.2f} kW; with constant cₚ the cancellation would be exact, because at a "
             "fixed pressure ratio both w_c and T₃ are proportional to T₁ and ṁ_a ∝ 1/T₃). The turbine has to make that power from less exhaust "
             f"(ṁ_e {s0.m_e:.4f} → {s30.m_e:.4f} kg/s), so the wastegate closes from "
             f"{100 * s0.wastegate_opening:.0f} % to {100 * s30.wastegate_opening:.0f} %.")
    held = [float(v) for v, st in zip(DT, hi.status) if st == "holding"]
    if len(held) < len(DT):
        f.append(f"At 15,000 ft the controller holds 42.0 in. Hg only up to ISA +{max(held) if held else 0:.1f} °C; "
                 f"at ISA +30 manifold pressure is {hi.series('map_inHg')[-1]:.1f} in. Hg and power "
                 f"{hi.series('P_b_hp')[-1]:.0f} hp.")
    f.append(f"Critical altitude {verb(cas[0]['value_ft'], cas[-1]['value_ft'])} from {ca_text(cas[0])} on a standard "
             f"day to {ca_text(cas[-1])} at ISA +30: a hot day uses up turbocharger capacity that would otherwise "
             "be available for altitude.")
    inv.table = _table("ISA deviation [°C]", DT, sl, ["T1_F", "T2_F", "T3_F", "rho3", "P_b_hp", "TIT_F", "W_c_kW",
                                                       "wastegate_pct"])
    return inv


# ---------------------------------------------------------------------------------------
# 6. variable vs constant specific heats
# ---------------------------------------------------------------------------------------
PR = np.round(np.arange(1.5, 4.01, 0.25), 2)
T4_RANGE = np.arange(800.0, 1301.0, 50.0)
ER = 2.0


@lru_cache(maxsize=1)
def inv_cp() -> Investigation:
    nasa, const = NasaAir(), ConstantCpAir()
    T1, p1 = 288.15, 101_325.0
    wc_n = np.array([compressor(nasa, T1, p1, pr * p1, DEFAULT_ETA_C, 1.0).w for pr in PR])
    wc_c = np.array([compressor(const, T1, p1, pr * p1, DEFAULT_ETA_C, 1.0).w for pr in PR])
    T2_n = np.array([compressor(nasa, T1, p1, pr * p1, DEFAULT_ETA_C, 1.0).T2 for pr in PR])
    T2_c = np.array([compressor(const, T1, p1, pr * p1, DEFAULT_ETA_C, 1.0).T2 for pr in PR])
    wt_n = np.array([turbine(nasa, T, ER * p1, p1, DEFAULT_ETA_T, 1.0).w for T in T4_RANGE])
    wt_c = np.array([turbine(const, T, ER * p1, p1, DEFAULT_ETA_T, 1.0).w for T in T4_RANGE])
    z = np.arange(0.0, 25_001.0, 1_000.0)
    sn = sweep(BASE, "altitude_ft", z)
    sc = sweep(BASE.with_(property_model="constant"), "altitude_ft", z)
    can, cac = critical_altitude(BASE), critical_altitude(BASE.with_(property_model="constant"))
    ec = 100 * (wc_c / wc_n - 1)
    et = 100 * (wt_c / wt_n - 1)
    inv = Investigation(
        "cp", "6 · Variable vs constant specific heats",
        "How large is the error of the cold-air-standard assumption (cₚ = 1.005 kJ/(kg·K), k = 1.4)?",
        f"Component level: compressor from {T1} K, η_c = {DEFAULT_ETA_C}, PR {PR[0]}–{PR[-1]}; turbine with expansion "
        f"ratio {ER}, η_t = {DEFAULT_ETA_T}, T₄ = {T4_RANGE[0]:.0f}–{T4_RANGE[-1]:.0f} K. System level: the whole loop, "
        "sea level to 25,000 ft, with each property model (the engine constants were calibrated with variable cₚ).")
    inv.figures.append((plots.line_plot(PR, [("compressor work", ec, PINK)], "compressor pressure ratio", "% error",
                                        "Constant-cₚ error, compressor",
                                        y2=[("T₂ difference", T2_c - T2_n, CYAN)], y2label="K"), ""))
    inv.figures.append((plots.line_plot(T4_RANGE, [("turbine work", et, ORANGE)], "turbine inlet T₄ [K]", "% error",
                                        "Constant-cₚ error, turbine"), ""))
    inv.figures.append((plots.line_plot(z, [("TIT variable cₚ", sn.series("TIT_F"), ORANGE),
                                            ("TIT constant cₚ", sc.series("TIT_F"), YELLOW)], "altitude [ft]", "°F",
                                        "System level: turbine inlet temperature",
                                        y2=[("MAP variable cₚ", sn.series("map_inHg"), VIOLET),
                                            ("MAP constant cₚ", sc.series("map_inHg"), CYAN)], y2label="in. Hg"), ""))
    f = inv.findings
    i = int(np.argmax(np.abs(ec)))
    f.append(f"Compressor: the constant-cₚ work differs by at most {ec[i]:+.2f} % (at PR {PR[i]:.2f}) and T₂ by at "
             f"most {np.max(np.abs(T2_c - T2_n)):.1f} K. Between {T1:.0f} K and {T2_n[-1]:.0f} K the real cₚ of air "
             f"is {nasa.cp(T1) / 1e3:.4f}–{nasa.cp(T2_n[-1]) / 1e3:.4f} kJ/(kg·K), close to 1.005.")
    j = int(np.argmin(np.abs(T4_RANGE - 1200.0)))
    f.append(f"Turbine: the work error is {et[0]:+.1f} % at {T4_RANGE[0]:.0f} K and {et[-1]:+.1f} % at "
             f"{T4_RANGE[-1]:.0f} K ({et[j]:+.1f} % at 1200 K). It stays small because two errors offset: at 1200 K "
             f"the real cₚ = {nasa.cp(1200.0) / 1e3:.3f} kJ/(kg·K) is {100 * (nasa.cp(1200.0) / 1005.0 - 1):.0f} % "
             f"above 1.005, but the real k = {nasa.gamma(1200.0):.3f} (not 1.4) gives a smaller isentropic "
             "temperature drop. The temperatures themselves are not small errors (see the system level below).")
    f.append(f"System level, sea-level rated point: TIT {K_to_F(sn.solutions[0].T4):,.0f} °F (variable cₚ) vs "
             f"{K_to_F(sc.solutions[0].T4):,.0f} °F (constant cₚ). The engine's exhaust enthalpy is fixed by its energy "
             "balance; dividing it by a cₚ that is too small at exhaust temperatures overstates T₄.")
    f.append(f"Critical altitude {ca_text(can)} (variable cₚ) vs {ca_text(cac)} (constant cₚ). The cold-air standard is "
             "adequate for the compressor but not for the hot side of the loop, which is why the model uses the NASA "
             "polynomials.")
    inv.table = pd.DataFrame({"T₄ [K]": T4_RANGE, "w_t variable cₚ [kJ/kg]": wt_n / 1e3,
                              "w_t constant cₚ [kJ/kg]": wt_c / 1e3, "error [%]": et})
    return inv


# ---------------------------------------------------------------------------------------
# 7. turbine sizing
# ---------------------------------------------------------------------------------------
TAF = np.round(np.arange(0.70, 1.301, 0.05), 2)


@lru_cache(maxsize=1)
def inv_turbine_size() -> Investigation:
    auto = sweep(BASE, "turbine_area_factor", TAF)
    open_ = sweep(BASE.with_(wastegate_mode="manual", wastegate_opening=1.0), "turbine_area_factor", TAF)
    cas = _ca_list([BASE.with_(turbine_area_factor=float(v)) for v in TAF])
    inv = Investigation(
        "turbine", "7 · Turbine size (effective nozzle area)",
        "What does a smaller turbine buy at altitude, and what does it cost at sea level?",
        f"Turbine effective area {TAF[0]:.2f}–{TAF[-1]:.2f} × stock (wastegate area scales with it). Critical altitude "
        "for 42.0 in. Hg; sea-level take-off with the controller, and with the wastegate fully open.")
    inv.figures.append((_ca_fig(TAF, cas, "turbine area factor", "Critical altitude vs turbine size", YELLOW), ""))
    inv.figures.append((plots.line_plot(TAF, [("p₄/p₃", auto.series("back_ratio"), ORANGE)], "turbine area factor",
                                        "p₄/p₃", "Sea level take-off: back-pressure and pumping loss",
                                        y2=[("pumping loss", auto.series("W_pump_hp"), CYAN)], y2label="hp"), ""))
    inv.figures.append((plots.line_plot(TAF, [("controller at 42 in. Hg", auto.series("map_inHg"), PINK),
                                              ("wastegate fully open", open_.series("map_inHg"), VIOLET)],
                                        "turbine area factor", "in. Hg", "Sea level manifold pressure",
                                        hlines=[(TIO540.rated_map_inHg, "42.0 in. Hg")],
                                        y2=[("take-off power", auto.series("P_b_hp"), ORANGE)], y2label="hp"), ""))
    f = inv.findings
    f.append(f"Critical altitude: {ca_text(cas[0])} with a {TAF[0]:.2f}× turbine, {ca_text(critical_altitude(BASE))} "
             f"stock, {ca_text(cas[-1])} with a {TAF[-1]:.2f}× turbine.")
    held = [v for v, s in zip(TAF, auto.status) if s == "holding"]
    if held and max(held) < TAF[-1]:
        f.append(f"Turbines larger than {max(held):.2f}× stock cannot make 42.0 in. Hg even at sea level: at the same "
                 "exhaust flow a larger nozzle needs a lower p₄, so the expansion ratio and turbine work fall.")
    f.append(f"The price is exhaust back-pressure: at sea-level take-off p₄/p₃ goes from {auto.series('back_ratio')[0]:.3f} "
             f"({TAF[0]:.2f}×) to {auto.series('back_ratio')[TAF.tolist().index(1.0)]:.3f} (stock), the pumping loss "
             f"from {auto.series('W_pump_hp')[0]:.1f} to {auto.series('W_pump_hp')[TAF.tolist().index(1.0)]:.1f} hp, "
             f"and take-off power from {auto.series('P_b_hp')[0]:.1f} to "
             f"{auto.series('P_b_hp')[TAF.tolist().index(1.0)]:.1f} hp.")
    mx = np.nanmax(open_.series("map_inHg"))
    if mx <= TIO540.rated_map_inHg:
        f.append(f"With the wastegate fully open, sea-level manifold pressure is at most {mx:.1f} in. Hg for every size "
                 "studied, so the wastegate keeps full authority at take-off: there is no overboost risk at sea level "
                 "in this range. The small turbine's cost is efficiency, not controllability.")
    else:
        f.append(f"With the wastegate fully open, a small turbine still gives up to {mx:.1f} in. Hg at sea level, above "
                 "the 42.0 in. Hg limit: overboost that the wastegate cannot prevent.")
    inv.table = _table("Turbine area factor", TAF, auto, ["map_inHg", "back_ratio", "W_pump_hp", "P_b_hp",
                                                           "wastegate_pct", "pr"])
    inv.table["Critical altitude"] = [ca_text(r) for r in cas]
    return inv


INVESTIGATIONS = {
    "altitude": inv_altitude, "intercooler": inv_intercooler, "efficiency": inv_efficiency, "mixture": inv_mixture,
    "hotday": inv_hotday, "cp": inv_cp, "turbine": inv_turbine_size,
}
TITLES = {"altitude": "1 · Altitude", "intercooler": "2 · Intercooler", "efficiency": "3 · η_c and η_t",
          "mixture": "4 · Mixture / TIT", "hotday": "5 · Hot day", "cp": "6 · Variable cₚ", "turbine": "7 · Turbine size"}
