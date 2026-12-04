"""Interactive engine diagram: payload builder, info cards and the Streamlit component.

The diagram itself (``engine_diagram/index.html``) only draws. Every number and
equation it shows is produced here from a solved operating point, so the model
remains the single source of truth.
"""

from __future__ import annotations

import math
from pathlib import Path

from turbolab.engine.reference_engine import TIO540
from turbolab.thermo.units import HP, INHG, K_to_F, bsfc_si_to_lb_hp_h, kgps_to_gph

_COMPONENT = None
_DIR = Path(__file__).parent / "engine_diagram"


def _component():
    global _COMPONENT
    if _COMPONENT is None:
        import streamlit.components.v1 as components
        _COMPONENT = components.declare_component("turbolab_engine_diagram", path=str(_DIR))
    return _COMPONENT


def engine_diagram(sol, key: str, selected: str | None = None, alarms: dict | None = None, mask: bool = False):
    """Render the animated diagram; returns the id of the element the user clicked (or None).

    ``mask=True`` (Troubleshooter mission) hides the component efficiencies, the isentropic
    exit temperatures, the controller status and the leak path, so that a hidden fault has to
    be diagnosed from measured temperatures and pressures."""
    payload = diagram_payload(sol, selected, alarms, mask)
    value = _component()(data=payload, key=key, default=None)
    if isinstance(value, dict):
        return value.get("selected")
    return selected


# ---------------------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------------------
def sub(x: str) -> str:
    return f"<sub>{x}</sub>"


def fT(T: float) -> str:
    return f"{T:,.1f} K · {K_to_F(T):,.0f} °F"


def fp(p: float) -> str:
    return f"{p / 1e3:,.1f} kPa · {p / INHG:,.2f} in. Hg"


def fkW(W: float) -> str:
    return f"{W / 1e3:,.2f} kW · {W / HP:,.1f} hp"


def _flow(m: float, rho: float, prof) -> dict:
    return {"m": float(max(m, 0.0)), "rho": float(max(rho, 1e-3)), "prof": [[float(f), float(T)] for f, T in prof]}


# ---------------------------------------------------------------------------------------
# payload
# ---------------------------------------------------------------------------------------
def diagram_payload(sol, selected: str | None = None, alarms: dict | None = None, mask: bool = False) -> dict:
    st = sol.stations
    R = sol.gas.R
    rho = {k: s.p / (R * s.T) for k, s in st.items()}
    T = {k: s.T for k, s in st.items()}
    run, tc = sol.running, sol.turbocharged and sol.running
    m_a, m_e = sol.m_a, sol.m_e
    flows: dict[str, dict] = {}

    def const(k):
        return [[0, T[k]], [1, T[k]]]

    if run:
        # induction side
        flows["inlet"] = _flow(m_a, rho["1"], const("1"))
        flows["comp"] = _flow(m_a, 0.5 * (rho["1"] + rho["2"]), [[0, T["1"]], [1, T["2"]]])
        flows["c2"] = _flow(m_a, rho["2"], const("2"))
        flows["ic"] = _flow(m_a, 0.5 * (rho["2"] + rho["3"]), [[0, T["2"]], [0.285, T["2"]], [0.95, T["3"]], [1, T["3"]]])
        for seg, frac in [("plen_a", 6), ("plen_b", 5), ("plen_c", 4), ("plen_d", 3), ("cross", 3), ("bplen_a", 3),
                          ("bplen_b", 2), ("bplen_c", 1)]:
            flows[seg] = _flow(m_a * frac / 6, rho["3"], const("3"))
        for n in range(1, 7):
            flows[f"run{n}"] = _flow(m_a / 6, rho["3"], const("3"))
            flows[f"stub{n}"] = _flow(m_e / 6, rho["4"], const("4"))
        for seg, frac in [("coll_t1", 1), ("coll_t2", 2), ("coll_t3", 3), ("coll_b1", 1), ("coll_b2", 2), ("coll_b3", 3)]:
            flows[seg] = _flow(m_e * frac / 6, rho["4"], const("4"))
        flows["j4"] = _flow(m_e - sol.m_leak, rho["4"], const("4"))
        flows["tail"] = _flow(m_e, rho["7"], const("7"))
        if tc:
            flows["turb"] = _flow(sol.m_t, 0.5 * (rho["4"] + rho["5"]), [[0, T["4"]], [0.42, T["4"]], [1, T["5"]]])
            flows["t_out"] = _flow(sol.m_t, rho["5"], const("5"))
            flows["wg"] = _flow(sol.m_wg, 0.5 * (rho["4"] + rho["6"]), const("6"))
            flows["leak"] = _flow(0.0 if mask else sol.m_leak, rho["4"], const("4"))
            for i in range(5):
                flows[f"ram{i}"] = _flow(sol.m_cold / 5 if sol.inputs.intercooler_on else 0.0, rho["c_in"],
                                         [[0, T["c_in"]], [0.227, T["c_in"]], [0.655, T["c_out"]], [1, T["c_out"]]])
        else:  # naturally aspirated: no turbine work, all exhaust straight to the tailpipe
            flows["wg"] = _flow(m_e, rho["4"], const("4"))
    hud, status, color = _hud(sol)
    return {
        "running": bool(run),
        "turbocharged": bool(sol.turbocharged),
        "intercooler_on": bool(sol.inputs.intercooler_on and sol.turbocharged),
        "rpm": float(sol.inputs.rpm if run else 0.0),
        "shaft_kW": float(sol.W_c / 1e3),
        "wastegate": float(sol.wastegate_opening if sol.turbocharged else 1.0),
        "stations": {k: {"T": float(s.T), "p": float(s.p)} for k, s in st.items()},
        "flows": flows,
        "hud": hud,
        "status_text": status,
        "status_color": color,
        "alarms": alarms if alarms is not None else {"tit": bool(run and K_to_F(sol.T4) > TIO540.max_tit_F)},
        "info": info_cards(sol, mask),
        "selected": selected,
    }


def _hud(sol) -> tuple[str, str, str]:
    inp = sol.inputs
    a = sol.amb
    hud = (f"ALT {inp.altitude_ft:,.0f} ft · ISA {inp.isa_dev_K:+.0f} °C · OAT {a.T - 273.15:.0f} °C · "
           f"p₁ {a.p / INHG:.2f} in. Hg")
    if not sol.running:
        return hud, "ENGINE STOPPED", "#A9A6C9"
    hud += f" · {inp.rpm:,.0f} rpm · MAP {sol.map_Pa / INHG:.1f} in. Hg · {sol.P_b / HP:,.0f} hp"
    if not sol.turbocharged:
        return hud, "NATURALLY ASPIRATED (NO TURBOCHARGER)", "#A9A6C9"
    status = sol.control.get("status")
    tgt = sol.control.get("target_Pa")
    if status == "holding":
        return hud, f"WASTEGATE CONTROLLER HOLDING {tgt / INHG:.1f} IN. HG", "#3DDC97"
    if status == "unreachable":
        return hud, "ABOVE CRITICAL ALTITUDE · WASTEGATE FULLY CLOSED", "#FFD23F"
    if status == "overboost":
        return hud, "WASTEGATE FULLY OPEN · CANNOT LOWER MAP TO TARGET", "#FF4D6D"
    if status == "stuck":
        return hud, f"MAP {sol.map_Pa / INHG:.1f} IN. HG · CONTROLLER TARGET {tgt / INHG:.1f}", "#FF8C1A"
    return hud, "MANUAL WASTEGATE", "#FF8C1A"


# ---------------------------------------------------------------------------------------
# info cards (HTML with <sub>/<sup>, rendered inside the diagram)
# ---------------------------------------------------------------------------------------
STATION_TEXT = {
    "1": "Ambient air entering the induction inlet: the compressor inlet state.",
    "2": "Compressor discharge: pressure raised, temperature raised by the work input.",
    "3": "Intake manifold (MAP): the charge the cylinders actually breathe.",
    "4": "Exhaust manifold = turbine inlet (TIT). All six cylinders exhaust here.",
    "5": "Turbine exit: the gas has given up enthalpy as shaft work.",
    "6": "Wastegate exit: exhaust that bypassed the turbine, throttled to ambient.",
    "7": "Tailpipe: turbine and wastegate streams mixed and dumped overboard.",
    "c_in": "Ram air entering the intercooler core at ambient temperature.",
    "c_out": "Ram air leaving the intercooler, carrying the heat Q̇<sub>ic</sub> away.",
}


def info_cards(sol, mask: bool = False) -> dict:
    st = sol.stations
    g = sol.gas
    R = g.R
    h1 = st["1"].h
    cards: dict[str, dict] = {}
    for k, s in st.items():
        rho = s.p / (R * s.T)
        label = "c (ram air in)" if k == "c_in" else "c′ (ram air out)" if k == "c_out" else k
        rows = [["Temperature T", fT(s.T)], ["Pressure p", fp(s.p)], ["Density ρ = p/(RT)", f"{rho:.3f} kg/m³"],
                ["Mass flow ṁ", f"{s.mdot:.4f} kg/s"], ["Enthalpy h − h" + sub("1"), f"{(s.h - h1) / 1e3:,.1f} kJ/kg"],
                ["Entropy s", f"{s.s / 1e3:.4f} kJ/(kg·K)"]]
        cards["st" + k] = {"title": f"Station {label}", "subtitle": s.name, "rows": rows,
                           "eq": ["ρ = p / (R T),  R = %.2f J/(kg·K)" % R,
                                  "s = s°(T) − R ln(p / p" + sub("ref") + "),  p" + sub("ref") + " = 1 bar"],
                           "note": STATION_TEXT.get(k, ""), "tip": f"{K_to_F(s.T):,.0f} °F · {s.p / INHG:.1f} in. Hg"}
    a = sol.amb
    inp = sol.inputs
    cards["inlet"] = {
        "title": "Induction air inlet (ambient, station 1)",
        "subtitle": f"ISA troposphere at {inp.altitude_ft:,.0f} ft, ΔT" + sub("ISA") + f" = {inp.isa_dev_K:+.0f} K",
        "rows": [["T" + sub("1"), fT(a.T)], ["p" + sub("1"), fp(a.p)], ["ρ" + sub("1"), f"{a.rho:.4f} kg/m³"],
                 ["Density ratio σ = ρ/ρ" + sub("SL"), f"{a.density_ratio:.3f}"]],
        "eq": ["T = T" + sub("SL") + " − L z + ΔT" + sub("ISA") + ",  L = 0.0065 K/m",
               "p = p" + sub("SL") + " [(T" + sub("SL") + " − L z)/T" + sub("SL") + "]<sup>g₀/(R L)</sup>,  g₀/(RL) = 5.2559"],
        "note": "Thin air at altitude is why the engine needs a turbocharger: it restores sea-level manifold pressure.",
        "tip": f"{a.p / INHG:.2f} in. Hg · {a.T - 273.15:.0f} °C",
    }
    if not sol.running:
        for k in ("compressor", "intercooler", "turbine", "shaft", "wastegate", "mixer", "engine", "propeller",
                  "intake", "exhaust"):
            cards[k] = {"title": k.capitalize(), "subtitle": "Engine stopped",
                        "note": "No flow: every station is at ambient conditions.", "rows": [], "eq": []}
        return cards

    eng = sol.eng
    p3, T3 = st["3"].p, st["3"].T
    cards["engine"] = {
        "title": "Engine (boundary model)",
        "subtitle": f"Lycoming TIO-540-AE2A class flat-six, {TIO540.displacement_in3} in³, four-stroke",
        "rows": [["Speed N", f"{eng.rpm:,.0f} rpm"], ["Swept volume flow V̇ = V" + sub("d") + "N/120", f"{eng.V_dot:.4f} m³/s"],
                 ["Charge density ρ" + sub("3"), f"{eng.rho3:.3f} kg/m³"],
                 ["Air flow ṁ" + sub("a"), f"{eng.m_a:.4f} kg/s"],
                 ["Equivalence ratio φ (A/F)", f"{eng.phi:.2f} ({1 / eng.FAR:.1f}:1)"],
                 ["Fuel flow ṁ" + sub("f"), f"{eng.m_f * 3600:.1f} kg/h · {kgps_to_gph(eng.m_f):.1f} gal/h"],
                 ["Brake power P" + sub("b"), fkW(eng.P_b)],
                 ["BSFC", f"{bsfc_si_to_lb_hp_h(eng.bsfc):.3f} lb/(hp·h)" if eng.P_b > 0 else "—"],
                 ["Brake thermal efficiency", f"{100 * eng.eta_brake_thermal:.1f} %"],
                 ["Pumping work (p" + sub("4") + " − p" + sub("3") + ")V̇", fkW(eng.W_pump)],
                 ["Heat to cooling air and oil", fkW(eng.Q_loss)],
                 ["Exhaust T" + sub("4") + " (TIT)", fT(eng.T4)]],
        "eq": ["ṁ" + sub("a") + " = η" + sub("v") + " ρ" + sub("3") + " V" + sub("d") + " N / 120",
               "P" + sub("b") + " = η" + sub("b") + " Q̇" + sub("rel") + " − (p" + sub("4") + " − p" + sub("3") + ") V̇",
               "ṁ" + sub("e") + "[h(T" + sub("4") + ") − h" + sub("0") + "] = ṁ" + sub("a") + "[h(T" + sub("3")
               + ") − h" + sub("0") + "] + x(φ) Q̇" + sub("rel")],
        "note": "Speed-density air flow: at fixed rpm the engine swallows a fixed volume, so the mass of air (and "
                "power) follows the manifold density ρ₃ = p₃/(R T₃).",
        "tip": f"{eng.P_b / HP:,.0f} hp",
    }
    omega = 2 * math.pi * eng.rpm / 60
    torque = eng.P_b / omega if omega > 0 else 0.0
    cards["propeller"] = {
        "title": "Propeller (direct drive)",
        "subtitle": "Turns at crankshaft speed",
        "rows": [["Speed", f"{eng.rpm:,.0f} rpm"], ["Shaft power", fkW(eng.P_b)],
                 ["Torque τ = P/ω", f"{torque:,.0f} N·m · {torque / 1.3558179:,.0f} lb·ft"]],
        "eq": ["τ = P" + sub("b") + " / ω,  ω = 2πN/60"],
        "note": "All the engine's net work leaves through the propeller shaft.",
        "tip": f"{eng.P_b / HP:,.0f} hp",
    }
    cards["intake"] = {
        "title": "Intake manifold (station 3)",
        "subtitle": "Plenum and runners feeding both cylinder banks",
        "rows": [["Manifold pressure (MAP)", fp(p3)], ["T" + sub("3"), fT(T3)],
                 ["ρ" + sub("3"), f"{eng.rho3:.3f} kg/m³"],
                 ["ρ" + sub("3") + "/ρ" + sub("1"), f"{eng.rho3 / (sol.p1 / (R * sol.T1)):.2f}"],
                 ["Air per cylinder", f"{eng.m_a / 6:.4f} kg/s"]],
        "eq": ["ṁ" + sub("a") + " = η" + sub("v") + " (p" + sub("3") + "/R T" + sub("3") + ") V" + sub("d")
               + " N/120"],
        "note": f"Lycoming limits: MAP ≤ {TIO540.rated_map_inHg} in. Hg, fuel-injector inlet air ≤ "
                f"{TIO540.max_induction_air_F:.0f} °F.",
        "tip": f"MAP {p3 / INHG:.1f} in. Hg",
    }
    p4, T4 = st["4"].p, st["4"].T
    cards["exhaust"] = {
        "title": "Exhaust manifold (station 4)",
        "subtitle": "Collectors from both banks to the turbine and wastegate",
        "rows": [["p" + sub("4"), fp(p4)], ["T" + sub("4") + " (TIT)", fT(T4)], ["ṁ" + sub("e"), f"{eng.m_e:.4f} kg/s"],
                 ["Back-pressure p" + sub("4") + "/p" + sub("3"), f"{p4 / p3:.3f}"]],
        "eq": ["ṁ" + sub("e") + " = ṁ" + sub("a") + " + ṁ" + sub("f") + " = ṁ" + sub("t") + " + ṁ" + sub("wg")],
        "note": f"Lycoming limit: TIT ≤ {TIO540.max_tit_F:,.0f} °F.",
        "tip": f"TIT {K_to_F(T4):,.0f} °F",
    }
    if sol.turbocharged:
        c, ic, t, w, mx = sol.comp, sol.ic, sol.turb, sol.wg, sol.mix
        eff = sol.effective
        cards["compressor"] = {
            "title": "Compressor (1 → 2)",
            "subtitle": "Centrifugal, adiabatic, steady flow",
            "rows": [["Pressure ratio p" + sub("2") + "/p" + sub("1"), f"{c.pressure_ratio:.3f}"],
                     ["Isentropic efficiency η" + sub("c"), f"{eff['eta_c']:.3f}"],
                     ["T" + sub("1") + " → T" + sub("2"), f"{c.T1:.1f} → {c.T2:.1f} K"],
                     ["Isentropic exit T" + sub("2s"), f"{c.T2s:.1f} K"],
                     ["Air flow ṁ" + sub("a"), f"{sol.m_a:.4f} kg/s"],
                     ["Power absorbed Ẇ" + sub("c"), fkW(c.W)],
                     ["Entropy generation Ṡ" + sub("gen"), f"{c.S_gen:.2f} W/K"]],
            "eq": ["s°(T" + sub("2s") + ") = s°(T" + sub("1") + ") + R ln(p" + sub("2") + "/p" + sub("1") + ")",
                   "h" + sub("2") + " = h" + sub("1") + " + (h" + sub("2s") + " − h" + sub("1") + ")/η" + sub("c"),
                   "Ẇ" + sub("c") + " = ṁ" + sub("a") + "(h" + sub("2") + " − h" + sub("1") + ")",
                   "Ṡ" + sub("gen") + " = ṁ" + sub("a") + "[s°(T" + sub("2") + ") − s°(T" + sub("1") + ") − R ln(p"
                   + sub("2") + "/p" + sub("1") + ")] ≥ 0"],
            "note": f"The {c.T2 - c.T2s:.1f} K by which T₂ exceeds T₂ₛ is the irreversibility of real compression.",
            "tip": f"PR {c.pressure_ratio:.2f} · {c.W / 1e3:.1f} kW",
        }
        cards["intercooler"] = {
            "title": "Intercooler (2 → 3)",
            "subtitle": "Air-to-air heat exchanger, ram-air cooled" + ("" if sol.inputs.intercooler_on else " · BYPASSED"),
            "rows": [["Effectiveness ε", f"{eff['eps']:.3f}"],
                     ["Charge T" + sub("2") + " → T" + sub("3"), f"{ic.T2:.1f} → {ic.T3:.1f} K"],
                     ["Ram air T" + sub("c,in") + " → T" + sub("c,out"), f"{ic.Tc_in:.1f} → {ic.Tc_out:.1f} K"],
                     ["Ram-air flow ṁ" + sub("c"), f"{sol.m_cold:.4f} kg/s"],
                     ["Heat removed Q̇" + sub("ic"), fkW(ic.Q)],
                     ["Pressure drop p" + sub("2") + " − p" + sub("3"), f"{(ic.p2 - ic.p3) / 1e3:.2f} kPa"],
                     ["Entropy generation Ṡ" + sub("gen"), f"{ic.S_gen:.2f} W/K"]],
            "eq": ["Q̇" + sub("ic") + " = ε · min(ṁ" + sub("a") + ", ṁ" + sub("c") + ") [h(T" + sub("2") + ") − h(T"
                   + sub("c,in") + ")]",
                   "h" + sub("3") + " = h" + sub("2") + " − Q̇" + sub("ic") + "/ṁ" + sub("a") + ",  p" + sub("3")
                   + " = p" + sub("2") + "(1 − Δp)",
                   "Ṡ" + sub("gen") + " = ṁ" + sub("a") + "(s" + sub("3") + " − s" + sub("2") + ") + ṁ" + sub("c")
                   + "(s" + sub("c,out") + " − s" + sub("c,in") + ") ≥ 0"],
            "note": "Cooling the compressed charge makes it denser, so the same manifold pressure packs more air "
                    "(and fuel) into each cylinder and keeps the induction air below the detonation limit.",
            "tip": f"Q̇ {ic.Q / 1e3:.1f} kW",
        }
        cards["turbine"] = {
            "title": "Turbine (4 → 5)",
            "subtitle": "Radial inflow, adiabatic, steady flow" + (" · choked nozzle" if sol.turbine_choked else ""),
            "rows": [["Expansion ratio p" + sub("4") + "/p" + sub("5"), f"{t.expansion_ratio:.3f}"],
                     ["Isentropic efficiency η" + sub("t") + " (effective)", f"{eff['eta_t']:.3f}"],
                     ["T" + sub("4") + " → T" + sub("5"), f"{t.T4:.1f} → {t.T5:.1f} K"],
                     ["Isentropic exit T" + sub("5s"), f"{t.T5s:.1f} K"],
                     ["Turbine flow ṁ" + sub("t"), f"{sol.m_t:.4f} kg/s ({100 * sol.m_t / sol.m_e:.0f} %)"],
                     ["Power produced Ẇ" + sub("t"), fkW(t.W)],
                     ["Entropy generation Ṡ" + sub("gen"), f"{t.S_gen:.2f} W/K"]],
            "eq": ["s°(T" + sub("5s") + ") = s°(T" + sub("4") + ") − R ln(p" + sub("4") + "/p" + sub("5") + ")",
                   "h" + sub("5") + " = h" + sub("4") + " − η" + sub("t") + "(h" + sub("4") + " − h" + sub("5s") + ")",
                   "Ẇ" + sub("t") + " = ṁ" + sub("t") + "(h" + sub("4") + " − h" + sub("5") + ")",
                   "ṁ" + sub("t") + " = C" + sub("d") + "A" + sub("t") + " p" + sub("4") + "/√(R T" + sub("4")
                   + ") · Ψ(p" + sub("1") + "/p" + sub("4") + ")"],
            "note": "Exhaust energy that would otherwise be wasted drives the compressor through the shaft.",
            "tip": f"{t.W / 1e3:.1f} kW",
        }
        cards["shaft"] = {
            "title": "Turbocharger shaft and bearings",
            "subtitle": "Couples turbine and compressor",
            "rows": [["Turbine power Ẇ" + sub("t"), fkW(t.W)], ["Compressor power Ẇ" + sub("c"), fkW(c.W)],
                     ["Bearing loss (1 − η" + sub("m") + ")Ẇ" + sub("t"), fkW(sol.bearing_loss)],
                     ["Mechanical efficiency η" + sub("m"), f"{eff['eta_m']:.3f}"],
                     ["Overall η" + sub("c") + "·η" + sub("t") + "·η" + sub("m"), f"{100 * sol.turbo_efficiency:.1f} %"],
                     ["Shaft-balance residual", f"{sol.residuals['shaft']:.1e}"]],
            "eq": ["η" + sub("m") + " Ẇ" + sub("t") + " = Ẇ" + sub("c") + "   (steady state: no rotor acceleration)"],
            "note": "This power balance, together with the exhaust mass balance, is what the solver satisfies to "
                    "find p₂ and p₄.",
            "tip": f"{c.W / 1e3:.1f} kW",
        }
        theta = 90 * sol.wastegate_opening
        cards["wastegate"] = {
            "title": "Wastegate (4 → 6)",
            "subtitle": "Butterfly bypass valve (throttling device)",
            "rows": [["Opening", f"{100 * sol.wastegate_opening:.1f} % (θ = {theta:.1f}°)"],
                     ["Area fraction 1 − cos θ", f"{1 - math.cos(math.radians(theta)):.3f}"],
                     ["Bypass flow ṁ" + sub("wg"), f"{sol.m_wg:.4f} kg/s ({100 * sol.m_wg / sol.m_e:.0f} %)"],
                     ["Pressure drop p" + sub("4") + " → p" + sub("6"), f"{w.p4 / 1e3:.1f} → {w.p6 / 1e3:.1f} kPa"],
                     ["Entropy generation Ṡ" + sub("gen"), f"{w.S_gen:.2f} W/K"],
                     ["Controller", sol.control.get("status", "")]],
            "eq": ["h" + sub("6") + " = h" + sub("4") + "  ⇒  T" + sub("6") + " = T" + sub("4") + " (ideal gas)",
                   "Ṡ" + sub("gen") + " = ṁ" + sub("wg") + " R ln(p" + sub("4") + "/p" + sub("6") + ") ≥ 0",
                   "C" + sub("d") + "A" + sub("wg") + " = C" + sub("d") + "A" + sub("wg,max") + "(1 − cos θ)"],
            "note": "Closing the gate forces more exhaust through the turbine → more turbine power → higher boost.",
            "tip": f"{100 * sol.wastegate_opening:.0f} % open",
        }
        cards["mixer"] = {
            "title": "Tailpipe junction (5 + 6 → 7)",
            "subtitle": "Adiabatic mixing at ambient pressure",
            "rows": [["T" + sub("5") + " (turbine)", fT(mx.T5)], ["T" + sub("6") + " (wastegate)", fT(mx.T6)],
                     ["T" + sub("7") + " (mixed)", fT(mx.T7)], ["ṁ" + sub("e"), f"{mx.m7:.4f} kg/s"],
                     ["Entropy generation Ṡ" + sub("gen"), f"{mx.S_gen:.3f} W/K"]],
            "eq": ["ṁ" + sub("e") + " h" + sub("7") + " = ṁ" + sub("t") + " h" + sub("5") + " + ṁ" + sub("wg") + " h"
                   + sub("6")],
            "note": "Mixing streams at different temperatures is irreversible (Ṡ_gen > 0).",
            "tip": f"{K_to_F(mx.T7):,.0f} °F",
        }
    else:
        for k, title in (("compressor", "Compressor"), ("intercooler", "Intercooler"), ("turbine", "Turbine"),
                         ("shaft", "Turbocharger shaft"), ("wastegate", "Wastegate")):
            cards[k] = {"title": title + " (not installed)", "subtitle": "Naturally aspirated comparison case",
                        "rows": [], "eq": [], "note": "Without a turbocharger p₃ = p₁: manifold pressure falls with "
                                                     "altitude exactly as ambient pressure does."}
        cards["mixer"] = {"title": "Exhaust exit", "subtitle": "Exhaust straight to ambient", "rows":
                          [["T", fT(st["7"].T)]], "eq": [], "note": ""}
    if mask and sol.turbocharged:
        _mask_cards(cards)
    return cards


HIDDEN_ROWS = ("Isentropic efficiency", "Isentropic exit", "Effectiveness", "Mechanical efficiency", "Overall η",
               "Controller")


def _mask_cards(cards: dict) -> None:
    """Remove the rows that would reveal a hidden fault directly (Troubleshooter)."""
    for k in ("compressor", "turbine", "intercooler", "shaft", "wastegate"):
        c = cards.get(k)
        if not c:
            continue
        c["rows"] = [r for r in c["rows"] if not r[0].startswith(HIDDEN_ROWS)]
        c["note"] = ("Troubleshooting: efficiencies and controller status are hidden. Infer them from the measured "
                     "station temperatures and pressures.")
