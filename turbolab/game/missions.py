"""Mission definitions and evaluation.

Each mission maps to one of the game-like challenges of the assignment:
  * Climb to Cruise        - maintain specified operating conditions (manual wastegate)
  * Critical Altitude      - maximise capability under engineering constraints (turbo sizing)
  * Hot Day Departure      - hit a specified output (take-off power at a hot, high airport)
  * Troubleshooter         - identify and correct inefficient operation (hidden fault)
  * Economy Cruise         - maximise overall efficiency (minimum BSFC at a set power)
All scores come from physical quantities; see game/scoring.py.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from turbolab.engine.reference_engine import TIO540
from turbolab.game.scoring import Criterion, MissionResult, combine, limit_gates, linear_score
from turbolab.system.config import CALIBRATION, FAULTS, Inputs
from turbolab.system.controller import critical_altitude
from turbolab.system.limits import PR_GUIDELINE
from turbolab.system.turbo_system import SolverError, opening_for_target_map, solve, solve_fixed
from turbolab.thermo.atmosphere import P_SL, R_ISA, T_SL, isa, isa_ft
from turbolab.thermo.units import FT, HP, INHG, K_to_C, K_to_F, bsfc_si_to_lb_hp_h, kgps_to_gph


@dataclass(frozen=True)
class Mission:
    key: str
    title: str
    challenge: str  # which assignment challenge type it represents
    icon: str
    briefing: str
    objectives: tuple[str, ...]
    controls: tuple[str, ...]


MISSIONS: dict[str, Mission] = {}


def _register(m: Mission) -> Mission:
    MISSIONS[m.key] = m
    return m


# =======================================================================================
# 1. Climb to Cruise - maintain specified operating conditions
# =======================================================================================
CLIMB_TARGET_INHG = 38.0
CLIMB_TOP_FT = 20_000.0
CLIMB_STEP_FT = 1_000.0
CLIMB_BASE = Inputs(wastegate_mode="manual", map_target_inHg=CLIMB_TARGET_INHG)

_register(Mission(
    key="climb", title="Climb to Cruise", challenge="Maintain specified operating conditions",
    icon=":material/flight_takeoff:",
    briefing=("The automatic wastegate controller has failed and you are flying the turbocharger by hand. "
              f"Climb from sea level to {CLIMB_TOP_FT:,.0f} ft at 2500 rpm, full rich, and hold "
              f"{CLIMB_TARGET_INHG:.0f} in. Hg manifold pressure the whole way. The climb is quasi-steady: "
              f"every tick the aircraft gains {CLIMB_STEP_FT:,.0f} ft and the loop settles to a new steady state "
              "with whatever wastegate opening you have set. As the air thins, the compressor needs a higher "
              "pressure ratio, so you must close the wastegate to send more exhaust through the turbine."),
    objectives=(f"Hold {CLIMB_TARGET_INHG:.0f} in. Hg from sea level to {CLIMB_TOP_FT:,.0f} ft "
                "(score: RMS and worst-case manifold-pressure error).",
                "Never exceed 42.0 in. Hg, 1,750 °F TIT or 400 °F induction air."),
    controls=("Wastegate opening (manual)", "Run / pause / reset the climb"),
))


def climb_altitudes() -> np.ndarray:
    return np.arange(0.0, CLIMB_TOP_FT + 0.5, CLIMB_STEP_FT)


def climb_point(altitude_ft: float, opening: float, base: Inputs = CLIMB_BASE) -> dict:
    """Steady state at one altitude of the climb with the pilot's wastegate opening."""
    inp = base.with_(altitude_ft=altitude_ft, wastegate_mode="manual", wastegate_opening=opening)
    try:
        s = solve(inp)
    except SolverError as exc:
        return {"altitude_ft": altitude_ft, "opening": opening, "ok": False, "message": str(exc),
                "map_inHg": float("nan"), "tit_F": float("nan"), "t3_F": float("nan"), "P_hp": float("nan")}
    return {"altitude_ft": altitude_ft, "opening": opening, "ok": True, "message": "",
            "map_inHg": s.map_Pa / INHG, "tit_F": K_to_F(s.T4), "t3_F": K_to_F(s.stations["3"].T),
            "P_hp": s.P_b / HP}


def climb_reference_schedule(base: Inputs = CLIMB_BASE) -> list[tuple[float, float]]:
    """(altitude, opening) that the automatic controller would use to hold the target."""
    out = []
    for z in climb_altitudes():
        w = opening_for_target_map(base.with_(altitude_ft=float(z)), CLIMB_TARGET_INHG * INHG)
        out.append((float(z), float(min(max(w, 0.0), 1.0)) if w is not None else float("nan")))
    return out


def evaluate_climb(records: list[dict]) -> MissionResult:
    alts = [r["altitude_ft"] for r in records]
    finished = bool(records) and max(alts) >= CLIMB_TOP_FT - 1.0
    good = [r for r in records if r["ok"]]
    errs = np.array([r["map_inHg"] - CLIMB_TARGET_INHG for r in good]) if good else np.array([np.inf])
    rms = float(np.sqrt(np.mean(errs ** 2)))
    worst = float(np.max(np.abs(errs)))
    max_map = max((r["map_inHg"] for r in good), default=float("nan"))
    max_tit = max((r["tit_F"] for r in good), default=float("nan"))
    max_t3 = max((r["t3_F"] for r in good), default=float("nan"))
    crit = [
        Criterion("RMS manifold-pressure error", f"{rms:.2f} in. Hg", "0.25 → full marks, 4.0 → zero",
                  linear_score(rms, 0.25, 4.0), weight=0.7,
                  explanation="Root-mean-square deviation from the 38 in. Hg target over every climb point."),
        Criterion("Worst manifold-pressure error", f"{worst:.2f} in. Hg", "0.5 → full marks, 6.0 → zero",
                  linear_score(worst, 0.5, 6.0), weight=0.3,
                  explanation="Largest single deviation (an overboost or a power sag)."),
        Criterion("Climb completed", f"{max(alts, default=0):,.0f} ft", f"{CLIMB_TOP_FT:,.0f} ft", None,
                  passed=finished),
        Criterion("Manifold pressure ≤ 42.0 in. Hg at every point", f"max {max_map:.1f} in. Hg", "≤ 42.0", None,
                  passed=bool(good) and max_map <= TIO540.rated_map_inHg + 0.05),
        Criterion("TIT ≤ 1,750 °F at every point", f"max {max_tit:,.0f} °F", "≤ 1,750 °F", None,
                  passed=bool(good) and max_tit <= TIO540.max_tit_F),
        Criterion("Induction air ≤ 400 °F at every point", f"max {max_t3:.0f} °F", "≤ 400 °F", None,
                  passed=bool(good) and max_t3 <= TIO540.max_induction_air_F),
        Criterion("Steady state found at every point", f"{len(good)}/{len(records)}", "all", None,
                  passed=len(good) == len(records) and bool(records)),
    ]
    fb = []
    if good:
        ref = dict(climb_reference_schedule())
        w0 = ref.get(0.0, float("nan"))
        wt = ref.get(CLIMB_TOP_FT, float("nan"))
        fb.append(f"The automatic controller would have closed the wastegate from {100 * w0:.0f} % at sea level to "
                  f"{100 * wt:.0f} % at {CLIMB_TOP_FT:,.0f} ft: ambient pressure falls from 29.9 to "
                  f"{isa_ft(CLIMB_TOP_FT).p / INHG:.1f} in. Hg, so the compressor pressure ratio needed for "
                  f"{CLIMB_TARGET_INHG:.0f} in. Hg rises and the turbine needs a larger share of the exhaust.")
        over = [r for r in good if r["map_inHg"] > CLIMB_TARGET_INHG + 1.0]
        under = [r for r in good if r["map_inHg"] < CLIMB_TARGET_INHG - 1.0]
        if over:
            fb.append(f"Overboost tendency at {len(over)} point(s): the gate was closed too early "
                      f"(lowest altitude {min(r['altitude_ft'] for r in over):,.0f} ft).")
        if under:
            fb.append(f"Power sag at {len(under)} point(s): the gate was left too far open "
                      f"(first at {min(r['altitude_ft'] for r in under):,.0f} ft).")
    return combine(crit, fb, objective_met=finished and rms <= 1.0)


# =======================================================================================
# 2. Critical Altitude - turbo sizing
# =======================================================================================
CRIT_TARGET_FT = 24_000.0
CRIT_BASE = Inputs()
BACKPRESSURE_WORST = 1.20

_register(Mission(
    key="critical", title="Critical Altitude", challenge="Maximise capability under engineering constraints",
    icon=":material/landscape:",
    briefing=("A high-altitude variant of the airplane needs rated manifold pressure (42 in. Hg, 2500 rpm, full rich) "
              f"up to {CRIT_TARGET_FT:,.0f} ft; the stock turbocharger runs out of capacity at "
              f"{TIO540.critical_altitude_ft:,.0f} ft. Re-size the turbine: a smaller turbine nozzle area raises the "
              "exhaust pressure and the turbine work at a given flow, so the wastegate can stay shut to a higher "
              "altitude - but the higher exhaust back-pressure costs pumping work on every cylinder at every "
              "altitude. Find the smallest penalty that still meets the specification."),
    objectives=(f"Critical altitude at 42.0 in. Hg ≥ {CRIT_TARGET_FT:,.0f} ft.",
                "Keep exhaust back-pressure p4/p3 at the sea-level rated point as low as possible.",
                "Wastegate must still be able to hold 42 in. Hg at sea level; TIT and induction-air limits at "
                "the critical altitude."),
    controls=("Turbine effective nozzle area (relative to stock)",),
))


def evaluate_critical(turbine_area_factor: float) -> tuple[MissionResult, dict]:
    inp = CRIT_BASE.with_(turbine_area_factor=turbine_area_factor)
    ca = critical_altitude(inp)
    z = ca["value_ft"] if ca["value_ft"] is not None else 0.0
    sl = solve(inp)
    base_sl = solve(CRIT_BASE)
    r = sl.stations["4"].p / sl.map_Pa
    r0 = base_sl.stations["4"].p / base_sl.map_Pa
    at_ca = solve(inp.with_(altitude_ft=min(max(z, 0.0), 36_000.0)))
    crit = [
        Criterion("Critical altitude at 42.0 in. Hg", f"{z:,.0f} ft" + (" (model limit)" if ca["status"] == "above_range" else ""),
                  f"≥ {CRIT_TARGET_FT:,.0f} ft", linear_score(z, CRIT_TARGET_FT, TIO540.critical_altitude_ft), weight=0.6,
                  explanation="Highest altitude at which 42 in. Hg is held with the wastegate fully closed."),
        Criterion("Exhaust back-pressure p4/p3, sea-level rated point", f"{r:.3f}",
                  f"{r0:.3f} (stock) → full marks, {BACKPRESSURE_WORST:.2f} → zero",
                  linear_score(r, r0, BACKPRESSURE_WORST), weight=0.4,
                  explanation=f"Pumping work (p4 - p3)·V̇ = {sl.eng.W_pump / HP:.1f} hp at take-off "
                              f"(stock: {base_sl.eng.W_pump / HP:.1f} hp)."),
        Criterion("Sea-level take-off: wastegate holds 42.0 in. Hg", sl.control.get("status", ""), "holding", None,
                  passed=sl.control.get("status") == "holding"),
    ] + limit_gates(at_ca, "at the critical altitude")
    fb = [f"Take-off power {sl.P_b / HP:.1f} hp (stock {base_sl.P_b / HP:.1f} hp); the difference is the "
          "extra pumping work caused by the higher exhaust back-pressure."]
    if at_ca.comp:
        pr = at_ca.comp.pressure_ratio
        fb.append(f"Compressor pressure ratio at the critical altitude: {pr:.2f}"
                  + (f" - above the {PR_GUIDELINE} turbocharger-speed guideline implied by the Lycoming "
                     "manifold-pressure schedule; a real installation would need a larger compressor."
                     if pr > PR_GUIDELINE else "."))
    info = {"critical_altitude_ft": z, "status": ca["status"], "sl": sl, "at_ca": at_ca, "backpressure": r}
    return combine(crit, fb, objective_met=z >= CRIT_TARGET_FT), info


# =======================================================================================
# 3. Hot Day Departure - hit a specified output
# =======================================================================================
HOT_ALT_FT = 7_000.0
HOT_ISA_DEV = 25.0
HOT_POWER_TARGET_HP = 0.95 * TIO540.rated_power_hp
HOT_BASE = Inputs(altitude_ft=HOT_ALT_FT, isa_dev_K=HOT_ISA_DEV)

_register(Mission(
    key="hotday", title="Hot Day Departure", challenge="Hit a specified output",
    icon=":material/thermostat:",
    briefing=(f"Take-off from an airport at {HOT_ALT_FT:,.0f} ft pressure altitude on a day {HOT_ISA_DEV:.0f} °C "
              "hotter than standard. Hot air is thin: the engine breathes a fixed volume, so a less dense charge "
              "means less power, and the turbocharger must work harder for the same manifold pressure. With the "
              "stock intercooler setting the wastegate shuts before 42 in. Hg is reached. "
              f"Reach at least {HOT_POWER_TARGET_HP:.1f} hp (95 % of rated) without breaking a limit. "
              "Mixture must be full rich for take-off."),
    objectives=(f"Brake power ≥ {HOT_POWER_TARGET_HP:.1f} hp.",
                "42.0 in. Hg, 1,750 °F TIT and 400 °F induction-air limits; full-rich mixture; 2500 rpm maximum."),
    controls=("Manifold-pressure target", "Engine speed", "Mixture",
              "Intercooler on/off, effectiveness and ram-air flow"),
))


def density_altitude_ft(amb) -> float:
    """Altitude in the standard atmosphere that has the same density as ``amb``."""
    def f(z):
        a = isa(z)
        return a.rho - amb.rho
    return brentq(f, -500.0, 11_000.0, xtol=1e-6) / FT


def evaluate_hotday(inp: Inputs) -> tuple[MissionResult, object]:
    inp = inp.with_(altitude_ft=HOT_ALT_FT, isa_dev_K=HOT_ISA_DEV, engine_running=True, turbocharged=True)
    s = solve(inp)
    p = s.P_b / HP
    rich = inp.phi >= CALIBRATION.phi_full_rich - 0.005
    crit = [
        Criterion("Take-off brake power", f"{p:.1f} hp", f"≥ {HOT_POWER_TARGET_HP:.1f} hp",
                  linear_score(p, HOT_POWER_TARGET_HP, 280.0), weight=1.0,
                  explanation="Partial credit from 280 hp; full marks at 95 % of rated power."),
        Criterion("Full-rich mixture for take-off", f"φ = {inp.phi:.2f}", f"φ ≥ {CALIBRATION.phi_full_rich:.2f}",
                  None, passed=rich, explanation="Lycoming: all take-offs are made at full rich."),
    ] + limit_gates(s)
    sea = solve(Inputs())
    da = density_altitude_ft(s.amb)
    fb = [f"Density altitude: {da:,.0f} ft (ambient {K_to_C(s.T1):.1f} °C, {s.p1 / INHG:.2f} in. Hg).",
          f"Charge density in the manifold ρ3 = {s.eng.rho3:.3f} kg/m³ vs {sea.eng.rho3:.3f} kg/m³ at the "
          f"sea-level rated point; air mass flow {s.m_a:.3f} vs {sea.m_a:.3f} kg/s.",
          f"Intercooler removed {s.Q_ic / 1e3:.1f} kW, cooling the charge from {K_to_F(s.stations['2'].T):.0f} °F "
          f"to {K_to_F(s.stations['3'].T):.0f} °F."]
    if s.control.get("status") == "unreachable":
        fb.append(f"The wastegate is fully closed and the manifold pressure is {s.map_Pa / INHG:.2f} in. Hg, short of "
                  f"the {inp.map_target_inHg:.1f} in. Hg target: the turbocharger has run out of capacity. The turbine "
                  "is driven by the engine's exhaust, and the engine's mass flow is set by the charge density.")
    return combine(crit, fb, objective_met=p >= HOT_POWER_TARGET_HP), s


# =======================================================================================
# 4. Troubleshooter - identify and correct inefficient operation
# =======================================================================================
TROUBLE_BASE = Inputs(altitude_ft=10_000.0, map_target_inHg=38.0)
TROUBLE_FAULTS = [f for f in FAULTS if f != "none"]
WRONG_GUESS_PENALTY = 0.35

_register(Mission(
    key="trouble", title="Troubleshooter", challenge="Identify and correct inefficient operation",
    icon=":material/build:",
    briefing=("A pilot reports that the airplane 'doesn't climb like it used to'. In cruise-climb at 10,000 ft "
              "(standard day, 2500 rpm, full rich, controller set to 38 in. Hg) one component of the induction "
              "or exhaust system has a hidden fault. Compare the measured station data with the values expected "
              "for a healthy engine, use the first and second laws to work out which device is not doing its "
              "job, and order the repair. Every wrong diagnosis costs an unnecessary maintenance action."),
    objectives=("Identify the faulty component in as few attempts as possible.",
                "Confirm the repair restores the expected performance."),
    controls=("Inspect stations on the diagram", "Choose a diagnosis"),
))

FAULT_SIGNATURES = {
    "compressor_fouled": ("Compressor discharge T2 is hotter than expected at the same pressure ratio: the "
                          "isentropic efficiency (T2s - T1)/(T2 - T1) has dropped, so the compressor absorbs more "
                          "shaft work per kg and the controller has to close the wastegate further."),
    "turbine_degraded": ("T2 is normal but the wastegate is further closed and the exhaust back-pressure p4 is "
                         "higher: the turbine extracts less work per kg (T5 runs hotter for the same expansion "
                         "ratio), so more exhaust has to be forced through it."),
    "intercooler_fouled": ("Induction air T3 is much hotter and the intercooler pressure drop p2 - p3 is larger: "
                           "the core has lost effectiveness. Hot, thin charge air cuts air mass flow and power and "
                           "raises TIT."),
    "wastegate_stuck": ("Manifold pressure does not follow the controller target and the butterfly stays at the "
                        "same opening whatever is commanded: the exhaust bypass valve is seized."),
    "exhaust_leak": ("Station temperatures and pressures match the healthy engine but the wastegate is much "
                     "further closed: exhaust is escaping upstream of the turbine, acting like a second, "
                     "uncontrolled wastegate. The critical altitude drops."),
}


def new_trouble_fault(seed: int | None = None) -> str:
    return random.Random(seed).choice(TROUBLE_FAULTS)


def trouble_readings(fault: str) -> list[dict]:
    """Measured (with the fault) and expected (healthy) readings at the test condition."""
    meas = solve(TROUBLE_BASE.with_(fault=fault))
    exp = solve(TROUBLE_BASE)
    rows = []

    def add(name, unit, fn, fmt="{:.1f}"):
        a, b = fn(meas), fn(exp)
        rows.append({"Reading": name, "Unit": unit, "Measured": fmt.format(a), "Expected (healthy)": fmt.format(b),
                     "Difference": fmt.format(a - b)})
    add("Manifold pressure p3", "in. Hg", lambda s: s.map_Pa / INHG, "{:.2f}")
    add("Compressor discharge pressure p2", "in. Hg", lambda s: s.stations["2"].p / INHG, "{:.2f}")
    add("Exhaust manifold pressure p4", "in. Hg", lambda s: s.stations["4"].p / INHG, "{:.2f}")
    add("Compressor discharge T2", "°F", lambda s: K_to_F(s.stations["2"].T), "{:.0f}")
    add("Induction air T3", "°F", lambda s: K_to_F(s.stations["3"].T), "{:.0f}")
    add("Turbine inlet T4 (TIT)", "°F", lambda s: K_to_F(s.T4), "{:.0f}")
    add("Turbine exit T5", "°F", lambda s: K_to_F(s.stations["5"].T), "{:.0f}")
    add("Tailpipe T7", "°F", lambda s: K_to_F(s.stations["7"].T), "{:.0f}")
    add("Wastegate opening", "%", lambda s: 100 * s.wastegate_opening, "{:.0f}")
    add("Fuel flow", "gal/h", lambda s: kgps_to_gph(s.m_f), "{:.1f}")
    add("Brake power", "hp", lambda s: s.P_b / HP, "{:.0f}")
    return rows


def evaluate_trouble(fault: str, guesses: list[str]) -> MissionResult:
    solved = fault in guesses
    wrong = len([g for g in guesses if g != fault])
    healthy = solve(TROUBLE_BASE)
    faulty = solve(TROUBLE_BASE.with_(fault=fault))
    after = healthy if solved else faulty
    crit = [
        Criterion("Diagnostic accuracy", f"{wrong} unnecessary repair(s)", "0 → full marks",
                  max(0.0, 1.0 - WRONG_GUESS_PENALTY * wrong) if solved else 0.0, weight=0.8,
                  explanation=f"Each wrong diagnosis removes {100 * WRONG_GUESS_PENALTY:.0f} % of this criterion."),
        Criterion("Power restored after repair", f"{after.P_b / HP:.0f} hp", f"{healthy.P_b / HP:.0f} hp (healthy)",
                  min(1.0, after.P_b / healthy.P_b) if solved else 0.0, weight=0.2),
    ]
    fb = [FAULT_SIGNATURES[fault]] if solved else []
    if solved:
        fb.append(f"Before repair: {faulty.P_b / HP:.0f} hp with the wastegate at {100 * faulty.wastegate_opening:.0f} %; "
                  f"after: {healthy.P_b / HP:.0f} hp at {100 * healthy.wastegate_opening:.0f} %.")
    return combine(crit, fb, objective_met=solved)


# =======================================================================================
# 5. Economy Cruise - maximise overall efficiency
# =======================================================================================
ECO_ALT_FT = 12_000.0
ECO_POWER_HP = TIO540.economy_cruise[1]  # 210 hp, Lycoming economy cruise (60 %)
ECO_TOL = 0.02
ECO_BASE = Inputs(altitude_ft=ECO_ALT_FT, rpm=2200.0, map_target_inHg=30.0)
ECO_WORST_EXCESS = 0.15

_register(Mission(
    key="economy", title="Economy Cruise", challenge="Maximise overall efficiency",
    icon=":material/eco:",
    briefing=(f"Cruise at {ECO_ALT_FT:,.0f} ft delivering {ECO_POWER_HP:.0f} hp (60 % power, the Lycoming economy-"
              "cruise point) on the least fuel. Fuel burned per unit of work is the brake-specific fuel "
              "consumption, BSFC = ṁ_fuel / P_b; its inverse is the brake thermal efficiency. Mixture, engine speed "
              "and manifold pressure all change it. The Lycoming leaning procedure does not permit leaning past "
              "peak TIT."),
    objectives=(f"Brake power within ±{100 * ECO_TOL:.0f} % of {ECO_POWER_HP:.0f} hp.",
                "Minimum BSFC (score relative to the best achievable at this power).",
                "Mixture not leaner than peak TIT (φ ≥ 1); 1,750 °F TIT and other limits."),
    controls=("Engine speed", "Manifold-pressure target", "Mixture"),
))


def opening_for_power(inp: Inputs, power_hp: float) -> float | None:
    """Wastegate opening giving the requested brake power (power falls as the gate opens)."""
    def f(w):
        return solve_fixed(inp, w).P_b / HP - power_hp
    try:
        lo, hi = f(0.0), f(1.0)
    except SolverError:
        return None
    if lo < 0.0 or hi > 0.0:
        return None
    return brentq(f, 0.0, 1.0, xtol=1e-10)


def economy_optimum() -> dict:
    """Best BSFC at the mission power over engine speed, with the mixture at peak TIT (phi = 1).

    For phi > 1 the unburned excess fuel raises BSFC in proportion to phi, and leaning past
    peak is not permitted, so phi = 1 is optimal; engine speed changes only the pumping work.
    """
    best = None
    for rpm in np.arange(2200.0, 2500.1, 50.0):
        inp = ECO_BASE.with_(rpm=float(rpm), phi=1.0)
        w = opening_for_power(inp, ECO_POWER_HP)
        if w is None:
            continue
        s = solve_fixed(inp, w)
        b = bsfc_si_to_lb_hp_h(s.eng.bsfc)
        if best is None or b < best["bsfc"]:
            best = {"rpm": float(rpm), "map_inHg": s.map_Pa / INHG, "bsfc": b, "fuel_gph": kgps_to_gph(s.m_f),
                    "tit_F": K_to_F(s.T4), "pump_hp": s.eng.W_pump / HP}
    return best


def evaluate_economy(inp: Inputs, optimum: dict) -> tuple[MissionResult, object]:
    inp = inp.with_(altitude_ft=ECO_ALT_FT, isa_dev_K=0.0, engine_running=True, turbocharged=True)
    s = solve(inp)
    p = s.P_b / HP
    in_band = abs(p - ECO_POWER_HP) <= ECO_TOL * ECO_POWER_HP
    b = bsfc_si_to_lb_hp_h(s.eng.bsfc) if s.P_b > 0 else float("inf")
    excess = b / optimum["bsfc"] - 1.0
    crit = [
        Criterion("Brake-specific fuel consumption", f"{b:.4f} lb/(hp·h)",
                  f"{optimum['bsfc']:.4f} (best achievable) → full marks, +{100 * ECO_WORST_EXCESS:.0f} % → zero",
                  linear_score(excess, 0.0, ECO_WORST_EXCESS) if in_band else 0.0, weight=1.0,
                  explanation=f"Fuel flow {kgps_to_gph(s.m_f):.2f} gal/h; brake thermal efficiency "
                              f"{100 * s.eng.eta_brake_thermal:.1f} %."),
        Criterion(f"Power {ECO_POWER_HP:.0f} hp ± {100 * ECO_TOL:.0f} %", f"{p:.1f} hp",
                  f"{ECO_POWER_HP * (1 - ECO_TOL):.1f}-{ECO_POWER_HP * (1 + ECO_TOL):.1f} hp", None, passed=in_band),
        Criterion("Not leaner than peak TIT", f"φ = {inp.phi:.2f}", "φ ≥ 1.00", None, passed=inp.phi >= 0.995,
                  explanation="Lycoming leaning procedure: best economy is peak TIT or 1,750 °F, whichever is first."),
    ] + limit_gates(s)
    fb = [f"Best achievable: {optimum['bsfc']:.4f} lb/(hp·h) at {optimum['rpm']:.0f} rpm, "
          f"{optimum['map_inHg']:.1f} in. Hg, peak TIT ({optimum['fuel_gph']:.1f} gal/h)."]
    if inp.phi > 1.0:
        fb.append(f"Mixture φ = {inp.phi:.2f}: {100 * (1 - 1 / inp.phi):.0f} % of the fuel leaves unburned; "
                  "leaning toward peak TIT is the largest single saving.")
    fb.append(f"Pumping loss (p4 - p3)·V̇ = {s.eng.W_pump / HP:.2f} hp (best case {optimum['pump_hp']:.2f} hp at "
              f"{optimum['rpm']:.0f} rpm). It is proportional to the swept volume flow V̇ = V_d·N/120, so a lower "
              "engine speed at a higher manifold pressure reduces it; with constant brake efficiency in this "
              "model that is the only effect of engine speed on BSFC (friction is not modeled separately).")
    return combine(crit, fb, objective_met=in_band and excess <= 0.01), s
