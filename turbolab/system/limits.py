"""Operating limits and warnings.

Manufacturer limits (Lycoming TIO-540-AE2A operator's manual, see reference_engine.py):
  * maximum manifold pressure 42.0 in. Hg (to 20,600 ft; Figure 3-2 reduces it above),
  * maximum turbine inlet temperature 1750 °F,
  * maximum fuel-injector air inlet (induction) temperature 400 °F,
  * full rich for take-off; rich of peak TIT at maximum-power cruise.
Model guideline (not a manufacturer limit):
  * compressor pressure ratio about 3.25 - the ratio implied by Figure 3-2 above the
    critical altitude (42 in. Hg at 20,600 ft and 35 in. Hg at 25,000 ft both need
    p2/p1 of about 3.23-3.25), read as the turbocharger's speed limit.
"""

from __future__ import annotations

from dataclasses import dataclass

from turbolab.engine.reference_engine import TIO540
from turbolab.thermo.units import HP, INHG, K_to_F

PR_GUIDELINE = 3.25
MAP_TOLERANCE_INHG = 0.05


@dataclass(frozen=True)
class Alert:
    level: str  # "danger", "warning", "info"
    code: str
    title: str
    message: str


def lycoming_max_map_inHg(altitude_ft: float) -> float | None:
    """Maximum permitted MAP at 2500 rpm, full rich (Figure 3-2); None above 25,000 ft."""
    if altitude_ft <= TIO540.critical_altitude_ft:
        return TIO540.rated_map_inHg
    if altitude_ft <= 25_000.0:
        frac = (altitude_ft - TIO540.critical_altitude_ft) / (25_000.0 - TIO540.critical_altitude_ft)
        return TIO540.rated_map_inHg + frac * (35.0 - TIO540.rated_map_inHg)
    return None


def evaluate_alerts(sol) -> list[Alert]:
    a: list[Alert] = []
    inp = sol.inputs
    if not sol.running:
        a.append(Alert("info", "stopped", "Engine stopped",
                       "No flow: every station sits at ambient conditions. Start the engine to run the loop."))
        if inp.altitude_ft > TIO540.restart_ceiling_ft:
            a.append(Alert("warning", "restart", "Restart ceiling",
                           f"Lycoming: engine restarts should not be attempted above "
                           f"{TIO540.restart_ceiling_ft:,.0f} ft."))
        return a

    map_inhg = sol.map_Pa / INHG
    tit_F = K_to_F(sol.T4)
    t3_F = K_to_F(sol.stations["3"].T)
    status = sol.control.get("status")

    if map_inhg > TIO540.rated_map_inHg + MAP_TOLERANCE_INHG:
        a.append(Alert("danger", "overboost", "Overboost",
                       f"Manifold pressure {map_inhg:.1f} in. Hg exceeds the 42.0 in. Hg limit."))
    else:
        lim = lycoming_max_map_inHg(inp.altitude_ft)
        if lim is not None and map_inhg > lim + MAP_TOLERANCE_INHG:
            a.append(Alert("warning", "map_schedule", "Above the published MAP schedule",
                           f"At {inp.altitude_ft:,.0f} ft Lycoming Figure 3-2 allows {lim:.1f} in. Hg; "
                           f"the model is at {map_inhg:.1f} in. Hg."))
    if tit_F > TIO540.max_tit_F:
        a.append(Alert("danger", "tit", "Turbine inlet temperature over limit",
                       f"TIT {tit_F:,.0f} °F exceeds the 1,750 °F limit. Enrich the mixture."))
    elif tit_F > TIO540.max_tit_F - 50:
        a.append(Alert("warning", "tit_near", "TIT within 50 °F of the limit",
                       f"TIT {tit_F:,.0f} °F (limit 1,750 °F)."))
    if t3_F > TIO540.max_induction_air_F:
        a.append(Alert("danger", "induction", "Induction air temperature over limit",
                       f"Fuel-injector inlet air {t3_F:.0f} °F exceeds the 400 °F limit "
                       f"(more intercooling or a lower pressure ratio is needed)."))
    if status == "unreachable":
        a.append(Alert("warning", "critical", "Above critical altitude",
                       f"Wastegate fully closed: manifold pressure {map_inhg:.1f} in. Hg is below the "
                       f"{sol.control['target_Pa'] / INHG:.1f} in. Hg target."))
    elif status == "overboost":
        a.append(Alert("danger", "uncontrollable", "Wastegate cannot hold the target",
                       f"Even fully open, MAP is {map_inhg:.1f} in. Hg (target "
                       f"{sol.control['target_Pa'] / INHG:.1f}). A pilot would retard the throttle; "
                       f"part-throttle operation is outside this wide-open-throttle model."))
    elif status == "stuck" and abs(map_inhg - sol.control["target_Pa"] / INHG) > MAP_TOLERANCE_INHG:
        # symptom only: the cause stays hidden (Troubleshooter mission)
        a.append(Alert("warning", "map_target", "Manifold pressure not at the controller target",
                       f"MAP {map_inhg:.1f} in. Hg; controller target {sol.control['target_Pa'] / INHG:.1f} in. Hg."))
    if sol.turbocharged and sol.comp and sol.comp.pressure_ratio > PR_GUIDELINE:
        a.append(Alert("warning", "pr", "High compressor pressure ratio",
                       f"p2/p1 = {sol.comp.pressure_ratio:.2f} exceeds about {PR_GUIDELINE}, the ratio implied "
                       f"by Lycoming Figure 3-2 above the critical altitude (turbocharger speed limit; "
                       f"model guideline, not a published limit)."))
    if inp.phi < 1.0 and sol.P_b > 0.75 * TIO540.rated_power_W:
        a.append(Alert("warning", "lean", "Lean of peak at high power",
                       "Above 75 % power the manual requires operation rich of peak TIT."))
    if sol.P_b <= 0:
        a.append(Alert("danger", "power", "No net power",
                       "Brake power is not positive: pumping work exceeds indicated work."))
    if sol.eng and sol.eng.Q_loss < 0:
        a.append(Alert("danger", "energy", "Physically invalid energy split",
                       "Engine heat rejection came out negative; check the engine parameters."))
    for name, s in sol.s_gen().items():
        if s < -1e-9:
            a.append(Alert("danger", "second_law", "Negative entropy generation",
                           f"{name}: S_gen = {s:.3e} W/K < 0 - this would violate the second law "
                           f"and signals a model error."))
    if sol.solver.get("multiple_equilibria"):
        a.append(Alert("info", "bistable", "Two steady states exist",
                       "The shaft balance has a low-boost and a high-boost stable solution here; "
                       "the spooled (high-boost) branch is shown."))
    if inp.altitude_ft > 25_000.0:
        a.append(Alert("info", "envelope", "Outside the published envelope",
                       "Lycoming Figure 3-2 ends at 25,000 ft; results above it are model extrapolation."))
    return a  # injected faults are never announced (Troubleshooter mission)


def power_fraction(sol) -> float:
    return sol.P_b / (TIO540.rated_power_hp * HP)
