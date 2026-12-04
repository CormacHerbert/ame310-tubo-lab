"""Engineering-based scoring and performance feedback.

A mission score is a weighted sum of sub-scores in [0, 1], each computed from a
physical quantity (manifold-pressure tracking error, limit margins, brake-specific
fuel consumption, exhaust back-pressure, ...). Hard operating limits are pass/fail
gates: if any gate fails, the mission is not complete and the score is capped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from turbolab.engine.reference_engine import TIO540
from turbolab.system.limits import PR_GUIDELINE
from turbolab.thermo.units import HP, INHG, K_to_F, bsfc_si_to_lb_hp_h

FAILED_GATE_CAP = 40.0  # maximum score when a hard limit is violated


@dataclass
class Criterion:
    name: str
    value: str  # formatted measured value
    target: str  # formatted requirement
    sub_score: float | None  # 0..1, None for a pass/fail gate
    weight: float = 0.0
    passed: bool = True
    explanation: str = ""


@dataclass
class MissionResult:
    score: float  # 0..100
    complete: bool
    criteria: list[Criterion]
    feedback: list[str] = field(default_factory=list)

    @property
    def grade(self) -> str:
        return grade(self.score)


def grade(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 50:
        return "Marginal"
    return "Unsatisfactory"


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def linear_score(value: float, best: float, worst: float) -> float:
    """1 at ``best``, 0 at ``worst``, linear in between (either direction)."""
    if best == worst:
        return 1.0 if value == best else 0.0
    return clip01((value - worst) / (best - worst))


def combine(criteria: list[Criterion], feedback: list[str] | None = None, objective_met: bool = True) -> MissionResult:
    weights = sum(c.weight for c in criteria if c.sub_score is not None)
    raw = sum(c.weight * c.sub_score for c in criteria if c.sub_score is not None)
    score = 100.0 * raw / weights if weights > 0 else 0.0
    gates_ok = all(c.passed for c in criteria if c.sub_score is None)
    if not gates_ok:
        score = min(score, FAILED_GATE_CAP)
    return MissionResult(score=score, complete=gates_ok and objective_met, criteria=criteria, feedback=feedback or [])


def limit_gates(sol, label: str = "") -> list[Criterion]:
    """Published operating limits as pass/fail gates."""
    sfx = f" ({label})" if label else ""
    map_inhg = sol.map_Pa / INHG
    tit = K_to_F(sol.T4)
    t3 = K_to_F(sol.stations["3"].T)
    return [
        Criterion(f"Manifold pressure ≤ {TIO540.rated_map_inHg:.1f} in. Hg{sfx}", f"{map_inhg:.2f} in. Hg",
                  f"≤ {TIO540.rated_map_inHg:.1f}", None, passed=map_inhg <= TIO540.rated_map_inHg + 0.05,
                  explanation="Lycoming maximum manifold pressure (overboost limit)."),
        Criterion(f"Turbine inlet temperature ≤ {TIO540.max_tit_F:,.0f} °F{sfx}", f"{tit:,.0f} °F",
                  f"≤ {TIO540.max_tit_F:,.0f} °F", None, passed=tit <= TIO540.max_tit_F,
                  explanation="Lycoming maximum TIT; protects the turbine wheel and exhaust valves."),
        Criterion(f"Induction air temperature ≤ {TIO540.max_induction_air_F:.0f} °F{sfx}", f"{t3:.0f} °F",
                  f"≤ {TIO540.max_induction_air_F:.0f} °F", None, passed=t3 <= TIO540.max_induction_air_F,
                  explanation="Lycoming maximum fuel-injector air inlet temperature (detonation margin)."),
    ]


# ---------------------------------------------------------------------------------------
# free-play feedback on a single operating point
# ---------------------------------------------------------------------------------------
def operating_point_review(sol) -> list[tuple[str, str]]:
    """List of (level, message) with engineering feedback on a steady operating point.

    level is "good", "note" or "bad".
    """
    out: list[tuple[str, str]] = []
    if not sol.running:
        return [("note", "Engine stopped: start it to evaluate an operating point.")]
    eng = sol.eng
    bsfc = bsfc_si_to_lb_hp_h(eng.bsfc) if sol.P_b > 0 else float("inf")
    tit_margin = TIO540.max_tit_F - K_to_F(sol.T4)
    t3_margin = TIO540.max_induction_air_F - K_to_F(sol.stations["3"].T)
    map_inhg = sol.map_Pa / INHG
    power = sol.P_b / HP

    out.append(("good" if tit_margin >= 50 else "bad" if tit_margin < 0 else "note",
                f"TIT margin {tit_margin:,.0f} °F to the 1,750 °F limit."))
    out.append(("good" if t3_margin >= 100 else "bad" if t3_margin < 0 else "note",
                f"Induction-air margin {t3_margin:,.0f} °F to the 400 °F limit."))
    out.append(("good" if map_inhg <= 42.05 else "bad", f"Manifold pressure {map_inhg:.1f} in. Hg "
                f"({'within' if map_inhg <= 42.05 else 'above'} the 42.0 in. Hg limit)."))
    out.append(("note", f"Brake power {power:.0f} hp = {100 * power / TIO540.rated_power_hp:.0f} % of rated; "
                f"BSFC {bsfc:.3f} lb/(hp·h), brake thermal efficiency {100 * eng.eta_brake_thermal:.1f} %."))
    if eng.phi > 1.0:
        excess = 100 * (1 - 1 / eng.phi)
        out.append(("note", f"Mixture {eng.phi:.2f} × stoichiometric: {excess:.0f} % of the fuel cannot burn "
                    f"(oxygen-limited) and cools the charge; that is what keeps TIT down at high power."))
    if sol.turbocharged:
        r = sol.stations["4"].p / sol.map_Pa
        out.append(("good" if r < 1.10 else "note",
                    f"Exhaust back-pressure p4/p3 = {r:.3f}: pumping work {eng.W_pump / HP:.1f} hp "
                    f"({100 * eng.W_pump / max(eng.P_ind, 1):.1f} % of indicated power)."))
        if sol.comp.pressure_ratio > PR_GUIDELINE:
            out.append(("bad", f"Compressor pressure ratio {sol.comp.pressure_ratio:.2f} is above the "
                        f"{PR_GUIDELINE} guideline (turbocharger overspeed risk)."))
        out.append(("note", f"Turbocharger: {100 * sol.wastegate_opening:.0f} % wastegate opening, "
                    f"{100 * sol.m_t / sol.m_e:.0f} % of the exhaust drives the turbine; "
                    f"overall turbocharger efficiency ηc·ηt·ηm = {100 * sol.turbo_efficiency:.1f} %."))
        T0 = sol.T1
        x = {k: T0 * v / 1e3 for k, v in sol.s_gen().items()}
        worst = max(x, key=x.get)
        out.append(("note", f"Largest exergy destruction: {worst} ({x[worst]:.1f} kW of "
                    f"{sum(x.values()):.1f} kW in the turbocharger loop, T0·S_gen with T0 = {T0:.0f} K)."))
        if sol.control.get("status") == "unreachable":
            out.append(("bad", "Above the critical altitude for this target: the wastegate is fully closed "
                        "and manifold pressure is falling with altitude."))
    return out
