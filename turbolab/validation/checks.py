"""Conservation and consistency checks evaluated on every solved operating point.

Each balance is recomputed independently from the station temperatures (h = h(T)
through the property model), not copied from the solver, so the residuals measure
the real numerical error of the converged state.

Checks
  Mass     engine:      m_e - (m_a + m_f) = 0
           exhaust split: m_t + m_wg (+ m_leak) - m_e = 0         (solver residual)
  Energy   compressor:  W_c - m_a [h(T2) - h(T1)] = 0
           intercooler: m_a [h(T2) - h(T3)] - Q_ic = 0 and m_c [h(Tc,out) - h(Tc,in)] - Q_ic = 0
           turbine:     W_t - m_t [h(T4) - h(T5)] = 0
           wastegate:   h(T6) - h(T4) = 0
           mixer:       m_e h(T7) - m_t h(T5) - m_wg h(T6) = 0
           engine:      m_f LHV + m_a (h3 - h0) - [P_b + Q_loss + Q_unburned + m_e (h4 - h0)] = 0
           turbocharger CV: m_a h1 + m_e h4 - [m_a h3 + m_e h7 + Q_ic + (1 - eta_m) W_t] = 0
           whole system: m_f LHV - [P_b + Q_loss + Q_unburned + Q_ic + (1 - eta_m) W_t + m_e (h7 - h0)] = 0
  Shaft    eta_m W_t - W_c = 0
  2nd law  S_gen >= 0 for every device
  Identity overall turbocharger efficiency = eta_c eta_t eta_m (follows from the shaft balance)
  EOS      rho3 used by the engine = p3 / (R T3)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TOL_BALANCE = 1e-8  # relative tolerance for conservation residuals
TOL_SGEN = 1e-9  # W/K allowed below zero (round-off)


@dataclass(frozen=True)
class Check:
    group: str
    name: str
    residual: float  # dimensionless (relative) unless noted
    criterion: str
    passed: bool


def _rel(x: float, scale: float) -> float:
    return x / scale if scale > 0 else x


def run_checks(sol) -> list[Check]:
    if not sol.running:
        return []
    g = sol.gas
    h = g.h
    st = sol.stations
    eng = sol.eng
    out: list[Check] = []
    P_ref = max(eng.Q_fuel, 1.0)

    def add(group, name, value, criterion=f"|r| < {TOL_BALANCE:.0e}", tol=TOL_BALANCE):
        out.append(Check(group, name, value, criterion, abs(value) < tol))

    add("Mass", "Engine: m_e = m_a + m_f", _rel(eng.m_e - eng.m_a - eng.m_f, eng.m_e))
    if sol.turbocharged:
        add("Mass", "Exhaust split: m_t + m_wg + m_leak = m_e",
            _rel(sol.m_t + sol.m_wg + sol.m_leak - eng.m_e, eng.m_e))
        add("Shaft", "eta_m W_t = W_c", _rel(sol.effective["eta_m"] * sol.W_t - sol.W_c, max(sol.W_c, 1.0)))
        add("Energy", "Compressor: W_c = m_a (h2 - h1)",
            _rel(sol.W_c - sol.m_a * (h(st["2"].T) - h(st["1"].T)), max(sol.W_c, 1.0)))
        add("Energy", "Intercooler hot side: Q = m_a (h2 - h3)",
            _rel(sol.m_a * (h(st["2"].T) - h(st["3"].T)) - sol.Q_ic, max(sol.W_c, 1.0)))
        add("Energy", "Intercooler cold side: Q = m_c (hc,out - hc,in)",
            _rel(sol.m_cold * (h(st["c_out"].T) - h(st["c_in"].T)) - sol.Q_ic, max(sol.W_c, 1.0)))
        add("Energy", "Turbine: W_t = m_t (h4 - h5)",
            _rel(sol.W_t - sol.m_t * (h(st["4"].T) - h(st["5"].T)), max(sol.W_t, 1.0)))
        add("Energy", "Wastegate: h6 = h4", _rel(h(st["6"].T) - h(st["4"].T), h(st["4"].T) - h(st["1"].T)))
        m_byp = sol.m_wg + sol.m_leak
        add("Energy", "Mixer: m_e h7 = m_t h5 + m_wg h6",
            _rel(eng.m_e * h(st["7"].T) - sol.m_t * h(st["5"].T) - m_byp * h(st["6"].T),
                 eng.m_e * (h(st["4"].T) - h(st["1"].T))))
        bearing = (1.0 - sol.effective["eta_m"]) * sol.W_t
        lhs = sol.m_a * h(st["1"].T) + eng.m_e * h(st["4"].T)
        rhs = sol.m_a * h(st["3"].T) + eng.m_e * h(st["7"].T) + sol.Q_ic + bearing
        add("Energy", "Turbocharger CV: m_a h1 + m_e h4 = m_a h3 + m_e h7 + Q_ic + (1-eta_m) W_t",
            _rel(lhs - rhs, max(sol.W_t, 1.0)))
        h0 = h(sol.T1)
        total = (eng.P_b + eng.Q_loss + eng.Q_unburned + sol.Q_ic + bearing + eng.m_e * (h(st["7"].T) - h0))
        add("Energy", "Whole system: m_f LHV = P_b + losses + Q_ic + bearing + m_e (h7 - h0)",
            _rel(eng.Q_fuel - total, P_ref))
        eta_tc = sol.turbo_efficiency
        eff = sol.effective
        add("Identity", "Overall turbocharger efficiency = eta_c eta_t eta_m",
            eta_tc - eff["eta_c"] * eff["eta_t"] * eff["eta_m"], "|diff| < 1e-8")
    add("Energy", "Engine first law (boundary model)", eng.energy_balance_residual(g))
    add("EOS", "rho3 = p3 / (R T3)", _rel(eng.rho3 - st["3"].p / (g.R * st["3"].T), eng.rho3))
    if sol.turbocharged:
        s_scale = sol.m_a * g.cp(sol.T1)
        for name, s in sol.s_gen().items():
            out.append(Check("2nd law", f"{name}: S_gen >= 0", s / s_scale, "S_gen >= 0",
                             s >= -TOL_SGEN))
    return out


def all_passed(checks: list[Check]) -> bool:
    return all(c.passed for c in checks)


def worst_residual(checks: list[Check]) -> float:
    vals = [abs(c.residual) for c in checks if c.group not in ("2nd law",)]
    return max(vals) if vals else 0.0


def isentropic_check(gas, T1, p1, T2s, p2) -> float:
    """s(T2s, p2) - s(T1, p1) [J/(kg K)] - zero for a correct isentropic state."""
    return float(gas.s0(T2s) - gas.s0(T1) - gas.R * math.log(p2 / p1))
