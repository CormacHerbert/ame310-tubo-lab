"""Parameter sweeps (quasi-steady sequences of steady operating points).

Each point is an independent steady solution of the coupled loop. The bracketed
solver is global (it scans the whole pressure-ratio range at every point), so it
needs no initial guess and a sweep does not depend on the order of its points;
this replaces the continuation strategy of the original plan, which a local
(Newton-type) solver would have needed. Points that have no steady solution
(turbocharger runaway, solver failure) are returned with ``ok = False`` instead of
being silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from turbolab.system.config import Inputs
from turbolab.system.turbo_system import Solution, SolverError, solve
from turbolab.thermo.units import HP, INHG, K_to_F, kgps_to_gph

# Quantities that every sweep records: key -> (label, function of the solution)
QUANTITIES: dict[str, tuple[str, callable]] = {
    "map_inHg": ("Manifold pressure [in. Hg]", lambda s: s.map_Pa / INHG),
    "P_b_hp": ("Brake power [hp]", lambda s: s.P_b / HP),
    "pr": ("Compressor pressure ratio p2/p1", lambda s: s.comp.pressure_ratio if s.comp else 1.0),
    "wastegate_pct": ("Wastegate opening [%]", lambda s: s.wastegate_opening * 100 if s.turbocharged else np.nan),
    "T2_F": ("Compressor discharge T2 [°F]", lambda s: K_to_F(s.stations["2"].T)),
    "T3_F": ("Induction air T3 [°F]", lambda s: K_to_F(s.stations["3"].T)),
    "TIT_F": ("Turbine inlet T4 [°F]", lambda s: K_to_F(s.T4)),
    "T7_F": ("Tailpipe T7 [°F]", lambda s: K_to_F(s.stations["7"].T)),
    "p4_inHg": ("Exhaust manifold p4 [in. Hg]", lambda s: s.stations["4"].p / INHG),
    "W_c_kW": ("Compressor power [kW]", lambda s: s.W_c / 1e3),
    "W_t_kW": ("Turbine power [kW]", lambda s: s.W_t / 1e3),
    "Q_ic_kW": ("Intercooler heat [kW]", lambda s: s.Q_ic / 1e3),
    "m_a": ("Air mass flow [kg/s]", lambda s: s.m_a),
    "m_t_frac": ("Exhaust through turbine [%]", lambda s: 100 * s.m_t / s.m_e if s.m_e > 0 and s.turbocharged else np.nan),
    "rho3": ("Charge density rho3 [kg/m³]", lambda s: s.eng.rho3 if s.eng else np.nan),
    "fuel_gph": ("Fuel flow [gal/h]", lambda s: kgps_to_gph(s.m_f)),
    "bsfc": ("BSFC [lb/(hp·h)]", lambda s: s.eng.bsfc / 0.45359237 * HP * 3600 if s.eng and s.P_b > 0 else np.nan),
    "W_pump_hp": ("Pumping loss [hp]", lambda s: s.eng.W_pump / HP if s.eng else np.nan),
    "eta_bth": ("Brake thermal efficiency [%]", lambda s: 100 * s.eng.eta_brake_thermal if s.eng else np.nan),
    "back_ratio": ("Back-pressure ratio p4/p3", lambda s: s.stations["4"].p / s.map_Pa),
    "S_gen_total": ("Total entropy generation [W/K]", lambda s: sum(s.s_gen().values())),
    "T1_F": ("Ambient T1 [°F]", lambda s: K_to_F(s.T1)),
    "p1_inHg": ("Ambient p1 [in. Hg]", lambda s: s.p1 / INHG),
}


@dataclass
class SweepResult:
    parameter: str
    values: np.ndarray
    data: dict  # key -> np.ndarray (nan where not ok)
    ok: np.ndarray  # bool per point
    status: list  # controller status per point
    messages: list  # error message per point ("" if ok)
    solutions: list  # Solution or None

    def series(self, key: str) -> np.ndarray:
        return self.data[key]


def sweep(base: Inputs, parameter: str, values, transform=None) -> SweepResult:
    """Solve ``base`` with ``parameter`` set to each value.

    ``transform(inputs, value)`` may be given for parameters that are not a single
    Inputs field (it must return the modified Inputs).
    """
    values = np.asarray(list(values), dtype=float)
    data = {k: np.full(values.size, np.nan) for k in QUANTITIES}
    ok = np.zeros(values.size, dtype=bool)
    status, messages, sols = [], [], []
    for i, v in enumerate(values):
        inp = transform(base, v) if transform else base.with_(**{parameter: float(v)})
        try:
            s = solve(inp)
        except (SolverError, ValueError) as exc:
            status.append("no solution")
            messages.append(str(exc))
            sols.append(None)
            continue
        ok[i] = True
        status.append(s.control.get("status", ""))
        messages.append("")
        sols.append(s)
        for k, (_, fn) in QUANTITIES.items():
            try:
                data[k][i] = float(fn(s))
            except (ZeroDivisionError, TypeError, AttributeError):
                data[k][i] = np.nan
    return SweepResult(parameter, values, data, ok, status, messages, sols)


def altitude_sweep(base: Inputs, z_max_ft: float = 25_000.0, n: int = 26) -> SweepResult:
    return sweep(base, "altitude_ft", np.linspace(0.0, z_max_ft, n))


def label(key: str) -> str:
    return QUANTITIES[key][0]


def solution_row(s: Solution) -> dict:
    """One-line summary of a solution (for tables and comparison mode)."""
    return {QUANTITIES[k][0]: float(fn(s)) for k, (_, fn) in QUANTITIES.items()}
