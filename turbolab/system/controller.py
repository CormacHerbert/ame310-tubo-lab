"""Automatic wastegate controller and critical-altitude search.

Wastegate controller (models the engine's variable absolute-pressure controller):
    find the opening w in [0, 1] such that  p3(w) = p3,target.
p3 falls monotonically as the wastegate opens (more exhaust bypasses the turbine,
less turbine power, lower boost), so a bracketed Brent search on w is used.
  * p3(w = 0) < target  -> target unreachable: the wastegate is already closed;
                           the aircraft is above the critical altitude.
  * p3(w = 1) > target  -> overboost: even fully open, the wastegate cannot bypass
                           enough exhaust.

Critical altitude: the highest altitude at which the target manifold pressure
can still be held with the wastegate fully closed, i.e. the root of
    p3(w = 0, z) - p3,target = 0,
found by Brent's method on z in [0, 36 000 ft] (the ISA troposphere limit is 36 089 ft).
"""

from __future__ import annotations

from scipy.optimize import brentq

from turbolab.system.config import Inputs
from turbolab.system.turbo_system import Solution, SolverError, opening_for_target_map, solve_fixed

ALT_SEARCH_MAX_FT = 36_000.0


def hold_manifold_pressure(inp: Inputs, target_Pa: float, method: str = "bracketed", xtol: float = 1e-12,
                           w_tol: float = 1e-10, direct: bool = True) -> Solution:
    if direct:
        # Fast path: the opening follows directly from the shaft and mass balances at
        # p3 = target (see opening_for_target_map). The result is accepted only if the
        # full solver, run at that opening, returns the same manifold pressure, i.e.
        # the held point lies on the selected (highest stable) branch.
        w = opening_for_target_map(inp, target_Pa)
        if w is not None and 0.0 <= w <= 1.0:
            try:
                sol = solve_fixed(inp, w, method, xtol=xtol)
            except SolverError:
                sol = None
            if sol is not None and abs(sol.map_Pa - target_Pa) <= 1e-7 * target_Pa:
                sol.control = {"mode": "auto", "status": "holding", "target_Pa": target_Pa,
                               "controller_iterations": 0, "controller": "direct"}
                return sol
    try:
        closed = solve_fixed(inp, 0.0, method, xtol=xtol)
    except SolverError:
        closed = None  # runaway with the gate shut: certainly above the target
    if closed is not None and closed.map_Pa < target_Pa:
        closed.control = {"mode": "auto", "status": "unreachable", "target_Pa": target_Pa,
                          "deficit_Pa": target_Pa - closed.map_Pa}
        return closed
    opened = solve_fixed(inp, 1.0, method, xtol=xtol)
    if opened.map_Pa > target_Pa:
        opened.control = {"mode": "auto", "status": "overboost", "target_Pa": target_Pa,
                          "excess_Pa": opened.map_Pa - target_Pa}
        return opened

    w_lo = 0.0
    if closed is None:  # find a solvable lower bracket with MAP above the target
        for w in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
            try:
                s = solve_fixed(inp, w, method, xtol=xtol)
            except SolverError:
                continue
            if s.map_Pa >= target_Pa:
                w_lo = w
                break
        else:
            raise SolverError("controller could not bracket the target manifold pressure")

    memo = {"guess": (opened.stations["2"].p, opened.stations["4"].p), "n": 0}

    def f(w: float) -> float:
        s = solve_fixed(inp, w, method, guess=memo["guess"], xtol=xtol)
        memo["guess"] = (s.stations["2"].p, s.stations["4"].p)
        memo["n"] += 1
        return s.map_Pa - target_Pa

    w_star = brentq(f, w_lo, 1.0, xtol=w_tol, rtol=1e-13, maxiter=200)
    sol = solve_fixed(inp, w_star, method, guess=memo["guess"], xtol=xtol)
    sol.control = {"mode": "auto", "status": "holding", "target_Pa": target_Pa,
                   "controller_iterations": memo["n"], "controller": "nested Brent"}
    return sol


def closed_wastegate_map(inp: Inputs, altitude_ft: float, method: str = "bracketed") -> float:
    """Manifold pressure [Pa] with the wastegate fully closed at a given altitude."""
    return solve_fixed(inp.with_(altitude_ft=altitude_ft), 0.0, method).map_Pa


def critical_altitude(inp: Inputs, target_Pa: float | None = None, method: str = "bracketed",
                      xtol_ft: float = 0.01) -> dict:
    """Critical altitude [ft] for holding ``target_Pa`` (default: the input's MAP target).

    Returns a dict: {"value_ft": float | None, "status": str, "message": str}.
    """
    from turbolab.thermo.units import INHG
    target = target_Pa if target_Pa is not None else inp.map_target_inHg * INHG
    if not inp.engine_running or not inp.turbocharged:
        return {"value_ft": None, "status": "n/a", "message": "no turbocharger operating"}
    if inp.fault == "wastegate_stuck":
        return {"value_ft": None, "status": "n/a", "message": "wastegate stuck: no closed-gate operation"}

    def f(z: float) -> float:
        try:
            return closed_wastegate_map(inp, z, method) - target
        except SolverError:
            return float("inf")  # runaway: far above target

    f0 = f(0.0)
    if f0 < 0.0:
        return {"value_ft": 0.0, "status": "below_sea_level",
                "message": "target manifold pressure cannot be reached even at sea level"}
    f_top = f(ALT_SEARCH_MAX_FT)
    if f_top >= 0.0:
        return {"value_ft": ALT_SEARCH_MAX_FT, "status": "above_range",
                "message": f"target still held at {ALT_SEARCH_MAX_FT:,.0f} ft (model upper limit)"}
    lo = 0.0
    if f0 == float("inf"):  # find a finite lower bracket
        for z in (2000, 5000, 10000, 15000, 20000, 25000, 30000):
            if f(z) != float("inf"):
                lo = float(z)
                break
    z_crit = brentq(f, lo, ALT_SEARCH_MAX_FT, xtol=xtol_ft, rtol=1e-12, maxiter=200)
    return {"value_ft": float(z_crit), "status": "ok", "message": f"critical altitude {z_crit:,.0f} ft"}
