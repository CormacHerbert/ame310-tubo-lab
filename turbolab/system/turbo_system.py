"""Coupled steady-state solution of the turbocharger loop.

Flow path (station numbers as in the system diagram):
    1 ambient -> compressor -> 2 -> intercooler -> 3 intake manifold -> engine ->
    4 exhaust manifold -> { turbine -> 5 ; wastegate -> 6 } -> tailpipe mixer -> 7 -> ambient

Given the operating inputs and a wastegate opening, two equations remain:

  (1) shaft power balance          eta_m * W_t - W_c = 0
  (2) exhaust mass balance         m_t + m_wg (+ m_leak) - m_e = 0

in the two unknowns p2 (compressor delivery pressure) and p4 (exhaust manifold
pressure). Everything else follows explicitly:
  p2 -> compressor (T2) -> intercooler (T3, p3) -> engine air flow m_a, fuel m_f,
  exhaust m_e and T4;  p4 -> restriction flows m_t, m_wg -> turbine work W_t.

Numerical methods
  * "bracketed" (default): for each trial p2 the exhaust mass balance is solved
              exactly for p4 (explicitly when the restriction is choked, otherwise by
              Brent's method - the flow rises monotonically with p4). The remaining
              shaft residual g(p2) = (eta_m W_t - W_c)/(m_a cp1 T1) is scanned on a
              logarithmic grid of pressure ratio 1..10 and the highest stable root
              (g changes sign from + to -) is refined by Brent's method. g(p1) > 0
              always, so a bracket exists whenever a solution exists.
  * "hybr":   scipy.optimize.root (Powell hybrid) on x = [ln(p2/p1), ln(p4/p1)] with
              residuals r1 = (eta_m W_t - W_c)/(m_a cp1 T1), r2 = (m_out - m_e)/m_e.
              Used as an independent cross-check (solver independence).
Why a scan: with constant component efficiencies the shaft balance can have more
than one stable root (a low-boost 'unspooled' root and the high-boost 'spooled'
root). A Newton-type method converges to whichever root is nearest its guess; the
scan makes the choice deterministic: the spooled branch, on which a running engine
at power operates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.optimize import brentq, root

from turbolab.devices.compressor import CompressorResult, compressor
from turbolab.devices.intercooler import IntercoolerResult, intercooler
from turbolab.devices.mixer import MixerResult, mixer
from turbolab.devices.restriction import critical_pressure_ratio, is_choked, mass_flow, psi, psi_max
from turbolab.devices.turbine import TurbineResult, turbine
from turbolab.devices.wastegate import WastegateResult, wastegate
from turbolab.engine.engine_model import (EngineParams, EngineResult, engine, engine_airflow,
                                          exhaust_temperature)
from turbolab.engine.reference_engine import TIO540
from turbolab.thermo.atmosphere import AmbientState, isa_ft
from turbolab.thermo.properties import GasModel, get_gas
from turbolab.system.config import CALIBRATION, WASTEGATE_AREA_RATIO, Inputs, engine_params

MAX_PRESSURE_RATIO = 10.0  # search limit for the compressor pressure ratio
LEAK_AREA_RATIO = 0.06  # exhaust-leak fault: leak effective area / turbine effective area
COMPRESSOR_FOULING = 0.90  # fault: eta_c multiplier
TURBINE_DEGRADATION = 0.90  # fault: eta_t multiplier
IC_FOULING_EPS = 0.60  # fault: intercooler effectiveness multiplier
IC_FOULING_DP = 0.03  # fault: added intercooler fractional pressure drop
STUCK_WASTEGATE_OPENING = 0.55


class SolverError(RuntimeError):
    """No physically valid steady operating point could be found."""


@dataclass(frozen=True)
class Station:
    key: str
    name: str
    T: float  # K
    p: float  # Pa
    h: float  # J/kg
    s: float  # J/(kg K), s°(T) - R ln(p/1 bar)
    mdot: float  # kg/s


@dataclass
class Solution:
    inputs: Inputs
    gas: GasModel
    amb: AmbientState
    running: bool
    turbocharged: bool
    wastegate_opening: float
    CdA_turbine: float
    CdA_wastegate: float
    CdA_leak: float
    comp: CompressorResult | None = None
    ic: IntercoolerResult | None = None
    eng: EngineResult | None = None
    turb: TurbineResult | None = None
    wg: WastegateResult | None = None
    mix: MixerResult | None = None
    m_t: float = 0.0
    m_wg: float = 0.0
    m_leak: float = 0.0
    m_cold: float = 0.0
    turbine_choked: bool = False
    stations: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)
    solver: dict = field(default_factory=dict)
    control: dict = field(default_factory=dict)
    effective: dict = field(default_factory=dict)  # efficiencies after faults

    # -- convenience accessors ------------------------------------------------------
    @property
    def p1(self) -> float:
        return self.amb.p

    @property
    def T1(self) -> float:
        return self.amb.T

    @property
    def map_Pa(self) -> float:
        return self.stations["3"].p

    @property
    def P_b(self) -> float:
        return self.eng.P_b if self.eng else 0.0

    @property
    def m_a(self) -> float:
        return self.eng.m_a if self.eng else 0.0

    @property
    def m_f(self) -> float:
        return self.eng.m_f if self.eng else 0.0

    @property
    def m_e(self) -> float:
        return self.eng.m_e if self.eng else 0.0

    @property
    def W_c(self) -> float:
        return self.comp.W if self.comp else 0.0

    @property
    def W_t(self) -> float:
        return self.turb.W if self.turb else 0.0

    @property
    def Q_ic(self) -> float:
        return self.ic.Q if self.ic else 0.0

    @property
    def bearing_loss(self) -> float:
        return (1.0 - self.effective.get("eta_m", self.inputs.eta_m)) * self.W_t

    @property
    def T4(self) -> float:
        return self.stations["4"].T

    @property
    def turbo_efficiency(self) -> float:
        """Overall turbocharger efficiency m_a(h2s-h1) / [m_t (h4-h5s)] (= eta_c eta_t eta_m)."""
        if not (self.comp and self.turb) or self.m_t <= 0 or self.turb.w_s <= 0:
            return 0.0
        return self.m_a * self.comp.w_s / (self.m_t * self.turb.w_s)

    def s_gen(self) -> dict:
        """Entropy generation rate of each device [W/K]."""
        out = {}
        if self.comp:
            out["Compressor"] = self.comp.S_gen
        if self.ic:
            out["Intercooler"] = self.ic.S_gen
        if self.turb:
            out["Turbine"] = self.turb.S_gen
        if self.wg:
            out["Wastegate"] = self.wg.S_gen
        if self.mix:
            out["Tailpipe mixer"] = self.mix.S_gen
        return out


# ---------------------------------------------------------------------------------------
# internal context
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Ctx:
    inp: Inputs
    gas: GasModel
    amb: AmbientState
    params: EngineParams
    eta_c: float
    eta_t: float
    eta_m: float
    eps: float
    dp: float
    ram_ratio: float
    CdA_t: float
    CdA_wg_max: float
    CdA_leak: float
    phi: float
    rpm: float


def _context(inp: Inputs) -> _Ctx:
    gas = get_gas(inp.property_model)
    amb = isa_ft(inp.altitude_ft, inp.isa_dev_K)
    eta_c, eta_t, eta_m = inp.eta_c, inp.eta_t, inp.eta_m
    eps = inp.ic_effectiveness if inp.intercooler_on else 0.0
    dp = inp.ic_dp_frac if inp.intercooler_on else 0.0
    cal = inp.calibration
    CdA_t = cal.CdA_turbine * inp.turbine_area_factor
    CdA_leak = 0.0
    if inp.fault == "compressor_fouled":
        eta_c *= COMPRESSOR_FOULING
    elif inp.fault == "turbine_degraded":
        eta_t *= TURBINE_DEGRADATION
    elif inp.fault == "intercooler_fouled" and inp.intercooler_on:
        eps *= IC_FOULING_EPS
        dp = min(0.5, dp + IC_FOULING_DP)
    elif inp.fault == "exhaust_leak":
        CdA_leak = LEAK_AREA_RATIO * cal.CdA_turbine
    return _Ctx(
        inp=inp, gas=gas, amb=amb, params=engine_params(cal, eta_v=inp.eta_v), eta_c=eta_c, eta_t=eta_t,
        eta_m=eta_m, eps=eps, dp=dp, ram_ratio=inp.ram_air_ratio, CdA_t=CdA_t,
        CdA_wg_max=WASTEGATE_AREA_RATIO * cal.CdA_turbine, CdA_leak=CdA_leak,
        phi=inp.phi, rpm=inp.rpm,
    )


@dataclass(frozen=True)
class _Upstream:
    comp: CompressorResult  # per unit air mass flow (m = 1 kg/s)
    ic: IntercoolerResult  # per unit air mass flow
    T3: float
    p3: float
    m_a: float
    m_e: float
    T4: float


def _upstream(ctx: _Ctx, p2: float) -> _Upstream:
    gas, T1, p1 = ctx.gas, ctx.amb.T, ctx.amb.p
    comp = compressor(gas, T1, p1, p2, ctx.eta_c, 1.0)
    ic = intercooler(gas, comp.T2, p2, 1.0, T1, ctx.ram_ratio, ctx.eps, ctx.dp)
    _, _, m_a = engine_airflow(gas, ctx.params, ic.p3, ic.T3, ctx.rpm)
    m_e = m_a * (1.0 + ctx.phi * ctx.params.FAR_st)
    T4 = exhaust_temperature(gas, ctx.params, ic.T3, ctx.phi, T1)
    return _Upstream(comp=comp, ic=ic, T3=ic.T3, p3=ic.p3, m_a=m_a, m_e=m_e, T4=T4)


def wastegate_area_fraction(opening: float) -> float:
    """Butterfly valve: effective flow area / full-open area = 1 - cos(theta), theta = opening * 90 deg."""
    return 1.0 - math.cos(opening * math.pi / 2.0)


def _total_area(ctx: _Ctx, opening: float) -> float:
    return ctx.CdA_t + wastegate_area_fraction(opening) * ctx.CdA_wg_max + ctx.CdA_leak


def _exhaust_flow(ctx: _Ctx, opening: float, p4: float, T4: float) -> float:
    """Total flow through turbine + wastegate + leak (all share p4, T4 and back-pressure)."""
    gamma = ctx.gas.gamma(T4)
    return mass_flow(_total_area(ctx, opening), p4, T4, ctx.amb.p, gamma, ctx.gas.R)


def _p4_from_mass_balance(ctx: _Ctx, opening: float, m_e: float, T4: float) -> float:
    """Exhaust manifold pressure that passes m_e through turbine + wastegate (+ leak).

    Choked case (p1/p4 <= r*): m_e = A_tot p4 Psi* / sqrt(R T4) gives p4 explicitly.
    Unchoked case: the flow increases monotonically with p4 on (p1, p1/r*], so a
    bracketed Brent solve is exact and always converges.
    """
    p1, gas = ctx.amb.p, ctx.gas
    gamma = gas.gamma(T4)
    k = _total_area(ctx, opening) / math.sqrt(gas.R * T4)
    r_star = critical_pressure_ratio(gamma)
    p4_choked = m_e / (k * psi_max(gamma))
    if p1 / p4_choked <= r_star:
        return p4_choked
    f = lambda p4: k * p4 * psi(p1 / p4, gamma) - m_e  # noqa: E731
    return brentq(f, p1 * (1.0 + 1e-14), p1 / r_star, xtol=1e-9, rtol=1e-14, maxiter=200)


def _shaft_terms(ctx: _Ctx, opening: float, up: _Upstream, p4: float) -> tuple[float, float, float]:
    """(eta_m W_t, W_c, m_t) for given upstream state and p4."""
    m_tot = _exhaust_flow(ctx, opening, p4, up.T4)
    m_t = m_tot * ctx.CdA_t / _total_area(ctx, opening)
    w_t = turbine(ctx.gas, up.T4, p4, ctx.amb.p, ctx.eta_t, 1.0).w
    return ctx.eta_m * m_t * w_t, up.m_a * up.comp.w, m_t


def shaft_residual(ctx: _Ctx, opening: float, p2: float) -> float:
    """Dimensionless shaft residual g(p2) = (eta_m W_t - W_c) / (m_a cp1 T1), with the
    exhaust mass balance satisfied exactly for every trial p2."""
    up = _upstream(ctx, p2)
    p4 = _p4_from_mass_balance(ctx, opening, up.m_e, up.T4)
    wt, wc, _ = _shaft_terms(ctx, opening, up, p4)
    return (wt - wc) / (up.m_a * ctx.gas.cp(ctx.amb.T) * ctx.amb.T)


SCAN_POINTS = 33  # log-spaced pressure ratios between 1 and MAX_PRESSURE_RATIO


def _solve_bracketed(ctx: _Ctx, opening: float) -> tuple[float, float, dict]:
    """Scan g on a log grid of pressure ratio, take the highest stable root, refine with Brent.

    A root is stable when g changes sign from + to - (a small overspeed makes the
    compressor absorb more than the turbine delivers, so the rotor slows back).
    With constant component efficiencies the balance can have more than one stable
    root (a low-boost 'unspooled' one and the high-boost 'spooled' one); a running
    engine at power operates on the spooled branch, the highest stable root.
    """
    p1 = ctx.amb.p
    g = lambda p2: shaft_residual(ctx, opening, p2)  # noqa: E731
    ratios = [MAX_PRESSURE_RATIO ** (i / (SCAN_POINTS - 1)) for i in range(SCAN_POINTS)]
    values = [g(p1 * r) for r in ratios]
    if values[-1] > 0.0:
        raise SolverError(
            f"turbocharger runaway: turbine power exceeds compressor demand up to pressure ratio "
            f"{MAX_PRESSURE_RATIO:.0f}; open the wastegate")
    stable = [i for i in range(SCAN_POINTS - 1) if values[i] > 0.0 >= values[i + 1]]
    i = stable[-1]  # exists because values[0] = g(p1) > 0 and values[-1] <= 0
    p2 = brentq(g, p1 * ratios[i], p1 * ratios[i + 1], xtol=1e-9, rtol=1e-14, maxiter=200)
    up = _upstream(ctx, p2)
    p4 = _p4_from_mass_balance(ctx, opening, up.m_e, up.T4)
    return p2, p4, {"method": "bracketed scan + Brent", "converged": True,
                    "stable_roots": len(stable), "multiple_equilibria": len(stable) > 1}


def _hybr_residuals(ctx: _Ctx, opening: float, x) -> list[float]:
    p1 = ctx.amb.p
    p2, p4 = p1 * math.exp(x[0]), p1 * math.exp(x[1])
    up = _upstream(ctx, p2)
    wt, wc, _ = _shaft_terms(ctx, opening, up, p4)
    m_out = _exhaust_flow(ctx, opening, p4, up.T4)
    return [(wt - wc) / (up.m_a * ctx.gas.cp(ctx.amb.T) * ctx.amb.T), (m_out - up.m_e) / up.m_e]


def _solve_hybr(ctx: _Ctx, opening: float, guess: tuple[float, float] | None, xtol: float) -> tuple[float, float, dict]:
    """Powell hybrid method on both residuals at once (used as an independent check)."""
    p1 = ctx.amb.p
    if guess is None:  # start 5 % away from the bracketed solution
        p2b, p4b, _ = _solve_bracketed(ctx, opening)
        guess = (p1 + 1.05 * (p2b - p1), p1 + 0.95 * (p4b - p1))
    x0 = [math.log(guess[0] / p1), math.log(guess[1] / p1)]
    sol = root(lambda x: _hybr_residuals(ctx, opening, x), x0, method="hybr", options={"xtol": xtol})
    p2, p4 = p1 * math.exp(sol.x[0]), p1 * math.exp(sol.x[1])
    res = _hybr_residuals(ctx, opening, sol.x)
    ok = (sol.success and max(abs(r) for r in res) < 1e-8 and p2 >= p1 * (1 - 1e-12) and p4 > p1
          and p2 / p1 < MAX_PRESSURE_RATIO)
    if not ok:
        raise SolverError(f"hybr did not converge: {sol.message}")
    return p2, p4, {"method": "hybr (Powell hybrid)", "evaluations": int(sol.nfev), "converged": True}


def _solve_core(ctx: _Ctx, opening: float, method: str, guess, xtol: float) -> tuple[float, float, dict]:
    if method in ("bracketed", "auto"):
        return _solve_bracketed(ctx, opening)
    if method == "hybr":
        try:
            return _solve_hybr(ctx, opening, guess, xtol)
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise SolverError(f"hybr failed: {exc}") from exc
    raise ValueError(f"unknown method '{method}'")


def opening_for_target_map(inp: Inputs, target_Pa: float) -> float | None:
    """Wastegate opening that holds p3 = target, found directly (no nested iteration).

    With p3 fixed, p2 = p3 / (1 - dp) and the whole upstream side (W_c, m_a, m_e, T4)
    is known. The turbine flow m_t = CdA_t p4 Psi(p1/p4) / sqrt(R T4) does not depend
    on the wastegate, so the shaft balance alone fixes p4:
        eta_m m_t(p4) w_t(p4) = W_c         (left side rises monotonically with p4)
    The exhaust mass balance then gives the wastegate area that passes the rest:
        CdA_wg = m_e sqrt(R T4) / (p4 Psi) - CdA_t - CdA_leak
    and the butterfly law 1 - cos(theta) = CdA_wg / CdA_wg,max gives the opening.
    Returns the opening (values < 0 or > 1 mean the target is out of reach with the
    gate closed or fully open), or None if no p4 satisfies the shaft balance.
    """
    ctx = _context(inp)
    gas, p1 = ctx.gas, ctx.amb.p
    p2 = target_Pa / (1.0 - ctx.dp)
    if p2 <= p1:
        return 2.0  # target below ambient: needs more than a fully open gate (overboost)
    up = _upstream(ctx, p2)
    W_c = up.m_a * up.comp.w
    gamma = gas.gamma(up.T4)
    sqrt_RT = math.sqrt(gas.R * up.T4)

    def f(p4: float) -> float:
        m_t = ctx.CdA_t * p4 / sqrt_RT * psi(p1 / p4, gamma)
        return ctx.eta_m * m_t * turbine(gas, up.T4, p4, p1, ctx.eta_t, 1.0).w - W_c

    hi = p1 * MAX_PRESSURE_RATIO * 2.0
    if f(hi) <= 0.0:
        return None
    p4 = brentq(f, p1 * (1.0 + 1e-12), hi, xtol=1e-9, rtol=1e-14, maxiter=200)
    A_wg = up.m_e * sqrt_RT / (p4 * psi(p1 / p4, gamma)) - ctx.CdA_t - ctx.CdA_leak
    frac = A_wg / ctx.CdA_wg_max
    if frac < 0.0:
        return -1.0
    if frac > 1.0:
        return 2.0
    return math.acos(1.0 - frac) * 2.0 / math.pi


# ---------------------------------------------------------------------------------------
# assembly of the full state
# ---------------------------------------------------------------------------------------
def _station(gas: GasModel, key: str, name: str, T: float, p: float, mdot: float) -> Station:
    return Station(key=key, name=name, T=T, p=p, h=float(gas.h(T)), s=float(gas.s(T, p)), mdot=mdot)


def _assemble(ctx: _Ctx, opening: float, p2: float, p4: float, info: dict) -> Solution:
    gas, amb, p1, T1 = ctx.gas, ctx.amb, ctx.amb.p, ctx.amb.T
    up = _upstream(ctx, p2)
    m_a = up.m_a
    comp = compressor(gas, T1, p1, p2, ctx.eta_c, m_a)
    m_cold = ctx.ram_ratio * m_a
    ic = intercooler(gas, comp.T2, p2, m_a, T1, m_cold, ctx.eps, ctx.dp)
    eng = engine(gas, ctx.params, ic.p3, ic.T3, ctx.rpm, ctx.phi, p4, T1)
    A_tot = _total_area(ctx, opening)
    m_out = _exhaust_flow(ctx, opening, p4, eng.T4)
    m_t = m_out * ctx.CdA_t / A_tot
    A_wg = wastegate_area_fraction(opening) * ctx.CdA_wg_max
    m_wg = m_out * A_wg / A_tot
    m_leak = m_out * ctx.CdA_leak / A_tot
    turb = turbine(gas, eng.T4, p4, p1, ctx.eta_t, m_t)
    wg = wastegate(gas, eng.T4, p4, p1, m_wg + m_leak, opening, A_wg + ctx.CdA_leak)
    mix = mixer(gas, m_t, turb.T5, m_wg + m_leak, wg.T6, p1)
    m_e = eng.m_e
    stations = {
        "1": _station(gas, "1", "Ambient / compressor inlet", T1, p1, m_a),
        "2": _station(gas, "2", "Compressor exit", comp.T2, p2, m_a),
        "3": _station(gas, "3", "Intake manifold (intercooler exit)", ic.T3, ic.p3, m_a),
        "4": _station(gas, "4", "Exhaust manifold / turbine inlet", eng.T4, p4, m_e),
        "5": _station(gas, "5", "Turbine exit", turb.T5, p1, m_t),
        "6": _station(gas, "6", "Wastegate exit", wg.T6, p1, m_wg + m_leak),
        "7": _station(gas, "7", "Tailpipe exit", mix.T7, p1, m_e),
        "c_in": _station(gas, "c_in", "Ram air in", T1, p1, m_cold),
        "c_out": _station(gas, "c_out", "Ram air out", ic.Tc_out, p1, m_cold),
    }
    residuals = {
        "shaft": (ctx.eta_m * turb.W - comp.W) / comp.W if comp.W > 0 else ctx.eta_m * turb.W,
        "mass": (m_t + m_wg + m_leak - m_e) / m_e,
    }
    gamma4 = gas.gamma(eng.T4)
    return Solution(
        inputs=ctx.inp, gas=gas, amb=amb, running=True, turbocharged=True, wastegate_opening=opening,
        CdA_turbine=ctx.CdA_t, CdA_wastegate=A_wg, CdA_leak=ctx.CdA_leak,
        comp=comp, ic=ic, eng=eng, turb=turb, wg=wg, mix=mix, m_t=m_t, m_wg=m_wg, m_leak=m_leak,
        m_cold=m_cold, turbine_choked=is_choked(p4, p1, gamma4), stations=stations, residuals=residuals,
        solver=info, effective={"eta_c": ctx.eta_c, "eta_t": ctx.eta_t, "eta_m": ctx.eta_m,
                                "eps": ctx.eps, "dp": ctx.dp},
    )


def _stopped_solution(inp: Inputs) -> Solution:
    gas = get_gas(inp.property_model)
    amb = isa_ft(inp.altitude_ft, inp.isa_dev_K)
    st = {}
    for key, name in [("1", "Ambient / compressor inlet"), ("2", "Compressor exit"),
                      ("3", "Intake manifold (intercooler exit)"), ("4", "Exhaust manifold / turbine inlet"),
                      ("5", "Turbine exit"), ("6", "Wastegate exit"), ("7", "Tailpipe exit"),
                      ("c_in", "Ram air in"), ("c_out", "Ram air out")]:
        st[key] = _station(gas, key, name, amb.T, amb.p, 0.0)
    return Solution(inputs=inp, gas=gas, amb=amb, running=False, turbocharged=inp.turbocharged,
                    wastegate_opening=inp.wastegate_opening, CdA_turbine=0.0, CdA_wastegate=0.0, CdA_leak=0.0,
                    stations=st, solver={"method": "none (engine stopped)", "converged": True},
                    control={"mode": inp.wastegate_mode, "status": "stopped"})


def _naturally_aspirated(inp: Inputs) -> Solution:
    """Same engine with no turbocharger: p3 = p1, T3 = T1, exhaust straight to ambient (p4 = p1)."""
    ctx = _context(inp)
    gas, amb = ctx.gas, ctx.amb
    eng = engine(gas, ctx.params, amb.p, amb.T, ctx.rpm, ctx.phi, amb.p, amb.T)
    st = {
        "1": _station(gas, "1", "Ambient / induction inlet", amb.T, amb.p, eng.m_a),
        "2": _station(gas, "2", "(no compressor)", amb.T, amb.p, eng.m_a),
        "3": _station(gas, "3", "Intake manifold", amb.T, amb.p, eng.m_a),
        "4": _station(gas, "4", "Exhaust manifold", eng.T4, amb.p, eng.m_e),
        "5": _station(gas, "5", "(no turbine)", eng.T4, amb.p, 0.0),
        "6": _station(gas, "6", "(no wastegate)", eng.T4, amb.p, 0.0),
        "7": _station(gas, "7", "Exhaust exit", eng.T4, amb.p, eng.m_e),
        "c_in": _station(gas, "c_in", "Ram air in", amb.T, amb.p, 0.0),
        "c_out": _station(gas, "c_out", "Ram air out", amb.T, amb.p, 0.0),
    }
    return Solution(inputs=inp, gas=gas, amb=amb, running=True, turbocharged=False, wastegate_opening=1.0,
                    CdA_turbine=0.0, CdA_wastegate=0.0, CdA_leak=0.0, eng=eng, stations=st,
                    residuals={"shaft": 0.0, "mass": 0.0},
                    solver={"method": "explicit (no turbocharger)", "converged": True},
                    control={"mode": "none", "status": "naturally aspirated"},
                    effective={"eta_c": 0.0, "eta_t": 0.0, "eta_m": 0.0, "eps": 0.0, "dp": 0.0})


# ---------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------
def solve_fixed(inp: Inputs, opening: float, method: str = "bracketed", guess=None, xtol: float = 1e-12) -> Solution:
    """Operating point for a given wastegate opening (0 = closed, 1 = fully open)."""
    if not 0.0 <= opening <= 1.0:
        raise ValueError("wastegate opening must be between 0 and 1")
    ctx = _context(inp)
    p2, p4, info = _solve_core(ctx, opening, method, guess, xtol)
    return _assemble(ctx, opening, p2, p4, info)


def solve(inp: Inputs, method: str = "bracketed", xtol: float = 1e-12) -> Solution:
    """Full operating point including the wastegate controller (auto mode)."""
    if not inp.engine_running:
        return _stopped_solution(inp)
    if not inp.turbocharged:
        return _naturally_aspirated(inp)
    if inp.fault == "wastegate_stuck":
        sol = solve_fixed(inp, STUCK_WASTEGATE_OPENING, method, xtol=xtol)
        sol.control = {"mode": inp.wastegate_mode, "status": "stuck", "target_Pa": _target(inp)}
        return sol
    if inp.wastegate_mode == "manual":
        sol = solve_fixed(inp, inp.wastegate_opening, method, xtol=xtol)
        sol.control = {"mode": "manual", "status": "manual", "target_Pa": None}
        return sol
    from turbolab.system.controller import hold_manifold_pressure  # local import avoids a cycle
    return hold_manifold_pressure(inp, _target(inp), method=method, xtol=xtol)


def _target(inp: Inputs) -> float:
    from turbolab.thermo.units import INHG
    return inp.map_target_inHg * INHG


def reference_rated_inputs() -> Inputs:
    """Sea-level ISA, 2500 rpm, 42.0 in. Hg, full rich: the published rated point."""
    return Inputs(altitude_ft=0.0, isa_dev_K=0.0, rpm=TIO540.rated_rpm, phi=CALIBRATION.phi_full_rich,
                  map_target_inHg=TIO540.rated_map_inHg)


__all__ = ["Solution", "Station", "SolverError", "solve", "solve_fixed", "reference_rated_inputs", "psi"]
