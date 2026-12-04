"""Calibration of the engine boundary model and turbine size to published data.

Run:  python -m turbolab.engine.calibrate

Targets (Lycoming TIO-540-AE2A operator's manual, see reference_engine.py), all at
the rated point (sea level ISA, 2500 rpm, 42.0 in. Hg, full rich) unless noted:

  (a) peak TIT (phi = 1) at the rated point equals the 1750 °F TIT limit
      (the manual limits best-economy leaning by "peak TIT or 1750 °F, whichever
      occurs first", i.e. peak TIT reaches the limit at high power)          -> x_exh
  (b) BSFC = 0.65 lb/(hp h) at 350 hp (Figure 3-2 label, full rich)         -> phi_full_rich
  (c) full-rich TIT = peak TIT - 350 °F (Figure 3-1, representative)        -> k_rich
  (d) critical altitude for 42.0 in. Hg with the wastegate closed = 20,600 ft
      (knee of Figure 3-2), with the effective turbine efficiency 0.40       -> CdA_turbine
      (see the note on effective turbine efficiency in system/config.py)
  (e) brake power = 350 hp at the rated point                              -> eta_b

Because the controller holds MAP = 42.0 in. Hg at the rated point, p2, T2 and T3
there do not depend on the turbine size, so (a)-(c) are solved first, then (d),
then (e). Each step is a one-dimensional root solve; no iteration is needed.
"""

from __future__ import annotations

from dataclasses import replace

from scipy.optimize import brentq

from turbolab.devices.compressor import compressor
from turbolab.devices.intercooler import intercooler
from turbolab.engine.engine_model import engine_airflow, exhaust_temperature
from turbolab.engine.fuel import FAR_STOICH, LHV_AVGAS
from turbolab.engine.reference_engine import TIO540
from turbolab.thermo.atmosphere import isa_ft
from turbolab.thermo.properties import get_gas
from turbolab.thermo.units import F_to_K, HP, INHG, LB
from turbolab.system.config import CALIBRATION, Calibration, Inputs, engine_params


def rated_inlet_state(inp: Inputs):
    """T3, p3 and m_a at the rated point (MAP fixed at 42.0 in. Hg)."""
    gas = get_gas(inp.property_model)
    amb = isa_ft(0.0, 0.0)
    p3 = TIO540.rated_map_Pa
    p2 = p3 / (1.0 - inp.ic_dp_frac)
    comp = compressor(gas, amb.T, amb.p, p2, inp.eta_c, 1.0)
    ic = intercooler(gas, comp.T2, p2, 1.0, amb.T, inp.ram_air_ratio, inp.ic_effectiveness, inp.ic_dp_frac)
    params = engine_params(CALIBRATION, eta_v=inp.eta_v)
    _, _, m_a = engine_airflow(gas, params, ic.p3, ic.T3, TIO540.rated_rpm)
    return gas, amb, ic.T3, ic.p3, m_a


def calibrate(verbose: bool = True) -> Calibration:
    from turbolab.system.controller import closed_wastegate_map
    from turbolab.system.turbo_system import SolverError, solve

    base = Inputs()
    gas, amb, T3, p3, m_a = rated_inlet_state(base)
    T_ref = amb.T

    # (a) x_exh from peak TIT = 1750 F
    T4_peak = F_to_K(TIO540.max_tit_F)
    h0 = gas.h(T_ref)
    x_exh = ((1.0 + FAR_STOICH) * (gas.h(T4_peak) - h0) - (gas.h(T3) - h0)) / (FAR_STOICH * LHV_AVGAS)

    # (b) full-rich equivalence ratio from BSFC at rated power
    m_f = TIO540.rated_bsfc_lb_hp_h * LB / 3600.0 * TIO540.rated_power_hp  # kg/s
    phi_fr = m_f / (m_a * FAR_STOICH)

    # (c) k_rich: TIT(full rich) = peak - 350 F  (temperature differences: 1 F = 5/9 K)
    T4_fr_target = T4_peak - TIO540.full_rich_below_peak_F * 5.0 / 9.0

    def tit_rich(k: float) -> float:
        p = replace(engine_params(CALIBRATION, eta_v=base.eta_v), x_exh=x_exh, k_rich=k)
        return exhaust_temperature(gas, p, T3, phi_fr, T_ref) - T4_fr_target

    k_rich = brentq(tit_rich, 0.0, 1.0 / (phi_fr - 1.0) * 0.95, xtol=1e-12)

    cal = replace(CALIBRATION, x_exh=x_exh, phi_full_rich=phi_fr, k_rich=k_rich)

    # (d) turbine effective area from the critical altitude
    def map_at_crit(CdA: float) -> float:
        c = replace(cal, CdA_turbine=CdA)
        inp = base.with_(phi=phi_fr, calibration=c)
        try:
            return closed_wastegate_map(inp, TIO540.critical_altitude_ft) - TIO540.rated_map_Pa
        except SolverError:  # runaway: boost far above the target
            return 1e6

    CdA_t = brentq(map_at_crit, 4e-4, 6e-3, xtol=1e-12, rtol=1e-12)
    cal = replace(cal, CdA_turbine=CdA_t)

    # (e) eta_b from rated power (includes the pumping penalty at the rated point)
    rated = solve(base.with_(phi=phi_fr, calibration=cal))
    eng = rated.eng
    eta_b = (TIO540.rated_power_W + eng.W_pump) / eng.Q_rel
    cal = replace(cal, eta_b=eta_b)

    if verbose:
        check = solve(base.with_(phi=phi_fr, calibration=cal))
        print(f"T3 at rated point        {T3:.3f} K, p3 {p3 / INHG:.3f} inHg, m_a {m_a:.5f} kg/s")
        print(f"x_exh  = {x_exh:.6f}")
        print(f"phi_FR = {phi_fr:.6f}  (A/F = {1 / (phi_fr * FAR_STOICH):.3f})")
        print(f"k_rich = {k_rich:.6f}")
        print(f"CdA_t  = {CdA_t:.6e} m^2")
        print(f"eta_b  = {eta_b:.6f}")
        print(f"check: P_b = {check.P_b / HP:.4f} hp, MAP = {check.map_Pa / INHG:.4f} inHg, "
              f"wastegate = {check.wastegate_opening:.4f}, TIT = {check.T4:.2f} K")
    return cal


if __name__ == "__main__":
    calibrate()
