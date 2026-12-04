"""Benchmarks against independent data, limiting cases and solver-independence tests.

Every function returns a list of row dictionaries ready for a table.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

from turbolab.devices.compressor import compressor
from turbolab.devices.intercooler import intercooler
from turbolab.devices.turbine import turbine
from turbolab.engine.reference_engine import TIO540
from turbolab.system.config import CALIBRATION, Inputs
from turbolab.system.controller import critical_altitude
from turbolab.system.turbo_system import SolverError, solve, solve_fixed
from turbolab.thermo.atmosphere import isa, isa_ft
from turbolab.thermo.properties import ConstantCpAir, NasaAir, species_cp_molar, species_s0_molar
from turbolab.thermo.units import HP, INHG, K_to_C, K_to_F, kgps_to_gph

# ---------------------------------------------------------------------------------------
# reference data
# ---------------------------------------------------------------------------------------
# Cengel & Boles, Thermodynamics, Table A-17 (ideal-gas properties of air): T [K]: (h [kJ/kg], s° [kJ/kg K])
CENGEL_A17 = {300: (300.19, 1.70203), 400: (400.98, 1.99194), 500: (503.02, 2.21952),
              600: (607.02, 2.40902), 800: (821.95, 2.71787), 1000: (1046.04, 2.96770),
              1200: (1277.79, 3.17888)}
# NIST-JANAF thermochemical tables: species, T [K]: (cp, s°) in J/(mol K)
JANAF = [("N2", 298.15, 29.124, 191.609), ("O2", 298.15, 29.376, 205.147),
         ("Ar", 298.15, 20.786, 154.846), ("N2", 1000.0, 32.698, 228.170),
         ("O2", 1000.0, 34.870, 243.578)]
# ICAO standard atmosphere (pressure altitude ft): (T °C, p in. Hg)
ICAO_FT = {0: (15.0, 29.92), 10_000: (-4.81, 20.58), 20_000: (-24.62, 13.75),
           25_000: (-34.53, 11.10), 30_000: (-44.44, 8.89)}
# Lycoming operator's manual, standard altitude temperatures (°F)
LYCOMING_STD_TEMP_F = {0: 59, 2000: 52, 4000: 45, 6000: 38, 8000: 31, 10000: 23, 12000: 16,
                       14000: 9, 16000: 2, 18000: -5, 20000: -12, 22000: -19, 24000: -27}


def atmosphere_table() -> list[dict]:
    rows = []
    for z, (Tc, p_inhg) in ICAO_FT.items():
        a = isa_ft(z)
        rows.append({"Altitude [ft]": z, "Model T [°C]": K_to_C(a.T), "ICAO T [°C]": Tc,
                     "Model p [in. Hg]": a.p / INHG, "ICAO p [in. Hg]": p_inhg,
                     "p error [%]": (a.p / INHG - p_inhg) / p_inhg * 100})
    a11 = isa(11_000.0)
    rows.append({"Altitude [ft]": 36_089, "Model T [°C]": K_to_C(a11.T), "ICAO T [°C]": -56.5,
                 "Model p [in. Hg]": a11.p / INHG, "ICAO p [in. Hg]": 22_632.06 / INHG,
                 "p error [%]": (a11.p - 22_632.06) / 22_632.06 * 100})
    return rows


def lycoming_temperature_table() -> list[dict]:
    rows = []
    for z, TF in LYCOMING_STD_TEMP_F.items():
        model = K_to_F(isa_ft(z).T)
        rows.append({"Altitude [ft]": z, "Model [°F]": model, "Lycoming [°F]": TF, "Difference [°F]": model - TF})
    return rows


def property_table() -> list[dict]:
    g = NasaAir()
    h300, s300 = g.h(300.0) / 1e3, g.s0(300.0) / 1e3
    rows = []
    for T, (h, s) in CENGEL_A17.items():
        if T == 300:
            continue
        dh_m, dh_t = g.h(T) / 1e3 - h300, h - 300.19
        ds_m, ds_t = g.s0(T) / 1e3 - s300, s - 1.70203
        rows.append({"T [K]": T, "Δh model [kJ/kg]": dh_m, "Δh Table A-17": dh_t,
                     "Δh error [%]": (dh_m - dh_t) / dh_t * 100, "Δs° model [kJ/kg·K]": ds_m,
                     "Δs° Table A-17": ds_t, "Δs° error [%]": (ds_m - ds_t) / ds_t * 100})
    return rows


def janaf_table() -> list[dict]:
    rows = []
    for sp, T, cp, s in JANAF:
        cpm, sm = species_cp_molar(sp, T), species_s0_molar(sp, T)
        rows.append({"Species": sp, "T [K]": T, "cp model": cpm, "cp JANAF": cp,
                     "cp error [%]": (cpm - cp) / cp * 100, "s° model": sm, "s° JANAF": s,
                     "s° error [%]": (sm - s) / s * 100})
    return rows


def hand_calculations() -> list[dict]:
    """Cold-air-standard closed forms (Cengel & Boles, Ch. 7) against the code path."""
    g = ConstantCpAir()
    k = g.cp(300.0) / (g.cp(300.0) - g.R)
    rows = []
    T1, p1, pr, eta = 288.15, 101_325.0, 3.0, 0.72
    T2s_hand = T1 * pr ** ((k - 1) / k)
    T2_hand = T1 + (T2s_hand - T1) / eta
    c = compressor(g, T1, p1, pr * p1, eta, 1.0)
    rows.append({"Case": "Compressor T2s (PR 3, T1 288.15 K)", "Hand [K]": T2s_hand, "Code [K]": c.T2s,
                 "Difference [K]": c.T2s - T2s_hand})
    rows.append({"Case": "Compressor T2 (eta_c 0.72)", "Hand [K]": T2_hand, "Code [K]": c.T2,
                 "Difference [K]": c.T2 - T2_hand})
    T4, p4, er, eta_t = 1100.0, 3.0 * p1, 3.0, 0.70
    T5s_hand = T4 * (1 / er) ** ((k - 1) / k)
    T5_hand = T4 - eta_t * (T4 - T5s_hand)
    t = turbine(g, T4, p4, p4 / er, eta_t, 1.0)
    rows.append({"Case": "Turbine T5s (ER 3, T4 1100 K)", "Hand [K]": T5s_hand, "Code [K]": t.T5s,
                 "Difference [K]": t.T5s - T5s_hand})
    rows.append({"Case": "Turbine T5 (eta_t 0.70)", "Hand [K]": T5_hand, "Code [K]": t.T5,
                 "Difference [K]": t.T5 - T5_hand})
    T2, Tc, eps = 400.0, 288.15, 0.65
    ic = intercooler(g, T2, 3 * p1, 1.0, Tc, 1.5, eps, 0.03)
    T3_hand = T2 - eps * (T2 - Tc)
    rows.append({"Case": "Intercooler T3 (eps 0.65, C_min hot)", "Hand [K]": T3_hand, "Code [K]": ic.T3,
                 "Difference [K]": ic.T3 - T3_hand})
    return rows


def limiting_cases() -> list[dict]:
    rows = []
    base = Inputs()
    s = solve(base.with_(ic_effectiveness=0.0))
    rows.append({"Case": "eps = 0  ->  T3 = T2", "Value": s.stations["3"].T - s.stations["2"].T,
                 "Unit": "K", "Expected": 0.0})
    s = solve(base.with_(ic_effectiveness=1.0, ram_air_ratio=1.5))
    rows.append({"Case": "eps = 1, C_min on charge side  ->  T3 = T_c,in", "Value": s.stations["3"].T - s.T1,
                 "Unit": "K", "Expected": 0.0})
    s = solve(base.with_(eta_c=1.0, eta_t=1.0))
    rows.append({"Case": "eta_c = 1  ->  S_gen,compressor = 0", "Value": s.comp.S_gen, "Unit": "W/K", "Expected": 0.0})
    rows.append({"Case": "eta_t = 1  ->  S_gen,turbine = 0", "Value": s.turb.S_gen, "Unit": "W/K", "Expected": 0.0})
    s = solve(base.with_(intercooler_on=False))
    rows.append({"Case": "Intercooler bypassed  ->  Q_ic = 0", "Value": s.Q_ic, "Unit": "W", "Expected": 0.0})
    return rows


SOLVER_CASES = [
    ("Sea level, rated (auto)", dict()),
    ("10,000 ft, 38 in. Hg", dict(altitude_ft=10_000, map_target_inHg=38.0)),
    ("20,000 ft, ISA+15", dict(altitude_ft=20_000, isa_dev_K=15.0)),
    ("15,000 ft, 2400 rpm, phi 1.2", dict(altitude_ft=15_000, rpm=2400, phi=1.2, map_target_inHg=34.0)),
    ("Manual gate 50 %, 5,000 ft", dict(altitude_ft=5_000, wastegate_mode="manual", wastegate_opening=0.5)),
]


def solver_independence() -> list[dict]:
    """Same operating points with two different algorithms, three tolerances and
    initial guesses up to 30 % away. Reports the largest relative change."""
    rows = []
    for label, kw in SOLVER_CASES:
        inp = Inputs(**kw)
        ref = solve(inp)
        w = ref.wastegate_opening
        variants = []
        p1 = ref.p1
        for xtol in (1e-6, 1e-9, 1e-12):
            for f in (0.95, 1.05, 0.7, 1.3):
                guess = (p1 + f * (ref.stations["2"].p - p1), p1 + (2 - f) * (ref.stations["4"].p - p1))
                try:
                    variants.append(solve_fixed(inp, w, method="hybr", guess=guess, xtol=xtol))
                except SolverError:
                    continue
        keys = {"MAP": lambda s: s.map_Pa, "P_b": lambda s: s.P_b, "W_t": lambda s: s.W_t,
                "T4": lambda s: s.T4, "p4": lambda s: s.stations["4"].p}
        worst = 0.0
        for v in variants:
            for fn in keys.values():
                worst = max(worst, abs(fn(v) - fn(ref)) / abs(fn(ref)))
        rows.append({"Operating point": label, "Reference method": ref.solver["method"],
                     "hybr runs converged": f"{len(variants)}/12",
                     "Max relative difference": worst})
    return rows


def map_for_power(inp: Inputs, power_hp: float) -> float:
    """Manifold-pressure target [in. Hg] that gives the requested brake power.

    The bracket is the controllable range at this altitude: from the full-open
    wastegate manifold pressure to the lower of the closed-gate value and 42 in. Hg."""
    lo = solve_fixed(inp, 1.0).map_Pa / INHG + 1e-3
    hi = min(solve_fixed(inp, 0.0).map_Pa / INHG, TIO540.rated_map_inHg) - 1e-3

    def f(m):
        return solve(inp.with_(map_target_inHg=m)).P_b / HP - power_hp
    return brentq(f, lo, hi, xtol=1e-6)


def tit_peak_offset_phi(inp: Inputs, below_peak_F: float) -> float:
    """Rich-side equivalence ratio whose TIT is ``below_peak_F`` under peak (phi = 1)."""
    peak = solve(inp.with_(phi=1.0)).T4
    target = peak - below_peak_F * 5.0 / 9.0
    return brentq(lambda ph: solve(inp.with_(phi=ph)).T4 - target, 1.0, 1.69, xtol=1e-6)


CRUISE_ALT_FT = 10_000.0  # cruise points are evaluated where the wastegate has authority over MAP


def manufacturer_comparison() -> list[dict]:
    rows = []
    rated = solve(Inputs())
    rows.append({"Quantity": "Rated power at 42.0 in. Hg, 2500 rpm, SL", "Lycoming": "350 hp",
                 "Model": f"{rated.P_b / HP:.1f} hp", "Role": "calibration target"})
    bsfc = rated.eng.bsfc / 0.45359237 * HP * 3600
    rows.append({"Quantity": "BSFC full rich at rated power", "Lycoming": "0.65 lb/hp·h",
                 "Model": f"{bsfc:.3f} lb/hp·h", "Role": "calibration target"})
    rows.append({"Quantity": "Fuel flow at rated power", "Lycoming": "38.5 gal/h (table)",
                 "Model": f"{kgps_to_gph(rated.m_f):.1f} gal/h", "Role": "prediction (6.0 lb/gal)"})
    ca = critical_altitude(Inputs())
    rows.append({"Quantity": "Critical altitude, 42.0 in. Hg", "Lycoming": "20,600 ft (Fig. 3-2)",
                 "Model": f"{ca['value_ft']:,.0f} ft", "Role": "calibration target"})
    s25 = solve(Inputs(altitude_ft=25_000))
    rows.append({"Quantity": "Max MAP at 25,000 ft, full rich", "Lycoming": "35.0 in. Hg (Fig. 3-2)",
                 "Model": f"{s25.map_Pa / INHG:.1f} in. Hg", "Role": "prediction"})
    rows.append({"Quantity": "Peak TIT at rated MAP", "Lycoming": "≤ 1,750 °F",
                 "Model": f"{K_to_F(solve(Inputs(phi=1.0)).T4):,.0f} °F", "Role": "calibration target"})
    # cruise points: best power = 125 F rich of peak; economy = peak TIT
    perf = Inputs(rpm=2400.0, altitude_ft=CRUISE_ALT_FT)
    phi_bp = tit_peak_offset_phi(perf, TIO540.best_power_rich_of_peak_F)
    m = map_for_power(perf.with_(phi=phi_bp), 260.0)
    s = solve(perf.with_(phi=phi_bp, map_target_inHg=m))
    rows.append({"Quantity": "Fuel flow, 260 hp at 2400 rpm, 10,000 ft (best power, 125 °F ROP)", "Lycoming": "22.0 gal/h",
                 "Model": f"{kgps_to_gph(s.m_f):.1f} gal/h at {m:.1f} in. Hg, phi {phi_bp:.2f}",
                 "Role": "prediction"})
    eco = Inputs(rpm=2200.0, phi=1.0, altitude_ft=CRUISE_ALT_FT)
    m = map_for_power(eco, 210.0)
    s = solve(eco.with_(map_target_inHg=m))
    rows.append({"Quantity": "Fuel flow, 210 hp at 2200 rpm, 10,000 ft (peak TIT)", "Lycoming": "15.0 gal/h",
                 "Model": f"{kgps_to_gph(s.m_f):.1f} gal/h at {m:.1f} in. Hg", "Role": "prediction"})
    return rows


def calibration_summary() -> dict:
    c = CALIBRATION
    return {"eta_b": c.eta_b, "x_exh": c.x_exh, "k_rich": c.k_rich, "phi_full_rich": c.phi_full_rich,
            "CdA_turbine [m^2]": c.CdA_turbine, "A/F full rich": 1.0 / (c.phi_full_rich * 0.0661),
            "turbine equivalent diameter [mm]": math.sqrt(4 * c.CdA_turbine / math.pi) * 1e3}


def conservation_survey() -> tuple[list[dict], dict]:
    """Run every conservation and second-law check over a grid of operating points.

    Grid: altitude 0-25,000 ft (6 values) x ISA deviation -20, 0, +20 C x mixture
    (peak TIT, phi 1.3, full rich) x property model (variable and constant cp), with the
    automatic controller at 42.0 in. Hg; 108 operating points. Returns one row per
    check (worst residual over the grid) and a summary.
    """
    from turbolab.validation.checks import run_checks
    worst: dict[tuple[str, str], float] = {}
    min_sgen = float("inf")
    n_points = n_checks = n_failed = 0
    for model in ("nasa", "constant"):
        for z in (0.0, 5_000.0, 10_000.0, 15_000.0, 20_000.0, 25_000.0):
            for dT in (-20.0, 0.0, 20.0):
                for phi in (1.0, 1.3, CALIBRATION.phi_full_rich):
                    s = solve(Inputs(altitude_ft=z, isa_dev_K=dT, phi=phi, property_model=model))
                    n_points += 1
                    for c in run_checks(s):
                        n_checks += 1
                        n_failed += 0 if c.passed else 1
                        if c.group == "2nd law":
                            min_sgen = min(min_sgen, c.residual)
                            key = (c.group, "S_gen >= 0, every device (min S_gen / (m_a cp1), dimensionless)")
                            worst[key] = min(worst.get(key, float("inf")), c.residual)
                        else:
                            key = (c.group, c.name)
                            worst[key] = max(worst.get(key, 0.0), abs(c.residual))
    rows = [{"Group": g, "Check": n, "Worst over grid": v} for (g, n), v in worst.items()]
    summary = {"operating points": n_points, "checks evaluated": n_checks, "checks failed": n_failed,
               "smallest S_gen (scaled)": min_sgen}
    return rows, summary
