"""Theory & Validation: system description, every governing equation, assumptions,
numerical methods, live conservation checks, benchmarks and calibration."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import streamlit as st

from turbolab.engine.fuel import FAR_STOICH, LHV_AVGAS
from turbolab.engine.reference_engine import SOURCE, TIO540
from turbolab.system.config import (CALIBRATION, DEFAULT_ETA_C, DEFAULT_ETA_M, DEFAULT_ETA_T, DEFAULT_ETA_V,
                                    DEFAULT_IC_DP, DEFAULT_IC_EPS, DEFAULT_RAM_RATIO, WASTEGATE_AREA_RATIO, Inputs)
from turbolab.ui import style
from turbolab.ui.state import critical_altitude_cached, inputs_from, persist, solve_cached
from turbolab.validation import benchmarks as B
from turbolab.validation.checks import all_passed, run_checks, worst_residual


@lru_cache(maxsize=1)
def _bench():
    return {
        "atm": B.atmosphere_table(), "lyc": B.lycoming_temperature_table(), "prop": B.property_table(),
        "janaf": B.janaf_table(), "hand": B.hand_calculations(), "limit": B.limiting_cases(),
        "solver": B.solver_independence(),
    }


@lru_cache(maxsize=1)
def _survey():
    return B.conservation_survey()


@lru_cache(maxsize=1)
def _manufacturer():
    return B.manufacturer_comparison(), B.calibration_summary()


def _df(rows, fmt: str = "%.4g"):
    df = pd.DataFrame(rows)
    cfg = {c: st.column_config.NumberColumn(format=fmt) for c in df.columns if pd.api.types.is_float_dtype(df[c])}
    st.dataframe(df, hide_index=True, column_config=cfg)


def render() -> None:
    style.inject(260.0, 1000.0)
    st.markdown("## Theory & Validation")
    st.caption("The physics behind every number in the lab, how the equations are solved, and the evidence that the "
               "solution is right.")
    tabs = st.tabs([":material/account_tree: System", ":material/function: Equations", ":material/rule: Assumptions",
                    ":material/calculate: Numerical methods", ":material/verified: Validation",
                    ":material/tune: Calibration", ":material/menu_book: Sources"])
    with tabs[0]:
        _system()
    with tabs[1]:
        _equations()
    with tabs[2]:
        _assumptions()
    with tabs[3]:
        _numerics()
    with tabs[4]:
        _validation()
    with tabs[5]:
        _calibration()
    with tabs[6]:
        _sources()


# ---------------------------------------------------------------------------------------
def _system() -> None:
    st.markdown(f"""
The laboratory models the turbocharging loop of a **{TIO540.name}**, a {TIO540.displacement_in3} in³ flat-six aircraft
engine rated at {TIO540.rated_power_hp:.0f} hp at {TIO540.rated_rpm:.0f} rpm and {TIO540.rated_map_inHg} in. Hg manifold
pressure. Three steady-state, steady-flow (SSSF) devices form the system: the **compressor**, the **intercooler** and the
**turbine**. They are coupled by the turbocharger shaft (a power balance) and by the mass flow they share. The
**wastegate** (a throttling valve) and the **tailpipe junction** (an adiabatic mixer) are supporting flow elements. The
piston **engine** is a boundary-condition sub-model: it draws air from station 3 and delivers exhaust to station 4.

Closing the wastegate sends more exhaust through the turbine, raising the turbine power, the compressor pressure ratio
and the manifold pressure. The **critical altitude** is the highest altitude at which the target manifold pressure can
still be held with the wastegate fully closed.
""")
    st.dataframe(pd.DataFrame([
        ("1", "Ambient air, compressor inlet", "ISA at the pressure altitude, plus the ISA deviation"),
        ("2", "Compressor discharge", "p₂ is an unknown of the system solve"),
        ("3", "Intake manifold (MAP)", "Intercooler exit; the charge the cylinders breathe"),
        ("4", "Exhaust manifold, turbine inlet (TIT)", "p₄ is the second unknown; T₄ from the engine first law"),
        ("5", "Turbine exit", "p₅ = p₁"),
        ("6", "Wastegate exit", "p₆ = p₁, h₆ = h₄"),
        ("7", "Tailpipe", "Adiabatic mixing of 5 and 6 at p₁"),
        ("c, c′", "Ram air in and out of the intercooler", "Enters at T₁; carries Q̇_ic overboard"),
    ], columns=["Station", "Location", "How it is fixed"]), hide_index=True)
    st.markdown("""
**Unknowns and equations.** For a given flight condition, engine speed, mixture and wastegate opening, the loop has two
unknowns, the compressor delivery pressure p₂ and the exhaust manifold pressure p₄, and two equations: the shaft power
balance η_m Ẇ_t = Ẇ_c and the exhaust mass balance ṁ_t + ṁ_wg = ṁ_e. Every other quantity follows explicitly. With the
automatic controller, the wastegate opening becomes a third unknown, fixed by the condition p₃ = target.
""")


def _equations() -> None:
    st.markdown("Every equation below is implemented exactly as written; the module that implements it is named.")
    with st.expander("Steady-flow energy and entropy balances (all devices)", expanded=True):
        st.latex(r"\dot Q - \dot W = \dot m\,(h_{out} - h_{in}) \qquad (\Delta ke = \Delta pe = 0)")
        st.latex(r"\dot S_{gen} = \sum \dot m_{out}s_{out} - \sum \dot m_{in}s_{in} - \sum \frac{\dot Q_k}{T_k} \;\ge\; 0"
                 r"\qquad \dot X_{dest} = T_0\,\dot S_{gen}")
    with st.expander("Ideal-gas properties of air (thermo/properties.py)"):
        st.latex(r"h = h(T),\qquad s(T,p) = s^\circ(T) - R\ln\frac{p}{p_{ref}},\qquad p_{ref} = 1\ \mathrm{bar}")
        st.latex(r"\frac{c_p}{R_u} = a_1 + a_2T + a_3T^2 + a_4T^3 + a_5T^4")
        st.latex(r"\frac{h}{R_uT} = a_1 + \frac{a_2T}{2} + \frac{a_3T^2}{3} + \frac{a_4T^3}{4} + \frac{a_5T^4}{5} + \frac{a_6}{T}")
        st.latex(r"\frac{s^\circ}{R_u} = a_1\ln T + a_2T + \frac{a_3T^2}{2} + \frac{a_4T^3}{3} + \frac{a_5T^4}{4} + a_7")
        st.markdown("NASA 7-coefficient polynomials for N₂, O₂ and Ar, mole-weighted for dry air (0.7812 / 0.2096 / "
                    "0.0092; M = 28.9586 g/mol, R = 287.12 J/(kg·K)). Isentropic states: s°(T₂ₛ) = s°(T₁) + R ln(p₂/p₁). "
                    "The cold-air-standard option uses cₚ = 1.005 kJ/(kg·K), R = 0.287 kJ/(kg·K), k = 1.4.")
    with st.expander("Standard atmosphere (thermo/atmosphere.py)"):
        st.latex(r"T_1 = T_{SL} - Lz + \Delta T_{ISA},\qquad p_1 = p_{SL}\left(\frac{T_{SL}-Lz}{T_{SL}}\right)^{g_0/(RL)},"
                 r"\qquad \rho_1 = \frac{p_1}{RT_1}")
        st.markdown("T_SL = 288.15 K, p_SL = 101.325 kPa, L = 0.0065 K/m, g₀/(RL) = 5.25588; valid to 11 km (36,089 ft). "
                    "The ISA deviation changes temperature and density, not pressure.")
    with st.expander("Compressor, 1 → 2 (devices/compressor.py)"):
        st.latex(r"s^\circ(T_{2s}) = s^\circ(T_1) + R\ln\frac{p_2}{p_1}")
        st.latex(r"h_2 = h_1 + \frac{h_{2s}-h_1}{\eta_c},\qquad \dot W_c = \dot m_a\,(h_2 - h_1)")
        st.latex(r"\dot S_{gen,c} = \dot m_a\left[s^\circ(T_2) - s^\circ(T_1) - R\ln\frac{p_2}{p_1}\right]")
    with st.expander("Intercooler, 2 → 3, ε-NTU form (devices/intercooler.py)"):
        st.latex(r"\dot Q_{max} = \min(\dot m_a, \dot m_c)\,\left[h(T_2) - h(T_{c,in})\right],\qquad \dot Q_{ic} = \varepsilon\,\dot Q_{max}")
        st.latex(r"h_3 = h_2 - \frac{\dot Q_{ic}}{\dot m_a},\qquad p_3 = p_2(1-\Delta p),\qquad "
                 r"h_{c,out} = h(T_{c,in}) + \frac{\dot Q_{ic}}{\dot m_c},\qquad T_{c,in} = T_1")
        st.latex(r"\dot S_{gen,ic} = \dot m_a\left[s^\circ(T_3)-s^\circ(T_2)-R\ln\frac{p_3}{p_2}\right]"
                 r" + \dot m_c\left[s^\circ(T_{c,out})-s^\circ(T_{c,in})\right]")
        st.markdown("Both streams are air, so the stream with the smaller mass flow is C_min; written with enthalpies "
                    "the expression is exact for variable cₚ and reduces to Q̇ = ε C_min (T₂ − T_c,in) for constant cₚ.")
    with st.expander("Engine boundary model, 3 → 4 (engine/engine_model.py)"):
        st.latex(r"\dot V = \frac{V_d N}{120},\qquad \rho_3 = \frac{p_3}{RT_3},\qquad \dot m_a = \eta_v\,\rho_3\,\dot V")
        st.latex(r"FAR = \phi\,FAR_{st},\qquad \dot m_f = FAR\,\dot m_a,\qquad \dot m_e = \dot m_a + \dot m_f")
        st.latex(r"\dot Q_{rel} = \eta_{comb}\,\dot m_f\,LHV,\qquad \eta_{comb} = \min(1,\,1/\phi)")
        st.latex(r"\dot W_{pump} = (p_4 - p_3)\,\dot V,\qquad P_b = \eta_b\,\dot Q_{rel} - \dot W_{pump}")
        st.latex(r"\dot m_e\left[h(T_4) - h(T_0)\right] = \dot m_a\left[h(T_3) - h(T_0)\right] + x(\phi)\,\dot Q_{rel},"
                 r"\qquad x(\phi) = \begin{cases} x_0 & \phi \le 1 \\ x_0\,[1 - k_{rich}(\phi-1)] & \phi > 1\end{cases}")
        st.latex(r"\dot Q_{loss} = (1 - \eta_b - x)\,\dot Q_{rel} + \dot W_{pump},\qquad "
                 r"BSFC = \frac{\dot m_f}{P_b},\qquad \eta_{b,th} = \frac{P_b}{\dot m_f\,LHV}")
        st.markdown(f"Four-stroke (one intake stroke per two revolutions, N in rpm). Fuel 100LL: LHV = "
                    f"{LHV_AVGAS / 1e6:.1f} MJ/kg (ASTM D910 minimum); stoichiometry from the iso-octane surrogate "
                    f"C₈H₁₈ + 12.5 O₂ → 8 CO₂ + 9 H₂O, FAR_st = M_fuel/[(12.5/x_O₂) M_air] = {FAR_STOICH:.5f} "
                    f"(A/F = {1 / FAR_STOICH:.2f}). Rich of stoichiometric the oxygen limits the energy released. "
                    "The factor x(φ) (floored at 0.05) is the exhaust share of the released energy; its rich-side "
                    "slope represents the cooling effect of excess fuel. T₀ = T₁, and fuel enters at T₀.")
    with st.expander("Compressible flow through the turbine nozzle and the wastegate (devices/restriction.py)"):
        st.latex(r"\dot m = \frac{C_dA\;p_4}{\sqrt{RT_4}}\;\Psi(r),\qquad r = \frac{p_1}{p_4}")
        st.latex(r"\Psi(r) = \sqrt{\frac{2\gamma}{\gamma-1}\left(r^{2/\gamma} - r^{(\gamma+1)/\gamma}\right)},\qquad "
                 r"r^* = \left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}")
        st.latex(r"r \le r^*:\quad \Psi = \Psi(r^*) = \sqrt{\gamma}\left(\frac{2}{\gamma+1}\right)^{(\gamma+1)/(2(\gamma-1))}"
                 r"\quad\text{(choked)}")
        st.latex(r"C_dA_{wg} = C_dA_{wg,max}\,(1-\cos\theta),\qquad \theta = 90^\circ\times\text{opening}")
        st.markdown(f"γ is evaluated at T₄. The full-open wastegate area is {WASTEGATE_AREA_RATIO} × the turbine's "
                    "effective area (the butterfly's projected open area gives 1 − cos θ).")
    with st.expander("Turbine, 4 → 5 (devices/turbine.py)"):
        st.latex(r"s^\circ(T_{5s}) = s^\circ(T_4) - R\ln\frac{p_4}{p_5},\qquad h_5 = h_4 - \eta_t\,(h_4 - h_{5s}),"
                 r"\qquad \dot W_t = \dot m_t\,(h_4 - h_5)")
        st.latex(r"\dot S_{gen,t} = \dot m_t\left[s^\circ(T_5) - s^\circ(T_4) - R\ln\frac{p_5}{p_4}\right]")
    with st.expander("Wastegate 4 → 6 and tailpipe mixer 5 + 6 → 7 (devices/wastegate.py, mixer.py)"):
        st.latex(r"h_6 = h_4 \;\Rightarrow\; T_6 = T_4,\qquad \dot S_{gen,wg} = \dot m_{wg}\,R\ln\frac{p_4}{p_6}")
        st.latex(r"\dot m_e\,h_7 = \dot m_t\,h_5 + \dot m_{wg}\,h_6,\qquad "
                 r"\dot S_{gen,mix} = \dot m_t[s^\circ(T_7)-s^\circ(T_5)] + \dot m_{wg}[s^\circ(T_7)-s^\circ(T_6)]")
    with st.expander("Coupling, overall performance and system balances (system/turbo_system.py)", expanded=True):
        st.latex(r"\text{shaft:}\quad \eta_m\,\dot W_t = \dot W_c \qquad\qquad "
                 r"\text{exhaust mass:}\quad \dot m_t(p_4) + \dot m_{wg}(p_4) = \dot m_e(p_2)")
        st.latex(r"\eta_{TC} = \frac{\dot m_a\,(h_{2s}-h_1)}{\dot m_t\,(h_4 - h_{5s})} = \eta_c\,\eta_t\,\eta_m")
        st.latex(r"\dot m_a h_1 + \dot m_e h_4 = \dot m_a h_3 + \dot m_e h_7 + \dot Q_{ic} + (1-\eta_m)\dot W_t"
                 r"\qquad\text{(turbocharger control volume)}")
        st.latex(r"\dot m_f\,LHV = P_b + \dot Q_{loss} + \dot Q_{unburned} + \dot Q_{ic} + (1-\eta_m)\dot W_t + "
                 r"\dot m_e\,(h_7 - h_0)\qquad\text{(whole system)}")


def _assumptions() -> None:
    items = [
        "**Steady state** for every device. A climb is quasi-steady: a sequence of steady operating points. "
        "Turbocharger spool-up (rotor inertia) and manifold filling are excluded.",
        "**Air is an ideal gas** (fixed N₂–O₂–Ar mixture) with temperature-dependent specific heats from NASA "
        "polynomials; a constant-cₚ cold-air-standard mode is kept for comparison (Investigation 6).",
        "**Exhaust gas uses air properties.** Its mass flow includes the fuel (ṁ_e = ṁ_a + ṁ_f); its composition "
        "and heat capacity are those of air.",
        "**Compressor and turbine are adiabatic**; kinetic and potential energy changes are negligible everywhere.",
        f"**Constant component efficiencies** η_c = {DEFAULT_ETA_C}, η_m = {DEFAULT_ETA_M} and an *effective* turbine "
        f"efficiency η_t = {DEFAULT_ETA_T} (defaults, all adjustable). The effective η_t absorbs the heat lost from the "
        "exhaust manifold before the turbine and the pulsating exhaust flow, which the steady model does not "
        "represent (see Calibration). No compressor map: a pressure ratio above 3.25 is flagged instead.",
        f"**Intercooler**: constant effectiveness (default {DEFAULT_IC_EPS}), fixed fractional pressure drop (default "
        f"{100 * DEFAULT_IC_DP:.0f} %), ram-air mass flow a fixed multiple of the charge flow (default "
        f"{DEFAULT_RAM_RATIO}); ram air enters at the ambient static temperature T₁ and its pressure drop is neglected.",
        "**Wide-open throttle**; the turbine and the wastegate exhaust to ambient static pressure (p₅ = p₆ = p₇ = p₁); "
        "tailpipe losses are neglected.",
        f"**Engine**: constant volumetric efficiency (default η_v = {DEFAULT_ETA_V}) and constant brake efficiency "
        f"relative to the energy released (η_b = {CALIBRATION.eta_b:.4f}, calibrated); the mixture is set by the "
        "equivalence ratio; rich of stoichiometric the oxygen limits the energy released; the exhaust share of the "
        "released energy x(φ) is calibrated to published data. Friction is not modeled separately.",
        "**One equivalent turbocharger.** The real engine has two turbochargers and two intercoolers, one per "
        "cylinder bank; they are lumped into one with the combined flow area.",
        "**Nozzle flow**: the turbine and the wastegate are isentropic nozzles with a discharge coefficient folded into "
        "an effective area; γ is constant through each expansion (evaluated at T₄).",
        "**No leakage**, except the exhaust-leak fault of the Troubleshooter mission.",
    ]
    for i, t in enumerate(items, 1):
        st.markdown(f"{i}. {t}")


def _numerics() -> None:
    st.markdown("""
**System solve (bracketed, default).** For a trial p₂ the exhaust mass balance is solved exactly for p₄: explicitly
when the turbine nozzle is choked, otherwise by Brent's method (the restriction flow rises monotonically with p₄). That
leaves one scaled residual, g(p₂) = (η_m Ẇ_t − Ẇ_c)/(ṁ_a cₚ₁ T₁). It is evaluated on 33 logarithmically spaced pressure
ratios from 1 to 10; the highest sign change from + to − (the stable, spooled-up operating point) is refined by
Brent's method (x-tolerance 1e-9 Pa, relative tolerance 1e-14). g(p₁) > 0 always, so a bracket exists whenever a
solution exists. *Why a scan:* with constant efficiencies the shaft balance can have a second, low-boost root; a
Newton-type method would converge to whichever root is nearest its guess. If no stable root exists below a pressure
ratio of 10 the turbocharger "runs away" and the app reports that no steady state exists.

**Cross-check (hybr).** `scipy.optimize.root` (Powell hybrid method) on x = [ln(p₂/p₁), ln(p₄/p₁)] with the residuals
r₁ = (η_m Ẇ_t − Ẇ_c)/(ṁ_a cₚ₁ T₁) and r₂ = (ṁ_t + ṁ_wg − ṁ_e)/ṁ_e. It is used only to show solver independence.

**Property inversion.** T from h and T from s° by Newton iteration (dh/dT = cₚ, ds°/dT = cₚ/T) with a bracketed Brent
fallback, tolerance 1e-10.

**Automatic wastegate controller.** At p₃ = target the compressor side is known (p₂ = p₃/(1 − Δp)), the shaft balance
alone gives p₄ (the turbine flow does not depend on the gate), and the exhaust mass balance then gives the wastegate
area, so the opening follows in closed form: opening = (2/π) arccos(1 − A_wg/A_wg,max). The full solver is then run at
that opening and the result is accepted only if it reproduces the target to 1e-7 (it lies on the selected branch);
otherwise a nested Brent search on the opening is used. Target out of reach with the gate closed → "above critical
altitude"; MAP above target with the gate fully open → "overboost".

**Critical altitude.** Brent's method on altitude for p₃(closed gate, z) − p₃,target = 0 on 0–36,000 ft, tolerance
0.01 ft.

**Sweeps.** Every point is an independent steady solution. The bracketed solver is global (it needs no initial guess),
so results do not depend on the order of the points and no continuation is needed; points without a steady solution are
reported, never silently dropped.

**Solver-setting independence.** The same operating points are re-solved with the hybr method at three tolerances
(1e-6, 1e-9, 1e-12) and initial guesses up to 30 % away; see Validation.
""")


def _validation() -> None:
    st.markdown("#### Live checks at the current Free Play operating point")
    sol, err = solve_cached(inputs_from(dict(persist("lab"))))
    if err:
        st.error(err)
    elif not sol.running:
        st.info("The Free Play engine is stopped: no flows to check.")
    else:
        checks = run_checks(sol)
        st.markdown(f"{'✅ All' if all_passed(checks) else '❌ Not all'} {len(checks)} checks pass · worst balance "
                    f"residual {worst_residual(checks):.1e} (tolerance 1e-8)")
        _df([{"Group": c.group, "Check": c.name, "Residual": c.residual, "Criterion": c.criterion,
              "Pass": "✅" if c.passed else "❌"} for c in checks], "%.2e")
        st.caption("Each balance is recomputed from the station temperatures through h(T), not copied from the solver. "
                   "Residuals are relative to a reference power or flow; second-law entries are Ṡ_gen/(ṁ_a cₚ₁).")
    st.markdown("#### Conservation over 108 operating points")
    with st.spinner("Solving 108 operating points..."):
        rows, summary = _survey()
    st.markdown(f"Altitude 0–25,000 ft × ISA −20/0/+20 °C × mixture (peak TIT, φ = 1.3, full rich) × both property "
                f"models, controller at 42 in. Hg: **{summary['checks evaluated']:,} checks, "
                f"{summary['checks failed']} failed**. Smallest scaled entropy generation: "
                f"{summary['smallest S_gen (scaled)']:.2e} (zero only for the mixer when the wastegate is shut and "
                "nothing is mixed).")
    _df(rows, "%.2e")
    b = _bench()
    st.markdown("#### Standard atmosphere vs ICAO tables")
    _df(b["atm"], "%.3f")
    with st.expander("Model ISA temperature vs the Lycoming manual's standard-altitude table"):
        _df(b["lyc"], "%.1f")
    st.markdown("#### Air properties vs Çengel & Boles Table A-17 (differences from 300 K)")
    _df(b["prop"], "%.4f")
    st.markdown("#### Species data vs NIST-JANAF")
    _df(b["janaf"], "%.3f")
    st.markdown("#### Hand calculations (cold-air standard closed forms vs the code path)")
    _df(b["hand"], "%.6f")
    st.markdown("#### Limiting cases")
    _df(b["limit"], "%.3e")
    st.markdown("#### Solver-setting independence")
    _df(b["solver"], "%.2e")
    st.caption("Twelve hybr runs per point (three tolerances × four initial guesses) against the bracketed reference; "
               "largest relative change in MAP, brake power, turbine power, T₄ and p₄.")


def _calibration() -> None:
    with st.spinner("Computing the manufacturer comparison..."):
        rows, cal = _manufacturer()
        hot = {dt: critical_altitude_cached(Inputs(isa_dev_K=dt)).get("value_ft") for dt in (0.0, 10.0, 20.0)}
        rated, _ = solve_cached(Inputs())
    hot_txt = {dt: (f"{v:,.0f} ft" if v is not None else "not found") for dt, v in hot.items()}
    st.markdown("#### Model vs Lycoming TIO-540-AE2A published data")
    _df(rows)
    st.markdown("#### Calibrated constants")
    st.markdown(f"""
| Constant | Value | Fixed by |
|---|---|---|
| x₀, exhaust share of released energy (φ ≤ 1) | {cal['x_exh']:.4f} | peak TIT = 1,750 °F at the rated point |
| φ full rich | {cal['phi_full_rich']:.4f} (A/F {cal['A/F full rich']:.2f}) | BSFC = 0.65 lb/(hp·h) at 350 hp |
| k_rich | {cal['k_rich']:.4f} | full-rich TIT 350 °F below peak (Figure 3-1) |
| C_dA turbine (both turbines) | {cal['CdA_turbine [m^2]'] * 1e4:.3f} cm² (equivalent diameter {cal['turbine equivalent diameter [mm]']:.1f} mm) | critical altitude 20,600 ft at 42.0 in. Hg |
| η_b | {cal['eta_b']:.4f} | 350 hp at the rated point |
""")
    st.markdown(f"""
**Why the turbine efficiency is an effective value.** Rig efficiencies of small radial turbines are about 0.65–0.75. With
such values this steady, lumped model produces more turbine power than the installed system: the closed-gate manifold
pressure keeps rising with altitude and no critical altitude exists. Real installations lose exhaust heat before the
turbine and see a pulsating flow, neither of which is modeled. An effective η_t = {DEFAULT_ETA_T}, with the calibrated
turbine area, reproduces the published critical altitude with an exhaust back-pressure of 1.08–1.17 times the manifold
pressure.

**Known limitations (stated, not hidden).**
- Above the critical altitude the closed-gate manifold pressure falls more slowly than the published schedule
  (38.9 vs 35.0 in. Hg at 25,000 ft): no compressor map, constant efficiencies.
- With a constant brake efficiency and no separate friction model, BSFC at peak TIT (about 0.38 lb/(hp·h)) is optimistic
  compared with the published economy-cruise fuel flow.
- The critical altitude is very sensitive to the turbocharger parameters, because the closed-gate manifold pressure
  curve is flat near 42 in. Hg (Investigation 3).
- It is just as sensitive to the ambient temperature: {hot_txt[10.0]} at ISA +10 °C and {hot_txt[20.0]} at ISA +20 °C,
  against {hot_txt[0.0]} on a standard day (Investigation 5). At the sea-level rated point the wastegate bypasses only
  {100 * rated.m_wg / rated.m_e:.1f} % of the exhaust, so the calibrated turbocharger has little reserve for hot, thin
  air. Lycoming publishes no hot-day critical altitude, so this trend is not validated against manufacturer data.
""")


def _sources() -> None:
    st.markdown(f"""
- {SOURCE}. Specifications, operating limits, Figures 3-1, 3-2 and 3-4.
- Y. A. Çengel and M. A. Boles, *Thermodynamics: An Engineering Approach*, McGraw-Hill: Table A-17 (ideal-gas
  properties of air), Chapter 7 (isentropic efficiencies), Chapter 8 (exergy).
- A. Burcat and B. Ruscic, *Third Millennium Ideal Gas and Condensed Phase Thermochemical Database for Combustion*
  (NASA 7-coefficient polynomials for N₂, O₂, Ar).
- M. W. Chase, *NIST-JANAF Thermochemical Tables*, 4th ed., J. Phys. Chem. Ref. Data Monograph 9 (1998).
- E. W. Lemmon et al., "Thermodynamic properties of air and mixtures of nitrogen, argon, and oxygen", J. Phys. Chem.
  Ref. Data 29 (2000) 331 (dry-air composition).
- U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF) and ICAO Doc 7488 (standard atmosphere).
- ASTM D910, *Standard Specification for Leaded Aviation Gasolines* (net heat of combustion).
- J. D. Anderson, *Introduction to Flight*, McGraw-Hill (standard atmosphere, reciprocating engines).
- J. B. Heywood, *Internal Combustion Engine Fundamentals*, McGraw-Hill (speed-density air flow, pumping work,
  turbocharging, compressible flow through restrictions).
""")


__all__ = ["render"]
