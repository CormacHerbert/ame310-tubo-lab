"""Operating controls shared by Free Play and the Comparison mode."""

from __future__ import annotations

import streamlit as st

from turbolab.system.config import CALIBRATION
from turbolab.ui.state import (PHI_FULL_RICH, inputs_from, persist, remember, reset_controls, set_control,
                               widget_value_kwargs, wkey)


def _slider(ns, name, label, lo, hi, step, fmt=None, help=None, container=None, disabled=False):
    c = container or st
    v = c.slider(label, min_value=lo, max_value=hi, step=step, format=fmt, help=help, key=wkey(ns, name),
                 disabled=disabled, **widget_value_kwargs(ns, name))
    remember(ns, name, v)
    return v


def _toggle(ns, name, label, help=None, container=None):
    c = container or st
    v = c.toggle(label, help=help, key=wkey(ns, name), **widget_value_kwargs(ns, name))
    remember(ns, name, v)
    return v


def _best_power_phi(ns: str) -> None:
    """Callback: mixture 125 °F rich of peak TIT (Lycoming maximum-power cruise)."""
    from turbolab.validation.benchmarks import tit_peak_offset_phi
    vals = dict(persist(ns))
    try:
        phi = tit_peak_offset_phi(inputs_from(vals).with_(engine_running=True), 125.0)
        set_control(ns, "phi", float(phi))  # exact: TIT exactly 125 °F below peak (slider shows 2 decimals)
    except Exception:  # noqa: BLE001 - keep the current mixture if no solution exists
        st.session_state["_phi_msg"] = "Best-power mixture could not be found at this condition."


def operating_controls(ns: str = "lab", container=None, compact: bool = False, show_equipment: bool = True) -> dict:
    c = container or st
    vals = persist(ns)
    if show_equipment:
        c.markdown("#### :material/power_settings_new: Equipment")
        _toggle(ns, "engine_running", "Engine running", help="Start / stop the engine. Stopped: no flow anywhere.",
                container=c)
        _toggle(ns, "turbocharged", "Turbocharger installed",
                help="Off = the same engine naturally aspirated (no compressor, turbine or intercooler).", container=c)
        _toggle(ns, "intercooler_on", "Intercooler in service",
                help="Off = the intercooler bypass valve routes the charge around the core (ε = 0, no pressure drop).",
                container=c)

    c.markdown("#### :material/flight: Flight condition")
    _slider(ns, "altitude_ft", "Pressure altitude [ft]", 0.0, 30_000.0, 500.0, "%.0f",
            "ISA troposphere. The published envelope ends at 25,000 ft.", c)
    _slider(ns, "isa_dev_K", "ISA temperature deviation [°C]", -30.0, 40.0, 1.0, "%+.0f",
            "Hot or cold day at the same pressure altitude.", c)

    c.markdown("#### :material/settings: Engine")
    _slider(ns, "rpm", "Engine speed [rpm]", 1800.0, 2500.0, 50.0, "%.0f", "Rated speed 2500 rpm (maximum).", c)
    _slider(ns, "phi", "Mixture: equivalence ratio φ", 0.80, 1.75, 0.01, "%.2f",
            f"φ = (F/A)/(F/A)ₛₜ. Full rich ≈ {PHI_FULL_RICH:.2f} (calibrated to BSFC 0.65); peak TIT at φ = 1.", c)
    if not compact:
        # keyed container: style.py tightens these three buttons so their labels fit the sidebar
        b1, b2, b3 = c.container(key=wkey(ns, "mixpresets")).columns(3, gap="xxsmall")
        b1.button("Full rich", key=wkey(ns, "btn_rich"), on_click=set_control, args=(ns, "phi", PHI_FULL_RICH),
                  width="stretch", help="Take-off and climb setting.")
        b2.button("Best power", key=wkey(ns, "btn_bp"), on_click=_best_power_phi, args=(ns,),
                  width="stretch", help="125 °F rich of peak TIT (Lycoming maximum-power cruise).")
        b3.button("Peak TIT", key=wkey(ns, "btn_peak"), on_click=set_control, args=(ns, "phi", 1.0),
                  width="stretch", help="Stoichiometric: hottest exhaust, best economy (Lycoming).")
        if st.session_state.pop("_phi_msg", None):
            c.caption("Best-power mixture could not be found at this condition.")

    if vals["turbocharged"]:
        c.markdown("#### :material/cyclone: Turbocharger")
        mode = c.segmented_control("Wastegate control", options=["auto", "manual"],
                                   format_func=lambda m: "Automatic (hold MAP)" if m == "auto" else "Manual valve",
                                   key=wkey(ns, "wastegate_mode"), **_default_kw(ns, "wastegate_mode"))
        if mode is None:
            mode = vals["wastegate_mode"]
        remember(ns, "wastegate_mode", mode)
        if mode == "auto":
            _slider(ns, "map_target_inHg", "Target manifold pressure [in. Hg]", 20.0, 45.0, 0.1, "%.1f",
                    "Absolute pressure controller set point. Limit 42.0 in. Hg.", c)
        else:
            _slider(ns, "wastegate_pct", "Wastegate opening [%]", 0.0, 100.0, 1.0, "%.0f",
                    "0 = closed (all exhaust through the turbine), 100 = fully open butterfly.", c)
        c.markdown("#### :material/ac_unit: Intercooler")
        _slider(ns, "ic_effectiveness", "Effectiveness ε", 0.0, 0.95, 0.01, "%.2f",
                "Q̇ = ε·Q̇max. Typical air-to-air: 0.6–0.8.", c, disabled=not vals["intercooler_on"])
        _slider(ns, "ram_air_ratio", "Ram-air / charge-air mass ratio", 0.2, 3.0, 0.05, "%.2f",
                "Cooling-air flow (cowl / scoop). Below 1 the ram air becomes C_min.", c,
                disabled=not vals["intercooler_on"])
        if not compact:
            _slider(ns, "ic_dp_pct", "Charge-side pressure drop [%]", 0.0, 10.0, 0.5, "%.1f",
                    "p₃ = p₂(1 − Δp).", c, disabled=not vals["intercooler_on"])

    exp = c.expander("Component efficiencies and model options", icon=":material/tune:", expanded=False)
    with exp:
        _slider(ns, "eta_c", "Compressor isentropic efficiency η_c", 0.50, 1.00, 0.01, "%.2f", None, exp)
        _slider(ns, "eta_t", "Turbine effective efficiency η_t", 0.25, 1.00, 0.01, "%.2f",
                "Default 0.40 is an effective value (see Theory: calibration).", exp)
        _slider(ns, "eta_m", "Shaft mechanical efficiency η_m", 0.80, 1.00, 0.01, "%.2f", None, exp)
        _slider(ns, "eta_v", "Engine volumetric efficiency η_v", 0.70, 1.00, 0.01, "%.2f", None, exp)
        _slider(ns, "turbine_area_factor", "Turbine nozzle area (× stock)", 0.60, 1.50, 0.01, "%.2f",
                "Smaller area: more boost at altitude, more exhaust back-pressure.", exp)
        pm = exp.radio("Property model", options=["nasa", "constant"], horizontal=True, key=wkey(ns, "property_model"),
                       format_func=lambda m: "Variable cₚ (NASA)" if m == "nasa" else "Constant cₚ (cold-air std.)",
                       **({} if wkey(ns, "property_model") in st.session_state
                          else {"index": 0 if vals["property_model"] == "nasa" else 1}))
        remember(ns, "property_model", pm)
    if not compact:
        c.button("Reset all controls", key=wkey(ns, "btn_reset"), on_click=reset_controls, args=(ns,),
                 icon=":material/restart_alt:", width="stretch")
    return dict(vals)


def _default_kw(ns, name):
    k = wkey(ns, name)
    return {} if k in st.session_state else {"default": persist(ns)[name]}


__all__ = ["operating_controls", "CALIBRATION"]
