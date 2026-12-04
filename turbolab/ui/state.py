"""Session state, cached solves and the shared control widgets.

Streamlit forgets the state of widgets that are not drawn in a run (for example
after switching pages), so every control value is mirrored in a persistent dict
and restored from it when the widget is drawn again.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import streamlit as st

from turbolab.system.config import (CALIBRATION, DEFAULT_ETA_C, DEFAULT_ETA_M, DEFAULT_ETA_T, DEFAULT_ETA_V,
                                    DEFAULT_IC_DP, DEFAULT_IC_EPS, DEFAULT_RAM_RATIO, Inputs)
from turbolab.system.controller import critical_altitude
from turbolab.system.sweeps import sweep
from turbolab.system.turbo_system import SolverError, solve
from turbolab.thermo.atmosphere import AtmosphereRangeError

# Exact calibrated value (not rounded to the slider step), so the default Free Play point is the
# published rated point: 350 hp, full-rich TIT 1,400 °F, critical altitude 20,600 ft.
PHI_FULL_RICH = CALIBRATION.phi_full_rich

DEFAULTS = {
    "engine_running": True, "turbocharged": True, "intercooler_on": True,
    "altitude_ft": 0.0, "isa_dev_K": 0.0, "rpm": 2500.0, "phi": PHI_FULL_RICH,
    "wastegate_mode": "auto", "map_target_inHg": 42.0, "wastegate_pct": 50.0,
    "ic_effectiveness": DEFAULT_IC_EPS, "ram_air_ratio": DEFAULT_RAM_RATIO, "ic_dp_pct": 100 * DEFAULT_IC_DP,
    "eta_c": DEFAULT_ETA_C, "eta_t": DEFAULT_ETA_T, "eta_m": DEFAULT_ETA_M, "eta_v": DEFAULT_ETA_V,
    "turbine_area_factor": 1.0, "property_model": "nasa",
}


def persist(ns: str = "lab") -> dict:
    key = f"_persist_{ns}"
    if key not in st.session_state:
        st.session_state[key] = dict(DEFAULTS)
    return st.session_state[key]


def wkey(ns: str, name: str) -> str:
    return f"{ns}__{name}"


def widget_value_kwargs(ns: str, name: str) -> dict:
    """Pass ``value=`` only when the widget has no live state (avoids Streamlit's double-set warning)."""
    k = wkey(ns, name)
    if k in st.session_state:
        return {}
    return {"value": persist(ns)[name]}


def remember(ns: str, name: str, value) -> None:
    persist(ns)[name] = value


def set_control(ns: str, name: str, value) -> None:
    """Change a control programmatically (call before the widget is drawn)."""
    persist(ns)[name] = value
    st.session_state[wkey(ns, name)] = value


def reset_controls(ns: str = "lab") -> None:
    st.session_state[f"_persist_{ns}"] = dict(DEFAULTS)
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(f"{ns}__"):
            del st.session_state[k]


def inputs_from(values: dict, fault: str = "none") -> Inputs:
    return Inputs(
        altitude_ft=float(values["altitude_ft"]), isa_dev_K=float(values["isa_dev_K"]), rpm=float(values["rpm"]),
        phi=float(values["phi"]), wastegate_mode=values["wastegate_mode"],
        wastegate_opening=float(values["wastegate_pct"]) / 100.0, map_target_inHg=float(values["map_target_inHg"]),
        intercooler_on=bool(values["intercooler_on"]), ic_effectiveness=float(values["ic_effectiveness"]),
        ram_air_ratio=float(values["ram_air_ratio"]), ic_dp_frac=float(values["ic_dp_pct"]) / 100.0,
        eta_c=float(values["eta_c"]), eta_t=float(values["eta_t"]), eta_m=float(values["eta_m"]),
        eta_v=float(values["eta_v"]), turbine_area_factor=float(values["turbine_area_factor"]),
        property_model=values["property_model"], engine_running=bool(values["engine_running"]),
        turbocharged=bool(values["turbocharged"]), fault=fault)


# ---------------------------------------------------------------------------------------
# cached model calls (Inputs is a frozen dataclass, so it can key the caches)
# ---------------------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def solve_cached(inp: Inputs):
    """(Solution, None) or (None, error message)."""
    try:
        return solve(inp), None
    except (SolverError, AtmosphereRangeError, ValueError) as exc:
        return None, str(exc)


@lru_cache(maxsize=512)
def sweep_cached(inp: Inputs, parameter: str, values: tuple):
    return sweep(inp, parameter, np.array(values))


@lru_cache(maxsize=512)
def critical_altitude_cached(inp: Inputs):
    try:
        return critical_altitude(inp)
    except (SolverError, ValueError) as exc:
        return {"value_ft": None, "status": "error", "message": str(exc)}
