"""Operating inputs and model parameters.

Calibrated constants (``CALIBRATION``) were produced by ``turbolab/engine/calibrate.py``
so that the model reproduces the reference engine's published rated point and
critical altitude (see that module and tests/test_calibration.py).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from turbolab.engine.engine_model import EngineParams
from turbolab.engine.fuel import FAR_STOICH, LHV_AVGAS
from turbolab.engine.reference_engine import TIO540

# --- typical turbomachinery / heat-exchanger values (model parameters, adjustable) ---
DEFAULT_ETA_C = 0.72  # small centrifugal compressor isentropic efficiency
DEFAULT_ETA_T = 0.40  # EFFECTIVE turbine efficiency (see note below)
DEFAULT_ETA_M = 0.95  # turbocharger shaft (bearing) mechanical efficiency
DEFAULT_IC_EPS = 0.65  # air-to-air intercooler effectiveness
DEFAULT_IC_DP = 0.03  # intercooler fractional pressure drop (3 %)
DEFAULT_RAM_RATIO = 1.5  # ram-air mass flow / charge-air mass flow
DEFAULT_ETA_V = 0.85  # engine volumetric efficiency
WASTEGATE_AREA_RATIO = 0.75  # wastegate full-open effective area / turbine effective area

# Note on the effective turbine efficiency.
# Component-rig efficiencies of small radial turbines are about 0.65-0.75. With such
# values this steady, lumped model delivers more turbine power than the installed
# system does (heat loss from the exhaust manifold upstream of the turbine and the
# pulsating exhaust flow are not modeled), and the closed-wastegate boost would keep
# rising with altitude, so no critical altitude would exist. An effective value of
# 0.40, together with the calibrated turbine area, reproduces the published critical
# altitude (20,600 ft at 42.0 in. Hg) with a closed-gate manifold pressure that falls
# with altitude and an exhaust back-pressure about 1.1-1.2 times the manifold pressure.


@dataclass(frozen=True)
class Calibration:
    """Constants fitted to published TIO-540-AE2A data (see engine/calibrate.py)."""
    eta_b: float
    x_exh: float
    k_rich: float
    phi_full_rich: float
    CdA_turbine: float  # m^2, effective area of the two turbines combined


CALIBRATION = Calibration(
    eta_b=0.356744,
    x_exh=0.373155,
    k_rich=0.275387,
    phi_full_rich=1.691079,
    CdA_turbine=1.414446e-03,
)


def engine_params(cal: Calibration = CALIBRATION, eta_v: float = DEFAULT_ETA_V) -> EngineParams:
    return EngineParams(
        displacement_m3=TIO540.displacement_m3,
        eta_v=eta_v,
        eta_b=cal.eta_b,
        x_exh=cal.x_exh,
        k_rich=cal.k_rich,
        LHV=LHV_AVGAS,
        FAR_st=FAR_STOICH,
    )


FAULTS = {
    "none": "No fault",
    "compressor_fouled": "Dirty compressor impeller (eta_c x 0.90)",
    "turbine_degraded": "Coked turbine nozzle / damaged wheel (eta_t x 0.90)",
    "intercooler_fouled": "Fouled intercooler core (effectiveness x 0.60, pressure drop +3 points)",
    "wastegate_stuck": "Exhaust bypass butterfly seized at 55 % open",
    "exhaust_leak": "Leak in the exhaust manifold upstream of the turbine (6 % of turbine area)",
}


@dataclass(frozen=True)
class Inputs:
    """Everything the user can set. Frozen so it can key caches."""
    altitude_ft: float = 0.0
    isa_dev_K: float = 0.0
    rpm: float = 2500.0
    phi: float = CALIBRATION.phi_full_rich
    wastegate_mode: str = "auto"  # "auto" (hold target MAP) or "manual"
    wastegate_opening: float = 0.5  # used in manual mode, 0 closed .. 1 open
    map_target_inHg: float = 42.0
    intercooler_on: bool = True
    ic_effectiveness: float = DEFAULT_IC_EPS
    ram_air_ratio: float = DEFAULT_RAM_RATIO
    ic_dp_frac: float = DEFAULT_IC_DP
    eta_c: float = DEFAULT_ETA_C
    eta_t: float = DEFAULT_ETA_T
    eta_m: float = DEFAULT_ETA_M
    eta_v: float = DEFAULT_ETA_V
    turbine_area_factor: float = 1.0
    property_model: str = "nasa"  # "nasa" or "constant"
    engine_running: bool = True
    turbocharged: bool = True
    fault: str = "none"
    calibration: Calibration = CALIBRATION

    def with_(self, **changes) -> "Inputs":
        return replace(self, **changes)


DEFAULT_INPUTS = Inputs()
