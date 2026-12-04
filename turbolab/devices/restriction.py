"""Compressible flow through a restriction (turbine nozzle or wastegate), isentropic
nozzle relation with a discharge coefficient folded into an effective area CdA.

    m = CdA * p0 / sqrt(R T0) * Psi(r),     r = p_back / p0
    Psi(r) = sqrt( 2 gamma/(gamma-1) * ( r^(2/gamma) - r^((gamma+1)/gamma) ) )

The flow chokes when r falls below the critical pressure ratio
    r* = (2/(gamma+1)) ^ (gamma/(gamma-1))
and Psi is then held at its maximum Psi(r*) = sqrt(gamma) (2/(gamma+1))^((gamma+1)/(2(gamma-1))).
Psi has zero slope at r*, so the choked/unchoked switch is smooth (C1).

gamma is evaluated from the gas model at the upstream temperature T0; the nozzle
relation itself assumes gamma constant through the expansion (stated assumption).
"""

from __future__ import annotations

import math


def critical_pressure_ratio(gamma: float) -> float:
    return (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))


def psi(r: float, gamma: float) -> float:
    """Dimensionless mass-flux function Psi(r) with choking below r*."""
    if r >= 1.0:
        return 0.0
    r_star = critical_pressure_ratio(gamma)
    r_eff = max(r, r_star)
    val = r_eff ** (2.0 / gamma) - r_eff ** ((gamma + 1.0) / gamma)
    return math.sqrt(2.0 * gamma / (gamma - 1.0) * max(val, 0.0))


def psi_max(gamma: float) -> float:
    return math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def mass_flow(CdA: float, p0: float, T0: float, p_back: float, gamma: float, R: float) -> float:
    """Mass flow [kg/s] through effective area CdA [m^2]; zero if p0 <= p_back."""
    if CdA <= 0.0 or p0 <= p_back:
        return 0.0
    return CdA * p0 / math.sqrt(R * T0) * psi(p_back / p0, gamma)


def is_choked(p0: float, p_back: float, gamma: float) -> bool:
    return p0 > 0 and p_back / p0 <= critical_pressure_ratio(gamma)
