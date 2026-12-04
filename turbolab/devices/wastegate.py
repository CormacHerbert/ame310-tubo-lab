"""Wastegate (state 4 -> 6): an adiabatic throttling valve.

Steady flow, no heat or work, dKE neglected:   h6 = h4
For an ideal gas h = h(T), therefore            T6 = T4
Exit pressure is ambient:                        p6 = p_amb
Second law:   S_gen = m_wg [s°(T6) - s°(T4) - R ln(p6/p4)] = -m_wg R ln(p6/p4) >= 0

The valve is a butterfly. Its opening (0 = closed, 1 = fully open) is the disc angle as a
fraction of 90 degrees, theta = opening * 90 deg, and the projected open area of a thin
disc gives the effective flow area used in the restriction model:
    CdA_wg = CdA_wg,max * (1 - cos theta)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class WastegateResult:
    T4: float
    p4: float
    T6: float
    p6: float
    h: float
    mdot: float
    opening: float
    CdA: float
    S_gen: float


def wastegate(gas: GasModel, T4: float, p4: float, p6: float, mdot: float, opening: float, CdA: float) -> WastegateResult:
    h4 = gas.h(T4)
    T6 = gas.T_from_h(h4, T_guess=T4)  # identical to T4 for an ideal gas
    s_gen = mdot * (gas.s0(T6) - gas.s0(T4) - gas.R * math.log(p6 / p4)) if mdot > 0 else 0.0
    return WastegateResult(T4=T4, p4=p4, T6=T6, p6=p6, h=h4, mdot=mdot, opening=opening, CdA=CdA, S_gen=s_gen)
