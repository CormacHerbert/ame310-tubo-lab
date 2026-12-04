"""Adiabatic turbine (state 4 -> 5), single inlet / single exit, steady flow.

First law (Q = 0, dKE = dPE = 0):      W_t = m_t (h4 - h5)             [power produced]
Isentropic exit state:                 s°(T5s) = s°(T4) - R ln(p4/p5)
Isentropic efficiency definition:      eta_t = (h4 - h5) / (h4 - h5s)  ->  h5 = h4 - eta_t (h4 - h5s)
Second law:                            S_gen = m_t [s°(T5) - s°(T4) - R ln(p5/p4)] >= 0
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class TurbineResult:
    T4: float
    p4: float
    T5: float
    p5: float
    T5s: float
    h4: float
    h5: float
    h5s: float
    w: float  # J/kg, specific work produced (h4 - h5)
    w_s: float  # J/kg, isentropic specific work (h4 - h5s)
    W: float  # W
    S_gen: float  # W/K
    expansion_ratio: float  # p4 / p5


def turbine(gas: GasModel, T4: float, p4: float, p5: float, eta_t: float, mdot: float) -> TurbineResult:
    if not 0.0 < eta_t <= 1.0:
        raise ValueError("turbine isentropic efficiency must be in (0, 1]")
    h4 = gas.h(T4)
    T5s = gas.T_isentropic(T4, p4, p5)
    h5s = gas.h(T5s)
    w_s = h4 - h5s
    h5 = h4 - eta_t * w_s
    T5 = gas.T_from_h(h5, T_guess=T5s)
    s_gen_specific = gas.s0(T5) - gas.s0(T4) - gas.R * math.log(p5 / p4)
    return TurbineResult(
        T4=T4, p4=p4, T5=T5, p5=p5, T5s=T5s, h4=h4, h5=h5, h5s=h5s,
        w=h4 - h5, w_s=w_s, W=mdot * (h4 - h5), S_gen=mdot * s_gen_specific,
        expansion_ratio=p4 / p5,
    )
