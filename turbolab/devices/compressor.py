"""Adiabatic compressor (state 1 -> 2), single inlet / single exit, steady flow.

First law (Q = 0, dKE = dPE = 0):      W_c = m_a (h2 - h1)            [power absorbed]
Isentropic exit state:                 s°(T2s) = s°(T1) + R ln(p2/p1)
Isentropic efficiency definition:      eta_c = (h2s - h1) / (h2 - h1)  ->  h2 = h1 + (h2s - h1)/eta_c
Second law:                            S_gen = m_a [s°(T2) - s°(T1) - R ln(p2/p1)] >= 0
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class CompressorResult:
    T1: float
    p1: float
    T2: float
    p2: float
    T2s: float
    h1: float
    h2: float
    h2s: float
    w: float  # J/kg, specific work absorbed (h2 - h1)
    w_s: float  # J/kg, isentropic specific work (h2s - h1)
    W: float  # W, power absorbed
    S_gen: float  # W/K
    pressure_ratio: float


def compressor(gas: GasModel, T1: float, p1: float, p2: float, eta_c: float, mdot: float) -> CompressorResult:
    if not 0.0 < eta_c <= 1.0:
        raise ValueError("compressor isentropic efficiency must be in (0, 1]")
    h1 = gas.h(T1)
    T2s = gas.T_isentropic(T1, p1, p2)
    h2s = gas.h(T2s)
    w_s = h2s - h1
    h2 = h1 + w_s / eta_c
    T2 = gas.T_from_h(h2, T_guess=T2s)
    s_gen_specific = gas.s0(T2) - gas.s0(T1) - gas.R * math.log(p2 / p1)
    return CompressorResult(
        T1=T1, p1=p1, T2=T2, p2=p2, T2s=T2s, h1=h1, h2=h2, h2s=h2s,
        w=h2 - h1, w_s=w_s, W=mdot * (h2 - h1), S_gen=mdot * s_gen_specific,
        pressure_ratio=p2 / p1,
    )
