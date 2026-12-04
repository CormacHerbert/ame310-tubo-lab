"""Air-to-air intercooler (state 2 -> 3), cooled by ram air, effectiveness model.

Both streams are air, so the largest possible heat transfer is set by the stream
with the smaller mass flow (C_min) being brought to the inlet temperature of the
other stream. With variable cp this is written with enthalpies, which is exact:

    Q_max = min(m_hot, m_cold) [h(T2) - h(T_c,in)]
    Q_ic  = eps * Q_max                       (eps = heat-exchanger effectiveness)

Hot (charge-air) side, steady flow, no work:   h3 = h2 - Q_ic / m_hot
Pressure loss:                                 p3 = p2 (1 - dp_frac)
Cold (ram-air) side:                           h_c,out = h(T_c,in) + Q_ic / m_cold
                                               (cold-side pressure drop neglected)
Second law (both streams, adiabatic overall):
    S_gen = m_hot [s°(T3) - s°(T2) - R ln(p3/p2)] + m_cold [s°(T_c,out) - s°(T_c,in)]

For constant cp this reduces to the textbook  Q = eps C_min (T2 - T_c,in).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class IntercoolerResult:
    T2: float
    p2: float
    T3: float
    p3: float
    Tc_in: float
    Tc_out: float
    m_hot: float
    m_cold: float
    Q: float  # W, heat removed from the charge air
    Q_max: float  # W
    eps: float
    S_gen: float  # W/K
    S_gen_hot: float
    S_gen_cold: float


def intercooler(gas: GasModel, T2: float, p2: float, m_hot: float, Tc_in: float, m_cold: float,
                eps: float, dp_frac: float) -> IntercoolerResult:
    if not 0.0 <= eps <= 1.0:
        raise ValueError("effectiveness must be in [0, 1]")
    if not 0.0 <= dp_frac < 1.0:
        raise ValueError("fractional pressure drop must be in [0, 1)")
    p3 = p2 * (1.0 - dp_frac)
    h2 = gas.h(T2)
    hc_in = gas.h(Tc_in)
    if m_hot <= 0.0 or m_cold <= 0.0 or eps == 0.0:
        Q_max = max(0.0, min(m_hot, m_cold)) * (h2 - hc_in)
        Q = 0.0
        T3, Tc_out = T2, Tc_in
    else:
        Q_max = min(m_hot, m_cold) * (h2 - hc_in)
        Q = eps * Q_max
        T3 = gas.T_from_h(h2 - Q / m_hot, T_guess=T2)
        Tc_out = gas.T_from_h(hc_in + Q / m_cold, T_guess=Tc_in)
    s_hot = m_hot * (gas.s0(T3) - gas.s0(T2) - gas.R * math.log(p3 / p2)) if m_hot > 0 else 0.0
    s_cold = m_cold * (gas.s0(Tc_out) - gas.s0(Tc_in)) if m_cold > 0 else 0.0
    return IntercoolerResult(
        T2=T2, p2=p2, T3=T3, p3=p3, Tc_in=Tc_in, Tc_out=Tc_out, m_hot=m_hot, m_cold=m_cold,
        Q=Q, Q_max=Q_max, eps=eps, S_gen=s_hot + s_cold, S_gen_hot=s_hot, S_gen_cold=s_cold,
    )
