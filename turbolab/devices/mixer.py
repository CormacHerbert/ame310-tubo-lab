"""Tailpipe junction (5 + 6 -> 7): adiabatic mixing at constant pressure.

Mass:    m7 = m5 + m6
Energy:  m7 h7 = m5 h5 + m6 h6        (no heat, no work, dKE neglected)
Both inlets and the exit are at ambient pressure, so the second law gives
    S_gen = m5 [s°(T7) - s°(T5)] + m6 [s°(T7) - s°(T6)] >= 0
(mixing of two streams at different temperatures is irreversible).
"""

from __future__ import annotations

from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class MixerResult:
    T5: float
    T6: float
    T7: float
    p7: float
    m5: float
    m6: float
    m7: float
    h7: float
    S_gen: float


def mixer(gas: GasModel, m5: float, T5: float, m6: float, T6: float, p7: float) -> MixerResult:
    m7 = m5 + m6
    if m7 <= 0.0:
        return MixerResult(T5, T6, T5, p7, 0.0, 0.0, 0.0, gas.h(T5), 0.0)
    h7 = (m5 * gas.h(T5) + m6 * gas.h(T6)) / m7
    T7 = gas.T_from_h(h7, T_guess=(m5 * T5 + m6 * T6) / m7)
    s7 = gas.s0(T7)
    s_gen = (m5 * (s7 - gas.s0(T5)) if m5 > 0 else 0.0) + (m6 * (s7 - gas.s0(T6)) if m6 > 0 else 0.0)
    return MixerResult(T5=T5, T6=T6, T7=T7, p7=p7, m5=m5, m6=m6, m7=m7, h7=h7, S_gen=s_gen)
