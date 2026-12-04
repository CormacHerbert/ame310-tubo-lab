"""International Standard Atmosphere (ISA), troposphere only.

    T_std(z) = T_SL - L z
    p(z)     = p_SL [ (T_SL - L z) / T_SL ] ^ ( g0 / (R L) )
    T(z)     = T_std(z) + dT_ISA          (hot/cold day at the same pressure altitude)
    rho      = p / (R T)

Constants are those of the 1976 U.S. Standard Atmosphere / ICAO ISA:
T_SL = 288.15 K, p_SL = 101 325 Pa, L = 0.0065 K/m, g0 = 9.80665 m/s^2,
R = 287.05287 J/(kg K) (from R* = 8.31432 J/(mol K), M0 = 28.9644 g/mol),
giving g0/(R L) = 5.25588. Valid from sea level to the tropopause at 11 000 m
(36 089 ft). Altitude z is geopotential (pressure) altitude.

A temperature deviation changes temperature and density but not pressure,
because the deviation is defined at a fixed pressure altitude.
"""

from __future__ import annotations

from dataclasses import dataclass

T_SL = 288.15  # K
P_SL = 101_325.0  # Pa
LAPSE = 0.0065  # K/m
G0 = 9.80665  # m/s^2
R_ISA = 287.05287  # J/(kg K)
EXPONENT = G0 / (R_ISA * LAPSE)  # 5.25588...
Z_TROPOPAUSE = 11_000.0  # m
FT = 0.3048  # m per ft (exact)


class AtmosphereRangeError(ValueError):
    """Raised for altitudes outside the ISA troposphere."""


@dataclass(frozen=True)
class AmbientState:
    altitude_m: float
    T_std: float  # K, standard temperature at this altitude
    T: float  # K, actual static temperature (T_std + deviation)
    p: float  # Pa
    rho: float  # kg/m^3 (uses R_ISA)

    @property
    def altitude_ft(self) -> float:
        return self.altitude_m / FT

    @property
    def density_ratio(self) -> float:
        """sigma = rho / rho_SL, rho_SL = 1.225 kg/m^3 (ISA)."""
        return self.rho / (P_SL / (R_ISA * T_SL))


def isa(altitude_m: float, dT_isa: float = 0.0) -> AmbientState:
    """Ambient state at a pressure altitude [m] with an ISA temperature deviation [K]."""
    if altitude_m < -500.0 or altitude_m > Z_TROPOPAUSE:
        raise AtmosphereRangeError(
            f"altitude {altitude_m:.0f} m is outside the ISA troposphere model (-500 to 11 000 m)")
    T_std = T_SL - LAPSE * altitude_m
    p = P_SL * (T_std / T_SL) ** EXPONENT
    T = T_std + dT_isa
    if T <= 150.0:
        raise AtmosphereRangeError("ISA deviation gives an unphysical temperature")
    return AmbientState(altitude_m=altitude_m, T_std=T_std, T=T, p=p, rho=p / (R_ISA * T))


def isa_ft(altitude_ft: float, dT_isa: float = 0.0) -> AmbientState:
    """Same as :func:`isa` with altitude in feet."""
    return isa(altitude_ft * FT, dT_isa)


def pressure_altitude_m(p: float) -> float:
    """Inverse of the ISA pressure law: the altitude [m] at which p occurs."""
    return (T_SL / LAPSE) * (1.0 - (p / P_SL) ** (1.0 / EXPONENT))
