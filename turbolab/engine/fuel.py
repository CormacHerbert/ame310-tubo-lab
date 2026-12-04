"""Fuel data for aviation gasoline 100LL.

Lower heating value: ASTM D910 specifies a minimum net heat of combustion of
43.5 MJ/kg for aviation gasoline; that value is used here.

Stoichiometric fuel-air ratio: avgas is modeled by the surrogate iso-octane C8H18,
    C8H18 + 12.5 O2 -> 8 CO2 + 9 H2O
so one mole of fuel needs 12.5 / x_O2 moles of air:
    FAR_st = M_fuel / ( (12.5 / x_O2) * M_air )
with the same air composition as the property model (x_O2 = 0.2096).
"""

from __future__ import annotations

from turbolab.thermo.properties import AIR_MOLE_FRACTIONS, NasaAir

LHV_AVGAS = 43.5e6  # J/kg, ASTM D910 minimum net heat of combustion
M_C = 12.011
M_H = 1.008
M_ISOOCTANE = 8 * M_C + 18 * M_H  # 114.232 g/mol
O2_PER_FUEL = 8 + 18 / 4  # mol O2 per mol C8H18 = 12.5


def stoichiometric_far() -> float:
    air = NasaAir()
    moles_air = O2_PER_FUEL / AIR_MOLE_FRACTIONS["O2"]
    return M_ISOOCTANE / (moles_air * air.molar_mass)


FAR_STOICH = stoichiometric_far()  # about 0.06614 (A/F about 15.12)
