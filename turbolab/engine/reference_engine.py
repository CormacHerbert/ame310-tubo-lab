"""Published data for the reference engine: Lycoming TIO-540-AE2A.

Source: Lycoming Engines, *Operator's Manual, TIO-540-AE2A Series*, Part No. 60297-27
(FAA Type Certificate E14EA). Values are quoted exactly as printed:

  Section 2, Specifications:
    Rated horsepower 350; rated speed 2500 RPM; bore 5.125 in; stroke 4.375 in;
    displacement 541.5 in^3; compression ratio 7.3:1; six cylinders, horizontally opposed.
  Section 1: two turbochargers (one per side), each with an intercooler; the wastegate
    (exhaust bypass valve) is positioned by an automatic variable pressure controller.
  Section 3, Engine flight chart / operating conditions:
    Normal rated 2500 RPM, 350 HP, 38.5 gal/h; performance cruise (75 %) 2400 RPM,
    260 HP, 22.0 gal/h; economy cruise (60 %) 2200 RPM, 210 HP, 15.0 gal/h.
    Maximum turbine inlet temperature 1750 °F (953 °C).
    Fuel injector air inlet temperature 400 °F (204 °C).
    Maximum cylinder head temperature 500 °F (260 °C).
    Fuel: 100/100LL minimum grade.
    Engine restarts should not be attempted above 23,000 feet.
  Figure 3-2 (Maximum manifold pressure vs altitude): 42 in. Hg at 2500 RPM and
    0.65 BSFC from sea level to about 20,600 ft, then decreasing linearly to 35 in. Hg
    at 25,000 ft; 35 in. Hg at 2500 RPM / 32 GPH to 25,000 ft; 32 in. Hg at 2200-2400
    RPM (best economy) to 25,000 ft.
  Figure 3-4: "Nominal rated power 350 HP 42.0 IN. HG MAP 2500 RPM".
  Section 3, leaning: best economy = lean to peak TIT or 1750 °F, whichever occurs
    first; maximum power cruise = 125 °F rich of peak TIT; all take-offs full rich.
  Figure 3-1 (representative effect of leaning): full-rich take-off TIT is roughly
    350 °F below peak TIT.

The critical altitude of 20,600 ft is read from the knee of Figure 3-2 (a chart
reading, so it carries about +/-200 ft of reading uncertainty).
"""

from __future__ import annotations

from dataclasses import dataclass

from turbolab.thermo.units import F_to_K, HP, IN3, INHG, bsfc_lb_hp_h_to_si

SOURCE = ("Lycoming Engines, Operator's Manual TIO-540-AE2A Series, P/N 60297-27 "
          "(FAA Type Certificate E14EA)")


@dataclass(frozen=True)
class ReferenceEngine:
    name: str = "Lycoming TIO-540-AE2A"
    cylinders: int = 6
    bore_in: float = 5.125
    stroke_in: float = 4.375
    displacement_in3: float = 541.5
    compression_ratio: float = 7.3
    rated_rpm: float = 2500.0
    rated_power_hp: float = 350.0
    rated_map_inHg: float = 42.0
    rated_bsfc_lb_hp_h: float = 0.65
    rated_fuel_gph: float = 38.5
    critical_altitude_ft: float = 20_600.0  # knee of Figure 3-2 at 42 in. Hg
    max_tit_F: float = 1750.0
    max_induction_air_F: float = 400.0  # fuel injector air inlet temperature
    max_cht_F: float = 500.0
    restart_ceiling_ft: float = 23_000.0
    best_power_rich_of_peak_F: float = 125.0
    full_rich_below_peak_F: float = 350.0  # Figure 3-1, representative
    # published cruise points: (rpm, hp, gal/h)
    performance_cruise: tuple = (2400.0, 260.0, 22.0)
    economy_cruise: tuple = (2200.0, 210.0, 15.0)

    @property
    def displacement_m3(self) -> float:
        return self.displacement_in3 * IN3

    @property
    def rated_power_W(self) -> float:
        return self.rated_power_hp * HP

    @property
    def rated_map_Pa(self) -> float:
        return self.rated_map_inHg * INHG

    @property
    def rated_bsfc_si(self) -> float:
        return bsfc_lb_hp_h_to_si(self.rated_bsfc_lb_hp_h)

    @property
    def max_tit_K(self) -> float:
        return F_to_K(self.max_tit_F)

    @property
    def max_induction_air_K(self) -> float:
        return F_to_K(self.max_induction_air_F)


TIO540 = ReferenceEngine()
