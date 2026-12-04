"""Main menu."""

from __future__ import annotations

import streamlit as st

from turbolab.engine.reference_engine import TIO540
from turbolab.system.config import Inputs
from turbolab.thermo.units import HP, INHG, K_to_F
from turbolab.ui import nav, style
from turbolab.ui.state import critical_altitude_cached, solve_cached
from turbolab.viz.schematic import engine_diagram

MODES = [
    ("lab", "Free Play Lab", ":material/science:",
     "Fly the engine yourself. Start and stop it, climb, change the weather, the mixture, the wastegate and every "
     "component efficiency, and watch the flow, the temperatures and the energy balance respond."),
    ("missions", "Mission Mode", ":material/flag:",
     "Five engineering challenges: hold boost through a climb, size a turbine for altitude, make take-off power on a "
     "hot day, find a hidden fault, and cruise on the least fuel. Scored on engineering criteria."),
    ("compare", "Comparison Mode", ":material/compare_arrows:",
     "Two complete operating cases side by side: station states, energy transfers, efficiencies and T–s diagrams."),
    ("investigations", "Investigations", ":material/query_stats:",
     "Seven parameter studies (altitude, intercooling, efficiencies, mixture, hot day, specific heats, turbine size) "
     "with computed findings, plus a custom sweep builder."),
    ("theory", "Theory & Validation", ":material/menu_book:",
     "Every governing equation, the assumptions and numerical methods, and the evidence: conservation checks, "
     "benchmarks against published tables and the manufacturer's data."),
]


def render() -> None:
    sol, _ = solve_cached(Inputs())
    style.inject(sol.T1, sol.T4)
    style.hero("Turbocharged Aircraft Engine Virtual Lab",
               f"A thermodynamics laboratory built around the turbocharging loop of a {TIO540.name} "
               f"({TIO540.rated_power_hp:.0f} hp flat-six): compressor, intercooler and turbine as steady-flow devices, "
               "coupled through the shaft and the exhaust they share. AME 310 final project.")
    ca = critical_altitude_cached(Inputs())
    k = st.columns(5)
    k[0].metric("Rated power (model)", f"{sol.P_b / HP:.0f} hp", "published 350 hp", delta_color="off", delta_arrow="off")
    k[1].metric("Manifold pressure", f"{sol.map_Pa / INHG:.1f} in. Hg", "sea level, 2500 rpm", delta_color="off", delta_arrow="off")
    k[2].metric("Critical altitude", f"{ca['value_ft']:,.0f} ft", "published 20,600 ft", delta_color="off", delta_arrow="off")
    k[3].metric("Compressor pressure ratio", f"{sol.comp.pressure_ratio:.2f}", "at sea level", delta_color="off", delta_arrow="off")
    k[4].metric("Turbine inlet temperature", f"{K_to_F(sol.T4):,.0f} °F", "full rich, take-off", delta_color="off", delta_arrow="off")
    style.heat_band()
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("#### Choose a mode")
        for key, title, icon, text in MODES:
            with st.container(border=True):
                st.page_link(nav.PAGES[key], label=f"**{title}**", icon=icon)
                st.markdown(f"<span class='tl-muted'>{text}</span>", unsafe_allow_html=True)
    with right:
        st.markdown("#### The engine at take-off (sea level, standard day)")
        engine_diagram(sol, key="home_diag")
        st.caption("Each dot is the same mass of gas: close spacing means dense gas, fast dots mean a high volume "
                   "flow, and the colour is the temperature. Click any component or numbered station.")
        st.markdown("""
**Reading the diagram.** Ambient air (1) is compressed (2), cooled by ram air in the intercooler (3) and drawn into the
six cylinders. Hot exhaust (4) either expands through the turbine (5), which drives the compressor on a common shaft, or
bypasses it through the wastegate (6). Both streams rejoin in the tailpipe (7). Closing the wastegate raises boost; the
controller does this automatically as the aircraft climbs.
""")


__all__ = ["render"]
