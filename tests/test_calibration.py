"""The calibrated model reproduces the published Lycoming TIO-540-AE2A data."""
import pytest

from turbolab.engine.reference_engine import TIO540
from turbolab.system.config import Inputs
from turbolab.system.controller import critical_altitude
from turbolab.system.turbo_system import reference_rated_inputs, solve
from turbolab.thermo.units import HP, INHG, K_to_F, bsfc_si_to_lb_hp_h


def test_rated_power_and_bsfc():
    s = solve(reference_rated_inputs())
    assert s.P_b / HP == pytest.approx(350.0, abs=0.01)
    assert bsfc_si_to_lb_hp_h(s.eng.bsfc) == pytest.approx(0.65, abs=1e-4)
    assert s.map_Pa / INHG == pytest.approx(42.0, abs=1e-6)


def test_critical_altitude():
    ca = critical_altitude(Inputs())
    assert ca["status"] == "ok"
    assert ca["value_ft"] == pytest.approx(TIO540.critical_altitude_ft, abs=5.0)


def test_peak_and_full_rich_tit():
    peak = K_to_F(solve(Inputs(phi=1.0)).T4)
    rich = K_to_F(solve(Inputs()).T4)
    assert peak == pytest.approx(1750.0, abs=0.05)
    assert peak - rich == pytest.approx(350.0, abs=0.05)


def test_tit_peaks_near_stoichiometric():
    t = {ph: solve(Inputs(phi=ph)).T4 for ph in (0.85, 0.95, 1.0, 1.05, 1.3)}
    assert t[1.0] == max(t.values())


def test_fuel_flow_close_to_published():
    s = solve(reference_rated_inputs())
    from turbolab.thermo.units import kgps_to_gph
    assert kgps_to_gph(s.m_f) == pytest.approx(TIO540.rated_fuel_gph, rel=0.03)
