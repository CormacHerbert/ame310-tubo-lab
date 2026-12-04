"""Coupled system: conservation, second law, controller, solver independence."""
import pytest

from turbolab.system.config import FAULTS, Inputs
from turbolab.system.controller import critical_altitude, hold_manifold_pressure
from turbolab.system.limits import evaluate_alerts
from turbolab.system.turbo_system import SolverError, solve, solve_fixed
from turbolab.thermo.units import HP, INHG
from turbolab.validation.checks import all_passed, run_checks

CASES = [
    Inputs(),
    Inputs(altitude_ft=12_000),
    Inputs(altitude_ft=24_000),
    Inputs(altitude_ft=8_000, isa_dev_K=25.0),
    Inputs(altitude_ft=5_000, wastegate_mode="manual", wastegate_opening=0.7),
    Inputs(rpm=2200, phi=1.0, map_target_inHg=32.0, altitude_ft=15_000),
    Inputs(intercooler_on=False),
    Inputs(property_model="constant"),
    Inputs(eta_c=1.0, eta_t=1.0),
    Inputs(turbine_area_factor=0.8, altitude_ft=18_000),
] + [Inputs(fault=f, altitude_ft=10_000) for f in FAULTS]


@pytest.mark.parametrize("inp", CASES, ids=lambda i: f"{i.altitude_ft:.0f}ft-{i.fault}-{i.property_model}")
def test_conservation_and_second_law(inp):
    sol = solve(inp)
    checks = run_checks(sol)
    assert checks, "no checks evaluated"
    failed = [c for c in checks if not c.passed]
    assert not failed, failed


def test_mass_flows_consistent():
    s = solve(Inputs(altitude_ft=6000))
    assert s.m_e == pytest.approx(s.m_a + s.m_f, rel=1e-14)
    assert s.m_t + s.m_wg + s.m_leak == pytest.approx(s.m_e, rel=1e-10)
    assert s.stations["7"].mdot == pytest.approx(s.m_e, rel=1e-14)


def test_controller_holds_target():
    for z in (0, 8000, 16000, 20000):
        s = solve(Inputs(altitude_ft=z))
        assert s.control["status"] == "holding"
        assert s.map_Pa / INHG == pytest.approx(42.0, abs=1e-6)


def test_above_critical_altitude_gate_closed():
    s = solve(Inputs(altitude_ft=23_000))
    assert s.control["status"] == "unreachable"
    assert s.wastegate_opening == 0.0
    assert s.map_Pa / INHG < 42.0
    assert any(a.code == "critical" for a in evaluate_alerts(s))


def test_map_falls_as_wastegate_opens():
    inp = Inputs(altitude_ft=10_000)
    maps = [solve_fixed(inp, w).map_Pa for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    assert all(b < a for a, b in zip(maps, maps[1:]))


def test_critical_altitude_increases_with_turbine_efficiency():
    lo = critical_altitude(Inputs(eta_t=0.38))["value_ft"]
    hi = critical_altitude(Inputs(eta_t=0.42))["value_ft"]
    assert hi > lo


@pytest.mark.parametrize("inp", CASES[:6], ids=range(6))
def test_solver_independence(inp):
    ref = solve(inp)
    w = ref.wastegate_opening
    p1 = ref.p1
    for f in (0.8, 1.2):
        guess = (p1 + f * (ref.stations["2"].p - p1), p1 + (2 - f) * (ref.stations["4"].p - p1))
        for xtol in (1e-8, 1e-12):
            alt = solve_fixed(inp, w, method="hybr", guess=guess, xtol=xtol)
            assert alt.map_Pa == pytest.approx(ref.map_Pa, rel=1e-8)
            assert alt.P_b == pytest.approx(ref.P_b, rel=1e-8)
            assert alt.W_t == pytest.approx(ref.W_t, rel=1e-8)


def test_naturally_aspirated_and_stopped():
    na = solve(Inputs(turbocharged=False, altitude_ft=10_000))
    assert na.map_Pa == pytest.approx(na.p1)
    assert all_passed(run_checks(na))
    tc = solve(Inputs(altitude_ft=10_000))
    assert tc.P_b > na.P_b
    off = solve(Inputs(engine_running=False))
    assert off.P_b == 0.0 and not off.running
    assert off.stations["4"].T == off.T1


def test_faults_degrade_performance():
    base = solve(Inputs(altitude_ft=18_000))
    for f in ("compressor_fouled", "turbine_degraded", "exhaust_leak"):
        s = solve(Inputs(altitude_ft=18_000, fault=f))
        assert s.wastegate_opening < base.wastegate_opening or s.map_Pa < base.map_Pa - 1.0
    ic = solve(Inputs(fault="intercooler_fouled"))
    assert ic.stations["3"].T > solve(Inputs()).stations["3"].T + 10.0
    stuck = solve(Inputs(fault="wastegate_stuck", altitude_ft=10_000))
    assert stuck.control["status"] == "stuck"
    # faults are hidden: no alert names the fault
    assert all("fault" not in a.code for a in evaluate_alerts(stuck))


def test_overboost_status_when_target_too_low():
    s = hold_manifold_pressure(Inputs(), 25.0 * INHG)
    assert s.control["status"] == "overboost"
    assert s.wastegate_opening == 1.0


def test_runaway_reported_as_solver_error():
    with pytest.raises(SolverError):
        solve_fixed(Inputs(eta_t=0.9, eta_c=0.9), 0.0)


def test_isentropic_components_zero_sgen():
    s = solve(Inputs(eta_c=1.0, eta_t=1.0))
    assert abs(s.comp.S_gen) < 1e-9
    assert abs(s.turb.S_gen) < 1e-9
    assert s.wg.S_gen >= 0 and s.mix.S_gen >= 0 and s.ic.S_gen >= 0


def test_power_scales_with_manifold_pressure():
    p = [solve(Inputs(altitude_ft=10_000, map_target_inHg=m)).P_b / HP for m in (30.0, 34.0, 38.0, 42.0)]
    assert all(b > a for a, b in zip(p, p[1:]))
