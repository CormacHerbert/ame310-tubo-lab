"""Single devices against hand calculations and limiting cases."""
import math

import pytest

from turbolab.devices.compressor import compressor
from turbolab.devices.intercooler import intercooler
from turbolab.devices.mixer import mixer
from turbolab.devices.restriction import critical_pressure_ratio, mass_flow, psi, psi_max
from turbolab.devices.turbine import turbine
from turbolab.devices.wastegate import wastegate
from turbolab.thermo.properties import ConstantCpAir, NasaAir

COLD = ConstantCpAir()
AIR = NasaAir()
K = 1005.0 / (1005.0 - 287.0)


def test_compressor_cold_air_standard():
    c = compressor(COLD, 288.15, 1e5, 3e5, 0.72, 0.25)
    T2s = 288.15 * 3 ** ((K - 1) / K)
    assert c.T2s == pytest.approx(T2s, rel=1e-12)
    assert c.T2 == pytest.approx(288.15 + (T2s - 288.15) / 0.72, rel=1e-12)
    assert c.W == pytest.approx(0.25 * 1005.0 * (c.T2 - 288.15), rel=1e-12)
    assert c.S_gen > 0


def test_turbine_cold_air_standard():
    t = turbine(COLD, 1100.0, 3e5, 1e5, 0.7, 0.27)
    T5s = 1100.0 / 3 ** ((K - 1) / K)
    assert t.T5 == pytest.approx(1100.0 - 0.7 * (1100.0 - T5s), rel=1e-12)
    assert t.W == pytest.approx(0.27 * 1005.0 * (1100.0 - t.T5), rel=1e-12)
    assert t.S_gen > 0


@pytest.mark.parametrize("gas", [AIR, COLD])
def test_isentropic_devices_generate_no_entropy(gas):
    assert abs(compressor(gas, 260.0, 5e4, 1.6e5, 1.0, 1.0).S_gen) < 1e-9
    assert abs(turbine(gas, 1050.0, 1.6e5, 5e4, 1.0, 1.0).S_gen) < 1e-9


def test_intercooler_limits_and_balance():
    hot = intercooler(AIR, 420.0, 2e5, 0.25, 280.0, 0.375, 0.65, 0.03)
    assert hot.Q == pytest.approx(0.25 * (AIR.h(420.0) - AIR.h(hot.T3)), rel=1e-10)
    assert hot.Q == pytest.approx(0.375 * (AIR.h(hot.Tc_out) - AIR.h(280.0)), rel=1e-10)
    assert hot.p3 == pytest.approx(2e5 * 0.97)
    assert hot.S_gen > 0
    assert intercooler(AIR, 420.0, 2e5, 0.25, 280.0, 0.375, 0.0, 0.0).T3 == 420.0
    assert intercooler(AIR, 420.0, 2e5, 0.25, 280.0, 0.375, 1.0, 0.0).T3 == pytest.approx(280.0, abs=1e-8)
    # C_min on the cold side: the cold stream reaches the hot inlet temperature
    cmin_cold = intercooler(AIR, 420.0, 2e5, 0.25, 280.0, 0.10, 1.0, 0.0)
    assert cmin_cold.Tc_out == pytest.approx(420.0, abs=1e-8)


def test_restriction_choking():
    g = 1.4
    r_star = critical_pressure_ratio(g)
    assert r_star == pytest.approx(0.528282, abs=1e-6)
    assert psi(r_star, g) == pytest.approx(psi_max(g), rel=1e-12)
    assert psi(0.2, g) == pytest.approx(psi_max(g), rel=1e-12)
    assert psi(1.0, g) == 0.0
    # mass flow is continuous and monotonic in upstream pressure
    flows = [mass_flow(1e-3, p, 900.0, 1e5, g, 287.0) for p in (1.01e5, 1.2e5, 1.5e5, 1.9e5, 2.5e5)]
    assert all(b > a for a, b in zip(flows, flows[1:]))
    assert mass_flow(1e-3, 0.99e5, 900.0, 1e5, g, 287.0) == 0.0


def test_wastegate_is_isenthalpic_and_irreversible():
    w = wastegate(AIR, 1000.0, 1.5e5, 1e5, 0.1, 0.4, 3e-4)
    assert w.T6 == pytest.approx(1000.0, abs=1e-9)
    assert w.S_gen == pytest.approx(0.1 * AIR.R * math.log(1.5), rel=1e-10)


def test_mixer_energy_and_entropy():
    m = mixer(AIR, 0.2, 900.0, 0.1, 1100.0, 1e5)
    assert 0.3 * AIR.h(m.T7) == pytest.approx(0.2 * AIR.h(900.0) + 0.1 * AIR.h(1100.0), rel=1e-12)
    assert m.S_gen > 0
    assert mixer(AIR, 0.2, 900.0, 0.1, 900.0, 1e5).S_gen == pytest.approx(0.0, abs=1e-10)


def test_invalid_efficiency_rejected():
    with pytest.raises(ValueError):
        compressor(AIR, 288.0, 1e5, 2e5, 0.0, 1.0)
    with pytest.raises(ValueError):
        turbine(AIR, 1000.0, 2e5, 1e5, 1.2, 1.0)
