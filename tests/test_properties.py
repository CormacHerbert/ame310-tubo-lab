"""Property model: NASA polynomials against JANAF and Cengel Table A-17, inversions."""
import math

import numpy as np
import pytest

from turbolab.thermo.properties import ConstantCpAir, NasaAir, get_gas, species_cp_molar, species_s0_molar
from turbolab.validation.benchmarks import CENGEL_A17, JANAF

AIR = NasaAir()


@pytest.mark.parametrize("sp,T,cp,s", JANAF)
def test_species_against_janaf(sp, T, cp, s):
    assert species_cp_molar(sp, T) == pytest.approx(cp, rel=5e-4)
    assert species_s0_molar(sp, T) == pytest.approx(s, rel=1e-4)


@pytest.mark.parametrize("T", [400, 500, 600, 800, 1000, 1200])
def test_air_differences_against_table_a17(T):
    h_tab, s_tab = CENGEL_A17[T]
    dh = (AIR.h(T) - AIR.h(300.0)) / 1e3
    ds = (AIR.s0(T) - AIR.s0(300.0)) / 1e3
    assert dh == pytest.approx(h_tab - 300.19, rel=1.5e-3)
    assert ds == pytest.approx(s_tab - 1.70203, rel=1.5e-3)


def test_gas_constant_and_gamma():
    assert AIR.R == pytest.approx(287.1, abs=0.1)
    assert AIR.gamma(300.0) == pytest.approx(1.400, abs=2e-3)
    assert AIR.gamma(1000.0) == pytest.approx(1.336, abs=4e-3)


def test_polynomial_continuity_at_1000K():
    for f in (AIR.cp, AIR.h, AIR.s0):
        assert f(1000.0 - 1e-9) == pytest.approx(f(1000.0 + 1e-9), rel=1e-6)


@pytest.mark.parametrize("gas", [NasaAir(), ConstantCpAir()])
@pytest.mark.parametrize("T", [220.0, 300.0, 650.0, 999.9, 1000.1, 1400.0])
def test_inversions_round_trip(gas, T):
    assert gas.T_from_h(gas.h(T)) == pytest.approx(T, abs=1e-8)
    assert gas.T_from_s0(gas.s0(T)) == pytest.approx(T, abs=1e-8)


def test_isentropic_relation():
    T2s = AIR.T_isentropic(288.15, 1e5, 3e5)
    assert AIR.s(T2s, 3e5) == pytest.approx(AIR.s(288.15, 1e5), abs=1e-9)


def test_constant_cp_matches_closed_form():
    g = ConstantCpAir()
    k = 1005.0 / (1005.0 - 287.0)
    assert g.T_isentropic(300.0, 1e5, 2.5e5) == pytest.approx(300.0 * 2.5 ** ((k - 1) / k), rel=1e-12)


def test_vectorised_matches_scalar():
    T = np.array([250.0, 800.0, 1200.0])
    assert np.allclose(AIR.h(T), [AIR.h(float(t)) for t in T], rtol=1e-14)


def test_get_gas_cached_and_rejects_unknown():
    assert get_gas("nasa") is get_gas("nasa")
    with pytest.raises(ValueError):
        get_gas("steam")
