"""ISA troposphere against tabulated standard values."""
import pytest

from turbolab.thermo.atmosphere import AtmosphereRangeError, isa, isa_ft, pressure_altitude_m


@pytest.mark.parametrize("z,T,p", [(0.0, 288.15, 101_325.0), (3048.0, 268.338, 69_682.0),
                                   (6096.0, 248.526, 46_563.0), (11_000.0, 216.65, 22_632.06)])
def test_isa_table(z, T, p):
    a = isa(z)
    assert a.T == pytest.approx(T, abs=1e-3)
    assert a.p == pytest.approx(p, rel=2e-5)


def test_sea_level_density():
    assert isa(0.0).rho == pytest.approx(1.2250, abs=1e-4)


def test_temperature_deviation_keeps_pressure():
    std, hot = isa_ft(8000.0), isa_ft(8000.0, 25.0)
    assert hot.p == std.p
    assert hot.T == pytest.approx(std.T + 25.0)
    assert hot.rho < std.rho


def test_pressure_altitude_inverse():
    for z in (0.0, 1500.0, 7000.0, 10_500.0):
        assert pressure_altitude_m(isa(z).p) == pytest.approx(z, abs=1e-6)


def test_out_of_range():
    with pytest.raises(AtmosphereRangeError):
        isa(12_000.0)
