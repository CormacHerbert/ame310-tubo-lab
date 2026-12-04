import numpy as np
import pytest

from turbolab.system.config import Inputs
from turbolab.system.sweeps import altitude_sweep, sweep
from turbolab.validation import benchmarks as b


def test_altitude_sweep_shapes():
    r = altitude_sweep(Inputs(), 25_000.0, 11)
    assert r.ok.all()
    gate = r.series("wastegate_pct")
    assert np.all(np.diff(gate) <= 1e-9)  # the gate closes as the aircraft climbs
    assert r.series("map_inHg")[0] == pytest.approx(42.0, abs=1e-6)
    assert r.series("map_inHg")[-1] < 42.0


def test_failed_points_are_flagged():
    r = sweep(Inputs(wastegate_mode="manual", wastegate_opening=0.0, eta_t=0.9), "eta_c", [0.9])
    assert not r.ok[0] and r.messages[0]


def test_benchmark_tables_within_tolerance():
    for row in b.atmosphere_table():
        assert abs(row["p error [%]"]) < 0.1
    for row in b.property_table():
        assert abs(row["Δh error [%]"]) < 0.15 and abs(row["Δs° error [%]"]) < 0.15
    for row in b.hand_calculations():
        assert abs(row["Difference [K]"]) < 1e-9
    for row in b.limiting_cases():
        assert abs(row["Value"]) < 1e-8


def test_solver_independence_table():
    for row in b.solver_independence():
        assert row["hybr runs converged"].split("/")[0] != "0"
        assert row["Max relative difference"] < 1e-8
