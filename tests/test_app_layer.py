"""Tests for the layers above the solver: controller fast path, missions and scoring,
diagram payload, investigations and the conservation survey."""

import math

import numpy as np
import pytest

from turbolab.game import missions as M
from turbolab.game.scoring import linear_score
from turbolab.investigations import INVESTIGATIONS
from turbolab.system.config import FAULTS, Inputs
from turbolab.system.controller import hold_manifold_pressure
from turbolab.system.turbo_system import solve
from turbolab.thermo.units import INHG
from turbolab.validation.benchmarks import conservation_survey
from turbolab.viz.schematic import diagram_payload, info_cards


# ---------------------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [dict(), dict(altitude_ft=10_000, map_target_inHg=38.0),
                                dict(altitude_ft=18_000, isa_dev_K=-10.0), dict(altitude_ft=10_000, rpm=2200.0, phi=1.0,
                                                                                 map_target_inHg=30.0),
                                dict(property_model="constant", altitude_ft=5_000)])
def test_direct_controller_matches_nested_brent(kw):
    inp = Inputs(**kw)
    target = inp.map_target_inHg * INHG
    a = hold_manifold_pressure(inp, target, direct=True)
    b = hold_manifold_pressure(inp, target, direct=False)
    assert a.control["controller"] == "direct"
    assert b.control["controller"] == "nested Brent"
    assert a.map_Pa == pytest.approx(target, rel=1e-9)
    assert a.wastegate_opening == pytest.approx(b.wastegate_opening, abs=1e-8)
    assert a.P_b == pytest.approx(b.P_b, rel=1e-8)


# ---------------------------------------------------------------------------------------
# physics identities used in the investigation findings
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["nasa", "constant"])
def test_intercooler_heat_equals_eps_times_compressor_work(model):
    # ram air enters at T1 and the charge is C_min (ram ratio > 1): Q_ic = eps m_a [h(T2) - h(T1)] = eps W_c
    s = solve(Inputs(property_model=model, ic_effectiveness=0.65, ram_air_ratio=1.5))
    assert s.Q_ic / s.W_c == pytest.approx(0.65, rel=1e-12)


def test_speed_density_air_flow_inverse_to_T3_at_fixed_map():
    a, b = solve(Inputs(ic_effectiveness=0.0)), solve(Inputs(ic_effectiveness=0.95))
    assert a.control["status"] == b.control["status"] == "holding"
    assert b.m_a / a.m_a == pytest.approx(a.stations["3"].T / b.stations["3"].T, rel=1e-10)


def test_constant_cp_compressor_power_independent_of_isa_deviation():
    # w_c and T3 both scale with T1 at fixed pressure ratio; m_a scales with 1/T3
    a = solve(Inputs(property_model="constant", isa_dev_K=0.0))
    b = solve(Inputs(property_model="constant", isa_dev_K=30.0))
    assert a.control["status"] == b.control["status"] == "holding"
    assert b.W_c == pytest.approx(a.W_c, rel=1e-9)
    assert b.comp.w / a.comp.w == pytest.approx(b.T1 / a.T1, rel=1e-12)


# ---------------------------------------------------------------------------------------
# missions and scoring
# ---------------------------------------------------------------------------------------
def test_linear_score_limits():
    assert linear_score(0.1, 0.25, 4.0) == 1.0
    assert linear_score(5.0, 0.25, 4.0) == 0.0
    assert linear_score(2.125, 0.25, 4.0) == pytest.approx(0.5)
    assert linear_score(24_000, 24_000, 20_600) == 1.0  # "higher is better" form


def test_climb_flown_with_the_controller_schedule_scores_full_marks():
    sched = M.climb_reference_schedule()
    records = [M.climb_point(z, w) for z, w in sched]
    res = M.evaluate_climb(records)
    assert res.complete and res.score > 99.0
    assert max(abs(r["map_inHg"] - M.CLIMB_TARGET_INHG) for r in records) < 1e-6


def test_climb_with_a_fixed_gate_fails_tracking():
    records = [M.climb_point(float(z), 0.3) for z in M.climb_altitudes()]
    res = M.evaluate_climb(records)
    assert not res.complete and res.score < 40.0


def test_critical_altitude_mission_rewards_the_right_turbine():
    stock, _ = M.evaluate_critical(1.0)
    good, info = M.evaluate_critical(0.95)
    assert not stock.complete
    assert good.complete and info["critical_altitude_ft"] >= M.CRIT_TARGET_FT
    assert good.score > stock.score


def test_hotday_mission():
    weak, _ = M.evaluate_hotday(M.HOT_BASE)
    strong, s = M.evaluate_hotday(M.HOT_BASE.with_(ic_effectiveness=0.9))
    assert not weak.complete
    assert strong.complete and s.P_b > 0


@pytest.mark.parametrize("fault", M.TROUBLE_FAULTS)
def test_troubleshooter_scoring(fault):
    first_time = M.evaluate_trouble(fault, [fault])
    wrong = [f for f in M.TROUBLE_FAULTS if f != fault][0]
    second = M.evaluate_trouble(fault, [wrong, fault])
    unsolved = M.evaluate_trouble(fault, [wrong])
    assert first_time.score == pytest.approx(100.0)
    assert second.score == pytest.approx(100 * (0.8 * (1 - M.WRONG_GUESS_PENALTY) + 0.2))
    assert not unsolved.complete and unsolved.score == 0.0
    rows = M.trouble_readings(fault)
    assert len(rows) == 11
    assert fault in M.FAULT_SIGNATURES and fault in FAULTS


def test_economy_optimum_scores_full_marks():
    opt = M.economy_optimum()
    inp = M.ECO_BASE.with_(rpm=opt["rpm"], phi=1.0, map_target_inHg=opt["map_inHg"])
    res, s = M.evaluate_economy(inp, opt)
    assert res.complete and res.score == pytest.approx(100.0, abs=0.5)
    rich, _ = M.evaluate_economy(M.ECO_BASE.with_(phi=1.3), opt)
    assert rich.score < res.score


# ---------------------------------------------------------------------------------------
# diagram payload
# ---------------------------------------------------------------------------------------
def test_payload_flows_conserve_mass():
    s = solve(Inputs(altitude_ft=8_000))
    f = diagram_payload(s)["flows"]
    assert sum(f[f"run{n}"]["m"] for n in range(1, 7)) == pytest.approx(s.m_a, rel=1e-12)
    assert sum(f[f"stub{n}"]["m"] for n in range(1, 7)) == pytest.approx(s.m_e, rel=1e-12)
    assert f["turb"]["m"] + f["wg"]["m"] + f["leak"]["m"] == pytest.approx(s.m_e, rel=1e-12)
    assert f["tail"]["m"] == pytest.approx(s.m_e, rel=1e-12)
    assert f["plen_a"]["m"] == pytest.approx(s.m_a, rel=1e-12)


def test_mask_hides_fault_evidence():
    s = solve(M.TROUBLE_BASE.with_(fault="exhaust_leak"))
    plain, masked = info_cards(s), info_cards(s, mask=True)
    words = ("Isentropic efficiency", "Isentropic exit", "Effectiveness", "Mechanical efficiency", "Overall η",
             "Controller")
    assert any(r[0].startswith(words) for k in ("compressor", "turbine") for r in plain[k]["rows"])
    for k in ("compressor", "turbine", "intercooler", "shaft", "wastegate"):
        assert not any(r[0].startswith(words) for r in masked[k]["rows"])
    assert diagram_payload(s, mask=True)["flows"]["leak"]["m"] == 0.0
    assert diagram_payload(s)["flows"]["leak"]["m"] > 0.0


def test_payload_when_stopped_and_naturally_aspirated():
    off = diagram_payload(solve(Inputs(engine_running=False)))
    assert off["flows"] == {} and off["status_text"] == "ENGINE STOPPED"
    na = diagram_payload(solve(Inputs(turbocharged=False)))
    assert "turb" not in na["flows"] and na["turbocharged"] is False


# ---------------------------------------------------------------------------------------
# investigations and survey
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", list(INVESTIGATIONS))
def test_investigation_builds_figures_and_numeric_findings(key):
    inv = INVESTIGATIONS[key]()
    assert len(inv.figures) >= 3 and len(inv.findings) >= 4
    for text in inv.findings:
        assert "nan" not in text.lower().replace("nanc", "")  # no unformatted NaN in the text
        assert any(ch.isdigit() for ch in text)
    assert inv.table is not None and len(inv.table) > 3


def test_conservation_survey_has_no_failures():
    rows, summary = conservation_survey()
    assert summary["operating points"] == 108
    assert summary["checks failed"] == 0
    for r in rows:
        if r["Group"] != "2nd law":
            assert r["Worst over grid"] < 1e-10
        else:
            assert r["Worst over grid"] >= -1e-12
    assert math.isfinite(summary["smallest S_gen (scaled)"])
    assert np.isfinite([r["Worst over grid"] for r in rows]).all()
