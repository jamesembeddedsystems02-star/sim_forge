import json
import math
import re

import numpy as np
import pytest

from simforge import SOLVERS, analyze_failures, animation, run, sensitivity, sweep, uncertainty
from simforge.cli import main
from simforge.history import recall
from simforge.space import atmosphere
from simforge.study import ORING_DAMAGE, ORING_TEMPERATURE, run_many


def summary(name, given=None):
    return run(name, given)[1].summary


def test_challenger_matches_published_fit():
    # Published coefficients for this data set: 15.0429 and -0.2322.
    found = summary("challenger_oring")
    assert found["intercept"] == pytest.approx(15.0429, abs=1e-4)
    assert found["slope"] == pytest.approx(-0.2322, abs=1e-4)
    risk = analyze_failures(ORING_TEMPERATURE, ORING_DAMAGE, 31)
    assert risk["chance_of_failure"] > 0.99 and risk["outside_past_experience"]
    assert analyze_failures(ORING_TEMPERATURE, ORING_DAMAGE, 75)["chance_of_failure"] < 0.15


@pytest.mark.parametrize("x, y", [([1, 2, 3], [0, 1, 0]), ([1, 2, 3, 4, 5], [0, 0, 0, 0, 0]),
                                  ([1, 2, 3, 4, 5], [0, 0, 0, 1, 1]),
                                  ([1, 2, 3, 4, 5], [0, 2, 0, 1, 1])])
def test_unusable_failure_records(x, y):
    with pytest.raises(ValueError):
        analyze_failures(x, y, 3)


def test_standard_atmosphere_and_shuttle_ascent():
    # US Standard Atmosphere 1976 tables, geometric height.
    density, pressure, _ = atmosphere(np.array([0, 5000, 15000, 30000, 45000]))
    assert density == pytest.approx([1.225, 0.73643, 0.19476, 0.018410, 0.0019663], rel=2e-3)
    assert pressure == pytest.approx([101325, 54048, 12111, 1197.0, 149.10], rel=2e-3)
    # Challenger broke up after 73 s at about 14 km (Rogers Commission). This is a rough
    # model with average thrust, so it only has to be close.
    flight = run("rocket_ascent")[1]
    assert np.interp(73, flight.x, flight.y) == pytest.approx(14, abs=2)


def test_known_values():
    assert summary("satellite_orbit", {"lowest": 35786, "highest": 35786})[
        "period_min"] == pytest.approx(1436, abs=2)  # geostationary, 6371 km Earth radius
    assert summary("pipe_pressure_drop", {"roughness": 0, "diameter": 100, "max_speed": 1.0020,
                                          "density": 998, "viscosity": 1e-3})[
        "friction_factor"] == pytest.approx(0.0180, abs=2e-4)  # Moody chart, Re = 1e5
    chaos = summary("chaos_analysis")
    assert chaos["growth_at_highest_r"] == pytest.approx(math.log(2), abs=0.01)
    assert chaos["first_chaotic_r"] == pytest.approx(3.57, abs=0.01)
    assert summary("climate_warming")["final_warming_C"] == pytest.approx(3.28, abs=0.01)


def test_thin_tile_lets_heat_through():
    assert "passes_aluminium_limit_177C_after_s" not in summary("shuttle_tile")
    assert summary("shuttle_tile", {"thickness": 20})["passes_aluminium_limit_177C_after_s"] < 120


@pytest.mark.parametrize("name, given", [
    ("shuttle_tile", {"thickness": 5, "time": 60}), ("reentry_heating", {"angle": 90}),
    ("satellite_orbit", {"highest": 380000, "orbits": 3}), ("neuron_network", {"neurons": 12}),
    ("drug_level", {"doses": 50, "half_life": 100}), ("fluid_vortex", {"grid": 64}),
    ("blood_pressure", {"heart_rate": 200}), ("ai_growth_scenario", {"power": 1.5, "time": 5}),
    ("ai_growth_scenario", {"power": 0.5}), ("neural_network_training", {"hidden": 20}),
    ("pid_control", {"ki": 0}), ("pid_control", {"kp": 100, "ki": 50, "kd": 20}),
    ("vehicle_steering", {"front_stiffness": 100000, "speed": 60}),
    ("climate_warming", {"co2": 280}), ("quantum_to_human", {}),
])
def test_other_cases_pass_validation(name, given):
    assert run(name, given)[1].passed


@pytest.mark.parametrize("name, given, message", [
    ("pid_control", {"ki": 100, "kd": 0, "time": 100}, "unstable"),
    ("vehicle_steering", {"front_stiffness": 150000, "speed": 250}, "unstable"),
    ("rocket_ascent", {"vacuum_thrust": 1e6}, "cannot lift off"),
    ("ai_growth_scenario", {"power": 2}, "infinity"),
])
def test_impossible_cases_are_explained(name, given, message):
    with pytest.raises(ValueError, match=message):
        run(name, given)


def test_sensitivity_matches_the_formula():
    # Small-angle period = 2 pi sqrt(length / gravity).
    rows = {r["input"]: r["effect"] for r in
            sensitivity("pendulum", "small_angle_period_s", change=0.01)}
    assert rows["length"] == pytest.approx(0.5, abs=1e-3)
    assert rows["gravity"] == pytest.approx(-0.5, abs=1e-3)
    with pytest.raises(ValueError, match="choose from"):
        sensitivity("pendulum", "nonsense")


def test_uncertainty_matches_theory():
    found = uncertainty("battery_heating", "heat_W", {"resistance": 0.1}, limit=5.4, runs=2000)
    assert found["mean"] == pytest.approx(5.4, rel=0.02)
    assert found["standard_deviation"] == pytest.approx(0.54, rel=0.1)
    assert found["chance_above_limit"] == pytest.approx(0.5, abs=0.06)


def test_all_cores_give_the_same_answers_as_one():
    inputs = [{"current": float(c), "time": 60} for c in range(8, 32)]
    assert run_many("nerve_impulse", inputs, cores=2) == run_many("nerve_impulse", inputs, cores=1)
    assert len(sweep("pendulum", {"angle": [10, 20], "length": [1, 2, 3]})) == 6


@pytest.mark.parametrize("name", SOLVERS)
def test_animation_holds_the_result(name):
    result = run(name)[1]
    page = animation(name, result)
    data = json.loads(re.search(r'json">(.*?)</script>', page, re.S)[1])
    assert data["y"] == result.y.tolist() and data["passed"]


def test_command_line_and_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMFORGE_HOME", str(tmp_path))
    assert main(["animate", "pendulum", "angle=30", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "pendulum.html").exists()
    assert recall("pendulum")[0]["inputs"]["angle"] == 30
    records = tmp_path / "records.csv"
    records.write_text("temperature,failed\n" + "\n".join(
        f"{t},{d}" for t, d in zip(ORING_TEMPERATURE, ORING_DAMAGE)))
    assert main(["failures", str(records), "--at", "31"]) == 0
    assert main(["sensitivity", "pid_control", "overshoot_percent"]) == 0
    assert main(["uncertainty", "exosuit_arm", "motor_torque_Nm", "--spread", "load=10",
                 "--runs", "50"]) == 0
    assert "chance_of_failure: 0.99" in capsys.readouterr().out
