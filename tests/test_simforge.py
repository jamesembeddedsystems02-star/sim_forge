import json

import numpy as np
import pytest

from simforge import SOLVERS, run
from simforge.agent import ask
from simforge.cli import main


@pytest.mark.parametrize("name", SOLVERS)
def test_defaults_pass_validation(name):
    assert run(name)[1].passed


def test_heat_error_falls_at_second_order():
    coarse = run("heat_rod", {"points": 11, "steps": 2000})[1].error
    fine = run("heat_rod", {"points": 21, "steps": 2000})[1].error
    assert coarse / fine == pytest.approx(4, rel=0.1)


def test_coarse_run_fails_the_gate():
    assert not run("heat_rod", {"points": 5, "time": 1000})[1].passed


def test_nan_fails_the_gate():
    result = run("heat_rod")[1]
    result.y = np.full_like(result.y, np.nan)
    assert not result.passed


@pytest.mark.parametrize("damping", [0, 2 * np.sqrt(300 * 20000), 50000])
def test_undamped_critical_and_overdamped(damping):
    assert run("mass_spring_damper", {"damping": damping})[1].passed


def test_beam_matches_hand_formulas():
    params, result = run("cantilever_beam")
    w, length = params["load"], params["length"]
    ei = params["youngs_modulus"] * params["second_moment"]
    assert result.summary["tip_deflection_m"] == pytest.approx(w * length**4 / (8 * ei))
    assert abs(result.summary["root_moment_Nm"]) == pytest.approx(w * length**2 / 2)


@pytest.mark.parametrize("given", [
    {"length": -1}, {"length": float("nan")}, {"points": 10.5}, {"colour": 1}, {"peak": "hot"},
])
def test_bad_parameters_are_rejected(given):
    with pytest.raises(ValueError):
        run("heat_rod", given)


def reply(arguments):
    return {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": {
        "name": "mass_spring_damper", "arguments": json.dumps(arguments)}}]}


def test_agent_corrects_itself_after_an_error():
    replies = iter([reply({"mass": -5}), reply({"mass": 250})])
    seen = []

    def fake_chat(messages):
        seen.append(len(messages))
        return next(replies)

    name, params, result = ask("250 kg quarter car", chat=fake_chat)
    assert name == "mass_spring_damper" and params["mass"] == 250 and result.passed
    assert seen == [2, 4]


def test_agent_reports_when_no_solver_fits():
    with pytest.raises(RuntimeError, match="No solver"):
        ask("weather", chat=lambda m: {"content": "No solver for that."})


def test_cli_writes_outputs_and_signals_failure(tmp_path):
    assert main(["run", "cantilever_beam", "--out", str(tmp_path)]) == 0
    assert {p.suffix for p in tmp_path.iterdir()} == {".csv", ".json", ".png"}
    assert main(["run", "heat_rod", "points=5", "time=1000", "--out", str(tmp_path)]) == 2
    assert main(["run", "nope"]) == 1
