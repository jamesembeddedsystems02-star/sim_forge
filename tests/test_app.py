import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from simforge.app import Desktop


@pytest.fixture(scope="module")
def desktop(tmp_path_factory):
    os.environ["SIMFORGE_HOME"] = str(tmp_path_factory.mktemp("home"))
    server = Desktop(tmp_path_factory.mktemp("work"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.engine.process.kill()


def post(desktop, path, body=None, **headers):
    request = urllib.request.Request(
        f"http://127.0.0.1:{desktop.server_port}/api/{path}", json.dumps(body or {}).encode(),
        {"X-SimForge-Token": desktop.token, **headers})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response:
        return response.read().decode()


def run(desktop, code, name=None):
    events = [json.loads(line) for line in
              post(desktop, "run", {"code": code, "name": name}).splitlines()]
    text = {kind: "".join(d for k, d in events if k == kind) for kind in ("out", "err")}
    return text["out"], text["err"], events[-1][1]


def status(desktop, *args, **kwargs):
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(desktop, *args, **kwargs)
    return caught.value.code


def test_echo_and_semicolon(desktop):
    run(desktop, "clear")
    assert run(desktop, "a = 3")[0] == "a = 3\n"
    out, err, state = run(desktop, "b = a * 2;")
    assert (out, err) == ("", "")
    assert run(desktop, "b + 1")[0] == "ans = 7\n"
    assert [v["name"] for v in state["variables"]] == ["a", "b"]


def test_clear_restores_builtins(desktop):
    run(desktop, "pi = 3; q = 1;")
    run(desktop, "clear pi q")
    assert run(desktop, "pi")[0].startswith("pi = 3.14159")
    assert "NameError" in run(desktop, "q")[1]


def test_symbolic_maths_and_formulas(desktop):
    run(desktop, "syms x")
    assert run(desktop, "sp.diff(x**3, x)")[0] == "ans = 3*x**2\n"
    assert run(desktop, 'formula("kinetic_energy", m=2, v=3)')[0] == "ans = 9.0\n"
    assert "michaelis_menten_rate" in run(desktop, 'formulas("biology")')[0]
    run(desktop, "clear")


def test_hold_controls_overlay(desktop):
    run(desktop, "close all")
    run(desktop, "plot([1, 2]); plot([2, 1]);")
    assert run(desktop, "len(plt.gca().lines)")[0] == "ans = 1\n"
    run(desktop, "hold on")
    run(desktop, "plot([3, 3]);")
    assert run(desktop, "len(plt.gca().lines)")[0] == "ans = 2\n"
    run(desktop, "hold off")
    assert run(desktop, "close all")[2]["figures"] == []


def test_studies_and_animation_in_the_desktop(desktop):
    events = post(desktop, "run", {"code": 'animate("pendulum", angle=20);', "name": None})
    page = [d for k, d in map(json.loads, events.splitlines()) if k == "animation"]
    assert page and "<canvas>" in page[0]
    out, err, _ = run(desktop, 'sweep("nerve_impulse", current=list(range(8, 40)), time=[60]);')
    assert out.count("True") == 32 and not err  # long enough to use several processes
    run(desktop, "clear")


def test_script_error_shows_user_line_only(desktop):
    _, err, _ = run(desktop, "x = 1\ny = x / 0\n", "model.py")
    assert 'File "model.py", line 2' in err and "y = x / 0" in err
    assert "engine.py" not in err


def test_simulation_is_validated_and_plotted(desktop):
    out, err, state = run(desktop, 'r = simulate("heat_rod", time=300);')
    assert "validation: PASSED" in out and not err
    assert state["figures"] and "r" in [v["name"] for v in state["variables"]]


@pytest.mark.parametrize("code", [
    "while True: pass",
    "import signal as s; s.signal(s.SIGINT, s.SIG_IGN)\nwhile True: pass",
])
def test_stop(desktop, code):
    done = []
    thread = threading.Thread(target=lambda: done.append(run(desktop, code, "loop.py")))
    thread.start()
    time.sleep(1)
    assert status(desktop, "run", {"code": "1"}) == 409
    post(desktop, "stop")
    thread.join(30)
    assert done and done[0][1]
    assert run(desktop, "1 + 1")[0] == "ans = 2\n"


def test_worker_crash_recovers(desktop):
    assert "restarted" in run(desktop, "import os; os._exit(1)")[1]
    assert run(desktop, "1 + 1")[0] == "ans = 2\n"


def test_files(desktop):
    post(desktop, "save", {"name": "a.py", "text": "x = 'తెలుగు'"})
    assert json.loads(post(desktop, "open", {"name": "a.py"}))["text"] == "x = 'తెలుగు'"
    assert json.loads(post(desktop, "state"))["files"] == ["a.py"]
    assert status(desktop, "save", {"name": "a.py", "text": ""}) == 409
    assert status(desktop, "save", {"name": "../a.py", "text": ""}) == 400


def test_lab_token_cannot_run_code(desktop):
    lab = {"X-SimForge-Token": desktop.lab_token}
    flight = json.loads(post(desktop, "simulate", {"name": "aircraft_flight", "params": {}}, **lab))
    assert flight["passed"] and len(flight["tracks"]["speed"]) == len(flight["x"])
    arms = {"arm": [[1, 0], [1, 0]]}
    body = {"body_mass": 75, "height": 1.75, "load": 10, "arms": arms}
    assert json.loads(post(desktop, "arms", body, **lab))["arm"]["shoulder"] > 0
    for path in ("run", "save", "open", "state"):
        assert status(desktop, path, {"code": "1", "name": "a.py"}, **lab) == 403


def test_other_sites_cannot_run_code(desktop):
    assert status(desktop, "run", {"code": "1"}, **{"X-SimForge-Token": "wrong"}) == 403
    assert status(desktop, "run", {"code": "1"}, Host="evil.example") == 403
