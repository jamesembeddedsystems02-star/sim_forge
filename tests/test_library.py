import http.client
import json
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from simforge import run
from simforge.external import octave, scilab
from simforge.formulas import CONSTANTS, FORMULAS, formula
from simforge.mcp import HttpHandler


class Dim:
    """A physical dimension: exponents of kg, m, s, A, K, mol."""

    def __init__(self, *powers):
        self.p = tuple(round(x, 9) + 0.0 for x in powers)

    def __mul__(self, other):
        return Dim(*(a + b for a, b in zip(self.p, dim(other).p)))

    def __truediv__(self, other):
        return Dim(*(a - b for a, b in zip(self.p, dim(other).p)))

    def __rtruediv__(self, other):
        return dim(other) / self

    def __pow__(self, n):
        if isinstance(n, Dim):  # a variable exponent: neither side may have units
            return pure(n) and pure(self)
        return Dim(*(a * n for a in self.p))

    def __add__(self, other):
        assert self.p == dim(other).p, "adding different units"
        return self

    __rmul__, __radd__, __sub__, __rsub__ = __mul__, __add__, __add__, __add__

    def __neg__(self):
        return self


def dim(x):
    return x if isinstance(x, Dim) else Dim(0, 0, 0, 0, 0, 0)


def pure(x):
    assert dim(x).p == dim(1).p, "function argument has units"
    return dim(1)


kg, m, s, A, K, mol = (Dim(*(float(i == j) for j in range(6))) for i in range(6))
N = kg * m / s**2
J, C = N * m, A * s
V, W = J / C, J / s
UNITS = dict(kg=kg, m=m, s=s, A=A, K=K, mol=mol, N=N, J=J, C=C, V=V, W=W, Pa=N / m**2,
             ohm=V / A, F=C / V, H=V * s / A, T=V * s / m**2, Hz=1 / s, rad=dim(1))


def unit(text):
    return dim(eval(text.replace("^", "**") or "1", {}, UNITS))


@pytest.mark.parametrize("name", FORMULAS)
def test_formula_units(name):
    f = FORMULAS[name]
    names = {k: unit(u) for k, (_, u) in CONSTANTS.items()}
    names |= {k: unit(u) for k, u in f.inputs.items()}
    names |= {k: pure for k in ("exp", "log", "sin", "cos", "sinh", "arcsin", "arccos")}
    names["sqrt"] = lambda x: dim(x) ** 0.5
    assert dim(eval(f.expression, {}, names)).p == unit(f.unit).p


SUN, EV = 1.98841e30, 1.602176634e-19


@pytest.mark.parametrize("name, values, expected", [
    ("escape_velocity", dict(M=5.972e24, r=6.371e6), 11186),
    ("orbital_period", dict(a=1.495979e11, M=SUN), 365.25 * 86400),
    ("schwarzschild_radius", dict(M=SUN), 2953),
    ("light_deflection", dict(M=SUN, b=6.957e8), np.radians(1.75 / 3600)),
    ("perihelion_precession_per_orbit", dict(M=SUN, a=5.7909e10, ecc=0.20563),
     np.radians(42.98 / 3600) / 415.2),
    ("hawking_temperature", dict(M=SUN), 6.17e-8),
    ("hydrogen_like_energy", dict(Z=1, n=1), -13.6057 * EV),
    ("compton_shift", dict(theta=np.pi / 2), 2.4263e-12),
    ("photon_energy", dict(lam=500e-9), 2.4797 * EV),
    ("wien_peak_wavelength", dict(T=5772), 502e-9),
    ("planck_length", {}, 1.616e-35),
    ("nernst_equation", dict(E0=1.1, T=298.15, n=2, Q=10), 1.0704),
    ("membrane_nernst_potential", dict(T=310.15, z=1, outside=5, inside=140), -0.08905),
    ("faraday_electrolysis_mass", dict(I=1, t=3600, M=0.063546, n=2), 1.1855e-3),
    ("sound_speed_gas", dict(gamma=1.4, T=293.15, M=0.0289652), 343.2),
    ("triangle_area_heron", dict(x=3, y=4, z=5), 6),
    ("quadratic_root_plus", dict(a=1, b=-5, k=6), 3),
    ("normal_density", dict(x=0, mean=0, sd=1), 0.398942),
    ("ph_from_mol_per_litre", dict(H=1e-7), 7),
    ("lc_resonance", dict(L=1e-3, C=1e-6), 5032.9),
])
def test_formula_known_values(name, values, expected):
    assert formula(name, **values) == pytest.approx(expected, rel=2e-3)


def test_oscillation_formula_uses_the_standard_phase():
    # Textbook form: sin^2(1.267 dm2[eV^2] L[km] / E[GeV])
    c = CONSTANTS["c"][0]
    p = formula("two_flavour_oscillation", sin2_2theta=1, dm2=2.5e-3 * (EV / c**2) ** 2,
                L=295e3, E=0.6e9 * EV)
    assert p == pytest.approx(np.sin(1.26693 * 2.5e-3 * 295 / 0.6) ** 2, rel=1e-4)


def test_formula_errors_and_arrays():
    assert list(formula("kinetic_energy", m=2, v=[1, 2])) == [1, 4]
    with pytest.raises(ValueError, match="missing"):
        formula("kinetic_energy", m=2)
    with pytest.raises(ValueError, match="finite"):
        formula("lorentz_factor", v=4e8)


def test_solvers_agree_with_formula_library():
    tunnel = run("quantum_tunnelling", {"barrier": 1, "width": 0.5})[1]
    i = 20
    assert tunnel.y[i] == pytest.approx(formula(
        "tunnelling_probability", V=EV, E=tunnel.x[i] * EV, a=0.5e-9,
        m=CONSTANTS["m_e"][0]), rel=1e-6)
    hole = run("black_hole_fall", {"mass": 1})[1]
    assert hole.summary["horizon_radius_km"] * 1e3 == pytest.approx(
        formula("schwarzschild_radius", M=SUN))


def test_known_physics():
    # Constant 1 g for 10 Earth years; about 3 years pass on board.
    assert run("time_dilation")[1].summary["ship_time_years"] == pytest.approx(2.93, abs=0.02)
    assert 2.7 < run("entanglement")[1].summary["chsh_measured"] < 2.95
    # Hodgkin-Huxley axon at 10 uA/cm^2 fires at about 68 Hz.
    assert run("nerve_impulse")[1].summary["firing_rate_Hz"] == pytest.approx(68, abs=2)
    # SIR final size: 1 - z = exp(-R0 z), with almost nobody infected at the start.
    z = run("epidemic", {"time": 400, "first_infected": 1e-6})[1].summary
    z = z["ever_infected_percent"] / 100
    assert 1 - z == pytest.approx(np.exp(-2.5 * z), rel=1e-3)
    assert run("black_hole_clock", {"closest": 4 / 3})[1].summary[
        "far_hours_per_hour_at_closest"] == pytest.approx(2)
    # Phugoid: small speed oscillations have period sqrt(2) pi V / g.
    flight = run("aircraft_flight", {"speed": 57, "time": 120})[1]
    v = flight.tracks["speed"] - flight.summary["level_flight_speed_m_per_s"]
    falls = flight.x[1:][(v[:-1] > 0) & (v[1:] <= 0)]
    assert np.diff(falls)[0] == pytest.approx(np.sqrt(2) * np.pi * 55.3 / 9.81, rel=0.02)
    # Straight horizontal arm with a load only: torque is weight times reach.
    arm = run("exosuit_arm", {"body_mass": 20, "load": 500})[1].summary
    assert arm["peak_shoulder_torque_Nm"] == pytest.approx(
        500 * 9.80665 * 1.75 * (0.186 + 0.2), rel=0.01)
    # Pendulum period at 90 degrees is 1.18034 times the small-angle value.
    swing = run("pendulum", {"angle": 90})[1].summary
    assert swing["period_s"] / swing["small_angle_period_s"] == pytest.approx(1.18034, abs=1e-5)


@pytest.mark.parametrize("name, given", [
    ("pendulum", {"angle": 179}), ("rlc_circuit", {"resistance": 0}),
    ("rlc_circuit", {"resistance": 500}), ("diode_circuit", {"max_voltage": 1000}),
    ("quantum_tunnelling", {"barrier": 50, "width": 2}), ("hydrogen_atom", {"levels": 6}),
    ("time_dilation", {"earth_time": 1000}), ("black_hole_fall", {"start": 1e4}),
    ("neutrino_oscillation", {"flavour": 1, "energy": 0.003, "distance": 180}),
    ("black_hole_clock", {"closest": 1.0001, "farthest": 1e6}),
    ("heart_rhythm", {"time": 10000}), ("nerve_impulse", {"time": 500}),
    ("lorenz_chaos", {"time": 20}), ("reaction_chain", {"k1": 1, "k2": 1}),
    ("reaction_chain", {"k1": 1e4, "k2": 1e-3}), ("enzyme_reaction", {"time": 1e5}),
    ("engine_cycle", {"max_compression": 30, "heat_capacity_ratio": 1.67}),
    ("exosuit_arm", {"elbow_bend": 90}), ("aircraft_flight", {"climb_angle": 30}),
    ("particle_decay", {"speed": 0.999}), ("string_theory_string", {"mode": 5}),
])
def test_hard_cases_pass_validation(name, given):
    assert run(name, given)[1].passed


@pytest.mark.parametrize("seed", range(20))
def test_random_solvers_pass_for_any_seed(seed):
    assert run("entanglement", {"seed": seed})[1].passed
    assert run("particle_decay", {"seed": seed})[1].passed


@pytest.mark.skipif(not shutil.which("scilab-cli"), reason="Scilab not installed")
def test_scilab():
    assert scilab('mprintf("%d", sum(1:10))') == "55"


@pytest.mark.skipif(not shutil.which("octave-cli"), reason="Octave not installed")
def test_octave():
    assert octave('printf("%d", sum(1:10))') == "55"
    with pytest.raises(RuntimeError, match="failed"):
        octave("no_such_function()")


def test_mcp_over_http():
    server = ThreadingHTTPServer(("127.0.0.1", 0), HttpHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        c.request("POST", "/mcp", json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "black_hole_clock", "arguments": {}}}
    code, reply = post(call)
    assert code == 200 and "PASSED" in json.loads(reply)["result"]["content"][0]["text"]
    assert post({"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
    assert post(call, Origin="https://evil.example")[0] == 403
    server.shutdown()


def test_mcp_server():
    requests = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call",
         "params": {"name": "time_dilation", "arguments": {"earth_time": 5}}},
        {"id": 4, "method": "tools/call", "params": {
            "name": "calculate_formula",
            "arguments": {"name": "rest_energy", "values": {"m": 1}}}},
        {"id": 5, "method": "tools/call",
         "params": {"name": "pendulum", "arguments": {"angle": 500}}},
    ]
    text = "".join(json.dumps({"jsonrpc": "2.0", **r}) + "\n" for r in requests)
    out = subprocess.run([sys.executable, "-m", "simforge.cli", "mcp"], input=text,
                         capture_output=True, text=True, timeout=60).stdout
    replies = {r["id"]: r["result"] for r in map(json.loads, out.splitlines())}
    assert sorted(replies) == [1, 2, 3, 4, 5]
    assert "pendulum" in [t["name"] for t in replies[2]["tools"]]
    assert "PASSED" in replies[3]["content"][0]["text"]
    assert replies[3]["content"][1]["type"] == "image"
    assert "8.98755" in replies[4]["content"][0]["text"]
    assert replies[5]["isError"]
