import numpy as np
import pytest

from simforge import Circuit, run
from simforge.quantum import compare_devices, load_gpu, pick_arrays

GATES = ["h", "x", "y", "z", "s", "t", "p", "rx", "ry", "rz", "cx", "cz", "cp", "swap", "ccx"]


def dense(n, act):
    """The full matrix of a gate, built one input at a time from its definition."""
    size = 2**n
    m = np.zeros((size, size), complex)
    for i in range(size):
        for bits, amplitude in act([(i >> (n - 1 - q)) & 1 for q in range(n)]):
            m[int("".join(map(str, bits)), 2), i] += amplitude
    return m


def reference(name, n, angle, q):
    r, c, s = 1 / np.sqrt(2), np.cos(angle / 2), np.sin(angle / 2)
    phase = {"z": -1, "cz": -1, "s": 1j, "t": np.exp(0.25j * np.pi),
             "p": np.exp(1j * angle), "cp": np.exp(1j * angle)}
    one = {"h": [[r, r], [r, -r]], "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]],
           "rx": [[c, -1j * s], [-1j * s, c]], "ry": [[c, -s], [s, c]],
           "rz": [[np.exp(-0.5j * angle), 0], [0, np.exp(0.5j * angle)]]}
    flips = {"cx", "ccx"}

    def act(bits):
        *controls, target = q
        if name in phase:
            return [(bits, phase[name] if all(bits[i] for i in q) else 1)]
        if name == "swap":
            bits[q[0]], bits[q[1]] = bits[q[1]], bits[q[0]]
            return [(bits, 1)]
        if name in flips:
            bits[target] ^= all(bits[i] for i in controls)
            return [(bits, 1)]
        old = bits[target]
        return [(bits[:target] + [new] + bits[target + 1:], one[name][new][old])
                for new in (0, 1)]
    return dense(n, act)


@pytest.mark.parametrize("seed", range(5))
def test_random_circuits_match_full_matrices(seed):
    rng, n = np.random.default_rng(seed), 4
    circuit, state = Circuit(n), np.eye(2**n, dtype=complex)[0]
    for name in rng.choice(GATES, 80):
        wires = 3 if name == "ccx" else 2 if name in ("cx", "cz", "cp", "swap") else 1
        q = [int(i) for i in rng.permutation(n)[:wires]]
        angle = rng.uniform(-7, 7)
        args = [angle, *q] if name in ("p", "rx", "ry", "rz", "cp") else q
        getattr(circuit, name)(*args)
        state = reference(name, n, angle, q) @ state
    assert np.allclose(circuit.amplitudes(), state, atol=1e-12)


def test_fourier_transform_matches_fft():
    circuit = Circuit(6).x(1).x(4).ry(1.1, 3).qft()
    start = Circuit(6).x(1).x(4).ry(1.1, 3).amplitudes()
    assert np.allclose(circuit.amplitudes(), np.fft.ifft(start, norm="ortho"))
    assert np.allclose(circuit.qft(inverse=True).amplitudes(), start)


def test_bell_pair_counts_and_errors():
    counts = Circuit(2).h(0).cx(0, 1).counts(10000, seed=1)
    assert set(counts) == {"00", "11"} and abs(counts["00"] - 5000) < 250
    with pytest.raises(ValueError):
        Circuit(2).cx(1, 1)
    with pytest.raises(ValueError):
        Circuit(40, device="cpu")


@pytest.mark.parametrize("number, base", [(15, 7), (15, 2), (21, 2), (35, 3), (33, 5)])
def test_shor_finds_the_factors(number, base):
    result = run("shor_factoring", {"number": number, "base": base})[1]
    assert result.passed and result.y.sum() == pytest.approx(1)
    assert result.summary["factor_1"] * result.summary["factor_2"] == number


@pytest.mark.parametrize("qubits, marked", [(2, 3), (5, 0), (12, 4095)])
def test_grover(qubits, marked):
    result = run("grover_search", {"qubits": qubits, "marked": marked})[1]
    assert result.passed and result.summary["chance_at_best"] > 0.9


def test_hydrogen_matches_measured_wavelengths():
    # NIST vacuum wavelengths in nm. The solver holds the nucleus still, so correct for that.
    energy = run("hydrogen_atom")[1].y / (1 + 1 / 1836.15267)
    for low, high, measured in [(1, 2, 121.567), (2, 3, 656.47), (2, 4, 486.27)]:
        assert 1239.84198 / (energy[high - 1] - energy[low - 1]) == pytest.approx(
            measured, rel=5e-5)


def test_device_choice(monkeypatch):
    monkeypatch.setenv("SIMFORGE_DEVICE", "cpu")
    assert pick_arrays(20, None) is np
    if load_gpu()[0]:
        assert "answers agree" in compare_devices(18)
    else:
        assert "not available" in compare_devices()
        assert pick_arrays(20, "auto") is np
        with pytest.raises(RuntimeError):
            Circuit(2, device="gpu")
