"""Mechanics, electronics, quantum, relativity, particle and string solvers."""
from __future__ import annotations

import numpy as np
from scipy import constants as const
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import ellipj, ellipk, wrightomega

from .core import Param, Result, solver
from .solvers import free_vibration

YEAR = const.Julian_year
SOLAR_MASS = 1.98841e30  # kg


def integrate(rate, start, t, **options):
    sol = solve_ivp(rate, (t[0], t[-1]), start, t_eval=t, method="DOP853",
                    **{"rtol": 1e-10, "atol": 1e-12, **options})
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


# --- mechanics ---

@solver(
    "pendulum", "mechanics",
    "Pendulum released from rest at any angle, without the small-angle approximation. "
    "Checked against the elliptic-function solution.",
    length=Param(1.0, "m", 1e-3, 1000),
    angle=Param(120.0, "deg", 0.01, 179),
    gravity=Param(9.81, "m/s^2", 1e-3, 1000),
    time=Param(10.0, "s", 1e-3, 1e4),
)
def pendulum(length, angle, gravity, time) -> Result:
    omega = np.sqrt(gravity / length)
    if omega * time > 2000:
        raise ValueError("time covers too many swings; shorten it")
    t = np.linspace(0, time, 501)
    y = integrate(lambda _, s: [s[1], -omega**2 * np.sin(s[0])], [np.radians(angle), 0], t)
    k = np.sin(np.radians(angle) / 2)
    _, cn, dn, _ = ellipj(omega * t, k**2)
    exact = np.degrees(2 * np.arcsin(k * cn / dn))
    return Result(t, np.degrees(y[0]), "Time (s)", "Angle (deg)", exact, angle, 1e-5,
                  {"period_s": float(4 * ellipk(k**2) / omega),
                   "small_angle_period_s": float(2 * np.pi / omega)})


@solver(
    "column_buckling", "mechanics",
    "Critical compressive loads of a straight column pinned at both ends. "
    "Finite differences, checked against Euler's formula.",
    length=Param(3.0, "m", 1e-3, 100),
    youngs_modulus=Param(210e9, "Pa", 1e5, 2e12),
    second_moment=Param(1e-6, "m^4", 1e-16, 10),
    modes=Param(4, "", 1, 10, integer=True),
)
def column_buckling(length, youngs_modulus, second_moment, modes) -> Result:
    n = 799
    dx = length / (n + 1)
    values = eigh_tridiagonal(np.full(n, 2 / dx**2), np.full(n - 1, -1 / dx**2),
                              select="i", select_range=(0, modes - 1), eigvals_only=True)
    ei = youngs_modulus * second_moment
    mode = np.arange(1, modes + 1)
    exact = (mode * np.pi / length) ** 2 * ei
    return Result(mode, values * ei, "Buckling mode", "Critical load (N)", exact,
                  float(exact[-1]), 1e-3, {"first_critical_load_N": float(values[0] * ei)})


# --- electronics ---

@solver(
    "rlc_circuit", "electronics",
    "Series resistor-inductor-capacitor circuit switched onto a DC supply; gives the "
    "capacitor voltage.",
    resistance=Param(20.0, "ohm", 0, 1e7),
    inductance=Param(1e-3, "H", 1e-9, 100),
    capacitance=Param(1e-6, "F", 1e-15, 10),
    voltage=Param(12.0, "V", 1e-6, 1e6),
    time=Param(1e-3, "s", 1e-12, 1000),
)
def rlc_circuit(resistance, inductance, capacitance, voltage, time) -> Result:
    t, y, exact = free_vibration(inductance, resistance, 1 / capacitance, voltage, time)
    y, exact = voltage - y, voltage - exact
    return Result(t, y, "Time (s)", "Capacitor voltage (V)", exact, voltage, 1e-5,
                  {"resonance_Hz": float(1 / (2 * np.pi * np.sqrt(inductance * capacitance))),
                   "damping_ratio": float(resistance / 2 * np.sqrt(capacitance / inductance)),
                   "peak_voltage_V": float(y.max())})


@solver(
    "diode_circuit", "electronics",
    "Current through a diode and series resistor as the supply voltage is swept. "
    "Shockley model, checked against the Wright omega solution.",
    max_voltage=Param(5.0, "V", 0.01, 1000),
    resistance=Param(1000.0, "ohm", 1e-2, 1e7),
    saturation_current=Param(1e-14, "A", 1e-20, 1e-3),
    ideality=Param(1.0, "", 0.5, 5),
    temperature=Param(300.0, "K", 50, 600),
)
def diode_circuit(max_voltage, resistance, saturation_current, ideality, temperature) -> Result:
    vt = ideality * const.k * temperature / const.e
    supply = np.linspace(0, max_voltage, 201)
    current = np.array([0.0] + [
        brentq(lambda i: i * resistance + vt * np.log1p(i / saturation_current) - v,
               0, v / resistance, xtol=1e-30, rtol=1e-12) for v in supply[1:]])
    a = saturation_current * resistance / vt
    exact = vt / resistance * wrightomega(np.log(a) + a + supply / vt).real - saturation_current
    return Result(supply, current * 1e3, "Supply voltage (V)", "Current (mA)", exact * 1e3,
                  float(exact[-1] * 1e3), 1e-6,
                  {"current_mA": float(current[-1] * 1e3),
                   "diode_voltage_V": float(max_voltage - current[-1] * resistance)})


# --- quantum ---

@solver(
    "quantum_tunnelling", "quantum",
    "Probability that an electron passes a rectangular energy barrier, against its energy. "
    "Integrates the Schrodinger equation across the barrier.",
    barrier=Param(1.0, "eV", 0.01, 50),
    width=Param(0.5, "nm", 0.01, 2),
    steps=Param(2000, "", 20, 20000, integer=True),
)
def quantum_tunnelling(barrier, width, steps) -> Result:
    beta = 2 * const.m_e * const.e / const.hbar**2 * 1e-18  # 1/(eV nm^2)
    energy = np.linspace(0.02, 4, 300) * barrier
    k = np.sqrt(beta * energy)
    curve = beta * (barrier - energy)
    # Runge-Kutta from the outgoing wave on the right back to the left edge.
    psi, slope, h = np.ones_like(k, complex), 1j * k, -width / steps
    for _ in range(steps):
        k1, l1 = slope, curve * psi
        k2, l2 = slope + h / 2 * l1, curve * (psi + h / 2 * k1)
        k3, l3 = slope + h / 2 * l2, curve * (psi + h / 2 * k2)
        k4, l4 = slope + h * l3, curve * (psi + h * k3)
        psi = psi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        slope = slope + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
    transmission = 1 / np.abs((psi + slope / (1j * k)) / 2) ** 2
    inside = np.sqrt(-curve.astype(complex)) * width
    s2 = (np.sinc(inside / np.pi) ** 2).real
    exact = 1 / (1 + barrier**2 * beta * width**2 * s2 / (4 * energy))
    half = int(np.argmin(np.abs(energy - barrier / 2)))
    return Result(energy, transmission, "Electron energy (eV)", "Transmission probability",
                  exact, 1.0, 1e-5,
                  {"transmission_at_half_barrier": float(transmission[half])})


@solver(
    "quantum_oscillator", "quantum",
    "Energy levels of a quantum harmonic oscillator from the Schrodinger equation.",
    frequency=Param(10.0, "THz", 1e-6, 1e6),
    levels=Param(8, "", 1, 40, integer=True),
    points=Param(2000, "", 50, 20000, integer=True),
)
def quantum_oscillator(frequency, levels, points) -> Result:
    edge = np.sqrt(2 * levels + 1) + 5
    x = np.linspace(-edge, edge, points)
    dx = x[1] - x[0]
    values = eigh_tridiagonal(1 / dx**2 + x**2 / 2, np.full(points - 1, -0.5 / dx**2),
                              select="i", select_range=(0, levels - 1), eigvals_only=True)
    quantum = const.h * frequency * 1e12 / const.e * 1e3  # meV
    n = np.arange(levels)
    exact = (n + 0.5) * quantum
    return Result(n, values * quantum, "Level n", "Energy (meV)", exact, float(exact[-1]), 1e-3,
                  {"zero_point_energy_meV": float(values[0] * quantum)})


@solver(
    "hydrogen_atom", "quantum",
    "Energy levels (s states) of a one-electron atom or ion from the radial Schrodinger "
    "equation. Non-relativistic, nucleus held fixed.",
    atomic_number=Param(1, "", 1, 20, integer=True),
    levels=Param(4, "", 1, 6, integer=True),
    points=Param(20000, "", 200, 60000, integer=True),
)
def hydrogen_atom(atomic_number, levels, points) -> Result:
    r = np.linspace(0, 4 * levels**2 + 20, points + 2)[1:-1]
    dr = r[1] - r[0]
    values = eigh_tridiagonal(1 / dr**2 - 1 / r, np.full(points - 1, -0.5 / dr**2),
                              select="i", select_range=(0, levels - 1), eigvals_only=True)
    rydberg = const.value("Rydberg constant times hc in eV") * atomic_number**2
    n = np.arange(1, levels + 1)
    return Result(n, 2 * values * rydberg, "Level n", "Energy (eV)", -rydberg / n**2,
                  rydberg, 1e-3, {"ground_state_eV": float(2 * values[0] * rydberg)})


@solver(
    "entanglement", "quantum",
    "Bell test on an entangled pair of spins (singlet state). Samples measurements at "
    "different detector angles and computes the CHSH value; above 2 rules out local "
    "hidden variables.",
    shots=Param(20000, "", 100, 10_000_000, integer=True),
    seed=Param(1, "", 0, 1e9, integer=True),
)
def entanglement(shots, seed) -> Result:
    rng = np.random.default_rng(seed)
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)

    def basis(angle):  # spin up and down along an axis in the x-z plane
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return np.array([[c, s], [-s, c]])

    def correlation(a, b):
        amplitudes = np.kron(basis(a), basis(b)) @ singlet
        p = amplitudes**2
        same_up, up_down, down_up, same_down = rng.multinomial(shots, p / p.sum())
        return (same_up + same_down - up_down - down_up) / shots

    angle = np.linspace(0, 2 * np.pi, 37)
    measured = np.array([correlation(0, b) for b in angle])
    a, a2, b, b2 = np.radians([0, 90, 45, 135])
    chsh = abs(correlation(a, b) - correlation(a, b2)
               + correlation(a2, b) + correlation(a2, b2))
    # Random sampling, so the limit is five standard errors.
    return Result(np.degrees(angle), measured, "Angle between detectors (deg)",
                  "Spin correlation", -np.cos(angle), 1.0, 5 / np.sqrt(shots),
                  {"chsh_measured": float(chsh), "chsh_classical_limit": 2.0,
                   "chsh_quantum_limit": float(2 * np.sqrt(2))})


# --- relativity ---

@solver(
    "time_dilation", "relativity",
    "Clock on a rocket under constant thrust compared with a clock on Earth.",
    acceleration=Param(9.81, "m/s^2", 1e-3, 1e6),
    earth_time=Param(10.0, "years", 1e-3, 1000),
)
def time_dilation(acceleration, earth_time) -> Result:
    t = np.linspace(0, earth_time, 301)
    a = acceleration * YEAR / const.c  # per year, in units of c
    # State: momentum per mass, ship time, distance in light years.
    y = integrate(lambda _, s: [a, 1 / np.hypot(1, s[0]), s[0] / np.hypot(1, s[0])],
                  [0, 0, 0], t)
    exact = np.arcsinh(a * t) / a
    return Result(t, y[1], "Earth time (years)", "Ship time (years)", exact,
                  float(exact[-1]), 1e-6,
                  {"ship_time_years": float(y[1, -1]),
                   "distance_light_years": float(y[2, -1]),
                   "final_speed_over_c": float(y[0, -1] / np.hypot(1, y[0, -1]))})


@solver(
    "black_hole_fall", "relativity",
    "Radial free fall into a non-rotating black hole (dropped from rest far away), timed "
    "by the falling clock down to the horizon.",
    mass=Param(10.0, "solar masses", 0.1, 1e11),
    start=Param(20.0, "horizon radii", 1.1, 1e4),
)
def black_hole_fall(mass, start) -> Result:
    rs = 2 * const.G * mass * SOLAR_MASS / const.c**2
    unit = rs / const.c
    s = np.linspace(0, 2 / 3 * (start**1.5 - 1), 401)
    y = integrate(lambda _, r: -1 / np.sqrt(r), [start], s)
    exact = (start**1.5 - 1.5 * s) ** (2 / 3)
    return Result(s * unit, y[0] * rs / 1e3, "Time on falling clock (s)",
                  "Distance from centre (km)", exact * rs / 1e3, start * rs / 1e3, 1e-6,
                  {"horizon_radius_km": float(rs / 1e3),
                   "time_to_horizon_s": float(s[-1] * unit),
                   "horizon_to_centre_s": float(2 / 3 * unit)})


@solver(
    "black_hole_clock", "relativity",
    "Time dilation near a non-rotating black hole: how fast a hovering clock runs compared "
    "with a clock far away, against distance.",
    mass=Param(10.0, "solar masses", 0.1, 1e11),
    closest=Param(1.05, "horizon radii", 1.0001, 100),
    farthest=Param(10.0, "horizon radii", 1.001, 1e6),
)
def black_hole_clock(mass, closest, farthest) -> Result:
    if farthest <= closest:
        raise ValueError("farthest must be larger than closest")
    rs = 2 * const.G * mass * SOLAR_MASS / const.c**2
    x = np.geomspace(farthest, closest, 301)
    # The pull felt while hovering sets the change in clock rate: d ln(rate)/dr = g/c^2.
    # Start far out, where the weak-field expansion of the rate is accurate.
    far = 1e4 * farthest
    begin = -1 / (2 * far) - 1 / (4 * far**2) - 1 / (6 * far**3)
    log_x = np.concatenate([[np.log(far)], np.log(x)])
    y = integrate(lambda s, _: [0.5 / (np.exp(s) - 1)], [begin], log_x)
    rate = np.exp(y[0, 1:])
    exact = np.sqrt(1 - 1 / x)
    return Result(x[::-1] * rs / 1e3, rate[::-1], "Distance from centre (km)",
                  "Clock rate (far away = 1)", exact[::-1], 1.0, 1e-8,
                  {"horizon_radius_km": float(rs / 1e3),
                   "rate_at_closest": float(rate[-1]),
                   "far_hours_per_hour_at_closest": float(1 / rate[-1])})


# --- particles ---

# Neutrino defaults: NuFIT 6.0, normal ordering, with Super-Kamiokande data
# (arXiv:2410.05380).

@solver(
    "neutrino_oscillation", "particles",
    "Three-flavour neutrino oscillation in vacuum: probability that a neutrino keeps its "
    "flavour. Matter effects are not included.",
    energy=Param(0.6, "GeV", 1e-4, 1000),
    distance=Param(1000.0, "km", 1e-3, 1.3e4),
    flavour=Param(2, "1=electron 2=muon 3=tau", 1, 3, integer=True),
    sin2_theta12=Param(0.308, "", 0, 1),
    sin2_theta23=Param(0.470, "", 0, 1),
    sin2_theta13=Param(0.02215, "", 0, 1),
    dm21=Param(7.49e-5, "eV^2", 1e-7, 1e-2),
    dm31=Param(2.513e-3, "eV^2", 1e-5, 1),
    cp_phase=Param(212.0, "deg", 0, 360),
)
def neutrino_oscillation(energy, distance, flavour, sin2_theta12, sin2_theta23,
                         sin2_theta13, dm21, dm31, cp_phase) -> Result:
    (s12, c12), (s23, c23), (s13, c13) = (
        (np.sqrt(x), np.sqrt(1 - x)) for x in (sin2_theta12, sin2_theta23, sin2_theta13))
    d = np.exp(1j * np.radians(cp_phase))
    u = (np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
         @ np.array([[c13, 0, s13 / d], [0, 1, 0], [-s13 * d, 0, c13]])
         @ np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]]))
    # Phase per km for each mass state: dm^2 / (2 E hbar c).
    hbar_c = const.hbar * const.c / const.e  # eV m
    rate = np.array([0, dm21, dm31]) * 1e3 / (2 * energy * 1e9 * hbar_c)
    if rate.max() * distance > 3000:
        raise ValueError("too many oscillations; lower the distance or raise the energy")
    hamiltonian = u @ np.diag(rate) @ u.conj().T
    x = np.linspace(0, distance, 1001)
    start = np.zeros(3, complex)
    start[flavour - 1] = 1
    y = integrate(lambda _, s: -1j * (hamiltonian @ s), start, x)
    survival = np.abs(y[flavour - 1]) ** 2
    w = np.abs(u[flavour - 1]) ** 2
    exact = 1 - 4 * sum(w[i] * w[j] * np.sin((rate[i] - rate[j]) * x / 2) ** 2
                        for i, j in ((1, 0), (2, 0), (2, 1)))
    return Result(x, survival, "Distance (km)", "Survival probability", exact, 1.0, 1e-6,
                  {"survival_at_end": float(survival[-1]),
                   "lowest_survival": float(survival.min())})


@solver(
    "particle_decay", "particles",
    "Random decay of a beam of unstable particles, including the longer lifetime seen for "
    "fast particles. Defaults are muons at rest.",
    particles=Param(10000, "", 100, 1_000_000_000, integer=True),
    lifetime=Param(2.197, "us", 1e-9, 1e9),
    speed=Param(0.0, "c", 0, 0.999999),
    time=Param(10.0, "us", 1e-9, 1e10),
    seed=Param(1, "", 0, 1e9, integer=True),
)
def particle_decay(particles, lifetime, speed, time, seed) -> Result:
    rng = np.random.default_rng(seed)
    gamma = 1 / np.sqrt(1 - speed**2)
    t = np.linspace(0, time, 101)
    keep = np.exp(-(t[1] - t[0]) / (gamma * lifetime))
    left = [particles]
    for _ in t[1:]:
        left.append(rng.binomial(left[-1], keep))
    exact = particles * np.exp(-t / (gamma * lifetime))
    # Random sampling, so the limit is five standard deviations.
    return Result(t, np.array(left, float), "Time (us)", "Particles left", exact,
                  particles, 2.5 / np.sqrt(particles),
                  {"observed_lifetime_us": float(gamma * lifetime),
                   "left_at_end": float(left[-1])})


# --- strings ---

@solver(
    "string_theory_string", "strings",
    "Classical open relativistic string vibrating in one mode, in conformal gauge with free "
    "ends. String theory has no experimental confirmation; this solves its equations of "
    "motion only.",
    mode=Param(2, "", 1, 20, integer=True),
    amplitude=Param(1.0, "", 1e-6, 1e6),
    time=Param(3.0, "worldsheet time", 1e-3, 100),
    points=Param(801, "", 11, 4001, integer=True),
)
def string_theory_string(mode, amplitude, time, points) -> Result:
    sigma = np.linspace(0, np.pi, points)
    steps = int(np.ceil(time / (0.5 * (sigma[1] - sigma[0]))))
    r2 = (time / steps / (sigma[1] - sigma[0])) ** 2

    def bend(x):  # second difference with free (Neumann) ends
        p = np.concatenate([x[1:2], x, x[-2:-1]])
        return p[2:] - 2 * x + p[:-2]

    old = amplitude * np.cos(mode * sigma)
    new = old + r2 / 2 * bend(old)
    for _ in range(steps - 1):
        old, new = new, 2 * new - old + r2 * bend(new)
    exact = amplitude * np.cos(mode * sigma) * np.cos(mode * time)
    return Result(sigma, new, "Position along string (sigma)", "Displacement X", exact,
                  amplitude, 1e-2, {"mode_frequency": float(mode)})
