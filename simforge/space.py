"""Rocket ascent, orbits, re-entry heating and shuttle tiles."""
from __future__ import annotations

import numpy as np
from scipy import constants as const
from scipy.linalg import solve_banded

from .core import Param, Result, solver
from .life import TWO_SOLVERS, solve_twice
from .physics import integrate

EARTH_GM = 3.986004418e14
EARTH_RADIUS = 6.371e6


def atmosphere(height):
    """Density (kg/m^3), pressure (Pa) and speed of sound (m/s), US Standard 1976.

    Exact layers to 47 km, then a constant-temperature tail that is only approximate.
    """
    h = np.maximum(np.asarray(height, float), 0)
    h = EARTH_RADIUS * h / (EARTH_RADIUS + h)  # geopotential height
    k = 9.80665 * 0.0289644 / 8.31432
    base, temperature, pressure = 0.0, 288.15, 101325.0
    t_out, p_out = np.zeros_like(h), np.zeros_like(h)
    for top, lapse in ((11e3, -6.5e-3), (20e3, 0), (32e3, 1e-3), (47e3, 2.8e-3), (np.inf, 0)):
        inside = (h >= base) & (h < top)
        t = temperature + lapse * (np.where(inside, h, base) - base)

        def drop(t, z):
            return (np.exp(-k * (z - base) / temperature) if lapse == 0
                    else (t / temperature) ** (-k / lapse))
        t_out = np.where(inside, t, t_out)
        p_out = np.where(inside, pressure * drop(t, np.where(inside, h, base)), p_out)
        if np.isfinite(top):
            t_top = temperature + lapse * (top - base)
            pressure, temperature, base = pressure * drop(t_top, top), t_top, top
    return p_out * 0.0289644 / (8.31432 * t_out), p_out, np.sqrt(1.4 * 8.31432 / 0.0289644 * t_out)


@solver(
    "rocket_ascent", "space",
    "Launch of a rocket through the atmosphere with a set steering programme. Defaults are "
    "approximate Space Shuttle values while both boosters burn.",
    mass=Param(2.04e6, "kg", 1, 1e7),
    vacuum_thrust=Param(2.75e7, "N", 1, 2e8),
    fuel_flow=Param(9480.0, "kg/s", 1e-3, 1e5),
    early_boost=Param(20.0, "% more thrust at start, less at end", 0, 80),
    nozzle_area=Param(35.0, "m^2", 0, 500),
    drag_area=Param(60.0, "m^2 (Cd x area)", 0, 1000),
    final_pitch=Param(40.0, "deg above horizon", 0, 90),
    time=Param(120.0, "s", 1, 1000),
)
def rocket_ascent(mass, vacuum_thrust, fuel_flow, early_boost, nozzle_area, drag_area,
                  final_pitch, time) -> Result:
    if fuel_flow * time > 0.95 * mass:
        raise ValueError("the rocket would burn more than 95% of its mass; shorten the time")
    boost = early_boost / 100
    if vacuum_thrust * (1 + boost) - 101325 * nozzle_area < mass * const.g:
        raise ValueError("thrust is less than weight, so the rocket cannot lift off")

    def rate(t, s):
        x, h, vx, vh = s
        density, pressure, _ = atmosphere(h)
        turn = np.clip(t / time, 0, 1)
        pitch = np.radians(90 - (90 - final_pitch) * turn**2 * (3 - 2 * turn))
        # Thrust and fuel flow fall together in a straight line.
        left = mass - fuel_flow * t * (1 + boost - boost * t / time)
        push = (vacuum_thrust * (1 + boost - 2 * boost * t / time) - pressure * nozzle_area) / left
        drag = 0.5 * density * drag_area * np.hypot(vx, vh) / left
        gravity = EARTH_GM / (EARTH_RADIUS + h) ** 2
        return [vx, vh, push * np.cos(pitch) - drag * vx,
                push * np.sin(pitch) - drag * vh - gravity]

    t = np.linspace(0, time, 601)
    y, check = solve_twice(rate, [0, 0, 0, 0], t, first="DOP853", second="LSODA")
    speed = np.hypot(y[2], y[3])
    density, _, sound = atmosphere(y[1])
    q = density * speed**2 / 2
    return Result(t, y[1] / 1e3, "Time (s)", "Altitude (km)", check[1] / 1e3,
                  float(y[1, -1] / 1e3), 1e-4,
                  {"final_altitude_km": float(y[1, -1] / 1e3),
                   "final_speed_m_per_s": float(speed[-1]),
                   "highest_air_pressure_load_kPa": float(q.max() / 1e3),
                   "time_of_highest_load_s": float(t[q.argmax()])},
                  check=TWO_SOLVERS,
                  tracks={"distance": y[0], "speed": speed, "mach": speed / sound,
                          "load_kPa": q / 1e3,
                          "angle": np.degrees(np.arctan2(y[3], y[2] + 1e-9))})


@solver(
    "satellite_orbit", "space",
    "Satellite orbit around a round Earth, from its lowest and highest altitude. Checked "
    "against Kepler's equation.",
    lowest=Param(400.0, "km", 100, 4e5),
    highest=Param(2000.0, "km", 100, 4e5),
    orbits=Param(1.0, "", 0.1, 10),
)
def satellite_orbit(lowest, highest, orbits) -> Result:
    if highest < lowest:
        raise ValueError("highest must not be below lowest")
    near, far = EARTH_RADIUS + lowest * 1e3, EARTH_RADIUS + highest * 1e3
    a, ecc = (near + far) / 2, (far - near) / (far + near)
    n = np.sqrt(EARTH_GM / a**3)
    s = np.linspace(0, 2 * np.pi * orbits, 721)  # time in units of 1/n, lengths in units of a
    fastest = np.sqrt((1 + ecc) / (1 - ecc))
    y = integrate(lambda _, u: [u[2], u[3], -u[0] / np.hypot(u[0], u[1]) ** 3,
                                -u[1] / np.hypot(u[0], u[1]) ** 3],
                  [1 - ecc, 0, 0, fastest], s, rtol=1e-12, atol=1e-13)
    e = s + ecc * np.sin(s)
    for _ in range(50):  # Newton's method on Kepler's equation
        e -= (e - ecc * np.sin(e) - s) / (1 - ecc * np.cos(e))
    exact = a * (1 - ecc * np.cos(e)) - EARTH_RADIUS
    height = a * np.hypot(y[0], y[1]) - EARTH_RADIUS
    return Result(s / n / 60, height / 1e3, "Time (min)", "Altitude (km)", exact / 1e3,
                  a / 1e3, 1e-8,
                  {"period_min": float(2 * np.pi / n / 60),
                   "fastest_speed_m_per_s": float(fastest * a * n),
                   "slowest_speed_m_per_s": float(a * n / fastest)},
                  tracks={"x_km": y[0] * a / 1e3, "y_km": y[1] * a / 1e3})


@solver(
    "reentry_heating", "space",
    "Heating of a blunt capsule falling steeply into the atmosphere (Allen-Eggers path, "
    "Sutton-Graves heating). The path is a straight line, which overstates deceleration at "
    "shallow angles. For ballistic capsules, not for the gliding Shuttle. Defaults are close "
    "to the Stardust capsule.",
    speed=Param(12800.0, "m/s", 1000, 15000),
    angle=Param(8.2, "deg below horizon", 4, 90),
    ballistic_coefficient=Param(60.0, "kg/m^2", 1, 1e4),
    nose_radius=Param(0.23, "m", 0.01, 10),
    emissivity=Param(0.85, "", 0.05, 1),
)
def reentry_heating(speed, angle, ballistic_coefficient, nose_radius, emissivity) -> Result:
    scale, ground = 7200.0, 1.225  # exponential atmosphere
    steep = np.sin(np.radians(angle))
    h = np.linspace(120e3, 20e3, 1001)

    def density(z):
        return ground * np.exp(-z / scale)

    # Height is the independent variable, measured downwards from 120 km.
    y = integrate(lambda d, s: [-density(120e3 - d) * s[0] / (2 * ballistic_coefficient * steep),
                                1 / (max(s[0], 1e-6) * steep)], [speed, 0], 120e3 - h, atol=1e-9)
    b = ground * scale / (2 * ballistic_coefficient * steep)
    exact_v = speed * np.exp(-b * (np.exp(-h / scale) - np.exp(-120e3 / scale)))

    def heating(v):  # W/cm^2
        return 1.7415e-4 * np.sqrt(density(h) / nose_radius) * v**3 / 1e4

    flux, exact = heating(y[0]), heating(exact_v)
    slowing = density(h) * y[0] ** 2 / (2 * ballistic_coefficient) / const.g
    keep = y[0] > 0.02 * speed
    return Result(h[keep][::-1] / 1e3, flux[keep][::-1], "Altitude (km)",
                  "Heating at the nose (W/cm^2)", exact[keep][::-1], float(exact.max()), 1e-6,
                  {"peak_heating_W_per_cm2": float(flux.max()),
                   "altitude_of_peak_km": float(h[flux.argmax()] / 1e3),
                   "peak_deceleration_g": float(slowing.max()),
                   "surface_temperature_K": float(
                       (flux.max() * 1e4 / (emissivity * const.sigma)) ** 0.25)},
                  tracks={"speed": y[0][keep][::-1], "time": y[1][keep][::-1],
                          "deceleration_g": slowing[keep][::-1]})


@solver(
    "shuttle_tile", "space",
    "Heat soaking through a Space Shuttle silica tile (LI-900) to the aluminium behind it. "
    "Reduce the thickness to see the effect of damage. Constant properties and a perfectly "
    "insulated back, so it overstates the back temperature.",
    thickness=Param(75.0, "mm", 2, 200),
    surface_temperature=Param(1200.0, "C", 50, 1700),
    start_temperature=Param(20.0, "C", -150, 100),
    conductivity=Param(0.1, "W/(m K)", 0.01, 10),
    density=Param(144.0, "kg/m^3", 10, 10000),
    specific_heat=Param(1000.0, "J/(kg K)", 100, 5000),
    time=Param(900.0, "s", 1, 20000),
)
def shuttle_tile(thickness, surface_temperature, start_temperature, conductivity, density,
                 specific_heat, time) -> Result:
    length = thickness / 1e3
    end = conductivity / (density * specific_heat) * time / length**2  # Fourier number
    if end > 50:
        raise ValueError("the tile reaches a steady temperature long before this; shorten the time")
    nx, nt = 200, 4000
    dx, dt = 1 / nx, end / nt
    r = dt / dx**2
    bands = np.zeros((3, nx))
    bands[0, 1:] = bands[2, :-1] = -r
    bands[1] = 1 + 2 * r
    bands[2, -2] = -2 * r  # insulated back
    u, back = np.ones(nx), [1.0]  # 1 is the start temperature, 0 the surface
    for _ in range(nt):
        u = solve_banded((1, 1), bands, u)
        back.append(u[-1])
    s = np.linspace(0, end, nt + 1)[::10]
    k = np.arange(200)[:, None]
    wave = (k + 0.5) * np.pi
    exact = (2 * (-1.0) ** k / wave * np.exp(-(wave**2) * s)).sum(axis=0)
    exact[0] = 1
    span = surface_temperature - start_temperature
    y = surface_temperature - span * np.array(back)[::10]
    t = np.linspace(0, time, nt + 1)[::10]
    over = np.flatnonzero(y > 177)
    summary = {"back_temperature_C": float(y[-1])}
    if len(over):
        summary["passes_aluminium_limit_177C_after_s"] = float(t[over[0]])
    return Result(t, y, "Time (s)", "Temperature behind the tile (C)",
                  surface_temperature - span * exact, abs(span), 5e-3, summary)
