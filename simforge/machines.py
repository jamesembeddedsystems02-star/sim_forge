"""Exosuit arm and aircraft models, used by the solvers and the camera lab."""
from __future__ import annotations

import numpy as np
from scipy import constants as const

from .core import Param, Result, solver
from .life import TWO_SOLVERS, solve_twice

# Average adult body segments (Winter, Biomechanics and Motor Control of Human
# Movement). Masses are fractions of body mass, lengths fractions of height.
UPPER_MASS, UPPER_LENGTH, UPPER_CENTRE = 0.028, 0.186, 0.436 * 0.186
FORE_MASS, FORE_CENTRE = 0.022, 0.682 * 0.146  # forearm and hand together
GRIP = 0.146 + 0.108 / 2                       # elbow to the middle of the hand


def arm_torques(body_mass, height, load, upper, fore) -> dict[str, float]:
    """Torque (N m) needed to hold an arm still while carrying a load.

    upper and fore are the horizontal parts (x, z) of the unit vectors along the
    upper arm and the forearm: (0, 0) hangs straight down, length 1 is horizontal.
    """
    upper, fore = np.asarray(upper, float), np.asarray(fore, float)
    g = const.g
    elbow = g * height * (FORE_MASS * body_mass * FORE_CENTRE + load * GRIP) * fore
    shoulder = elbow + g * height * (
        UPPER_MASS * body_mass * UPPER_CENTRE
        + (FORE_MASS * body_mass + load) * UPPER_LENGTH) * upper
    return {"elbow": float(np.linalg.norm(elbow)), "shoulder": float(np.linalg.norm(shoulder))}


@solver(
    "exosuit_arm", "machines",
    "Shoulder torque needed to hold a load as the arm is raised, and the share an exosuit "
    "motor must supply. Static, average body proportions.",
    body_mass=Param(75.0, "kg", 20, 250),
    height=Param(1.75, "m", 1, 2.5),
    load=Param(10.0, "kg", 0, 500),
    elbow_bend=Param(0.0, "deg", 0, 150),
    assist=Param(80.0, "% of torque", 0, 100),
)
def exosuit_arm(body_mass, height, load, elbow_bend, assist) -> Result:
    angle = np.linspace(0, 180, 181)

    def pose(shoulder):  # angles from hanging down
        a, b = np.radians(shoulder), np.radians(shoulder + elbow_bend)
        return a, b

    torque = []
    for x in angle:
        a, b = pose(x)
        torque.append(arm_torques(body_mass, height, load, (np.sin(a), 0), (np.sin(b), 0)))

    def energy(x):  # height gained by each mass, with the shoulder at zero
        a, b = pose(x)
        elbow = -UPPER_LENGTH * np.cos(a)
        return const.g * height * (
            UPPER_MASS * body_mass * -UPPER_CENTRE * np.cos(a)
            + FORE_MASS * body_mass * (elbow - FORE_CENTRE * np.cos(b))
            + load * (elbow - GRIP * np.cos(b)))

    step = 0.01
    work = np.abs(energy(angle + step) - energy(angle - step)) / np.radians(2 * step)
    shoulder = np.array([t["shoulder"] for t in torque])
    peak = float(shoulder.max())
    return Result(angle, shoulder, "Shoulder angle (deg, 0 = hanging)", "Shoulder torque (N m)",
                  work, peak, 1e-6,
                  {"peak_shoulder_torque_Nm": peak,
                   "peak_elbow_torque_Nm": max(t["elbow"] for t in torque),
                   "motor_torque_Nm": peak * assist / 100},
                  check="the energy needed to lift the arm")


@solver(
    "aircraft_flight", "machines",
    "Straight-ahead flight of an aeroplane with fixed controls: height against time. Point "
    "mass, constant air density, no stall. Defaults are close to a small four-seat plane.",
    mass=Param(1100.0, "kg", 0.01, 6e5),
    wing_area=Param(16.2, "m^2", 1e-3, 1000),
    aspect_ratio=Param(7.3, "", 1, 40),
    lift_coefficient=Param(0.36, "", 0.01, 1.6),
    base_drag=Param(0.03, "", 0.001, 0.5),
    thrust=Param(1110.0, "N", 0, 2e6),
    speed=Param(60.0, "m/s", 1, 300),
    climb_angle=Param(0.0, "deg", -45, 45),
    altitude=Param(1000.0, "m", 0, 10000),
    air_density=Param(1.225, "kg/m^3", 0.1, 2),
    time=Param(90.0, "s", 1, 600),
)
def aircraft_flight(mass, wing_area, aspect_ratio, lift_coefficient, base_drag, thrust, speed,
                    climb_angle, altitude, air_density, time) -> Result:
    g = const.g
    drag_coefficient = base_drag + lift_coefficient**2 / (np.pi * 0.8 * aspect_ratio)
    pressure = air_density * wing_area / (2 * mass)

    def rate(_, state):
        v, angle = state[0], state[1]
        return [thrust / mass - pressure * drag_coefficient * v**2 - g * np.sin(angle),
                pressure * lift_coefficient * v - g * np.cos(angle) / v,
                v * np.sin(angle), v * np.cos(angle)]

    t = np.linspace(0, time, 601)
    y, check = solve_twice(rate, [speed, np.radians(climb_angle), altitude, 0], t,
                           first="DOP853")
    if y[2].min() < 0:
        raise ValueError(f"the plane reaches the ground after {t[y[2] < 0][0]:.0f} s; "
                         "start higher, add thrust or shorten the time")
    steady = np.sqrt(g / (pressure * lift_coefficient))
    return Result(t, y[2], "Time (s)", "Height (m)", check[2], max(altitude, 100.0), 1e-5,
                  {"level_flight_speed_m_per_s": float(steady),
                   "lift_to_drag": float(lift_coefficient / drag_coefficient),
                   "final_height_m": float(y[2, -1]), "distance_m": float(y[3, -1])},
                  check=TWO_SOLVERS,
                  tracks={"speed": y[0], "angle": np.degrees(y[1]), "distance": y[3]})
