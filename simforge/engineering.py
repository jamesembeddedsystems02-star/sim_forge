"""Fluids, optics, climate, vehicles, batteries, control systems and quantum-to-human scale."""
from __future__ import annotations

import numpy as np
from scipy import constants as const
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import wrightomega

from .core import Param, Result, solver


def linear_response(a, b, t):
    """Solve s' = a s + b from rest, numerically and exactly."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sol = solve_ivp(lambda _, s: a @ s + b, (0, t[-1]), np.zeros(len(b)), t_eval=t,
                    method="Radau", jac=a, rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    # The input is an extra state that stays at 1, so one matrix exponential is enough.
    whole = np.zeros((len(b) + 1,) * 2)
    whole[:-1, :-1], whole[:-1, -1] = a, b
    step = expm(whole * (t[1] - t[0]))
    state, exact = np.eye(len(b) + 1)[-1], []
    for _ in t:
        exact.append(state[:-1])
        state = step @ state
    return sol.y, np.array(exact).T


@solver(
    "pipe_pressure_drop", "fluids",
    "Pressure lost to friction along a pipe against flow speed, for turbulent flow "
    "(Colebrook equation).",
    diameter=Param(50.0, "mm", 1, 5000),
    length=Param(10.0, "m", 0.01, 1e6),
    roughness=Param(0.045, "mm", 0, 10),
    density=Param(998.0, "kg/m^3", 0.01, 20000),
    viscosity=Param(1.0e-3, "Pa s", 1e-6, 10),
    max_speed=Param(3.0, "m/s", 1e-3, 300),
)
def pipe_pressure_drop(diameter, length, roughness, density, viscosity, max_speed) -> Result:
    d = diameter / 1e3
    slowest = 4000 * viscosity / (density * d)  # below this the flow is not fully turbulent
    if slowest >= max_speed:
        raise ValueError(f"the flow is not turbulent below {slowest:.3g} m/s; raise max_speed")
    if roughness > 0.05 * diameter:
        raise ValueError("roughness must be at most 5% of the diameter")
    v = np.linspace(slowest, max_speed, 200)
    re = density * v * d / viscosity
    rough = roughness / diameter / 3.7
    x = np.full_like(v, 7.0)  # x = 1/sqrt(friction factor), found by iteration
    for _ in range(100):
        x = -2 * np.log10(rough + 2.51 * x / re)
    # Closed form through the Wright omega function.
    k = 2 / np.log(10)
    shift = rough * re / 2.51
    exact_x = k * wrightomega(np.log(re / (2.51 * k)) + shift / k).real - shift
    scale = length / d * density * v**2 / 2 / 1e3
    y = scale / x**2
    return Result(v, y, "Flow speed (m/s)", "Pressure lost (kPa)", scale / exact_x**2,
                  float(y.max()), 1e-8,
                  {"pressure_loss_kPa": float(y[-1]), "friction_factor": float(1 / x[-1] ** 2),
                   "reynolds_number": float(re[-1]),
                   "pump_power_W": float(y[-1] * 1e3 * v[-1] * np.pi * d**2 / 4)})


@solver(
    "fluid_vortex", "fluids",
    "Decaying whirlpools in a 2D fluid from the full Navier-Stokes equations. Checked "
    "against the Taylor-Green solution.",
    viscosity=Param(0.05, "", 1e-3, 1),
    time=Param(5.0, "", 0.01, 50),
    grid=Param(32, "", 8, 128, integer=True),
)
def fluid_vortex(viscosity, time, grid) -> Result:
    if grid % 2:
        raise ValueError("grid must be even")
    axis = np.arange(grid) * 2 * np.pi / grid
    x, y = np.meshgrid(axis, axis, indexing="ij")
    k = np.fft.fftfreq(grid, 1 / grid)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    invert = np.where(k2 == 0, 0, 1 / np.where(k2 == 0, 1, k2))
    keep = (abs(kx) < grid / 3) & (abs(ky) < grid / 3)  # removes aliasing errors
    w = np.fft.fft2(2 * np.cos(x) * np.cos(y))  # vorticity

    def back(z):
        return np.fft.ifft2(z).real

    def rate(w):
        stream = w * invert
        u, v = back(1j * ky * stream), back(-1j * kx * stream)
        return -np.fft.fft2(u * back(1j * kx * w) + v * back(1j * ky * w)) * keep - viscosity * k2 * w

    steps = int(np.ceil(time / min(0.4 * 2 * np.pi / grid, 2 / (viscosity * (grid / 2) ** 2 * 2))))
    h = time / steps
    energy = [0.25]
    for _ in range(steps):
        a = rate(w)
        b = rate(w + h / 2 * a)
        c = rate(w + h / 2 * b)
        w = w + h / 6 * (a + 2 * b + 2 * c + rate(w + h * c))
        energy.append(float((abs(w) ** 2 * invert).sum() / grid**4 / 2))
    t = np.linspace(0, time, steps + 1)
    return Result(t, np.array(energy), "Time", "Energy of motion", 0.25 * np.exp(-4 * viscosity * t),
                  0.25, 1e-5, {"energy_left_percent": 400 * energy[-1]})


@solver(
    "double_slit", "optics",
    "Light through two slits: brightness on a distant screen, adding up waves from every "
    "point of the slits.",
    wavelength=Param(550.0, "nm", 100, 20000),
    slit_width=Param(40.0, "um", 1, 1000),
    slit_distance=Param(200.0, "um", 2, 5000),
    screen=Param(2.0, "m", 0.1, 100),
)
def double_slit(wavelength, slit_width, slit_distance, screen) -> Result:
    if slit_distance <= slit_width:
        raise ValueError("slit_distance (centre to centre) must be larger than slit_width")
    lam, a, d = wavelength * 1e-9, slit_width * 1e-6, slit_distance * 1e-6
    if 2 * lam / a > 0.2:
        raise ValueError("slits this narrow spread light too widely for the small-angle model")
    angle = np.linspace(-2 * lam / a, 2 * lam / a, 1201)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    source = np.concatenate([s * d / 2 + a / 2 * nodes for s in (-1, 1)])
    wave = np.exp(2j * np.pi / lam * np.outer(angle, source)) @ np.tile(weights, 2) / 4
    exact = (np.cos(np.pi * d * angle / lam) * np.sinc(a * angle / lam)) ** 2
    return Result(angle * screen * 1e3, abs(wave) ** 2, "Position on screen (mm)",
                  "Brightness (centre = 1)", exact, 1.0, 1e-9,
                  {"distance_between_bright_lines_mm": lam * screen / d * 1e3})


@solver(
    "climate_warming", "climate",
    "Global warming after a sudden change in carbon dioxide (two-layer energy balance "
    "model). Defaults are averages of large climate models (Geoffroy et al. 2013).",
    co2=Param(560.0, "ppm", 150, 3000),
    co2_before=Param(280.0, "ppm", 150, 3000),
    feedback=Param(1.13, "W/m^2 per C", 0.3, 4),
    ocean_exchange=Param(0.73, "W/m^2 per C", 0, 3),
    surface_heat=Param(7.3, "W yr/m^2 per C", 1, 50),
    deep_heat=Param(106.0, "W yr/m^2 per C", 1, 1000),
    time=Param(200.0, "years", 1, 5000),
)
def climate_warming(co2, co2_before, feedback, ocean_exchange, surface_heat, deep_heat,
                    time) -> Result:
    forcing = 5.35 * np.log(co2 / co2_before)
    t = np.linspace(0, time, 401)
    y, exact = linear_response(
        [[-(feedback + ocean_exchange) / surface_heat, ocean_exchange / surface_heat],
         [ocean_exchange / deep_heat, -ocean_exchange / deep_heat]],
        [forcing / surface_heat, 0], t)
    return Result(t, y[0], "Years after the change", "Surface warming (C)", exact[0],
                  max(abs(forcing / feedback), 1e-9), 1e-6,
                  {"warming_at_end_C": float(y[0, -1]),
                   "final_warming_C": float(forcing / feedback),
                   "forcing_W_per_m2": float(forcing)}, tracks={"deep_ocean_C": y[1]})


@solver(
    "battery_heating", "vehicles",
    "Temperature of a battery cell under constant current, heated by its resistance and "
    "cooled by its surroundings. Does not include thermal runaway.",
    current=Param(60.0, "A", 0, 5000),
    resistance=Param(1.5, "mohm", 0.001, 1000),
    mass=Param(0.9, "kg", 0.001, 100),
    specific_heat=Param(1000.0, "J/(kg K)", 100, 5000),
    cooling=Param(0.3, "W/K", 0.001, 1000),
    surroundings=Param(25.0, "C", -50, 80),
    time=Param(3600.0, "s", 1, 1e6),
)
def battery_heating(current, resistance, mass, specific_heat, cooling, surroundings,
                    time) -> Result:
    heat, store = current**2 * resistance / 1e3, mass * specific_heat
    t = np.linspace(0, time, 401)
    y, exact = linear_response([[-cooling / store]], [heat / store], t)
    return Result(t, surroundings + y[0], "Time (s)", "Cell temperature (C)",
                  surroundings + exact[0], max(heat / cooling, 1e-9), 1e-6,
                  {"heat_W": heat, "temperature_at_end_C": float(surroundings + y[0, -1]),
                   "steady_temperature_C": surroundings + heat / cooling})


@solver(
    "vehicle_steering", "vehicles",
    "How fast a car turns after a sudden steering input (linear bicycle model, valid for "
    "gentle cornering). The steer angle is at the wheels.",
    speed=Param(100.0, "km/h", 5, 300),
    steer=Param(1.0, "deg", 0.01, 10),
    mass=Param(1500.0, "kg", 100, 60000),
    yaw_inertia=Param(2500.0, "kg m^2", 10, 1e6),
    front_axle=Param(1.2, "m ahead of centre of mass", 0.1, 10),
    rear_axle=Param(1.5, "m behind centre of mass", 0.1, 10),
    front_stiffness=Param(80000.0, "N/rad", 1000, 2e6),
    rear_stiffness=Param(90000.0, "N/rad", 1000, 2e6),
    time=Param(3.0, "s", 0.1, 30),
)
def vehicle_steering(speed, steer, mass, yaw_inertia, front_axle, rear_axle, front_stiffness,
                     rear_stiffness, time) -> Result:
    v, a, b, cf, cr = speed / 3.6, front_axle, rear_axle, front_stiffness, rear_stiffness
    system = np.array([[-(cf + cr) / (mass * v), (b * cr - a * cf) / (mass * v) - v],
                       [(b * cr - a * cf) / (yaw_inertia * v),
                        -(a**2 * cf + b**2 * cr) / (yaw_inertia * v)]])
    grip = mass * (b * cr - a * cf) / ((a + b) ** 2 * cf * cr)  # understeer gradient, s^2/m^2
    if grip < 0 and v >= np.sqrt(-1 / grip):
        raise ValueError(f"this car is unstable above {np.sqrt(-1 / grip) * 3.6:.0f} km/h: "
                         "it oversteers and would spin")
    delta = np.radians(steer)
    t = np.linspace(0, time, 401)
    y, exact = linear_response(system, [cf * delta / mass, a * cf * delta / yaw_inertia], t)
    steady = v / ((a + b) * (1 + grip * v**2)) * delta
    if v * steady > 0.4 * const.g:
        raise ValueError(f"cornering at {v * steady / const.g:.2f} g is beyond this model's "
                         "0.4 g limit; lower the speed or the steer angle")
    return Result(t, np.degrees(y[1]), "Time (s)", "Turning rate (deg/s)", np.degrees(exact[1]),
                  float(np.degrees(steady)), 1e-6,
                  {"steady_turning_rate_deg_per_s": float(np.degrees(steady)),
                   "overshoot_percent": float(max(0, y[1].max() / steady - 1) * 100),
                   "side_acceleration_g": float(v * steady / const.g),
                   "understeer_gradient_deg_per_g": float(np.degrees(
                       grip * (a + b) * const.g))})


@solver(
    "pid_control", "control systems",
    "PID controller moving a system with two time lags to a new target: response, overshoot "
    "and stability.",
    gain=Param(1.0, "", 1e-3, 1000),
    lag_1=Param(2.0, "s", 1e-3, 1000),
    lag_2=Param(0.5, "s", 1e-3, 1000),
    kp=Param(4.0, "", 0, 1e4),
    ki=Param(1.5, "1/s", 0, 1e4),
    kd=Param(1.0, "s", 0, 1e4),
    target=Param(1.0, "", 1e-3, 1e6),
    time=Param(15.0, "s", 0.01, 1e4),
)
def pid_control(gain, lag_1, lag_2, kp, ki, kd, target, time) -> Result:
    # States: output, its rate, integral of the error. The derivative acts on the output.
    c = lag_1 * lag_2
    a = [[0, 1, 0],
         [-(1 + gain * kp) / c, -(lag_1 + lag_2 + gain * kd) / c, gain * ki / c],
         [-1, 0, 0]]
    b = [0, gain * kp / c, 1]
    poles = np.linalg.eigvals(np.array(a))
    active = poles if ki > 0 else poles[abs(poles) > 1e-9]
    if active.real.max() > 0 and active.real.max() * time > 20:
        raise ValueError("this controller is unstable and the output grows without limit; "
                         "lower ki or raise kp and kd")
    t = np.linspace(0, time, 1001)
    y, exact = linear_response(a, b, t)
    out = y[0]
    outside = np.flatnonzero(abs(out - 1) > 0.02)
    summary = {"stable": float(active.real.max() < 0),
               "overshoot_percent": float(max(0, out.max() - 1) * 100),
               "error_at_end_percent": float(abs(out[-1] - 1) * 100)}
    if len(outside) and outside[-1] < len(t) - 1:
        summary["settles_within_2_percent_after_s"] = float(t[outside[-1] + 1])
    # Phase margin, from the open loop where its gain crosses 1.
    w = np.geomspace(1e-4, 1e5, 20001) / np.sqrt(c)
    s = 1j * w
    loop = gain * (kp + ki / s + kd * s) / ((lag_1 * s + 1) * (lag_2 * s + 1))
    cross = np.flatnonzero((abs(loop[:-1]) >= 1) & (abs(loop[1:]) < 1))
    if len(cross):
        phase = np.degrees(np.unwrap(np.angle(loop)))
        summary["phase_margin_deg"] = float(180 + phase[cross[-1]])
    return Result(t, out * target, "Time (s)", "Output", exact[0] * target,
                  target * max(1.0, float(abs(exact[0]).max())), 1e-6, summary)


@solver(
    "quantum_to_human", "quantum",
    "From an atom to a person: how long an object takes to blur to twice its starting "
    "position uncertainty through quantum spreading. Isolated objects with the density of "
    "water; real objects are disturbed by air and light long before.",
    smallest=Param(1e-10, "m", 1e-11, 1e-3),
    largest=Param(2.0, "m", 1e-9, 100),
    blur=Param(10.0, "% of size", 0.01, 50),
    density=Param(1000.0, "kg/m^3", 1, 30000),
)
def quantum_to_human(smallest, largest, blur, density) -> Result:
    if largest <= smallest:
        raise ValueError("largest must be bigger than smallest")
    # In units of 2 m width^2 / hbar the width obeys w'' = 1 / w^3 for every object.
    doubled = solve_ivp(lambda _, w: [w[1], 1 / w[0] ** 3], (0, 5), [1, 0], method="DOP853",
                        rtol=1e-12, atol=1e-13,
                        events=lambda _, w: w[0] - 2).t_events[0][0]
    size = np.geomspace(smallest, largest, 200)
    mass = density * np.pi / 6 * size**3
    unit = 2 * mass * (blur / 100 * size) ** 2 / const.hbar
    y, exact = np.log10(doubled * unit), np.log10(np.sqrt(3) * unit)

    def size_for(seconds):  # time grows as size^5
        return float(size[0] * (seconds / 10 ** exact[0]) ** 0.2)
    return Result(np.log10(size), y, "Object size (power of 10, m)",
                  "Time to blur (power of 10, s)", exact, 1.0, 1e-8,
                  {"seconds_for_smallest": float(10 ** y[0]),
                   "years_for_largest": float(10 ** y[-1] / const.Julian_year),
                   "size_that_blurs_in_1_second_m": size_for(1),
                   "size_that_blurs_in_age_of_universe_m": size_for(
                       13.8e9 * const.Julian_year)})
