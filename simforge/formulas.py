"""Formula library in SI units.

Each formula is one expression that is both displayed and evaluated, so the text and
the calculation cannot disagree. The tests check the units of every formula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import constants as const

CONSTANTS = {  # symbol: (value, unit)
    "c": (const.c, "m/s"), "G": (const.G, "N*m^2/kg^2"), "h": (const.h, "J*s"),
    "hbar": (const.hbar, "J*s"), "k_B": (const.k, "J/K"), "e": (const.e, "C"),
    "m_e": (const.m_e, "kg"), "eps0": (const.epsilon_0, "F/m"), "mu0": (const.mu_0, "H/m"),
    "R_gas": (const.R, "J/(mol*K)"), "sigma_SB": (const.sigma, "W/(m^2*K^4)"),
    "b_wien": (const.Wien, "m*K"), "N_A": (const.N_A, "1/mol"),
    "Fa": (const.N_A * const.e, "C/mol"), "pi": (np.pi, ""),
}
FUNCTIONS = {name: getattr(np, name) for name in ("sqrt", "exp", "log", "sin", "cos", "sinh",
                                                    "arcsin", "arccos")}


@dataclass(frozen=True)
class Formula:
    area: str
    name: str
    symbol: str
    expression: str
    unit: str
    inputs: dict[str, str]

    def __call__(self, **values):
        missing, extra = set(self.inputs) - set(values), set(values) - set(self.inputs)
        if missing or extra:
            raise ValueError(f"{self.name} needs {self.inputs}; "
                             f"missing {sorted(missing)}, unknown {sorted(extra)}")
        names = {k: v for k, (v, _) in CONSTANTS.items()} | FUNCTIONS
        names |= {k: np.asarray(v, float)[()] for k, v in values.items()}
        with np.errstate(all="ignore"):
            result = eval(self.expression, {"__builtins__": {}}, names)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{self.name} has no finite value for these inputs")
        return result

    def __str__(self):
        inputs = ", ".join(f"{k} [{u or '-'}]" for k, u in self.inputs.items())
        return (f"{self.name}: {self.symbol} = {self.expression.replace('**', '^')} "
                f"[{self.unit or '-'}]\n    inputs: {inputs}")


FORMULAS: dict[str, Formula] = {}


def add(area, name, symbol, expression, unit, **inputs):
    assert name not in FORMULAS and not set(inputs) & (set(CONSTANTS) | set(FUNCTIONS)), name
    FORMULAS[name] = Formula(area, name, symbol, expression, unit, inputs)


def formula(name: str, **values):
    """Evaluate a formula, for example formula("kinetic_energy", m=2, v=3)."""
    if name not in FORMULAS:
        raise ValueError(f"unknown formula {name!r}; formulas() lists them")
    return FORMULAS[name](**values)


def find(text: str = "") -> list[Formula]:
    text = text.lower().replace(" ", "_")
    return [f for f in FORMULAS.values() if text in f.name or text in f.area]


M = "mechanics"
add(M, "newton_second_law", "F", "m*a", "N", m="kg", a="m/s^2")
add(M, "kinetic_energy", "E", "m*v**2/2", "J", m="kg", v="m/s")
add(M, "potential_energy", "E", "m*g*y", "J", m="kg", g="m/s^2", y="m")
add(M, "momentum", "p", "m*v", "kg*m/s", m="kg", v="m/s")
add(M, "distance_constant_acceleration", "s", "u*t + a*t**2/2", "m", u="m/s", t="s", a="m/s^2")
add(M, "projectile_range", "R", "v**2*sin(2*theta)/g", "m", v="m/s", theta="rad", g="m/s^2")
add(M, "centripetal_force", "F", "m*v**2/r", "N", m="kg", v="m/s", r="m")
add(M, "gravitational_force", "F", "G*m1*m2/r**2", "N", m1="kg", m2="kg", r="m")
add(M, "escape_velocity", "v", "sqrt(2*G*M/r)", "m/s", M="kg", r="m")
add(M, "orbital_period", "T", "2*pi*sqrt(a**3/(G*M))", "s", a="m", M="kg")
add(M, "spring_force", "F", "-k*x", "N", k="N/m", x="m")
add(M, "spring_natural_frequency", "f", "sqrt(k/m)/(2*pi)", "Hz", k="N/m", m="kg")
add(M, "pendulum_period_small_angle", "T", "2*pi*sqrt(L/g)", "s", L="m", g="m/s^2")
add(M, "shaft_power", "P", "torque*omega", "W", torque="N*m", omega="rad/s")
add(M, "axial_stress", "stress", "F/A", "Pa", F="N", A="m^2")
add(M, "bending_stress", "stress", "M*y/I", "Pa", M="N*m", y="m", I="m^4")
add(M, "shaft_shear_stress", "tau", "T*r/J", "Pa", T="N*m", r="m", J="m^4")
add(M, "cantilever_tip_deflection_end_load", "d", "F*L**3/(3*E*I)", "m",
    F="N", L="m", E="Pa", I="m^4")
add(M, "euler_buckling_load", "F", "pi**2*E*I/(K*L)**2", "N", E="Pa", I="m^4", K="", L="m")
add(M, "aerodynamic_drag", "F", "rho*v**2*Cd*A/2", "N", rho="kg/m^3", v="m/s", Cd="", A="m^2")
add(M, "reynolds_number", "Re", "rho*v*L/mu", "", rho="kg/m^3", v="m/s", L="m", mu="Pa*s")
add(M, "pipe_flow_laminar", "Q", "pi*dp*r**4/(8*mu*L)", "m^3/s",
    dp="Pa", r="m", mu="Pa*s", L="m")

T = "thermodynamics"
add(T, "ideal_gas_pressure", "p", "n*R_gas*T/V", "Pa", n="mol", T="K", V="m^3")
add(T, "heat_conduction", "Q", "k*A*dT/L", "W", k="W/(m*K)", A="m^2", dT="K", L="m")
add(T, "heat_convection", "Q", "hc*A*dT", "W", hc="W/(m^2*K)", A="m^2", dT="K")
add(T, "thermal_radiation", "Q", "eps*sigma_SB*A*T**4", "W", eps="", A="m^2", T="K")
add(T, "heating_energy", "Q", "m*cp*dT", "J", m="kg", cp="J/(kg*K)", dT="K")
add(T, "carnot_efficiency", "eta", "1 - Tc/Th", "", Tc="K", Th="K")
add(T, "wien_peak_wavelength", "lam", "b_wien/T", "m", T="K")

E = "electronics"
add(E, "ohms_law", "V", "I*R", "V", I="A", R="ohm")
add(E, "resistor_power", "P", "I**2*R", "W", I="A", R="ohm")
add(E, "voltage_divider", "Vout", "Vin*R2/(R1 + R2)", "V", Vin="V", R1="ohm", R2="ohm")
add(E, "rc_charging", "v", "V*(1 - exp(-t/(R*C)))", "V", V="V", t="s", R="ohm", C="F")
add(E, "rc_cutoff_frequency", "f", "1/(2*pi*R*C)", "Hz", R="ohm", C="F")
add(E, "lc_resonance", "f", "1/(2*pi*sqrt(L*C))", "Hz", L="H", C="F")
add(E, "capacitor_energy", "E", "C*V**2/2", "J", C="F", V="V")
add(E, "inductor_energy", "E", "L*I**2/2", "J", L="H", I="A")
add(E, "diode_current", "I", "Is*(exp(e*V/(n*k_B*T)) - 1)", "A", Is="A", V="V", n="", T="K")
add(E, "coulomb_force", "F", "q1*q2/(4*pi*eps0*r**2)", "N", q1="C", q2="C", r="m")
add(E, "lorentz_force", "F", "q*(Ef + v*B*sin(theta))", "N",
    q="C", Ef="V/m", v="m/s", B="T", theta="rad")
add(E, "wire_magnetic_field", "B", "mu0*I/(2*pi*r)", "T", I="A", r="m")
add(E, "inverting_amplifier", "Vout", "-Vin*Rf/Rin", "V", Vin="V", Rf="ohm", Rin="ohm")
add(E, "buck_converter_output", "Vout", "duty*Vin", "V", duty="", Vin="V")

Q = "quantum"
add(Q, "photon_energy", "E", "h*c/lam", "J", lam="m")
add(Q, "photoelectric_energy", "E", "h*f - W", "J", f="Hz", W="J")
add(Q, "de_broglie_wavelength", "lam", "h/(m*v)", "m", m="kg", v="m/s")
add(Q, "uncertainty_minimum_momentum", "dp", "hbar/(2*dx)", "kg*m/s", dx="m")
add(Q, "particle_in_box_energy", "E", "n**2*h**2/(8*m*L**2)", "J", n="", m="kg", L="m")
add(Q, "oscillator_energy", "E", "(n + 1/2)*hbar*omega", "J", n="", omega="rad/s")
add(Q, "hydrogen_like_energy", "E", "-m_e*e**4*Z**2/(8*eps0**2*h**2*n**2)", "J", Z="", n="")
add(Q, "tunnelling_probability", "T",
    "1/(1 + V**2*sinh(a*sqrt(2*m*(V - E))/hbar)**2/(4*E*(V - E)))", "",
    V="J", E="J", a="m", m="kg")
add(Q, "compton_shift", "dlam", "h/(m_e*c)*(1 - cos(theta))", "m", theta="rad")
add(Q, "singlet_correlation", "E", "-cos(theta)", "", theta="rad")
add(Q, "chsh_quantum_limit", "S", "2*sqrt(2)", "")

R = "relativity"
add(R, "lorentz_factor", "gamma", "1/sqrt(1 - v**2/c**2)", "", v="m/s")
add(R, "time_dilation_speed", "t", "t0/sqrt(1 - v**2/c**2)", "s", t0="s", v="m/s")
add(R, "time_dilation_gravity", "t0", "t*sqrt(1 - 2*G*M/(r*c**2))", "s", t="s", M="kg", r="m")
add(R, "length_contraction", "L", "L0*sqrt(1 - v**2/c**2)", "m", L0="m", v="m/s")
add(R, "velocity_addition", "w", "(u + v)/(1 + u*v/c**2)", "m/s", u="m/s", v="m/s")
add(R, "rest_energy", "E", "m*c**2", "J", m="kg")
add(R, "energy_momentum", "E", "sqrt((p*c)**2 + (m*c**2)**2)", "J", p="kg*m/s", m="kg")
add(R, "schwarzschild_radius", "r", "2*G*M/c**2", "m", M="kg")
add(R, "light_deflection", "angle", "4*G*M/(b*c**2)", "rad", M="kg", b="m")
add(R, "perihelion_precession_per_orbit", "angle", "6*pi*G*M/(a*(1 - ecc**2)*c**2)", "rad",
    M="kg", a="m", ecc="")
add(R, "hawking_temperature", "T", "hbar*c**3/(8*pi*G*M*k_B)", "K", M="kg")

P = "particles"
add(P, "decay_remaining", "N", "N0*exp(-t/tau)", "", N0="", t="s", tau="s")
add(P, "half_life", "t", "tau*log(2)", "s", tau="s")
add(P, "two_flavour_oscillation", "P",
    "sin2_2theta*sin(dm2*L*c**3/(4*hbar*E))**2", "", sin2_2theta="", dm2="kg^2", L="m", E="J")
add(P, "collider_energy_equal_beams", "Ecm", "2*E", "J", E="J")
add(P, "fixed_target_energy", "Ecm", "sqrt(2*E*m*c**2 + (M*c**2)**2 + (m*c**2)**2)", "J",
    E="J", m="kg", M="kg")
add(P, "magnetic_bending_radius", "r", "p/(q*B)", "m", p="kg*m/s", q="C", B="T")

S = "strings"  # theoretical: no experimental confirmation
add(S, "string_tension", "T", "hbar*c/(2*pi*ls**2)", "N", ls="m")
add(S, "open_bosonic_string_mass_squared", "M2", "(N - 1)*(hbar/(c*ls))**2", "kg^2",
    N="", ls="m")
add(S, "closed_bosonic_string_mass_squared", "M2", "4*(N - 1)*(hbar/(c*ls))**2", "kg^2",
    N="", ls="m")
add(S, "planck_length", "l", "sqrt(hbar*G/c**3)", "m")
add(S, "compact_dimension_mass", "M", "n*hbar/(c*R)", "kg", n="", R="m")

add(T, "first_law_internal_energy", "dU", "Q - W", "J", Q="J", W="J")
add(T, "entropy_change_isothermal", "dS", "Q/T", "J/K", Q="J", T="K")
add(T, "isothermal_work", "W", "n*R_gas*T*log(V2/V1)", "J", n="mol", T="K", V1="m^3", V2="m^3")
add(T, "adiabatic_temperature", "T2", "T1*(V1/V2)**(gamma - 1)", "K",
    T1="K", V1="m^3", V2="m^3", gamma="")
add(T, "otto_efficiency", "eta", "1 - r**(1 - gamma)", "", r="", gamma="")
add(T, "refrigerator_cop_ideal", "COP", "Tc/(Th - Tc)", "", Tc="K", Th="K")
add(T, "van_der_waals_pressure", "p", "n*R_gas*T/(V - n*b) - a*n**2/V**2", "Pa",
    n="mol", T="K", V="m^3", a="Pa*m^6/mol^2", b="m^3/mol")
add(T, "rms_molecular_speed", "v", "sqrt(3*R_gas*T/M)", "m/s", T="K", M="kg/mol")

O = "waves"
add(O, "wave_speed", "v", "f*lam", "m/s", f="Hz", lam="m")
add(O, "stretched_string_wave_speed", "v", "sqrt(T/mu)", "m/s", T="N", mu="kg/m")
add(O, "sound_speed_gas", "v", "sqrt(gamma*R_gas*T/M)", "m/s", gamma="", T="K", M="kg/mol")
add(O, "doppler_sound", "f2", "f*(v + vo)/(v - vs)", "Hz", f="Hz", v="m/s", vo="m/s", vs="m/s")
add(O, "snell_refraction_angle", "theta2", "arcsin(n1*sin(theta1)/n2)", "rad",
    n1="", n2="", theta1="rad")
add(O, "thin_lens_focal_length", "f", "1/(1/do + 1/di)", "m", do="m", di="m")
add(O, "diffraction_grating_angle", "theta", "arcsin(order*lam/d)", "rad",
    order="", lam="m", d="m")
add(O, "rayleigh_resolution", "theta", "1.22*lam/D", "rad", lam="m", D="m")

H = "chemistry"
add(H, "amount_of_substance", "n", "m/M", "mol", m="kg", M="kg/mol")
add(H, "molar_concentration", "conc", "n/V", "mol/m^3", n="mol", V="m^3")
add(H, "dilution", "c2", "c1*V1/V2", "mol/m^3", c1="mol/m^3", V1="m^3", V2="m^3")
add(H, "ph_from_mol_per_litre", "pH", "-log(H)/log(10)", "", H="")
add(H, "henderson_hasselbalch", "pH", "pKa + log(base/acid)/log(10)", "",
    pKa="", base="mol/m^3", acid="mol/m^3")
add(H, "arrhenius_rate", "k", "A*exp(-Ea/(R_gas*T))", "1/s", A="1/s", Ea="J/mol", T="K")
add(H, "first_order_concentration", "conc", "c0*exp(-k*t)", "mol/m^3",
    c0="mol/m^3", k="1/s", t="s")
add(H, "second_order_concentration", "conc", "c0/(1 + k*c0*t)", "mol/m^3",
    c0="mol/m^3", k="m^3/(mol*s)", t="s")
add(H, "gibbs_energy", "dG", "dH - T*dS", "J/mol", dH="J/mol", T="K", dS="J/(mol*K)")
add(H, "equilibrium_constant", "K", "exp(-dG/(R_gas*T))", "", dG="J/mol", T="K")
add(H, "beer_lambert_absorbance", "A", "eps*conc*L", "", eps="m^2/mol", conc="mol/m^3", L="m")
add(H, "osmotic_pressure", "p", "i*conc*R_gas*T", "Pa", i="", conc="mol/m^3", T="K")

L = "electrochemistry"
add(L, "nernst_equation", "E", "E0 - R_gas*T/(n*Fa)*log(Q)", "V", E0="V", T="K", n="", Q="")
add(L, "faraday_electrolysis_mass", "m", "I*t*M/(n*Fa)", "kg", I="A", t="s", M="kg/mol", n="")
add(L, "cell_gibbs_energy", "dG", "-n*Fa*E", "J/mol", n="", E="V")
add(L, "butler_volmer_current", "j",
    "j0*(exp(alpha*n*Fa*eta/(R_gas*T)) - exp(-(1 - alpha)*n*Fa*eta/(R_gas*T)))", "A/m^2",
    j0="A/m^2", alpha="", n="", eta="V", T="K")
add(L, "cottrell_current", "I", "n*Fa*A*conc*sqrt(D/(pi*t))", "A",
    n="", A="m^2", conc="mol/m^3", D="m^2/s", t="s")
add(L, "battery_terminal_voltage", "V", "Voc - I*R", "V", Voc="V", I="A", R="ohm")

B = "biology"
add(B, "membrane_nernst_potential", "V", "R_gas*T/(z*Fa)*log(outside/inside)", "V",
    T="K", z="", outside="mol/m^3", inside="mol/m^3")
add(B, "goldman_membrane_potential", "V",
    "R_gas*T/Fa*log((Pk*Ko + Pna*Nao + Pcl*Cli)/(Pk*Ki + Pna*Nai + Pcl*Clo))", "V",
    T="K", Pk="", Pna="", Pcl="", Ko="mol/m^3", Ki="mol/m^3", Nao="mol/m^3", Nai="mol/m^3",
    Clo="mol/m^3", Cli="mol/m^3")
add(B, "michaelis_menten_rate", "v", "Vmax*S/(Km + S)", "mol/(m^3*s)",
    Vmax="mol/(m^3*s)", S="mol/m^3", Km="mol/m^3")
add(B, "hill_binding", "Y", "(L/K)**n/(1 + (L/K)**n)", "", L="mol/m^3", K="mol/m^3", n="")
add(B, "exponential_growth", "N", "N0*exp(r*t)", "", N0="", r="1/s", t="s")
add(B, "logistic_growth", "N", "K/(1 + (K - N0)/N0*exp(-r*t))", "", K="", N0="", r="1/s", t="s")
add(B, "cardiac_output", "Q", "stroke_volume*heart_rate", "m^3/s",
    stroke_volume="m^3", heart_rate="1/s")
add(B, "ejection_fraction", "EF", "(EDV - ESV)/EDV", "", EDV="m^3", ESV="m^3")
add(B, "mean_arterial_pressure", "MAP", "(systolic + 2*diastolic)/3", "Pa",
    systolic="Pa", diastolic="Pa")
add(B, "body_mass_index", "BMI", "m/height**2", "kg/m^2", m="kg", height="m")
add(B, "hardy_weinberg_heterozygotes", "f", "2*p*(1 - p)", "", p="")
add(B, "herd_immunity_threshold", "f", "1 - 1/R0", "", R0="")

X = "mathematics"
add(X, "quadratic_root_plus", "x", "(-b + sqrt(b**2 - 4*a*k))/(2*a)", "", a="", b="", k="")
add(X, "quadratic_root_minus", "x", "(-b - sqrt(b**2 - 4*a*k))/(2*a)", "", a="", b="", k="")
add(X, "pythagoras_hypotenuse", "z", "sqrt(x**2 + y**2)", "m", x="m", y="m")
add(X, "cosine_rule_side", "z", "sqrt(x**2 + y**2 - 2*x*y*cos(angle))", "m",
    x="m", y="m", angle="rad")
add(X, "triangle_area_heron", "A",
    "sqrt((x + y + z)*(-x + y + z)*(x - y + z)*(x + y - z))/4", "m^2", x="m", y="m", z="m")
add(X, "circle_area", "A", "pi*r**2", "m^2", r="m")
add(X, "ellipse_area", "A", "pi*x*y", "m^2", x="m", y="m")
add(X, "sphere_area", "A", "4*pi*r**2", "m^2", r="m")
add(X, "sphere_volume", "V", "4*pi*r**3/3", "m^3", r="m")
add(X, "cylinder_volume", "V", "pi*r**2*height", "m^3", r="m", height="m")
add(X, "cone_volume", "V", "pi*r**2*height/3", "m^3", r="m", height="m")
add(X, "arithmetic_series_sum", "S", "n*(first + last)/2", "", n="", first="", last="")
add(X, "geometric_series_sum", "S", "a*(1 - r**n)/(1 - r)", "", a="", r="", n="")
add(X, "compound_growth", "A", "P*(1 + r)**n", "", P="", r="", n="")
add(X, "normal_density", "f", "exp(-((x - mean)/sd)**2/2)/(sd*sqrt(2*pi))", "",
    x="", mean="", sd="")
add(X, "z_score", "z", "(x - mean)/sd", "", x="", mean="", sd="")
add(X, "standard_error", "SE", "sd/sqrt(n)", "", sd="", n="")
add(X, "bayes_theorem", "P", "p_b_given_a*p_a/p_b", "", p_b_given_a="", p_a="", p_b="")
add(X, "shannon_channel_capacity", "C", "bandwidth*log(1 + snr)/log(2)", "Hz",
    bandwidth="Hz", snr="")
