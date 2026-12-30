# SimForge

A MATLAB-style workspace for scientific simulation, written in Python. It covers physics, engineering, space, medicine, quantum computing and more, and **checks the accuracy of every run**.

![The SimForge desktop showing a rocket launch animation](docs/desktop.png)

- **50 solvers and 141 formulas**, from bridges and batteries to black holes and heart cells
- **A trust check on every result**, against an exact solution or an independent method
- **Issue analysis:** find which input causes a problem, how likely a failure is, and what past failure records say
- **Animations and 3D:** save any simulation as an HTML animation, wear a virtual exosuit through your camera, or view the buildings of a real place
- **Works with AI:** ask in plain language, or connect it to Claude and ChatGPT
- **Small and local:** under 5,000 lines of Python, runs on an ordinary CPU, uses an NVIDIA GPU for large quantum circuits

## Start

```bash
git clone https://github.com/jamesembeddedsystems02-star/sim_forge
cd sim_forge
pip install -e .
simforge app
```

Python 3.10 or later. The desktop opens in your browser but runs on your own computer.

## What it can simulate

| Area | Solvers |
|---|---|
| Mechanics | `mass_spring_damper`, `cantilever_beam`, `pendulum`, `column_buckling` |
| Machines and vehicles | `exosuit_arm`, `aircraft_flight`, `vehicle_steering`, `battery_heating` |
| Space | `rocket_ascent`, `satellite_orbit`, `reentry_heating`, `shuttle_tile` |
| Control systems | `pid_control` |
| Electronics | `rlc_circuit`, `diode_circuit` |
| Fluids, optics, climate | `pipe_pressure_drop`, `fluid_vortex`, `double_slit`, `climate_warming` |
| Heat and chemistry | `heat_rod`, `engine_cycle`, `reaction_chain`, `electrode_current` |
| Biology and medicine | `heart_rhythm`, `nerve_impulse`, `enzyme_reaction`, `epidemic`, `blood_pressure`, `drug_level`, `tumour_growth` |
| Neural networks | `neuron_network` (living cells), `neural_network_training` (artificial) |
| Quantum | `quantum_tunnelling`, `quantum_oscillator`, `hydrogen_atom`, `entanglement`, `quantum_to_human` |
| Quantum computing | `grover_search`, `shor_factoring`, and your own circuits |
| Relativity and particles | `time_dilation`, `black_hole_clock`, `black_hole_fall`, `neutrino_oscillation`, `particle_decay` |
| Mathematics | `chaos_analysis`, `lorenz_chaos`, symbolic maths through SymPy |
| Finance | `option_price` |
| Failure analysis | `challenger_oring` |
| Theory and thought experiments | `string_theory_string`, `ai_growth_scenario` |

`simforge list` shows every input with its unit and range.

## Can I trust the results?

Run `simforge verify` to see the error of every solver next to its limit. Each run is checked in one of these ways, and the output says which:

- **Exact solution:** the numerical answer matches the known mathematical one.
- **Second, unrelated method:** used where no exact solution exists, such as the heart cell or a rocket launch. Two different methods must agree.
- **Random simulations** must land within five standard errors of theory.

The tests also check the units of every formula and compare results with published values: hydrogen wavelengths, the perihelion shift of Mercury, the US Standard Atmosphere, and the published statistics of the Challenger O-ring data.

A pass means the calculation is right **for that model and those inputs**. It does not mean the model fits every real case. In particular:

- Do not use it for diagnosis, treatment, choosing a drug dose, approving a real machine, or investment decisions.
- `string_theory_string` solves equations that no experiment has confirmed.
- `ai_growth_scenario` is a what-if. Nobody can simulate a real superintelligence.
- There is no general 3D fluid or structural simulation. Use tools such as OpenFOAM or FEniCS for that.

## The desktop

Script editor, command window, workspace, figures, files and a simulation library. The language is Python with MATLAB habits built in, so `.m` files do not run directly.

| Works like MATLAB | Different |
|---|---|
| `x = 3` echoes in the command window, `x = 3;` does not | Scripts do not echo; use `print(x)` |
| `linspace`, `sin`, `pi`, `plot`, `inv`, `fft` need no import | Indexing starts at 0 and uses `x[0]` |
| `clc`, `clear`, `close all`, `hold on`, `grid on`, `whos`, `syms x` in the command window | In scripts write `hold("on")`, `clear("x")` |
| A new `plot` replaces the old one unless `hold` is on | Matrix product is `A @ B`; `A * B` is element-wise |

Useful commands:

```python
simulate("heat_rod", time=300)
animate("rocket_ascent")                 # also saves rocket_ascent.html
formula("kinetic_energy", m=2, v=3)
formulas("biology")                      # list formulas by name or area
history("rocket")                        # earlier runs are remembered on this computer
```

NumPy, SciPy, Matplotlib and SymPy are available as `np`, `scipy`, `plt` and `sp`. If Scilab or GNU Octave is installed, `scilab("...")` and `octave("...")` run their code; Octave accepts MATLAB-style code.

## Issue analysis

```python
sensitivity("shuttle_tile", "back_temperature_C")          # which input matters most
sweep("shuttle_tile", thickness=[20, 40, 60, 80])          # try every value
uncertainty("exosuit_arm", "motor_torque_Nm",
            {"load": 0.2}, limit=80)                       # chance of passing a limit
analyze_failures([53, 57, 66, 70, 75, 70], [1, 1, 0, 0, 1, 0], at=31)
```

Large studies use all CPU cores. The same tools work from the command line as `simforge sensitivity`, `sweep`, `uncertainty` and `failures`.

**Example: Challenger, 1986.** `challenger_oring` fits the damage records of the 23 earlier flights. At the 31 °F that had been forecast it gives a 99.96% chance of O-ring damage, with a 95% range of 48% to 100%. The range is wide because the coldest earlier launch was at 53 °F. `shuttle_tile` shows the other kind of heat problem: how quickly a thinned heat-shield tile lets the metal behind it overheat. Neither is a reconstruction of an accident.

## Real places in 3D

```python
city("Charminar, Hyderabad", radius=300)
```

This lists the tallest buildings around a place, by name or `"latitude,longitude"`, and shows them in 3D. Each height is marked as measured, estimated from the number of floors, or unknown.

The data comes from OpenStreetMap, not Google Maps, whose terms do not allow its 3D models to be extracted. Many buildings have no recorded height. The public map servers are shared: SimForge caches replies and sends at most one request a second, and you must follow the [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/), which forbids heavy use. Data © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright).

## Your own data

```python
table = dataset("results.csv")           # a file, an https address, or Kaggle "owner/dataset"
analyze_prices(table["Close"])           # volatility, worst falls, loss in a bad period
```

For Kaggle, run `pip install kagglehub` and set your own token as `KAGGLE_API_TOKEN`. Price analysis measures risk. It does not predict prices.

## Camera lab

Open it with the button in the desktop.

- **Exosuit:** the suit is drawn on your body, with the torque your shoulders and elbows need to hold a load and how much the suit supplies.
- **Aeroplane:** flies a plane from its mass, wing, thrust and speed.

The video stays in the page. Body tracking (MediaPipe) is downloaded when the camera is first used. Joint angles from one camera are estimates.

## Quantum circuits and GPU

```python
qc = Circuit(3)
qc.h(0).cx(0, 1).cx(1, 2)
qc.counts(1000)                          # about half 000 and half 111
```

This simulates an ideal quantum computer; it does not connect to a real one. Memory doubles with every qubit, and SimForge uses as much as your computer has free: about 27 qubits with 8 GB, 30 with 64 GB.

No GPU is needed. An NVIDIA GPU is used automatically from 18 qubits:

```bash
pip install -e ".[gpu]"                  # CUDA 12; otherwise install the matching CuPy build
simforge device                          # speed, and whether GPU and CPU agree
```

The other solvers run on the CPU, most of them in under a second.

## Ask in plain language

Point SimForge at any OpenAI-compatible endpoint whose model supports tool calling. The default is a local Ollama server.

```bash
export SIMFORGE_MODEL=<model name>
# export SIMFORGE_BASE_URL=https://...   (default http://localhost:11434/v1)
# export SIMFORGE_API_KEY=...
simforge ask "Quarter car, 250 kg, 18 kN/m spring, 1200 Ns/m damper, released from 4 cm"
```

The model only picks the solver and its inputs. The solver does the maths. Check the printed inputs.

## Connect to Claude and ChatGPT

**Claude Code:** open this repository; `.mcp.json` and the skill in `.claude/skills/simforge` are picked up.

**Claude desktop app:** add this to the MCP server configuration.

```json
{"mcpServers": {"simforge": {"command": "simforge", "args": ["mcp"]}}}
```

**ChatGPT** needs a public HTTPS address. Host the included `Dockerfile` on a cloud service, or run `simforge mcp --http` behind an HTTPS tunnel, then add `https://<your address>/mcp` as a custom MCP server without authentication ([OpenAI's steps](https://developers.openai.com/apps-sdk/deploy/connect-chatgpt)).

The server only runs solvers, formulas and analysis. It cannot run code or read files. It has no login, so anyone with the address can use its processing time.

## Command line

```bash
simforge run black_hole_clock mass=10 closest=1.2
simforge animate satellite_orbit highest=35786
simforge formula schwarzschild_radius M=1.989e30
simforge city "17.3616,78.4747" --radius 300
simforge --help
```

`run` writes a CSV, a plot and a JSON report to `results/`. The exit code is 0 if the check passed, 2 if it failed and 1 for an error.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

To add a solver, write a function with the `@solver` decorator, as in `simforge/solvers.py`, and return a `Result` that includes a trusted reference. The desktop, command line, agent and MCP server pick it up automatically. A formula is one line in `simforge/formulas.py`.
