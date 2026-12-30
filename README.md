# SimForge

Describe a simulation in plain language; SimForge picks a solver, runs it and checks the answer.

The language model only chooses the solver and its inputs. Numerical solvers do the maths, and every run is compared with an exact solution or an independent method before it is marked as passed.

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Open the desktop

```bash
simforge app
```

This opens a MATLAB-style workspace in your browser: script editor, command window, workspace, figures, files, and forms for the built-in simulations. It runs on your own computer and works offline.

The language is Python with MATLAB habits built in, so `.m` files do not run here.

| Works like MATLAB | Different |
|---|---|
| `x = 3` echoes in the command window, `x = 3;` does not | Scripts do not echo; use `print(x)` |
| `linspace`, `sin`, `pi`, `plot`, `inv`, `fft` need no import | Indexing starts at 0 and uses `x[0]` |
| `clc`, `clear`, `clear x`, `close all`, `hold on`, `grid on`, `whos` in the command window | In scripts write `hold("on")`, `clear("x")` |
| A new `plot` replaces the old one unless `hold` is on | Matrix product is `A @ B`; `A * B` is element-wise |

`simulate("heat_rod", time=300)` runs a built-in solver, and `ask("...")` uses the language model described below. NumPy, SciPy and Matplotlib are available as `np`, `scipy` and `plt`.

## Run a solver directly

No language model is needed.

```bash
simforge list
simforge run mass_spring_damper mass=250 damping=1200 stiffness=18000
```

Each run writes a CSV, a plot and a JSON report to `results/`. The exit code is 0 if validation passed, 2 if it failed and 1 for an error.

## Ask in plain language

Point SimForge at any OpenAI-compatible endpoint whose model supports tool calling. The default address is a local Ollama server.

```bash
export SIMFORGE_MODEL=<model name>
# export SIMFORGE_BASE_URL=https://...   (default http://localhost:11434/v1)
# export SIMFORGE_API_KEY=...            (if the endpoint needs one)
simforge ask "Quarter car, 250 kg, 18 kN/m spring, 1200 Ns/m damper, released from 4 cm"
```

Check the printed parameters: validation proves the maths is right for those inputs, not that the model understood the request.

## Trust

`simforge verify` runs every solver and prints its error against the limit. Each run is checked in one of these ways, and the output says which:

- **Exact solution:** the numerical answer matches the known mathematical one.
- **Second, unrelated solver:** for models with no exact solution (heart cell, nerve, epidemic, Lorenz, aircraft), two different methods must agree. This proves the calculation, not that the model fits a particular real case.
- **Random simulations** (entanglement, particle decay) must land within five standard errors of theory.

The tests also check the units of every formula, and compare results with published values such as the perihelion shift of Mercury.

These are standard models with simplifying assumptions. Do not use them for medical diagnosis or to approve a real machine.

## Solvers

| Area | Solvers |
|---|---|
| Mechanics | `mass_spring_damper`, `cantilever_beam`, `pendulum`, `column_buckling` |
| Machines | `exosuit_arm`, `aircraft_flight` |
| Electronics | `rlc_circuit`, `diode_circuit` |
| Thermodynamics | `heat_rod`, `engine_cycle` |
| Chemistry, electrochemistry | `reaction_chain`, `electrode_current` |
| Biology | `heart_rhythm`, `nerve_impulse`, `enzyme_reaction`, `epidemic` |
| Quantum | `quantum_tunnelling`, `quantum_oscillator`, `hydrogen_atom`, `entanglement` |
| Quantum computing | `grover_search`, `shor_factoring`, and your own circuits with `Circuit` |
| Relativity | `time_dilation`, `black_hole_clock`, `black_hole_fall` |
| Particles | `neutrino_oscillation`, `particle_decay` |
| Strings | `string_theory_string` (a theory without experimental confirmation) |
| Mathematics | `lorenz_chaos`, and symbolic maths through SymPy |

## Formulas

141 standard formulas in SI units, from mechanics to biology and statistics.

```bash
simforge formula relativity                      # search by name or area
simforge formula schwarzschild_radius M=1.989e30
```

In the desktop: `formula("kinetic_energy", m=2, v=3)` and `formulas("biology")`. Add one with a single line in `simforge/formulas.py`.

## Quantum circuits and GPU

```python
qc = Circuit(3)
qc.h(0).cx(0, 1).cx(1, 2)
qc.counts(1000)        # about half 000 and half 111
```

This simulates an ideal quantum computer on ordinary hardware; it does not connect to a real one. Memory doubles with every qubit: 27 qubits need 2 GB plus working space, which is the CPU limit.

No GPU is needed. An NVIDIA GPU speeds up circuits of about 18 qubits or more, and is then used automatically:

```bash
pip install -e ".[gpu]"      # CUDA 12; for other versions install the matching CuPy build
simforge device              # shows the GPU, its speed, and whether it agrees with the CPU
```

Set `SIMFORGE_DEVICE=cpu` or `gpu` to force one. The other solvers finish in seconds on a CPU and do not use the GPU. A local language model for `ask` runs in its own server, such as Ollama, which manages the GPU itself.

## Camera lab

Open it with the button in the desktop. Drag to turn the 3D model, and move the sliders to change the physics.

- **Exosuit:** turn the camera on and the suit is drawn on your body. It shows the torque your shoulders and elbows need to hold a load, and how much the suit supplies.
- **Aeroplane:** flies a plane from its mass, wing, thrust and speed.

The video stays in the page. Body tracking (MediaPipe) is downloaded from a CDN when the camera is first used, so that step needs internet. Joint angles from one camera are estimates.

## Connect to Claude

- **Claude Code:** open this repository; `.mcp.json` and the skill in `.claude/skills/simforge` are picked up.
- **Claude desktop app:** add this to the MCP server configuration.

```json
{"mcpServers": {"simforge": {"command": "simforge", "args": ["mcp"]}}}
```

## Connect to ChatGPT

ChatGPT needs a public HTTPS address (or OpenAI's Secure MCP Tunnel), not a program on your computer.

1. Start the server: `simforge mcp --http --port 8000`
2. Put it behind HTTPS with a tunnel or a host of your choice.
3. In ChatGPT, add a custom MCP server with the address `https://<your address>/mcp` and no authentication. OpenAI's current steps: https://developers.openai.com/apps-sdk/deploy/connect-chatgpt

The server has no login. It only runs the solvers and formulas and cannot run code or read files, but anyone with the address can use your computer's processing time.

## Scilab and Octave

If they are installed, use `scilab("...")` or `octave("...")` in the desktop. Octave runs MATLAB-style code.

## Add a solver

Write a function with the `@solver` decorator, as in `simforge/solvers.py`, and return a `Result` that includes a trusted reference. The command line, desktop, agent and MCP server pick it up automatically.

## Limits

There is no general 3D fluid or structural simulation; that needs tools such as OpenFOAM or FEniCS, which are not connected yet.
