# SimForge

Describe a simulation in plain language; SimForge picks a solver, runs it and checks the answer.

The language model only chooses the solver and its inputs. Numerical solvers do the maths, and every run is compared with an exact solution before it is marked as passed.

## Install

```bash
pip install -e ".[dev]"
pytest
```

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

## Solvers

| Solver | Method | Checked against |
|---|---|---|
| `heat_rod` | Crank-Nicolson finite differences | Fourier solution |
| `mass_spring_damper` | Adaptive Runge-Kutta (DOP853) | Matrix exponential |
| `cantilever_beam` | Euler-Bernoulli finite elements | Beam theory formula |

## Add a solver

Write a function in `simforge/solvers.py` with the `@solver` decorator, and return a `Result` that includes a reference solution. The command line and the agent pick it up automatically.

## Limits

All three solvers cover simple cases that have an exact solution. Problems without one, such as general 3D flow, need a different check (grid convergence or benchmark data), which is not built yet.
