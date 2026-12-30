---
name: simforge
description: Run checked scientific simulations, formulas, failure analysis and HTML animations with SimForge. Use for engineering, vehicles, space, control systems, electronics, chemistry, biology and medicine models, quantum physics and circuits, relativity, chaos and market risk, or when an answer needs a validated numerical result.
---

# SimForge

SimForge solves a problem numerically and compares the answer with an exact solution or an independent method. Use it instead of working out figures yourself.

## Start

If SimForge MCP tools are available, use them. Otherwise use the command line. Run `simforge verify`; if the command is missing:

1. If this skill's folder contains `simforge/`, run `pip install numpy scipy matplotlib sympy psutil`, then use `PYTHONPATH=<this folder> python -m simforge.cli` wherever `simforge` appears below.
2. In a clone of the repository, run `pip install -e .` in its root.

## Use

```bash
simforge list                                   # solvers, inputs, units, ranges
simforge run black_hole_clock mass=10 closest=1.2 --out results
simforge animate rocket_ascent --out results     # HTML animation
simforge sensitivity shuttle_tile back_temperature_C   # which input matters most
simforge uncertainty exosuit_arm motor_torque_Nm --spread load=20 --limit 80
simforge failures records.csv --at 31            # columns: condition, failed (0 or 1)
simforge formula relativity                     # search formulas by name or area
simforge formula schwarzschild_radius M=1.989e30
```

`run` writes a CSV, a PNG plot and a JSON report. Show the user the plot.

## Rules

- Read `simforge list` before choosing. Convert the user's values to the listed units, and tell the user which inputs were left at their defaults.
- Report the validation line. If it says FAILED (exit code 2), do not present the numbers as a result: refine `points` or `steps`, or shorten the time, and run again.
- Say what the check covers. "Exact solution" means the maths matches theory. "A second, unrelated solver" means the calculation is right, not that the model matches a real case.
- State the model's limits from its description. The medical and nerve models are for teaching, never for diagnosis or doses. Price tools measure risk; never present them as a forecast or advice. The exosuit and aircraft models are not design approval. String theory has no experimental confirmation, and `ai_growth_scenario` is only a what-if.
- If no solver or formula fits, say so. You may write new code, but call that result unvalidated unless you check it against a known answer.
