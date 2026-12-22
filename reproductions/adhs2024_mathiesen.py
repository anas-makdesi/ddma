"""Mathiesen, Lahijanian and Laurenti, ADHS 2024 (the IntervalMDP.jl tool paper): the
example of Sec. 3.1 / Fig. 1 and the smallest named model of Table B.1, run with the tool.

- Three-state example: the source asks for the largest pessimistic probability of reaching
  state 3 within 100 steps (Sec. 3.2) and prints no number. The tool's documentation prints
  the values for 10 steps; both are run, the second is checked.
- "multiObj robotIMDP": 207 states, 4 actions, 2784 transitions (Table B.1), with the query
  of Sec. 5 (largest pessimistic probability of reaching the terminal state within 200
  steps). The model comes with the tool's own tests, so it is read from the installed
  package. The source reports only run times; the sizes are checked against Table B.1 and
  the values against plain value iteration in Python (tests/test_intervalmdp.py).

The run times of Fig. 4 (35 models, four solvers, one with a GPU) are not reproduced: the
other 34 models are not published with the paper.

Needs Julia with IntervalMDP.jl (``ddma.tools.probabilistic.setup_intervalmdp``); the workflow
``outside-tools-intervalmdp.yml`` runs it. Run:  python reproductions/adhs2024_mathiesen.py
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from test_intervalmdp import example, reference  # noqa: E402

from ddma.tools.probabilistic import (  # noqa: E402
    intervalmdp,
    read_bmdp_tool,
    solve_with_intervalmdp,
)

DOCUMENTED_10 = [0.9597716063999999, 0.9710050144, 1.0]  # docstring of the tool's solve
TABLE_B1 = (207, 4, 2784)  # states, actions, transitions


def robot_file() -> Path:
    """The robot model in the installed Julia package."""
    code = "import IntervalMDP; print(pkgdir(IntervalMDP))"
    out = subprocess.run(
        [
            intervalmdp._jl._julia(),
            "--startup-file=no",
            *intervalmdp._project_args(),
            "-e",
            code,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return Path(out) / "test" / "data" / "multiObj_robotIMDP.txt"


def main():
    ok = True
    for horizon in (10, 100):
        s = solve_with_intervalmdp(example(), reach=[2], horizon=horizon, strategy=True)
        print(f"three-state example, {horizon} steps: {s.value.tolist()}")
        if horizon == 10:
            ok &= bool(np.allclose(s.value, DOCUMENTED_10, atol=1e-12))
            print(f"  printed in the tool's documentation: {DOCUMENTED_10}, same: {ok}")
    model, goal = read_bmdp_tool(robot_file())
    size = (model.n_states, int(np.diff(model.pair_ptr).max()), model.n_transitions)
    s = solve_with_intervalmdp(model, reach=goal, horizon=200, strategy=True)
    gap = np.abs(s.value - reference(model, goal, horizon=200)).max()
    print(f"robot model: (states, actions, transitions) = {size}, Table B.1: {TABLE_B1}")
    print(
        f"  200 steps: value at state 0 = {s.value[0]:.6f}, mean {s.value.mean():.6f}, "
        f"{s.seconds:.3f} s; largest difference to value iteration in Python {gap:.1e}; "
        f"strategy achieves the value: {bool(s.strategy_holds.all())}"
    )
    ok &= size == TABLE_B1 and gap < 1e-9 and bool(s.strategy_holds.all())
    if not ok:
        raise SystemExit("a result differs from the source")


if __name__ == "__main__":
    main()
