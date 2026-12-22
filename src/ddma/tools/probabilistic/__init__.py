"""Outside solvers for probabilistic models.

- :class:`IntervalMDPModel`: an interval Markov decision process as plain arrays, the input
  of the adapters in this package (not a core record);
- :mod:`ddma.tools.probabilistic.intervalmdp`: the solver IntervalMDP.jl (Julia).

The tools are optional: nothing here starts Julia until a problem is solved.
"""

from .intervalmdp import (
    IntervalMDPError,
    IntervalMDPSolution,
    intervalmdp_available,
    setup_intervalmdp,
    solve_with_intervalmdp,
)
from .models import IntervalMDPModel, read_bmdp_tool, write_bmdp_tool

__all__ = [
    "IntervalMDPError",
    "IntervalMDPModel",
    "IntervalMDPSolution",
    "intervalmdp_available",
    "read_bmdp_tool",
    "setup_intervalmdp",
    "solve_with_intervalmdp",
    "write_bmdp_tool",
]
