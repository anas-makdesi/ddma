"""Outside solvers for probabilistic models.

- :class:`IntervalMDPModel`: an interval Markov decision process as plain arrays, the input
  of the adapters in this package (not a core record);
- :func:`to_interval_model`, :func:`from_interval_model`: from and to the core's finite
  stochastic models;
- :mod:`ddma.tools.probabilistic.intervalmdp`: the solver IntervalMDP.jl (Julia).

The tools are optional: nothing here starts Julia until a problem is solved.
"""

from .convert import ExportedModel, from_interval_model, to_interval_model
from .intervalmdp import (
    IntervalMDPError,
    IntervalMDPSolution,
    intervalmdp_available,
    setup_intervalmdp,
    solve_with_intervalmdp,
)
from .models import IntervalMDPModel, read_bmdp_tool, write_bmdp_tool

__all__ = [
    "ExportedModel",
    "IntervalMDPError",
    "IntervalMDPModel",
    "IntervalMDPSolution",
    "from_interval_model",
    "intervalmdp_available",
    "read_bmdp_tool",
    "setup_intervalmdp",
    "solve_with_intervalmdp",
    "to_interval_model",
    "write_bmdp_tool",
]
