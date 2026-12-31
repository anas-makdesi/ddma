"""Outside reachability tools (CORA, JuliaReach) as successor oracles (catalogue #17).

Each tool computes a set containing every successor of a box of states over one period
:math:`\\tau` with the input held; ddma takes the box hull and uses it as a
:class:`ddma.core.bound.oracles.SuccessorOracle`, so
:func:`ddma.core.bound.oracles.build_oracle_abstraction` turns it into a grid abstraction related to
the concrete system by a feedback refinement relation ([reissig2017feedback], Def. V.2), and
``as_abstraction(system)`` gives the core :class:`ddma.core.Abstraction` record.

- :class:`CORAOracle`: CORA (MATLAB) ``nonlinearSys`` reach; needs MATLAB, the MATLAB Engine
  for Python, the Symbolic Math Toolbox and CORA.
- :class:`JuliaReachOracle`: JuliaReach's Taylor-model method TMJets; needs Julia with
  ReachabilityAnalysis.jl (:func:`setup_juliareach`).
- :class:`VectorFieldExpression`: the vector field as expression strings both tools read.
- :func:`oracle_from_system`: an oracle for a core continuous-time system record.
- :func:`cora_linear_tube`, :func:`juliareach_linear_tube`: grid-free reach tubes of linear
  systems over a whole horizon (:mod:`ddma.tools.reach.tubes`), the tools as verifiers.

The tools are optional: nothing here imports MATLAB or starts Julia until an oracle is used.
"""

from .cora import CORAError, CORAOracle, cora_available
from .expressions import VectorFieldExpression
from .juliareach import JuliaReachError, JuliaReachOracle, juliareach_available, setup_juliareach
from .systems import abstraction_from_system, known_expression, oracle_from_system
from .tubes import OutputTube, TubeError, cora_linear_tube, juliareach_linear_tube

__all__ = [
    "CORAError",
    "CORAOracle",
    "JuliaReachError",
    "JuliaReachOracle",
    "VectorFieldExpression",
    "abstraction_from_system",
    "cora_available",
    "juliareach_available",
    "known_expression",
    "oracle_from_system",
    "setup_juliareach",
    "OutputTube",
    "TubeError",
    "cora_linear_tube",
    "juliareach_linear_tube",
]
