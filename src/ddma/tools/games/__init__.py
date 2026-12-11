"""Adapters to outside game solvers (out of process, through files).

:mod:`ddma.tools.games.pgsolver`: parity games in the PGSolver text format, and the parity
game solver Oink (`vandijk2018oink`) as an optional outside tool."""

from . import pgsolver

__all__ = ["pgsolver"]
