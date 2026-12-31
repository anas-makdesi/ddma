"""Who decides which input: one system seen by each of several players (theory register R-0355).

:math:`x^+ = f(x, u, w)`, and the coordinates of :math:`u` belong to different players: my car
decides how much it squeezes the gap, the other car how much it opens it. A solver of ddma has one
controller and one opponent. :class:`Players` gives it the system **as one player sees it**: the
player's own inputs are the input, and everything the others may do within their limits is part of
the disturbance. Solving twice, once per view, asks "can I reach my goal?" and "can the other one
keep its promise, whatever I do?" (:mod:`ddma.synthesis.players`).

The step from one view to the real system is the usual one: a controller of the view that is
proven for every disturbance works against every choice of the others within their limits
[elementary].
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry.sets import Box
from .statespace import DiscreteTimeSystem, LinearSystem, _reads_state
from .systems import DataDrivenSystem
from .timedomain import DiscreteTime

__all__ = ["Players"]


class _ViewDynamics:
    """``f(x, u, w)`` with the inputs of the others as the first part of the disturbance."""

    def __init__(self, system, own, rest):
        self.system, self.own, self.rest = system, own, rest

    def __call__(self, x, u, w):
        k = len(self.rest)
        full = np.empty((x.shape[0], self.system.n_u))
        full[:, self.own], full[:, self.rest] = u, w[:, :k]
        return self.system.step(x, full, w[:, k:])


class _ViewImage:
    """The successor box of cells under one player's input and every choice of the others."""

    def __init__(self, image, own, rest, limits, guarantee=None):
        self.image, self.own, self.rest, self.limits = image, own, rest, limits
        self.guarantee = guarantee  # of the learned model behind the image

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """Box of the successors for own inputs in ``[u_lo, u_hi]`` (rows)."""
        x_lo, x_hi, u_lo, u_hi = (
            np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi, u_lo, u_hi)
        )
        k = max(x_lo.shape[0], u_lo.shape[0])
        lo, hi = (np.empty((k, len(self.own) + len(self.rest))) for _ in range(2))
        lo[:, self.own], hi[:, self.own] = u_lo, u_hi
        lo[:, self.rest], hi[:, self.rest] = self.limits.lo, self.limits.hi
        return self.image(x_lo, x_hi, lo, hi)

    def __call__(self, lo, hi, u):
        return self.successor_box(lo, hi, u, u)


@dataclass(frozen=True, eq=False)
class Players:
    """A discrete-time system whose inputs are decided by several players.

    - ``system``: the system with the inputs of all players: a :class:`~ddma.core.LinearSystem`, a
      :class:`~ddma.core.DiscreteTimeSystem` (sample a continuous-time system first), or a
      :class:`~ddma.core.DataDrivenSystem` whose model has a successor box. Every player measures
      the whole state exactly.
      Its input set must be a box.
    - ``inputs``: player name -> the coordinates of :math:`u` that this player decides. Every
      coordinate has exactly one owner.
    - ``limits``: player name -> a :class:`~ddma.core.Box`, what this player may do (in the order of
      its coordinates); by default its part of the input set of the system. Everything proven with
      the views holds **as long as the players respect these limits**.

    >>> gap = LinearSystem([[1.0]], [[-1.0, 1.0]], Box([0], [10]), Box([0, 0], [2, 1.4]))
    >>> cars = Players(gap, {"me": [0], "other": [1]}, {"me": Box([0], [1])})
    >>> cars.view("other")   # its input opens the gap, my squeezing (at most 1) is the disturbance
    """

    system: Any
    inputs: Mapping
    limits: Mapping = field(default_factory=dict)

    def __post_init__(self):
        s = self.system
        if not isinstance(s, (LinearSystem, DiscreteTimeSystem, DataDrivenSystem)):
            raise TypeError(
                "players need a LinearSystem, a DiscreteTimeSystem or a DataDrivenSystem"
            )
        if not isinstance(s.time, DiscreteTime):
            raise ValueError("sample the system first (discretize): the players act step by step")
        if s.measurement_noise is not None or not _reads_state(s):
            raise ValueError("every player has to measure the whole state exactly")
        n_u = s.input_space.dim
        inputs = {
            str(p): tuple(int(i) for i in np.atleast_1d(np.asarray(v, int)))
            for p, v in self.inputs.items()
        }
        if len(inputs) < 2 or any(not v for v in inputs.values()):
            raise ValueError("give at least two players with at least one input each")
        if sorted(i for v in inputs.values() for i in v) != list(range(n_u)):
            raise ValueError(f"every one of the {n_u} inputs needs exactly one owner")
        unknown = set(self.limits) - set(inputs)
        if unknown:
            raise ValueError(f"limits of unknown players: {sorted(unknown)}")
        U, limits = s.input_space, {}
        if not isinstance(U, Box):  # else a move allowed to each alone could be forbidden together
            raise ValueError(
                "the input set of the system must be a Box: what one player may do "
                "must not depend on the moves of the others"
            )
        for p, own in inputs.items():
            idx = list(own)
            B = self.limits.get(p)
            if B is None:
                B = Box(U.lo[idx], U.hi[idx])
            if not isinstance(B, Box) or B.dim != len(own):
                raise ValueError(f"the limits of {p!r} must be a Box of dim {len(own)}")
            if not np.all(np.isfinite([B.lo, B.hi])):
                raise ValueError(f"the limits of {p!r} must be bounded")
            if np.any(B.lo < U.lo[idx]) or np.any(B.hi > U.hi[idx]):
                raise ValueError(f"the limits of {p!r} go beyond the input set of the system")
            limits[p] = B
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "limits", limits)
        object.__setattr__(self, "_views", {})

    @property
    def names(self) -> tuple:
        """The players, in the given order."""
        return tuple(self.inputs)

    def _split(self, player):
        if player not in self.inputs:
            raise ValueError(f"no player {player!r}, only {list(self.inputs)}")
        others = [p for p in self.inputs if p != player]
        own = list(self.inputs[player])
        rest = [i for p in others for i in self.inputs[p]]
        lo = np.concatenate([self.limits[p].lo for p in others])
        hi = np.concatenate([self.limits[p].hi for p in others])
        return own, rest, Box(lo, hi)

    def view(self, player: str):
        """The system as ``player`` sees it: its own inputs (within its limits) are the input, those
        of the others (within theirs) come first in the disturbance, before the system's own.

        The same object at every call, so that :func:`~ddma.synthesis.players.win_with_promises` can
        tell that two abstractions speak about the same system: give it to the builder as
        ``system=``. A disturbance set that is no box is replaced by its box hull (more
        disturbances, so still sound)."""
        if player not in self._views:
            self._views[player] = self._make_view(player)
        return self._views[player]

    def _make_view(self, player):
        s = self.system
        own, rest, others = self._split(player)
        common = {
            "state_space": s.state_space,
            "input_space": self.limits[player],
            "initial": s.initial,
            "time": s.time,
            "name": f"{s.name or 'system'} as {player} sees it",
        }
        if isinstance(s, DataDrivenSystem):  # its successor set holds the disturbance already
            known = getattr(s.model, "guarantee", None)
            model = _ViewImage(s.successor_box, own, rest, others, known)
            return DataDrivenSystem(model=model, **common)
        W = others
        if s.n_w:
            support = None if s.disturbance is None else s.disturbance.support
            if support is None or not hasattr(support, "box_hull"):
                raise ValueError("the system's own disturbance needs a set that contains it")
            H = support.box_hull()
            W = Box(np.concatenate([W.lo, H.lo]), np.concatenate([W.hi, H.hi]))
        common["disturbance"] = W
        common["state_names"] = s.state_names
        if s.input_names:
            common["input_names"] = tuple(s.input_names[i] for i in own)
        if isinstance(s, LinearSystem):
            E = np.hstack([s.B[:, rest], s.E])
            return LinearSystem(A=s.A, B=s.B[:, own], E=E, c=s.c, **common)
        return DiscreteTimeSystem(dynamics=_ViewDynamics(s, own, rest), **common)

    def box_image(self, player: str, image: Callable | None = None) -> Callable:
        """``(lo, hi, u) -> (ylo, yhi)`` for :func:`~ddma.methods.symbolic.build_box_abstraction`:
        the successors of a cell under the input ``u`` of ``player`` and every choice of the others.

        ``image(x_lo, x_hi, u_lo, u_hi)``: a box that contains every successor for the inputs of
        *all* players, by default the ``successor_box`` of the system. One such function serves
        the views of all players."""
        own, rest, others = self._split(player)
        known = None
        if image is None:
            known = getattr(getattr(self.system, "model", None), "guarantee", None)
            image = getattr(self.system, "successor_box", None)
            if image is None:
                raise ValueError("the system has no successor_box: give image=")
        return _ViewImage(image, own, rest, others, known)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "players",
            "system": self.system.to_dict(),
            "inputs": {p: list(v) for p, v in self.inputs.items()},
            "limits": {p: B.to_dict() for p, B in self.limits.items()},
        }
