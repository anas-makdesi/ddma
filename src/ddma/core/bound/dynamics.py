"""The model contract (roadmap M1.2): set-valued dynamics and their box form.

A *set-valued model* gives, for a set of states and a set of inputs, one set that contains
every successor :math:`x^+` of every state in the first set under every input in the second
(including every disturbance). Two capabilities carry it (core interface spec, "Dynamics are
capabilities"):

* :class:`SetDynamics`: ``successors(x_set, u_set)`` returns such a set (any ``SetLike``);
* :class:`BoxDynamics`: its box form, ``successor_box(x_lo, x_hi, u_lo, u_hi)``, for rows of
  boxes, returns ``(lo, hi)`` with :math:`\\{x^+ : x \\in [x_{lo}, x_{hi}], u \\in
  [u_{lo}, u_{hi}]\\} \\subseteq [lo, hi]` per row.

Any object with ``successor_box`` reaches :class:`ddma.SymbolicAbstraction` through its
generic path; grid maps (:class:`ddma.PartitionedSimulatingMap`, the bounded-derivative
models) keep their fast paths. A third, map-level protocol, :class:`IntervalMap`, is what
a learned map of :math:`f + W` offers (``box_bounds(z_lo, z_hi)``: an interval containing
its values over the box); :class:`MapDynamics` turns one into box dynamics by adding the
known part :math:`g` (thesis Eq. 4.9: :math:`\\Delta_{data} = S + g`).

Conventions. An empty successor set is a row with ``lo > hi`` in some coordinate; an
unbounded one has infinite entries. The rows are independent, so one call evaluates many
cell pairs. Boxes are closed.

The spec names the box form ``successor_bounds``; the existing
:meth:`ddma.BoundedDerivativeModel.successor_bounds` takes cell indices first, so the
contract uses the distinct name ``successor_box`` to keep the two apart (renames are
settled in M1.6). The protocol design is new (it carries the thesis's Eq. 4.9 and 4.13,
which only use that the successor box contains every successor).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, Optional, Protocol, runtime_checkable

import numpy as np

from ..capability import has, register_capability
from ..geometry.sets import Box, EmptySet

__all__ = [
    "PointDynamics",
    "VectorField",
    "BoxDynamics",
    "IntervalMap",
    "FiniteDynamics",
    "MapDynamics",
    "SetDynamics",
    "as_box_dynamics",
    "box_successors",
]


@register_capability
@runtime_checkable
class PointDynamics(Protocol):
    """Point dynamics :math:`x^+ = f(x, u, w)`: a known model or a simulator (roadmap M1.5).

    ``isinstance`` checks the method only (structural): a :class:`ddma.core.LinearSystem`
    has both ``step`` and ``rhs`` and raises in the one its time domain does not offer.
    """

    def step(self, x, u, w=None):
        """The successor of one point or of rows."""
        ...


@register_capability
@runtime_checkable
class VectorField(Protocol):
    """A vector field :math:`\\dot x = f(x, u, w)` (roadmap M1.5)."""

    def rhs(self, x, u, w=None):
        """The derivative at one point or at rows."""
        ...


@register_capability
@runtime_checkable
class SetDynamics(Protocol):
    """A set containing :math:`\\Delta(x, u)` for all :math:`x` in ``x_set`` and :math:`u`
    in ``u_set`` (the model contract, set form)."""

    def successors(self, x_set: Any, u_set: Any) -> Any:
        """A ``SetLike`` containing every successor of the pair of sets."""
        ...


@register_capability
@runtime_checkable
class BoxDynamics(Protocol):
    """Box form of :class:`SetDynamics` (the model contract, box form)."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)`` (k, n) containing every successor of the box pairs (k rows)."""
        ...


@register_capability
@runtime_checkable
class IntervalMap(Protocol):
    """A set-valued map of :math:`z = (x, u)` (for example of :math:`f + W`) that gives an
    interval containing all its values over a box: ``box_bounds(z_lo, z_hi) -> (lo, hi)``."""

    def box_bounds(self, z_lo, z_hi) -> tuple:
        """Rows ``(lo, hi)`` containing the map's values at every z of the boxes."""
        ...


@register_capability
@runtime_checkable
class FiniteDynamics(Protocol):
    """Finite dynamics: the enabled inputs at a state and the successors of a pair, both
    listed (the "Finite" capability of the core interface spec): :math:`\\operatorname{enab}(x)`
    and :math:`\\Delta(x, u)` of a finite transition system (Concepts page, Transition
    system: Saoud et al. 2026, Def. 1; Tabuada 2009, Def. 1.1). Grid abstractions offer
    it (:class:`~ddma.core.GridFiniteSystem`); interval MDPs and finite systems from other
    tools can too."""

    def enabled(self, x):
        """The inputs enabled at ``x`` (a sequence, possibly empty)."""
        ...

    def successors(self, x, u):
        """The successors of ``(x, u)`` (a sequence; empty when ``u`` is not enabled)."""
        ...


def _rows(a) -> np.ndarray:
    return np.atleast_2d(np.asarray(a, dtype=float))


def box_successors(dynamics: BoxDynamics, x_set, u_set):
    """:class:`SetDynamics` from :class:`BoxDynamics`: the successor box of the box hulls of
    ``x_set`` and ``u_set`` (each a :class:`Box` or a set with ``box_hull()``). Sound because
    the hulls contain the sets; exact up to the hull. When the model returns an empty
    successor box (``lo > hi`` in some coordinate, the convention of this module), the
    result is an :class:`~ddma.core.EmptySet` (M1 review C12), as it is for an empty
    ``x_set`` or ``u_set``."""
    if isinstance(x_set, EmptySet) or isinstance(u_set, EmptySet):
        n = x_set.dim  # successors are states: the dimension of the state set
        return EmptySet(n)
    xb = x_set if isinstance(x_set, Box) else x_set.box_hull()
    ub = u_set if isinstance(u_set, Box) else u_set.box_hull()
    lo, hi = dynamics.successor_box(_rows(xb.lo), _rows(xb.hi), _rows(ub.lo), _rows(ub.hi))
    lo, hi = np.asarray(lo, float)[0], np.asarray(hi, float)[0]
    if np.any(lo > hi):
        return EmptySet(lo.size)
    return Box(lo, hi)


class MapDynamics:
    """Box dynamics :math:`[x^+] \\subseteq S([z]) + G([x], [u])` from an
    :class:`IntervalMap` ``S`` of :math:`f + W` and the known part :math:`g` (thesis Eq. 4.9).

    Parameters
    ----------
    map : an :class:`IntervalMap` (for example :class:`ddma.MinimalSimulatingMap`).
    g_bounds : optional ``(x_lo, x_hi, u_lo, u_hi) -> (g_lo, g_hi)``, an interval containing
        g over each box pair (for example :func:`ddma.affine_bounds`). None: g = 0.
    features : the coordinates of the stacked (x, u) that the map takes (default all):
        leaving out coordinates states that f does not depend on them.
    """

    def __init__(
        self,
        map: IntervalMap,
        g_bounds: Optional[Callable] = None,
        features: Optional[Sequence[int]] = None,
    ):
        if not hasattr(map, "box_bounds"):
            raise TypeError(f"{type(map).__name__} has no box_bounds(z_lo, z_hi)")
        self.map = map
        self.g_bounds = g_bounds
        self.features = None if features is None else [int(j) for j in features]

    @property
    def guarantee(self):
        """The guarantee of the underlying map, when it has one (else None)."""
        return getattr(self.map, "guarantee", None)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)``: ``S.box_bounds`` over the (x, u) boxes plus ``g_bounds``."""
        x_lo, x_hi, u_lo, u_hi = map(_rows, (x_lo, x_hi, u_lo, u_hi))
        z_lo, z_hi = np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi])
        if self.features is not None:
            z_lo, z_hi = z_lo[:, self.features], z_hi[:, self.features]
        lo, hi = self.map.box_bounds(z_lo, z_hi)
        if self.g_bounds is not None:
            g_lo, g_hi = self.g_bounds(x_lo, x_hi, u_lo, u_hi)
            lo, hi = lo + g_lo, hi + g_hi
        return lo, hi

    def successors(self, x_set, u_set) -> Box:
        """:class:`SetDynamics`: the successor box of the box hulls (see
        :func:`box_successors`)."""
        return box_successors(self, x_set, u_set)


def as_box_dynamics(model, g_bounds=None, features=None) -> BoxDynamics:
    """The :class:`BoxDynamics` of ``model``: the model itself when it has
    ``successor_box`` (then ``g_bounds`` and ``features`` must be None, since its successor
    sets already contain g), a :class:`MapDynamics` when it is an :class:`IntervalMap`.
    Raises TypeError otherwise (grid maps reach the abstraction through their own path)."""
    if has(model, BoxDynamics):
        if g_bounds is not None or features is not None:
            raise ValueError(
                "a model with successor_box already includes g and all of (x, u): pass "
                "g_bounds and features to MapDynamics instead"
            )
        return model
    if has(model, IntervalMap):
        return MapDynamics(model, g_bounds, features)
    raise TypeError(
        f"{type(model).__name__} offers neither successor_box(x_lo, x_hi, u_lo, u_hi) "
        "nor box_bounds(z_lo, z_hi) (the model contract, roadmap M1.2)"
    )
