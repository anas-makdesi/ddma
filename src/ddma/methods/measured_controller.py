"""The check of a finished controller on a system that is known from measurements only.

:func:`ddma.methods.given_controller.check_controller` calls this module when it gets a model
learned from transitions instead of a system. The measurements need not come from the controller:
any states and inputs will do, because the model bounds the next state for states *and* inputs, and
the controller is known. What is missing is a bound of the next state of a whole cell of
:math:`(x, \\zeta)` when the input moves with the state. Two bounds are used, and the smaller box
counts (R-0260):

1. *Joined cells.* The commands that the controller can send in the cell lie in an interval. All
   cells of the model that hold a state of the cell and such a command are looked up, and the
   answers are joined. This forgets which command belongs to which state.
2. *From a corner, with the slopes of the loop.* The model bounds the next state at one corner of
   the cell under the command sent there. From the corner to any other state of the cell the next
   state changes by at most the slopes of the loop (R-0352) times the way. This keeps the link
   between state and command, but needs limits of the slopes: those of a
   :class:`~ddma.BoundedDerivativeModel`, or given ones.

The next memory of the controller is calculated as for a known system, since the controller is
known.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import (
    Assumption,
    Box,
    DataDrivenSystem,
    DiscreteTimeSystem,
    Guarantee,
    TimeDomain,
    Uncertainty,
    UnknownSystem,
    has,
    is_discrete_time,
)
from ..core.bound.dynamics import BoxDynamics
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import widen
from .given_controller import (
    _ROUNDING,
    RESULT,
    SOURCES,
    ControlledLoop,
    FinishedController,
    _LoopImage,
)
from .interval_reachability import MARGIN, decomposition_points

__all__ = ["MeasuredImage", "MeasuredLoop", "is_model"]

JOINED = "R-0260"
_NONE = np.zeros(0), np.zeros(0)
#: rows bounded at once
_ROWS = 200_000


def is_model(system) -> bool:
    """Whether ``system`` is a learned model of :math:`(x, u) \\mapsto x^+` and not a system that
    can be asked for its next state."""
    if callable(getattr(system, "step", None)):
        return False
    return (
        isinstance(system, DataDrivenSystem)
        or callable(getattr(system, "successor_bounds", None))
        or (callable(getattr(system, "bounds_at", None)) and hasattr(system, "partition"))
        or has(system, BoxDynamics)
    )


def _within(box: Box, space) -> Box:
    """``box`` cut to a box ``space`` (None: nothing is known, no cut)."""
    if space is None:
        return box
    if not hasattr(space, "lo"):
        raise ValueError("the system needs boxes of states and inputs")
    return Box(np.maximum(box.lo, space.lo), np.minimum(box.hi, space.hi))


def _finite(a) -> np.ndarray:
    """Sizes of the entries, 0 for those without a bound."""
    a = np.abs(np.asarray(a, float))
    return np.where(np.isfinite(a), a, 0.0)


def _pieces(edges, lo, hi):
    """The grid cells that cover rows of boxes: yields ``(rows, cell, lo, hi)`` with the subscripts
    of one cell per row and the part of the box in it. Each box is covered by its parts."""
    first, last = np.empty(lo.shape, np.intp), np.empty(lo.shape, np.intp)
    for j, e in enumerate(edges):
        top = e.size - 2
        first[:, j] = np.clip(np.searchsorted(e, lo[:, j], "right") - 1, 0, top)
        last[:, j] = np.clip(np.searchsorted(e, hi[:, j], "left") - 1, 0, top)
    last = np.maximum(first, last)
    counts = (last - first).max(axis=0, initial=0) + 1
    for step in itertools.product(*(range(c) for c in counts)):
        cell = first + np.array(step, np.intp)
        rows = np.flatnonzero(np.all(cell <= last, axis=1))
        cell = cell[rows]
        a = np.stack([e[cell[:, j]] for j, e in enumerate(edges)], axis=1)
        b = np.stack([e[cell[:, j] + 1] for j, e in enumerate(edges)], axis=1)
        yield rows, cell, np.maximum(a, lo[rows]), np.minimum(b, hi[rows])


@dataclass(frozen=True, eq=False)
class MeasuredLoop:
    """A system known from measurements together with its finished controller.

    ``model``: a :class:`~ddma.BoundedDerivativeModel`, a :class:`~ddma.PartitionedSimulatingMap`
    of the whole next state, or any :class:`~ddma.core.BoxDynamics`. ``reading``: the matrix
    :math:`H` (default: the whole state is read). ``slopes``: limits of the partial derivatives of
    the next state in :math:`(x, u)`, known part included, as in
    :func:`~ddma.methods.given_controller.check_controller`; default: those of the model. Without
    any, only the joined cells are used. ``n_x``: number of states, needed only for a model without
    a grid."""

    model: Any
    controller: FinishedController
    reading: Any = None
    slopes: Any = None
    n_x: int | None = None
    system: Any = field(init=False, repr=False)
    _loop: ControlledLoop = field(init=False, repr=False)
    #: whether the bound from a corner is used, or only the joined cells
    uses_slopes: bool = field(init=False, repr=False)

    def __post_init__(self):
        m, c = self.model, self.controller
        P = getattr(m, "partition", None)
        n = getattr(m, "n_x", None) or getattr(m, "m", None) or self.n_x
        if n is None and self.reading is not None:
            n = np.atleast_2d(np.asarray(self.reading, float)).shape[1]
        if n is None:
            n = c.n_y
        n = int(n)
        if getattr(m, "measurement_noise", None) is not None:
            raise ValueError("the system has readings with an error: only exact ones are covered")
        if P is None and not has(m, BoxDynamics):  # a record around a model with a grid
            raise TypeError(
                "this record of a system can't bound its next state on a box; give the model "
                "in it itself"
            )
        if isinstance(getattr(m, "time", None), TimeDomain) and not is_discrete_time(m):
            raise TypeError(
                "needs a system in discrete time, one step per action of the controller"
            )
        if P is None:
            U = Box(*c.limits)
        else:
            if P.ndim != n + c.n_u:
                raise ValueError(
                    f"the model has a grid of {P.ndim} coordinates; {n} states and the "
                    f"{c.n_u} commands of the controller need {n + c.n_u}"
                )
            U = Box(P.lo[n:], P.hi[n:])
        X = Box(np.full(n, -np.inf), np.full(n, np.inf)) if P is None else Box(P.lo[:n], P.hi[:n])
        # a record of a system says itself which states and inputs it has
        U, X = (
            _within(U, getattr(m, "input_space", None)),
            _within(X, getattr(m, "state_space", None)),
        )
        limits = self.slopes
        if limits is None:
            limits = getattr(m, "slope_limits", None)
            if limits is not None and not all(np.all(np.isfinite(a)) for a in limits):
                limits = None
        usable = limits is not None
        if not usable:  # only for the next memory, which does not depend on them
            limits = (np.zeros((n, n + c.n_u)),) * 2
        # the next state of this record is not used: only commands, slopes and the next memory are
        record = DiscreteTimeSystem(lambda x, u, w: np.zeros_like(x), X, U, name="unknown system")
        object.__setattr__(self, "n_x", n)
        loop = ControlledLoop(record, c, self.reading, limits)
        object.__setattr__(self, "reading", loop.reading)
        object.__setattr__(self, "_loop", loop)
        w_lo, w_hi = getattr(m, "w_lo", None), getattr(m, "w_hi", None)
        w = None
        if w_lo is not None:
            w_lo, w_hi = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (w_lo, w_hi))
            w = Uncertainty(support=Box(w_lo, w_hi))
        object.__setattr__(
            self, "system", UnknownSystem(X, U, disturbance=w, name="measured system")
        )
        object.__setattr__(self, "uses_slopes", usable)

    @property
    def certified(self) -> bool:
        """Whether given slopes are known to hold (see
        :attr:`~ddma.methods.given_controller.ControlledLoop.certified`)."""
        return self.slopes is None or self._loop.certified

    def record(self, both: Box) -> UnknownSystem:
        """The loop as a system without a choice of input, on the box ``both`` of
        :math:`(x, \\zeta)`."""
        return UnknownSystem(
            both,
            Box([0.0], [0.0]),
            disturbance=self.system.disturbance,
            name=f"measured system with {self.controller.name}",
        )

    def step(self, z, w=None):
        """Not available: the system is not known."""
        raise TypeError(
            "the system is known from measurements only, so its runs can't be simulated; for a "
            "simulation use ControlledLoop with a system that has a step"
        )

    @property
    def sources(self) -> tuple:
        """The published statements behind the check, with those of the model."""
        g = self.guarantee
        model = () if g is None else tuple(g.sources)
        slopes = SOURCES[1:] if self.uses_slopes or self.controller.n_memory else ()
        return (SOURCES[0], *model, *slopes)

    @property
    def results(self) -> tuple:
        """The statements of ddma's own register behind the check."""
        slopes = self.uses_slopes or self.controller.n_memory
        return (JOINED, RESULT) if slopes else (JOINED,)

    def grid(self, X: Box) -> RectangularPartition:
        """The cells of the model on :math:`x`, cut to the box ``X``."""
        P = getattr(self.model, "partition", None)
        if P is None:
            raise ValueError("the model has no grid of its own: give cells")
        ends = zip(P.edges[: self.n_x], X.lo, X.hi)
        return RectangularPartition(
            [np.unique(np.r_[lo, e[(e > lo) & (e < hi)], hi]) for e, lo, hi in ends]
        )

    @property
    def guarantee(self) -> Guarantee | None:
        """What the model is worth, None when it does not say."""
        inner = getattr(self.model, "model", None)  # of a record of a system
        return getattr(self.model, "guarantee", None) or getattr(inner, "guarantee", None)

    # ---------------------------------------------------------------- the two bounds

    def _look_up(self, cell, a, b, u_lo, u_hi):
        m = self.model
        if callable(getattr(m, "successor_bounds", None)):
            return m.successor_bounds(cell, a, b, u_lo, u_hi)
        return m.bounds_at(cell)

    def _at(self, x, u, output, known) -> tuple:
        """Bounds of one coordinate of the next state at points, without the known part of the
        model unless ``known``."""
        m = self.model
        if callable(getattr(m, "point_bounds", None)):
            return m.point_bounds(x, u, known=known, output=output)
        if getattr(m, "partition", None) is None:
            lo, hi = m.successor_box(x, x, u, u)
        else:
            lo, hi = self._look_up(m.partition.locate(np.hstack([x, u])), x, x, u, u)
        return np.asarray(lo, float)[:, output], np.asarray(hi, float)[:, output]

    def joined(self, lo, hi, commands) -> tuple:
        """Bounds of the next state on rows of boxes of :math:`x`, joined over the cells of the
        model. ``commands(rows, lo, hi)``: the range of the commands on the parts ``[lo, hi]`` of
        the boxes ``rows``."""
        n = self.n_x
        P = getattr(self.model, "partition", None)
        X = self.system.state_space
        if len(lo) and (np.any(lo < X.lo) or np.any(hi > X.hi)):
            raise ValueError(
                f"the cells, {lo.min(axis=0).tolist()} to {hi.max(axis=0).tolist()}, must lie "
                f"inside the states of the model, {X.lo.tolist()} to {X.hi.tolist()}: outside of "
                "them nothing is known"
            )
        if P is None:
            u = commands(np.arange(len(lo)), lo, hi)
            return tuple(np.asarray(v, float) for v in self.model.successor_box(lo, hi, *u))
        low, high = np.full((len(lo), n), np.inf), np.full((len(lo), n), -np.inf)
        U_lo, U_hi = P.lo[n:], P.hi[n:]
        for rows, cell, a, b in _pieces(P.edges[:n], lo, hi):
            u_lo, u_hi = commands(rows, a, b)
            room = 1e-12 * (1 + np.maximum(np.abs(u_lo), np.abs(u_hi)))  # of their rounding
            if np.any(u_lo < U_lo - room) or np.any(u_hi > U_hi + room):
                raise ValueError("the commands must lie in the inputs of the model")
            u_lo, u_hi = np.clip(u_lo, U_lo, U_hi), np.clip(u_hi, U_lo, U_hi)
            for some, u_cell, c, d in _pieces(P.edges[n:], u_lo, u_hi):
                at = np.hstack([cell[some], u_cell])
                y_lo, y_hi = self._look_up(at, a[some], b[some], c, d)
                r = rows[some]
                low[r], high[r] = np.minimum(low[r], y_lo), np.maximum(high[r], y_hi)
        return low, high

    def from_corner(self, lo, hi, J, command, rest) -> tuple:
        """Bounds of the next state on rows of boxes of :math:`z`, whose first coordinates are
        :math:`x`: the value at a corner and the slopes ``J = (J_lo, J_hi)``, rows of matrices
        (states, size of z). ``command(rows, z)``: the command at rows ``z`` of the boxes ``rows``.
        ``rest(lo, hi)``: bounds of the known part when the slopes leave it out, else None."""
        n, P = self.n_x, getattr(self.model, "partition", None)
        alpha, hat = decomposition_points(*J)
        shift = np.einsum("kij,kj->ki", alpha, hi - lo)
        out = []
        for side, (near, far) in enumerate(((lo, hi), (hi, lo))):
            value = np.empty((len(lo), n))
            for i in range(n):
                z = np.where(hat[:, i], far, near)
                x, u = z[:, :n], command(z)
                if P is not None:
                    x, u = np.clip(x, P.lo[:n], P.hi[:n]), np.clip(u, P.lo[n:], P.hi[n:])
                value[:, i] = self._at(x, u, i, known=rest is None)[side]
            out.append(value)
        low, high = out[0] - shift, out[1] + shift
        if rest is not None:
            low, high = low + rest[0], high + rest[1]
        return low, high

    def image(self, lo, hi, u=None) -> tuple:
        """Bounds of the next state on rows of boxes: of :math:`(x, \\zeta)` under the controller,
        or, with rows ``u``, of :math:`x` under a held input. Right up to the margin of
        :class:`MeasuredImage`, which covers what is left of the rounding."""
        parts = []
        for k in range(0, max(len(lo), 1), _ROWS):
            some = slice(k, k + _ROWS)
            parts.append(self._image(lo[some], hi[some], None if u is None else u[some]))
        return tuple(np.concatenate(v) for v in zip(*parts))

    def _image(self, lo, hi, u):
        n, c, loop = self.n_x, self.controller, self._loop
        x_lo, x_hi = lo[:, :n], hi[:, :n]
        if u is None:

            def commands(rows, a, b):
                ends = loop._commands(np.hstack([a, lo[rows, n:]]), np.hstack([b, hi[rows, n:]]))
                return tuple(np.clip(v, *c.limits) for v in ends[1:])

            def command(z):
                return c.answer(z[:, n:], z[:, :n] @ self.reading.T)[0]
        else:

            def commands(rows, a, b):
                return u[rows], u[rows]

            def command(z):
                return u

        # All of the room for rounding is added here. The builder of the finite model takes the
        # margin of the oracle back at the border of the grid; without this room a run that touches
        # the border could be called safe although it misses it by a rounding error, which grows.
        low, high = self.joined(x_lo, x_hi, commands)
        ends = commands(np.arange(len(lo)), x_lo, x_hi)
        room = 4 * _ROUNDING * np.maximum(_finite(low), _finite(high))
        if self.uses_slopes:
            room = room + self._rounding(x_lo, x_hi, *ends)
        low, high = low - room, high + room
        if not self.uses_slopes:
            return low, high
        if u is None:
            S = loop.slope_limits(lo, hi)
            J = S.x_lo[:, :n], S.x_hi[:, :n]
        else:
            J = tuple(v[:, :, :n] for v in loop._on(np.hstack([lo, u]), np.hstack([hi, u])))
        rest = None
        if self.slopes is None and getattr(self.model, "g_bounds", None) is not None:
            rest = self.model.g_bounds(x_lo, x_hi, *ends)
            room = room + 4 * _ROUNDING * np.maximum(_finite(rest[0]), _finite(rest[1]))
        a, b = self.from_corner(lo, hi, J, command, rest)
        if u is None:  # the rounding of the command at the corner
            room = room + loop._rounding(lo, hi)[:, :n]
        a, b = a - room, b + room
        # a slope without a limit gives no bound from the corner on its side
        return np.fmax(low, a), np.fmin(high, b)

    def _rounding(self, x_lo, x_hi, u_lo, u_hi) -> np.ndarray:
        """What the rounding of the products of slopes and states can change. It counts when the
        next state is a small difference of large numbers. Slopes without a limit count as 0: what
        they multiply has no bound anyway."""
        P = getattr(self.model, "partition", None)
        J = self._loop._on(np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi]))
        if not all(np.all(np.isfinite(v[:, :, self.n_x :])) for v in J):
            raise ValueError("the slopes in the inputs need finite limits")
        J = np.maximum(_finite(J[0]), _finite(J[1]))
        if P is None:
            z_lo, z_hi = np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi])
        else:  # the data come from all of the grid
            z_lo, z_hi = (np.broadcast_to(z, (len(x_lo), P.ndim)) for z in (P.lo, P.hi))
        size = np.maximum(np.abs(z_lo), np.abs(z_hi))
        return 4 * _ROUNDING * (J.shape[2] + 2) * np.einsum("kij,kj->ki", J, size)


class MeasuredImage:
    """Successor oracle of a :class:`MeasuredLoop`: the next state from the model, the next memory
    from the controller."""

    margin = MARGIN

    def __init__(self, loop: MeasuredLoop, free: bool = False):
        self.loop, self.free = loop, free
        self.memory = _LoopImage(loop._loop, _NONE) if loop.controller.n_memory else None
        what = "a held input" if free else "the finished controller"
        self.name = f"the model from measurements under {what} ({JOINED})"
        self.sources = loop.sources[1:]
        g = loop.guarantee
        self.rests_on = () if g is None else (g,)

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)`` that contain every next state (and memory) of the boxes."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        a, b = self.loop.image(lo, hi, np.asarray(u, float) if self.free else None)
        if np.any(a > b + 1e-9 * (1 + np.abs(b))):
            raise ValueError(
                "the measurements contradict the assumptions of the model: no next state fits all "
                "of them in some cell. The limits of the slopes or of the disturbance are too small"
            )
        a, b = widen(np.minimum(a, b), np.maximum(a, b), self.margin)
        if self.memory is None or self.free:
            return a, b
        n = self.loop.n_x
        c, d = self.memory.box_image(lo, hi)
        room = self.loop._loop._rounding(lo, hi)  # as for x; the limits of the memory are exact
        c, d = np.maximum(c - room, self.memory.cut[0]), np.minimum(d + room, self.memory.cut[1])
        return np.hstack([a, c[:, n:]]), np.hstack([b, d[:, n:]])

    def assumption(self) -> Assumption:
        """That the model holds (its own guarantee is a dependency) and, when slopes were given,
        that they do."""
        loop = self.loop
        text = "the model contains every next state on its grid"
        known = loop.guarantee is not None
        if known:
            text += ", under the assumptions of its own guarantee"
        if loop.slopes is not None:
            text += "; the partial derivatives of the next state in (x, u) lie in the given slopes"
        return Assumption(
            name="measured_model",
            statement=text,
            certified=known and loop.certified,
            results=loop.results,
        )
