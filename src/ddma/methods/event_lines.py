"""Finite models whose steps end on the lines of a grid (Ding, Hashimoto and Takai 2023,
`ding2023synthesis`).

**The setting.** A continuous-time system :math:`\\dot x = f(x, u)`. The controller sees the
state, picks an input :math:`u` and a threshold :math:`\\varepsilon`, and holds the input until
one coordinate :math:`x_j` has changed by :math:`\\varepsilon` (the source's (15): the fraction
of infected people). The thresholds are multiples :math:`k \\eta_j` of the grid step of that
coordinate. So once the state has been on a line :math:`x_j = i \\eta_j` at one reading, it is on
such a line at every later reading.

**The finite model** (the source's Def. 6). It has two kinds of states for every grid point
:math:`\\tilde x`:

- *start*: the box of half-width :math:`\\eta/2` around :math:`\\tilde x`, without its face
  :math:`x_j = \\tilde x_j - \\eta_j / 2`, which belongs to the box below. The first reading may
  come from anywhere;
- *line*: the part of that box with :math:`x_j = \\tilde x_j`. Every later reading lies in one.

For the model with inputs :math:`p = (u, k)` the reachable states from such a cell are bounded by
the two corners of an embedding system built from a decomposition function (:math:`f` mixed
monotone, the source's Prop. 1). A step ends when :math:`x_j` reaches the line
:math:`\\tilde x_j + k \\eta_j` or :math:`\\tilde x_j - k \\eta_j`. The successors are the line
cells there that the bounds meet at a time at which the step can end.

**Where ddma departs from the source** (new, reviewed: R-0276).

- The source's condition (i), "the event comes at the upper line", does not ask whether some runs
  reach the lower line first; its condition (ii) is meant to ask the mirrored question. Without the
  question the model can miss a successor and Thm. 1 fails (an example is in the tests and on the
  method page). ddma looks at both lines at once, so nothing is missed. When all runs are known to
  have had their event, a cell from which some go up and others down keeps both successors.
- In the first step the source shifts the threshold so that the event comes on a line in the
  expected direction. ddma lets the first step end on either of the two lines.
- With the durations of the steps the model also bounds the time to the target.

:func:`build_line_abstraction` builds the model, :func:`reach_and_stay` solves the source's two
games (Algorithms 1 and 2). The steps themselves, with an interval of durations, are those of
R-0275 (:mod:`ddma.core.system.events`): :class:`LineTrigger` is the condition, so
:func:`ddma.core.event_steps` computes the same steps from any bounds on the flow (more slowly).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..core import Assumption, Citation, Guarantee, SpecificationSatisfied
from ..core.finite_model.finite import ExplicitTransitions
from ..core.geometry.sets import Box
from ..core.guarantee.guarantees import CostBound
from ..core.system.events import EVENT_RESULT, EventRule, StepView, event_system
from ..core.system.timedomain import TimeScope

__all__ = [
    "LineAbstraction",
    "LineController",
    "LineTrigger",
    "build_line_abstraction",
    "line_system",
    "reach_and_stay",
]

#: theory-register ID of the finite model on lines
LINE_RESULT = "R-0276"
LINE_SOURCES = (
    Citation("ding2023synthesis", "Defs. 5 to 7, Thm. 1 (the finite model), Algorithms 1 and 2"),
)
MIXED_MONOTONE = Citation(
    "ding2023synthesis", "Def. 1, Prop. 1 (reachable boxes of a mixed-monotone system)"
)
#: rounding allowance when a value is compared with a line, in grid steps
_TOL = 1e-9


def _nearest(v, step):
    """Index of the nearest multiple of ``step``; halfway goes down (also up to rounding)."""
    return np.ceil(np.asarray(v, float) / step - 0.5 - _TOL).astype(np.int64)


class LineTrigger:
    """The step ends when coordinate ``axis`` reaches one of two lines: with the start value
    rounded to the nearest multiple :math:`c` of ``step``, the lines are
    :math:`c \\pm k\\,\\mathrm{step}`, where :math:`k` is the last entry of the input.

    From a start on a line this is the source's rule (15), "the coordinate has changed by
    :math:`\\varepsilon = k\\,\\mathrm{step}`". A :class:`~ddma.core.StepTrigger`."""

    def __init__(self, axis: int, step: float):
        self.axis, self.step = int(axis), float(step)
        if self.axis < 0 or not 0 < self.step < np.inf:
            raise ValueError("axis must be an index and step a positive number")

    def __eq__(self, other):
        return type(other) is type(self) and (self.axis, self.step) == (other.axis, other.step)

    def __hash__(self):
        return hash((type(self), self.axis, self.step))

    def lines(self, start, u) -> tuple[np.ndarray, np.ndarray]:
        """The lower and the upper line for the states ``start`` (k, n) and inputs ``u``
        (k, m)."""
        c = _nearest(np.atleast_2d(start)[:, self.axis], self.step)
        k = np.rint(np.atleast_2d(np.asarray(u, float))[:, -1]).astype(np.int64)
        if np.any(k < 1):
            raise ValueError("the last entry of the input is a number of lines, at least 1")
        return (c - k) * self.step, (c + k) * self.step

    def holds(self, x, start, u) -> np.ndarray:
        """See :meth:`ddma.core.StepTrigger.holds`."""
        lower, upper = self.lines(start, u)
        v = np.atleast_2d(x)[:, self.axis]
        return (v <= lower + _TOL * self.step) | (v >= upper - _TOL * self.step)

    def _bounds(self, view: StepView):
        """The lines for the smallest and for the largest start value of each row."""
        u = np.repeat(np.atleast_2d(view.u), len(view.lo), axis=0)
        a, b = self.lines(view.start_lo, u), self.lines(view.start_hi, u)
        return a[0], b[0], a[1], b[1]

    def where(self, view: StepView):
        """The states at or below the lower line and those at or above the upper one; for a
        fresh event the states on the lines."""
        d_lo, d_hi, u_lo, u_hi = self._bounds(view)
        j, tol = self.axis, _TOL * self.step
        down_lo, down_hi = view.lo.copy(), view.hi.copy()
        up_lo, up_hi = view.lo.copy(), view.hi.copy()
        ok = np.stack([view.lo[:, j] <= d_hi + tol, view.hi[:, j] >= u_lo - tol])
        down_hi[:, j] = np.minimum(view.hi[:, j], d_hi)
        up_lo[:, j] = np.maximum(view.lo[:, j], u_lo)
        if view.fresh:
            down_lo[:, j] = np.maximum(view.lo[:, j], d_lo)
            up_hi[:, j] = np.minimum(view.hi[:, j], u_hi)
        for a, b in ((down_lo, down_hi), (up_lo, up_hi)):  # a line met within the allowance only
            a[:, j], b[:, j] = np.minimum(a[:, j], b[:, j]), np.maximum(a[:, j], b[:, j])
        return np.stack([down_lo, up_lo]), np.stack([down_hi, up_hi]), ok

    def before(self, view: StepView) -> tuple[np.ndarray, np.ndarray]:
        """The part between the two lines."""
        d_lo, _, _, u_hi = self._bounds(view)
        lo, hi = view.lo.copy(), view.hi.copy()
        lo[:, self.axis] = np.minimum(np.maximum(lo[:, self.axis], d_lo), u_hi)
        hi[:, self.axis] = np.maximum(np.minimum(hi[:, self.axis], u_hi), d_lo)
        return lo, hi

    def always(self, view: StepView) -> np.ndarray:
        """See :meth:`ddma.core.StepTrigger.always`."""
        d_lo, _, _, u_hi = self._bounds(view)
        j = self.axis
        return (view.hi[:, j] <= d_lo) | (view.lo[:, j] >= u_hi)

    def describe(self) -> str:
        """The condition in words."""
        return (
            f"coordinate {self.axis} reaches the line k steps of {self.step:g} above or below "
            "the one nearest to its value at the last reading (k: last entry of the input)"
        )


class _WithoutThreshold:
    """The vector field with the threshold cut off the input (picklable)."""

    def __init__(self, f):
        self.f = f

    def __call__(self, x, u, w=None):
        return self.f(x, np.atleast_2d(u)[:, :-1], w)


def line_system(system, axis: int, step: float, shortest: float, longest: float, **kw):
    """The discrete-time system of :func:`ddma.core.event_system` whose steps end by
    :class:`LineTrigger`: inputs :math:`(u, k)`. ``system``: a continuous-time record with vector
    field ``f(x, u, w)``. ``kw``: as in :func:`~ddma.core.event_system`."""
    from ..core.system.statespace import ContinuousTimeSystem

    U = system.input_space
    if hasattr(U, "points"):
        lo, hi = np.min(U.points, axis=0), np.max(U.points, axis=0)
    else:
        lo, hi = np.asarray(U.lo, float), np.asarray(U.hi, float)
    wide = ContinuousTimeSystem(
        _WithoutThreshold(system.vector_field),
        system.state_space,
        Box(np.append(lo, 1.0), np.append(hi, np.inf)),
        disturbance=system.disturbance,
        name=system.name,
    )
    rule = EventRule(LineTrigger(axis, step), shortest=shortest, longest=longest)
    return event_system(wide, rule, **kw)


# -- the finite model --------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class LineAbstraction:
    """The finite model of :func:`build_line_abstraction`.

    With :math:`N` grid points, state :math:`q < N` is the *line* cell of point :math:`q` and
    state :math:`N + q` its *start* box. :func:`ddma.safety` and :func:`ddma.reach_avoid` read
    the model as any finite system.

    - ``eta`` (n,): grid steps; ``first`` (n,), ``shape``: the points are
      :math:`\\eta (\\mathrm{first} + i)`, :math:`0 \\le i < \\mathrm{shape}`;
    - ``axis``: the coordinate that triggers;
    - ``inputs`` (|P|, m + 1): rows :math:`(u, k)`;
    - ``transitions``: the finite system;
    - ``shortest``, ``longest`` (|Q|, |P|): bounds of the duration of each step (nan where
      disabled);
    - ``path_lo``, ``path_hi`` (|Q|, |P|, n): a box that holds the state at all times of the
      step;
    - ``horizon``, ``dt``: how long a step was followed, in which time steps;
    - ``assumptions``: what the bounds rest on;
    - ``stays_in``: the box of :meth:`restrict`, or None.
    """

    eta: np.ndarray
    first: np.ndarray
    shape: tuple
    axis: int
    inputs: np.ndarray
    transitions: ExplicitTransitions
    shortest: np.ndarray
    longest: np.ndarray
    path_lo: np.ndarray
    path_hi: np.ndarray
    horizon: float
    dt: float
    assumptions: tuple = ()
    stays_in: Box | None = None

    @property
    def n_points(self) -> int:
        """Number :math:`N` of grid points."""
        return int(np.prod(self.shape))

    @property
    def n_states(self) -> int:
        """Two states per grid point."""
        return 2 * self.n_points

    @property
    def n_inputs(self) -> int:
        """Number of pairs (input, threshold)."""
        return len(self.inputs)

    @property
    def enabled(self) -> np.ndarray:
        """(|Q|, |P|) bool: the pairs from which every run surely has its event."""
        return np.asarray(self.transitions.enabled_mask, bool)

    @property
    def points(self) -> np.ndarray:
        """The grid points, an array of shape (N, n)."""
        return _points(self.eta, self.first, self.shape)

    @property
    def guarantee(self) -> Guarantee:
        """What the model proves: the state of the concrete system lies in the cell of the
        abstract state at every reading, for every choice of enabled inputs (R-0275, R-0276)."""
        from ..core import ReachSetInclusion

        return Guarantee(
            ReachSetInclusion(),
            self.assumptions,
            sources=(*LINE_SOURCES, MIXED_MONOTONE),
            results=(EVENT_RESULT, LINE_RESULT),
            note="every step of every run ends in a line cell that is a successor of its cell and "
            "lasts between `shortest` and `longest`; the first reading lies in a start box "
            "(without its lower face along the triggering coordinate), every later one in a "
            "line cell",
            time_scope=TimeScope("event_instants"),
        )

    def finite_transitions(self) -> ExplicitTransitions:
        """The finite system (:func:`ddma.core.as_finite`)."""
        return self.transitions

    def cell_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` (|Q|, n): the cells; the line cells have no extent along ``axis``. The
        lower face of a start box along ``axis`` belongs to the start box below."""
        x, h = self.points, np.tile(self.eta / 2, (self.n_points, 1))
        flat = h.copy()
        flat[:, self.axis] = 0.0
        x, h = np.vstack([x, x]), np.vstack([flat, h])
        return x - h, x + h

    def states_inside(self, S: Box) -> np.ndarray:
        """Mask of the states whose cell lies in the box ``S``."""
        lo, hi = self.cell_boxes()
        tol = _TOL * self.eta
        return np.all((lo >= S.lo - tol) & (hi <= S.hi + tol), axis=1)

    def state_of(self, x, start: bool = False) -> int:
        """The number of the state of the single point ``x``: its start box, or (``start``
        False) its line cell. -1 outside the grid; ValueError when ``x`` should lie on a line and
        does not."""
        x = np.asarray(x, float).reshape(-1)
        i = _nearest(x, self.eta)
        if not start:
            j = self.axis
            if abs(x[j] - i[j] * self.eta[j]) > 1e-6 * self.eta[j]:
                raise ValueError(f"coordinate {j} of {x.tolist()} is not on a line of the grid")
        i = i - self.first
        if np.any(i < 0) or np.any(i >= self.shape):
            return -1
        return int(np.ravel_multi_index(tuple(i), self.shape)) + (self.n_points if start else 0)

    def restrict(self, S: Box) -> LineAbstraction:
        """The model without the steps that could leave the box ``S`` on their way. Results on
        it hold at all times, not only at the readings (R-0275, item 4). Restricting twice keeps
        the state in both boxes."""
        if self.stays_in is not None:
            lo = np.maximum(S.lo, self.stays_in.lo)
            S = Box(lo, np.maximum(lo, np.minimum(S.hi, self.stays_in.hi)))
        tol = _TOL * self.eta
        with np.errstate(invalid="ignore"):
            ok = np.all((self.path_lo >= S.lo - tol) & (self.path_hi <= S.hi + tol), axis=2)
        return replace(self, transitions=_only(self.transitions, self.enabled & ok), stays_in=S)


def _points(eta, first, shape):
    return (np.stack([g.ravel() for g in np.indices(shape)], axis=1) + first) * eta


def _only(T: ExplicitTransitions, keep) -> ExplicitTransitions:
    """``T`` with the pairs of ``keep`` (a subset of the enabled ones)."""
    ptr, idx = T.rows()
    size = np.diff(ptr)
    use = keep.ravel()
    return ExplicitTransitions(
        keep,
        np.concatenate([[0], np.cumsum(np.where(use, size, 0))]),
        np.asarray(idx)[np.repeat(use, size)],
        check=False,
    )


class _Crossings:
    """For rows of cells: when and where the runs reach the lines, one entry per threshold.

    The time is cut into steps of the integrator. In one step the bounds move from box A to box
    B; the state then lies in the hull of A and B, widened, where the speed of a corner changes
    its sign, by a quarter of the step times the change of the speed (true when the speed stays
    between its values at the two ends [elementary])."""

    def __init__(self, lines_lo, lines_hi, axis, tol):
        K, R = lines_lo.shape
        self.down, self.up, self.axis, self.tol = lines_lo, lines_hi, axis, tol
        self.going = np.ones((K, R), bool)
        self.valid = np.ones((K, R), bool)
        self.shortest = np.full((K, R), np.inf)
        self.longest = np.full((K, R), np.nan)

    def start(self, lo, hi):
        K, R = self.going.shape
        n = lo.shape[1]
        self.end_lo = np.full((2, K, R, n), np.inf)
        self.end_hi = np.full((2, K, R, n), -np.inf)
        self.path_lo = np.broadcast_to(lo, (K, R, n)).copy()
        self.path_hi = np.broadcast_to(hi, (K, R, n)).copy()

    def step(self, rows, t0, t1, lo, hi, last_lo, last_hi, inside):
        """``lo, hi``: the states between ``t0`` and ``t1`` for the given rows; ``last``: at
        ``t1``; ``inside``: whether the bounds are valid there."""
        j = self.axis
        for k in range(len(self.going)):
            on = self.going[k, rows]
            if not on.any():
                continue
            r = rows[on]
            a, b = lo[on], hi[on]
            down, up = self.down[k, r], self.up[k, r]
            self.valid[k, r] &= inside[on]
            for way, hit in ((0, a[:, j] <= down + self.tol), (1, b[:, j] >= up - self.tol)):
                h = r[hit]
                self.end_lo[way, k, h] = np.minimum(self.end_lo[way, k, h], a[hit])
                self.end_hi[way, k, h] = np.maximum(self.end_hi[way, k, h], b[hit])
                self.shortest[k, h] = np.minimum(self.shortest[k, h], t0)
            a, b = a.copy(), b.copy()
            a[:, j] = np.minimum(np.maximum(a[:, j], down), up)
            b[:, j] = np.maximum(np.minimum(b[:, j], up), down)
            self.path_lo[k, r] = np.minimum(self.path_lo[k, r], a)
            self.path_hi[k, r] = np.maximum(self.path_hi[k, r], b)
            over = (last_hi[on, j] <= down - self.tol) | (last_lo[on, j] >= up + self.tol)
            self.longest[k, r[over]] = t1
            self.going[k, r[over | ~self.valid[k, r]]] = False


def _follow(d, lo, hi, u, cross, region, dt, horizon):
    """Integrates the embedding system by classical Runge-Kutta steps and feeds ``cross``."""
    n = lo.shape[1]

    def field(z, v):
        a, b = z[:, :n], z[:, n:]
        return np.hstack([np.asarray(d(a, b, v), float), np.asarray(d(b, a, v), float)])

    rows = np.arange(len(lo))
    z = np.hstack([lo, hi])
    speed = field(z, u)
    cross.start(lo, hi)
    for m in range(int(np.ceil(horizon / dt - 1e-9))):
        if not rows.size:
            break
        v = u[rows]
        k2 = field(z + dt / 2 * speed, v)
        k3 = field(z + dt / 2 * k2, v)
        new = z + dt / 6 * (speed + 2 * k2 + 2 * k3 + field(z + dt * k3, v))
        after = field(new, v)
        turns = np.sign(after) * np.sign(speed) <= 0  # else the way is monotone
        slack = np.where(turns, np.abs(after - speed) * dt / 4, 0.0)
        a = np.minimum(z, new) - slack
        b = np.maximum(z, new) + slack
        box_lo, box_hi = np.minimum(a[:, :n], a[:, n:]), np.maximum(b[:, :n], b[:, n:])
        inside = np.all((box_lo >= region.lo) & (box_hi <= region.hi), axis=1)
        cross.step(rows, m * dt, (m + 1) * dt, box_lo, box_hi, new[:, :n], new[:, n:], inside)
        keep = cross.going[:, rows].any(axis=0)
        rows, z, speed = rows[keep], new[keep], after[keep]


def build_line_abstraction(
    d: Callable,
    X: Box,
    eta,
    axis: int,
    inputs,
    lines,
    *,
    region: Box | None = None,
    exists: Callable | None = None,
    dt: float = 0.05,
    horizon: float = 500.0,
    origin: str = "",
) -> LineAbstraction:
    """The finite model on lines of a mixed-monotone system (module docstring; `ding2023synthesis`,
    Def. 6; R-0276).

    - ``d(x, x_hat, u)``: a decomposition function of the vector field on rows, as in the
      source's Def. 1: :math:`d(x, x, u) = f(x, u)`, :math:`d_i` does not fall when another
      coordinate :math:`x_j, j \\ne i` grows, and does not grow when :math:`\\hat x_j` does;
    - ``X``: a box; the grid points are the multiples of ``eta`` (n,) in it; ``axis``: the
      coordinate that triggers;
    - ``inputs`` (p, m): input points; ``lines``: thresholds as numbers of grid steps
      (``(1, 2, 3)`` with ``eta[axis] = 0.01``: 0.01, 0.02, 0.03);
    - ``region``: a box on which ``d`` has these properties (None: everywhere). A step for which
      the bounds leave it is disabled;
    - ``exists(points) -> bool``: which points of the infinite grid can occur (None: all), those
      outside ``X`` included. The nearest grid point of every state the system can be in must
      exist. For example the points with :math:`S + I \\le 1`, when these are fractions of a
      population *and 1 is a multiple of both grid steps*; with steps of 0.3 the state
      (0.76, 0.2) has the nearest point (0.9, 0.3), so that one would have to exist too. Points
      that do not exist are left out as successors;
    - ``dt``, ``horizon``: time step of the integrator, and how long a step is followed. A pair
      from which not every run is known to have its event by then is disabled;
    - ``origin``: where ``d`` comes from, for the record.

    A step that can end outside the grid is disabled. The integration error is not bounded; it is
    listed as an assumption."""
    eta = np.asarray(eta, float).reshape(-1)
    n = eta.size
    if np.any(~(eta > 0)) or not 0 <= int(axis) < n:
        raise ValueError("eta must be positive, axis an index of a coordinate")
    if not (0 < dt <= horizon < np.inf):
        raise ValueError("dt and horizon must be positive, dt not above horizon")
    axis = int(axis)
    ks = np.asarray(lines)
    if ks.ndim != 1 or not ks.size or np.any(ks != np.rint(ks)) or np.any(ks < 1):
        raise ValueError("lines must be positive whole numbers of grid steps")
    ks = ks.astype(np.int64)
    U = np.atleast_2d(np.asarray(inputs, float))
    first = np.ceil(np.asarray(X.lo, float) / eta - _TOL).astype(np.int64)
    last = np.floor(np.asarray(X.hi, float) / eta + _TOL).astype(np.int64)
    if np.any(last < first):
        raise ValueError("there is no grid point in X")
    shape = tuple(int(v) for v in last - first + 1)
    x = _points(eta, first, shape)
    N, K = len(x), len(ks)
    there = np.ones(N, bool) if exists is None else np.asarray(exists(x), bool).reshape(N)
    region = Box(np.full(n, -np.inf), np.full(n, np.inf)) if region is None else region

    # rows: (kind, point, input)
    use = np.flatnonzero(there)
    half = eta / 2
    flat = half.copy()
    flat[axis] = 0.0
    centre = np.tile(np.repeat(x[use], len(U), axis=0), (2, 1))
    h = np.repeat(np.stack([flat, half]), len(use) * len(U), axis=0)
    u = np.tile(U, (2 * len(use), 1))
    level = np.tile(np.repeat(np.rint(x[use, axis] / eta[axis]), len(U)), 2)
    cross = _Crossings(
        (level - ks[:, None]) * eta[axis], (level + ks[:, None]) * eta[axis], axis,
        _TOL * eta[axis],
    )  # fmt: skip
    _follow(d, centre - h, centre + h, u, cross, region, float(dt), float(horizon))

    Q, P = 2 * N, len(U) * K
    q_of = np.concatenate([use, N + use]).repeat(len(U))
    p_of = np.tile(np.arange(len(U)), 2 * len(use))
    enabled = np.zeros((Q, P), bool)
    shortest, longest = np.full((Q, P), np.nan), np.full((Q, P), np.nan)
    path_lo, path_hi = np.full((Q, P, n), np.nan), np.full((Q, P, n), np.nan)
    rows: dict = {}
    top = np.asarray(shape) - 1
    for k in range(K):
        done = np.isfinite(cross.longest[k]) & cross.valid[k]
        for r in np.flatnonzero(done):
            found = []
            for way, sign in ((0, -1), (1, 1)):
                a, b = cross.end_lo[way, k, r], cross.end_hi[way, k, r]
                if a[axis] > b[axis]:  # no run can end on this line
                    continue
                i = np.ceil((a - half) / eta - _TOL).astype(np.int64) - first
                m = np.floor((b + half) / eta + _TOL).astype(np.int64) - first
                i[axis] = m[axis] = int(level[r]) + sign * int(ks[k]) - first[axis]
                # cells outside the grid count only when some state there can occur
                if np.any(i < 0) or np.any(m > top):
                    if exists is None or not _none_exists(exists, i, m, first, top, eta):
                        found = None
                        break
                    i, m = np.maximum(i, 0), np.minimum(m, top)
                    if np.any(i > m):
                        continue
                grid = np.ix_(*(np.arange(p, q + 1) for p, q in zip(i, m)))
                cells = np.ravel_multi_index(grid, shape).ravel()
                found.append(cells[there[cells]])
            if found is None or not sum(len(c) for c in found):
                continue
            q, p = int(q_of[r]), int(p_of[r]) * K + k
            rows[q * P + p] = np.concatenate(found)
            enabled[q, p] = True
            shortest[q, p], longest[q, p] = cross.shortest[k, r], cross.longest[k, r]
            path_lo[q, p], path_hi[q, p] = cross.path_lo[k, r], cross.path_hi[k, r]
    size = np.zeros(Q * P, np.int64)
    order = sorted(rows)
    size[order] = [len(rows[i]) for i in order]
    idx = np.concatenate([rows[i] for i in order]) if order else np.zeros(0, np.int64)
    T = ExplicitTransitions(enabled, np.concatenate([[0], np.cumsum(size)]), idx)
    return LineAbstraction(
        eta, first, shape, axis,
        np.hstack([np.repeat(U, K, axis=0), np.tile(ks, len(U))[:, None]]),
        T, shortest, longest, path_lo, path_hi, float(horizon), float(dt),
        _assumptions(region, exists is not None, dt, origin),
    )  # fmt: skip


def _none_exists(exists, i, m, first, top, eta) -> bool:
    """Whether no point outside the grid among the indices i..m can occur."""
    axes = (np.arange(a, b + 1) for a, b in zip(i, m))
    grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    out = grid[np.any((grid < 0) | (grid > top), axis=1)]
    return not np.any(exists((out + first) * eta))


def _assumptions(region, partial, dt, origin) -> tuple:
    where = "everywhere" if np.all(np.isinf(region.lo)) else (
        f"on [{region.lo.tolist()}, {region.hi.tolist()}], which the bounds do not leave"
    )  # fmt: skip
    out = [
        Assumption(
            "decomposition_function",
            f"d is a decomposition function of the vector field {where}"
            + (f"; from: {origin}" if origin else ""),
            origin="given",
            source=MIXED_MONOTONE,
        ),
        Assumption(
            "integration",
            f"the bounds are solutions of the embedding system computed with classical "
            f"Runge-Kutta steps of {dt:g}; their error is not bounded, and between two of them "
            "the speed of each corner stays between its values at the two ends",
            origin="given",
            certified=False,
        ),
        Assumption(
            "event_rule",
            "a step ends at the moment the triggering coordinate reaches one of its two lines; "
            "the state is seen and the input changed at that moment",
            origin="given",
        ),
    ]
    if partial:
        out.append(
            Assumption(
                "states_that_exist",
                "the nearest grid point of every state of the system, also outside X, exists "
                "(given as a function of the points)",
                origin="given",
            )
        )
    return tuple(out)


# -- control -----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class LineController:
    """Reach a target set within finitely many readings, then stay in it
    (:func:`reach_and_stay`).

    - ``going``, ``staying``: the model restricted to the safe set and to the target;
    - ``stay`` (|Q|,): the states from which the state stays in the target for ever;
      ``stay_allowed`` (|Q|, |P|) the inputs there;
    - ``winning`` (|Q|,), ``value`` (|Q|,): from where ``stay`` can be reached, and the least
      number of steps in which this is sure;
    - ``allowed`` (|Q|, |P|): on the lines every input whose successors all have a smaller value,
      in the first step every input whose successors all win (the source's
      :math:`\\tilde\\pi` and :math:`\\tilde\\pi_0`);
    - ``time`` (|Q|,): a proven upper bound on the time until ``stay`` is reached when
      :meth:`fastest` picks the inputs."""

    going: LineAbstraction
    staying: LineAbstraction
    stay: np.ndarray
    stay_allowed: np.ndarray
    winning: np.ndarray
    value: np.ndarray
    allowed: np.ndarray
    time: np.ndarray
    policy: np.ndarray

    @property
    def guarantee(self) -> Guarantee:
        """The closed loop reaches the target and stays there, keeping in the safe set at all
        times (`ding2023synthesis`, Props. 3 and 4; R-0276)."""
        g = self.going.guarantee
        between = Guarantee(
            SpecificationSatisfied("avoid_between_instants"),
            self.going.assumptions,
            sources=LINE_SOURCES,
            results=(EVENT_RESULT,),
            note="the state keeps in the safe set (once there, in the target) at all times",
        )
        return Guarantee(
            SpecificationSatisfied("reach_and_stay"),
            self.going.assumptions,
            sources=(Citation("ding2023synthesis", "Props. 3 and 4"),),
            results=(LINE_RESULT,),
            depends_on=(g, between),
            time_scope=TimeScope("event_instants", between_samples=between),
        )

    @property
    def time_guarantee(self) -> Guarantee:
        """``time`` bounds the time to the target with the inputs of :meth:`fastest`."""
        return Guarantee(
            CostBound("time to the target"),
            self.going.assumptions,
            sources=(Citation("reissig2019symbolic", "Thm. V.6"),),
            results=("R-0067", EVENT_RESULT, LINE_RESULT),
            depends_on=(self.going.guarantee,),
        )

    def inputs(self, x, start: bool = False) -> np.ndarray:
        """All allowed rows :math:`(u, k)` at ``x`` (empty: none). ``start``: whether this is
        the first reading. In ``stay`` they keep the state in the target."""
        q = self.going.state_of(x, start)
        if q < 0:
            return self.going.inputs[:0]
        row = self.stay_allowed[q] if self.stay[q] else self.allowed[q]
        return self.going.inputs[row]

    def fastest(self, x, start: bool = False):
        """The row :math:`(u, k)` with the smallest proven time to the target (in ``stay``: the
        first allowed one), or None."""
        q = self.going.state_of(x, start)
        if q >= 0 and not self.stay[q] and self.policy[q] >= 0:
            return self.going.inputs[self.policy[q]]
        rows = self.inputs(x, start)
        return rows[0] if len(rows) else None


def reach_and_stay(
    model: LineAbstraction, safe: Box, target: Box, *, safe_states=None, target_states=None
) -> LineController:
    """The source's two games on a line model.

    First Algorithm 1 (a safety game): the line cells from which the state can be kept in
    ``target`` at all times. Then Algorithm 2 (a reachability game): the states from which one of
    these cells is reached after finitely many readings, keeping in ``safe`` at all times.

    ``safe_states``, ``target_states`` (|Q|,): which abstract states count as safe and as in the
    target; default: those whose cell lies in the box. The source takes fewer (the points whose
    *two* neighbouring cells on each side fit)."""
    going = model.restrict(safe)
    staying = going.restrict(target)  # in both boxes, if the target is not inside `safe`
    ok = model.states_inside(safe) if safe_states is None else np.asarray(safe_states, bool)
    goal = model.states_inside(target) if target_states is None else np.asarray(target_states, bool)
    s = staying.transitions.safety(goal & ok)
    r = going.transitions.reach_avoid(s.winning, ~ok)
    time, policy = _worst_time(going, s.winning, r.winning, ok)
    N, allowed = model.n_points, r.allowed.copy()
    first = going.transitions.all_in(r.winning) & ok[:, None]
    allowed[N:] = first[N:]
    return LineController(
        going, staying, s.winning, s.allowed, r.winning, r.value, allowed, time, policy
    )


def _worst_time(model, stay, winning, ok):
    """The least worst-case time to ``stay`` (`reissig2019symbolic`, Algorithm 1, with the
    longest duration of each step as its cost)."""
    from ..core.goal.costs import FiniteCosts, optimal_stopping

    longest = np.where(np.isfinite(model.longest), model.longest, np.inf)
    longest[~ok] = np.inf
    end = np.where(stay, 0.0, np.inf)
    c = optimal_stopping(model.transitions, FiniteCosts(end, longest))
    return np.where(winning, c.value, np.inf), np.where(stay, -1, c.policy)
