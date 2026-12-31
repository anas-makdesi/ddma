"""Finite models whose inputs are sets of real inputs, and a controller that picks the cheapest
input of the set online (Riccardi, Badings, Laurenti, Abate and De Schutter 2026,
[riccardi2026temporal]).

A usual finite model of a random system fixes one real input per cell. Here each abstract input
:math:`p` stands for a whole box of real inputs around a centre,

.. math:: U_p = \\{u \\in U : |u - u_p| \\le \\epsilon\\}

(Defs. 3 and 6), and the probability bounds hold for every one of them (eqs. (8), (9)). The lower
bound :math:`\\lambda` on the probability of the goal then holds for every controller that applies,
at each step, *some* input of the box its cell is assigned (Thm. 1, Cor. 1). Which one is free, so a
second goal such as little control effort can be pursued online.

- :class:`InputBoxes`: the boxes :math:`U_p`. They may overlap or leave gaps. They also serve as the
  inputs of :func:`ddma.core.interval_abstraction`, which gives the full relation record;
- :func:`reach_avoid_sets`: the lower bound and the box per cell for "reach a target, avoid a set"
  without a time limit, on grids too large for that function: the next cell is described axis by
  axis, and landings far in the tails of the noise count as failed;
- :func:`largest_radius`: the largest boxes that keep a wanted :math:`\\lambda`;
- :class:`PredictiveSelector`: predicts a few steps ahead without noise and applies the first input
  of the cheapest plan (Alg. 1, Sec. 7).

**Where ddma departs from the source.** The source writes the online problem as a mixed-integer
quadratic program over a piecewise affine approximation of the system and solves it with a
commercial solver. ddma searches plans on a grid that is refined around the best one, with the
system itself. A plan is given by its position inside the box of the predicted cell, so every plan
keeps the constraint and the problem is never infeasible. The plan found need not be the best one;
the bound :math:`\\lambda` does not depend on it. The source chooses the radius by eye at the
"elbow" of a curve; :func:`largest_radius` uses that the best bound never grows with the radius
(theory page ``R-0140``, which also lists what does not fit in the source's experiments).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.capability import has
from ..core.finite_model.finite_stochastic import IntervalTransitions
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box
from ..core.goal.labels import box_tests
from ..core.goal.unlimited import lowest_reach
from ..core.guarantee.guarantees import Citation, Guarantee, ValueBounds
from ..core.system.noise import BoxProbability, coordinate_least, coordinate_range
from ..core.system.statespace import _checked
from ..core.system.stochastic import StochasticSystem

__all__ = [
    "InputBoxes",
    "PredictiveSelector",
    "Run",
    "VerifiedInputSets",
    "largest_radius",
    "nearest_target_center",
    "quadratic_cost",
    "reach_avoid_sets",
]

_SOURCE = "riccardi2026temporal"
_RESULT = "R-0140"
#: most rounds in which boxes are exchanged for better ones
MAX_ROUNDS = 50
#: inputs whose values differ by less than this (relative) count as equally good; well above the
#: rounding of the values (about 1e-13), which differs between processors
TIE_TOL = 1e-8
#: relative gain of one step below which it is taken for rounding
ROUNDING = 1e-12
#: most steps of the recursion that evaluates a choice of boxes without the exact solver
MAX_STEPS = 5000
#: most cells for which the exact solver is the default (it factorises a matrix of this size)
EXACT_CELLS = 10_000


# ------------------------------------------------------------------ the input sets
class InputBoxes:
    """The boxes :math:`U_p = [u_p - \\epsilon, u_p + \\epsilon] \\cap U`, one per centre.

    ``centers`` (P, n_u) lie in the box ``space``; ``radius`` is a number or a vector (one entry per
    input coordinate), 0 for single inputs. It offers what the finite models of ddma ask of an input
    partition (``n_cells``, ``cell``, ``cell_boxes``), although the boxes may overlap or leave gaps.
    ``lo`` and ``hi`` are therefore an empty box: nothing is claimed to be filled, and
    :func:`ddma.core.probability_bounds` states its upper bound for the inputs of the boxes only."""

    def __init__(self, centers, radius, space: Box):
        centers = np.atleast_2d(np.asarray(centers, float))
        if not isinstance(space, Box):
            raise TypeError("space must be a Box")
        if centers.shape[1] != space.dim or not centers.size:
            raise ValueError(f"centers must be rows of {space.dim} numbers")
        if not np.all((centers >= space.lo) & (centers <= space.hi)):
            raise ValueError("every center must lie in the input set")
        radius = np.asarray(radius, float)
        if radius.ndim > 1 or radius.size not in (1, space.dim):
            raise ValueError(f"radius must be a number or {space.dim} numbers")
        if not np.all(np.isfinite(radius)) or np.any(radius < 0):
            raise ValueError("radius must be finite and >= 0")
        self.centers, self.space = centers, space
        self.radius = np.broadcast_to(radius.ravel(), (space.dim,)).copy()
        self._lo = np.maximum(centers - self.radius, space.lo)
        self._hi = np.minimum(centers + self.radius, space.hi)

    @classmethod
    def grid(cls, space: Box, counts, radius) -> InputBoxes:
        """Centres on a grid over ``space`` that includes its ends, ``counts`` per coordinate (a
        coordinate with one centre has it in the middle)."""
        counts = np.broadcast_to(np.asarray(counts, int).ravel(), (space.dim,))
        if np.any(counts < 1):
            raise ValueError("counts must be >= 1")
        axes = [
            np.linspace(a, b, n) if n > 1 else np.array([(a + b) / 2])
            for a, b, n in zip(space.lo, space.hi, counts, strict=True)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        return cls(np.column_stack([m.ravel() for m in mesh]), radius, space)

    def with_radius(self, radius) -> InputBoxes:
        """The same centres with another radius."""
        return InputBoxes(self.centers, radius, self.space)

    @property
    def n_cells(self) -> int:
        """Number of boxes."""
        return self.centers.shape[0]

    @property
    def ndim(self) -> int:
        """Number of input coordinates."""
        return self.space.dim

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of an empty box (see the class)."""
        return np.full(self.ndim, np.inf)

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of an empty box (see the class)."""
        return np.full(self.ndim, -np.inf)

    def cell(self, p) -> Box:
        """The box number ``p``."""
        p = int(p)
        if not 0 <= p < self.n_cells:
            raise IndexError(f"there are {self.n_cells} input boxes, asked for number {p}")
        return Box(self._lo[p], self._hi[p])

    def cell_boxes(self, p) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` of the boxes with the numbers ``p``."""
        return self._lo[p], self._hi[p]

    def same_as(self, other) -> bool:
        """Whether ``other`` holds the same boxes in the same order."""
        return (
            isinstance(other, InputBoxes)
            and np.array_equal(self._lo, other._lo)
            and np.array_equal(self._hi, other._hi)
        )

    def __repr__(self) -> str:
        return f"InputBoxes({self.n_cells} boxes, radius={self.radius.tolist()})"


# ------------------------------------------------------------------ the finite model
def _reach_of(law, tail: float) -> float:
    """A distance ``z`` with :math:`\\Pr(|\\varsigma| > z) \\le` ``tail``, up to rounding (what
    lies further out is bounded separately, so this only sets the size of the model)."""

    def beyond(z):
        return 1.0 - law.mass(np.array(-z), np.array(z))[0]

    z = 1.0
    while beyond(z) > tail:
        z *= 1.05
        if z > 1e12:
            raise ValueError("the noise law has too much mass far out for this tail")
    while z > 1e-12 and beyond(z / 1.05) <= tail:
        z /= 1.05
    return z


@dataclass
class _Axis:
    """Bounds, per pair, for the coordinate of the next state along one axis: ``cells``
    (pairs, W) with -1 for no cell, ``low`` and ``high`` for landing in each, and ``inside``, a
    lower bound for landing in any of them. On an axis that closes on itself, only the copies of a
    cell inside the window are added up; landing in any other copy counts as outside."""

    cells: np.ndarray
    low: np.ndarray
    high: np.ndarray
    inside: np.ndarray


def _axis(edges, period, law, m_lo, m_hi, s_lo, s_hi, z) -> _Axis:
    """The cells of one axis that the next state can reach, up to the tail beyond ``z``."""
    n = edges.size - 1
    a, b = m_lo - z * s_hi, m_hi + z * s_hi
    if period:
        turn = edges[-1] - edges[0]
        first = np.floor((a - edges[0]) / turn).astype(np.int64)
        last = np.floor((b - edges[0]) / turn).astype(np.int64)
        j0 = first * n + np.searchsorted(edges, a - first * turn, "right") - 1
        j1 = last * n + np.searchsorted(edges, b - last * turn, "right") - 1
        # one more cell on either side, in case a or b was rounded across an edge
        j0, j1 = j0 - 1, j1 + 1
    else:
        j0 = np.maximum(np.searchsorted(edges, a, "left") - 1, 0)
        j1 = np.minimum(np.searchsorted(edges, b, "right") - 1, n - 1)
    width = int(max((j1 - j0).max() + 1, 1))
    j = j0[:, None] + np.arange(width)
    real = j <= j1[:, None]
    j = np.where(real, j, np.maximum(j1, j0)[:, None])  # a valid number; masked below
    if period:
        turns, cells = np.divmod(j, n)
        shift = turns * turn
    else:
        cells, shift = np.clip(j, 0, n - 1), 0.0
    left, right = edges[cells] + shift, edges[cells + 1] + shift
    m1, m2, s1, s2 = (np.asarray(v)[:, None] for v in (m_lo, m_hi, s_lo, s_hi))
    # cells are half-open, but for the last one of an axis that does not close on itself
    open_end = np.ones_like(real) if period else cells < n - 1
    inner = np.where(open_end, np.maximum(np.nextafter(right, -np.inf), left), right)
    # an angle is moved by whole turns, here and in VerifiedInputSets.wrap: allow for the rounding
    d = 0.0
    if period:
        size = np.abs(edges).max() + turn + np.maximum(np.abs(a), np.abs(b))
        d = (8 * np.finfo(float).eps * size)[:, None]
    fits = inner - d >= left + d
    x, y = left + d, np.maximum(inner - d, left + d)
    low = np.minimum(*(coordinate_least(law, x, y, m1, m2, s) for s in (s1, s2)))
    high = coordinate_range(law, left - d, right + d, m1, m2, s1, s2)[1]
    low, high = low * (real & fits), high * real
    # landing anywhere in the window: one interval
    some = j1 >= j0
    w_lo = left[:, 0]
    w_hi = inner[np.arange(j1.size), np.clip(j1 - j0, 0, width - 1)]
    if period:
        w_lo, w_hi = w_lo + d[:, 0], w_hi - d[:, 0]
    some = some & (w_hi >= w_lo)
    ends = [
        coordinate_least(law, w_lo, np.maximum(w_hi, w_lo), m_lo, m_hi, s) for s in (s_lo, s_hi)
    ]
    inside = np.where(some, np.minimum(*ends), 0.0)
    if period and width >= n:
        # add up the turns of each cell
        pair = np.repeat(np.arange(j.shape[0]), width)
        at = pair * n + cells.ravel()
        low, high = (np.bincount(at, v.ravel(), j.shape[0] * n).reshape(-1, n) for v in (low, high))
        eps = 2 * width * np.finfo(float).eps
        low, high = low * (1 - eps), np.minimum(high * (1 + eps), 1.0)
        cells = np.broadcast_to(np.arange(n), low.shape)
    elif period:  # a window across the ends: put the cells in increasing order
        order = np.argsort(np.where(high > 0, cells, n), axis=1, kind="stable")
        cells, low, high = (np.take_along_axis(v, order, axis=1) for v in (cells, low, high))
    return _Axis(np.where(high > 0, cells, -1), low, high, inside)


def _landing_model(system, X, inputs, free, periods, tail, chunk) -> IntervalTransitions:
    """The interval model on the cells of ``X`` for the states ``free``; the other states, whose
    outcome is decided, have no enabled input. State ``X.n_cells`` collects landings outside the
    grid and in the far tails."""
    form, laws = system.noise_form, system.law.components
    K, P, n = X.n_cells, inputs.n_cells, X.ndim
    z = [_reach_of(law, tail) for law in laws]
    strides = [int(np.prod(X.shape[i + 1 :], dtype=np.int64)) for i in range(n)]
    pairs = (np.flatnonzero(free)[:, None] * P + np.arange(P)).ravel()
    count = np.zeros((K + 1) * P, np.int64)
    parts = [[np.zeros(0, np.int64)], [np.zeros(0)], [np.zeros(0)]]
    eps = (n + 1) * np.finfo(float).eps
    for at in range(0, pairs.size, chunk):
        k = pairs[at : at + chunk]
        box = (*X.cell_boxes(k // P), *inputs.cell_boxes(k % P))
        m = tuple(_checked(v, k.size, n) for v in form.nominal_box(*box))
        s = form.scale_bounds(*box)
        for low, high, what in ((*m, "nominal_box"), (*s, "the scale")):
            if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high)) and np.all(low <= high)):
                raise ValueError(f"{what} must return finite bounds with lo <= hi")
        if np.any(np.asarray(s[0]) < 0):
            raise ValueError("the scale of the noise must be >= 0")
        cells, inside = np.zeros((k.size, 1), np.int64), np.ones(k.size)
        lo, hi = np.ones((2, k.size, 1))
        for i in range(n):
            axis = _axis(X.edges[i], i in periods, laws[i], m[0][:, i], m[1][:, i],
                         s[0][:, i], s[1][:, i], z[i])  # fmt: skip
            step = np.where(axis.cells < 0, -(K + 1) * n, axis.cells * strides[i])
            cells = (cells[:, :, None] + step[:, None, :]).reshape(k.size, -1)
            lo = (lo[:, :, None] * axis.low[:, None, :]).reshape(k.size, -1)
            hi = (hi[:, :, None] * axis.high[:, None, :]).reshape(k.size, -1)
            inside = inside * axis.inside
        # the collecting state comes last in its row
        cells = np.column_stack([cells, np.full(k.size, K)])
        lo = np.column_stack([lo * (1 - eps), np.zeros(k.size)])
        out = np.clip(1.0 - inside * (1 - eps) + eps, 0.0, 1.0)
        hi = np.column_stack([np.minimum(hi * (1 + eps), 1.0), out])
        keep = cells >= 0
        count[k] = keep.sum(axis=1)
        for store, v in zip(parts, (cells, lo, hi), strict=True):
            store.append(v[keep])
    return IntervalTransitions(P, np.append(0, np.cumsum(count)), *map(np.concatenate, parts))


# ------------------------------------------------------------------ the verified sets
@dataclass(frozen=True, eq=False)
class VerifiedInputSets:
    """What :func:`reach_avoid_sets` returns: every controller that applies in each cell some input
    of its box reaches the target with at least the probability ``lower`` of the cell of the first
    state.

    - ``lower`` (cells + 1): the bound :math:`\\lambda` per cell; the last entry is the outside;
    - ``policy`` (cells + 1): the number of the input box per cell, -1 where the goal is decided;
    - ``partition``, ``inputs``, ``target_cells``, ``periods``, ``guarantee``."""

    lower: np.ndarray
    policy: np.ndarray
    partition: RectangularPartition
    inputs: InputBoxes
    target_cells: np.ndarray
    periods: tuple
    guarantee: Guarantee

    def wrap(self, x) -> np.ndarray:
        """``x`` with its periodic coordinates moved into the grid."""
        x = np.array(x, float)
        for i in self.periods:
            a, b = self.partition.lo[i], self.partition.hi[i]
            y = a + np.mod(x[..., i] - a, b - a)
            x[..., i] = np.where(y >= b, a, y)
        return x

    def cell_of(self, x) -> np.ndarray:
        """The cell of each row of ``x``; ``partition.n_cells`` outside the grid."""
        X = np.atleast_2d(self.wrap(x))
        q = np.full(X.shape[0], self.partition.n_cells, np.int64)
        ok = np.all((X >= self.partition.lo) & (X <= self.partition.hi), axis=1)
        if ok.any():
            q[ok] = self.partition.index_of(X[ok])
        return q

    def at(self, x):
        """The bound at the state ``x`` (or at each row)."""
        out = self.lower[self.cell_of(x)]
        return float(out[0]) if np.ndim(x) <= 1 else out

    def input_set(self, x) -> Box | None:
        """The box of allowed inputs at the state ``x``; None where the goal is decided."""
        p = int(self.policy[self.cell_of(x)[0]])
        return None if p < 0 else self.inputs.cell(p)


def _proven(model, rows, chosen, goal, exact: bool, tol: float) -> np.ndarray:
    """A lower bound when state ``rows[i]`` uses the input ``chosen[i]``: the checked one without a
    time limit (``exact``, ``R-0095``), or the value for a finite number of steps, which is never
    larger. On a model with these rows only, as the solver goes over a whole model."""
    ptr, idx, lower, upper = model.table()
    k = rows * model.n_inputs + chosen
    size = np.zeros(model.n_states, np.int64)
    size[rows] = ptr[k + 1] - ptr[k]
    new = np.append(0, np.cumsum(size))
    e = np.arange(new[-1]) + np.repeat(ptr[k] - new[rows], size[rows])
    one = IntervalTransitions(1, new, idx[e], lower[e], upper[e])
    if exact:
        return lowest_reach(one, rows, goal)
    V = goal.astype(float)
    for _ in range(MAX_STEPS):
        value = np.clip(np.maximum(one.mean(V, False, rows), V[rows]), 0.0, 1.0)
        # relative, as a bound can grow for a long time from very small values
        settled = np.all(value - V[rows] <= tol * value)
        V = V.copy()
        V[rows] = value
        if settled:
            break
    return V


def _first_best(table, gap: float = TIE_TOL) -> tuple:
    """Per row the first column whose value is the largest up to ``gap``, and that value.
    Equally good inputs are common, and rounding, which differs between processors, must not
    choose among them."""
    best = np.argmax(table >= (1 - gap) * table.max(axis=1, keepdims=True), axis=1)
    return best, table[np.arange(best.size), best]


def _choose_boxes(model, goal, rows, sweeps: int, tol: float, exact: bool) -> tuple:
    """``(lower, policy)``: a proven lower bound per state for the boxes ``policy``, found by
    iterating the one-step recursion and then improving the choice while its bound grows."""
    P = model.n_inputs
    policy, V = np.full(model.n_states, -1, np.int64), goal.astype(float)
    if not rows.size:
        return V, policy
    policy[rows] = 0
    pairs = (rows[:, None] * P + np.arange(P)).ravel()
    each = np.arange(rows.size)
    for _ in range(sweeps):
        table = model.mean(V, False, pairs).reshape(-1, P)
        best, value = _first_best(table)
        # replaced only for a real gain: a tie could be a box that never arrives. The gain is
        # relative, as from far away the first values are tiny
        better = value > V[rows] * (1 + 1e-6)
        policy[rows[better]] = best[better]
        done = np.all(value - V[rows] <= tol * value) and not better.any()
        V = V.copy()
        V[rows] = np.clip(np.maximum(value, V[rows]), 0.0, 1.0)
        if done:
            break
    V = _proven(model, rows, policy[rows], goal, exact, tol)
    fine = False
    for _ in range(MAX_ROUNDS):
        table = model.mean(V, False, pairs).reshape(-1, P)
        # against the box in use, as V is lowered by its rounding error
        gap = ROUNDING if fine else TIE_TOL
        best, value = _first_best(table, gap)
        better = value > table[each, policy[rows]] * (1 + gap)
        gain = 0.0
        if better.any():
            new = policy.copy()
            new[rows[better]] = best[better]
            W = _proven(model, rows, new[rows], goal, exact, tol)
            if fine and np.max(W - V) > 100 * tol:
                # only the states with a gain of their own: the others are ties
                small = rows[W[rows] - V[rows] <= 100 * tol]
                new[small] = policy[small]
                W = _proven(model, rows, new[rows], goal, exact, tol)
            # rounding can make a choice worse: keep the one whose bound is better
            gain = -np.inf if np.any(W < V - tol) else np.max(W - V)
            if gain > 100 * tol or (gain >= 0 and not fine):
                policy, V = new, W
        if gain > 100 * tol:
            fine = False
            continue
        # too little to be worth another round. But a gain of 1e-9 in one step, hidden among the
        # ties, can be one of 0.5 in the end: look for one, and else keep the choice as it is
        if fine:
            break
        fine = True
    return V, policy


def _check(system, X, inputs, periods, tail):
    if not isinstance(system, StochasticSystem) or system.noise_form is None:
        raise TypeError("the system must be a StochasticSystem of the form f0 + s * noise")
    if not system.noise_form.has_range or system.noise_form.clip_to is not None:
        raise TypeError("the system needs bounds over a cell (nominal_box) and no clip_to")
    if not has(system.law, BoxProbability) or not getattr(system.law, "components", None):
        raise TypeError("the noise needs a known law with independent coordinates")
    if not isinstance(X, RectangularPartition) or X.ndim != system.n_x:
        raise TypeError("X must be a RectangularPartition of the states")
    if not isinstance(inputs, InputBoxes) or inputs.ndim != system.n_u:
        raise TypeError("inputs must be InputBoxes of the inputs of the system")
    U = system.input_space
    if not isinstance(U, Box) or np.any(inputs._lo < U.lo) or np.any(inputs._hi > U.hi):
        raise ValueError("the input boxes leave the input set of the system")
    if any(not 0 <= i < X.ndim for i in periods):
        raise ValueError("periods holds the numbers of state coordinates")
    if not 0.0 < tail < 1e-3:
        raise ValueError("tail must be a small positive number")


def _tests(region, X, periods) -> tuple[np.ndarray, np.ndarray]:
    """Per cell, whether it lies in ``region`` and whether it meets it. On a coordinate that closes
    on itself also with the cell moved by one period; regions that reach further are refused."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    inner, meets = box_tests(region, lo, hi)
    turn, around = X.hi - X.lo, list(periods)
    for i in around:
        u, v = X.lo.copy(), X.hi.copy()
        u[around], v[around] = -np.inf, np.inf
        gap = 1e-9 * turn[i]  # covered by the copies two periods away
        below, above = v.copy(), u.copy()
        below[i], above[i] = X.lo[i] - turn[i] - gap, X.hi[i] + turn[i] + gap
        if np.any(box_tests(region, np.stack([u, above]), np.stack([below, v]))[1]):
            raise ValueError(
                f"a set reaches more than one period outside the grid in coordinate {i}; give one "
                "period of it, also for a set that holds every value"
            )
    for turns in itertools.product(range(-2, 3), repeat=len(around)):
        shift = np.zeros(X.ndim)
        shift[around] = turns
        if np.any(shift):
            more = box_tests(region, lo + shift * turn, hi + shift * turn)
            inner, meets = inner | more[0], meets | more[1]
    return inner, meets


def reach_avoid_sets(
    system, X, inputs: InputBoxes, *, target, avoid=None, periods=(), tail: float = 1e-12,
    sweeps: int = 200, tol: float = 1e-7, exact: bool | None = None, chunk: int = 5_000,
) -> VerifiedInputSets:  # fmt: skip
    """One input box per cell such that every controller that stays in the boxes reaches ``target``
    and never enters ``avoid`` or leaves the grid before, with a proven probability
    ([riccardi2026temporal], Secs. 5, 6; no time limit).

    - ``system``: a :class:`~ddma.core.StochasticSystem`
      :math:`x^+ = f_0(x, u) + s \\odot \\varsigma` with independent noise coordinates and bounds of
      :math:`f_0` over boxes (``nominal_box``);
    - ``X``: the grid of the states; ``inputs``: the boxes :math:`U_p`;
    - ``target``, ``avoid``: sets of states. A cell counts as target only if it lies in ``target``,
      and as forbidden as soon as it meets ``avoid``, so the sets need not follow the grid (Remark
      2 of the source);
    - ``periods``: numbers of the coordinates that close on themselves, such as an angle; the grid
      covers one period. The system is given without wrapping:
      :math:`f_0(x + T e_i, u) = f_0(x, u) + T e_i`. ``target`` and ``avoid`` are read up to whole
      periods and may reach up to one period beyond the grid;
    - ``tail``: landings further out than this probability per axis are counted as failed, which can
      only lower the result;
    - ``sweeps``, ``tol``: how long the choice of boxes is prepared by the N-step recursion, and the
      gain below which it is no longer changed. They affect which boxes are chosen, not whether the
      bound holds;
    - ``exact``: how the boxes chosen are evaluated. True: without a time limit, by the check of
      ``R-0095``, which solves linear equations with one unknown per cell. False: the value for a
      finite number of steps, a valid bound that can lie below. None: exact up to 10,000 cells;
    - ``chunk``: pairs of cell and box handled at once (memory).

    The recursion is not simply run until it settles: with large boxes it can creep for a long time
    far below its limit (``R-0140``, item 4). The numbers are in double precision; the landing
    probabilities are moved outwards by their rounding error."""
    periods = tuple(sorted({int(i) for i in periods}))
    _check(system, X, inputs, periods, tail)
    goal = _tests(target, X, periods)[0]
    if avoid is not None:
        bad = _tests(avoid, X, periods)[1]
        goal = goal & ~bad
    else:
        bad = np.zeros(X.n_cells, bool)
    free = ~goal & ~bad
    exact = X.n_cells <= EXACT_CELLS if exact is None else bool(exact)
    model = _landing_model(system, X, inputs, free, periods, tail, chunk)
    V, policy = _choose_boxes(
        model, np.append(goal, False), np.flatnonzero(free), sweeps, tol, exact
    )
    guarantee = Guarantee(
        ValueBounds(
            "reach the target and avoid the forbidden set and the outside of the grid before",
            None,
            "lower bound for every controller that applies in each cell an input of its box; "
            "no upper bound",
        ),
        sources=(Citation(_SOURCE, "Thm. 1, Cor. 1, eqs. (8), (9)"),),
        results=(_RESULT, "R-0096", "R-0095", "R-0090"),
        note="noise independent over time; the state is measured exactly",
    )
    return VerifiedInputSets(V, policy, X, inputs, np.append(goal, False), periods, guarantee)


def largest_radius(
    system, X, inputs: InputBoxes, x0, threshold: float, *, rounds: int = 8, **goal
) -> tuple[VerifiedInputSets, float]:
    """The largest boxes ``share * inputs.radius``, ``share`` in [0, 1], that keep the bound at
    ``x0`` at ``threshold`` or above: ``(sets, share)``, found by halving. The best bound does not
    grow with the radius (``R-0140``, item 2); for the computed one this holds up to about ``tail``
    and the search for the boxes, so "largest" is up to that too. The bound returned is valid.
    ``goal``: the keywords of :func:`reach_avoid_sets`. ValueError when single inputs (radius 0)
    miss the threshold."""

    def solve(share):
        return reach_avoid_sets(system, X, inputs.with_radius(share * inputs.radius), **goal)

    best = solve(1.0)
    if best.at(x0) >= threshold:
        return best, 1.0
    best, low, high = solve(0.0), 0.0, 1.0
    if best.at(x0) < threshold:
        raise ValueError(
            f"with single inputs the bound is {best.at(x0):.4g}, below {threshold:.4g}"
        )
    for _ in range(rounds):
        mid = (low + high) / 2
        sets = solve(mid)
        if sets.at(x0) >= threshold:
            best, low = sets, mid
        else:
            high = mid
    return best, low


# ------------------------------------------------------------------ picking inputs online
def quadratic_cost(Q, R, periods: dict | None = None) -> Callable:
    """The stage cost :math:`(r - x)^\\top Q (r - x) + u^\\top R u` of the source's experiments
    (Sec. 7.2), on rows, returned as the pair (state part, input part). ``periods``: the
    period of each state coordinate that closes on itself, ``{2: 2 * np.pi}``; the difference is
    then the shortest one."""
    Q, R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))

    def cost(x, u, r):
        d = np.atleast_2d(np.asarray(r, float)) - x
        for i, turn in (periods or {}).items():
            d[:, i] -= turn * np.round(d[:, i] / turn)
        return np.einsum("ij,jk,ik->i", d, Q, d), np.einsum("ij,jk,ik->i", u, R, u)

    return cost


def nearest_target_center(sets: VerifiedInputSets) -> Callable:
    """The reference point of the source (Sec. 7.1): the centre of the target cell closest to the
    state, the short way round for a coordinate that closes on itself."""
    X = sets.partition
    lo, hi = X.cell_boxes(np.flatnonzero(sets.target_cells))
    centers = (lo + hi) / 2
    if not centers.size:
        raise ValueError("no cell lies in the target")
    around, turn = list(sets.periods), X.hi - X.lo

    def reference(x):
        d = centers - sets.wrap(x)
        d[:, around] -= turn[around] * np.round(d[:, around] / turn[around])
        return centers[np.argmin((d**2).sum(axis=1))]

    return reference


@dataclass(frozen=True, eq=False)
class Run:
    """One simulated run: ``states`` (T + 1, n_x), ``inputs`` (T, n_u), the two parts of the cost
    per step, and whether the target was ``reached`` (False: lost, or the step limit was hit). A
    run that enters a cell that meets the forbidden set is lost."""

    states: np.ndarray
    inputs: np.ndarray
    state_cost: np.ndarray
    input_cost: np.ndarray
    reached: bool

    @property
    def cost(self) -> float:
        """The total cost of the run."""
        return float(self.state_cost.sum() + self.input_cost.sum())


@dataclass(eq=False)
class PredictiveSelector:
    """Picks, at each step, the input of the verified box that starts the cheapest predicted plan
    ([riccardi2026temporal], Alg. 1 and eq. (17)).

    A plan is a list of ``horizon`` positions in :math:`[0, 1]^{n_u}`: at each predicted state the
    input is the point of its box at that position, so all plans respect the boxes along the
    predicted run. The prediction is the system without noise. Plans that leave the grid or enter
    a forbidden cell are only used when there is no other. After a predicted arrival in the target
    any input is allowed, as the goal is decided.

    - ``sets``: a :class:`VerifiedInputSets`; ``step(X, U)``: the system without noise on rows;
    - ``cost(X_next, U, r)``: state and input part of the stage cost on rows; ``reference(x)``: the
      point ``r`` for the whole prediction;
    - ``points``: positions tried per input coordinate and step (odd, so that the middle is one of
      them); ``rounds``: how often the grid of plans is refined around the best plan so far;
      ``max_plans``: a larger grid is refused.

    The plan that takes the middle of every box is always among those tried, so no choice is
    predicted to cost more than that plan. ``horizon=0`` applies the centres :math:`u_p`: the usual
    controller with one input per cell."""

    sets: VerifiedInputSets
    step: Callable
    cost: Callable
    reference: Callable
    horizon: int = 3
    points: int = 5
    rounds: int = 4
    max_plans: int = 200_000
    _grid: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.points < 3 or self.points % 2 == 0:
            raise ValueError("points must be odd and at least 3")
        if self.horizon < 0 or self.rounds < 1:
            raise ValueError("horizon must be >= 0 and rounds >= 1")
        d = self.horizon * self.sets.inputs.ndim
        if float(self.points) ** d > self.max_plans:
            raise ValueError(f"{self.points}^{d} plans; use fewer points or a shorter horizon")
        axis = np.linspace(-1.0, 1.0, self.points)
        mesh = np.meshgrid(*[axis] * d, indexing="ij") if d else []
        self._grid = np.column_stack([m.ravel() for m in mesh]) if d else np.zeros((1, 0))

    def predict(self, x, plans) -> tuple:
        """``(cost, first inputs)`` of ``plans`` (M, horizon, n_u) from the state ``x``; the cost is
        infinite for a plan that is predicted to fail."""
        s, U = self.sets, self.sets.inputs
        plans = np.asarray(plans, float)
        X = np.repeat(np.atleast_2d(np.asarray(x, float)), plans.shape[0], axis=0)
        r, total, first = self.reference(x), np.zeros(plans.shape[0]), None
        arrived = np.zeros(plans.shape[0], bool)
        for j in range(plans.shape[1]):
            q = s.cell_of(X)
            p = s.policy[q]
            arrived |= s.target_cells[q]
            total[(p < 0) & ~arrived] = np.inf
            lo, hi = (v.copy() for v in U.cell_boxes(np.maximum(p, 0)))
            lo[arrived], hi[arrived] = U.space.lo, U.space.hi
            u = np.clip(lo + plans[:, j] * (hi - lo), lo, hi)
            first = u if first is None else first
            X = np.asarray(self.step(X, u), float)
            total += sum(self.cost(s.wrap(X), u, r))
        q = s.cell_of(X)
        total[(s.policy[q] < 0) & ~arrived & ~s.target_cells[q]] = np.inf
        return total, first

    def choose(self, x) -> np.ndarray | None:
        """The input at the state ``x``: always in the verified box; None where the goal is
        decided."""
        box = self.sets.input_set(x)
        if box is None:
            return None
        p = int(self.sets.policy[self.sets.cell_of(x)[0]])
        center = np.clip(self.sets.inputs.centers[p], box.lo, box.hi)
        if self.horizon == 0 or np.all(box.lo == box.hi):
            return center
        n_u = box.lo.size
        best, half = np.full(self._grid.shape[1], 0.5), 0.5
        best_cost, u = self.predict(x, best.reshape(1, self.horizon, n_u))
        best_cost, u = best_cost[0], u[0]
        for _ in range(self.rounds):
            plans = np.clip(best + half * self._grid, 0.0, 1.0)
            cost, first = self.predict(x, plans.reshape(-1, self.horizon, n_u))
            k = int(np.argmin(cost))
            if cost[k] < best_cost:
                best_cost, best, u = cost[k], plans[k], first[k]
            half *= min(2.0 / (self.points - 1), 0.5)
        if not np.isfinite(best_cost):
            return center  # every plan is predicted to fail; the bound holds all the same
        return np.clip(u, box.lo, box.hi)

    def run(self, x0, noise, target=None) -> Run:
        """One run from ``x0`` with the given ``noise`` (rows added to the noise-free next state,
        one per step at most) until a cell of the target is reached, the run is lost, or the noise
        is used up. ``target``: a set that also ends the run as soon as the state lies in it, for a
        target that cuts through cells; give it inside the grid."""
        xs, us, parts = [self.sets.wrap(np.asarray(x0, float).ravel())], [], []

        def arrived(x):
            q = self.sets.cell_of(x)[0]
            open_cell = self.sets.policy[q] >= 0
            return bool(self.sets.target_cells[q]) or bool(
                open_cell and target is not None and target.contains(x)
            )

        reached = arrived(xs[0])
        for w in () if reached else np.atleast_2d(noise):
            x = xs[-1]
            r, u = self.reference(x), self.choose(x)
            if u is None:
                break
            x = self.sets.wrap(np.asarray(self.step(x[None], u[None]), float)[0] + w)
            parts.append([float(c[0]) for c in self.cost(x[None], u[None], r)])
            xs.append(x)
            us.append(u)
            reached = arrived(x)
            if reached:
                break
        parts = np.array(parts).reshape(-1, 2)
        n_u = self.sets.inputs.ndim
        return Run(np.array(xs), np.array(us).reshape(-1, n_u), parts[:, 0], parts[:, 1], reached)
