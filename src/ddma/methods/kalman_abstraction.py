"""Controllers that act on the estimate of a Kalman filter, with a proven probability of success
(Badings, Poonawala, Stoelinga and Jansen 2023, `badings2023correct`; R-0235, R-0281, R-0283).

A linear system with Gaussian noise is seen only through a noisy linear sensor. The controller runs
a Kalman filter (:class:`~ddma.core.GaussianFilter`). Its estimate :math:`\\mu_k` is known, and it
is itself the state of a random linear system. So the grid is put on the estimate instead of on
all probabilities of the state, and nothing has to be searched over plans with a memory.

The estimate is not the state. Two ways to account for the difference:

``account="margins"`` (the source, Def. 11 and Thm. 2; R-0235)
    Choose a distance :math:`\\varepsilon_k` such that the state is within it of the estimate with
    probability at least :math:`\\beta`. Shrink the target and grow the sets to avoid by it, find
    the best probability for the estimate, and subtract :math:`(1 - \\beta)(N + 1)`.
``account="risk"`` (new, reviewed: R-0281)
    No distance and no :math:`\\beta`. The risk is counted directly from the law of the state given
    the readings. Mostly the larger number; it can be the smaller one when a danger lasts many steps
    or when ``pieces`` is small.

**Without a time limit** (``horizon=None``; new: R-0283). Only with ``account="risk"`` and a target.
The first steps have a table each; all later ones share one, because the filter settles. Every run
ends: it reports the target or is given up.

Both prove **reached and known** (:data:`ddma.core.REACHED_AND_KNOWN`): the controller names the
moment at which the system is in the target. That includes "reached".

The inputs are points to which the expected estimate is steered (as in
:mod:`ddma.methods.target_point_abstraction`), for a box of inputs that can move the state in every
direction, or a finite set of inputs such as heater on and off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.controller.gaussian_filter import GaussianFilter, LateSteps
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import _steps, interval_abstraction
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, UnionSet
from ..core.guarantee.guarantees import Citation, Guarantee, ValueBounds
from ..core.system.gaussian_boxes import GridLanding, _parts, set_probability_bounds
from ..core.system.noise import Normal1D
from .target_point_abstraction import _enabled_targets

__all__ = ["KalmanBounds", "KalmanController", "error_margin", "kalman_bounds"]

BADINGS = "badings2023correct"
#: entries of the table of a controller that are not inputs
STOP, NONE = -1, -2
#: without a time limit: a small cost per step (R-0283), and when the search for a better table
#: stops (gain per sweep, number of sweeps)
STEP_COST, SMALL_GAIN, SWEEPS = 1e-10, 1e-8, 20_000


def error_margin(cov, beta: float) -> float:
    """The smallest :math:`\\varepsilon` for which the product of the probabilities
    :math:`\\Pr(|e_i| \\le \\varepsilon)`, :math:`e \\sim N(0, \\text{cov})`, is at least ``beta``.
    Then :math:`\\Pr(|e_i| \\le \\varepsilon \\text{ for all } i) \\ge \\beta`, because for a
    centred Gaussian the joint probability is at least the product (`sidak1967rectangular`, Cor.
    1). Rounded up.

    Example: one coordinate with variance 1 and :math:`\\beta = 0.95` gives 1.96; two independent
    ones give 2.24."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between 0 and 1")
    std = np.sqrt(np.atleast_1d(np.diag(np.atleast_2d(np.asarray(cov, float)))))
    std = std[std > 0]
    if not std.size:
        return 0.0
    laws = [Normal1D(0.0, s) for s in std]

    def enough(e):
        p = 1.0
        for law in laws:
            mass, err = law.mass(np.array(-e), np.array(e))
            p *= float(mass - err)
        return p >= beta

    lo, hi = 0.0, float(std.max())
    while not enough(hi):
        hi *= 2.0
        if hi > 60 * std.max():
            raise ValueError("beta is too close to 1 for double precision")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if enough(mid) else (mid, hi)
    return hi


def _moved(S, amount: float) -> list[Box]:
    """The boxes of ``S`` with every side moved outwards by ``amount``; boxes that vanish are left
    out."""
    out = [(p.lo - amount, p.hi + amount) for p in _parts(S)]
    return [Box(a, b) for a, b in out if np.all(a <= b)]


def _in_any(boxes, mu) -> np.ndarray:
    hit = np.zeros(len(mu), bool)
    for p in boxes:
        hit |= np.all((mu >= p.lo) & (mu <= p.hi), axis=1)
    return hit


@dataclass(frozen=True, eq=False)
class KalmanController:
    """A Kalman filter and one table of inputs per step. Without a time limit (``endless``) the last
    table is used for ever.

    ``cells`` are the cells of the table: with ``account="risk"`` the parts of the cells of the
    grid. ``table[k][q]`` is the number of the point to steer to, or of the input, for an estimate
    in cell ``q`` at step ``k``; -1: stop and report that the target is reached; -2: nothing is
    promised from here (also when the estimate has left the grid)."""

    filter: GaussianFilter
    cells: RectangularPartition
    points: np.ndarray
    steered: bool
    table: tuple
    sets: tuple | None
    guarantee: Guarantee

    @property
    def endless(self) -> bool:
        """Whether there is no time limit."""
        return self.guarantee.claim.horizon is None

    @property
    def seen(self):
        """What the controller sees (:class:`ddma.core.Observation`)."""
        return self.filter.seen

    def start(self) -> np.ndarray:
        """The first estimate."""
        return self.filter.start.mean.copy()

    def decide(self, k: int, mean) -> np.ndarray:
        """The entry of the table per row of ``mean`` (class docstring)."""
        mean = np.atleast_2d(np.asarray(mean, float))
        out = np.full(len(mean), NONE)
        inside = self.cells.contains(mean)
        if self.endless:
            k = min(k, len(self.table) - 1)
        if inside.any() and k < len(self.table):
            out[inside] = self.table[k][self.cells.index_of(mean[inside])]
        if self.sets is not None:  # margins: first the moved sets, then the cell
            goal, bad = self.sets[k]
            out[_in_any(goal, mean)] = STOP
            out[_in_any(bad, mean)] = NONE
        return out

    def inputs(self, mean, entry) -> np.ndarray:
        """The inputs for rows of estimates and entries that are at least 0."""
        d = self.points[np.asarray(entry)]
        if not self.steered:
            return d
        F = self.filter
        u = (d - F.drift - np.atleast_2d(mean) @ F.nominal.A.T) @ np.linalg.pinv(F.nominal.B).T
        U = F.nominal.input_space
        return np.clip(u, U.lo, U.hi)  # inside up to rounding

    def update(self, k: int, mean, u, y) -> np.ndarray:
        """The estimate at step ``k`` after the input ``u`` and the reading ``y``."""
        return self.filter.update(k, mean, u, y)

    def simulate(self, runs: int, rng, x0=None, steps: int | None = None):
        """``runs`` simulated runs: ``(states, estimates, ended)`` with shapes (runs, N + 1, n),
        (runs, N + 1, n) and (runs,). ``N`` is the time limit; without one give ``steps``. The first
        state is drawn from the start of the filter unless given: one state for all runs, or one per
        run. ``ended``: the step at which the controller stopped and reported the target, or -1.
        States after a run has ended or was given up are
        NaN."""
        F, N = self.filter, self.guarantee.claim.horizon
        if self.endless:
            if steps is None:
                raise ValueError("without a time limit give the number of steps to simulate")
            N = _steps(steps)
        elif steps is not None:
            raise ValueError("steps is for controllers without a time limit")
        X = F.start.sample(rng, runs) if x0 is None else np.array(x0, float)
        if X.shape not in ((F.n_x,), (1, F.n_x), (runs, F.n_x)):
            raise ValueError(f"x0 must be one state or {runs} rows with {F.n_x} coordinates")
        X = np.broadcast_to(X, (runs, F.n_x)).copy()
        M = np.tile(self.start(), (runs, 1))
        states, means, ended = [X], [M], np.full(runs, -1)
        on = np.arange(runs)
        for k in range(N + 1):
            entry = self.decide(k, M[on])
            ended[on[entry == STOP]] = k
            keep = entry >= 0
            on, entry = on[keep], entry[keep]
            if k == N:
                break
            before, mean = X, M
            X, M = np.full_like(X, np.nan), np.full_like(M, np.nan)
            if on.size:
                U = self.inputs(mean[on], entry)
                X[on] = F.system.sample_step(rng, before[on], U)
                M[on] = F.update(k + 1, mean[on], U, F.read(X[on], rng))
            states.append(X)
            means.append(M)
        return np.stack(states, axis=1), np.stack(means, axis=1), ended


@dataclass(frozen=True, eq=False)
class KalmanBounds:
    """What the controller guarantees on the real system.

    - ``lower``: per cell of ``controller.cells``, success has at least this probability if the
      first *estimate* is in the cell (the first state is then random with the covariance of the
      start);
    - ``proven``: this number for the start of the filter;
    - ``loss``: what was subtracted for the distance between estimate and state
      (``account="margins"``), else 0;
    - ``controller``, ``guarantee``, ``horizon``."""

    lower: np.ndarray
    proven: float
    loss: float
    controller: KalmanController
    guarantee: Guarantee
    horizon: int | None

    def at(self, mean) -> np.ndarray:
        """``lower`` for first estimates in the rows of ``mean``; 0 outside the grid."""
        mean = np.atleast_2d(np.asarray(mean, float))
        X, out = self.controller.cells, np.zeros(len(mean))
        inside = X.contains(mean)
        if inside.any():
            out[inside] = self.lower[X.index_of(mean[inside])]
        return out


class _Steering:
    """Inputs that steer the expected estimate to a point: the law of the next estimate is then the
    same from the whole cell."""

    def __init__(self, filter, X, targets):
        nominal, U = filter.nominal, filter.nominal.input_space
        if not isinstance(U, Box):
            raise TypeError("the input set must be a Box; for a finite set of inputs give `inputs`")
        if np.linalg.matrix_rank(nominal.B) < X.ndim:
            raise ValueError(
                "the input cannot move the state in every direction (B lacks full row rank): "
                "group several steps with group_steps first"
            )
        if targets is None:
            axes = [0.5 * (e[1:] + e[:-1]) for e in X.edges]
        else:
            axes = [np.unique(np.asarray(t, float)) for t in targets]
            if len(axes) != X.ndim or not all(a.size and np.all(np.isfinite(a)) for a in axes):
                raise ValueError("targets must hold one non-empty list of numbers per coordinate")
        self.filter, self.X, self.axes = filter, X, axes
        self.points = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")], axis=1)
        inverse = np.linalg.pinv(nominal.B)
        self.first, self.row = _enabled_targets(
            X, self.points, nominal.A, inverse @ nominal.A, filter.drift, inverse, U, 2_000_000
        )

    def best(self, k: int, value, landing) -> tuple:
        """The best mean of ``value`` (one number per box of the grid ``landing``) at step ``k`` and
        the point that gives it, per cell."""
        return self._best(
            GridLanding(self.filter.step(k).factor, landing.edges, self.axes).mean(value)
        )

    def late(self, late: LateSteps, landing):
        """As :meth:`best`, for all late steps at once: a function of ``value``."""
        edges, near = landing.edges, late.jump_near
        if np.any(near > 0):  # strips along the edges, where the box is in doubt
            edges = []
            for e, r in zip(landing.edges, near):
                if r > 0 and 2.1 * r >= np.diff(e).min():
                    raise ValueError("the cells are too small for the late steps of this filter")
                edges.append(np.sort(np.concatenate([e - r, e + r])) if r > 0 else e)
        chances = GridLanding(late.factor, edges, self.axes)

        def best(value):
            v = np.asarray(value, float).reshape(landing.shape)
            for i, r in enumerate(near):
                if r > 0:  # strip, inside, strip, ..., strip; 0 outside the grid
                    v = np.moveaxis(v, i, 0)
                    zero = np.zeros((1, *v.shape[1:]))
                    out = np.empty((2 * len(v) + 1, *v.shape[1:]))
                    out[1::2] = v
                    out[::2] = np.minimum(np.concatenate([zero, v]), np.concatenate([v, zero]))
                    v = np.moveaxis(out, 0, i)
            return self._best(chances.mean(v))

        return best

    def _best(self, mean) -> tuple:
        mean = np.minimum(mean.ravel(), 1.0)
        size = np.diff(self.first)
        out, choice = np.zeros(size.size), np.full(size.size, NONE)
        some = np.flatnonzero(size)
        if some.size:
            all_means = mean[self.row]
            top = np.maximum.reduceat(all_means, self.first[some])
            hit = np.flatnonzero(all_means == np.repeat(top, size[some]))
            out[some] = top
            choice[some] = self.row[hit[np.searchsorted(hit, self.first[some])]]
        return out, choice


class _Choosing:
    """A finite set of inputs: the next estimate depends on where in the cell it is, so there are
    only ranges of probabilities."""

    def __init__(self, filter, X, points):
        self.filter, self.X = filter, X
        self.inputs = FinitePointPartition(np.atleast_2d(np.asarray(points, float)))
        self.points = self.inputs.points

    def best(self, k: int, value, landing) -> tuple:
        return self.late(k, landing)(value)

    def late(self, k, landing):
        """As :meth:`best`, for one step or for all late steps at once: a function of ``value``."""
        # ``landing`` is the grid of the cells itself: `pieces` is for steering
        model = interval_abstraction(self.filter.mean_system(k), self.X, self.inputs)
        moves = model.abstract.stochastic_model()

        def best(value):
            # nothing is promised once the estimate is outside the grid
            r = moves.best_input(np.append(np.ravel(value), 0.0), np.arange(self.X.n_cells))
            return np.clip(r.mean, 0.0, 1.0), np.asarray(r.inputs)

        return best


def _used(*sets) -> np.ndarray:
    """The coordinates in which some box is finite."""
    boxes = [p for S in sets if S is not None for p in _parts(S)]
    return np.flatnonzero(np.any([np.isfinite(p.lo) | np.isfinite(p.hi) for p in boxes], axis=0))


def _split(X, pieces: int, axes) -> tuple:
    """``X`` with every side of a cell cut into ``pieces`` parts in the coordinates ``axes``, and
    per coordinate the cell of each part."""
    edges, parent = [], []
    for i, e in enumerate(X.edges):
        m = pieces if i in axes else 1
        cut = [e[:-1] + (j / m) * np.diff(e) for j in range(m)]
        edges.append(np.append(np.stack(cut, axis=1).ravel(), e[-1]))
        parent.append(np.repeat(np.arange(e.size - 1), m))
    return RectangularPartition(edges), np.ix_(*parent)


def _clear(target, avoid, safe) -> bool:
    """Whether a state in ``target`` is certainly outside ``avoid`` and inside ``safe``."""
    goal = _parts(target)
    outside = avoid is None or all(
        np.any((p.hi < q.lo) | (q.hi < p.lo)) for p in goal for q in _parts(avoid)
    )
    return outside and (
        safe is None
        or all(any(np.all((p.lo >= q.lo) & (p.hi <= q.hi)) for q in _parts(safe)) for p in goal)
    )


def _shifted(S, near, sign: int):
    """The boxes of ``S`` made larger (``sign`` 1) or smaller (-1) by ``near``; None if nothing is
    left."""
    boxes = [(p.lo - sign * near, p.hi + sign * near) for p in _parts(S)]
    boxes = [Box(a, b) for a, b in boxes if np.all(a <= b)]
    if not boxes:
        return None
    return boxes[0] if len(boxes) == 1 else UnionSet(boxes)


def _by_risk(filter, X, N, moves, safe, target, avoid, pieces):
    """The recursion of R-0281. The best way to go on is found per cell,
    risk and gain are taken per part of a cell. Without a time limit (``N`` None) all late steps
    share one table, found first (R-0283); the steps before follow as usual."""
    used = _used(safe, target, avoid)
    fine, parent = _split(X, pieces, used) if pieces > 1 else (X, None)
    # the sets concern the coordinates ``used`` only: one number per combination of these
    seen = RectangularPartition(
        [e if i in used else [e[0], e[-1]] for i, e in enumerate(fine.edges)]
    )
    lo, hi = seen.cell_boxes(np.arange(seen.n_cells))

    def bounds(k, S):
        """Lowest and highest probability of ``S`` per part of a cell, at a step or at all late
        steps."""
        if isinstance(k, LateSteps):
            within, around = (_shifted(S, k.near, sign) for sign in (-1, 1))
            least = 0.0 if within is None else bounds_at(k.cov, within)[0] - k.miss
            return [np.maximum(least, 0.0), np.minimum(bounds_at(k.cov, around)[1] + k.miss, 1.0)]
        return bounds_at(filter.step(k).cov, S)

    def bounds_at(cov, S):
        values = set_probability_bounds(cov, S, lo, hi)
        return [np.broadcast_to(v.reshape(seen.shape), fine.shape).ravel() for v in values]

    def risk(k):
        out = np.zeros(fine.n_cells)
        if avoid is not None:
            out = out + bounds(k, avoid)[1]
        if safe is not None:
            out = out + 1.0 - bounds(k, safe)[0]
        return out

    def spread(v):
        return v if parent is None else v.reshape(X.shape)[parent].ravel()

    def stop(k, risky):
        """What stopping now collects."""
        if target is None:
            return (1.0 if k == N else 0.0) - risky
        return bounds(k, target)[0] - (0.0 if clear else risky)

    clear = target is not None and _clear(target, avoid, safe)
    if N is None:
        late = filter.late_steps()
        V, last = _late_table(
            stop(late, risk(late)),
            risk(late) + late.jump_miss + STEP_COST,
            lambda best: tuple(map(spread, best)),
            moves.late(late, fine),
        )
        N = late.first
        table = [None] * N + [last]
        steps = range(N - 1, -1, -1)
    else:
        table, V, steps = [None] * (N + 1), None, range(N, -1, -1)
    for k in steps:
        risky = risk(k)
        gain, entry = stop(k, risky), np.full(fine.n_cells, STOP)
        if k < N:
            go, choice = map(spread, moves.best(k + 1, V, fine))
            better = (go - risky > gain) & (choice >= 0)
            gain, entry = np.where(better, go - risky, gain), np.where(better, choice, STOP)
        V = np.maximum(gain, 0.0)
        entry[V <= 0.0] = NONE
        table[k] = entry.astype(np.int32)
    return V, table, fine


def _late_table(stop, cost, spread, best) -> tuple:
    """One table for all late steps and what it guarantees (R-0283, item 2). ``stop``: what stopping
    collects; ``cost``: what going on costs; ``best``: the best way to go on for given values. The
    search may end after any sweep."""
    V = np.maximum(stop, 0.0)
    for sweep in range(SWEEPS):
        go, choice = spread(best(V))
        go = np.where(choice >= 0, go - cost, -np.inf)
        new = np.maximum(V, go)
        if (new - V).max() <= SMALL_GAIN or sweep == SWEEPS - 1:
            break
        V = new
    entry = np.where(stop >= V, STOP, choice)
    entry[V <= 0.0] = NONE
    # the claim rests on this comparison alone; it leaves half the cost of a step for rounding
    if np.any((entry != STOP) & (V > 0.0) & (go < V - 0.5 * STEP_COST)):  # pragma: no cover
        raise RuntimeError("the table for late steps failed its check")
    return V, entry.astype(np.int32)


def _by_margins(filter, X, N, moves, beta, target, avoid):
    """The value iteration of the source, with exact probabilities: the cells are cut at the sides
    of the moved sets, so that these are met exactly."""
    used = _used(target, avoid)
    sets, table = [], [None] * (N + 1)
    size = max(np.abs(X.lo).max(), np.abs(X.hi).max())
    for k in range(N + 1):
        cov = filter.step(k).cov[np.ix_(used, used)]
        e = error_margin(cov, beta) + 1e-12 * (1.0 + size)
        sets.append((_moved(target, -e), [] if avoid is None else _moved(avoid, e)))
    V = np.zeros(X.n_cells)
    table[N] = np.full(X.n_cells, NONE)
    for k in range(N - 1, -1, -1):
        goal, bad = sets[k + 1]
        edges = []
        for i, e in enumerate(X.edges):
            cuts = np.array([v for p in goal + bad for v in (p.lo[i], p.hi[i])])
            edges.append(np.unique(np.append(e, cuts[(cuts > e[0]) & (cuts < e[-1])])))
        middle = [0.5 * (e[1:] + e[:-1]) for e in edges]
        value = V.reshape(X.shape)[np.ix_(*(X.search(i, m) - 1 for i, m in enumerate(middle)))]
        for boxes, v in ((goal, 1.0), (bad, 0.0)):
            for p in boxes:
                at = [np.flatnonzero((m > a) & (m < b)) for m, a, b in zip(middle, p.lo, p.hi)]
                value[np.ix_(*at)] = v
        V, table[k] = moves.best(k + 1, value, RectangularPartition(edges))
        table[k] = np.where(V > 0.0, table[k], NONE)
    # a first estimate in a cell inside the shrunk target has already succeeded
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    goal, bad = sets[0]
    first = V.copy()
    for p in goal:
        first[np.all((lo >= p.lo) & (hi <= p.hi), axis=1)] = 1.0
    for p in bad:
        first[np.all((lo <= p.hi) & (hi >= p.lo), axis=1)] = 0.0
    return first, table, tuple(sets)


def kalman_bounds(
    filter: GaussianFilter,
    cells: RectangularPartition,
    horizon: int | None,
    *,
    safe=None,
    target=None,
    avoid=None,
    inputs=None,
    targets=None,
    account: str = "risk",
    beta: float = 0.999,
    pieces: int | None = None,
    specification: str = "",
) -> KalmanBounds:
    """A controller that acts on the estimate of ``filter``, and the probability with which the
    system succeeds.

    With ``safe`` alone the goal is :math:`x_0, \\dots, x_N \\in S`. With ``target`` it is to stop
    at some step :math:`k \\le N` with :math:`x_k` in the target and :math:`x_0, \\dots, x_k`
    outside ``avoid`` and, if given, inside ``safe``. Each set is a :class:`~ddma.core.Box` (a side
    may be infinite) or a :class:`~ddma.core.UnionSet` of boxes. The sets are about the *state*, the
    ``cells`` are cells of the *estimate*.

    ``horizon=None``: a target without a time limit. The success then still needs every state up to
    the reported one outside ``avoid``, and the number is a lower bound of the probability to report
    the target at *some* step. ``safe`` alone is refused: every step has some risk, and the sum
    of the risks has no end.

    - ``inputs``: a finite list of inputs (rows). By default the input set of the system is a box
      and the inputs steer the expected estimate to one of the ``targets``, where that is possible
      from the whole cell;
    - ``targets``: one list of numbers per coordinate, all combinations of them are the points;
      default: the centres of the cells;
    - ``account``: ``"risk"`` or ``"margins"`` (module docstring). ``"margins"`` is the method of
      the source, for a goal with a target and without ``safe``, with target points;
    - ``beta``: for ``"margins"``;
    - ``pieces``: for ``"risk"``: the risk and the gain are taken as their worst values over a cell.
      Cutting every side of a cell into this many parts for this purpose alone makes them sharper
      and costs little, since the inputs are still chosen per cell. Default 4; with ``inputs``
      always 1.

    **What it needs.** The steering needs an input matrix of full row rank
    (:func:`~ddma.methods.target_point_abstraction.group_steps` puts steps together; the sets are
    then only checked at the ends of the groups), and at most two coordinates of the jump of the
    estimate that depend on each other. A finite list of inputs needs independent jumps.

    **How sharp.** ``"risk"`` can prove less when a run that is in danger once is in danger for
    many steps.

    The numbers are computed in double precision without outward rounding."""
    if not isinstance(filter, GaussianFilter):
        raise TypeError("needs a GaussianFilter")
    if not isinstance(cells, RectangularPartition) or cells.ndim != filter.n_x:
        raise ValueError(f"cells must be a RectangularPartition with {filter.n_x} coordinates")
    if target is None and (safe is None or avoid is not None):
        raise ValueError("give safe, or target with or without avoid and safe")
    if account not in ("risk", "margins"):
        raise ValueError("account must be 'risk' or 'margins'")
    for S in (safe, target, avoid):
        if S is not None and any(p.dim != filter.n_x for p in _parts(S)):
            raise ValueError(f"the sets must have {filter.n_x} coordinates")
    N = None if horizon is None else _steps(horizon)
    if N is None and target is None:
        raise NotImplementedError(
            "staying safe without a time limit: each step has some risk and the risks add up "
            "without end, so nothing can be proven this way; give a time limit"
        )
    if N is None and account == "margins":
        raise NotImplementedError(
            "account='margins' subtracts (1 - beta) once per step, which has no end without a time "
            "limit; use account='risk'"
        )
    if inputs is None:
        moves = _Steering(filter, cells, targets)
    elif targets is not None:
        raise ValueError("give inputs or targets, not both")
    else:
        moves = _Choosing(filter, cells, inputs)
    if pieces is None:
        pieces = 4 if inputs is None else 1
    if pieces != int(pieces) or pieces < 1 or (pieces > 1 and inputs is not None):
        raise ValueError("pieces must be a positive whole number, and 1 for a finite set of inputs")
    loss, sets = 0.0, None
    sources = [Citation(BADINGS, "Def. 7, Lemma 1 (the estimate)")]
    if account == "margins":
        if target is None or safe is not None or inputs is not None:
            raise NotImplementedError(
                "account='margins' is for a target, perhaps with avoid, and target points"
            )
        V, table, sets = _by_margins(filter, cells, N, moves, beta, target, avoid)
        loss = (1.0 - beta) * (N + 1)
        V = np.maximum(V - loss, 0.0)
        sources += [
            Citation(BADINGS, "Def. 11, Thm. 2"),
            Citation("sidak1967rectangular", "Cor. 1"),
        ]
        results = ("R-0235",)
        note = f"distance between estimate and state with beta = {beta}"
    else:
        V, table, cells = _by_risk(filter, cells, N, moves, safe, target, avoid, int(pieces))
        results = ("R-0235", "R-0281") + (() if inputs is None else ("R-0096", "R-0090"))
        note = "risk counted without a fixed distance (R-0281)"
        if N is None:
            results += ("R-0283",)
            note += "; one table for all late steps (R-0283)"
    goal = "safety" if target is None else "reach-avoid-known"
    conditions = (
        "lower bound for this controller; the first state has the law of the start of the filter, "
        "and the noise of system and sensor is independent over time"
    )
    guarantee = Guarantee(
        ValueBounds(specification or goal, N, conditions),
        sources=tuple(sources),
        results=results,
        note=note + "; not rounded outward",
    )
    controller = KalmanController(
        filter, cells, moves.points, inputs is None, tuple(table), sets, guarantee
    )
    start = filter.start.mean[None]
    proven = float(V[cells.index_of(start)[0]]) if cells.contains(start)[0] else 0.0
    return KalmanBounds(V, proven, loss, controller, guarantee, N)
