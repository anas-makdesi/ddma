"""Plans for real systems that are seen only through noisy readings, with a proven probability.

:func:`~ddma.core.sensed_abstraction` gives a finite model of a system and its sensor.
:func:`plan_bounds` finds a plan with a finite memory on it (:mod:`ddma.synthesis.noisy_readings`)
and says what the plan achieves on the *real* system (theory register R-0233): for each cell a
probability of success that holds from every state of the cell, and their average over the
probability of the start.

The statement joins two known steps: a finite model with bounds per next cell proves things about
the real system (R-0096, item 2; `badings2025probabilistic`), and a plan is checked on the pairs of
state and line (R-0234; `galesloot2025pessimistic`, Def. 4). Goals without a time limit
(``horizon=None``) carry over too (R-0282). `cleaveland2025conservative`, Thm. 1,
join bounds for a detector with a model of the system for a *given* controller without memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.capability import has
from ..core.controller.readings import Plan
from ..core.controller.refinement import _pick_point
from ..core.controller.sensors import SensedAbstraction
from ..core.finite_model.random_abstraction import _cell_targets, _masks, probability_bounds
from ..core.goal.labels import box_tests
from ..core.guarantee.guarantees import Citation, Guarantee, ValueBounds
from ..core.system.noise import BoxProbability
from .noisy_readings import PlanResult, _steps, reach_avoid_plan, safety_plan

__all__ = ["PlanBounds", "PlanController", "plan_bounds", "start_probability"]


@dataclass(frozen=True, eq=False)
class PlanController:
    """A plan as a controller of the real system: it reads :math:`y`, looks up the box of
    :math:`y` and goes to the next line of its table. It needs neither the state nor a probability
    of the state.

    The memory (the line) is passed in and out, so one object serves any number of runs:
    :meth:`start`, :meth:`choose`, :meth:`update`."""

    plan: Plan
    sensed: SensedAbstraction
    guarantee: Guarantee

    @property
    def seen(self):
        """What the controller sees (:class:`ddma.core.Observation`)."""
        return self.sensed.seen

    def start(self, y=None) -> int:
        """The first line; ``y``: the reading before the first input, if the plan uses one."""
        return self.plan.first_line(None if y is None else self.sensed.reading(y))

    def choose(self, line: int, pick: str = "center", rng=None):
        """The input in this line, or None when the plan has ended. Any point of the input cell
        keeps the guarantee; ``pick`` as in :meth:`ddma.core.RefinedPolicy.choose`."""
        p = int(self.plan.inputs[line])
        if p < 0:
            return None
        answer = self.sensed.abstraction.relation.interface.concrete_inputs(None, None, p)
        return np.atleast_1d(_pick_point(answer, pick, rng))

    def update(self, line: int, y) -> int:
        """The next line after the reading ``y``."""
        return self.plan.next_line(line, self.sensed.reading(y))

    def simulate(self, x0, rng, steps: int | None = None, disturbance=None, offset=None):
        """Simulated runs ``(states, lines)`` from every row of ``x0``: arrays (runs, steps + 1,
        n_x) and (runs, steps + 1). ``steps``: default the horizon of the guarantee; needed when
        that has no time limit. After a plan
        has ended its state is NaN and its line stays. ``disturbance(t, X, U)`` and
        ``offset(t, X)`` give the choices of the adversaries on rows (default: none, and the
        default of the sensor: the centre of the offset box, or a uniform draw for a
        :class:`~ddma.core.BoxMeasurement`)."""
        S, plan = self.sensed, self.plan
        N = self.guarantee.claim.horizon if steps is None else int(steps)
        if N is None:
            raise ValueError("give steps: the goal has no time limit")
        X = np.atleast_2d(np.asarray(x0, float)).copy()

        def read(t, X, U):
            e = None if offset is None else offset(t, X)
            return S.reading(S.sensor.read(X, rng, u=U, error=e))

        if S.model.first is None:
            line = np.full(len(X), plan.start)
        else:
            line = plan.start[read(0, X, None)]
        table = [self.choose(s) for s in range(plan.n_lines)]
        m = next((u.size for u in table if u is not None), 1)
        table = np.array([np.zeros(m) if u is None else u for u in table])
        states, lines = [X.copy()], [line.copy()]
        for t in range(1, N + 1):
            on = np.flatnonzero(plan.inputs[line] >= 0)
            X, line = np.full_like(X, np.nan), line.copy()
            if on.size:
                before, U = states[-1][on], table[line[on]]
                w = None if disturbance is None else disturbance(t - 1, before, U)
                X[on] = S.system.sample_step(rng, before, U, w)
                line[on] = plan.following[line[on], read(t, X[on], U)]
            states.append(X)
            lines.append(line)
        return np.stack(states, axis=1), np.stack(lines, axis=1)


@dataclass(frozen=True, eq=False)
class PlanBounds:
    """What a plan achieves on the real system within ``horizon`` steps (None: without a time
    limit), per cell; the last entry is the outside of the grid.

    - ``lower``: started at any state of the cell, ``controller`` succeeds with at least this
      probability;
    - ``upper``: the same controller never succeeds with a larger probability;
    - ``ceiling``: no controller of the class named in ``guarantee.claim.conditions`` succeeds with
      a larger one, not even one that sees the exact state;
    - ``start``: the probability of starting in each cell, or None;
    - ``places``: the cells that count for :attr:`worst`;
    - ``best``: whether no other plan without drawing at random has a better guarantee *on this
      finite model* (:class:`~ddma.synthesis.noisy_readings.PlanResult`). A finer grid may still
      give more."""

    lower: np.ndarray
    upper: np.ndarray
    ceiling: np.ndarray
    start: np.ndarray | None
    places: np.ndarray
    controller: PlanController
    guarantee: Guarantee
    horizon: int | None
    best: bool

    @property
    def average(self) -> float | None:
        """The guarantee averaged over the start; None without a starting probability."""
        return None if self.start is None else float(self.start @ self.lower)

    @property
    def average_ceiling(self) -> float | None:
        """``ceiling`` averaged over the start: no controller achieves more on average."""
        return None if self.start is None else float(self.start @ self.ceiling)

    @property
    def worst(self) -> float:
        """The guarantee in the worst of the cells ``places``."""
        return float(self.lower[self.places].min())

    def average_for(self, start) -> float:
        """The guarantee of the same plan for another starting probability
        (:func:`start_probability`)."""
        return float(start_probability(self.controller.sensed, start) @ self.lower)

    def at(self, x):
        """``(lower, upper, ceiling)`` at the state ``x`` (or at each row)."""
        q = self.controller.sensed.cell(x)
        return self.lower[q], self.upper[q], self.ceiling[q]


def start_probability(sensed: SensedAbstraction, start) -> np.ndarray:
    """The probability of starting in each cell and, last, outside the grid. ``start``: a law of the
    first state with :class:`~ddma.core.BoxProbability` (such as
    :class:`~ddma.core.GaussianNoise`), or these numbers themselves."""
    X = sensed.cells
    n = X.n_cells + 1
    if isinstance(start, (np.ndarray, list, tuple)):
        b = np.array(start, float)
        if b.shape != (n,) or not np.all(b >= 0) or abs(b.sum() - 1) > 1e-9:
            raise ValueError(f"start must hold {n} probabilities that sum to 1")
        return b / b.sum()
    if not has(start, BoxProbability):
        raise TypeError("start must be a law with box probabilities, or an array of probabilities")
    # half-open cells: a coordinate without noise on the edge of two cells counts once
    lo, _, inner = _cell_targets(X)
    b = np.ravel(start.box_probability(lo[:-1], inner[:-1]))
    total = b.sum()
    if total > 1.0 + 1e-9:
        raise ValueError("the probabilities of the cells add up to more than 1")
    return np.append(b / total, 0.0) if total > 1.0 else np.append(b, 1.0 - total)


def plan_bounds(
    sensed: SensedAbstraction,
    horizon: int | None,
    *,
    safe=None,
    target=None,
    avoid=None,
    start=None,
    places=None,
    must_know: bool = False,
    choose: str = "average",
    search: str = "auto",
    limit: int = 2000,
    plan: Plan | None = None,
    specification: str = "",
) -> PlanBounds:
    """A plan for the real system of ``sensed`` and what it guarantees within ``horizon`` steps.

    The goal is given as in :func:`~ddma.core.probability_bounds`. With ``safe`` alone it is to stay
    in this set at the steps 0 to N. With ``target`` it is to be in the target at some step :math:`k
    \\le N` and until then outside ``avoid`` and, if given, inside ``safe``. Each is a set of
    states, or a mask over the states of the finite model. A cell that lies only partly in a set
    counts against ``lower`` and in favour of ``upper``. ``horizon=None``: stay in the set for ever,
    or reach the target at any time. With noise that has no hard limit, "for ever" has probability 0
    for most systems, so there only a target makes sense.

    ``start``: the probability of the first state (:func:`start_probability`), needed for
    ``choose="average"``. It chooses the plan and weights the numbers; carrying out the plan does
    not use it. ``places``: the possible starting places for ``choose="worst"`` and
    :attr:`PlanBounds.worst`, a set or a mask: the cells that meet it (default: the cells in which
    the start has a positive probability and success is not ruled out, which can include the outside
    of the grid). Places where no guarantee is possible make ``worst`` 0, but are left out when the
    plan is chosen. ``must_know``, ``choose``,
    ``search``, ``limit`` and ``plan`` (check this plan) are explained in
    :mod:`ddma.synthesis.noisy_readings`.

    The bounds are computed in double precision without outward rounding."""
    if target is None and (safe is None or avoid is not None):
        raise ValueError("give safe, or target with or without avoid and safe")
    if must_know and target is None:
        raise ValueError("must_know is for a goal with a target")
    N, model, abstraction = _steps(horizon), sensed.model, sensed.abstraction
    b = None if start is None else start_probability(sensed, start)
    top = probability_bounds(abstraction, N, safe=safe, target=target, avoid=avoid)
    everywhere = np.ones(model.n_states, bool)
    S_in, S_out = (everywhere, everywhere) if safe is None else _masks(abstraction, safe)
    if target is not None:
        T_in, T_out = _masks(abstraction, target)
        A_in, A_out = (~everywhere, ~everywhere) if avoid is None else _masks(abstraction, avoid)

    def solve(inner: bool, **options) -> PlanResult:
        if target is None:
            return safety_plan(model, S_in if inner else S_out, N, b, **options)
        goal = (T_in, A_out | ~S_in) if inner else (T_out, A_in | ~S_out)
        return reach_avoid_plan(model, *goal, N, b, must_know=must_know, **options)

    if places is None:
        places = (top.upper > 0) & (everywhere if b is None else b > 0)
        if not places.any():
            places = everywhere if b is None else b > 0
    else:
        touched = _masks(abstraction, places)[1].copy()
        if not isinstance(places, np.ndarray):  # the cells are half-open
            lo, _, inner = _cell_targets(sensed.cells)
            touched[:-1] &= box_tests(places, lo[:-1], inner[:-1])[1]
        places = touched
        if not places.any():
            raise ValueError("no state of the model lies in places")
    # where no guarantee is possible every plan is equally bad: such places do not choose the plan
    hopeful = places & (top.lower > 0)
    chosen = hopeful if hopeful.any() else places
    low = solve(True, places=chosen, choose=choose, search=search, limit=limit, plan=plan)
    high = solve(False, places=chosen, plan=low.plan)
    # "reached" and "reached and known" are two goals (R-0303)
    goal = "reach-avoid-known" if must_know else "safety" if target is None else "reach-avoid"
    conditions = (
        "lower and upper: for the plan found; ceiling: "
        + top.guarantee.claim.conditions.removeprefix("upper bound: ")
        + "; the readings are independent given the state just entered and the input"
    )
    guarantee = Guarantee(
        ValueBounds(specification or goal, N, conditions),
        sources=(
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
            Citation("galesloot2025pessimistic", "Def. 4 (a plan and a model put together)"),
        ),
        depends_on=abstraction.guarantees,
        results=("R-0233", "R-0234", "R-0096", "R-0089", "R-0090")
        + (("R-0095", "R-0282") if N is None else ()),
        note="joint statement for a real system seen through readings: R-0233 [elementary]; noise "
        "of system and sensor independent over time; not rounded outward",
    )
    return PlanBounds(
        low.lower,
        high.upper,
        top.upper,
        b,
        places,
        PlanController(low.plan, sensed, guarantee),
        guarantee,
        N,
        low.best,
    )
