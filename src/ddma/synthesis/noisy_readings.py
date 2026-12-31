"""Plans for finite random models that are seen only through noisy readings.

The controller gets a reading :math:`y` after every step, not the state
(:class:`~ddma.core.ReadingModel`). :func:`safety_plan` and :func:`reach_avoid_plan` look for a
controller with a finite memory (:class:`~ddma.core.Plan`) for N steps, or without a time limit
(``horizon=None``), and check it.

**Search and check are separate.** The search may use any approximation. Its plan is then put
together with the model (:class:`~ddma.core.PlanTransitions`) and the solver for models without
readings computes, for each starting state :math:`q`, a probability of success ``lower[q]`` that
the plan has whatever the adversary does (theory register R-0234; the product is that of
`galesloot2025pessimistic`, Def. 4). A probability :math:`b` for the start enters twice only: it can
choose the plan, and it weights these numbers, :math:`\\sum_q b(q)\\,\\mathrm{lower}(q)`. If
:math:`b` is wrong, the numbers per starting state still hold.

**Which plan is chosen** (``choose``):

- ``"average"`` (default): the best average over the starting probability;
- ``"worst"``: the best guarantee in the worst of the possible starting places, for users who do
  not trust their starting probability (the "adversarial belief" of `bovy2025multi`, Def. 3). ddma
  looks for one plan; drawing one of several plans at random before the start can guarantee more
  (`bovy2025multi`, Thm. 5; `brice2026multi` show that it is needed in general).

**Reached, or reached and known** (``must_know``): a target counts as reached when the system *was*
in it, even if the controller cannot tell. "Reached and known"
(:data:`ddma.core.REACHED_AND_KNOWN`, R-0303) is a goal of its own, ``must_know=True``: the
controller has to end the run itself, and succeeds only if the system is in the target at that
moment.

**How plans are found** (``search``):

- ``"all"``: all plans, from the last step backwards, without those that another plan beats in
  every state. This loses nothing, for both choices and also when probabilities are only known to
  lie in sets (R-0234). The stronger pruning by linear programs that is usual for exactly known
  probabilities (`pineau2006anytime`, Sec. 2) is *not* valid for sets here, so it is not used.
- ``"beliefs"``: the plans that are best for the probabilities :math:`b_t` of the state
  that can occur after the possible readings, starting from ``start`` (point-based backups,
  `pineau2006anytime`, Table 1 and Sec. 4). It finds the best average when all probabilities are
  exactly known and no :math:`b_t` had to be dropped, and good plans otherwise.
- ``"auto"``: whichever of the two gives the best plan for certain, if one of them stays within
  ``limit``; otherwise ``"beliefs"``. ``PlanResult.best`` says whether it is certain.

**Without a time limit** (``horizon=None``) a plan may go through its lines again and again, for
example "look until the last two looks agree". Checking such a plan is one linear problem on the
pairs (state, line), solved with a proof by :mod:`ddma.core.goal.unlimited` (R-0095, R-0282).
Whether a plan with a wanted probability exists cannot be decided in general
(`madani2003undecidability`, through `bork2020verification`), so there is no search over all plans
and no promise that the plan is good. ddma improves a table step by step (policy iteration for
tables, `hansen1998solving`, Fig. 2): it computes what every line guarantees, forms for many
probabilities of the state the best new line in front of the present ones, puts it in the place of a
line that it beats in every state, or else adds it, and drops the lines that nothing uses. The first
table repeats one input for ever, or is a plan for some steps whose last lines lead back into the
table. The new lines are formed only for probabilities that can occur, as in ``"beliefs"``. When
probabilities are only known as ranges, the search uses one law inside them. The ranges then decide
between its plan, the plans it started from, each input repeated for ever, and plans for one and
three steps.

**Drawing at random during the run** is not used. With exactly known probabilities it cannot improve
the average. With sets it can (R-0234, item 2), so ``best`` compares only plans without it.

Numbers are computed in double precision without outward rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..core.controller.readings import IntervalReadings, Plan, PlanTransitions, ReadingModel
from ..core.finite_model.finite import _mask
from ..core.finite_model.finite_stochastic import SUM_TOLERANCE, MarkovTransitions
from ..core.goal.unlimited import highest_reach, lowest_reach

__all__ = ["PlanResult", "reach_avoid_plan", "safety_plan"]

#: a plan is dropped when another one is better in every state up to this rounding error
_TIE = 1e-14
#: how often the search for the worst starting place moves the starting probability
_ROUNDS = 12
#: without a time limit: most rounds, probabilities of the state and lines of the search
_LOOP_ROUNDS, _LOOP_BELIEFS, _LOOP_LINES = 60, 300, 150
#: a line counts as better from this gain on; the search stops after three rounds with a gain of the
#: whole plan below the second number
_LOOP_GAIN, _LOOP_SMALL = 1e-7, 1e-6
#: numbers of steps of the plans that are closed to a loop at first, for so many probabilities
_LOOP_STEPS, _LOOP_FIRST = (1, 3, 10, 30), 60
#: with ranges, plans for so many steps are compared with the plan of the search
_LOOP_SHORT = (1, 3)


@dataclass(frozen=True, eq=False)
class PlanResult:
    """A plan and what it guarantees within ``horizon`` steps (None: without a time limit).

    - ``plan``: the controller (:class:`~ddma.core.Plan`);
    - ``lower`` (|Q|,): started in this state, the plan succeeds with at least this probability,
      whatever the adversary does;
    - ``upper`` (|Q|,): the same plan never succeeds with a larger probability;
    - ``ceiling`` (|Q|,): *no* controller succeeds with a larger probability, not even one that
      sees the exact state. It can be far above what readings allow;
    - ``start`` (|Q|,): the starting probability, or None;
    - ``places`` (|Q|,) bool: the possible starting places;
    - ``best``: True when no plan that acts on its readings and inputs so far, without drawing
      at random, has a better guarantee for the chosen question (up to rounding); False when a
      better one may exist, or when the plan was given."""

    plan: Plan
    lower: np.ndarray
    upper: np.ndarray
    ceiling: np.ndarray
    start: np.ndarray | None
    places: np.ndarray
    horizon: int | None
    best: bool

    @property
    def average(self) -> float | None:
        """The guarantee averaged over the starting probability; None without one."""
        return None if self.start is None else float(self.start @ self.lower)

    @property
    def worst(self) -> float:
        """The guarantee in the worst of the possible starting places."""
        return float(self.lower[self.places].min())

    def average_between(self, start_lower, start_upper) -> float:
        """The lowest average when the starting probability of each state is only known to lie
        between two numbers, (|Q|,) each."""
        law = IntervalReadings(np.atleast_2d(start_lower), np.atleast_2d(start_upper))
        return float(law.mean(self.lower[None], 0)[0])


# -------------------------------------------------------------------------------- the goal
@dataclass(frozen=True, eq=False)
class _Goal:
    """``won`` and ``lost``: states where the run is decided on entering; ``at_end``: the value of
    a line where the plan ends; ``claim``: the plan may end before the last step and thereby claims
    the target."""

    won: np.ndarray
    lost: np.ndarray
    at_end: np.ndarray
    claim: bool

    @property
    def free(self) -> np.ndarray:
        return ~self.won & ~self.lost


def safety_plan(
    model: ReadingModel,
    safe,
    horizon: int | None,
    start=None,
    *,
    places=None,
    choose: str = "average",
    search: str = "auto",
    limit: int = 2000,
    plan: Plan | None = None,
) -> PlanResult:
    """A plan for staying in ``safe`` (a mask) at the steps :math:`0, \\dots, N` =
    ``horizon``, or at all steps (``horizon=None``), with its guarantee per starting state.

    ``start`` (|Q|,): the probability of each starting state, needed for
    ``choose="average"``. ``places``: mask of the possible starting places, for
    ``choose="worst"`` and :attr:`PlanResult.worst` (default: where ``start`` is positive;
    without ``start``, all states from which some controller could succeed). Places from which no
    controller can succeed are left out of the choice of the plan. ``plan``: check this plan
    instead of looking for one. ``limit``: how many plans per step and input, or probabilities
    of the state per step, the search may keep. The other options are explained in the module
    docstring."""
    S = _mask(safe, model.n_states, "safe")
    goal = _Goal(np.zeros_like(S), ~S, S.astype(float), False)

    def check(under):
        S_under = np.repeat(S, under.plan.n_lines)
        return under.safety_probability(S_under, horizon)

    ceiling = model.transitions.safety_probability(S, _steps(horizon)).upper
    return _solve(model, goal, check, ceiling, horizon, start, places, choose, search, limit, plan)


def reach_avoid_plan(
    model: ReadingModel,
    target,
    avoid=None,
    horizon: int | None = 1,
    start=None,
    *,
    must_know: bool = False,
    places=None,
    choose: str = "average",
    search: str = "auto",
    limit: int = 2000,
    plan: Plan | None = None,
) -> PlanResult:
    """A plan for reaching ``target`` at some step :math:`k \\le N` = ``horizon`` without
    entering ``avoid`` up to and including step :math:`k` (masks; a state in both counts as
    avoid), with its guarantee per starting state. ``horizon=None``: at any step.

    ``must_know=True`` (the goal "reached and known"): the plan has to end the run
    itself, after at most :math:`N` steps, and succeeds only if the system is then in the target.
    The other options are those of
    :func:`safety_plan`."""
    T = _mask(target, model.n_states, "target")
    A = np.zeros_like(T) if avoid is None else _mask(avoid, model.n_states, "avoid")
    hit = T & ~A
    won = np.zeros_like(hit) if must_know else hit
    goal = _Goal(won, A, hit.astype(float), must_know)

    def check(under):
        lines = under.plan.n_lines
        reached, bad = np.repeat(hit, lines), np.repeat(A, lines)
        if must_know:
            ends = np.tile(under.plan.inputs < 0, model.n_states)
            reached, bad = reached & ends, bad | (ends & ~reached)
        return under.reach_avoid_probability(reached, bad, horizon)

    ceiling = model.transitions.reach_avoid_probability(T, A, _steps(horizon)).upper
    return _solve(model, goal, check, ceiling, horizon, start, places, choose, search, limit, plan)


def _steps(horizon) -> int | None:
    if horizon is None:
        return None
    if horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    return int(horizon)


def _solve(model, goal, check, ceiling, horizon, start, places, choose, search, limit, plan):
    n = model.n_states
    if choose not in ("average", "worst"):
        raise ValueError('choose must be "average" or "worst"')
    if search not in ("auto", "all", "beliefs"):
        raise ValueError('search must be "auto", "all" or "beliefs"')
    if start is not None:
        start = np.array(start, float)
        if start.shape != (n,) or not np.all(start >= 0) or abs(start.sum() - 1) > SUM_TOLERANCE:
            raise ValueError(f"start must hold {n} probabilities that sum to 1")
        start = start / start.sum()
    if places is not None:
        places = _mask(places, n, "places")
    else:
        places = ceiling > 0 if start is None else start > 0
        if not places.any():
            places = np.ones(n, bool)
    if not places.any():
        raise ValueError("there must be a possible starting place")
    best = False
    if plan is None:
        if choose == "average" and start is None:
            raise ValueError('choose="average" needs start, the probability of each state')
        if int(limit) < 1:
            raise ValueError("limit must be at least 1")
        if horizon is None:
            if search == "all":
                raise ValueError("without a time limit there are infinitely many plans to search")
            finder = _LoopSearch(model, goal, int(limit))
        else:
            finder = _Search(model, goal, _steps(horizon), int(limit))
        # where no controller can succeed, every plan has 0 and the worst place says nothing
        open_places = places & (ceiling > 0)
        if not open_places.any():
            open_places = places
        plan, best = finder.find(start, open_places, choose, search)
        if horizon is None:

            def checked(plan):
                values = _at_start(model, plan, check(PlanTransitions(model, plan)).lower, 0)
                return values[open_places].min() if choose == "worst" else values @ start

            plans = [plan]
            if not model.one_law:  # the search used one law: compare a few plans on the ranges
                plans += finder.others
                for steps in _LOOP_SHORT:
                    short = _Search(model, goal, steps, min(int(limit), _LOOP_FIRST))
                    plans.append(short.find(start, open_places, choose, "beliefs")[0])
            scores = [checked(p) for p in plans]
            k = int(np.argmax(scores))
            top = ceiling[open_places].min() if choose == "worst" else ceiling @ start
            plan, best = plans[k], bool(scores[k] >= top - 1e-9)
    under = PlanTransitions(model, plan)
    r = check(under)
    lower, upper = (_at_start(model, plan, a, high) for a, high in ((r.lower, 0), (r.upper, 1)))
    return PlanResult(plan, lower, upper, ceiling, start, places, _steps(horizon), best)


def _at_start(model, plan, values, highest) -> np.ndarray:
    """The value per starting state from the values of (state, line)."""
    values = values.reshape(-1, plan.n_lines)
    if model.first is None:
        return values[:, plan.start].copy()
    return np.clip(model.first.mean(values[:, plan.start], 0, bool(highest)), 0.0, 1.0)


# ------------------------------------------------------------------------------ the search
class _TooMany(Exception):
    """The search over all plans would exceed its limit."""


def _undominated(values) -> np.ndarray:
    """Positions of the rows that no other kept row reaches or exceeds everywhere."""
    values = np.asarray(values)
    order = np.argsort(-values.sum(axis=1), kind="stable")
    kept = np.empty_like(values)
    out = []
    for i in order:
        if not np.any(np.all(kept[: len(out)] >= values[i] - _TIE, axis=1)):
            kept[len(out)] = values[i]
            out.append(int(i))
    return np.array(out, np.int64)


def _middle(lower, upper) -> np.ndarray:
    """One distribution per row between the bounds: the same share of every gap."""
    gap = upper - lower
    room = gap.sum(axis=-1, keepdims=True)
    left = np.maximum(1 - lower.sum(axis=-1, keepdims=True), 0)
    return lower + gap * np.divide(left, room, out=np.zeros_like(room), where=room > 0)


class _Search:
    """Lines of plans, each with its guarantee per state (``values``), built backwards in time. A
    line is made once and used by every plan that needs it."""

    def __init__(self, model: ReadingModel, goal: _Goal, steps: int, limit: int):
        self.model, self.goal, self.steps, self.limit = model, goal, steps, limit
        self.enabled = np.asarray(model.transitions.enabled_mask, bool)
        self.inputs = [-1]
        self.following = [np.zeros(model.n_readings, np.int64)]
        self.values = [goal.at_end * ~goal.lost]
        self.known = {}
        usable = (self.enabled & goal.free[:, None]).any(axis=0)
        self.usable = np.flatnonzero(usable).tolist()

    def table(self, lines) -> np.ndarray:
        """(lines, |Q|): the guarantees of some lines."""
        return np.array([self.values[i] for i in lines])

    def line(self, p: int, following) -> int:
        """The number of the line that applies ``p`` and goes on with ``following``."""
        key = (p, *map(int, following))
        if key not in self.known:
            value = self.goal.won.astype(float)
            rows = np.flatnonzero(self.goal.free & self.enabled[:, p])
            if rows.size:
                T = self.model.transitions
                W = self.model.readings.mean(self.table(following).T, p)
                value[rows] = np.clip(T.mean(W, False, rows * T.n_inputs + p), 0.0, 1.0)
            self.known[key] = len(self.inputs)
            self.inputs.append(p)
            self.following.append(np.array(following, np.int64))
            self.values.append(value)
        return self.known[key]

    def plan(self, start) -> Plan:
        """The plan with this start, without the lines it does not use."""
        return Plan(np.array(self.inputs), np.array(self.following), np.asarray(start)).tidied()

    def find(self, start, places, choose, search):
        """``(plan, best)``."""
        by_beliefs = None
        sharp = choose == "average" and self.model.one_law
        if search == "beliefs" or (search == "auto" and sharp):
            by_beliefs = self.from_beliefs(start, places, choose)
            if by_beliefs[1] or search == "beliefs":
                return by_beliefs
        try:
            return self.from_all(start, places, choose), True
        except _TooMany:
            if search == "all":
                raise ValueError(
                    f"the search over all plans needs more than limit={self.limit} plans in a "
                    'step; raise limit, or use search="beliefs"'
                ) from None
        return by_beliefs or self.from_beliefs(start, places, choose)

    def pick(self, values, start, places, choose) -> int:
        """The row with the best answer to the question; ties go to the other question."""
        worst = values[:, places].min(axis=1)
        average = values @ (places / places.sum() if start is None else start)
        first, second = (average, worst) if choose == "average" else (worst, average)
        tied = np.flatnonzero(first >= first.max() - _TIE)
        return int(tied[np.argmax(second[tied])])

    # -------------------------------------------------------------------------- all plans
    def entered(self) -> dict:
        """Per usable input the states that can follow an undecided one, as a mask."""
        ptr, idx = self.model.transitions.support()._cached_rows()
        P, out = self.model.n_inputs, {}
        for p in self.usable:
            seen = np.zeros(self.model.n_states, bool)
            for q in np.flatnonzero(self.goal.free & self.enabled[:, p]):
                seen[idx[ptr[q * P + p] : ptr[q * P + p + 1]]] = True
            out[p] = seen
        return out

    def value_at_start(self, start) -> np.ndarray:
        """(|Q|,): the guarantee of a start line, or of one line per first reading."""
        if self.model.first is None:
            return self.values[start]
        return np.clip(self.model.first.mean(self.table(start).T, 0), 0.0, 1.0)

    def first_moves(self, level) -> list:
        """The starts that go on with lines of ``level``; none when they are too many."""
        try:
            if self.model.first is not None:
                return self.choices(self.model.first, 0, np.ones(self.model.n_states, bool), level)
            if not self.steps:
                return []
            return [
                self.line(p, c)
                for p, seen in self.entered().items()
                for c in self.choices(self.model.readings, p, seen, level)
            ]
        except _TooMany:
            return []

    def from_all(self, start, places, choose) -> Plan:
        """The best plan of all (R-0234, item 2)."""
        entered, level = self.entered(), [0]
        for _ in range(self.steps):
            found = [0] if self.goal.claim else []
            for p in self.usable:
                for c in self.choices(self.model.readings, p, entered[p], level):
                    found.append(self.line(p, c))
            # no input helps in any state: the plan ends, which fails where a step is needed
            found = found or [self.stuck()]
            level = [found[i] for i in _undominated(self.table(found))]
        if self.model.first is not None:
            level = self.choices(self.model.first, 0, np.ones(self.model.n_states, bool), level)
        values = np.array([self.value_at_start(x) for x in level])
        return self.plan(level[self.pick(values, start, places, choose)])

    def stuck(self) -> int:
        """A line in which the plan ends although steps are left: nothing in the undecided states.
        For the case that no input can be applied, or that no undecided state can occur."""
        if "stuck" not in self.known:
            self.known["stuck"] = len(self.inputs)
            self.inputs.append(-1)
            self.following.append(np.zeros(self.model.n_readings, np.int64))
            self.values.append(self.goal.won.astype(float))
        return self.known["stuck"]

    def choices(self, readings, p, entered, level):
        """Which lines may follow the readings: all combinations that can be better than others
        in the states ``entered``."""
        values = self.table(level)[:, entered]
        lower, upper = (a[entered] for a in readings.bounds(p))
        options = []
        for y in range(readings.n_readings):
            can = upper[:, y] > 0  # elsewhere this reading does not come
            options.append(_undominated(values[:, can]) if can.any() else np.array([0]))
        if readings.one_law:
            # the mean is a sum over the readings: drop sums that another one beats everywhere
            picked, total = np.zeros((1, 0), np.int64), np.zeros((1, values.shape[1]))
            for y, some in enumerate(options):
                if len(picked) * some.size > self.limit:
                    raise _TooMany
                total = (total[:, None] + lower[:, y] * values[some]).reshape(-1, values.shape[1])
                picked = np.column_stack(
                    [np.repeat(picked, some.size, axis=0), np.tile(some, len(picked))]
                )
                keep = _undominated(total)
                picked, total = picked[keep], total[keep]
        else:
            if np.prod([float(o.size) for o in options]) > self.limit:
                raise _TooMany
            picked = product(*options)
        return [[level[i] for i in row] for row in picked]

    # ---------------------------------------------------------------------------- beliefs
    def from_beliefs(self, start, places, choose):
        """``(plan, best)`` from the probabilities of the state that can occur."""
        if choose == "average":
            line, _, complete, _ = self.backups(start)
            return self.plan(line), complete and self.model.one_law
        # the plan for one starting probability, then the starting probability that is worst for
        # the plans found so far, and so on
        b = places / places.sum()
        starts, rows, later = [], [], set()
        for _ in range(_ROUNDS):
            line, value, _, level = self.backups(b)
            later.update(level)
            if any(np.allclose(value, r, rtol=0, atol=_TIE) for r in rows):
                break
            starts.append(line)
            rows.append(value)
            b = _worst_law(np.array(rows), places)
        # a plan that is best for the worst place need not be the only best one for any starting
        # probability, so also try all first moves in front of the later lines found
        more = self.first_moves(sorted(later))
        starts += more
        rows += [self.value_at_start(x) for x in more]
        return self.plan(starts[self.pick(np.array(rows), start, places, choose)]), False

    def laws(self):
        """One distribution per input for the next state and the reading, inside the bounds."""
        if not hasattr(self, "_laws"):
            n, P = self.model.n_states, self.model.n_inputs
            ptr, idx, lower, upper = self.model.transitions.to_intervals()[0].table()
            self._laws = {}
            for p in self.usable:
                lo, hi = np.zeros((2, n, n))
                for q in np.flatnonzero(self.goal.free & self.enabled[:, p]):
                    at = slice(ptr[q * P + p], ptr[q * P + p + 1])
                    lo[q, idx[at]], hi[q, idx[at]] = lower[at], upper[at]
                self._laws[p] = _middle(lo, hi), _middle(*self.model.readings.bounds(p))
        return self._laws

    def after(self, beliefs, weights):
        """The probabilities after one more step, for every input and reading, without repeats:
        ``(beliefs, weights, whether all were kept)``."""
        free, new, mass = self.goal.free, [], []
        for T, seen in self.laws().values():
            moved = beliefs @ T
            for y in range(seen.shape[1]):
                joint = moved * seen[:, y] * free
                new.append(joint)
                mass.append(joint.sum(axis=1) * weights)
        return self.gather(
            np.concatenate(new) if new else beliefs[:0], np.concatenate(mass or [[]])
        )

    def gather(self, joint, weights):
        """Rows scaled to sum 1, repeats merged, at most ``limit`` of them (the likeliest)."""
        on = joint.sum(axis=1) > 0
        joint, weights = joint[on], weights[on]
        joint = joint / joint.sum(axis=1, keepdims=True)
        _, first, group = np.unique(
            np.round(joint, 12), axis=0, return_index=True, return_inverse=True
        )
        total = np.bincount(group.ravel(), weights, minlength=first.size)
        keep = np.argsort(-total, kind="stable")[: self.limit]
        return joint[first[keep]], total[keep], first.size <= self.limit

    def backups(self, b):
        """``(start line or lines, guarantee per state, whether every belief was kept, the lines
        that come after the first move)`` for the starting probability ``b``."""
        first, R = self.model.first, self.model.n_readings
        if first is None:
            joint = (b * self.goal.free)[None]
        else:
            look = _middle(*first.bounds(0))
            joint = (b[:, None] * look).T * self.goal.free
        stages = []
        beliefs, weights, complete = self.gather(joint, joint.sum(axis=1))
        for t in range(self.steps):
            if t:
                beliefs, weights, all_kept = self.after(beliefs, weights)
                complete &= all_kept
            stages.append(beliefs)
        level = later = [0]
        for beliefs in reversed(stages):
            later = level
            values = self.table(level)
            best, line = np.full(len(beliefs), -1.0), np.zeros(len(beliefs), np.int64)
            if self.goal.claim:
                best = beliefs @ self.values[0]
            for p, (T, seen) in self.laws().items():
                moved = beliefs @ T
                then = np.column_stack(
                    [((moved * seen[:, y]) @ values.T).argmax(axis=1) for y in range(R)]
                )
                for i, row in enumerate(then):
                    new = self.line(p, [level[j] for j in row])
                    value = beliefs[i] @ self.values[new]
                    if value > best[i]:
                        best[i], line[i] = value, new
            found = sorted(set(line.tolist()))
            level = found if self.usable and found else [0 if self.goal.claim else self.stuck()]
        values = self.table(level)
        if first is None:
            at = int(np.argmax(values @ b))
            return level[at], values[at], complete, later
        at = [int(np.argmax(values @ (b * look[:, y]))) for y in range(R)]
        lines = [level[i] for i in at]
        return lines, self.value_at_start(lines), complete, level


class _LoopSearch(_Search):
    """Plans without a time limit, by policy iteration on tables (module docstring). Here a line is
    a row of the present table, whose lines may name each other in circles. For probabilities known
    only as ranges the search runs on one law inside them, which is much faster. The plans it
    started from are in ``others``, and all are checked with the ranges afterwards."""

    def __init__(self, model, goal, limit):
        super().__init__(model, goal, None, limit)
        if not model.one_law:
            self.model = self.one_model()
        self.others = []
        everything = goal.won | goal.lost
        # staying safe has no state in which the run is won
        self.safety = not goal.claim and not goal.won.any() and bool(goal.at_end.any())
        self.open = ~everything

    def one_model(self) -> ReadingModel:
        """The model with the laws of :meth:`laws`."""
        n, P, first = self.model.n_states, self.model.n_inputs, self.model.first
        move, look = np.zeros((n, P, n)), np.zeros((P, n, self.model.n_readings))
        look[..., 0] = 1.0  # inputs that are never used
        for p, (T, seen) in self.laws().items():
            move[:, p], look[p] = T, seen
        # decided states: enabled as before, without a law that matters
        q, p = np.nonzero(self.enabled & ~move.any(axis=2))
        move[q, p, q] = 1.0
        if first is not None:
            first = IntervalReadings(_middle(*first.bounds(0)))
        return ReadingModel(MarkovTransitions.from_dense(move), IntervalReadings(look), first)

    def evaluate(self, inputs, following) -> np.ndarray:
        """(lines, |Q|): what each line achieves."""
        n, lines = self.model.n_states, len(inputs)
        under = PlanTransitions(self.model, Plan(inputs, following, self._any_start()))
        ends = np.tile(np.asarray(inputs) < 0, n)
        lost, won = np.repeat(self.goal.lost, lines), np.repeat(self.goal.won, lines)
        if self.goal.claim:
            hit = np.repeat(self.goal.at_end > 0, lines)
            won, lost = won | (hit & ends), lost | (~hit & ends)
        acts = np.asarray(under.enabled_mask, bool)[:, 0]
        chain = under.to_markov()
        if self.safety:
            bad = lost | ~acts
            value = 1.0 - highest_reach(chain, np.flatnonzero(~bad), bad)
        else:
            value = lowest_reach(chain, np.flatnonzero(acts & ~won & ~lost), won)
        return value.reshape(n, lines).T

    def _any_start(self):
        return 0 if self.model.first is None else np.zeros(self.model.n_readings, np.int64)

    def occurring(self, laws) -> np.ndarray:
        """Probabilities of the undecided state that can occur, nearest steps first."""
        out, seen, top = [], set(), min(self.limit, _LOOP_BELIEFS)
        beliefs, weights = laws, np.ones(len(laws))
        while len(beliefs) and len(out) < top:
            fresh = []
            for i, b in enumerate(beliefs):
                key = np.round(b, 6).tobytes()
                if key not in seen and len(out) < top:
                    seen.add(key)
                    out.append(b)
                    fresh.append(i)
            if not fresh:
                break
            beliefs, weights, _ = self.after(beliefs[fresh], weights[fresh])
        return np.array(out).reshape(-1, self.model.n_states)

    def best_moves(self, beliefs, values):
        """Per belief the best first move in front of the present lines: ``(value, moves)`` with
        moves ``(input, following)``, or None without a usable input."""
        R = self.model.n_readings
        best, move = np.full(len(beliefs), -np.inf), [None] * len(beliefs)
        if not len(beliefs):
            return best, move
        for p, (T, seen) in self.laws().items():
            moved = beliefs @ T
            then = np.column_stack(
                [((moved * seen[:, y]) @ values.T).argmax(axis=1) for y in range(R)]
            )
            rows, back = np.unique(then, axis=0, return_inverse=True)
            back = back.ravel()
            made = np.array([self.first_step(p, row, values) for row in rows])
            value = np.einsum("bq,bq->b", beliefs, made[back])
            for i in np.flatnonzero(value > best):
                best[i], move[i] = value[i], (p, tuple(rows[back[i]].tolist()))
        return best, move

    def improved(self, beliefs, values) -> list:
        """The new first moves that beat all lines for some belief."""
        now = (beliefs @ values.T).max(axis=1)
        best, move = self.best_moves(beliefs, values)
        return list(dict.fromkeys(move[i] for i in np.flatnonzero(best > now + _LOOP_GAIN)))

    def first_tables(self, beliefs):
        """The tables ``(inputs, following)`` to start from. Staying safe needs more than repeated
        inputs: a line has a positive guarantee only if the lines after it have one already."""
        R = self.model.n_readings
        end = [-1] if self.goal.claim else []
        inputs = [*end, *self.usable] or [-1]
        yield inputs, [[s] * R for s in range(len(inputs))]
        beliefs = beliefs[:_LOOP_FIRST]
        if not len(beliefs):
            return
        values, owner = (self.goal.at_end * ~self.goal.lost)[None], [0]
        for step in range(1, max(_LOOP_STEPS) + 1):
            best, move = self.best_moves(beliefs, values)
            if self.goal.claim:  # ending at once may be best
                ends = beliefs @ self.goal.at_end >= best
                move = [(-1, (0,) * R) if e else m for e, m in zip(ends, move)]
            lines = {m: i for i, m in enumerate(dict.fromkeys(move))}
            if step in _LOOP_STEPS:
                # a following line of the level before becomes the present line of its belief
                now = [lines[move[i]] for i in owner]
                yield [p for p, _ in lines], [[now[x] for x in after] for _, after in lines]
            values = np.array(
                [
                    self.goal.at_end * ~self.goal.lost if p < 0 else self.first_step(p, x, values)
                    for p, x in lines
                ]
            )
            owner = [move.index(m) for m in lines]

    def first_step(self, p: int, following, values) -> np.ndarray:
        """(|Q|,): what one step with ``p`` in front of the lines ``following`` guarantees."""
        value = self.goal.won.astype(float)
        rows = np.flatnonzero(self.goal.free & self.enabled[:, p])
        if rows.size:
            T = self.model.transitions
            W = self.model.readings.mean(values[list(following)].T, p)
            value[rows] = np.clip(T.mean(W, False, rows * T.n_inputs + p), 0.0, 1.0)
        return value

    def find(self, start, places, choose, search):
        """``(plan, False)``: whether the plan is certainly best is decided from its check."""
        R, first = self.model.n_readings, self.model.first
        law = places / places.sum() if start is None or choose == "worst" else start
        look = None if first is None else _middle(*first.bounds(0))

        def undecided(b):
            joint = (b * self.goal.free)[None] if look is None else (b[:, None] * look).T
            return self.gather(joint * self.goal.free, joint.sum(axis=1))[0]

        def starts(values, laws):
            """The best starts for some laws, and what each guarantees."""
            if look is None:
                some = list(range(len(values)))
                return some, values
            some = [[int(np.argmax(values @ (b * look[:, y]))) for y in range(R)] for b in laws]
            return some, np.array(
                [np.clip(first.mean(values[np.array(x)].T, 0), 0.0, 1.0) for x in some]
            )

        laws = [law]
        beliefs = self.occurring(undecided(law)) if self.usable else np.zeros((0, law.size))
        champion, score = None, -np.inf

        def judged(values):
            some, rows = starts(values, laws)
            at = self.pick(rows, start, places, choose)
            now = rows[at, places].min() if choose == "worst" else rows[at] @ law
            return some[at], rows, now

        same = np.zeros((1, R), np.int64)
        self.others += [Plan(np.array([p]), same, self._any_start()) for p in self.usable]
        tables = []
        for table in self.first_tables(beliefs):
            values = self.evaluate(*map(np.array, table))
            line, _, now = judged(values)
            tables.append((now, *table, values))
            self.others.append(Plan(*map(np.array, table), line).tidied())
        _, inputs, following, values = max(tables, key=lambda t: t[0])
        slow = 0
        for _ in range(_LOOP_ROUNDS):
            line, rows, now = judged(values)
            slow = 0 if now > score + _LOOP_SMALL else slow + 1
            if now > score:
                champion, score = (np.array(inputs), np.array(following), line), now
            if choose == "worst":
                laws.append(_worst_law(rows, places))
                beliefs = np.concatenate([beliefs, undecided(laws[-1])])
            new = self.improved(beliefs, values)
            if not new or slow >= 3 or len(inputs) >= _LOOP_LINES:
                break
            inputs, following, values = self.extended(inputs, following, values, new, beliefs)
        return Plan(*champion).tidied(), False

    def extended(self, inputs, following, values, new, beliefs):
        """The table with the lines ``new``: each replaces the lines that it beats in every state,
        or is added. Then the lines that are not used from the best lines are dropped."""

        def put(replace: bool):
            p, after = list(inputs), [list(row) for row in following]
            taken = set()
            for move in new:
                value = self.first_step(*move, values)
                beaten = [
                    s
                    for s in range(len(inputs))
                    if replace and s not in taken and inputs[s] >= 0
                    and np.all(value >= values[s]) and np.any(value > values[s] + _LOOP_GAIN)
                ]  # fmt: skip
                for s in beaten:
                    p[s], after[s] = move[0], list(move[1])
                    taken.add(s)
                if not beaten:
                    p.append(move[0])
                    after.append(list(move[1]))
            return p, after, self.evaluate(np.array(p), np.array(after))

        p, after, V = put(True)
        # a line in the place of another one can close a circle in which nothing happens
        if np.any(V[: len(inputs)] < values - _LOOP_GAIN):
            p, after, V = put(False)
        if len(p) <= 1:
            return p, after, V
        keep = {s for s in range(len(p)) if p[s] < 0}
        queue = [*keep, *np.unique((beliefs @ V.T).argmax(axis=1)).tolist()]
        keep = set()
        while queue:
            s = queue.pop()
            if s not in keep:
                keep.add(s)
                queue.extend(after[s] if p[s] >= 0 else [])
        order = sorted(keep)
        number = {s: i for i, s in enumerate(order)}
        rows = [[number.get(x, 0) for x in after[s]] for s in order]
        return [p[s] for s in order], rows, V[order]


def _worst_law(rows, places) -> np.ndarray:
    """A probability on ``places`` for which the best of the plans ``rows`` (plans, |Q|) is about
    as bad as possible (multiplicative weights; only a hint for the search)."""
    A = rows[:, places]
    log, total = np.zeros(A.shape[1]), np.zeros(A.shape[1])
    for t in range(1, 401):
        w = np.exp(log - log.max())
        w /= w.sum()
        total += w
        log -= A[np.argmax(A @ w)] / np.sqrt(t)
    b = np.zeros(rows.shape[1])
    b[places] = total / total.sum()
    return b
