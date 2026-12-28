"""A distance between two random systems over a run of :math:`N` steps (core part 15; new,
unpublished: ``R-0242``, ``R-0243``).

Run a real system and its abstraction side by side and say what a pair of output runs costs.
In each step

1. the abstraction receives any input :math:`u_a` (worst case),
2. the controller answers with an input :math:`u` of the real system (best case),
3. the disturbance :math:`w` acts on the real system (worst case),
4. one of the laws the abstraction allows is picked, and the two next states are drawn
   *together* (best case). Each system keeps its own probabilities; only the way they are drawn
   together is free, and it may use the past only.

The distance :math:`D` is the average cost when all choices are made this way. The cost decides
what the number means: :class:`GapAbove` gives the chance that the outputs are ever more than
:math:`\\varepsilon` apart, :class:`LargestGap` the average of the largest gap of the run,
:class:`SumOfGaps` the average of the gaps added up. Every cost that can be followed with
finitely many notes (:class:`CostTracker`) works.

Most of this is known. Without inputs and disturbances it is the bicausal transport cost (nested or
adapted distance) of two processes, with the same recursion for any cost of two runs:
`backhoffveraguas2017causal`, eq. (5.1), Prop. 5.2; for Markov chains and summed costs also
`moulos2021bicausal`. With inputs, `dealfaro2008game`, eq. (3.8), has the same order of choices,
with randomised moves and without a time limit; it takes the larger of the present gap and the
*expected* later one, which is the chance of a mismatch when all gaps are 0 or 1. `zurek2026game`,
Def. 4.1, has the sum of reward differences one way, with exact probabilities and no opponent; for
systems without probabilities `cerny2012interface`, Sec. 2, gives plays a value. ddma's is only the
combination: inputs, disturbances and sets of laws around that recursion, for any cost of a run
over :math:`N` steps.

What this module has:

- :class:`RandomDistance` and :class:`GapChances`, the records, used as claims of a
  :class:`~ddma.core.Guarantee`;
- :func:`relation_distance`: reads a relation that ddma already has as such a distance. No stored
  number changes; an error *per step* becomes one for the whole run;
- :func:`random_distance` and :func:`gap_chances`: the exact numbers for two small finite models,
  backwards over the steps, with one small linear program per pair of states and choice of
  inputs.

Distances add up along a chain of systems: :mod:`ddma.core.distance_chains`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .finite_stochastic import (
    SUM_TOLERANCE,
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
)
from .guarantees import Citation, Guarantee
from .metrics import metric as as_metric
from .relations import Distance, Equal, RelationError
from .timedomain import is_continuous_time

__all__ = [
    "ComparedSystems",
    "CostTracker",
    "FiniteDistance",
    "GapAbove",
    "GapChances",
    "LargestGap",
    "Mismatch",
    "RandomDistance",
    "RunCost",
    "SumOfGaps",
    "gap_chances",
    "output_gaps",
    "random_distance",
    "register_distance_reader",
    "relation_distance",
]

DIRECTIONS = ("one_way", "both_ways")

# --------------------------------------------------------------------------- costs of a run


@dataclass(frozen=True, eq=False)
class CostTracker:
    """A cost of two output runs, followed step by step with finitely many notes.

    The note after the first pair of states :math:`(c, a)` is ``start[c, a]``; from the note ``m``
    the next pair :math:`(c', a')` leads to the note ``move[m, c', a']``. The cost of a run is
    ``final[m]`` for its last note plus, if given, the sum of ``stage[c, a]`` over all its pairs,
    the first and the last included. Costs are finite and at least 0."""

    start: np.ndarray
    move: np.ndarray
    final: np.ndarray
    stage: np.ndarray | None = None

    def __post_init__(self):
        start, move = np.asarray(self.start), np.asarray(self.move)
        final = np.asarray(self.final, float)
        if start.ndim != 2 or final.ndim != 1 or move.shape != (final.size, *start.shape):
            raise ValueError("a tracker needs start (c, a), move (m, c, a) and final (m,)")
        for a in (start, move):
            if a.dtype.kind not in "iu" or (a.size and not 0 <= a.min() <= a.max() < final.size):
                raise ValueError("start and move must hold numbers of notes")
        stage = None if self.stage is None else np.asarray(self.stage, float)
        if stage is not None and stage.shape != start.shape:
            raise ValueError("stage must have the shape of start")
        for a in (final, stage):
            if a is not None and not (np.all(np.isfinite(a)) and np.all(a >= 0)):
                raise ValueError("costs must be finite and at least 0")
        for name, value in zip(("start", "move", "final", "stage"), (start, move, final, stage)):
            object.__setattr__(self, name, value)


@runtime_checkable
class RunCost(Protocol):
    """What a pair of output runs costs. ``tracker(gap)`` follows it for finite models, where
    ``gap[c, a]`` is the gap between the outputs of the states ``c`` and ``a``. Any class with
    these two methods is a cost."""

    def tracker(self, gap: np.ndarray) -> CostTracker:  # pragma: no cover - protocol
        """The cost as a :class:`CostTracker`."""
        ...

    def to_dict(self) -> dict:  # pragma: no cover - protocol
        """Plain-data form."""
        ...


def _flag(bad: np.ndarray) -> CostTracker:
    """Cost 1 once a pair in ``bad`` was seen."""
    bad = np.asarray(bad, bool)
    return CostTracker(
        bad.astype(int), np.stack([bad.astype(int), np.ones(bad.shape, int)]), [0.0, 1.0]
    )


def _match_dict(match):
    return match.to_dict() if hasattr(match, "to_dict") else None


@dataclass(frozen=True)
class GapAbove:
    """1 if the gap is above ``epsilon`` at some step of the run, else 0: the distance is a
    chance. ``match`` says how the gap is measured, as the output match of a relation (such as
    :class:`~ddma.core.Distance` with the 2-norm); None: by the table ``gap`` that was given."""

    epsilon: float
    match: Any = None

    def __post_init__(self):
        if not (np.ndim(self.epsilon) == 0 and 0 <= self.epsilon < np.inf):
            raise ValueError("epsilon must be a finite number >= 0")
        object.__setattr__(self, "epsilon", float(self.epsilon))

    def tracker(self, gap) -> CostTracker:
        """Two notes: not yet, and above ``epsilon`` already."""
        return _flag(np.asarray(gap) > self.epsilon)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "gap_above", "epsilon": self.epsilon, "match": _match_dict(self.match)}


@dataclass(frozen=True)
class Mismatch:
    """1 if the outputs stop matching at some step of the run, else 0. ``match`` is the output
    match of a relation (None: a gap of 0)."""

    match: Any = None

    def tracker(self, gap) -> CostTracker:
        """Two notes; every gap above 0 is a mismatch."""
        return _flag(np.asarray(gap) > 0)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "mismatch", "match": _match_dict(self.match)}


@dataclass(frozen=True)
class LargestGap:
    """The largest gap of the run: the distance is an average gap."""

    def tracker(self, gap) -> CostTracker:
        """One note per value of the gap: the largest one so far."""
        gap = np.asarray(gap, float)
        levels, at = np.unique(gap, return_inverse=True)
        if levels.size * gap.size > _TABLE:
            raise ValueError(f"{levels.size} sizes of the gap are too many: {_SMALL}")
        at = at.reshape(gap.shape)
        return CostTracker(at, np.maximum(np.arange(levels.size)[:, None, None], at), levels)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "largest_gap"}


@dataclass(frozen=True)
class SumOfGaps:
    """The gaps of the run added up over the steps :math:`0, \\dots, N`."""

    def tracker(self, gap) -> CostTracker:
        """No notes; every pair of states adds its gap."""
        zero = np.zeros(np.shape(gap), int)
        return CostTracker(zero, zero[None], [0.0], gap)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "sum_of_gaps"}


# --------------------------------------------------------------------------- the records


def _check_horizon(horizon, none_ok: bool = True):
    if horizon is None and none_ok:
        return None
    whole = isinstance(horizon, (int, np.integer)) and not isinstance(horizon, bool)
    if not whole or horizon < 0:
        raise ValueError("the horizon is a whole number of steps >= 0")
    return int(horizon)


def _check_direction(direction):
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")


@dataclass(frozen=True, eq=False)
class ComparedSystems:
    """Which two systems a distance compares, so that distances can be chained
    (:func:`~ddma.core.chain_distances`).

    - ``concrete``, ``abstract``: the records of the real system and the abstraction. For finite
      models with a disturbance ``concrete`` is a tuple with one model per value.
    - ``start``: the two first states; None in place of a state (or of both) when the distance
      holds for the first states that a relation relates.
    - ``gap``: how the gap is measured: a :class:`~ddma.core.Metric` on the outputs, a table
      ``gap[c, a]``, or None when the outputs are compared by equality only."""

    concrete: Any
    abstract: Any
    start: tuple = (None, None)
    gap: Any = None


@dataclass(frozen=True, eq=False)
class RandomDistance:
    """The distance between two random systems is at most ``value`` (the claim of a guarantee).

    - ``cost``: what a pair of output runs costs (:class:`GapAbove`, :class:`LargestGap`, ...).
    - ``horizon``: the number of steps :math:`N` the run has; None: runs without end.
    - ``value``: the bound. It is always for the *whole run*, never per step.
    - ``lower``: a number that the distance is not below (0 when only the bound is known).
    - ``direction``: ``"one_way"``: the real system answers the abstraction, which is what a
      controller needs. ``"both_ways"``: the larger of this number and the one with the two
      systems exchanged.
    - ``proof``: how the bound was obtained, in words.
    - ``until``: when the run ends early, in words. Nothing is claimed from the step on at which
      this happens, so its chance has to be bounded separately. Empty: it never happens.
    - ``between``: the :class:`ComparedSystems`, or None when they are not known."""

    cost: RunCost
    horizon: int | None
    value: float
    lower: float = 0.0
    direction: str = "one_way"
    proof: str = ""
    until: str = ""
    between: ComparedSystems | None = field(default=None, repr=False)
    kind: str = field(default="random_distance", init=False)

    def __post_init__(self):
        object.__setattr__(self, "horizon", _check_horizon(self.horizon))
        _check_direction(self.direction)
        if not 0 <= self.lower <= self.value:
            raise ValueError("a distance needs 0 <= lower <= value")

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "claim",
            "kind": self.kind,
            "cost": self.cost.to_dict(),
            "horizon": self.horizon,
            "value": float(self.value),
            "lower": float(self.lower),
            "direction": self.direction,
            "proof": self.proof,
            "until": self.until,
        }


@dataclass(frozen=True, eq=False)
class GapChances:
    """The chance that the gap is ever above ``epsilons[i]`` in ``horizon`` steps is at most
    ``chances[i]`` (the claim of a guarantee).

    ``shared`` says whether one and the same way of running the two systems together, that is of
    answering inputs and drawing next states, gives all entries. If not, each entry has its own
    best way, and only one entry may be used at a time: the entries must not be added up.
    ``until``, ``between``: as in :class:`RandomDistance`."""

    epsilons: tuple
    chances: tuple
    horizon: int | None
    shared: bool = False
    direction: str = "one_way"
    until: str = ""
    between: ComparedSystems | None = field(default=None, repr=False)
    kind: str = field(default="gap_chances", init=False)

    def __post_init__(self):
        e, p = np.asarray(self.epsilons, float), np.asarray(self.chances, float)
        if e.ndim != 1 or e.shape != p.shape or not e.size:
            raise ValueError("epsilons and chances must be lists of the same length")
        if not (np.all(np.isfinite(e)) and e[0] >= 0 and np.all(np.diff(e) > 0)):
            raise ValueError("epsilons must be finite, >= 0 and increasing")
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError("chances must lie in [0, 1]")
        object.__setattr__(self, "epsilons", tuple(e.tolist()))
        object.__setattr__(self, "chances", tuple(np.minimum.accumulate(p).tolist()))
        object.__setattr__(self, "horizon", _check_horizon(self.horizon))
        _check_direction(self.direction)

    def at(self, epsilon: float) -> float:
        """A bound on the chance of a gap above ``epsilon``: the entry of the largest stored
        limit that is not above it, 1 below the first one."""
        k = int(np.searchsorted(self.epsilons, epsilon, side="right"))
        return self.chances[k - 1] if k else 1.0

    def average_bound(self, largest: float) -> float:
        """A bound on the average of the largest gap, by adding up the chances over all sizes of
        the gap (``R-0243``). ``largest`` is a number that no gap can exceed. Refused when the
        entries do not share one way of running the systems together: with the outputs 0 or 1
        against 1 or 2, each with 50 %, the best chances add up to 0.5 while the average gap is
        1 for every way."""
        if not self.shared:
            raise ValueError(
                "each chance has its own best way of running the systems together, so adding them "
                "up can give too little; use shared=True or the cost LargestGap"
            )
        e = np.asarray(self.epsilons)
        if not (np.isfinite(largest) and largest >= 0):
            raise ValueError("largest must be a finite number >= 0")
        width = np.diff(np.minimum(np.append(e, np.inf), largest))
        return float(min(e[0], largest) + width @ np.asarray(self.chances))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "claim",
            "kind": self.kind,
            "epsilons": list(self.epsilons),
            "chances": list(self.chances),
            "horizon": self.horizon,
            "shared": bool(self.shared),
            "direction": self.direction,
            "until": self.until,
        }


# --------------------------------------------------------------------------- relations of ddma

_READERS: dict[str, Callable] = {}


def register_distance_reader(kind: str, reader: Callable) -> Callable:
    """Say how a relation of the kind ``kind`` is read as a distance:
    ``reader(abstraction, horizon)`` returns ``(RandomDistance, citations, results)``."""
    _READERS[kind] = reader
    return reader


def _scalar_epsilon(relation) -> float:
    eps = relation.precision.epsilon
    if not isinstance(eps, (int, float, np.number)):
        raise RelationError("only a relation with one number epsilon is read as a distance")
    if not isinstance(relation.output_match, (Equal, Distance)):
        raise RelationError("only outputs compared by Equal or a Distance are read as a distance")
    return float(eps)


#: when a run ends early. A grid model has a state for everything outside, without inputs and
#: often related to every real state: nothing is claimed after it is reached
_STUCK = "the abstraction reaches a state without an enabled input or without an output"


def _read_per_step(abstraction, horizon):
    """delta is an error per step; the starts are related for sure."""
    r = abstraction.relation
    delta, eps = float(r.precision.delta), _scalar_epsilon(r)
    if delta in (0.0, 1.0) or horizon is None:
        value = float(delta > 0 and horizon != 0)
    else:
        value = -np.expm1(horizon * np.log1p(-delta))
    claim = RandomDistance(
        GapAbove(eps, r.output_match),
        horizon,
        float(value),
        proof=f"an error of at most {delta:g} per step: 1 - (1 - delta)^N",
        until=_STUCK,
    )
    return claim, (Citation("haesaert2017verification", "Def. 9, Thm. 3"),), ("R-0096",)


def _read_whole_run(abstraction, horizon):
    """delta is already for the whole run, up to the time the guarantee names."""
    r = abstraction.relation
    answers = r.left == "abstract" or r.two_sided
    systems = (abstraction.concrete, abstraction.abstract)
    if any(getattr(s, "n_w", 0) for s in systems):
        raise RelationError("this relation is read for systems without a disturbance only")
    if not answers and any(s.n_u for s in systems):
        raise RelationError(
            "this relation bounds the real system by the abstraction, not the other way round: "
            "the distance asks that the real system can answer every input of the abstraction"
        )
    time = abstraction.concrete.time
    if horizon is not None and is_continuous_time(time):
        raise ValueError("a system in continuous time has no steps: use horizon=None")
    ends = [g.claim.horizon for h in abstraction.guarantees for g in h.chain()
            if g.claim.kind == "largest_output" and g.claim.horizon is not None]  # fmt: skip
    if ends:
        steps = min(ends) / (getattr(time, "period", None) or 1.0)
        if horizon is None or horizon > steps + 1e-9 * max(steps, 1.0):
            raise ValueError(f"the relation is proven for {steps:g} steps only")
    chain = [g for h in abstraction.guarantees for g in h.chain()]
    inside = {a.statement for g in chain for a in g.assumptions if a.name == "inside_the_sets"}
    claim = RandomDistance(
        GapAbove(_scalar_epsilon(r), r.output_match),
        horizon,
        float(r.precision.delta),
        proof="a function that bounds the gap and hardly grows on average, for the whole run",
        until="; ".join(sorted(s.removeprefix("counted until ") for s in inside)),
    )
    holds = [g for g in chain if g.claim.kind == "relation_holds"]
    sources = tuple(c for g in holds for c in g.sources)
    return (
        claim,
        sources or (Citation("julius2009approximations", "Defs. 2 and 5, Thm. 3"),),
        tuple(x for g in holds for x in g.results) or ("R-0110",),
    )


def _read_exact(abstraction, horizon):
    claim = RandomDistance(
        Mismatch(abstraction.relation.output_match),
        horizon,
        0.0,
        proof="the next abstract state always has a law that the abstraction allows",
        until=_STUCK,
    )
    return claim, (Citation("badings2025probabilistic", "Def. 7"),), ("R-0096",)


register_distance_reader("stochastic_simulation", _read_per_step)
register_distance_reader("stochastic_simulation_function", _read_whole_run)
register_distance_reader("probabilistic_alternating_simulation", _read_exact)


def relation_distance(abstraction, horizon: int | None) -> Guarantee:
    """The relation of an :class:`~ddma.core.Abstraction`, read as a distance over ``horizon``
    steps: a guarantee with the claim :class:`RandomDistance`, for the starts that the relation
    relates. The abstraction is not changed.

    - ``stochastic_simulation`` (`haesaert2017verification`, Def. 9) stores an error
      :math:`\\delta` *per step*: :math:`D \\le 1 - (1 - \\delta)^N` for the cost
      :class:`GapAbove`. An error of 1 % per step is one of 45 % after 60 steps.
    - ``stochastic_simulation_function`` (`julius2009approximations`) stores :math:`\\delta`
      for the *whole run*: :math:`D \\le \\delta`, up to the last step the guarantee names. With an
      end that is not named, ``horizon=None`` is allowed.
    - ``probabilistic_alternating_simulation`` (`badings2025probabilistic`, Def. 7):
      :math:`D = 0` for :class:`Mismatch`. For the grid methods the outputs are the numbers of the
      cells: the real state is always in the cell that the abstraction names.

    The claim's ``until`` says when a run ends early. A model on a grid says nothing after the grid
    is left, so for the chance of a gap at *any* step the chance of leaving has to be added.

    Other kinds are refused; :func:`register_distance_reader` adds one."""
    horizon = _check_horizon(horizon)
    r = abstraction.relation
    if r is None or r.kind not in _READERS:
        raise RelationError(
            f"no rule to read {None if r is None else r.kind!r} as a distance between random "
            f"systems; known: {', '.join(sorted(_READERS))}"
        )
    claim, sources, results = _READERS[r.kind](abstraction, horizon)
    if claim.between is None:
        metric = getattr(r.output_match, "metric", None)
        known = isinstance(r.output_match, (Equal, Distance))
        pair = ComparedSystems(abstraction.concrete, abstraction.abstract, gap=metric)
        claim = replace(claim, between=pair) if known else claim
    return Guarantee(
        claim,
        depends_on=abstraction.guarantees,
        sources=tuple(sources),
        results=tuple(dict.fromkeys((*results, "R-0243"))),
        note="for starts that the relation relates",
    )


# --------------------------------------------------------------------------- finite models


def output_gaps(concrete_outputs, abstract_outputs, metric="inf") -> np.ndarray:
    """The table ``gap[c, a]`` of the distances between the outputs of two finite models, given
    as one row (or number) per state. ``metric``: a :class:`~ddma.core.Metric`, or 1, 2, "inf"
    for a norm."""
    rows = [np.asarray(y, float) for y in (concrete_outputs, abstract_outputs)]
    rows = [y[:, None] if y.ndim == 1 else y for y in rows]
    if rows[0].shape[1] != rows[1].shape[1]:
        raise ValueError("the outputs of the two models have different dimensions")
    d = as_metric(metric)
    return np.stack(
        [np.asarray(d.distance(np.tile(y, (len(rows[1]), 1)), rows[1])) for y in rows[0]]
    )


class _Law:
    """The laws of one pair: mass between ``lo`` and ``hi`` on each target. A target is a state,
    or a cluster of states (``members``) whose mass may land anywhere in it."""

    __slots__ = ("hi", "idx", "lo", "members", "reach")

    def __init__(self, idx, lo, hi, members=None):
        self.idx, self.lo, self.hi, self.members = idx, lo, hi, members
        self.reach = idx if members is None else np.unique(np.concatenate(members))

    def columns(self, rows, prices, second=None):
        """Per target, the cheapest state for each row: ``(costs, states)``. With ``second``:
        among the cheapest states the one with the smallest ``second``, and these costs."""
        if self.members is None:
            table = prices if second is None else second
            return table[np.ix_(rows, self.idx)], np.broadcast_to(
                self.idx, (rows.size, self.idx.size)
            )
        cost = np.empty((rows.size, len(self.members)))
        state = np.empty(cost.shape, int)
        for j, m in enumerate(self.members):
            part = prices[np.ix_(rows, m)]
            if second is not None:
                cheapest = part <= part.min(axis=1, keepdims=True)
                part = np.where(cheapest, second[np.ix_(rows, m)], np.inf)
            k = part.argmin(axis=1)
            cost[:, j], state[:, j] = part[np.arange(rows.size), k], m[k]
        return cost, state


def _laws(model) -> dict:
    """``(state, input) -> _Law`` of the enabled pairs of a finite model."""
    out = {}
    if isinstance(model, MarkovTransitions):
        ptr, idx, lo = model.table()
        hi, members = lo, None
    elif isinstance(model, IntervalTransitions):
        ptr, idx, lo, hi = model.table()
        members = None
    elif isinstance(model, SetValuedTransitions):
        ptr, lo, member_ptr, states = model.table()
        hi, idx = lo, np.arange(lo.size)
        members = np.split(states, member_ptr[1:-1])
    else:
        raise TypeError(
            "a finite model must be MarkovTransitions, IntervalTransitions or "
            f"SetValuedTransitions, not {type(model).__name__}"
        )
    for k in range(len(ptr) - 1):
        at = np.arange(ptr[k], ptr[k + 1])
        at = at[hi[at] > 0]
        if at.size:
            cells = None if members is None else [members[c] for c in at]
            law = _Law(idx[at], lo[at], np.minimum(hi[at], 1.0), cells)
            out[divmod(k, model.n_inputs)] = law
    return out


#: most vertices of one set of laws of the real system
_VERTICES = 4096


def _vertices(law: _Law) -> list:
    """The laws of the real system that an opponent may pick from the set ``law``: its vertices are
    among them, and the worst law is a vertex (``R-0244``, item 6)."""
    if law.members is not None:  # each cluster puts its mass on one of its states
        if np.prod([float(len(m)) for m in law.members]) > _VERTICES:
            raise ValueError(f"too many combinations of states in the clusters of a law: {_SMALL}")
        picks = np.array(list(itertools.product(*law.members)), int)
        rows = np.zeros((len(picks), law.reach.size))
        for j, mass in enumerate(law.lo):
            rows[np.arange(len(picks)), np.searchsorted(law.reach, picks[:, j])] += mass
        idx = law.reach
    elif np.array_equal(law.lo, law.hi):
        return [law]
    else:  # all coordinates at a bound, except at most one
        lo, hi, idx = law.lo, law.hi, law.idx
        free = np.flatnonzero(hi > lo)
        if free.size * 2.0 ** (free.size - 1) > _VERTICES:
            raise ValueError(
                f"{free.size} next states with a range of probabilities are too many: {_SMALL}"
            )
        rows = []
        for j in free:
            others = free[free != j]
            up = np.array(list(itertools.product((False, True), repeat=others.size)), bool)
            p = np.tile(lo, (len(up), 1))
            p[:, others] = np.where(up, hi[others], lo[others])
            p[:, j] = 0.0
            p[:, j] = 1.0 - p.sum(axis=1)
            room = 2 * SUM_TOLERANCE  # the bounds of a model may miss the sum 1 by this much
            fits = (p[:, j] >= lo[j] - room) & (p[:, j] <= hi[j] + room)
            rows.append(np.maximum(p[fits], 0.0))
        rows = np.concatenate(rows)
        if not len(rows):
            raise ValueError("a range of probabilities of the real system allows no law")
    _, first = np.unique(np.round(rows, 14), axis=0, return_index=True)
    out = []
    for p in rows[np.sort(first)]:
        at = p > 0
        q = p[at] / p[at].sum()
        out.append(_Law(idx[at], q, q))
    return out


#: most variables of one call of the solver; many small programs are solved as one
_CHUNK = 40_000
#: most numbers in one table (notes x states x states) that is kept in memory
_TABLE = 50_000_000


def _solve_block(block):
    """The programs of ``block`` as one linear program: ``[(W, g)]`` with the joint law and the
    prices ``g`` of the targets. The costs of each program are moved and scaled to [0, 1] first,
    because the tolerance of the solver is an absolute one."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    cost, eq_i, eq_j, eq_b, ub_i, ub_j, ub_v, ub_b, where = [], [], [], [], [], [], [], [], []
    n, r_eq, r_ub = 0, 0, 0
    scales = [float(np.ptp(q[1])) or 1.0 for q in block]
    for (p, C, lo, hi), scale in zip(block, scales):
        k, m = C.shape
        var = n + np.arange(k * m).reshape(k, m)
        cost.append((C.ravel() - C.min()) / scale)
        eq_i.append(r_eq + np.repeat(np.arange(k), m))
        eq_j.append(var.ravel())
        eq_b.append(p)
        fixed = np.array_equal(lo, hi)
        columns = np.tile(np.arange(m), k)
        if fixed:
            eq_i.append(r_eq + k + columns)
            eq_j.append(var.ravel())
            eq_b.append(lo)
        else:
            for s, sign, b in ((0, 1.0, hi), (m, -1.0, -lo)):
                ub_i.append(r_ub + s + columns)
                ub_j.append(var.ravel())
                ub_v.append(np.full(k * m, sign))
                ub_b.append(b)
        where.append((n, r_eq + k, r_ub, fixed))
        n, r_eq, r_ub = n + k * m, r_eq + k + m * fixed, r_ub + 2 * m * (not fixed)
    eq_i, eq_j = np.concatenate(eq_i), np.concatenate(eq_j)
    kw = {
        "A_eq": csr_matrix((np.ones(eq_i.size), (eq_i, eq_j)), (r_eq, n)),
        "b_eq": np.concatenate(eq_b),
    }
    if r_ub:
        entries = (np.concatenate(ub_v), (np.concatenate(ub_i), np.concatenate(ub_j)))
        kw |= {"A_ub": csr_matrix(entries, (r_ub, n)), "b_ub": np.concatenate(ub_b)}
    for options in ({}, {"presolve": False}):  # the presolve can stop without an answer
        res = linprog(np.concatenate(cost), method="highs", options=options, **kw)
        if res.status == 0:
            break
    else:
        raise RuntimeError(f"the solver found no joint law: {res.message}")
    out = []
    for (_, C, _, _), scale, (at, row_eq, row_ub, fixed) in zip(block, scales, where):
        k, m = C.shape
        if fixed:
            g = res.eqlin.marginals[row_eq : row_eq + m]
        else:
            y = res.ineqlin.marginals[row_ub : row_ub + 2 * m]
            g = y[:m] - y[m:]
        out.append((res.x[at : at + k * m].reshape(k, m), g * scale))
    return out


def _repair(p, C, lo, hi, W, g):
    """``(upper, lower, W, rest)``: bounds on the smallest mean cost that hold however accurate
    the solver was. ``W`` is cut until it fits below both laws and can be completed to a joint
    law; the mass ``rest`` that is then missing is charged the largest cost. The prices ``g``
    with the best prices of the rows bound the cost from below (linear programming duality)."""
    W = np.maximum(W, 0.0)
    for axis, room in ((1, p), (0, hi)):
        have = W.sum(axis=axis)
        cut = np.divide(room, have, out=np.ones_like(have), where=have > room)
        W = W * (cut[:, None] if axis else cut)
    rest = max(1.0 - W.sum(), float(np.maximum(lo - W.sum(axis=0), 0).sum()), 0.0)
    upper = float((W * C).sum() + rest * C.max())
    f = (C - g).min(axis=1)
    lower = float(p @ f + np.maximum(g, 0) @ lo - np.maximum(-g, 0) @ hi)
    return max(upper, lower), lower, W, rest


_SMALL = (
    "this computation is for small models; give one start, fewer steps or fewer sizes of the gap"
)


def _check_budget(needed, budget):
    if needed > budget:
        raise ValueError(
            f"{needed} linear programs or more are needed, more than the {budget} that "
            f"max_programs still allows: {_SMALL}"
        )


def _models(concrete) -> tuple:
    models = (concrete,) if hasattr(concrete, "n_states") else tuple(concrete)
    if not models:
        raise TypeError("the concrete model is missing")
    for m in models:
        if not isinstance(m, (MarkovTransitions, IntervalTransitions, SetValuedTransitions)):
            raise TypeError(f"the concrete system must be a finite model, not {type(m).__name__}")
    return models


@dataclass(frozen=True, eq=False)
class _Game:
    """The data of the game between two finite models, one way."""

    concrete: dict  # per state and input the laws that the opponent picks from
    abstract: dict
    inputs_c: list  # enabled inputs per state
    inputs_a: list
    shape: tuple

    @classmethod
    def of(cls, concrete, abstract, gap):
        models = _models(concrete)
        masks = [np.asarray(m.enabled_mask, bool) for m in models]
        if any(m.shape != masks[0].shape or np.any(m != masks[0]) for m in masks):
            raise ValueError("all concrete models need the same states and enabled inputs")
        shape = (models[0].n_states, abstract.n_states)
        if gap.shape != shape:
            raise ValueError(f"gap must have the shape {shape}: concrete, then abstract states")
        laws = {}
        for m in models:
            for key, law in _laws(m).items():
                laws.setdefault(key, []).extend(_vertices(law))
        return cls(
            laws,
            _laws(abstract),
            [np.flatnonzero(row) for row in masks[0]],
            [np.flatnonzero(row) for row in np.asarray(abstract.enabled_mask, bool)],
            shape,
        )

    def reached(self, tracker, start, horizon, budget) -> tuple:
        """``(situations, programs)``: per step before the end the ``(note, c, a)`` that can occur,
        and how many linear programs they need at most. Stops with ValueError as soon as this is
        more than ``budget``, or when the tables would not fit into memory."""
        nc, na = self.shape
        size = tracker.final.size * nc * na
        if size > _TABLE:
            raise ValueError(
                f"{size} situations per step are too many ({tracker.final.size} notes for {nc} x "
                f"{na} states): {_SMALL}"
            )
        laws = [sum(len(self.concrete[c, u]) for u in us) for c, us in enumerate(self.inputs_c)]
        work = np.outer(laws, [len(u) for u in self.inputs_a])
        step_c, step_a = np.zeros((nc, nc), int), np.zeros((na, na), int)
        for (c, _), laws in self.concrete.items():
            for law in laws:
                step_c[c, law.reach] = 1
        for (a, _), law in self.abstract.items():
            step_a[a, law.reach] = 1
        c, a = np.nonzero(start)
        now = (tracker.start[c, a], c, a)
        out, needed = [], 0
        for k in range(horizon):
            if k:
                seen = np.zeros((tracker.final.size, nc, na), bool)
                fresh = 0
                for m in np.unique(now[0]):
                    here = np.zeros((nc, na), int)
                    here[now[1][now[0] == m], now[2][now[0] == m]] = 1
                    c, a = np.nonzero(step_c.T @ here @ step_a)
                    to = tracker.move[m, c, a]
                    new = ~seen[to, c, a]
                    seen[to, c, a] = True
                    fresh += int(work[c, a][new].sum())
                    _check_budget(needed + fresh, budget)
                now = np.nonzero(seen)
            for q, name, inputs in (
                (now[1], "concrete", self.inputs_c),
                (now[2], "abstract", self.inputs_a),
            ):
                for state in np.unique(q):
                    if not len(inputs[state]):
                        raise ValueError(
                            f"the {name} state {state} has no enabled input but the run can reach "
                            "it before its end; let such a state go to itself under some input"
                        )
            needed += int(work[now[1], now[2]].sum())
            _check_budget(needed, budget)
            out.append(now)
        return out, needed

    def solve(self, tracker, reached, sides=None):
        """The recursion of R-0242, backwards: ``(values, error, side values)``.

        ``values (note, c, a)`` are upper bounds, at most ``error`` above the exact ones.
        ``sides (s, note)``: more final costs, followed under the answers and joint laws that the
        recursion picks for its own cost, against the worst inputs for each of them."""
        shape = (tracker.final.size, *self.shape)
        stage = 0.0 if tracker.stage is None else tracker.stage
        V = tracker.final[:, None, None] + np.broadcast_to(stage, self.shape)
        sides = np.zeros((0, shape[0])) if sides is None else np.asarray(sides, float)
        S = np.broadcast_to(sides[:, :, None, None], (len(sides), *shape))
        error = 0.0
        for asked in reversed(reached):
            answers, gap = self._step(tracker.move, asked, V, S)
            V, S = np.zeros(shape), np.zeros((len(sides), *shape))
            for (m, c, a, _), (value, side) in answers.items():  # the worst abstract input
                V[m, c, a] = max(V[m, c, a], value)
                S[:, m, c, a] = np.maximum(S[:, m, c, a], side)
            V, error = V + stage, error + gap
        return V, error, S

    def _step(self, move, asked, V, S):
        """One step: per note, pair of states and abstract input the best answer, as ``(value,
        side values)``, and the largest gap between the two bounds of a program. The programs are
        built and solved in blocks, so only a few of their tables are kept at a time."""
        worst, waiting, size, gap = {}, [], 0, 0.0

        def note(key, value, side):  # the worst disturbance
            if key in worst:
                value, side = max(value, worst[key][0]), np.maximum(side, worst[key][1])
            worst[key] = (value, side)

        def flush():
            largest = 0.0
            programs = [w[1] for w in waiting]
            for (key, q, flat, F), solution in zip(waiting, _solve_block(programs)):
                up, low, W, rest = _repair(*q, *solution)
                side = (F * W).sum(axis=(1, 2)) + rest * F.max(axis=(1, 2), initial=0.0)
                largest = max(largest, up - low if flat is None else 0.0)
                note(key, up if flat is None else flat, side)
            waiting.clear()
            return largest

        c_all, a_all = np.ogrid[: self.shape[0], : self.shape[1]]
        last = None
        for m, c, a in zip(*asked):
            if m != last:
                prices, extra = V[move[m], c_all, a_all], S[:, move[m], c_all, a_all]
                last = m
            for u_a, u in itertools.product(self.inputs_a[a], self.inputs_c[c]):
                law, key = self.abstract[a, u_a], (m, c, a, u_a, u)
                for real in self.concrete[c, u]:
                    flat = None
                    C, states = law.columns(real.idx, prices)
                    if np.ptp(C) == 0:  # every joint law is best
                        flat = C.max()
                        if not len(S):
                            note(key, flat, np.zeros(0))
                            continue
                        C, states = law.columns(real.idx, prices, extra.sum(axis=0))
                    if waiting and size + C.size > _CHUNK:
                        gap, size = max(gap, flush()), 0
                    F = extra[:, real.idx[:, None], states]
                    waiting.append((key, (real.lo, C, law.lo, law.hi), flat, F))
                    size += C.size
        if waiting:
            gap = max(gap, flush())
        best = {}
        for key, (value, side) in worst.items():  # the best answer
            if key[:4] not in best or value < best[key[:4]][0]:
                best[key[:4]] = (value, side)
        return best, gap


def _prepare(concrete, abstract, gap, horizon):
    gap = np.asarray(gap, float)
    if gap.ndim != 2 or np.any(np.isnan(gap)) or np.any(gap < 0):
        raise ValueError("gap must be a table of numbers >= 0")
    return _Game.of(concrete, abstract, gap), gap, _check_horizon(horizon, none_ok=False)


def _start_mask(start, shape) -> np.ndarray:
    mask = np.zeros(shape, bool)
    if start is None:
        mask[:] = True
        return mask
    c, a = start
    if not (0 <= c < shape[0] and 0 <= a < shape[1]):
        raise ValueError("start must be a pair (concrete state, abstract state)")
    mask[c, a] = True
    return mask


def _solve(game, tracker, start, reached, sides=None):
    V, error, S = game.solve(tracker, reached, sides)
    c, a = np.nonzero(start)
    m = tracker.start[c, a]
    value = np.full(game.shape, np.nan)
    value[c, a] = V[m, c, a]
    return value, error, S[:, m, c, a]


_GAME_SOURCES = (
    Citation(
        "backhoffveraguas2017causal",
        "eq. (5.1), Prop. 5.2 (the recursion without inputs, any cost of two runs)",
    ),
    Citation(
        "dealfaro2008game",
        "eq. (3.8) (the order of the choices; randomised moves, no time limit)",
    ),
)
_PROOF = "solved exactly, backwards over the steps, by linear programs"


@dataclass(frozen=True, eq=False)
class FiniteDistance:
    """The distance between two finite models for every pair of starts.

    ``values[c, a]`` is a proven upper bound (up to the rounding of sums), at most ``error`` above
    the exact number; NaN for a pair of starts that was not asked for."""

    values: np.ndarray
    error: float
    cost: RunCost
    horizon: int
    direction: str = "one_way"
    between: ComparedSystems | None = field(default=None, repr=False)

    def guarantee(self, c: int, a: int) -> Guarantee:
        """The guarantee for the concrete start ``c`` and the abstract start ``a``."""
        value = float(self.values[c, a])
        if np.isnan(value):
            raise ValueError("this pair of starts was not asked for")
        pair = self.between and replace(self.between, start=(int(c), int(a)))
        low = max(0.0, value - self.error)
        claim = RandomDistance(
            self.cost, self.horizon, value, low, self.direction, _PROOF, between=pair
        )
        return Guarantee(
            claim,
            sources=_GAME_SOURCES,
            results=_results(self.between),
            note=f"concrete start {int(c)}, abstract start {int(a)}",
        )


def random_distance(
    concrete,
    abstract,
    gap,
    horizon: int,
    cost: RunCost | None = None,
    *,
    start=None,
    both_ways: bool = False,
    max_programs: int = 200_000,
) -> FiniteDistance:
    """The distance between two small finite models over ``horizon`` steps (module docstring;
    `R-0242`), for all pairs of starts or the pair ``start = (c, a)``.

    - ``concrete``: :class:`~ddma.core.MarkovTransitions`, or a list of them, one per value of the
      disturbance, with the same states and enabled inputs. A model with sets of probabilities
      (:class:`~ddma.core.IntervalTransitions`, :class:`~ddma.core.SetValuedTransitions`) is
      possible too: then an opponent picks the worst law of the set in each step, knowing the
      past and the input (`R-0244`).
    - ``abstract``: :class:`~ddma.core.MarkovTransitions`,
      :class:`~ddma.core.IntervalTransitions` or :class:`~ddma.core.SetValuedTransitions`.
    - ``gap``: the table ``gap[c, a]`` of the gaps between the outputs (:func:`output_gaps`).
    - ``cost``: what a pair of runs costs, default :class:`LargestGap`.
    - ``both_ways``: the larger of this number and the one with the systems exchanged. Both models
      then need exact probabilities and no disturbance.
    - ``max_programs``: refuse a problem that needs more linear programs than this in total.

    Every state that a run can reach before its end needs an enabled input. The controller's
    answers are not randomised: a randomised answer that is drawn together with the next states
    could give a smaller number. Needs SciPy."""
    game, gap, horizon = _prepare(concrete, abstract, gap, horizon)
    cost = LargestGap() if cost is None else cost
    mask = _start_mask(start, gap.shape)
    tracker = cost.tracker(gap)
    reached, used = game.reached(tracker, mask, horizon, max_programs)
    if both_ways:
        back = _Game.of(abstract, _exchangeable(concrete, abstract), gap.T)
        turned = cost.tracker(gap.T)
        reached_back, _ = back.reached(turned, mask.T, horizon, max_programs - used)
    values, error, _ = _solve(game, tracker, mask, reached)
    if both_ways:
        other, e, _ = _solve(back, turned, mask.T, reached_back)
        values, error = np.maximum(values, other.T), max(error, e)
    between = ComparedSystems(_models(concrete), abstract, gap=gap)
    direction = "both_ways" if both_ways else "one_way"
    return FiniteDistance(values, float(error), cost, horizon, direction, between)


def _results(between) -> tuple:
    """Sets of laws on the real side rest on R-0244 too."""
    exact = between is None or all(isinstance(m, MarkovTransitions) for m in between.concrete)
    return ("R-0242",) if exact else ("R-0242", "R-0244")


def _exchangeable(concrete, abstract):
    """The concrete model as one model, if the two systems can change places."""
    models = _models(concrete)
    if len(models) != 1 or not all(isinstance(m, MarkovTransitions) for m in (*models, abstract)):
        raise TypeError(
            "both ways needs two models with exact probabilities and no disturbance, so that each "
            "can take the place of the other"
        )
    return models[0]


def gap_chances(
    concrete,
    abstract,
    gap,
    horizon: int,
    start,
    epsilons: Sequence[float] | None = None,
    *,
    shared: bool = False,
    max_programs: int = 200_000,
) -> Guarantee:
    """The chance that the gap is ever above each of ``epsilons`` within ``horizon`` steps from
    the pair ``start = (c, a)``: a guarantee with the claim :class:`GapChances`. Default
    ``epsilons``: 0 and every finite value in ``gap``.

    By default every entry is the smallest chance possible, with its own best way of running the
    systems together. With ``shared=True`` one way serves all entries, the one that is best for the
    average of the largest gap. The entries are then valid together and may be added up
    (:meth:`GapChances.average_bound`), but each may be larger than its smallest value. The other
    arguments are those of :func:`random_distance`."""
    game, gap, horizon = _prepare(concrete, abstract, gap, horizon)
    mask = _start_mask(start, gap.shape)
    if start is None:
        raise ValueError("give one start (concrete state, abstract state)")
    if epsilons is None:
        epsilons = np.append(gap[np.isfinite(gap)], 0.0)
    eps = np.unique(np.asarray(epsilons, float))
    if shared:
        tracker = LargestGap().tracker(gap)
        sides = tracker.final[None, :] > eps[:, None]
        if sides.size * gap.size > _TABLE:
            raise ValueError(f"too many sizes of the gap for tables in memory: {_SMALL}")
        reached, _ = game.reached(tracker, mask, horizon, max_programs)
        chances = _solve(game, tracker, mask, reached, sides)[2][:, 0]
    else:
        games = []
        for e in eps:  # all sizes together may use max_programs, checked before any is solved
            tracker = GapAbove(e).tracker(gap)
            reached, used = game.reached(tracker, mask, horizon, max_programs)
            max_programs -= used
            games.append((tracker, reached))
        chances = [_solve(game, t, mask, reached)[0][tuple(start)] for t, reached in games]
    pair = ComparedSystems(_models(concrete), abstract, (int(start[0]), int(start[1])), gap)
    values = tuple(np.clip(chances, 0.0, 1.0))
    claim = GapChances(tuple(eps), values, horizon, shared, between=pair)
    return Guarantee(
        claim,
        sources=_GAME_SOURCES,
        results=_results(pair),
        note=f"concrete start {int(start[0])}, abstract start {int(start[1])}",
    )
