"""Distances between random systems along a chain: real system, model, smaller model (core part 15;
``R-0244``, new, unpublished; elementary).

If a real system is close to a model, and the model to a smaller model, the real system is close to
the smaller model, and the two distances (:mod:`ddma.core.relation.run_distance`) add up:

.. math:: D_{ca} \\le D_{cb} + D_{ba} .

For the chance of a gap above a limit the limits add up too: a gap above
:math:`\\varepsilon_1 + \\varepsilon_2` between the ends of the chain needs a gap above
:math:`\\varepsilon_1` in the first step or one above :math:`\\varepsilon_2` in the second.

Known before: for the chance of a gap between three systems that run together already,
`lavaei2020compositional`, Prop. 3.6; for errors per step `haesaert2017verification`, Thm. 5; the
triangle inequality of single distances `dealfaro2008game`, Thm. 3.6, and `zurek2026game`, Thm. 5.2.

What this module has:

- :func:`chain_distances`: the distance between the ends of a chain. It refuses to go on when the
  two steps do not provably speak about the same middle system;
- :func:`convert_distance`: from one cost to another (``R-0243``, item 4; ``R-0244``, item 7);
- :class:`ChainedRun`: the controller of the real system behind a chain of
  :class:`~ddma.core.GaussianPair`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..guarantee.abstractions import ChainError, _differences
from ..guarantee.guarantees import Assumption, Citation, Guarantee
from .metrics import Metric
from .relations import Distance, Equal
from .run_distance import (
    _NO_AVERAGE,
    _STUCK,
    ComparedSystems,
    GapAbove,
    GapChances,
    LargestGap,
    Mismatch,
    RandomDistance,
    SumOfGaps,
)

__all__ = ["ChainedRun", "chain_distances", "convert_distance"]

RESULT = "R-0244"
_KNOWN = (GapAbove, Mismatch, LargestGap, SumOfGaps)
_SOURCES = (
    Citation("lavaei2020compositional", "Prop. 3.6 (chances of a gap, two steps)"),
    Citation("dealfaro2008game", "Thm. 3.6 (triangle inequality, one cost)"),
)


def _claim(distance, kinds=(RandomDistance, GapChances)):
    if not isinstance(distance, Guarantee) or not isinstance(distance.claim, kinds):
        names = " or ".join(k.__name__ for k in kinds)
        raise TypeError(f"a distance must be a guarantee with the claim {names}")
    return distance.claim


def _check_middle(first, second):
    """The middle system of the two pairs of systems is provably one (``R-0244``, (M))."""
    real = second.concrete if isinstance(second.concrete, tuple) else (second.concrete,)
    different = [_differences(first.abstract, m) for m in real]
    if all(different):
        raise ChainError(
            "the model of the first distance must be the real system of the second one, but they "
            f"differ in: {', '.join(different[0])} (functions and noise laws are compared as "
            "objects: use one record for both)"
        )
    laws = getattr(first.abstract, "stochastic_transitions", None)
    if laws is not None and not second.every_law and not getattr(laws(), "one_law", False):
        raise ChainError(
            "the middle model allows several laws per state and input, and no relation of ddma "
            "answers for all of them; random_distance does, for finite models"
        )
    b, b2 = first.start[1], second.start[0]
    if b is not None and b2 is not None and not np.array_equal(b, b2):
        raise ChainError(
            f"the middle system starts at {b} in the first distance and at {b2} in the second"
        )


def _up(a, b):
    """``a + b`` for sizes of gaps, never below the true sum: the next number up where the sum was
    rounded down (the rounding error of a sum is computed exactly, Knuth's two-sum)."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    total = a + b
    with np.errstate(invalid="ignore"):
        part = total - a
        lost = (a - (total - part)) + (b - part)
    return np.where(lost > 0, np.nextafter(total, np.inf), total)


def _join_gap(g1, g2):
    """How the gap between the ends of the chain is measured."""
    if g1 is None or g2 is None:  # equal outputs: the other step decides
        other = g1 if g2 is None else g2
        if isinstance(other, np.ndarray):
            raise ChainError("one gap is read from a table, the other from the outputs")
        return other
    if isinstance(g1, np.ndarray) and isinstance(g2, np.ndarray):
        return np.min(_up(g1[:, :, None], g2[None, :, :]), axis=1)
    if not (isinstance(g1, Metric) and isinstance(g2, Metric)):
        raise ChainError("one gap is read from a table, the other from the outputs")
    if g1 != g2:
        raise ChainError(f"the gaps are measured in different ways: {g1} and {g2}")
    if not g1.triangle:
        raise ChainError("gaps add up only for a distance with the triangle inequality")
    return g1


def _match(gap):
    if gap is None:
        return Equal()
    return None if isinstance(gap, np.ndarray) else Distance(metric=gap)


def _is_known(cost) -> bool:
    """One of ddma's costs; a subclass may count something else."""
    return type(cost) in _KNOWN


def _limit(cost) -> float | None:
    """The size of the gap whose chance the cost asks for; None for an average."""
    if type(cost) is GapAbove:
        return cost.epsilon
    return 0.0 if type(cost) is Mismatch else None


def _add_costs(c1, c2, gap):
    """The cost of the chain for the costs of the two steps."""
    e1, e2 = _limit(c1), _limit(c2)
    if e1 is not None and e2 is not None:
        if isinstance(c1, Mismatch) and isinstance(c2, Mismatch):
            return Mismatch(_match(gap))
        return GapAbove(float(_up(e1, e2)), _match(gap))
    if type(c1) is type(c2) and type(c1) in (LargestGap, SumOfGaps):
        return c1
    if not _is_known(c1) and hasattr(c1, "then"):
        return c1.then(c2)
    raise ChainError(
        f"no rule adds the costs {type(c1).__name__} and {type(c2).__name__}: bring both to one "
        "cost with convert_distance. A cost of your own needs a method then(other)"
    )


def _ends(c1, c2) -> str:
    """When a run of the chain ends early. The first step may end where the middle system does. If
    the second step already counts these runs as failed, they do not end the chain (``R-0340``,
    item 3)."""
    if c1.until == _STUCK and c2.between.counts_ends:
        return c2.until
    if not c1.until and c2.until == _STUCK:  # "the abstraction" is the last model of the chain
        return c2.until
    parts = []
    if c1.until:
        parts.append(f"between the real and the middle system: {c1.until}")
    if c2.until:
        parts.append(f"between the middle system and the model: {c2.until}")
    return "; ".join(parts)


def _table(claim) -> GapChances:
    if isinstance(claim, GapChances):
        return claim
    limit = _limit(claim.cost)
    if limit is None:
        raise ChainError("a table of chances and an average do not add up; see convert_distance")
    return GapChances(
        (limit,), (min(claim.value, 1.0),), claim.horizon, True, claim.direction, claim.until,
        claim.between,
    )  # fmt: skip


def _add_tables(t1, t2) -> tuple:
    """The smallest sum of chances over all ways to split each size of the gap."""
    e = _up(np.array(t1.epsilons)[:, None], np.array(t2.epsilons)[None, :]).ravel()
    p = np.minimum(np.add.outer(t1.chances, t2.chances).ravel(), 1.0)
    order = np.lexsort((p, e))
    e, p = e[order], np.minimum.accumulate(p[order])
    keep = np.r_[True, (np.diff(p) < 0) & (np.diff(e) > 0)]
    return tuple(e[keep].tolist()), tuple(p[keep].tolist())


def _chain(first: Guarantee, second: Guarantee) -> Guarantee:
    c1, c2 = _claim(first), _claim(second)
    if c1.between is None or c2.between is None:
        raise ChainError(
            "a distance that does not say which two systems it compares can't be chained (between)"
        )
    p1, p2 = c1.between, c2.between
    _check_middle(p1, p2)
    gap = _join_gap(p1.gap, p2.gap)
    until = _ends(c1, c2)
    horizons = [c.horizon for c in (c1, c2) if c.horizon is not None]
    horizon = min(horizons, default=None)
    both = c1.direction == c2.direction == "both_ways"
    direction = "both_ways" if both else "one_way"
    counts = p1.counts_ends and (not c1.until or (c1.until == _STUCK and p2.counts_ends))
    pair = ComparedSystems(
        p1.concrete,
        p2.abstract,
        (p1.start[0], p2.start[1]),
        gap,
        p1.every_law,
        counts,
        p1.ends_in_number,
    )
    if isinstance(c1, GapChances) or isinstance(c2, GapChances):
        t1, t2 = _table(c1), _table(c2)
        epsilons, chances = _add_tables(t1, t2)
        claim = GapChances(
            epsilons, chances, horizon, t1.shared and t2.shared, direction, until, pair
        )
        note = "for each size of the gap the best split between the two steps"
    else:
        own = not (_is_known(c1.cost) and _is_known(c2.cost))
        cost = _add_costs(c1.cost, c2.cost, gap)
        if own and (c1.until or c2.until or c1.horizon != c2.horizon):
            raise ChainError(
                "for a cost of your own both distances must have the same number of steps and no "
                "early end"
            )
        value = c1.value + c2.value
        if isinstance(cost, (GapAbove, Mismatch)):
            value = min(value, 1.0)
        claim = RandomDistance(
            cost, horizon, value, direction=direction, proof="the sum of two distances",
            until=until, between=pair,
        )  # fmt: skip
        note = f"{c1.value:g} + {c2.value:g}"
    if p1.start[1] is None or p2.start[0] is None:
        note += "; for first states that the two steps link through one state of the middle system"
    return Guarantee(
        claim, depends_on=(first, second), sources=_SOURCES, results=(RESULT, "R-0242"), note=note
    )


def chain_distances(*distances: Guarantee) -> Guarantee:
    """The distance between the first real system and the last model of a chain (``R-0244``).

    ``distances``: two or more guarantees with the claim :class:`~ddma.core.RandomDistance` or
    :class:`~ddma.core.GapChances`, in order: real system to model, this model to a smaller one, and
    so on. The result depends on all of them.

    - Averages (:class:`~ddma.core.LargestGap`, :class:`~ddma.core.SumOfGaps`) add up.
    - Chances (:class:`~ddma.core.GapAbove`, :class:`~ddma.core.Mismatch`) add up, and so do their
      sizes :math:`\\varepsilon` of the gap.
    - For a table of chances each size of the gap is split in the best way. The entries of the
      result share one way of running the systems together if those of both tables do.
    - A cost of your own needs a method ``then(other)`` that returns a cost of the whole chain
      which is never above the sum of the two.

    The chain holds for the smaller number of steps, and both ways only if every step does. If a
    step counts only until a run ends (``until``), so does the chain. To carry a goal over
    (:func:`~ddma.core.carry_probability`) ``real_end`` then has to cover every end that is not one
    of the last model, also those of the systems in the middle.

    **One middle system.** The model of each distance must be the real system of the next one, with
    the same first state; :class:`~ddma.core.ChainError` otherwise. Use one record for both. A
    middle model with sets of probabilities is the real system of the next step with the *whole*
    sets (:func:`~ddma.core.random_distance` accepts them).

    **Through a grid model.** The first step is ``relation_distance(..., points=norm)``, the second
    :func:`~ddma.core.random_distance` from the model in its ``claim.between.abstract`` to the
    smaller one (``R-0340``). Runs that leave the grid are then part of the number, and the chain
    ends early only where the last model does.

    Gaps read from tables: the table of the chain, ``claim.between.gap``, is the smallest sum over
    the states of the middle system. If the tables hold distances between outputs, it is
    never below the distance between the outputs of the two ends, so the claim holds for that one.

    The sum can be larger than a distance between the ends that is computed directly, and for two
    relations with an error per step it is better to :func:`~ddma.core.compose` them first and then
    read one distance."""
    if len(distances) < 2:
        raise TypeError("a chain needs at least two distances")
    out = distances[0]
    for d in distances[1:]:
        out = _chain(out, d)
    return out


def convert_distance(distance: Guarantee, cost, *, largest: float | None = None) -> Guarantee:
    """The same two systems with another cost, without a new computation (``R-0243``, item 4;
    ``R-0244``, item 7). With :math:`G` the largest gap of a run of :math:`N` steps:

    - an average becomes a chance: :math:`\\Pr[G > \\varepsilon] \\le D / \\varepsilon`;
    - a chance becomes an average: :math:`D \\le \\varepsilon + (B - \\varepsilon)
      \\Pr[G > \\varepsilon]`, if no gap can exceed :math:`B` (``largest``; checked against a table
      of gaps, else an assumption of the result);
    - the average largest gap is at most the average sum of the gaps, and this one at most
      :math:`N + 1` times the average largest gap;
    - the chance of a larger gap is at most that of a smaller one.

    ``cost``: a :class:`~ddma.core.GapAbove`, :class:`~ddma.core.LargestGap` or
    :class:`~ddma.core.SumOfGaps`. The results are bounds and often much larger than the distance
    computed for that cost."""
    claim = _claim(distance, (RandomDistance,))
    if largest is not None and not 0 <= largest < np.inf:
        raise ValueError("largest must be a finite number >= 0")
    if not (_is_known(claim.cost) and _is_known(cost)):
        raise TypeError("only GapAbove, Mismatch, LargestGap and SumOfGaps are converted")
    if isinstance(cost, Mismatch):
        raise TypeError("a chance that outputs ever differ can't be read from another cost")
    old, new = _limit(claim.cost), _limit(cost)
    match = None if old is None else claim.cost.match
    if match is None and claim.between is not None:
        match = _match(claim.between.gap)
    if new is not None:
        if cost.match is not None and cost.match != match:
            raise ValueError("the gap of the new cost is measured in another way")
        cost = GapAbove(new, match)
    value, assumed = claim.value, ()
    if old is not None and new is not None:
        if new < old:
            raise ValueError(f"the distance says nothing about gaps between {new:g} and {old:g}")
        note = "a larger gap is less likely"
    elif new is not None:
        if new == 0:
            raise ValueError("an average gives a chance only for a gap above a number > 0")
        value, note = min(1.0, value / new), f"average divided by {new:g}"
    else:
        note = "between the largest gap and the sum of the gaps"
        if old is not None:
            if claim.between is not None and claim.between.ends_in_number:
                raise ValueError(_NO_AVERAGE)
            if largest is None:
                raise ValueError("give largest: a number that no gap can exceed")
            table = None if claim.between is None else claim.between.gap
            if not isinstance(table, np.ndarray):
                text = f"no gap between the outputs exceeds {largest:g}"
                assumed = (Assumption("largest_gap", text, certified=False),)
            elif table.max(initial=0.0) > largest:
                raise ValueError(f"largest is too small: the table has a gap of {table.max():g}")
            low = min(old, largest)
            value = low + (largest - low) * value
            note = f"gaps of at most {largest:g}"
        if isinstance(cost, SumOfGaps) and not isinstance(claim.cost, SumOfGaps):
            if claim.horizon is None:
                raise ValueError("the sum of the gaps needs a number of steps")
            value *= claim.horizon + 1
    new_claim = replace(
        claim, cost=cost, value=float(value), lower=0.0, proof="converted from another cost"
    )
    return Guarantee(
        new_claim, assumptions=assumed, depends_on=(distance,), results=("R-0243", RESULT),
        note=note,
        sources=(Citation("gibbs2002choosing", "Thm. 2 and its proof (one law each)"),),
    )  # fmt: skip


class ChainedRun:
    """The controller of the real system behind a chain of :class:`~ddma.core.GaussianPair`, for one
    run (``R-0244``, item 5). It keeps the states of all models in mind and plays
    ``policy(t, xa)``, a controller of the last one.

    ``pairs``: the pairs in order; the model of each must be the real system of the next one, with
    the same first state. In each step call :meth:`input` with the state of the real system,
    apply the answer, then :meth:`observe` with its next state (and its disturbance).
    ``left_inputs`` becomes True once an answer was outside the input set of its system, also of one
    in the middle: from then on no bound of the chain counts for this run, and answers outside the
    input set of a middle system are moved into it."""

    def __init__(self, pairs: Sequence, policy, rng):
        pairs = tuple(pairs)
        if not pairs:
            raise TypeError("a chain needs at least one pair")
        for p, q in zip(pairs, pairs[1:]):
            _check_middle(p._between, q._between)
        self.pairs = pairs
        self.horizon = min(p.horizon for p in pairs)
        self._runs = [pairs[-1].controller(policy, rng)]
        for p in reversed(pairs[:-1]):
            self._runs.insert(0, p.controller(self._answer(self._runs[0]), rng))

    @staticmethod
    def _answer(run):
        def policy(t, x):
            u = run.input(x)
            if run.left_inputs:
                inputs = run.pair._c.inputs
                box = inputs if hasattr(inputs, "lo") else inputs.box_hull()
                u = np.clip(u, box.lo, box.hi)
                run._u = u  # what the system really gets
            return u

        return policy

    @property
    def left_inputs(self) -> bool:
        """Whether an answer was outside the input set of its system."""
        return any(r.left_inputs for r in self._runs)

    @property
    def model_state(self) -> np.ndarray:
        """The state of the last model."""
        return self._runs[-1].model_state

    def input(self, x) -> np.ndarray:
        """The input of the real system at the state ``x``."""
        if self._runs[0].t >= self.horizon:
            raise RuntimeError(f"the run has only {self.horizon} steps")
        return self._runs[0].input(x)

    def observe(self, x_next, w=None) -> np.ndarray:
        """Take in the next state of the real system (and the disturbance that acted). Returns the
        next state of the last model."""
        for run in self._runs:
            x_next, w = run.observe(x_next, w), None
        return x_next
