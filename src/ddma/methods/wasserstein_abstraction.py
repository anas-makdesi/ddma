"""Finite models of a system whose random noise has a law near a nominal one (Gracia, Boskos,
Laurenti and Mazo 2023, [gracia2023distributionally], and the extended journal version with
Lahijanian, [gracia2025efficient]).

The system is :math:`x^+ = f(x, u) + \\varsigma`. The law :math:`p` of the noise is not known, only
that it lies in a ball around a *nominal* law :math:`\\hat p`:

.. math:: \\mathcal W_s(p, \\hat p) \\le \\varepsilon, \\qquad
          \\mathcal W_s(p, \\hat p)^s = \\inf \\mathbb E \\|\\varsigma - \\hat\\varsigma\\|^s,

the infimum over all joint laws of :math:`\\varsigma \\sim p` and
:math:`\\hat\\varsigma \\sim \\hat p`. In words: the noise is turned into the
nominal one by moving probability mass, and the mean of (distance moved) to the power :math:`s` is
at most :math:`\\varepsilon^s`. A few measured noise values with a radius around them are such a
ball.

The idea of the source: build the interval model :math:`\\hat\\Gamma` of the nominal law, and then
let the adversary move mass between cells, where a move from cell :math:`j` to cell :math:`i` costs
the smallest distance between the two cells to the power :math:`s`:

.. math:: \\Gamma(q, p) = \\{\\gamma : \\mathcal T_c(\\hat\\gamma, \\gamma) \\le \\varepsilon^s
          \\text{ for some } \\hat\\gamma \\in \\hat\\Gamma(q, p)\\}, \\qquad
          c(j, i) = \\inf_{x \\in X_j,\\, y \\in X_i} \\|x - y\\|^s

([gracia2025efficient], Def. 5.1, eqs. (5.4), (5.5)). The law of the next cell lies in
:math:`\\Gamma(q, p)` for every noise law of the ball (Prop. 5.2).

- :class:`WassersteinBall`: the noise law of a :class:`~ddma.core.StochasticSystem` that is known up
  to such a ball; :class:`EmpiricalNoise`: the law that draws one of the given values;
- :func:`wasserstein_abstraction`: the finite model, with the relation that carries its bounds over
  to the system; use it with :func:`ddma.core.probability_bounds`;
- :class:`TransportTransitions`: the form of the model. Its lowest mean is the dual linear program
  of the source (Thm. 6.9), solved in finitely many steps without a solver.

**Read before use** (theory page ``R-0128``, with proofs and examples):

1. *Neighbouring cells.* Two cells that touch have the cost 0, so mass moves between them for free
   whatever the radius is. For :math:`\\varepsilon \\to 0` the :math:`N`-step bounds do not tend
   to those of the nominal model; the loss is about one cell in every direction, and only smaller
   cells reduce it. For a nominal law of measured values even that need not help, see the method
   page.
2. *No time limit.* The source iterates from below until the values stop changing. A value found
   that way is not a proven upper bound; ``horizon=None`` returns checked bounds (``R-0095``).
3. *What the upper bound is about.* :func:`~ddma.core.probability_bounds` bounds every controller
   from above; the source reports the largest probability of the one controller it found. For that
   number give the solvers of the model the ``policy``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.abstractions import Abstraction, Method
from ..core.finite import ExplicitTransitions, _use_cpp
from ..core.finite_stochastic import (
    SUM_TOLERANCE,
    IntervalTransitions,
    StochasticTransitions,
    _rows_of,
    _take,
)
from ..core.guarantees import Citation, Guarantee, RelationHolds
from ..core.noise import BoxProbability, BoxProbabilityRange, SampledNoise
from ..core.random_abstraction import (
    KIND,
    CellOrOutside,
    FiniteStochasticSystem,
    interval_abstraction,
)
from ..core.relations import CellInputs, Equal, Precision, Relation
from ..core.sets import Box, IndexSet
from ..core.stochastic import StochasticSystem
from ..core.systems import with_output

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "EmpiricalNoise",
    "TransportTransitions",
    "WassersteinBall",
    "wasserstein_abstraction",
]

GRACIA = "gracia2023distributionally"
JOURNAL = "gracia2025efficient"
RESULT = "R-0128"

#: gaps between cells are read smaller by this times the size of the grid, so that cells that touch
#: up to rounding have the cost 0
_SLACK = 1e-12
#: a budget missed by this much (relative) counts as met where that is the safe reading
_TOLERANCE = 1e-9
#: rounds of one search for the worst distribution, which ends by itself
_ROUNDS = 10_000


# ------------------------------------------------------------------ noise laws
class EmpiricalNoise:
    """The known law that draws each row of ``samples`` with the same probability :math:`1/N`.

    :class:`~ddma.core.SampledNoise` reads the same rows as draws from an *unknown* law and bounds
    that law with a confidence; here the rows are the law itself, so its box probabilities are
    plain fractions. It serves as the nominal law of a :class:`WassersteinBall`."""

    def __init__(self, samples):
        self._rows = SampledNoise(samples)  # checks them, and counts
        self.samples, self.support = self._rows.samples, None

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self._rows.dim

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` independent draws."""
        return self._rows.sample(rng, n)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: box probabilities and their ranges."""
        return (BoxProbability, BoxProbabilityRange)

    def box_probability(self, lo, hi, shift=None, scale=None) -> np.ndarray:
        """The fraction of the rows :math:`m + s \\odot \\varsigma` in each closed box, (K, J);
        ``shift`` :math:`m` is one row (K, n) per result row, or None for 0."""
        shift = np.zeros((1, self.dim)) if shift is None else shift
        return self._rows.counts(lo, hi, shift, shift, scale, scale)[0] / len(self.samples)

    def box_range(self, lo, hi, shift_lo, shift_hi, scale_lo=None, scale_hi=None, beta=None):
        """The fractions of the rows that land in the box for every, and for some, shift and scale
        ([gracia2025efficient], eq. (5.1), for one shift per box). ``beta`` is not used."""
        sure, possible = self._rows.counts(lo, hi, shift_lo, shift_hi, scale_lo, scale_hi)
        return sure / len(self.samples), possible / len(self.samples)

    def to_dict(self) -> dict:
        """Plain-data form (the number of rows, not the rows)."""
        return {**self._rows.to_dict(), "type": "empirical_noise"}


class WassersteinBall:
    """Noise whose law is only known to lie within ``radius`` of the law ``nominal``, in the
    Wasserstein distance of the given ``order`` :math:`s \\ge 1` with Euclidean distances
    ([gracia2025efficient], Assumption 3.1).

    Parameters
    ----------
    nominal : a law with box probabilities, or an array of noise values (one per row; also a
        :class:`~ddma.core.SampledNoise`), which gives their :class:`EmpiricalNoise`.
    radius : :math:`\\varepsilon \\ge 0`.
    support : a :class:`~ddma.core.Box` that surely contains the noise, or None when no such set is
        known. It must contain the nominal noise too.
    confidence : when the ball was built from data, the probability over the data that it contains
        the true law. ddma does not compute it; it is passed on to the guarantees.

    The law may differ from step to step and may depend on the state and input, as long as it
    stays in the ball and the noise is drawn anew at each step."""

    def __init__(self, nominal, radius, order=2, support=None, confidence: float = 1.0):
        if type(nominal) is SampledNoise:
            nominal = EmpiricalNoise(nominal.samples)
        elif not hasattr(nominal, "sample"):
            nominal = EmpiricalNoise(nominal)
        self.nominal, self.radius, self.order = nominal, float(radius), float(order)
        self.support, self.confidence = support, float(confidence)
        if not (np.isfinite(self.radius) and self.radius >= 0):
            raise ValueError("radius must be a finite number >= 0")
        if not (np.isfinite(self.order) and self.order >= 1):
            raise ValueError("order must be a finite number >= 1")
        if not 0 < self.confidence <= 1:
            raise ValueError("confidence must lie in (0, 1]")
        if support is not None and not (isinstance(support, Box) and support.dim == nominal.dim):
            raise ValueError("support must be a Box with the dimension of the noise")

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return int(self.nominal.dim)

    @property
    def budget(self) -> float:
        """:math:`\\varepsilon^s`, the largest mean of (distance moved) to the power :math:`s`;
        never 0 for a positive radius."""
        budget = self.radius**self.order
        return budget if budget > 0 or self.radius == 0 else float(np.nextafter(0, 1))

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: nothing, as no single law is known."""
        return ()

    def sample(self, rng, n: int) -> np.ndarray:
        """Refused: draws of one law would say nothing about the others. To simulate, build the
        system with one law of the ball, such as ``nominal``."""
        raise TypeError(
            "a WassersteinBall is a set of laws and cannot be sampled: build a system with one of "
            "them, for example ball.nominal"
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        inner = getattr(self.nominal, "to_dict", None)
        return {
            "type": "wasserstein_ball",
            "nominal": inner() if inner else type(self.nominal).__name__,
            "radius": self.radius,
            "order": self.order,
            "confidence": self.confidence,
        }


# ------------------------------------------------------------------ the form of the model
class _Costs:
    """:math:`c(j, i)` between the boxes ``lo``, ``hi`` (K, n) and the complement (state K) of the
    box ``[out_lo, out_hi]`` that they fill."""

    def __init__(self, lo, hi, out_lo, out_hi, order: float):
        self.lo, self.hi = (np.ascontiguousarray(v, float) for v in (lo, hi))
        self.out_lo, self.out_hi = (np.array(v, float).ravel() for v in (out_lo, out_hi))
        n = self.out_lo.size
        if self.lo.shape != self.hi.shape or self.lo.shape[1:] != (n,) or self.out_hi.size != n:
            raise ValueError("lo and hi must have the shape (cells, coordinates)")
        self.order = float(order)
        size = max(np.abs(self.out_lo).max(), np.abs(self.out_hi).max())
        self.slack = _SLACK * max(size, float(np.max(self.out_hi - self.out_lo)))

    @property
    def arguments(self) -> tuple:
        return self.lo, self.hi, self.out_lo, self.out_hi, self.order, self.slack

    def between(self, j: int, i) -> np.ndarray:
        """The costs from state ``j`` to each state of ``i``."""
        i, K = np.asarray(i), len(self.lo)
        real = np.minimum(i, K - 1)

        def to_outside(q):
            gap = np.minimum(self.lo[q] - self.out_lo, self.out_hi - self.hi[q]).min(axis=-1)
            return np.maximum(gap - self.slack, 0.0)

        if j == K:
            d = to_outside(real)
        else:
            gap = np.maximum(self.lo[real] - self.hi[j], self.lo[j] - self.hi[real])
            d = np.sqrt((np.maximum(gap - self.slack, 0.0) ** 2).sum(axis=1))
            d = np.where(i == K, to_outside(j), d)
        return np.where(i == j, 0.0, d**self.order)


class TransportTransitions(StochasticTransitions):
    """All distributions that come from an interval model by moving mass at a mean cost of at most
    ``budget`` ([gracia2025efficient], Def. 5.1):

    - ``nominal``: an :class:`~ddma.core.IntervalTransitions` :math:`\\hat\\Gamma` with the states
      :math:`0, \\dots, K - 1` (cells) and :math:`K` (outside);
    - ``lo``, ``hi`` (K, n): the cells, which fill the box from ``out_lo`` to ``out_hi``. The cost
      :math:`c(j, i)` is the distance of the two cells to the power ``order``; the outside state is
      the complement of the box;
    - ``budget``: :math:`\\varepsilon^s`;
    - ``allowed``: ``(ptr, idx)``, the states that each pair may reach, in the layout of
      ``nominal``, or None for all states ([gracia2025efficient], eq. (6.8)). The nominal
      successors are always added.

    **Lowest mean** ([gracia2025efficient], Thm. 6.9): with :math:`h_j(\\mu) = \\min_i V(i) + \\mu
    c(j, i)`,

    .. math:: \\min_{\\gamma \\in \\Gamma(q, p)} \\sum_i \\gamma(i) V(i) = \\max_{\\mu \\ge 0}\\;
              \\min_{\\hat\\gamma \\in \\hat\\Gamma(q, p)} \\sum_j \\hat\\gamma(j) h_j(\\mu)
              - \\mu\\, \\varepsilon^s .

    The inner minimum is that of the interval model. The source maximises this concave function of
    one number :math:`\\mu` with a scalar optimiser. It is piecewise linear, so its maximum is found
    exactly: the next :math:`\\mu` is the slope between the best plan found that costs more than the
    budget and the best one that costs less, until no plan lies below that line (``R-0128``,
    item 3).
    The largest value found is at every stage a lower bound on the lowest mean. :meth:`extreme`
    needs the end of the search and raises an error should it not be reached."""

    def __init__(self, nominal: IntervalTransitions, lo, hi, out_lo, out_hi, order: float,
                 budget: float, allowed=None):  # fmt: skip
        if not isinstance(nominal, IntervalTransitions):
            raise TypeError("nominal must be an IntervalTransitions")
        self.nominal, self.budget = nominal, float(budget)
        self.costs = _Costs(lo, hi, out_lo, out_hi, order)
        if nominal.n_states != len(self.costs.lo) + 1:
            raise ValueError("nominal needs one state per cell and one for the outside")
        if not (np.isfinite(self.budget) and self.budget >= 0):
            raise ValueError("budget must be a finite number >= 0")
        self._table = nominal.table()
        self._free = nominal._free_mass()[0]  # rounding read as in IntervalTransitions
        self._allowed = None if allowed is None else self._with_nominal(*allowed)

    def _with_nominal(self, ptr, idx):
        n, (own_ptr, own, _, _) = self.n_states, self._table
        ptr, idx = np.asarray(ptr, np.int64), np.asarray(idx, np.int64)
        if ptr.shape != own_ptr.shape or ptr[0] != 0 or np.any(np.diff(ptr) < 0):
            raise ValueError("allowed needs the row pointers of the pairs of nominal")
        if ptr[-1] != idx.size or (idx.size and (idx.min() < 0 or idx.max() >= n)):
            raise ValueError("allowed must hold state numbers")
        key = np.union1d(_rows_of(ptr) * n + idx, _rows_of(own_ptr) * n + own)
        key = key[np.diff(own_ptr)[key // n] > 0]  # disabled pairs stay empty
        count = np.bincount(key // n, minlength=own_ptr.size - 1)
        return np.concatenate([[0], np.cumsum(count)]), key % n

    @property
    def n_states(self) -> int:
        """:math:`|Q|`: the cells and the outside."""
        return self.nominal.n_states

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self.nominal.n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return self.nominal.enabled_mask

    # ------------------------------------------------------------------ lowest mean
    def _plans(self, V, pairs, backend, plans: bool):
        """``(mean, ptr, idx, prob)`` for the lowest mean; the last three only with ``plans``."""
        order = np.argsort(V, kind="stable")
        reach = self._allowed or (np.zeros(0, np.int64),) * 2
        size = 2 * (self._table[0][pairs + 1] - self._table[0][pairs])
        if _use_cpp(backend):
            mean, prob, state = _core.mean_transport(
                *self._table,
                self._free,
                *self.costs.arguments,
                self.budget,
                V,
                order,
                *reach,
                pairs,
                plans,
            )
        else:
            mean, prob, state = self._plans_numpy(V, order, pairs)
        return mean, np.concatenate([[0], np.cumsum(size)]), state, prob

    def _targets(self, j, V, order, allowed):
        """Where the mass of state ``j`` goes, by price: the lower convex boundary of the points
        (cost, value) of the targets, ``(cost, value, from which price on, state)``."""
        order = order if allowed is None else order[allowed[order]]
        cost = self.costs.between(j, order)
        least = np.minimum.accumulate(np.concatenate([[np.inf], cost]))[:-1]
        hull = []
        for k in np.flatnonzero(cost < least):
            c, v, start = cost[k], V[order[k]], 0.0
            while hull:
                start = (v - hull[-1][1]) / (hull[-1][0] - c)
                if start > hull[-1][2]:
                    break
                hull.pop()
                start = 0.0
            hull.append((c, v, start, order[k]))
        cost, value, start, state = (np.array(a) for a in zip(*hull, strict=True))
        return cost, value, start, state

    def _plans_numpy(self, V, order, pairs):
        """The algorithm of ``cpp/ddma_transport.hpp``, in the same order of operations."""
        ptr, idx, lower, upper = self._table
        shared, mean, prob, state = {}, np.zeros(pairs.size), [], []
        for i, k in enumerate(pairs):
            at = slice(ptr[k], ptr[k + 1])
            own, low_p, room = idx[at], lower[at], upper[at] - lower[at]
            if self._allowed is None:
                for j in own:
                    if j not in shared:
                        shared[j] = self._targets(j, V, order, None)
                targets = [shared[j] for j in own]
            else:
                allowed = np.zeros(self.n_states, bool)
                allowed[self._allowed[1][self._allowed[0][k] : self._allowed[0][k + 1]]] = True
                targets = [self._targets(j, V, order, allowed) for j in own]
            free = self._free[k]

            def plan(mu, targets=targets, low_p=low_p, room=room, free=free):
                """The best plan at the price ``mu`` (None: only moves that cost nothing)."""
                pick = [
                    len(t[0]) - 1 if mu is None else np.searchsorted(t[2][1:], mu, "right")
                    for t in targets
                ]
                c, v, _, s = (np.array(a) for a in zip(*(
                    (t[0][n], t[1][n], 0, t[3][n]) for t, n in zip(targets, pick, strict=True)
                ), strict=True))  # fmt: skip
                best = np.argsort(v if mu is None else v + mu * c, kind="stable")
                mass, left = low_p / (1.0 - min(free, 0.0)), free
                for e in best:
                    if left <= 0:
                        break
                    take = min(room[e], left)
                    mass[e] += take
                    left -= take
                if left > 0:
                    mass[best[0]] += left
                return float(mass @ c), float(mass @ v), mass, s

            low, share = plan(0.0), 1.0
            high, mean[i] = low, low[1]
            if low[0] > self.budget:
                high, share = plan(None), 0.0
                mean[i] = high[1]
                if self.budget > 0:
                    mean[i], low, high = self._search(plan, low, high)
                    share = (self.budget - high[0]) / (low[0] - high[0])
                    mean[i] = min(mean[i], high[1] + share * (low[1] - high[1]))
            prob += [share * low[2], (1 - share) * high[2]]
            state += [low[3] if share > 0 else own, high[3] if share < 1 else own]
        if not prob:
            return mean, np.zeros(0), np.zeros(0, np.int64)
        return mean, np.concatenate(prob), np.concatenate(state).astype(np.int64)

    def _search(self, plan, low, high):
        """The largest dual value, and the cheapest plans on both sides of the budget."""
        bound = low[1]
        for _ in range(_ROUNDS):
            mu = (high[1] - low[1]) / (low[0] - high[0])
            if not mu > 0:
                break
            new = plan(mu)
            value = new[1] + mu * new[0]
            bound = max(bound, value - mu * self.budget)
            chord = high[1] + mu * high[0]
            if not value < chord - 1e-15 * (abs(chord) + 1):
                break
            if new[0] > self.budget:
                if new[0] >= low[0]:
                    break
                low = new
            else:
                if new[0] <= high[0] and new[1] >= high[1]:
                    break
                high = new
        else:  # pragma: no cover - the search ends by itself
            raise RuntimeError("the search for the worst distribution did not end")
        return bound, low, high

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """See the class; the highest mean of ``V`` is minus the lowest one of ``-V``."""
        V, pairs = self._values(V), self._pairs(pairs)
        if highest:
            return -self._plans(-V, pairs, backend, False)[0]
        return self._plans(V, pairs, backend, False)[0]

    def extreme(self, V, highest: bool = False, pairs=None, backend: str = "auto"):
        """A mix of two plans that uses the budget exactly, or one plan that costs less."""
        V, pairs = self._values(V), self._pairs(pairs)
        mean, *rows = self._plans(-V if highest else V, pairs, backend, True)
        if np.isnan(mean).any():  # pragma: no cover - the search ends by itself
            raise RuntimeError("the search for the worst distribution did not end")
        return tuple(rows)

    # ------------------------------------------------------------------ what is possible
    def _label_costs(self, label, want, pairs, backend: str = "auto") -> np.ndarray:
        """For each pair, the lowest mean cost of moving all its mass to the states whose
        ``label`` is ``want``."""
        if _use_cpp(backend):
            reach = self._allowed or (np.zeros(0, np.int64),) * 2
            return _core.cost_to_label(
                *self._table, self._free, *self.costs.arguments, label, want, *reach, pairs
            )
        out, (ptr, idx, lower, upper) = np.zeros(pairs.size), self._table
        for i, k in enumerate(pairs):
            at, to = slice(ptr[k], ptr[k + 1]), label == want[i]
            if self._allowed is not None:
                mine = np.zeros(self.n_states, bool)
                mine[self._allowed[1][self._allowed[0][k] : self._allowed[0][k + 1]]] = True
                to &= mine
            to = np.flatnonzero(to)
            d = np.array([self.costs.between(j, to).min(initial=np.inf) for j in idx[at]])
            mass, left = lower[at].copy(), self._free[k]
            for e in np.argsort(d, kind="stable"):
                if left <= SUM_TOLERANCE:  # missing room up to this is rounding
                    break
                take = min(upper[at][e] - lower[at][e], left)
                mass[e] += take
                left -= take
            out[i] = mass[mass > 0] @ d[mass > 0]
        return out

    def _confined_to(self, label, want, pairs):
        """:meth:`confined` with the wanted label per pair (:class:`_ShiftedTransitions` needs a
        label that is not the one of the pair's own state)."""
        cost = self._label_costs(label, want, pairs)
        can = cost <= self.budget * (1 + _TOLERANCE)
        at = np.flatnonzero(can)
        if not at.size:
            return can, np.zeros(1, np.int64), np.zeros(0, np.int64)
        if self.budget == 0:
            # only what a move of cost 0 reaches
            rows = [self._free_moves(k) for k in pairs[at]]
            row = np.repeat(np.arange(at.size), [len(r) for r in rows])
            state = np.concatenate(rows)
        elif self._allowed is not None:
            ptr, e = _take(self._allowed[0], pairs[at])
            row, state = _rows_of(ptr), self._allowed[1][e]
        else:
            names, group = np.unique(want[at], return_inverse=True)
            members = [np.flatnonzero(label == w) for w in names]
            size = np.array([len(m) for m in members])[group]
            return can, np.append(0, np.cumsum(size)), np.concatenate([members[g] for g in group])
        keep = label[state] == want[at][row]
        count = np.bincount(row[keep], minlength=at.size)
        return can, np.append(0, np.cumsum(count)), state[keep]

    def _free_moves(self, k) -> np.ndarray:
        """The states that the pair ``k`` can reach by moves of cost 0."""
        ptr, idx, _, upper = self._table
        at = slice(ptr[k], ptr[k + 1])
        every = np.arange(self.n_states)
        if self._allowed is not None:
            every = self._allowed[1][self._allowed[0][k] : self._allowed[0][k + 1]]
        hit = np.zeros(every.size, bool)
        for j in idx[at][upper[at] > 0]:
            hit |= self.costs.between(j, every) == 0
        return every[hit]

    def confined(self, label, pairs=None):
        """A pair can when the cheapest way to bring all mass to the label costs at most the budget
        (up to a relative 1e-9, and without a rest of at most 1e-9 of free mass that remains
        when the cheaper states are full; in doubt yes). With a positive budget a little mass
        can then reach every state of the label, so all of them are listed; when the cheapest
        way uses up the whole budget, that may be too many: the safe side for
        :mod:`ddma.core.unlimited`."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        label = np.unique(label, return_inverse=True)[1].astype(np.int64)
        return self._confined_to(label, label[pairs // self.n_inputs], pairs)

    def support(self) -> ExplicitTransitions:
        """With a positive budget every (allowed) state: a little mass can go anywhere."""
        pairs = np.flatnonzero(self.enabled_mask)
        _, ptr, idx = self._confined_to(np.zeros(self.n_states, np.int64), pairs * 0, pairs)
        count = np.zeros(self.n_states * self.n_inputs, np.int64)
        count[pairs] = np.diff(ptr)
        return ExplicitTransitions(self.enabled_mask, np.append(0, np.cumsum(count)), idx)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        """The cheapest way to obtain ``gamma`` from the nominal set, a linear program."""
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        ptr, idx, lower, upper = self._table
        at = slice(ptr[pair], ptr[pair + 1])
        to = np.flatnonzero(gamma > 0)
        if self._allowed is not None:
            mine = self._allowed[1][self._allowed[0][pair] : self._allowed[0][pair + 1]]
            if gamma[np.setdiff1d(to, mine)].sum() > tol:
                return False
            to = np.intersect1d(to, mine)
        cost = np.array([self.costs.between(j, to) for j in idx[at]])
        m, n = cost.shape
        j, i = (a.ravel() for a in np.indices((m, n)))
        one, k = np.ones(m * n), np.arange(m * n)
        gives, takes = coo_matrix((one, (j, k)), (m, m * n)), coo_matrix((one, (i, k)), (n, m * n))
        from scipy.sparse import vstack

        room = np.concatenate([upper[at] + tol, tol - lower[at]])
        result = linprog(
            cost.ravel(), vstack([gives, -gives]), room, takes, gamma[to], method="highs"
        )
        if result.status == 2:  # the nominal probabilities cannot add up to gamma's total
            return False
        if result.status != 0:
            raise RuntimeError(f"the transport problem was not solved: {result.message}")
        return bool(result.fun <= self.budget * (1 + _TOLERANCE) + tol * max(cost.max(), 1e-300))

    # ------------------------------------------------------------------ other models
    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> _ShiftedTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`."""
        return _ShiftedTransitions(self, n_inputs, at, pairs, stride, shift)

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The smallest interval model that contains this one, in the manner of
        [gracia2025efficient], Remark 5.3 (the simpler model that the source compares with; its
        eq. (5.6) takes the bounds over the noise laws, which can be tighter). It is looser: it
        forgets that all moves share one budget."""
        pairs, n = np.flatnonzero(self.enabled_mask), self.n_states
        ptr, idx = self.support()._cached_rows()
        row = _rows_of(ptr)
        # entries of each state, to fill the table column by column
        by = np.argsort(idx, kind="stable")
        ends = np.searchsorted(idx[by], np.arange(n + 1))
        number = np.zeros(ptr.size - 1, np.int64)
        number[pairs] = np.arange(pairs.size)
        lower, upper = np.zeros((2, idx.size))
        for q in range(n):
            e = by[ends[q] : ends[q + 1]]
            V = np.zeros(n)
            V[q] = 1.0
            lower[e] = self.mean(V, False, pairs)[number[row[e]]]
            upper[e] = self.mean(V, True, pairs)[number[row[e]]]
        lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)
        return IntervalTransitions(self.n_inputs, ptr, idx, np.minimum(lower, upper), upper), True


class _ShiftedTransitions(StochasticTransitions):
    """The product form of :class:`TransportTransitions`: pair ``at[i]`` holds the distributions of
    the pair ``pairs[i]`` of ``base`` with each next state :math:`q'` renamed
    ``q' * stride + shift[i]``. Nothing is copied: every question is put to ``base``, once per
    different shift."""

    def __init__(self, base: TransportTransitions, n_inputs, at, pairs, stride, shift):
        self.base, self._n_inputs, self.stride = base, int(n_inputs), int(stride)
        self._at, self._pair = np.asarray(at, np.int64), base._pairs(pairs)
        self._shift = np.asarray(shift, np.int64)
        size = self.n_states * self._n_inputs
        if self._at.shape != self._pair.shape or np.any(np.diff(self._at) <= 0):
            raise ValueError("at must be increasing, with one entry per pair")
        if self._shift.shape != self._pair.shape:
            raise ValueError("shift needs one entry per pair")
        if self._at.size and (self._at[0] < 0 or self._at[-1] >= size):
            raise ValueError("a pair number of the new model is out of range")
        if self._shift.size and (self._shift.min() < 0 or self._shift.max() >= self.stride):
            raise ValueError("shift must lie in 0..stride - 1")
        self._place = np.full(size, -1)
        self._place[self._at] = np.arange(self._at.size)

    @property
    def n_states(self) -> int:
        """States of ``base`` times ``stride``."""
        return self.base.n_states * self.stride

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return (self._place >= 0).reshape(self.n_states, self._n_inputs)

    def _groups(self, pairs):
        """``(shift, positions in pairs, pairs of base)`` per different shift."""
        place = self._place[pairs]
        shift = self._shift[place]
        for z in np.unique(shift):
            i = np.flatnonzero(shift == z)
            yield int(z), i, self._pair[place[i]]

    def _joined(self, n: int, parts):
        """Rows given per group as ``(positions, ptr, idx, ...)``, put in the order of the pairs."""
        size = np.zeros(n, np.int64)
        for i, ptr, *_ in parts:
            size[i] = np.diff(ptr)
        out = np.append(0, np.cumsum(size))
        columns = []
        for c in range(len(parts[0]) - 2 if parts else 0):
            a = np.zeros(out[-1], parts[0][c + 2].dtype)
            for i, ptr, *rest in parts:
                a[np.repeat(out[i] - ptr[:-1], np.diff(ptr)) + np.arange(ptr[-1])] = rest[c]
            columns.append(a)
        return out, *columns

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """See :class:`TransportTransitions`."""
        V, pairs = self._values(V), self._pairs(pairs)
        out = np.zeros(pairs.size)
        for z, i, k in self._groups(pairs):
            out[i] = self.base.mean(V[z :: self.stride], highest, k, backend)
        return out

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :class:`TransportTransitions`."""
        V, pairs = self._values(V), self._pairs(pairs)
        parts = []
        for z, i, k in self._groups(pairs):
            ptr, idx, prob = self.base.extreme(V[z :: self.stride], highest, k)
            parts.append((i, ptr, idx * self.stride + z, prob))
        if not parts:
            return np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        return self._joined(pairs.size, parts)

    def confined(self, label, pairs=None):
        """See :class:`TransportTransitions`."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        label = np.unique(label, return_inverse=True)[1].astype(np.int64)
        want = label[pairs // self._n_inputs]
        can, parts = np.zeros(pairs.size, bool), []
        for z, i, k in self._groups(pairs):
            ok, ptr, idx = self.base._confined_to(label[z :: self.stride], want[i], k)
            can[i] = ok
            parts.append((i[ok], ptr, idx * self.stride + z))
        if not can.any():
            return can, np.zeros(1, np.int64), np.zeros(0, np.int64)
        number = np.cumsum(can) - 1  # rows of the pairs that can
        ptr, idx = self._joined(int(can.sum()), [(number[i], *rest) for i, *rest in parts])
        return can, ptr, idx

    def support(self) -> ExplicitTransitions:
        """See :class:`TransportTransitions`."""
        every = np.zeros(self.n_states, np.int64)
        _, ptr, idx = self.confined(every, self._at)
        count = np.zeros(self._place.size, np.int64)
        count[self._at] = np.diff(ptr)
        return ExplicitTransitions(self.enabled_mask, np.append(0, np.cumsum(count)), idx)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        place = self._place[pair]
        mine = gamma[self._shift[place] :: self.stride]
        if abs(gamma.sum() - mine.sum()) > tol:
            return False
        return self.base._contains(int(self._pair[place]), mine, tol)


# ------------------------------------------------------------------ the abstraction
def _check(system) -> WassersteinBall:
    if not isinstance(system, StochasticSystem) or not isinstance(system.law, WassersteinBall):
        raise TypeError("needs a StochasticSystem whose noise is a WassersteinBall")
    form = system.noise_form
    if form is None or form.nominal_box is None:
        raise TypeError(
            "needs x+ = f(x, u) + noise with a box around f over a cell "
            "(StochasticSystem.from_nominal with nominal_box)"
        )
    if form.scale is not None or form.clip_to is not None:
        raise TypeError(
            "needs noise that is added to the state as it is (no scale, no clip_to): the distance "
            "that the noise moves must be the distance that the next state moves"
        )
    if system.measurement_noise is not None:
        raise TypeError("the controller needs the exact state: measurement noise is not covered")
    return system.law


def _reachable(system, X, U, pairs, support: Box, n_rows: int):
    """``(ptr, idx)``: the cells (and the outside) that :math:`f(x, u) + \\varsigma` can hit from
    each pair, for :math:`\\varsigma` in ``support`` ([gracia2025efficient], eq. (6.8))."""
    boxes = (*X.cell_boxes(pairs // U.n_cells), *U.cell_boxes(pairs % U.n_cells))
    lo, hi = system.noise_form.nominal_box(*boxes)
    slack = _SLACK * (1.0 + np.maximum(np.abs(X.lo), np.abs(X.hi)))
    lo, hi = lo + support.lo - slack, hi + support.hi + slack
    c_lo, c_hi = X.cell_boxes(np.arange(X.n_cells))
    count, idx = np.zeros(n_rows, np.int64), []
    for start in range(0, pairs.size, 512):
        at = slice(start, start + 512)
        hit = np.all((c_lo <= hi[at, None]) & (c_hi >= lo[at, None]), axis=2)
        out = np.any((lo[at] < X.lo) | (hi[at] > X.hi), axis=1)
        row, state = np.nonzero(np.column_stack([hit, out]))
        count[pairs[at]] = np.bincount(row, minlength=len(hit))
        idx.append(state)
    return np.append(0, np.cumsum(count)), np.concatenate([*idx, np.zeros(0, np.int64)])


def wasserstein_abstraction(system, X, U, *, enabled=None, chunk: int = 2_000_000) -> Abstraction:
    """The finite model of a system with uncertain noise ([gracia2025efficient], Def. 5.1;
    [gracia2023distributionally]), and the relation that carries its bounds over to the system.

    - ``system``: :math:`x^+ = f(x, u, w) + \\varsigma` with a :class:`WassersteinBall` as noise,
      from :meth:`~ddma.core.StochasticSystem.from_nominal` with a box around :math:`f` over a cell
      (``nominal_box``). A worst-case disturbance :math:`w` is allowed, which the source does not
      have; no noise scale, no clipping, no measurement noise;
    - ``X``, ``U``, ``enabled``, ``chunk``: as in :func:`ddma.core.interval_abstraction`, which
      builds the model of the nominal law.

    With a known ``support`` of the noise, mass can only move to cells that some noise value of that
    set reaches ([gracia2025efficient], eq. (6.8)). The bounds are never worse for it.

    The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed; the source makes unsafe
    states absorbing, which gives the same values for goals that forbid leaving the grid. The
    ball is the same at each step, but the law in it may change with the time, the state and the
    input.

    Where the source uses the exact image of a cell under :math:`f`, ddma uses the box around it, so
    the intervals can be wider."""
    ball = _check(system)
    known = StochasticSystem(
        replace(system.dynamics), system.state_space, system.input_space, noise=ball.nominal,
        disturbance=system.disturbance, n_w=system.n_w,
    )  # fmt: skip
    base = interval_abstraction(known, X, U, enabled=enabled, chunk=chunk)
    nominal, K = base.abstract.stochastic_transitions(), X.n_cells
    allowed = None
    if ball.support is not None:
        mask = nominal.enabled_mask.copy()
        mask[K] = False
        pairs = np.flatnonzero(mask)
        ptr, idx = _reachable(system, X, U, pairs, ball.support, mask.size)
        allowed = ptr, idx
    lo, hi = X.cell_boxes(np.arange(K))
    model = TransportTransitions(nominal, lo, hi, X.lo, X.hi, ball.order, ball.budget, allowed)
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, CellInputs(U))
    guarantee = Guarantee(
        RelationHolds(relation),
        confidence=ball.confidence,
        sources=(
            Citation(GRACIA, "the method"),
            Citation(JOURNAL, "Def. 5.1, Prop. 5.2"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096", "R-0090"),
        note="for every noise law in the ball, drawn anew at each step; the confidence is the one "
        "given with the ball; not rounded outward",
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method(
            "ddma.methods.wasserstein_abstraction",
            parameters={"radius": ball.radius, "order": ball.order},
        ),
    )
