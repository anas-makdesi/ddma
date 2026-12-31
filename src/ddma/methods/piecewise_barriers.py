"""Barrier functions with one value per cell for random systems (Mazouz, Mathiesen, Laurenti and
Lahijanian 2026, R-0334).

A function :math:`V \\ge 0` of the state with :math:`V \\ge 1` at every unsafe state and

.. math:: E[V(x^+)] \\le V(x) + c \\qquad \\text{at every safe state with } V(x) < 1

bounds the chance of becoming unsafe: from a state with :math:`V(x_0) \\le \\eta` it is at most
:math:`\\eta + c N` within :math:`N` steps (:func:`~ddma.core.run_bound`; `mazouz2026piecewise`,
Thm. 1). Here :math:`V` has one value :math:`b_i` on each cell of a partition. Then the mean
is a sum,

.. math:: \\max_{\\gamma \\in \\Gamma_i} \\sum_j \\gamma_j b_j \\le b_i + c,

with :math:`\\Gamma_i` the distributions of the next cell that the finite model of
:func:`~ddma.core.interval_abstraction` allows. This is the same model that the grid method
(:func:`~ddma.core.probability_bounds`) uses.

- :func:`check_barrier` takes any values :math:`b` and computes the smallest :math:`c`, with a bound
  that covers the rounding of the sums. It does not use how :math:`b` was found.
- :func:`find_barrier` looks for the :math:`b` with the smallest :math:`\\eta + c N` by the source's
  counterexample method (Alg. 1): a linear program over the distributions found so far, then the
  worst distribution of every cell for its answer. The program also gives a limit that no function
  of this kind on these cells can beat.

**The grid method is never worse on the same cells** (R-0334, item 3): it bounds every step by
itself, and one :math:`V` with one :math:`c` pays the largest growth in every step. For
:math:`x^+ = x + \\varsigma`, standard deviation 0.1, ten steps in :math:`[-1, 1]` from
:math:`[-0.25, 0.25]` and 100 cells: 0.782 with the best :math:`V`, 0.975 with the grid method,
0.988 is true. What :math:`V` gives instead is one table that speaks about every number of steps
and is checked by one pass over the cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.certificate.certificates import CertificateNotProven
from ..core.certificate.decrease import run_bound
from ..core.finite_model.finite_stochastic import StochasticTransitions
from ..core.finite_model.random_abstraction import (
    KIND,
    CellOrOutside,
    FiniteStochasticDynamics,
    _masks,
)
from ..core.guarantee.abstractions import Abstraction
from ..core.guarantee.guarantees import Citation, Guarantee, SatisfiedWithProbability
from ..core.relation.goals import Goal, ask_carry_over
from ..core.system.timedomain import time_scope

__all__ = ["PiecewiseBarrier", "check_barrier", "find_barrier"]

RESULT = "R-0334"
SOURCE = "mazouz2026piecewise"


@dataclass(frozen=True, eq=False)
class PiecewiseBarrier:
    """A checked function :math:`V` with the value ``values[i]`` on cell :math:`i` (the last entry
    is the outside of the grid).

    ``drift``: the :math:`c` of the module's inequality, as proven by :func:`check_barrier`.
    ``safe``: the cells that count as safe. ``inputs``: the abstract input used in each cell, or
    None when the inequality holds for every enabled input. ``limit``: from :func:`find_barrier`, a
    number :math:`\\eta + c N` that no function with one value per cell of this model gets below,
    up to the tolerance of the linear program; None otherwise."""

    abstraction: Abstraction
    values: np.ndarray
    drift: float
    safe: np.ndarray
    inputs: np.ndarray | None = None
    limit: float | None = None

    def __call__(self, x) -> np.ndarray:
        """:math:`V(x)` for a state or for each row."""
        return self.values[np.asarray(self.abstraction.relation.witness.abstract_state(x))]

    def _largest(self, start) -> float:
        meeting = _masks(self.abstraction, start)[1]
        if not meeting.any():
            raise ValueError("no cell meets the set of first states")
        return float(self.values[meeting].max())

    def probability(self, steps: int | None, start) -> float:
        """A lower bound on the probability that :math:`x_0, \\dots, x_N` are all safe, for
        :math:`N` = ``steps`` (None: for ever, which needs a drift of 0) and from every state of
        ``start`` (a set, or a mask over the abstract states)."""
        eta = self._largest(start)
        # one more rounding of eta + c N, against the bound
        return max(0.0, 1.0 - run_bound(eta, 1.0, 1.0, self.drift, steps) - 4e-16)

    def safety(self, steps: int | None, start) -> Guarantee:
        """:meth:`probability` as a guarantee about the system."""
        p = self.probability(steps, start)
        ask_carry_over(Goal("safety", horizon=steps), self.abstraction, "control_with_probability")
        who = (
            "every controller whose input answers an enabled abstract input"
            if self.inputs is None
            else "the controller that answers the chosen abstract input of the cell"
        )
        return Guarantee(
            SatisfiedWithProbability("safety", p, steps),
            depends_on=self.abstraction.guarantees,
            sources=(Citation(SOURCE, "Thm. 1, Thm. 2"),),
            results=(RESULT, "R-0115", "R-0096"),
            time_scope=time_scope(self.abstraction.concrete),
            note=f"for {who}; V <= {self._largest(start):.3g} on the first states, mean growth at "
            f"most {self.drift:.3g} per step; noise independent over time; the bounds of the "
            "finite model are not rounded outward",
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "piecewise_barrier",
            "values": self.values.tolist(),
            "drift": self.drift,
            "safe": self.safe.tolist(),
            "inputs": None if self.inputs is None else self.inputs.tolist(),
            "limit": self.limit,
        }


def _model(abstraction) -> StochasticTransitions:
    r = getattr(abstraction, "relation", None)
    if r is None or r.kind != KIND or not isinstance(r.witness, CellOrOutside):
        raise ValueError(f"needs a {KIND} on a grid, as interval_abstraction builds")
    if not isinstance(abstraction.abstract, FiniteStochasticDynamics):
        raise ValueError("needs a finite model with numbered inputs")
    return abstraction.abstract.stochastic_transitions()


def _pairs(model, safe, inputs) -> tuple:
    """``(pairs, cell)``: the pairs (cell, input) whose inequality is needed, and ``inputs``."""
    q = np.flatnonzero(safe)
    on = np.asarray(model.enabled_mask, bool)
    if inputs is None:
        if not np.all(on[q].any(axis=1)):
            raise ValueError("a safe cell has no enabled input")
        cell, p = np.nonzero(on[q])
        return q[cell] * model.n_inputs + p, q[cell], None
    inputs = np.asarray(inputs)
    if inputs.shape != (model.n_states,) or inputs.dtype.kind not in "iu":
        raise ValueError(f"inputs must hold {model.n_states} input numbers, one per abstract state")
    p = inputs[q]
    if np.any(p < 0) or np.any(p >= model.n_inputs) or not np.all(on[q, p]):
        raise ValueError("a safe cell has an input that is not enabled there")
    return q * model.n_inputs + p, q, inputs.astype(np.int64)


def check_barrier(abstraction: Abstraction, values, safe, *, inputs=None) -> PiecewiseBarrier:
    """Prove the inequality of the module for given values, with the smallest drift :math:`c`.

    - ``abstraction``: a grid model of a random system (:func:`~ddma.core.interval_abstraction`);
    - ``values``: one number :math:`\\ge 0` per abstract state, the outside last. On every abstract
      state that may hold an unsafe state it must be at least 1;
    - ``safe``: the set of safe states, or a mask over the abstract states. A cell that is only
      partly safe counts as unsafe;
    - ``inputs``: one abstract input per abstract state (a controller that looks at the cell only;
      entries outside the safe cells are ignored). None: every enabled input, so the result holds
      for every controller that uses these inputs.

    Raises :class:`~ddma.core.CertificateNotProven` when a value is negative or below 1 where it
    must not be. The drift itself always exists; if it is large the bound says nothing."""
    model = _model(abstraction)
    b = np.array(values, dtype=float)
    if b.shape != (model.n_states,):
        raise ValueError(f"values must hold {model.n_states} numbers, one per abstract state")
    S = _masks(abstraction, safe)[0]
    if not (np.all(b >= 0) and np.all(np.isfinite(b))):
        raise CertificateNotProven("V must be finite and >= 0")
    if not np.all(b[~S] >= 1):
        q = int(np.flatnonzero(~S & ~(b >= 1))[0])
        raise CertificateNotProven(f"V is {b[q]:g} < 1 on the unsafe abstract state {q}")
    pairs, cell, inputs = _pairs(model, S, inputs)
    need = b[cell] < 1
    c = 0.0
    if need.any():
        # an upper bound of (highest mean of V) - b_i that also covers the rounding of the sum
        grows = model.excess(b, b[cell[need]], pairs[need])
        c = max(0.0, float(np.max(grows)))
        if not np.isfinite(c):
            raise CertificateNotProven("the mean of V is not finite")
    return PiecewiseBarrier(abstraction, b, c, S, inputs)


def find_barrier(
    abstraction: Abstraction, safe, start, steps: int, *, inputs=None,
    tol: float = 1e-6, rounds: int = 200,
) -> PiecewiseBarrier:  # fmt: skip
    """The values with the smallest bound :math:`\\eta + c N` on the chance of leaving ``safe``
    within :math:`N` = ``steps`` from ``start`` (`mazouz2026piecewise`, Thm. 2, Alg. 1 to 3),
    checked by :func:`check_barrier`.

    Each round solves a linear program in :math:`(b, \\eta, c)` with the distributions seen so far.
    Its value is a lower limit of the best :math:`\\eta + c N`. Then every pair of cell and input
    gives its worst distribution for the new :math:`b`. The search stops when the checked bound is
    within ``tol`` of the limit, when no row is missing any more, or after ``rounds``. The best
    checked function is returned, so an early stop is safe; ``limit`` shows how much is left.

    ``safe``, ``inputs``: as in :func:`check_barrier`. ``start``: a set, or a mask over the abstract
    states. The program is dense in the number of cells, which limits it to a few thousand."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, vstack

    if steps != int(steps) or steps < 1:
        raise ValueError("steps must be a whole number >= 1")
    if not tol > 0:
        raise ValueError("tol must be > 0")
    N, model = int(steps), _model(abstraction)
    S = _masks(abstraction, safe)[0]
    first = _masks(abstraction, start)[1]
    if not first.any():
        raise ValueError("no cell meets the set of first states")
    pairs, cell, _ = _pairs(model, S, inputs)
    free = np.flatnonzero(S)
    n, column = free.size, np.full(model.n_states, -1)
    column[free] = np.arange(n)
    best = check_barrier(abstraction, (~S).astype(float), safe, inputs=inputs)
    if np.any(first & ~S) or not n:  # nothing below 1 is possible
        return PiecewiseBarrier(abstraction, best.values, best.drift, S, best.inputs, 1.0)

    def value(barrier):
        return float(barrier.values[first].max()) + N * barrier.drift

    def rows(b, which):
        """The worst distributions for ``b`` as rows of ``sum_j p_j b_j - b_i - c <= -p_unsafe``,
        times ``N``: the solver's tolerance per row is then one for the bound and not for ``c``."""
        ptr, idx, prob = model.extreme(b, True, pairs[which])
        P = csr_matrix((prob, idx, ptr), shape=(which.size, model.n_states))
        own = csr_matrix(
            (np.ones(which.size), (np.arange(which.size), column[cell[which]])), (which.size, n)
        )
        ends = csr_matrix(np.tile([0.0, -1.0], (which.size, 1)))
        return N * hstack([P[:, free] - own, ends]).tocsr(), -N * (P @ (~S).astype(float))

    begin = column[np.flatnonzero(first)]
    k = begin.size
    onto = csr_matrix(
        (np.r_[np.ones(k), -np.ones(k)], (np.r_[:k, :k], np.r_[begin, np.full(k, n)])), (k, n + 2)
    )
    A, bound = [onto], [np.zeros(k)]
    b, limit, low = best.values, 0.0, value(best)
    more = np.arange(pairs.size)
    # below the 0.1 tol at which a row is added, so no row is added twice
    exact = {"primal_feasibility_tolerance": float(np.clip(0.01 * tol, 1e-10, 1e-7))}
    for _ in range(int(rounds)):
        new, right = rows(b, more)
        A.append(new)
        bound.append(right)
        found = linprog(
            np.r_[np.zeros(n), 1.0, N], A_ub=vstack(A), b_ub=np.concatenate(bound),
            bounds=[(0, 1)] * (n + 1) + [(0, None)], method="highs", options=exact,
        )  # fmt: skip
        if found.x is None:
            break
        limit = max(limit, float(found.fun))
        b = (~S).astype(float)
        b[free] = np.clip(found.x[:n], 0.0, 1.0)
        now = check_barrier(abstraction, b, safe, inputs=inputs)
        if value(now) < low:
            best, low = now, value(now)
        if low - limit <= tol:
            break
        grows = model.mean(b, True, pairs) - b[cell]
        more = np.flatnonzero(grows > found.x[n + 1] + 0.1 * tol / N)
        if not more.size:
            break
    return PiecewiseBarrier(abstraction, best.values, best.drift, S, best.inputs, min(limit, 1.0))
