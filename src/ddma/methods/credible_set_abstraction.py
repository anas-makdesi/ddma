"""Finite models of a system learned by Bayesian linear regression (Schön, van Huijgevoort,
Haesaert and Soudjani 2024, [schoen2024bayesian]).

The system is :math:`x^+ = \\theta^\\top f(x, u) + w` with :math:`w \\sim N(0, \\Sigma)`; the
features :math:`f` and :math:`\\Sigma` are known, :math:`\\theta` is not. Data and a Gaussian prior
give a posterior for :math:`\\theta` and a set :math:`\\Theta` that contains it with posterior
probability :math:`1 - \\alpha`
(:class:`~ddma.numerics.bayesian_regression.BayesianLinearModel`).

The idea of the source: build a finite model of *one* system, that of the posterior mean
:math:`\\mu_N`, and compare it with all others of :math:`\\Theta` through the *overlap* of the laws
of the next state. Two Gaussians with the same covariance and means :math:`r` standard deviations
apart can be drawn together so that they give the same next state except with probability
:math:`2 \\Phi(r / 2) - 1`. So whatever :math:`\\theta \\in \\Theta` is,

.. math:: \\text{the next state is that of } \\mu_N \\text{ except with probability }
          \\delta(x, u) = 2 \\Phi\\bigl(\\tfrac12 \\max_{\\theta \\in \\Theta}
          |\\Sigma^{-1/2} (\\theta - \\mu_N)^\\top f(x, u)|\\bigr) - 1,

and each step of the computation takes :math:`\\delta(x, u)` of the probability away from the best
next cells and gives it to the worst one ([schoen2024bayesian], Thm. 5, eq. (13)).

- :func:`credible_set_abstraction`: the finite model with the relation that carries its bounds
  over to every system of :math:`\\Theta`; use it with :func:`ddma.core.probability_bounds`,
  :func:`ddma.synthesis.random_goals.automaton_bounds` and
  :func:`ddma.methods.stochastic_network.trace_bounds`;
- :class:`OverlapTransitions`: the form of the model;
- :func:`credible_set_system`: the family of systems itself, with :math:`\\theta` as a worst-case
  disturbance. :func:`ddma.core.interval_abstraction` accepts it too: the usual way to treat an
  unknown parameter, for comparison;
- :func:`credible_assumption`: what the step from the family to the real system rests on.

**Read before use** (theory page ``R-0145``, with proofs and examples):

1. *Two different probabilities.* The bounds are probabilities over the noise, valid for every
   :math:`\\theta \\in \\Theta`. That the real :math:`\\theta` lies in :math:`\\Theta` has the
   posterior probability :math:`1 - \\alpha`, which rests on the prior. Over both together, a goal
   met with probability at least :math:`p` is met with probability at least
   :math:`(1 - \\alpha)\\, p` ([schoen2024bayesian], Thm. 4). The factor enters once, not once per
   step, because :math:`\\theta` is the same at every step.
2. *Corrections.* The set of the source's eq. (7) uses the number of states as the number of
   degrees of freedom; the right number is that of the unknown parameters. The source bounds the
   maximum above by a product of matrix norms; ddma computes it exactly.
3. *Differences.* The source chains this step with a second one, a grid with an output error
   :math:`\\varepsilon` and an error :math:`\\delta_2` per step. ddma uses intervals over the
   cells of the grid instead, without an error per step from the grid.
"""

from __future__ import annotations

import numpy as np

from ..core.finite_model.finite import ExplicitTransitions, _use_cpp
from ..core.finite_model.finite_stochastic import (
    SUM_TOLERANCE,
    IntervalTransitions,
    ShiftedTransitions,
    StochasticTransitions,
    _rows_of,
    _sums,
    _take,
)
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import (
    KIND,
    CellOrOutside,
    FiniteStochasticSystem,
    interval_abstraction,
)
from ..core.geometry.sets import Box, IndexSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.relation.relations import CellInputs, Equal, Precision, Relation
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import with_output
from ..numerics.bayesian_regression import BayesianLinearModel

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "OverlapTransitions",
    "credible_assumption",
    "credible_set_abstraction",
    "credible_set_system",
    "overlap_error",
]

SCHOEN = "schoen2024bayesian"
RESULT = "R-0145"

#: a share missed by this much (relative) counts as met where that is the safe reading
_TOLERANCE = 1e-9
#: pairs whose errors are computed at once
_CHUNK = 65_536


def overlap_error(gap) -> np.ndarray:
    """:math:`2 \\Phi(r / 2) - 1` for the distance :math:`r` of the means in standard deviations:
    the total variation distance of two Gaussians with one covariance ([schoen2024bayesian],
    eq. (22))."""
    from scipy.special import erf

    return erf(np.asarray(gap, float) / np.sqrt(8.0))


# ------------------------------------------------------------------ the form of the model
class OverlapTransitions(StochasticTransitions):
    """All distributions that differ from one of an interval model on at most a given share of the
    probability:

    .. math:: \\Gamma(q, p) = \\{\\gamma : d_{TV}(\\gamma, \\hat\\gamma) \\le \\delta(q, p)
              \\text{ for some } \\hat\\gamma \\in \\hat\\Gamma(q, p)\\}, \\qquad
              d_{TV}(\\gamma, \\hat\\gamma) = \\tfrac12 \\sum_i |\\gamma(i) - \\hat\\gamma(i)| .

    - ``nominal``: an :class:`~ddma.core.IntervalTransitions` :math:`\\hat\\Gamma`;
    - ``error``: (|Q|, |P|), :math:`\\delta \\in [0, 1]` per pair (not read at disabled pairs).

    **Lowest mean** (``R-0145``, item 4): take the distribution of the interval model that puts as
    much as possible on small values; then move the share :math:`\\delta` from its largest values
    to the smallest value of all states. For a single distribution this is the operator of
    [schoen2024bayesian], eq. (13), except that the source subtracts :math:`\\delta` and cuts off
    at 0. That gives a smaller number when some of the moved probability had a value below 1, or
    when no state has the value 0, and never a larger one."""

    def __init__(self, nominal: IntervalTransitions, error):
        if not isinstance(nominal, IntervalTransitions):
            raise TypeError("nominal must be an IntervalTransitions")
        mask = nominal.enabled_mask
        error = np.array(error, float)
        if error.shape != mask.shape:
            raise ValueError(f"error must have the shape {mask.shape} of the pairs")
        error[~mask] = 0.0
        if not ((error >= 0) & (error <= 1)).all():
            raise ValueError("error must lie between 0 and 1")
        self.nominal, self.error = nominal, error
        self._share = error.ravel()
        self._table = nominal.table()
        self._free = nominal._free_mass()[0]  # rounding read as in IntervalTransitions

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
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
    def _lowest(self, V, pairs):
        """``(ptr, idx, prob, moved)``: the rows of the worst distribution of the nominal model,
        smallest value first, and how much of each entry is moved to the smallest value."""
        ptr, idx, prob = self.nominal.extreme(V, False, pairs)
        moved, left, size = np.zeros(prob.size), self._share[pairs].copy(), np.diff(ptr)
        for j in range(1, int(size.max(initial=0)) + 1):  # the j-th largest value of every row
            r = np.flatnonzero((size >= j) & (left > 0))
            if not r.size:
                break
            at = ptr[1:][r] - j
            moved[at] = np.minimum(prob[at], left[r])
            left[r] -= moved[at]
        return ptr, idx, prob, moved

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """See the class; the highest mean of ``V`` is minus the lowest one of ``-V``."""
        V, pairs = self._values(V), self._pairs(pairs)
        if highest:
            return -self.mean(-V, False, pairs, backend)
        if _use_cpp(backend):
            rank = np.empty(self.n_states, np.int64)
            rank[np.argsort(V, kind="stable")] = np.arange(self.n_states)
            return _core.mean_overlap(*self._table, self._free, self._share, V, rank, pairs)
        ptr, idx, prob, moved = self._lowest(V, pairs)
        return _sums(ptr, (prob - moved) * V[idx] + moved * V.min())

    def extreme(self, V, highest: bool = False, pairs=None):
        """The distribution described in the class, with the moved share as a last entry."""
        V, pairs = self._values(V), self._pairs(pairs)
        V = -V if highest else V
        ptr, idx, prob, moved = self._lowest(V, pairs)
        share, end = _sums(ptr, moved), ptr[1:]
        worst = np.full(pairs.size, int(np.argmin(V)))
        out = ptr + np.arange(ptr.size)
        return out, np.insert(idx, end, worst), np.insert(prob - moved, end, share)

    # ------------------------------------------------------------------ what is possible
    def _confined_to(self, label, want, pairs):
        """:meth:`confined` with the wanted label per pair."""
        ptr, e = _take(self._table[0], pairs)
        _, idx, lower, upper = self._table
        row, state, lower, upper = _rows_of(ptr), idx[e], lower[e], upper[e]
        stays, share = label[state] == want[row], self._share[pairs]
        allowed = share * (1 + _TOLERANCE)
        can = (_sums(ptr, lower * ~stays) <= allowed) & (
            _sums(ptr, upper * stays) >= 1 - allowed - SUM_TOLERANCE
        )
        # with a share that may go anywhere, every state of the label is possible
        names, group = np.unique(want, return_inverse=True)
        members = [np.flatnonzero(label == w) for w in names]
        size = np.array([len(m) for m in members], np.int64)[group]
        can &= size > 0
        rows = np.flatnonzero(can & (share > 0))
        size = size[rows]
        on = stays & (upper > 0) & ((lower > 0) | (self._free[pairs][row] > 0))
        on &= (can & (share == 0))[row]
        all_rows = np.concatenate([row[on], np.repeat(rows, size)])
        states = np.concatenate([state[on], *(members[g] for g in group[rows])])
        order = np.argsort(all_rows, kind="stable")
        count = np.bincount(all_rows, minlength=pairs.size)[can]
        return can, np.append(0, np.cumsum(count)), states[order].astype(np.int64)

    def confined(self, label, pairs=None):
        """A pair can when the share that must leave the label is at most :math:`\\delta` (up to a
        relative 1e-9 and an absolute 1e-9 for upper bounds that miss 1; in doubt yes). With
        :math:`\\delta > 0` a little probability can then reach every state of the label."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        label = np.unique(label, return_inverse=True)[1].astype(np.int64)
        return self._confined_to(label, label[pairs // self.n_inputs], pairs)

    def support(self) -> ExplicitTransitions:
        """Every state where :math:`\\delta > 0`, else the successors of the nominal model."""
        pairs = np.flatnonzero(self.enabled_mask)
        _, ptr, idx = self._confined_to(np.zeros(self.n_states, np.int64), pairs * 0, pairs)
        count = np.zeros(self.n_states * self.n_inputs, np.int64)
        count[pairs] = np.diff(ptr)
        return ExplicitTransitions(self.enabled_mask, np.append(0, np.cumsum(count)), idx)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        """The smallest distance to the intervals: the larger of what lies above the upper and
        what is missing below the lower bounds."""
        ptr, idx, low, up = self._table
        at = slice(ptr[pair], ptr[pair + 1])
        lower, upper = np.zeros((2, self.n_states))
        lower[idx[at]], upper[idx[at]] = low[at], up[at]
        above = np.maximum(gamma - upper, 0).sum()
        missing = np.maximum(lower - gamma, 0).sum()
        return bool(max(above, missing) <= self._share[pair] + tol)

    # ------------------------------------------------------------------ other models
    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> StochasticTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`. Nothing is copied."""
        return ShiftedTransitions(self, n_inputs, at, pairs, stride, shift)

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """An interval model that contains this one, the smallest when there are two or more states:
        each bound moves outward by :math:`\\delta`. It is looser: it forgets that all moves share
        one :math:`\\delta`. Every state is a possible successor, so it needs much memory."""
        ptr, idx, low, up = self._table
        row = _rows_of(ptr)
        # the smallest and the largest probability that the intervals really allow
        reach_low = np.maximum(low, 1.0 - (_sums(ptr, up)[row] - up))
        reach_up = np.minimum(up, 1.0 - (_sums(ptr, low)[row] - low))
        to, state = self.support()._cached_rows()
        new, n = _rows_of(to), self.n_states
        place = np.searchsorted(new * n + state, row * n + idx)
        here = place < new.size
        here[here] = (new[place[here]] == row[here]) & (state[place[here]] == idx[here])
        lower, upper = np.zeros((2, state.size))
        lower[place[here]], upper[place[here]] = reach_low[here], reach_up[here]
        share = self._share[new]
        lower, upper = np.clip(lower - share, 0, 1), np.clip(upper + share, 0, 1)
        looser = bool((share > 0).any())
        return IntervalTransitions(
            self.n_inputs, to, state, np.minimum(lower, upper), upper
        ), looser


# ------------------------------------------------------------------ the systems
def _checked(model, features, n_u: int):
    if not isinstance(model, BayesianLinearModel):
        raise TypeError("model must be a BayesianLinearModel")
    if not (callable(getattr(features, "evaluate", None)) and callable(
        getattr(features, "interval", None)
    )):  # fmt: skip
        raise TypeError("features needs evaluate(z) and interval(lo, hi), as a MonomialBasis has")
    probe = np.asarray(features.evaluate(np.zeros((1, model.n_x + n_u))))
    if probe.shape != (1, model.n_features):
        raise ValueError(f"features must give {model.n_features} numbers per point (x, u)")


def _feature_box(features, x_lo, x_hi, u_lo, u_hi) -> tuple:
    return features.interval(np.column_stack([x_lo, u_lo]), np.column_stack([x_hi, u_hi]))


def _system(model, features, state_space, input_space, alpha) -> StochasticSystem:
    """The family of the credible set, or with ``alpha`` None the system of the mean."""
    noise = GaussianNoise(0.0, model.noise_cov)
    d = 0 if alpha is None else model.d
    rho = model.radius(alpha) if d else 0.0

    def step(x, u, w=None):
        x, u = np.atleast_2d(x), np.atleast_2d(u)
        f = features.evaluate(np.hstack(np.broadcast_arrays(x, u) if x.shape == u.shape else
                              [x, np.broadcast_to(u, (len(x), u.shape[1]))]))  # fmt: skip
        if not d:
            return f @ model.mean
        w = np.broadcast_to(np.atleast_2d(np.asarray(w, float)), (len(x), d))
        size = np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1.0)
        return np.einsum("ki,kij->kj", f, model.at(rho * w / size))

    def box(x_lo, x_hi, u_lo, u_hi):
        f_lo, f_hi = _feature_box(features, x_lo, x_hi, u_lo, u_hi)
        lo, hi = model.mean_range(f_lo, f_hi)
        if d:
            wide = model.state_range(f_lo, f_hi, alpha)
            lo, hi = lo - wide, hi + wide
        return lo, hi

    nominal = DiscreteTimeSystem(
        step, state_space, input_space,
        disturbance=Box(-np.ones(d), np.ones(d)) if d else None,
        name="learned model" if not d else "learned models of the credible set",
    )  # fmt: skip
    return StochasticSystem.from_nominal(nominal, noise, nominal_box=box)


def credible_set_system(
    model: BayesianLinearModel, features, state_space, input_space, *, alpha: float
) -> StochasticSystem:
    """:math:`x^+ = \\theta(v)^\\top f(x, u) + w` with a worst-case :math:`v \\in [-1, 1]^d`, where
    :math:`\\theta(v)` runs through the whole credible set :math:`\\Theta`.

    The real system is this one for one fixed :math:`v`, if its parameter lies in
    :math:`\\Theta`. A controller of the family is therefore a controller of the real system;
    that the family may change :math:`v` at every step only makes it harder. ``features``: an
    object with ``evaluate(z)`` and ``interval(lo, hi)`` for :math:`z = (x, u)`, such as
    :class:`~ddma.methods.matrix_zonotope_nonlinear.MonomialBasis`.
    For :func:`~ddma.core.interval_abstraction` the noise covariance must be diagonal."""
    _checked(model, features, input_space.dim)
    model.radius(alpha)  # checks alpha
    return _system(model, features, state_space, input_space, alpha)


def credible_assumption(model: BayesianLinearModel, alpha: float) -> Assumption:
    """What the step from the credible set to the real system rests on. Its confidence
    :math:`1 - \\alpha` is a posterior probability: it depends on the prior, and it is not a
    probability over the data."""
    model.radius(alpha)
    return Assumption(
        "credible_set",
        "the parameter theta is a draw from the Gaussian prior, or lies in the credible set for "
        "another reason; the features and the noise covariance are exact; the noise is "
        "independent over time",
        parameters={"data": model.n_data, "unknown": model.d, "alpha": float(alpha)},
        certified=False,
        confidence=1.0 - float(alpha),
        source=Citation(SCHOEN, "Sec. III, eq. (7), corrected"),
        results=(RESULT,),
    )


# ------------------------------------------------------------------ the abstraction
def _errors(model, features, X, U, enabled, alpha) -> np.ndarray:
    """:math:`\\delta(q, p)` for all inputs of the cell :math:`p` and states of :math:`q`."""
    error = np.zeros(enabled.shape)
    q, p = np.nonzero(enabled)
    for start in range(0, q.size, _CHUNK):
        at = slice(start, start + _CHUNK)
        f_lo, f_hi = _feature_box(features, *X.cell_boxes(q[at]), *U.cell_boxes(p[at]))
        gap = model.gap_range(f_lo, f_hi, alpha)
        error[q[at], p[at]] = np.minimum(overlap_error(gap), 1.0)
    return error


def credible_set_abstraction(
    model: BayesianLinearModel, features, X, U, *, alpha: float, state_space=None,
    input_space=None, enabled=None, chunk: int = 2_000_000,
) -> Abstraction:  # fmt: skip
    """The finite model of all systems of the credible set ([schoen2024bayesian], Thms. 4, 5), and
    the relation that carries its bounds over to each of them.

    - ``model``, ``features``: see :func:`credible_set_system`. The noise covariance must be
      diagonal: change the coordinates first when it is not;
    - ``X``, ``U``, ``enabled``, ``chunk``: as in :func:`ddma.core.interval_abstraction`, which
      builds the model of the posterior mean. ``U`` may be a
      :class:`~ddma.core.FinitePointPartition` of input values;
    - ``alpha``: :math:`1 - \\alpha` is the posterior probability of the credible set;
    - ``state_space``, ``input_space``: default :math:`\\mathbb R^n`, and the inputs that ``U``
      covers.

    The bounds hold for every parameter of the credible set; :func:`credible_assumption` states
    what makes the real system one of them. Its probability is kept apart from the
    probabilities of the model.

    The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed. The error
    :math:`\\delta` of a cell is the largest one over the cell. It grows with
    :math:`|f(x, u)|`, so it is small only where the features are small against what the data
    have covered."""
    if not isinstance(model, BayesianLinearModel):
        raise TypeError("model must be a BayesianLinearModel")
    if np.count_nonzero(model.noise_cov - np.diag(np.diag(model.noise_cov))):
        raise ValueError(
            "the finite model needs a diagonal noise covariance: change the coordinates of the "
            "state so that it becomes diagonal, and fit the model there"
        )
    n = model.n_x
    if state_space is None:
        state_space = Box(np.full(n, -np.inf), np.full(n, np.inf))
    if input_space is None:
        input_space = U.set if isinstance(U, FinitePointPartition) else Box(U.lo, U.hi)
    family = credible_set_system(model, features, state_space, input_space, alpha=alpha)
    nominal = _system(model, features, state_space, input_space, None)
    base = interval_abstraction(nominal, X, U, enabled=enabled, chunk=chunk)
    known, K = base.abstract.stochastic_transitions(), X.n_cells
    mask = known.enabled_mask[:K]
    error = np.vstack([_errors(model, features, X, U, mask, alpha), np.zeros(U.n_cells)])
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, CellInputs(U))
    guarantee = Guarantee(
        RelationHolds(relation),
        sources=(
            Citation(SCHOEN, "Thm. 5, with the exact maximum and the corrected set"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096", "R-0090"),
        note="for every parameter of the credible set, which may even change from step to step; "
        "that the real parameter lies in the set is a separate assumption "
        "(credible_assumption); not rounded outward",
    )
    return Abstraction(
        with_output(family, labels, witness.abstract_state),
        FiniteStochasticSystem(OverlapTransitions(known, error), output_space=labels),
        relation,
        (guarantee,),
        Method("ddma.methods.credible_set_abstraction", parameters={"alpha": float(alpha)}),
    )
