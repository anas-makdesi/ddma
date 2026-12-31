"""How far a finite chain or a bounded-noise model is from a random system (roadmap M4;
theory page ``R-0096``).

Three ways to say it, each with its own guarantee:

- **Closeness with a small failure probability**: the relation kind
  ``"stochastic_simulation"`` with precision :math:`(\\varepsilon, \\delta)`
  (`haesaert2017verification`, Def. 9). In every step the two systems can be run together so
  that they stay related with probability at least :math:`1 - \\delta`. :func:`smallest_delta`
  computes the least :math:`\\delta` between two finite models, :func:`markov_abstraction`
  builds a chain with one representative per cell and bounds its :math:`\\delta`.
- **Error on a probability**: :func:`lipschitz_error`, from Lipschitz constants of the density
  (`soudjani2013adaptive`, Thm. 3.2, 3.6).
- **Noise cut off at a box**: :func:`with_bounded_noise` turns the noise into a bounded
  disturbance, so that every worst-case method of ddma applies, and
  :func:`bounded_noise_guarantee` gives the probability :math:`p^N` that the result holds for
  the random system.
"""

from __future__ import annotations

import numpy as np

from ..bound.dynamics import BoxDynamics, PointDynamics, SetDynamics, box_successors
from ..capability import has
from ..finite_model.finite_stochastic import MarkovTransitions, largest_flow
from ..finite_model.random_abstraction import (
    _HAESAERT,
    _RESULT,
    APPROXIMATE,
    CoupledWitness,
    FiniteStochasticDynamics,
    _cell_targets,
    _check_inputs,
    _check_random_kind,
    _enabled,
    _grid,
    _landing_rows,
    _record,
    _steps,
    next_state_law,
)
from ..geometry.sets import Box
from ..guarantee.abstractions import Abstraction, Method
from ..guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    ProbabilityError,
    RelationHolds,
    SatisfiedWithProbability,
    SpecificationSatisfied,
)
from ..system.noise import BoxProbability, clopper_pearson
from ..system.statespace import DiscreteTimeSystem
from ..system.stochastic import LandingProbability, LandingRanges, StochasticSystem
from ..system.timedomain import Uncertainty
from .falsify import Counterexample, Game, _concrete_inputs, _points, _subset
from .relations import Distance, Equal, Precision, Relation, RelationError, _single_valued

__all__ = [
    "bounded_noise_guarantee",
    "density_slope",
    "largest_coupling",
    "lipschitz_error",
    "markov_abstraction",
    "smallest_delta",
    "total_variation_bound",
    "with_bounded_noise",
]

_SOUDJANI = "soudjani2013adaptive"

# ------------------------------------------------------------------ (epsilon, delta)


def largest_coupling(p, q, related=None) -> float:
    """The largest probability :math:`W(R)` over all joint laws :math:`W` of two finite
    distributions ``p`` (m,) and ``q`` (n,): how likely the two can be kept in the relation
    ``related`` (m, n) (default: equality; then it is :math:`\\sum_i \\min(p_i, q_i)`).
    The :math:`\\delta`-lifting of `haesaert2017verification`, Def. 8, exists for
    :math:`\\delta \\ge 1 - W(R)` and no smaller one."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    for v in (p, q):
        if v.ndim != 1 or np.any(v < 0) or not np.isclose(v.sum(), 1.0, atol=1e-9):
            raise ValueError("a distribution has entries >= 0 with sum 1")
    if related is None:
        if p.shape != q.shape:
            raise ValueError("equality needs distributions on the same states")
        return float(min(np.minimum(p, q).sum(), 1.0))
    related = np.asarray(related, bool)
    if related.shape != (p.size, q.size):
        raise ValueError(f"related must have the shape ({p.size}, {q.size})")
    return float(min(largest_flow(p, q, related), 1.0))


def total_variation_bound(law, lower, upper) -> np.ndarray:
    """A bound of the total variation distance between a distribution ``law`` and every
    distribution between ``lower`` and ``upper`` (arrays that broadcast to one shape; the last axis
    lists the outcomes, the others are rows). With the largest fall
    :math:`a_j = (\\hat\\kappa_j - \\underline\\kappa_j)^+` and the largest rise
    :math:`b_j = (\\overline\\kappa_j - \\hat\\kappa_j)^+` of each outcome it is

    .. math:: \\min_{\\theta \\in [0, 1]} \\sum_j \\max(\\theta a_j, (1 - \\theta) b_j).

    :math:`\\theta = 1` and :math:`\\theta = 0` give the sum of all falls and of all rises, and
    :math:`\\theta = 1/2` half the sum of the larger ones (``R-0285``, items 2 and 3: at most
    :math:`\\max_j a_j b_j / (a_j + b_j)` more than the largest distance)."""
    law, lower, upper = np.broadcast_arrays(*(np.asarray(v, float) for v in (law, lower, upper)))
    fall, rise = np.maximum(law - lower, 0.0), np.maximum(upper - law, 0.0)
    both = fall + rise
    bend = np.divide(rise, both, out=np.zeros_like(both), where=both > 0)
    # slope at theta: the sum of a_j with a smaller bend minus the sum of b_j with a larger one
    order = np.argsort(bend, axis=-1, kind="stable")
    slope = np.cumsum(np.take_along_axis(both, order, -1), -1) - rise.sum(-1, keepdims=True)
    first = np.argmax(slope >= 0, axis=-1)[..., None]
    theta = np.take_along_axis(np.take_along_axis(bend, order, -1), first, -1)
    # every theta gives a bound, so a rounding error in theta does no harm
    best = np.maximum(theta * fall, (1.0 - theta) * rise).sum(axis=-1)
    return np.minimum(np.minimum(best, np.minimum(fall.sum(-1), rise.sum(-1))), 1.0)


def smallest_delta(abstract: MarkovTransitions, concrete: MarkovTransitions, related=None):
    """``(delta, answers)``: the least :math:`\\delta` for which the relation ``related``
    (abstract states, concrete states; default: equality) is a relation of
    `haesaert2017verification`, Def. 9, between two finite models with one distribution per pair,
    and the concrete input ``answers[q_a, q_c, p]`` that reaches it (-1: not a related pair or
    not enabled). For every related pair and every enabled abstract input the best concrete input
    is taken. ``delta`` is 1 when some pair has no concrete input at all. Outputs are not
    compared: ``related`` must already contain only pairs with close enough outputs."""
    for m in (abstract, concrete):
        if not getattr(m, "one_law", False):
            raise TypeError("smallest_delta needs one distribution per pair (MarkovTransitions)")
    na, nc = abstract.n_states, concrete.n_states
    if related is None:
        if na != nc:
            raise ValueError("equality needs models with the same states")
        related = np.eye(na, dtype=bool)
    related = np.asarray(related, bool)
    if related.shape != (na, nc):
        raise ValueError(f"related must have the shape ({na}, {nc})")
    answers = np.full((na, nc, abstract.n_inputs), -1)
    delta = 0.0
    for a, c in zip(*np.nonzero(related)):
        rows = [
            (u, concrete.row(c * concrete.n_inputs + u))
            for u in np.flatnonzero(concrete.enabled_mask[c])
        ]
        for p in np.flatnonzero(abstract.enabled_mask[a]):
            law = abstract.row(a * abstract.n_inputs + p)
            best = -1.0
            for u, row in rows:
                mass = largest_coupling(law, row, related)
                if mass > best:
                    best, answers[a, c, p] = mass, u
            delta = max(delta, 1.0 - max(best, 0.0))
    return float(delta), answers


def _check_stochastic(concrete, abstract, relation: Relation) -> None:
    """:math:`(\\varepsilon, \\delta)`-stochastic simulation ([haesaert2017verification],
    Def. 9): the side conditions that do not depend on the dynamics.

    - The abstraction is on the left, and the relation is one-sided.
    - Both systems have one law per state and input (gMDPs, Def. 2 of the source): no
      worst-case disturbance, and a finite model has one distribution per pair. The
      abstraction may be finite, random or without noise.
    - Outputs are compared by a distance, or are equal with :math:`\\varepsilon = 0`.

    That the next states can be kept related with probability at least :math:`1 - \\delta` is
    what the relation's guarantee asserts; :func:`ddma.core.check_relation` tests it at
    points."""
    _check_random_kind(concrete, abstract, relation, finite=False)
    if not isinstance(relation.output_match, (Equal, Distance)):
        raise RelationError(f"a {APPROXIMATE} compares outputs by Equal or a Distance")
    if getattr(concrete, "disturbance", None) is not None or getattr(concrete, "n_w", 0):
        raise RelationError(
            f"a {APPROXIMATE} is defined for systems without a worst-case disturbance (Haesaert "
            "et al. 2017, Def. 2); use a probabilistic_alternating_simulation"
        )
    for system in (concrete, abstract):
        if has(system, FiniteStochasticDynamics) and not system.stochastic_transitions().one_law:
            raise RelationError(
                f"a {APPROXIMATE} needs one distribution per state and input (Haesaert et al. "
                "2017, Def. 2), not a set of them"
            )


def _moves_stochastic(game: Game, x, x_a) -> None:
    """The move condition at one state: the law of the related abstract state after a concrete
    step must be within :math:`\\delta` of the model's row. For a relation with a joint law, see
    :func:`_moves_coupled`."""
    if has(game.relation.witness, CoupledWitness):
        return _moves_coupled(game, x, x_a)
    if not _single_valued(game.relation.witness):
        raise NotImplementedError("the falsifier needs a functional witness or a joint law")
    if not has(game.abstraction.abstract, FiniteStochasticDynamics):
        raise NotImplementedError(
            "the falsifier needs a finite abstract system, or a witness with a joint law "
            "(CoupledWitness)"
        )
    r, conc = game.relation, game.abstraction.concrete
    model = game.abstraction.abstract.stochastic_transitions()
    for p in _subset(np.flatnonzero(model.enabled_mask[int(x_a)]), game.abstract_inputs, game.rng):
        row = model.row(int(x_a) * model.n_inputs + int(p))
        answer = r.interface.concrete_inputs(x, x_a, p)
        if answer is None:
            game.violate(Counterexample("not_enabled", x, x_a, p))
            continue
        for u in _concrete_inputs(answer, game.concrete_inputs, game.rng):
            law = next_state_law(conc, r.witness, x, u)
            law = np.append(law, np.zeros(max(row.size - law.size, 0)))
            game.report.n_moves += 1
            if law.size > row.size or np.minimum(row, law).sum() < 1 - r.precision.delta - 1e-9:
                game.violate(Counterexample("distribution", x, x_a, p, u))


#: failure probability of one test of :func:`_moves_coupled`
_TEST_BETA = 1e-6


def _moves_coupled(game: Game, x, x_a) -> None:
    """The move condition of a relation with a joint law, by simulation: the share of
    ``game.successors`` steps after which the pair is no longer related refutes
    :math:`\\delta` when its Clopper-Pearson interval at level :math:`10^{-6}` lies above it.
    Not tested: that the draws of the witness have the law of the abstract system."""
    r, conc, abst = game.relation, game.abstraction.concrete, game.abstraction.abstract
    if has(abst, FiniteStochasticDynamics):
        inputs = _subset(abst.enabled(x_a), game.abstract_inputs, game.rng)
    else:
        inputs = _points(abst.input_space, game.rng, game.abstract_inputs or 1)
    for u_a in inputs:
        answer = r.interface.concrete_inputs(x, x_a, u_a)
        if answer is None:
            game.violate(Counterexample("not_enabled", x, x_a, u_a))
            continue
        for u in _concrete_inputs(answer, game.concrete_inputs, game.rng):
            left = 0
            for _ in range(game.successors):
                x_next = conc.sample_step(game.rng, x, np.atleast_1d(u))
                new = r.witness.next_abstract_state(game.rng, x_next, x, x_a, u_a, u)
                left += not r.witness.contains(x_next, new)
            game.report.n_moves += game.successors
            low, _ = clopper_pearson(left, game.successors, _TEST_BETA)
            if low > r.precision.delta:
                game.violate(Counterexample("distribution", x, x_a, u_a, u))


def markov_abstraction(system, X, U, *, enabled=None, chunk: int = 2_000_000) -> Abstraction:
    """A chain with one distribution per cell and input, taken at the centre of the state cell
    and of the input cell, with the relation ``"stochastic_simulation"`` for equal cells
    (:math:`\\varepsilon = 0`) and a :math:`\\delta` that holds for every state of the cell and
    every input of the input cell.

    With :math:`\\underline\\kappa \\le \\kappa \\le \\overline\\kappa` the bounds of
    :meth:`~ddma.core.StochasticSystem.landing_range` and :math:`\\hat\\kappa` the row at the
    centre, :math:`\\delta` is the largest :func:`total_variation_bound` of
    :math:`\\hat\\kappa` over all cells and inputs (``R-0096``, item 8; ``R-0285``, item 2). The
    arguments are those of :func:`~ddma.core.interval_abstraction`; the system has no worst-case
    disturbance and a known law. The state for the outside of the grid has no enabled input: a run
    that leaves the grid counts as failed.

    :func:`~ddma.core.interval_abstraction` keeps the bounds per cell instead of one number, so
    its probability bounds are usually tighter; this form gives a model without sets."""
    X, enabled = _grid(X), _enabled(enabled, X, U)
    if getattr(system, "n_w", 0):
        raise ValueError(
            "a chain has one law per state and input: the system has a disturbance "
            "(use interval_abstraction)"
        )
    if not (has(system, LandingRanges) and has(system, LandingProbability)):
        raise TypeError("the system must offer LandingRanges and a known law")
    _check_inputs(U, system.input_space)
    K, P = X.n_cells, U.n_cells
    t_lo, _, t_inner = _cell_targets(X)
    count, idx, prob, delta = np.zeros((K + 1) * P, np.int64), [], [], 0.0
    for pairs, lo, hi in _landing_rows(system, X, U, enabled, None, chunk):
        x, u = (0.5 * np.add(*part.cell_boxes(k)) for part, k in ((X, pairs // P), (U, pairs % P)))
        row = np.array(system.landing_probability(x, u, (t_lo, t_inner)), float)
        row[:, -1] = np.maximum(1.0 - row[:, -1], 0.0)
        row /= row.sum(axis=1, keepdims=True)
        delta = max(delta, float(total_variation_bound(row, lo, hi).max(initial=0.0)))
        k, col = np.nonzero(row)
        count[pairs] = np.bincount(k, minlength=pairs.size)
        idx.append(col)
        prob.append(row[k, col])
    model = MarkovTransitions(
        P,
        np.append(0, np.cumsum(count)),
        np.concatenate(idx) if idx else np.zeros(0, np.int64),
        np.concatenate(prob) if prob else np.zeros(0),
    )

    def guarantee(relation):
        return Guarantee(
            RelationHolds(relation),
            sources=(Citation(_HAESAERT, "Def. 9, Thm. 7"),),
            results=(_RESULT, "R-0090", "R-0285"),
            note="noise independent over time; delta computed without outward rounding",
        )

    return _record(
        system, X, U, APPROXIMATE, model, Precision(0.0, min(delta, 1.0)), guarantee,
        Method("ddma.core.markov_abstraction"),
    )  # fmt: skip


# ------------------------------------------------------------------ error on a probability


def lipschitz_error(
    X, horizon: int, lipschitz, *, norm=2, specification: str = "safety"
) -> tuple[float, Guarantee]:
    """``(error, guarantee)`` for a system without inputs, or with one fixed input:
    :math:`|\\Pr(x_0, \\dots, x_N \\in S) - \\hat p| \\le N \\max_i h_i\\, \\mathcal L(S)\\,
    d_i`, with :math:`\\hat p` the probability on the chain that has one representative state per
    cell of ``X`` (`soudjani2013adaptive`, Thm. 3.2 for one constant, Thm. 3.6 for one per
    cell).

    - ``X``: the grid, or boxes of different sizes, whose cells make up the safe
      set :math:`S` exactly;
    - ``lipschitz``: :math:`h`, a number or one per cell, with
      :math:`|t(\\bar x \\mid x) - t(\\bar x \\mid x')| \\le h_i \\|x - x'\\|` for all
      :math:`x, x'` of cell :math:`i` and all :math:`\\bar x \\in S`, where :math:`t` is the
      density of the next state. It is taken from the caller; :func:`density_slope` can show
      that it is too small;
    - ``norm``: the norm of :math:`\\|x - x'\\|`; :math:`d_i` is the diameter of cell
      :math:`i` in it, and :math:`\\mathcal L(S)` the volume of :math:`S`.

    The error can exceed 1; it then says nothing."""
    N = _steps(horizon)
    X = _grid(X)
    h = np.asarray(lipschitz, float)
    if h.shape not in ((), (X.n_cells,)) or not np.all(np.isfinite(h)) or np.any(h < 0):
        raise ValueError("lipschitz must be a number >= 0, or one per cell")
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    d = np.linalg.norm(hi - lo, ord=norm, axis=1)
    error = float(N * np.max(h * d) * np.prod(np.subtract(X.hi, X.lo)))
    guarantee = Guarantee(
        ProbabilityError(specification, N, error),
        assumptions=(
            Assumption(
                "density_lipschitz",
                "|t(z | x) - t(z | x')| <= h_i ||x - x'|| for x, x' in cell i, z in the safe set",
                parameters={"h": h, "norm": norm},
                source=Citation(_SOUDJANI, "Assumptions 1, 3"),
            ),
        ),
        sources=(Citation(_SOUDJANI, "Thm. 3.2" if h.ndim == 0 else "Thm. 3.6"),),
        results=(_RESULT,),
    )
    return error, guarantee


def density_slope(system: StochasticSystem, X, rng, n: int = 1000, *, u=None, norm=2) -> float:
    """The largest slope :math:`|\\kappa(A_j \\mid x) - \\kappa(A_j \\mid x')| /
    (\\mathcal L(A_j) \\|x - x'\\|)` seen over ``n`` random pairs of states of one cell and all
    cells :math:`A_j` of ``X``. Every Lipschitz constant ``h`` that :func:`lipschitz_error` may
    use is at least this large, so a smaller one is refuted; a larger one is not proven."""
    X = _grid(X)
    lo, hi = X.cell_boxes(rng.integers(0, X.n_cells, size=int(n)))
    x, y = (lo + (hi - lo) * rng.random(lo.shape) for _ in range(2))
    u = np.zeros(system.n_u) if u is None else np.ravel(u)
    t_lo, _, t_inner = (t[:-1] for t in _cell_targets(X))
    a, b = (np.asarray(system.landing_probability(z, u, (t_lo, t_inner))) for z in (x, y))
    volume = np.prod(np.subtract(*reversed(X.cell_boxes(np.arange(X.n_cells)))), axis=1)
    distance = np.linalg.norm(x - y, ord=norm, axis=1)
    ok = distance > 0
    return float(np.max(np.abs(a - b)[ok] / volume / distance[ok, None], initial=0.0))


# ------------------------------------------------------------------ noise cut off at a box


class _BoundedNoiseSystem(DiscreteTimeSystem):
    """:math:`x^+ = f_0(x, u, w) + s \\odot \\varsigma` with :math:`\\varsigma` in a box, whose
    successors over a cell lie in the noise-free box plus the box of the scaled noise."""

    def capabilities(self) -> tuple:
        return (PointDynamics, BoxDynamics, SetDynamics)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Box of the successors over rows of box pairs."""
        args = [np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi, u_lo, u_hi)]
        form, support = self.dynamics.form, self.disturbance.support
        z_lo, z_hi = support.lo[-self.n_x :], support.hi[-self.n_x :]
        m_lo, m_hi = form.nominal_box(*args)
        s_lo, s_hi = form.scale_bounds(*args)
        lo = m_lo + np.minimum(s_lo * z_lo, s_hi * z_lo)
        hi = m_hi + np.maximum(s_lo * z_hi, s_hi * z_hi)
        if form.clip_to is not None:
            lo, hi = (np.clip(v, form.clip_to.lo, form.clip_to.hi) for v in (lo, hi))
        return lo, hi

    def successors(self, x_set, u_set):
        """A box that contains every successor of the two sets."""
        return box_successors(self, x_set, u_set)


class _NoiseAsDisturbance:
    """``f(x, u, (w, noise))`` on rows."""

    def __init__(self, dynamics, n_w: int):
        self.form, self.n_w = dynamics, n_w

    def __call__(self, X, U, V):
        return self.form(X, U, V[:, : self.n_w], V[:, self.n_w :])


def with_bounded_noise(system: StochasticSystem, noise_box: Box):
    """``(bounded, p)``: the system with its noise turned into a disturbance that may take every
    value of ``noise_box``, and the probability :math:`p` that one draw of the noise lies in that
    box.

    ``bounded`` is a :class:`~ddma.core.DiscreteTimeSystem` with the disturbance
    :math:`(w, \\varsigma)`, so the methods for worst-case systems accept it; it offers
    :class:`~ddma.core.BoxDynamics` when the random system bounds its noise-free part over a
    cell. What such a method proves for ``bounded`` over :math:`N` steps holds for the random
    system with probability at least :math:`p^N`: :func:`bounded_noise_guarantee`."""
    if not isinstance(system, StochasticSystem):
        raise TypeError("with_bounded_noise needs a StochasticSystem")
    if not has(system.law, BoxProbability):
        raise TypeError("the probability of the box needs a law with box probabilities")
    if not isinstance(noise_box, Box) or noise_box.dim != system.n_noise:
        raise ValueError(f"noise_box must be a Box of dimension {system.n_noise}")
    if not (np.all(np.isfinite(noise_box.lo)) and np.all(np.isfinite(noise_box.hi))):
        raise ValueError("noise_box must be bounded")
    lo, hi = noise_box.lo, noise_box.hi
    if system.n_w:
        W = getattr(system.disturbance, "support", None)
        if not isinstance(W, Box):
            raise TypeError("the disturbance set must be a Box")
        lo, hi = np.append(W.lo, lo), np.append(W.hi, hi)
    p = float(np.ravel(system.law.box_probability(noise_box.lo[None], noise_box.hi[None]))[0])
    form = system.noise_form
    cls = _BoundedNoiseSystem if form is not None and form.has_range else DiscreteTimeSystem
    bounded = cls(
        _NoiseAsDisturbance(system.dynamics, system.n_w),
        system.state_space,
        system.input_space,
        disturbance=Uncertainty(Box(lo, hi)),
        n_w=system.n_w + system.n_noise,
        output_space=system.output_space,
        initial=system.initial,
        time=system.time,
        measurement_noise=system.measurement_noise,
        output_map=system.output_map,
        name=system.name,
        state_names=system.state_names,
        input_names=system.input_names,
    )
    return bounded, p


def bounded_noise_guarantee(guarantee: Guarantee, p: float, horizon: int) -> Guarantee:
    """From a guarantee for the system with bounded noise to one for the random system.

    ``guarantee``: that a controller satisfies a specification for every disturbance of
    ``bounded`` (claim :class:`~ddma.core.SpecificationSatisfied`), where ``bounded`` and ``p``
    come from :func:`with_bounded_noise`. ``horizon``: the number of steps after which the
    specification is decided. The same controller then satisfies it for the random system with
    probability at least :math:`p^N` (``R-0096``, item 5). For a goal without a time limit the
    number tends to 0 and nothing is claimed."""
    if not isinstance(guarantee, Guarantee) or not isinstance(
        guarantee.claim, SpecificationSatisfied
    ):
        raise TypeError("give the guarantee that a controller satisfies its specification")
    N = _steps(horizon)
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    return Guarantee(
        SatisfiedWithProbability(guarantee.claim.specification, float(p) ** N, N),
        assumptions=(
            Assumption(
                "noise_independent",
                "the noise is independent over time, and one draw lies in the box with "
                "probability at least p",
                parameters={"p": float(p)},
            ),
        ),
        sources=(Citation(_HAESAERT, "Ex. 5, Thm. 3"),),
        depends_on=(guarantee,),
        results=(_RESULT,),
    )
