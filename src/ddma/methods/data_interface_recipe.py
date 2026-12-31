"""Catalogue recipes of symbolic control through an interface designed from one short recording
(Samari, Zaker and Lavaei, L4DC 2025, :mod:`ddma.methods.data_interface`).

- ``ddma.data_interface.safety`` (``invariant_set``) and ``ddma.data_interface.reach``
  (``reach_avoid``): the feedback and the metric from a few recorded transitions, the finite model
  on a lattice of X from the same transitions, the safety or reach-avoid fixed point, and the
  controller through the interface.

Both use the first ``2 (M + n_u)`` transitions of the entry's data (M monomials) and a bound on the
degree of the polynomial, and no Jacobian bounds. The transitions are single steps from random
states, not two trajectories; the method does not use their order. Entries with a disturbance
do not apply: the source assumes data and dynamics without noise.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Citation
from ..core.guarantee.builders import Scope
from .data_interface import CANCEL, SOURCE

MAX_N_X = 3
#: most lattice points (options["max_lattice"])
MAX_LATTICE = 200_000
#: most lattice points of the models that compare the candidate designs
COARSE_LATTICE = 20_000


def _degree(view):
    k = knowledge(view)
    if k.polynomial_degree is not None:
        return int(k.polynomial_degree)
    return 1 if "linear" in view.tags else None


def _common(view):
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if _degree(view) is None:
        return "needs a polynomial entry with a known bound on its degree"
    if k.w_lo is None or np.any(np.asarray(k.w_lo) != 0) or np.any(np.asarray(k.w_hi) != 0):
        return "needs a system without disturbance (the source's data and dynamics are exact)"
    if not hasattr(view.sets.get("U"), "lo"):
        return "needs a box input set"
    if view.n_x > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    return None


def _applies_safety(view):
    return _needs("safety", "bounded")(view) or _common(view)


def _applies_reach(view):
    from ..catalogue._reach import _needs_reach
    from ..core import is_discrete_time

    why = _needs_reach()(view)
    if why:
        return why
    if not is_discrete_time(view) or getattr(view.time, "period", None) is not None:
        return "needs a discrete-time entry (a sampled one is not a polynomial)"
    return _common(view)


def _design(view, ctx, coverage):
    """Recording, design of largest coverage on a coarse model, model on the final lattice."""
    from .data_interface import MatchingError, build_interface_model, design_interface, record
    from .matrix_zonotope_nonlinear import MonomialBasis

    X, U = view.sets["X"], view.sets["U"]
    basis = MonomialBasis.up_to_degree(view.n_x, 0, _degree(view))
    T = 2 * (len(basis) + view.n_u)
    Xd, Ud, Xn = ctx.data(T)
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    rec = record(Xd, Ud, Xn, basis, center=(lo + hi) / 2, scale=(hi - lo) / 2)
    inputs = input_points(U, int(ctx.budget.options.get("input_cells", ctx.budget.cells)))
    cap = int(ctx.budget.options.get("max_lattice", MAX_LATTICE))

    def model(design, per_axis, cap):
        # spacing h: per_axis points on the narrowest side of X, fewer if the lattice is too large
        h = max(float(np.min(hi - lo)) / per_axis, float((np.prod(hi - lo) / cap) ** (1 / len(lo))))
        eta = h / 2 * np.sqrt(len(lo))
        return build_interface_model(rec, design, inputs, X, U, eta=eta)

    per_axis = int(ctx.budget.options.get("lattice_points", 4 * ctx.budget.cells))

    def score(design):
        try:
            m = model(design, per_axis, min(cap, COARSE_LATTICE))
        except ValueError:  # no lattice point, or a precision too large for the candidate search
            return -np.inf
        # equal coverage (such as 0 everywhere): the smaller precision
        return coverage(m) - 1e-6 * m.eps / (1 + m.eps)

    try:
        design = design_interface(
            rec, rates=np.linspace(0.1, 0.95, 8), input_weights=(0.0, 0.1, 10.0), objective=score
        )
    except MatchingError as e:
        raise NotApplicable(str(e)) from None
    return rec, design, model(design, per_axis, cap)


def _metrics(rec, design, model, winning):
    return {
        "n_samples": len(rec.states),
        "representation_size": int(winning),
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_inputs,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": float(model.eps),
        "contraction_factor": float(design.certificate.rate),
    }


def _notes(rec, design, model):
    return (
        f"{len(rec.states)} transitions for {len(rec.basis)} monomials and {rec.n_u} inputs; "
        f"contraction factor {design.certificate.rate:.4g}, eps = {model.eps:.4g} (Euclidean); "
        f"{model.n_blocked} pairs disabled because the interface could leave U",
    )


_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "design", "O(K) semidefinite programs with blocks of size 2 n_x", None,
            "derived: K = 24, 8 contraction factors times 3 input weights",
        ),
        ComplexityStep(
            "abstraction", "O(|L| |P| (n_x + n_u) M) for |L| lattice points, |P| input points",
            None, "derived: one evaluation of the data's closed form per pair",
        ),
        ComplexityStep("synthesis", "O(|L| |P| T)", None, "derived: T rounds of the fixed point"),
    )
)  # fmt: skip
_SOURCES = [Citation(SOURCE, "Lemma 1, Thm. 1, Thm. 2, Remark 4"), Citation(CANCEL, "Thm. 2")]
_PARAMETERS = {
    "data": "the first 2 (M + n_u) transitions of the entry's data",
    "monomials": "all in the state up to the entry's polynomial_degree (1 for linear entries), "
    "centred and scaled to X",
    "design": "of the 24 candidates, the one that wins most lattice points on a coarser model",
    "lattice": "options['lattice_points'] (default 4 x budget cells) points on the narrowest side "
    "of X, at most options['max_lattice'] points",
    "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends included",
}


@register(
    "ddma.data_interface.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies_safety,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[*_SOURCES, Citation("tabuada2009verification", "Thm. 6.6")],
    parameters=_PARAMETERS,
    description="Samari, Zaker and Lavaei 2025: feedback that cancels the nonlinear terms and a "
    "simulation function from a few exact transitions, lattice model from the same transitions, "
    "maximal safety controller through the interface u = u_hat + k(x) - k(q) kept in U",
    complexity=_COMPLEXITY,
    version="1",
)
def _safety(view, ctx):
    from .data_interface import interface_safety_controller

    S = view.spec.sets["safe"]

    def coverage(m):
        return interface_safety_controller(m, S).n_winning / m.n_states

    rec, design, model = _design(view, ctx, coverage)
    ctrl = interface_safety_controller(model, S)
    return Outcome(
        _summary(ctrl.guarantee), ctrl, _metrics(rec, design, model, ctrl.n_winning),
        "winning lattice points", _notes(rec, design, model),
        record=lambda: model.as_abstraction(concrete_of(view)),
    )  # fmt: skip


@register(
    "ddma.data_interface.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies_reach,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=_SOURCES,
    parameters=_PARAMETERS,
    description="as ddma.data_interface.safety, with the reach-avoid fixed point and a controller "
    "that tracks a related lattice point",
    complexity=_COMPLEXITY,
    version="1",
)
def _reach(view, ctx):
    from ..catalogue._reach import lattice_reach

    def coverage(m):
        return float(np.mean(lattice_reach(m, view)[0].domain))

    rec, design, model = _design(view, ctx, coverage)
    ctrl, tracking = lattice_reach(model, view)
    return Outcome(
        _summary(tracking.guarantee), tracking,
        _metrics(rec, design, model, ctrl.domain.sum()), "winning lattice points",
        _notes(rec, design, model), record=lambda: model.as_abstraction(concrete_of(view)),
    )  # fmt: skip
