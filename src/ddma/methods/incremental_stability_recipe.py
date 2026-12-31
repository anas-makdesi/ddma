"""Symbolic models of incrementally stable systems (Pola, Girard and Tabuada 2008; Tabuada
2009 Thm. 11.26) in the safety task (model track).

``ddma.incremental_stability.safety``: a quadratic incremental Lyapunov function from the
entry's Jacobian bounds (the same knowledge as Anas Makdesi's bounded-derivative methods,
``ddma.jacobian_image.safety`` and ``ddma.symbolic.bounded_derivatives``), the lattice of X
with 4 points per axis per budget cell (about the evaluation count of the grid methods), the
smallest precision the quantisation allows (with the entry's additive disturbance), and the
maximal safety controller refined through the relation. Discrete-time analogue with a
disturbance term and bounds on X only: ddma's [elementary] steps (R-0042 page), so the
guarantee is ``new_unproven``.

Applies only where the entry's state Jacobian bounds admit a quadratic metric in which the
step map contracts (incremental stability); elsewhere the source's assumption fails.

``ddma.incremental_stability.reach``: the same model (no design-grid choice of the metric:
the SDP's first candidate) in the reach-avoid task; target and avoid set put on the lattice
points through their relation balls, the reach-avoid fixed point, and the controller that
tracks a related lattice point (FP-7: theory register R-0057, R-0058; ``new_unproven``).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Box, Citation
from ..core.guarantee.builders import Scope

_CERTS: dict = {}
MAX_N_X = 4


def _certificate(view, objective=None, tag=None):
    """The entry's certificate (cached per entry and ``tag``); ``objective`` picks among the
    SDP's candidate metrics (see
    :func:`ddma.methods.incremental_stability.incremental_certificate`)."""
    from .incremental_stability import incremental_certificate

    k = knowledge(view)
    key = (view.id, k.J_lo.tobytes(), k.J_hi.tobytes(), tag)
    if key not in _CERTS:
        n = k.J_lo.shape[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _CERTS[key] = incremental_certificate(
                    k.J_lo[:, :n], k.J_hi[:, :n], time="discrete", region=view.sets["X"],
                    objective=objective,
                )  # fmt: skip
        except (ValueError, ImportError) as e:
            _CERTS[key] = str(e)
    return _CERTS[key]


def _applies(b):
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    if k.J_lo.shape[0] > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    c = _certificate(b)
    if isinstance(c, str):
        return f"not incrementally stable over the Jacobian bounds: {c}"
    return None


@register(
    "ddma.incremental_stability.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    version="3",  # 2: maximum norm, as in the paper (was Euclidean, the book's; 2026-12-11)
    # 3: the relation carries its witness and interface (FP-7); no number changes
    sources=[
        Citation("pola2008approximately", "Thm. 4.1, (4.3), (4.4)"),
        Citation("tabuada2009verification", "Def. 11.11, Thm. 11.12, 11.26, Thm. 6.6"),
    ],
    parameters={
        "metric": "V = ||x - x'||_P, P by SDP over the vertices of the state Jacobian bounds; "
        "of the SDP's candidate metrics, the one whose controller covers most of a 41^n "
        "design grid (6^n above 3 states) of the safe set (no evaluation data)",
        "lattice": "options['lattice_points'] (default 4 x budget cells) points per axis of X "
        "(spacing = widest side / points): one evaluation per lattice point and input, so "
        "about as many evaluations as the 3^n points per cell of ddma.jacobian_image.safety",
        "distance": "maximum norm on states and inputs (the paper's); precision eps and "
        "quantisation eta in it, lattice spacing 2 eta",
        "precision": "smallest eps allowed by the quantisation and the disturbance",
        "inputs": "options['input_cells'] (default 5) points per input axis, ends included; "
        "a finite input set uses its own points",
        "time": "discrete-time analogue with disturbance term [elementary, R-0042]",
    },
    description="lattice symbolic model of an incrementally stable system "
    "(Pola-Girard-Tabuada 2008; Tabuada 2009 Thm. 11.26, discrete-time analogue): quadratic "
    "incremental Lyapunov function from the entry's Jacobian bounds, nearest-point "
    "transitions, maximal safety controller refined through R_eps",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with 2^k LMIs of size 2 n_x (k uncertain Jacobian entries)",
                None,
                "derived: bisection on the contraction factor, then 8 condition-number SDPs",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| |P| c_f): one step per lattice point and input",
                None,
                "derived: nearest lattice point by rounding",
            ),
            ComplexityStep(
                "synthesis", "O(|L| |P| T)", None, "derived: greatest fixed point, T rounds"
            ),
        )
    ),
)
def _incremental_safety(view, ctx):
    from .incremental_stability import build_symbolic_model, safety_controller

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    X, U = view.sets["X"], view.sets["U"]
    S = view.spec.sets["safe"]

    def step(P, u):
        Us = np.tile(np.asarray(u, float), (len(P), 1))
        return np.asarray(sysm.step(P, Us, np.zeros((len(P), n_w))), float)

    cells = int(ctx.budget.options.get("lattice_points", 4 * int(ctx.budget.cells)))
    k_u = int(ctx.budget.options.get("input_cells", 5))
    inputs = input_points(U, k_u)
    h = float(np.max(np.asarray(X.hi) - np.asarray(X.lo))) / cells
    eta = h / 2  # maximum norm: lattice spacing 2 eta (Pola, Girard, Tabuada 2008, (4.3))
    W = Box(k.w_lo, k.w_hi)
    # design points (a regular grid of the safe box; no evaluation data): the candidate
    # metric whose controller covers most of them is kept
    side = 41 if n <= 3 else 6  # the grid has side^n points
    axes = [np.linspace(S.lo[j], S.hi[j], side) for j in range(n)]
    design = np.array(np.meshgrid(*axes, indexing="ij")).reshape(n, -1).T

    def coverage(cert):
        try:
            mdl = build_symbolic_model(step, cert, inputs, X, eta=eta, disturbance=W)
            return float(np.mean(safety_controller(mdl, S).contains(design)))
        except ValueError:
            return -1.0

    c = _certificate(view, coverage, (cells, k_u))
    model = build_symbolic_model(step, c, inputs, X, eta=eta, disturbance=W)
    ctrl = safety_controller(model, S)
    metrics = {
        "n_samples": model.n_states * model.n_inputs,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_inputs,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": model.eps,
        "contraction_factor": c.rate,
    }
    notes = (
        f"contraction factor {c.rate:.4g} in the metric P (condition number "
        f"{np.linalg.cond(c.P):.3g}); eps = {model.eps:.4g} (maximum norm) with disturbance term "
        f"d = {model.disturbance:.3g}: the certified set is the union of the P-ellipsoids of "
        "radius alpha_lo eps around winning lattice points",
    )

    def rec():
        return model.as_abstraction(concrete_of(view))

    return Outcome(
        _summary(ctrl.guarantee),
        ctrl,
        metrics,
        "winning lattice points",
        notes,
        record=rec,
    )


def _applies_reach(b):
    from ..catalogue._reach import _needs_reach

    why = _needs_reach("jacobian")(b)
    if why:
        return why
    X = b.sets.get("X")
    if not (hasattr(X, "lo") and np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
        return "needs a bounded box state set X (the lattice domain)"
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    if k.J_lo.shape[0] > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    c = _certificate(b)
    if isinstance(c, str):
        return f"not incrementally stable over the Jacobian bounds: {c}"
    return None


@register(
    "ddma.incremental_stability.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies_reach,
    sources=[
        Citation("pola2008approximately", "Thm. 4.1, (4.3), (4.4)"),
        Citation("tabuada2009verification", "Def. 11.9, Prop. 11.10, Thm. 11.26, Thm. 6.10"),
        Citation("calbert2026characterizing", "Cor. 3.20 (HTML numbering)"),
    ],
    parameters={
        "metric": "V = ||x - x'||_P, P by SDP over the vertices of the state Jacobian bounds "
        "(the SDP's first candidate)",
        "lattice": "as ddma.incremental_stability.safety",
        "distance": "maximum norm (the paper's)",
        "specification": "target: lattice points whose relation ball lies in the target; "
        "avoid: points whose ball is not inside X or meets an avoid box",
        "controller": "reach-avoid fixed point on the model; the concrete controller tracks a "
        "related lattice point (abstract state as memory, R-0058)",
        "time": "discrete-time analogue with disturbance term [elementary, R-0042]",
    },
    description="lattice symbolic model of an incrementally stable system "
    "(Pola-Girard-Tabuada 2008, discrete-time analogue), reach-avoid fixed point on the "
    "relation balls, controller that tracks a related lattice point",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with 2^k LMIs of size 2 n_x (k uncertain Jacobian entries)",
                None,
                "derived: as ddma.incremental_stability.safety",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| |P| c_f): one step per lattice point and input",
                None,
                "derived: nearest lattice point by rounding",
            ),
            ComplexityStep(
                "synthesis", "O(|L| |P|) per worklist pass", None, "derived for ddma.reach_avoid"
            ),
        )
    ),
)
def _incremental_reach(view, ctx):
    from ..catalogue._reach import lattice_reach, lattice_reach_metrics
    from .incremental_stability import build_symbolic_model

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    X, U = view.sets["X"], view.sets["U"]

    def step(P, u):
        Us = np.tile(np.asarray(u, float), (len(P), 1))
        return np.asarray(sysm.step(P, Us, np.zeros((len(P), n_w))), float)

    cells = int(ctx.budget.options.get("lattice_points", 4 * int(ctx.budget.cells)))
    inputs = input_points(U, int(ctx.budget.options.get("input_cells", 5)))
    eta = float(np.max(np.asarray(X.hi) - np.asarray(X.lo))) / cells / 2
    c = _certificate(view)
    model = build_symbolic_model(step, c, inputs, X, eta=eta, disturbance=Box(k.w_lo, k.w_hi))
    ctrl, tr = lattice_reach(model, view)
    metrics, worst = lattice_reach_metrics(
        model, ctrl, model.n_inputs, np.sum(model.successor >= 0), model.eps, c.rate
    )
    notes = (
        f"contraction factor {c.rate:.4g} in the metric P; eps = {model.eps:.4g} (maximum "
        f"norm); {int(ctrl.domain.sum())} winning lattice points, at most {worst} steps to the "
        "target from them; the certified set is the union of the P-ellipsoids of radius "
        f"alpha_lo eps around winning lattice points ({n} states)",
    )

    def rec():
        return model.as_abstraction(concrete_of(view))

    return Outcome(_summary(tr.guarantee), tr, metrics, "winning lattice points", notes, record=rec)
