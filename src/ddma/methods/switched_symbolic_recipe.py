"""Symbolic models of incrementally stable switched systems (Girard, Pola and Tabuada 2010,
Thm. 4.1) in the safety and reach-avoid tasks (model track).

``ddma.switched_symbolic.safety``: for a switched entry whose modes are affine (tags
``switched`` and ``linear``, the modes as a finite input set), the step map of each mode of
the sampled entry (affine, read from n + 1 evaluations and checked on random points), a
common quadratic metric by SDP in which every mode contracts, the lattice of X for the
precision ``eps`` = (narrowest side of the safe set) / ``options['eps_fraction']``
(default 5) with the largest quantisation (4.1) allows, and the maximal safety controller
refined through the relation. The sampled entry is a discrete-time system, so the guarantee
rests on ddma's discrete-time analogue (R-0044 page) and is ``new_unproven``.

``ddma.switched_symbolic.reach``: the same model in the reach-avoid task, with the
reach-avoid controller of Girard 2012 Thm. 4.4 (safe set X minus the avoid boxes, both
contracted by ``eps``; ``eps`` from the narrowest side of the target).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._reach import _avoid_boxes
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Box, Citation, SwitchedSystem, is_discrete_time
from ..core.geometry.sets import FiniteSet
from ..core.guarantee.builders import Scope
from ..core.system.exponential import ExponentialOutOfRange

MAX_N_X = 4
MAX_POINTS = 2_000_000


def _switched(b):
    """The entry as a core switched system: mode ``m`` is the entry's system with its input
    held at the ``m``-th point of the finite input set (:meth:`ddma.core.SwitchedSystem.
    from_inputs`); on the model track ``b.system`` is the sampled entry."""

    return SwitchedSystem.from_inputs(b.system, b.sets["U"])


def _affine_modes(b):
    """Per mode: the matrix and offset of the step map (:func:`ddma.methods.switched_symbolic.
    affine_modes` on the entry as a switched system, checked on 8 random points of X); a
    string when it fails."""
    from .switched_symbolic import affine_modes

    try:
        return affine_modes(_switched(b), b.sets["X"])
    except ValueError as exc:
        return str(exc)


def _applies(b):
    if not {"switched", "linear"} <= set(b.tags):
        return "needs a switched system with affine modes (tags 'switched' and 'linear')"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    return _applies_common(b)


def _applies_common(b):
    if "X" not in b.sets:
        return "needs a bounded state set X (the lattice domain)"
    U = b.sets.get("U")
    if not isinstance(U, FiniteSet):
        return "needs the modes as a finite input set"
    if int(getattr(b.system, "n_w", 0) or 0):
        return "needs a system without disturbance input (the source has none)"
    if len(b.sets["X"].lo) > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    m = _affine_modes(b)
    return m if isinstance(m, str) else None


def _model(view, ctx, S):
    """Common metric by SDP and the lattice model of X with ``eps`` = narrowest side of the
    box ``S`` / ``eps_fraction``, doubled until the lattice fits."""
    from .switched_symbolic import build_switched_model, mode_flows, switched_certificate

    modes = _affine_modes(view)
    X = view.sets["X"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = switched_certificate([Phi for Phi, _ in modes], time="discrete")
    flows = mode_flows(_switched(view))
    frac = float(ctx.budget.options.get("eps_fraction", 5))
    eps = float(np.min(np.asarray(S.hi) - np.asarray(S.lo))) / frac
    while True:
        try:
            return c, build_switched_model(flows, c, X, eps=eps, max_points=MAX_POINTS)
        except ValueError as e:
            if "lattice points" not in str(e):
                raise
            eps *= 2


@register(
    "ddma.switched_symbolic.safety",
    scope=Scope(time=("discrete",), disturbance="none"),
    task="invariant_set",
    applies=_applies,
    sources=[Citation("girard2010approximately", "Thm. 4.1, Sec. 4, 5.1")],
    parameters={
        "metric": "common V = ||x - x'||_P by SDP over the modes' step matrices (best common "
        "contraction factor, then the candidate of largest (1 - c) alpha_lo / alpha_hi)",
        "precision": "eps = narrowest side of the safe set / options['eps_fraction'] "
        "(default 5), doubled until the lattice has at most 2e6 points",
        "lattice": "the largest eta of (4.1) for eps, lattice of X, nearest-point transitions",
        "time": "the sampled entry (discrete-time analogue, R-0044)",
    },
    description="lattice symbolic model of an incrementally stable switched system "
    "(Girard-Pola-Tabuada 2010, Thm. 4.1, discrete-time analogue): common quadratic metric, "
    "nearest-point transitions, maximal safety controller refined through R",
    access="model",
    version="3",  # 2: record on the core switched system (FP-6); no number changes
    # 3: the relation carries its witness and interface (FP-7); no number changes
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with m LMIs of size 2 n_x (m modes)",
                None,
                "derived: bisection on the common contraction factor, then 8 candidates",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| m c_f): one step per lattice point and mode",
                None,
                "derived: nearest lattice point by rounding",
            ),
            ComplexityStep(
                "synthesis", "O(|L| m T)", None, "derived: greatest fixed point, T rounds"
            ),
        )
    ),
)
def _switched_safety(view, ctx):
    from .switched_symbolic import switched_safety_controller

    S = view.spec.sets["safe"]
    c, model = _model(view, ctx, S)
    ctrl = switched_safety_controller(model, S)
    metrics = {
        "n_samples": model.n_points * model.n_modes,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_modes,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": model.eps,
        "contraction_factor": c.rate,
    }
    notes = (
        f"common metric P with contraction factor {c.rate:.5g} (condition number "
        f"{(c.alpha_hi / c.alpha_lo) ** 2:.3g}); eps = {model.eps:.4g}, eta = {model.eta:.3g} "
        f"({model.n_points} lattice points): the certified set is the union of the "
        "P-ellipsoids of radius alpha_lo eps around winning lattice points",
    )

    def rec():
        return model.as_abstraction(SwitchedSystem.from_inputs(concrete_of(view), view.sets["U"]))

    return Outcome(
        _summary(ctrl.guarantee),
        ctrl,
        metrics,
        "winning lattice points",
        notes,
        record=rec,
    )


class _ModeInputs:
    """A switched controller with the entry's input points in place of the mode numbers
    (``safe_input`` / batched ``safe_inputs`` / ``contains`` / ``guarantee``)."""

    def __init__(self, ctrl, points):
        self.ctrl = ctrl
        self.points = np.asarray(points, float)

    def contains(self, x):
        """Whether each row of ``x`` is related to a winning lattice point."""
        return self.ctrl.contains(np.atleast_2d(np.asarray(x, float)))

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``: the input point of the controller's mode."""
        m = self.ctrl.reach_input(np.atleast_2d(np.asarray(x, float)))[:, 0]
        has = np.isfinite(m)
        u = np.full((len(m), self.points.shape[1]), np.nan)
        u[has] = self.points[m[has].astype(int) - 1]
        return u, has

    def safe_input(self, x):
        """The input point of the controller's mode at ``x`` (``None``: no mode)."""
        u, has = self.safe_inputs(np.asarray(x, float)[None])
        return u[0] if has[0] else None

    @property
    def guarantee(self):
        """The controller's guarantee."""
        return self.ctrl.guarantee


def _applies_reach(b):
    if not {"switched", "linear"} <= set(b.tags):
        return "needs a switched system with affine modes (tags 'switched' and 'linear')"
    if not is_discrete_time(b):
        return "needs a discrete-time system"
    if b.spec.kind != "reach_avoid" or "target" not in b.spec.sets:
        return "needs a reach-avoid specification with a target"
    X = b.sets.get("X")
    if not (hasattr(X, "lo") and np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
        return "needs a bounded box state set X (the lattice domain)"
    if not isinstance(b.spec.sets["target"], Box):
        return "needs a box target"
    if _avoid_boxes(b.spec.sets.get("avoid")) is None:
        return "needs an avoid set made of boxes"
    return _applies_common(b)


@register(
    "ddma.switched_symbolic.reach",
    scope=Scope(time=("discrete",), disturbance="none"),
    task="reach_avoid",
    applies=_applies_reach,
    sources=[
        Citation("girard2010approximately", "Thm. 4.1, Sec. 4"),
        Citation("girard2012controller", "Thm. 4.4, (4.2), (4.3)"),
    ],
    parameters={
        "metric": "common V = ||x - x'||_P by SDP over the modes' step matrices (as "
        "ddma.switched_symbolic.safety)",
        "precision": "eps = narrowest side of the target / options['eps_fraction'] (default "
        "5), doubled until the lattice has at most 2e6 points",
        "lattice": "the largest eta of (4.1) for eps, lattice of X, nearest-point transitions",
        "specification": "safe set X minus the avoid boxes and the target, both contracted by "
        "eps (Girard 2012 Def. 3.4)",
        "time": "the sampled entry (discrete-time analogue, R-0044)",
    },
    description="lattice symbolic model of an incrementally stable switched system "
    "(Girard-Pola-Tabuada 2010, Thm. 4.1, discrete-time analogue), reach-avoid fixed point "
    "on the eps-contracted specification, static controller of Girard 2012 Thm. 4.4 (modes "
    "of a related winning point with the fewest steps to the target)",
    access="model",
    version="3",  # 2: record on the core switched system (FP-6); no number changes
    # 3: the relation carries its witness and interface (FP-7); no number changes
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with m LMIs of size 2 n_x (m modes)",
                None,
                "derived: as ddma.switched_symbolic.safety",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| m c_f): one step per lattice point and mode",
                None,
                "derived: nearest lattice point by rounding",
            ),
            ComplexityStep(
                "synthesis",
                "O(|L| m) per worklist pass (attractor with counters)",
                None,
                "derived for ddma.reach_avoid",
            ),
        )
    ),
)
def _switched_reach(view, ctx):
    from .switched_symbolic import switched_reach_controller

    T = view.spec.sets["target"]
    c, model = _model(view, ctx, T)
    ctrl = switched_reach_controller(
        model, view.sets["X"], T, _avoid_boxes(view.spec.sets.get("avoid"))
    )
    metrics = {
        "n_samples": model.n_points * model.n_modes,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_modes,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": model.eps,
        "contraction_factor": c.rate,
    }
    finite = ctrl.value[ctrl.winning]
    notes = (
        f"common metric P with contraction factor {c.rate:.5g}; eps = {model.eps:.4g}, eta = "
        f"{model.eta:.3g} ({model.n_points} lattice points); "
        f"{ctrl.n_winning} winning points, at most {int(finite.max()) if finite.size else 0} "
        "steps to the target from them: the certified set is the union of the P-ellipsoids of "
        "radius alpha_lo eps around winning lattice points",
    )

    def rec():
        return model.as_abstraction(SwitchedSystem.from_inputs(concrete_of(view), view.sets["U"]))

    return Outcome(
        _summary(ctrl.guarantee),
        _ModeInputs(ctrl, view.sets["U"].points),
        metrics,
        "winning lattice points",
        notes,
        record=rec,
    )


# ----------------------------------------------------------- continuous time (the source's)


def _continuous_entry(b):
    """The entry's continuous-time system before the harness sampled it (``None`` if the
    entry is not a sampled continuous-time one or is not in the benchmark registry)."""
    from ..benchmarks import get
    from ..core import is_continuous_time

    if "sampled" not in b.tags:
        return None
    try:
        sys_ = get(b.id).system
    except Exception:
        return None
    return sys_ if is_continuous_time(sys_) else None


def _ct_modes(b):
    """Per mode: ``(A_m, b_m)`` of the entry's continuous-time vector field (:func:`ddma.
    methods.switched_symbolic.affine_modes` on the unsampled entry as a switched system); a
    string when it fails."""
    from ..core import SwitchedSystem
    from .switched_symbolic import affine_flow, affine_modes

    sys_ = _continuous_entry(b)
    if sys_ is None:
        return "needs a sampled continuous-time entry (the source's setting)"
    X = b.sets["X"]
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    # the source needs the modes affine on all of R^n: check them on X widened threefold
    wide = Box(lo - (hi - lo), hi + (hi - lo))
    try:
        modes = affine_modes(SwitchedSystem.from_inputs(sys_, b.sets["U"]), wide)
    except (ValueError, TypeError) as exc:
        return str(exc)
    # the registry's entry must be the one this run samples (same id, same dynamics)
    tau = getattr(b.time, "period", None)
    if tau is None:
        return "needs the sampling period"
    pts = np.random.default_rng(0).uniform(lo, hi, (8, len(lo)))
    for (A, off), u in zip(modes, np.asarray(b.sets["U"].points, float)):
        try:
            exact = affine_flow(A, off, float(tau))(pts)
        except ExponentialOutOfRange as exc:
            return str(exc)
        run = np.asarray(b.system.step(pts, np.tile(u, (len(pts), 1)), None), float)
        if not np.allclose(run, exact, rtol=1e-6, atol=1e-9 * (1 + np.abs(exact).max())):
            return "the entry's continuous-time system does not match the sampled system run"
    return modes


def _applies_ct(b):
    if not {"switched", "linear"} <= set(b.tags):
        return "needs a switched system with affine modes (tags 'switched' and 'linear')"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    if "X" not in b.sets:
        return "needs a bounded state set X (the lattice domain)"
    if not isinstance(b.sets.get("U"), FiniteSet):
        return "needs the modes as a finite input set"
    if int(getattr(b.system, "n_w", 0) or 0):
        return "needs a system without disturbance input (the source has none)"
    if len(b.sets["X"].lo) > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    if getattr(b.time, "period", None) is None:
        return "needs the sampling period"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    m = _ct_modes(b)
    return m if isinstance(m, str) else None


@register(
    "ddma.switched_symbolic.safety.continuous",
    scope=Scope(time=("sampled",), disturbance="none"),
    task="invariant_set",
    applies=_applies_ct,
    sources=[
        Citation("girard2010approximately", "Thm. 4.1, Sec. 4, 5.1"),
        Citation("girard2012controller", "Thm. 3.6"),
    ],
    parameters={
        "modes": "(A_p, b_p) of the entry's continuous-time vector field, read from n + 1 "
        "evaluations and checked on random points of X",
        "metric": "common V = ||x - x'||_P by SDP over the matrices A_p (largest common decay "
        "rate kappa, then the candidate of largest (1 - e^(-kappa tau)) alpha_lo / alpha_hi)",
        "flow": "exact flow of each affine mode over the sampling period (matrix "
        "exponential), declared exact",
        "precision": "eps = narrowest side of the safe set / options['eps_fraction'] "
        "(default 5), doubled until the lattice has at most 2e6 points",
        "lattice": "the largest eta of (4.1) for eps, lattice of X, nearest-point transitions",
        "time": "continuous time sampled with the entry's period (the source's setting)",
    },
    description="lattice symbolic model of an incrementally stable switched system in the "
    "source's continuous-time setting (Girard-Pola-Tabuada 2010, Thm. 4.1: affine modes, "
    "continuous-time common Lyapunov function, exact flow), maximal safety controller "
    "refined statically (Girard 2012 Thm. 3.6)",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with m LMIs of size 2 n_x (m modes)",
                None,
                "derived: bisection on the common decay rate, then 8 candidates",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| m n_x^2): one affine flow per lattice point and mode",
                None,
                "derived: nearest lattice point by rounding",
            ),
            ComplexityStep(
                "synthesis", "O(|L| m T)", None, "derived: greatest fixed point, T rounds"
            ),
        )
    ),
)
def _switched_safety_ct(view, ctx):
    from .switched_symbolic import (
        affine_flow,
        build_switched_model,
        switched_certificate,
        switched_safety_controller,
    )

    tau = float(view.time.period)
    modes = _ct_modes(view)
    X, S = view.sets["X"], view.spec.sets["safe"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = switched_certificate([A for A, _ in modes], time="continuous", tau=tau)
    flows = [affine_flow(A, off, tau) for A, off in modes]
    frac = float(ctx.budget.options.get("eps_fraction", 5))
    eps = float(np.min(np.asarray(S.hi) - np.asarray(S.lo))) / frac
    while True:
        try:
            model = build_switched_model(
                flows, c, X, eps=eps, tau=tau, flow_error_certified=True, max_points=MAX_POINTS
            )
            break
        except ValueError as e:
            if "lattice points" not in str(e):
                raise
            eps *= 2
    ctrl = switched_safety_controller(model, S)
    metrics = {
        "n_samples": model.n_points * model.n_modes,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_modes,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": model.eps,
        "contraction_factor": c.step_factor(tau),
    }
    notes = (
        f"continuous-time common metric P with decay rate {c.rate:.5g} (factor "
        f"{c.step_factor(tau):.5g} per period {tau:g}); eps = {model.eps:.4g}, eta = "
        f"{model.eta:.3g} ({model.n_points} lattice points); relation "
        f"{'published' if model.is_published() else 'new_unproven'}: the certified set is the "
        "union of the P-ellipsoids of radius alpha_lo eps around winning lattice points",
        "the model uses the exact affine flow; the harness checks the closed loop on its own "
        "sampled system of the entry",
    )

    def rec():
        return model.as_abstraction(SwitchedSystem.from_inputs(concrete_of(view), view.sets["U"]))

    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning lattice points", notes, record=rec
    )
