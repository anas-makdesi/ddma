"""The monotone embedding with a learned barrier in the safety task (model track;
[makdesi_hierarchical]).

``ddma.monotone_hierarchy.barrier``: the embedding and the tracking bound of
:mod:`ddma.methods.monotone_hierarchy`, then a barrier learned and checked by
:mod:`ddma.methods.monotone_barrier`. The answer is the certified initial set :math:`S_0`.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary
from ..comparison._core import register
from ..core import Box, Citation
from ..core.guarantee.builders import Scope
from ..core.system.statespace import LinearSystem
from .monotone_barrier import learn_barrier
from .monotone_hierarchy import SOURCE, HierarchicalModel, linear_output, track

__all__ = ["feedback_gain", "model_of"]


def feedback_gain(A, B, effort: float = 1.0, *, iterations: int = 10_000) -> np.ndarray:
    """The gain K of the linear-quadratic regulator (u = K x) with state weight I and input
    weight ``effort`` I, by iterating the Riccati equation."""
    P, R = np.eye(len(A)), effort * np.eye(B.shape[1])
    for _ in range(iterations):
        K = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        new = np.eye(len(A)) + A.T @ P @ (A + B @ K)
        done = np.max(np.abs(new - P)) <= 1e-12 * np.max(np.abs(new))
        P = new
        if done:
            break
    return K


def model_of(system, safe, *, gain=None) -> HierarchicalModel:
    """The hierarchical model of a linear system and a safe box, with Q_lyap = 10 I (Sec. VI).

    Without a ``gain``, the regulator gain among seven input weights from 1 to 0.001 that leaves
    the largest product of the volumes of the two tightened sets (the source gives no rule for K;
    this one is a choice of ddma). Raises when no gain leaves both non-empty."""
    gains = [gain]
    if gain is None:
        gains = [feedback_gain(system.A, system.B, r) for r in np.logspace(0, -3, 7)]
    best, size, why = None, -1.0, None
    for K in gains:
        try:
            m = HierarchicalModel(system, safe, track(system, K, 10.0 * np.eye(system.n_x)))
        except (ValueError, np.linalg.LinAlgError) as e:
            why = e
            continue
        volume = float(np.prod([np.prod(S.hi - S.lo) for S in (m.tight_safe, m.tight_inputs)]))
        if volume > size:
            best, size = m, volume
    if best is None:
        raise ValueError(str(why))
    return best


def _applies(b):
    s = b.system
    if not isinstance(s, LinearSystem):
        return "needs a linear system (A, B, E)"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    if s.n_u == 0:
        return "needs an input"
    if np.any(s.D):
        return "needs an output that does not depend on the input"
    if not linear_output(s):
        return "needs the output C x"
    if s.measurement_noise is not None:
        return "needs the exact state"
    if s.n_w and (s.disturbance is None or not isinstance(s.disturbance.support, Box)):
        return "needs a box of disturbances"
    for S, name in ((b.spec.sets.get("safe"), "safe set"), (b.sets.get("U"), "input set")):
        if not isinstance(S, Box) or not (np.isfinite(S.lo).all() and np.isfinite(S.hi).all()):
            return f"needs a bounded box as {name}"
    if s.n_x > 3:
        return "the check splits boxes in twice the state dimension: at most 3 states"
    return None


@register(
    "ddma.monotone_hierarchy.barrier",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[Citation(SOURCE, "Thm. 1, Cor. 1, Prop. 2, eqs. (21)-(24)")],
    parameters={
        "gain": "options['gain']: the feedback gain K (default: the best of seven regulator gains)",
        "learning": "options['barrier']: keyword arguments of "
        "ddma.methods.monotone_barrier.learn_barrier; {} for the defaults. Without this option the "
        "method does not run, because the training takes minutes",
    },
    description="Makdesi, Zamani and Jafarpour 2026 on the model track "
    "(ddma.methods.monotone_hierarchy): monotone embedding of the linear system, tracking bound, "
    "learned monotone barrier with a finite check",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "labels",
                "linear programs, one per training state",
                None,
                "derived: ddma.methods.monotone_barrier.safety_values",
            ),
            ComplexityStep(
                "check",
                "O(boxes * inputs * weights), boxes up to (1 / side)^(2 n_x)",
                None,
                "derived: ddma.methods.monotone_barrier.certify",
            ),
        )
    ),
)
def _monotone_hierarchy(view, ctx):
    options = ctx.budget.options
    if "barrier" not in options:
        raise NotApplicable("the training takes minutes: ask for it with options['barrier'] = {}")
    try:
        model = model_of(view.system, view.spec.sets["safe"], gain=options.get("gain"))
    except ValueError as e:
        raise NotApplicable(f"no hierarchical model with this gain: {e}") from e
    seed = int(ctx.rng("barrier").integers(2**31))
    try:
        found = learn_barrier(model, **{"seed": seed, **dict(options.get("barrier", {}))})
    except RuntimeError as e:
        raise NotApplicable(f"no barrier found: {e}") from e
    return Outcome(
        _summary(found.guarantee),
        found,
        {"n_samples": 0, "representation_size": found.barrier.network.size},
        "network weights",
        (f"barrier checked with {found.check.boxes} boxes",),
        record=model.as_abstraction,
    )
