"""Verification through a latent space (Reed et al. 2025) in the comparison harness.

``ddma.latent_abstraction.safety`` (``invariant_set`` task): a convex encoder with fewer outputs
than states is trained with the source's loss on random transitions of the KNOWN system, the
abstraction is built on cells of the latent space with proven images of a cover of the safe set
(:func:`ddma.methods.latent_abstraction.latent_abstraction`), and the maximal safety controller
reads only the latent cell. The source verifies systems without inputs; the inputs are ddma's
extension (``R-0120``, item 2).

Budget options: ``latent_dim`` (default n_x - 1), ``latent_hidden`` (default (32, 32)),
``latent_iterations`` (default 1500), ``latent_cover`` (cover cells per latent cell and axis,
default 2).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary, ctx_cells, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Assumption, Citation
from ..core.guarantee.builders import Scope
from .jacobian_image_recipe import _safety_applies

SOURCES = [
    Citation("reed2025verification", "Defs. 1 to 3, Sec. 4, Thm. 2"),
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    Citation("tabuada2009verification", "Thm. 6.6"),
]


def _applies(b):
    why = _safety_applies(b)
    if why is not None:
        return why
    if b.n_x < 2:
        return "one state cannot be mapped to fewer coordinates"
    if float(2 * ctx_cells(b)) ** b.n_x > 3e6:
        return "the cover of the state set is too large"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "training",
            "O(T B p): T iterations of B transitions, p network parameters",
            None,
            "derived: one forward and one backward pass per iteration",
        ),
        ComplexityStep(
            "abstraction",
            "O(N |P| (h^2 n_x + c)): N cover boxes (exponential in n_x), |P| input points, "
            "layers of h neurons, c latent cells met by an image",
            None,
            "derived: one image per cover box and input point; the source samples instead",
        ),
        ComplexityStep(
            "synthesis",
            "O(transitions) of the latent system, K latent cells",
            None,
            "ddma.core.ExplicitTransitions.safety",
        ),
    )
)


@register(
    "ddma.latent_abstraction.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=SOURCES,
    parameters={
        "latent_dim": "options, default n_x - 1",
        "latent_hidden": "options, default (32, 32)",
        "latent_iterations": "options, training iterations of 256 transitions, default 1500",
        "latent_cover": "options, cover cells per latent cell and axis, default 2",
        "cells, inputs": "latent cells per axis: budget cells; inputs those of "
        "ddma.jacobian_image.safety",
    },
    description="abstraction of the KNOWN system on cells of a learned latent space with fewer "
    "coordinates (Reed et al. 2025), images proven on a cover of the safe set, maximal safety "
    "controller that reads only the latent cell",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _latent_safety(view, ctx):
    from ..numerics.taylor import TaylorModel
    from .latent_abstraction import latent_abstraction
    from .latent_encoder import fit_encoder

    k, opts, n = knowledge(view), ctx.budget.options, view.n_x
    S, cells = view.spec.sets["safe"], int(ctx.budget.cells)
    system = concrete_of(view, S)
    n_w = int(getattr(system, "n_w", 0) or 0)
    inputs = input_points(view.sets["U"], int(opts.get("input_cells", cells)))
    n_ev = 0

    def f(x, u):
        nonlocal n_ev
        n_ev += len(x)
        return np.asarray(system.step(x, u, np.zeros((len(x), n_w))), float)

    mid, half = 0.5 * (S.lo + S.hi), 0.5 * (S.hi - S.lo)
    J = np.asarray(k.J_lo, float)[:, :n], np.asarray(k.J_hi, float)[:, :n]
    M, R = 0.5 * (J[0] + J[1]), 0.5 * (J[1] - J[0])

    # the encoder reads the state scaled to [-1, 1]^n
    def step(lo, hi, u):
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        v = f(c, np.broadcast_to(u, (len(c), len(u))))
        e = r @ R.T
        return TaylorModel(v, M * r[:, None, :], k.w_lo - e, k.w_hi + e)

    def scaled(x):
        return (x - mid) / half

    rng = ctx.rng("latent-encoder")
    fit = fit_encoder(
        lambda x: scaled(f(mid + half * x, inputs[rng.integers(0, len(inputs), len(x))])),
        lambda g, m: g.uniform(-1, 1, (m, n)),
        int(opts.get("latent_dim", n - 1)),
        tuple(opts.get("latent_hidden", (32, 32))),
        rng=rng,
        iterations=int(opts.get("latent_iterations", 1500)),
    )
    bounds = Assumption(
        "jacobian_bounds",
        f"the entry's Jacobian and disturbance bounds hold on the state set ({k.origin})",
    )
    abst = latent_abstraction(
        system, fit.encoder, cells, int(opts.get("latent_cover", 2)) * cells,
        inputs=inputs, observe=scaled, step=step, assumptions=(bounds,),
    )  # fmt: skip
    ctrl = abst.controller("safety")
    T = abst.transitions
    metrics = {
        "n_samples": n_ev,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": T.n_states,
        "n_abstract_inputs": T.n_inputs,
        "n_transitions": T.n_transitions(),
        "n_cover_boxes": abst.cover.n_cells,
    }
    notes = (
        f"{n} states mapped to {fit.encoder.n_out} latent coordinates",
        "n_samples counts the points at which the map was evaluated: training and the centres of "
        "the cover boxes",
    )
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning latent cells", notes,
        record=lambda: abst.as_abstraction(system),
    )  # fmt: skip
