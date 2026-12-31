"""Switches that come late (Kido, Sedwards and Hasuo 2018) in the comparison harness.

``ddma.late_switches.safety``: the setting of ``ddma.switched_symbolic.safety.continuous`` (affine
modes in continuous time, common quadratic function, lattice, maximal safety controller), but the
controller also works when every switch comes up to ``delay`` seconds late. The benchmark itself has
no delay, so the difference between the two methods is the price of this tolerance.

Options: ``delay_fraction`` (default 1e-4: the largest delay as a part of the period; the source
takes 1e-3, for which no controller exists on the converter) and ``eps_fraction`` (default 5, as
for the method without delay: the lattice is the same).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .switched_symbolic_recipe import MAX_POINTS, _applies_ct, _ct_modes


@register(
    "ddma.late_switches.safety",
    scope=Scope(time=("sampled",), disturbance="none"),
    task="invariant_set",
    applies=_applies_ct,
    sources=[
        Citation("kido2018bounding", "Thm. 5.5"),
        Citation("kader2018symbolic", "Thm. 2"),
        Citation("girard2010approximately", "Thm. 4.1"),
        Citation("girard2012controller", "Thm. 3.6"),
    ],
    parameters={
        "modes, metric, flow": "those of ddma.switched_symbolic.safety.continuous",
        "delay": "the largest delay of a switch, options['delay_fraction'] (default 1e-4) times "
        "the period",
        "lattice": "that of ddma.switched_symbolic.safety.continuous for eps = narrowest side of "
        "the safe set / options['eps_fraction'] (default 5); the precision is eps plus the part "
        "due to the delay",
    },
    description="lattice symbolic model of an incrementally stable switched system whose switches "
    "come late (Kido, Sedwards and Hasuo 2018; relation as in Kader, Girard and Saoud 2018), "
    "maximal safety controller that reads the state each period",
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
                "delay",
                "O(m^2 2^n_x): speeds of the modes at the corners of a box",
                None,
                "derived: a convex function is largest at a corner",
            ),
            ComplexityStep(
                "abstraction and synthesis",
                "O(|L| m (n_x^2 + T)) for T rounds of the fixed point",
                None,
                "derived: as ddma.switched_symbolic.safety.continuous",
            ),
        )
    ),
    version="1",
)
def _late_switch_safety(view, ctx):
    from .late_switches import build_late_switch_model
    from .switched_symbolic import switched_certificate, switched_safety_controller

    tau, options = float(view.time.period), ctx.budget.options
    modes, S = _ct_modes(view), view.spec.sets["safe"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = switched_certificate([A for A, _ in modes], time="continuous", tau=tau)
    delta0 = float(options.get("delay_fraction", 1e-4)) * tau
    side = float(np.min(np.asarray(S.hi) - np.asarray(S.lo)))
    eps = side / float(options.get("eps_fraction", 5))
    while True:
        try:
            model = build_late_switch_model(
                modes, view.sets["X"], tau, delta0, eta=c.max_eta(eps, tau), certificate=c,
                flow_error_certified=True, max_points=MAX_POINTS,
            )  # fmt: skip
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
        "precision_eps_delay": model.eps_delay,
        "contraction_factor": model.decay,
    }
    notes = (
        f"every switch may come up to {delta0:.3g} late (period {tau:g}); precision "
        f"{model.eps:.4g}, of which {model.eps_delay:.3g} for the delay; {model.n_points} lattice "
        "points",
        "the harness runs the closed loop without delay",
    )
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning lattice points", notes,
        record=model.as_abstraction,
    )  # fmt: skip
