"""Symbolic models whose states are the last modes (Girard and Gössler 2020; Zamani, Tkachev
and Abate 2017) in the safety task (model track).

``ddma.adaptive_sequences.safety``: for a switched entry whose modes are affine (tags
``switched`` and ``linear``, the modes as a finite input set) and forget their start state fast
enough, the step map of each mode of the sampled entry, a common quadratic metric by SDP, the
source state of the smallest first step, and the safety controller over sequences of
``N_1 .. N_2`` modes. The sampled entry is a discrete-time system, so the guarantee rests on
ddma's discrete-time analogue (R-0150 page) and is ``new_unproven``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Citation, NoRecord, SwitchedSystem
from ..core.geometry.sets import FiniteSet
from ..core.guarantee.builders import Scope
from .switched_symbolic_recipe import _affine_modes, _ModeInputs

MAX_SEQUENCES = 60_000


class _Measured(_ModeInputs):
    """The controller asked with a measured state at every step."""

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``: the input point of the controller's mode."""
        mode = self.ctrl.safe_input(x)[:, 0]
        has = np.isfinite(mode)
        u = np.full((len(mode), self.points.shape[1]), np.nan)
        u[has] = self.points[mode[has].astype(int) - 1]
        return u, has


def _depth(m: int) -> int:
    """The longest sequences of ``m`` modes with at most ``MAX_SEQUENCES`` of them."""
    return max(1, int(np.floor(np.log(MAX_SEQUENCES) / np.log(max(m, 2)) + 1e-9)))


def _applies(b):
    if not {"switched", "linear"} <= set(b.tags):
        return "needs a switched system with affine modes (tags 'switched' and 'linear')"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    if not isinstance(b.sets.get("U"), FiniteSet):
        return "needs the modes as a finite input set"
    if int(getattr(b.system, "n_w", 0) or 0):
        return "needs a system without disturbance input (the source has none)"
    if "X" not in b.sets:
        return "needs a bounded state set X (its centre starts the search of the source state)"
    from ..numerics.certificates import sdp_available

    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    modes = _affine_modes(b)
    if isinstance(modes, str):
        return modes
    slowest = max(float(np.abs(np.linalg.eigvals(Phi)).max()) for Phi, _ in modes)
    N = _depth(len(modes))
    if slowest**N > 0.1:
        return (
            f"forgets its start state too slowly: a tenth or more of it is left after {N} "
            "periods, the longest sequences allowed"
        )
    return None


@register(
    "ddma.adaptive_sequences.safety",
    scope=Scope(time=("discrete",), disturbance="none"),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("girard2020safety", "Thm. 2-4, Algorithms 1 and 2"),
        Citation("zamani2017scalable", "Cor. 5.8"),
    ],
    parameters={
        "metric": "common V = ||x - x'||_P by SDP over the modes' step matrices (as "
        "ddma.switched_symbolic.safety)",
        "source state": "smallest first step max_p V(F_p(x), x), searched from the centre of X",
        "lengths": f"N_2: at most {MAX_SEQUENCES} sequences; N_1 = ceil(N_2 / 2)",
        "time": "the sampled entry (discrete-time analogue, R-0150)",
    },
    description="symbolic model without a grid: the states are the last modes, as few as the "
    "goal allows (Girard-Gössler 2020, discrete-time analogue); works in any dimension, but "
    "wins only near states that the modes themselves reach",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "certificate",
                "O(30 + 8) SDPs with m LMIs of size 2 n_x (m modes)",
                None,
                "derived: as ddma.switched_symbolic.safety",
            ),
            ComplexityStep(
                "abstraction and synthesis",
                "O(m^{N_2} m (N_2 - N_1 + 1) c_f) at most, fewer when short sequences suffice",
                None,
                "derived: every sequence is looked at once, with all its moves",
            ),
        )
    ),
)
def _adaptive_sequences_safety(view, ctx):
    from .adaptive_sequences import adaptive_safety_controller, adaptive_sequences
    from .input_sequences import source_state
    from .switched_symbolic import switched_certificate

    modes = _affine_modes(view)
    X = view.sets["X"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = switched_certificate([Phi for Phi, _ in modes], time="discrete")
    # the affine step maps that were read from the entry (faster than asking the entry)
    flows = [lambda Z, Phi=Phi, b=b: np.asarray(Z) @ Phi.T + b for Phi, b in modes]
    N = _depth(len(modes))
    x = source_state(flows, c, (np.asarray(X.lo) + np.asarray(X.hi)) / 2)
    model = adaptive_sequences(flows, c, x, min_depth=(N + 1) // 2, max_depth=N)
    ctrl = adaptive_safety_controller(model, view.spec.sets["safe"])
    k = ctrl.lengths
    metrics = {
        "n_samples": ctrl.explored * model.n_modes,
        "representation_size": len(ctrl.starts),
        "n_abstract_states": ctrl.explored,
        "n_abstract_inputs": model.n_modes,
        "precision_eps": model.radius(model.max_depth) / c.alpha_lo,
        "contraction_factor": c.rate,
    }
    notes = (
        f"common metric P with contraction factor {c.rate:.5g}; sequences of "
        f"{model.min_depth} to {model.max_depth} modes, controllable ones of lengths {k}: the "
        "certified set is the union of the ellipsoids V(x, q_w) <= r_k around their points, "
        "which lie where the modes themselves lead",
    )

    def rec():
        if not ctrl.moves:
            return NoRecord(
                "no_abstract_system", "no controllable sequence: there is no model to record"
            )
        return ctrl.controlled_part().as_abstraction(
            SwitchedSystem.from_inputs(concrete_of(view), view.sets["U"])
        )

    return Outcome(
        _summary(ctrl.guarantee),
        _Measured(ctrl, view.sets["U"].points),
        metrics,
        "controllable sequences",
        notes,
        record=rec,
    )
