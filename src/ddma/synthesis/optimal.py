"""Optimal control with proven cost bounds on finite abstractions (core change CR-5).

:func:`cell_costs` turns a cost problem on cells into abstract costs that bound the concrete
ones from above (`reissig2019symbolic`, Prop. VI.2 (ii)-(iii)), :func:`optimal_control`
solves it with the source's Algorithm 1 (:func:`ddma.core.optimal_stopping`), and the
resulting :class:`CostController` applies the chosen input cell of the cell of the state,
or stops. Its ``value`` at the cell of :math:`x_0` bounds the cost of every closed-loop run
from :math:`x_0` (`reissig2019symbolic`, Thm. V.6 and VI.4, theory register R-0067), with
ddma's input cells: any point of the chosen input cell may be applied, so the running cost
must be bounded over the input cell too (R-0068, new).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..core.goal.costs import CostResult, FiniteCosts, optimal_stopping
from ..core.relation.goals import ask_carry_over
from ..core.system.durations import step_durations
from .controllers import Controller, _cells_of, _finite

__all__ = [
    "CostController",
    "cell_costs",
    "optimal_control",
    "quadratic_input_cost",
]


def quadratic_input_cost(weights) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Input cost :math:`\\sum_i r_i u_i^2` (:math:`r_i \\ge 0`) as a bound over input
    cells: ``bound(lo, hi)`` gives, for boxes of inputs (k, m), the largest value over each
    box, :math:`\\sum_i r_i \\max(lo_i^2, hi_i^2)` (exact: each term is largest at an end of
    its interval [elementary]). The pendulum of `reissig2019symbolic`, Sec. VIII-B, has
    running cost :math:`u^2`, so ``weights = [1]``."""
    r = np.asarray(weights, float).reshape(-1)
    if (r < 0).any():
        raise ValueError("weights must be non-negative")

    def bound(lo, hi):
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        return np.maximum(lo**2, hi**2) @ r

    bound.exact_input_bound = True  # built by ddma: cell_costs may certify it
    return bound


def cell_costs(
    abs_,
    target,
    avoid=None,
    step=0.0,
    input_cost: Optional[Callable] = None,
    running: Optional[np.ndarray] = None,
) -> FiniteCosts:
    """Abstract costs on the cells of ``abs_`` (any abstraction with ``n_states`` and
    ``n_inputs``; ``input_cost`` needs input cells ``abs_.U``) that bound the concrete costs
    from above, for "reach the target, avoid the obstacles" problems.

    ``target``: mask of the cells inside the target set (terminal cost 0 there, ``inf``
    elsewhere: :math:`\\ell_f(q) \\ge \\sup_{x \\in X_q} \\ell_f(x)` holds exactly when the
    cell lies inside the target). ``avoid``: mask of the cells that meet an obstacle (running cost
    ``inf`` from them). Running cost per transition: ``step`` (a constant, e.g. the sampling
    period for time to target, or one number per abstract input, e.g. the duration of each
    input of an abstraction with steps of different length,
    :func:`ddma.core.input_durations`: time to target is then the sum of the chosen
    durations, `janssens2025agile`, Sec. IV-B, cost :math:`c_1 = \\tau`; or an (|Q|, |P|)
    array, e.g. the longest duration of each step when the system decides it,
    ``ddma.core.step_durations(abs_)[1]``: a bound of the time from above; any other array is
    recorded as given by the user, so the guarantee is conditional) plus
    ``input_cost(lo, hi)``, a bound of the input cost over each input cell (e.g.
    :func:`quadratic_input_cost`; a function of the user's own is recorded as given, so the
    guarantee is conditional), plus ``running`` (an (|Q|, |P|)
    array of bounds the user vouches for: also recorded as given).
    """
    n, n_p = abs_.n_states, abs_.n_inputs
    target = np.asarray(target, bool).reshape(-1)
    avoid = np.zeros(n, bool) if avoid is None else np.asarray(avoid, bool).reshape(-1)
    if target.size != n or avoid.size != n:
        raise ValueError("target and avoid must have one entry per state cell")
    step_arr = np.asarray(step, float)
    if step_arr.ndim == 2 and step_arr.shape != (n, n_p) and 1 in step_arr.shape:
        step_arr = step_arr.reshape(-1)  # a row or a column: one number per input
    user_step = False
    if step_arr.ndim == 0:
        step = float(step_arr)
        if not step >= 0:
            raise ValueError("step must be >= 0")
        g = np.full((n, n_p), step)
        parts = [f"{step} per step"] if step else []
    elif step_arr.ndim == 2:  # one number per state and input
        if step_arr.shape != (n, n_p) or np.isnan(step_arr).any() or (step_arr < 0).any():
            raise ValueError("a two-dimensional step must be (n_states, n_inputs), all >= 0")
        g = step_arr.copy()
        longest = getattr(abs_, "longest_steps", None)
        if longest is None and getattr(abs_, "input_durations", None) is not None:
            longest = step_durations(abs_)[1]
        if longest is not None and np.array_equal(longest, step_arr):
            parts = ["the longest duration of each step"]
        else:
            parts = ["a cost per state and input given by the user"]
            user_step = True
    else:
        step_arr = step_arr.reshape(-1)
        if step_arr.size != n_p or np.isnan(step_arr).any() or (step_arr < 0).any():
            raise ValueError("step must be a number >= 0 or one number >= 0 per abstract input")
        g = np.repeat(step_arr[None, :], n, axis=0)
        durations = getattr(abs_, "input_durations", None)
        if durations is not None and np.array_equal(np.asarray(durations, float), step_arr):
            parts = ["each step's duration"]
        else:  # an array of the user's own: recorded as given
            parts = ["a cost per abstract input given by the user"]
            user_step = True
    if input_cost is not None:
        lo, hi = abs_.U.cell_boxes(np.arange(n_p))
        c = np.asarray(input_cost(lo, hi), float).reshape(-1)
        if c.size != n_p or np.isnan(c).any() or (c < 0).any():
            raise ValueError("input_cost must give one bound in [0, inf] per input cell")
        g = g + c[None, :]
        parts.append("input cost bounded over each input cell")
    if running is not None:
        r = np.asarray(running, float)
        if r.shape != (n, n_p):
            raise ValueError("running must be (n_states, n_inputs)")
        g = g + r
        parts.append("running-cost bounds given by the user")
    g[avoid] = np.inf
    G = np.where(target & ~avoid, 0.0, np.inf)
    origin = "target cells, avoid cells" + (", " + ", ".join(parts) if parts else "")
    exact = input_cost is None or getattr(input_cost, "exact_input_bound", False)
    if not exact:
        origin = origin + ", input-cost bound given by the user"
    return FiniteCosts(
        G, g, origin=origin, checked=running is None and exact and not user_step, masks=True
    )


@dataclass
class CostController(Controller):
    """Controller of :func:`optimal_control`: at the cell :math:`q` of the state it applies
    the input cell ``policy[q]`` (any point of it), or stops where ``stop[q]``.

    ``domain``: cells with a finite value. ``value``: the abstract value, an upper bound on
    the cost of every closed-loop run from any state of the cell (:meth:`cost_bound`).
    ``allowed`` holds one input per moving cell and none at stopping cells, so
    :func:`ddma.simulate` ends a run where the controller stops.
    """

    stop: Optional[np.ndarray] = None
    policy: Optional[np.ndarray] = None
    costs: Optional[FiniteCosts] = None
    problem: str = "cost"

    @property
    def proves_steps(self) -> bool:
        """False: :attr:`value` is a bound on the cost, not a number of steps (use
        :meth:`cost_bound`), so :meth:`steps_bound` gives ``inf``."""
        return False

    def cost_bound(self, x) -> np.ndarray:
        """Per row of ``x``, the proven upper bound on the closed-loop cost from it
        (``inf`` outside the domain or the grid)."""
        q = _cells_of(self.abstraction, x)
        out = np.full(q.size, np.inf)
        ok = q >= 0
        out[ok] = self.value[q[ok]]
        return out

    def stops_at(self, x) -> bool:
        """Whether the controller stops at the state ``x``."""
        q = int(_cells_of(self.abstraction, x)[0])
        return bool(q >= 0 and self.stop[q])

    @property
    def guarantee(self):
        """:class:`ddma.core.CostBound` (upper) for this controller, depending on the
        guarantee of the abstraction's relation (R-0067, R-0068)."""
        from ..core.guarantee._views import cost_controller_guarantee

        self._concrete("guarantee")
        return cost_controller_guarantee(self)


def optimal_control(
    abs_, costs: FiniteCosts, problem: str = "cost", *, model_only: bool = False
) -> CostController:
    """Optimal controller and value of the cost problem ``costs`` on the abstraction
    ``abs_`` (`reissig2019symbolic`, Algorithm 1, Thm. VII.3: :func:`ddma.core.optimal_stopping`).
    ``problem``: the name the guarantee gives the problem. The controller stops after finitely many
    steps, so the abstraction is asked whether reaching a set carries over to the real system
    (:func:`ddma.core.ask_carry_over`); ``model_only`` as in :func:`ddma.safety`."""
    carries = ask_carry_over("reach_avoid", abs_, model_only=model_only)
    T = _finite(abs_)
    res: CostResult = optimal_stopping(T, costs)
    return CostController(
        abs_,
        res.allowed(T.n_inputs),
        res.finite,
        res.value,
        stop=res.stop,
        policy=res.policy,
        costs=costs,
        problem=problem,
        carries=carries,
    )
