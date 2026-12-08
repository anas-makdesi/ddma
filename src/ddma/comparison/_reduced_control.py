"""Output-safety control task and the methods of the model-reduction track, step 2 (control).

Task ``output_safety_control`` (specification kind ``"output_safety_control"``, entries in
:mod:`ddma.benchmarks.building_control`): choose inputs in ``U`` so that the output stays in
``spec.sets["safe_output"]`` at every step up to the horizon, for every disturbance sequence in
``W``, from as many initial states of ``X0`` as possible. A method returns a result with
``certified(x0) -> bool per row`` and ``controller_object()``, a controller with the methods of
:class:`ddma.core.RefinedController` (``start``, ``choose``, ``update``; it may keep memory, as
the reduced-model controller does). The task measures:

- ``certified_fraction``: share of ``n_test`` uniform test points of ``X0`` that the result
  certifies;
- ``violation_rate``: share of closed-loop runs from certified test points (at most
  ``options["n_sim"]``, default 200) whose output leaves the safe box at some step, with a
  random vertex of ``W`` at every step and a random allowed input (0 for a sound result);
- ``undefined_rate``: share of those runs in which the controller had no input before the
  horizon (0 for a sound result).

Methods (model track):

- ``ddma.reduced_control.open_loop_exact``: the reference. A controller that does not measure
  the plant after the start can only apply an input sequence fixed by :math:`x_0`; for a linear
  plant the outputs are affine in it and in the disturbances, so :math:`x_0` can be certified
  by such a controller exactly when a linear program in the :math:`N` inputs (continuous values
  in ``U``) is feasible, with the output constraints tightened by the exact worst-case
  disturbance effect [elementary]. It solves that program at each test point: the largest
  certified set any controller without measurements reaches (with continuous inputs).
- ``ddma.reduced_control.bt.k<r>`` (r = 2, 3): reduce by balanced truncation, shrink the
  specification by the exact per-step error range, finite-horizon synthesis on a grid of the
  reduced model with box images from Anas Makdesi's bounded-derivative cones (exact Jacobian),
  and the reduced model as controller memory (R-0036; :mod:`ddma.reduced_control`).
- ``ddma.jacobian_image.full_state.horizon``: the same synthesis on a grid of the full plant,
  with the state measured at every step (feedback refinement, [reissig2017feedback]).
"""

from __future__ import annotations

import numpy as np

from ..benchmarks.building_control import ENTRIES as _BAS
from ..benchmarks.building_control import OUTPUT_SAFETY_CONTROL
from ..core import Box, Citation, Guarantee, LinearSystem, SpecificationSatisfied, is_discrete_time
from ._builtin import _summary
from ._core import (
    PRESETS,
    Budget,
    Complexity,
    ComplexityStep,
    Metric,
    Outcome,
    Task,
    register,
    register_metric,
    register_task,
)
from ._verification import horizon_steps

TASK = "output_safety_control"
LGG = "leguernic2010reachability"

PRESETS["quick"].update(
    {
        bid: Budget(
            n_test=500,
            options={
                "cells_k2": 40,
                "cells_k3": 16,
                "cells_full": (3, 3, 2, 2, 2, 2, 2),
                "n_sim": 50,
            },
        )  # fmt: skip
        for bid in _BAS
    }
)
PRESETS["full"].update(
    {
        bid: Budget(
            n_test=2_000,
            options={
                "cells_k2": 200,
                "cells_k3": 60,
                "cells_full": (6, 4, 4, 4, 4, 4, 4),
                "n_sim": 200,
            },
        )  # fmt: skip
        for bid in _BAS
    }
)

#: input points: eight evenly spaced values of U, as in the source (abate2025archcomp,
#: Sec. 5.3.2: "eight evenly spaced input values from the input space [15, 22]")
N_INPUTS = 8

for _m in (
    Metric(
        "certified_fraction",
        "share of uniform test points of X0 from which the result certifies the output "
        "specification up to the horizon",
        "",
        "higher",
        family="outcome",
        kind="semantic",
    ),
    Metric(
        "violation_rate",
        "share of simulated closed-loop runs from certified test points (random disturbance "
        "vertices, random allowed inputs) whose output leaves the safe box (0 for a sound result)",
        "",
        "lower",
        family="soundness",
        kind="semantic",
    ),
    Metric(
        "undefined_rate",
        "share of those runs in which the controller gave no input before the horizon "
        "(0 for a sound result)",
        "",
        "lower",
        family="soundness",
        kind="semantic",
    ),
):
    register_metric(_m)


def _applies(b):
    if b.spec.kind != OUTPUT_SAFETY_CONTROL:
        return f"needs an output-safety control specification (entry has {b.spec.kind!r})"
    if not is_discrete_time(b.system) or not isinstance(b.system, LinearSystem):
        return "needs a discrete-time linear system (closed-loop check and reference)"
    for key in ("X0", "U", "W"):
        S = b.sets.get(key)
        if not (isinstance(S, Box) and np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
            return f"needs a bounded box {key}"
    if not isinstance(b.spec.sets.get("safe_output"), Box):
        return "needs a box safe_output"
    if b.spec.horizon is None:
        return "needs a specification with a horizon"
    return None


def _test_points(b, budget):
    rng = np.random.default_rng([int(budget.seed), 7031])
    X0 = b.sets["X0"]
    return rng.uniform(X0.lo, X0.hi, (int(budget.n_test), X0.lo.size))


def closed_loop(system, controller, x0, W: Box, steps: int, rng):
    """One closed-loop run of the plant from ``x0`` (a certified initial state) under
    ``controller`` with a random vertex of ``W`` at every step. Returns the outputs
    (steps + 1, p), or None when the controller gives no input before the horizon."""
    mem = controller.start(x0)  # None is also the memory of a static controller
    x = np.asarray(x0, float).copy()
    ys = [system.C @ x]
    for _ in range(steps):
        u, p = controller.choose(x, mem, pick="random", rng=rng)
        if u is None:
            return None
        w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
        x = system.A @ x + system.B @ np.atleast_1d(u) + system.E @ w + system.c
        mem = controller.update(mem, p, x)
        ys.append(system.C @ x)
    return np.array(ys)


def evaluate_output_safety_control(benchmark, outcome: Outcome, ctx) -> dict:
    """Metrics of a controller result on an ``output_safety_control`` entry (see the module)."""
    res = outcome.result
    budget = ctx.budget
    pts = _test_points(benchmark, budget)
    cert = np.asarray(res.certified(pts), bool)
    N = horizon_steps(benchmark)
    safe = benchmark.spec.sets["safe_output"]
    n_sim = int(budget.options.get("n_sim", 200))
    rng = np.random.default_rng([int(budget.seed), 7032])
    idx = np.flatnonzero(cert)[:n_sim]
    ctrl = res.controller_object()
    bad = undefined = 0
    for i in idx:
        ys = closed_loop(benchmark.system, ctrl, pts[i], benchmark.sets["W"], N, rng)
        if ys is None:
            undefined += 1
        elif np.any(ys < safe.lo) or np.any(ys > safe.hi):
            bad += 1
    k = max(1, idx.size)
    return {
        "certified_fraction": float(cert.mean()),
        "violation_rate": bad / k if idx.size else 0.0,
        "undefined_rate": undefined / k if idx.size else 0.0,
    }


def _vacuous(m):
    return None if m.get("certified_fraction", 0.0) > 0 else "certifies no test point"


def _refuted(m):
    bad = []
    if m.get("violation_rate", 0.0) > 0:
        bad.append(f"violation_rate = {m['violation_rate']:.3g}")
    if m.get("undefined_rate", 0.0) > 0:
        bad.append(f"undefined_rate = {m['undefined_rate']:.3g}")
    return ", ".join(bad) or None


def _notes(b):
    return (
        f"deterministic version of a stochastic benchmark (disturbance bounded by mean +- "
        f"{b.setup.get('n_std', 1):g} std, worst case); the source's probabilities are not "
        "comparable",
    )


register_task(
    Task(
        TASK,
        "keep the output in the safe box up to the horizon against every disturbance in W; "
        "share of initial states certified, closed-loop check on the true plant",
        evaluate_output_safety_control,
        ("certified_fraction", "violation_rate", "undefined_rate"),
        applies=_applies,
        capabilities=(),
        vacuous=_vacuous,
        refuted=_refuted,
        notes=_notes,
    )
)


# ----------------------------------------------------------------------------- methods


def _inputs(U: Box) -> np.ndarray:
    return np.linspace(U.lo[0], U.hi[0], N_INPUTS)[:, None]


def _single_input(view):
    return None if view.n_u == 1 else "the input grid of this registration is for one input"


class _OpenLoop:
    """Exact certification for controllers without measurements (see the module): LP per
    initial state."""

    measures_plant = False

    def __init__(self, system, U, W, safe, steps, guarantee=None):
        self.guarantee = guarantee
        A, B, C, E, c = system.A, system.B, system.C, system.E, system.c
        N = int(steps)
        p, m = C.shape[0], B.shape[1]
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
        self.N, self.m, self.p, self.U, self.safe = N, m, p, U, safe
        pows = [np.eye(A.shape[0])]
        for _ in range(N):
            pows.append(A @ pows[-1])
        # y_k = C A^k x0 + sum_j C A^{k-1-j} (B u_j + c + E wc) +- sum_j |C A^{k-1-j} E| wr
        self.CAk = np.array([C @ pows[k] for k in range(N + 1)])  # (N+1, p, n)
        self.Gu = np.zeros((N + 1, p, N * m))
        self.const = np.zeros((N + 1, p))
        self.rad = np.zeros((N + 1, p))
        for k in range(N + 1):
            for j in range(k):
                P = C @ pows[k - 1 - j]
                self.Gu[k, :, j * m : (j + 1) * m] = P @ B
                self.const[k] += P @ (c + E @ wc)
                self.rad[k] += np.abs(P @ E) @ wr
        self._cache = {}

    def _solve(self, x0):
        from scipy.optimize import linprog

        key = tuple(np.round(np.asarray(x0, float), 15))
        if key in self._cache:
            return self._cache[key]
        base = self.CAk @ np.asarray(x0, float) + self.const  # (N+1, p)
        G = self.Gu.reshape(-1, self.N * self.m)
        hi = (self.safe.hi[None, :] - self.rad - base).ravel()
        lo = (self.safe.lo[None, :] + self.rad - base).ravel()
        rows, rhs = [], []
        fin_hi, fin_lo = np.isfinite(hi), np.isfinite(lo)
        rows += [G[fin_hi], -G[fin_lo]]
        rhs += [hi[fin_hi], -lo[fin_lo]]
        Aub, bub = np.vstack(rows), np.concatenate(rhs)
        if self.N == 0:
            sol = np.zeros(0) if np.all(bub >= 0) else None
        else:
            bounds = list(zip(np.tile(self.U.lo, self.N), np.tile(self.U.hi, self.N)))
            r = linprog(np.zeros(self.N * self.m), A_ub=Aub, b_ub=bub, bounds=bounds,
                        method="highs")  # fmt: skip
            sol = r.x.reshape(self.N, self.m) if r.status == 0 else None
            if sol is not None:  # keep only plans that satisfy the constraints after rounding
                sol = np.clip(sol, self.U.lo, self.U.hi)
                if np.any(Aub @ sol.ravel() > bub):  # no tolerance: reject borderline plans
                    sol = None
        self._cache[key] = sol
        return sol

    def certified(self, x0):
        """One boolean per row of ``x0``: the LP is feasible."""
        return np.array([self._solve(x) is not None for x in np.atleast_2d(x0)])

    def controller_object(self):
        """The open-loop controller (memory: the plan and the step)."""
        return self

    def start(self, x0):
        """Memory ``(plan, 0)``, or None when the LP is infeasible."""
        plan = self._solve(x0)
        return None if plan is None else (plan, 0)

    def choose(self, x_c=None, memory=None, pick="center", rng=None):
        """The planned input of the current step."""
        if memory is None or memory[1] >= self.N:
            return None, None
        return memory[0][memory[1]], memory[1]

    def update(self, memory, u=None, x_c_next=None):
        """Next step."""
        return (memory[0], memory[1] + 1)


@register(
    "ddma.reduced_control.open_loop_exact",
    task=TASK,
    applies=None,
    sources=(Citation(LGG, "Props. 1-2 (support functions: worst-case disturbance effect)"),),
    parameters={"inputs": "continuous values in U"},
    description="exact set of initial states certifiable by a controller without "
    "measurements (one LP per initial state, inputs continuous); the reference",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certify one state",
                "linear programs: one per initial state (N m variables, 2 N p constraints)",
                None,
                "derived: one linear program per initial state",
            ),
        )
    ),
)
def _open_loop(view, ctx):
    s = view.system
    N = horizon_steps(view)
    g = Guarantee(
        SpecificationSatisfied(TASK),
        sources=(Citation(LGG, "Props. 1-2 (support functions: worst-case disturbance effect)"),),
        note="open-loop input plan from an LP whose output constraints are tightened by the "
        "exact worst-case disturbance effect (outputs affine in inputs and disturbances) "
        "[elementary]; without measurements every controller is such a plan",
    )
    res = _OpenLoop(s, view.sets["U"], view.sets["W"], view.spec.sets["safe_output"], N, g)
    return Outcome(
        _summary(g),
        result=res,
        metrics={"representation_size": N * s.B.shape[1]},
        representation="input values per initial state",
    )


def _register_reduced(order: int):
    @register(
        f"ddma.reduced_control.bt.k{order}",
        task=TASK,
        applies=_single_input,
        sources=(
            Citation("tran2017order", "Sec. 3.1"),
            Citation("makdesi2023thesis", "Sec. 3.1.2"),
            Citation(
                "girard2009hierarchical",
                "Sec. 2 (related scheme; R-0036 is its no-measurement case)",
            ),
        ),
        parameters={
            "order": order,
            "cells per axis": f"options['cells_k{order}']",
            "inputs": f"{N_INPUTS} evenly spaced points of U",
            "controller": "reduced model as memory, plant read once (R-0036)",
        },
        description=f"balanced truncation to {order} states, specification shrunk by the exact "
        "per-step error range (disturbance included), finite-horizon synthesis on a grid of "
        "the reduced model (bounded-derivative box images), reduced model as controller memory",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep("reduction", "O(n_x^3)", None, "derived: Lyapunov equations, SVD"),
                ComplexityStep("error range", "O(N p n_x^2)", None, "derived: N products with A"),
                ComplexityStep(
                    "synthesis",
                    "O(N K^r P 2^r)",
                    None,
                    "derived: K cells per axis, P input points, one summed-area query per pair",
                ),
            )
        ),
    )
    def run(view, ctx):
        from ..reduced_control import control_through_reduction

        s = view.system
        N = horizon_steps(view)
        k = int(ctx.budget.options.get(f"cells_k{order}", 40 if order == 2 else 16))
        U = view.sets["U"]
        res = control_through_reduction(
            s,
            view.sets["X0"],
            U,
            view.sets["W"],
            view.spec.sets["safe_output"],
            N,
            order=order,
            cells=(k,) * order,
            inputs=_inputs(U),
        )
        elo, ehi = res.error
        width = float(np.max(np.maximum(-elo, ehi)))
        return Outcome(
            _summary(res.guarantee),
            result=res,
            metrics={
                "representation_size": res.abstraction.n_states,
                "largest_error": width,
                "winning_cells_step0": float(res.controller.controller.winning_fraction(0)),
            },
            representation="cells of the reduced model's grid",
            notes=(f"largest per-step output error {width:.3g} (disturbance included)",),
        )

    return run


for _r in (2, 3):
    _register_reduced(_r)


@register(
    "ddma.jacobian_image.full_state.horizon",
    task=TASK,
    applies=_single_input,
    sources=(
        Citation("makdesi2023thesis", "Sec. 3.1.2"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ),
    parameters={
        "cells per axis": "options['cells_full']",
        "inputs": f"{N_INPUTS} evenly spaced points of U",
        "controller": "state measured at every step",
    },
    description="finite-horizon synthesis on a grid of the full plant (bounded-derivative box "
    "images with the exact Jacobian, disturbance box added), state feedback",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "synthesis",
                "O(N prod(K_i) P 2^n_x)",
                None,
                "derived: one summed-area query per cell-input pair and step",
            ),
        )
    ),
)
def _full_state(view, ctx):
    from ..reduced_control import full_state_horizon

    s = view.system
    N = horizon_steps(view)
    cells = tuple(ctx.budget.options.get("cells_full", (3,) * view.n_x))
    U = view.sets["U"]
    res = full_state_horizon(
        s, view.sets["X0"], U, view.sets["W"], view.spec.sets["safe_output"], N,
        cells=cells, inputs=_inputs(U),
    )  # fmt: skip
    return Outcome(
        _summary(res.guarantee),
        result=res,
        metrics={"representation_size": res.abstraction.n_states},
        representation="cells of the full plant's grid",
    )
