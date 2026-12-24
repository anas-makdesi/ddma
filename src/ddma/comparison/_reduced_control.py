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
  ``options["n_sim"]``, default 200) whose output leaves the safe box at some step or whose
  applied input leaves ``U`` (no tolerance), with a random vertex of ``W`` at every step and a
  random allowed input (0 for a sound result);
- ``undefined_rate``: share of those runs in which the controller had no input before the
  horizon (0 for a sound result).

**Reading errors.** An entry with a box ``sets["V"]`` (dimension of the state) is one where the
controller reads the state with an error: in the closed-loop check the controller's
``start`` and ``choose`` get :math:`x_k + v_k` in place of :math:`x_k`, with :math:`v_k \\in V`
drawn per coordinate as a random end point of :math:`V` (probability 1/2) or uniformly, at
every step and at the start; ``certified`` is still asked about true initial states (a result
certifies :math:`x_0` only if the loop is safe for every reading of it). Methods that read the
exact state do not apply to such entries (:func:`exact_reading`). Batch H2 of the comparison
(2026-12-18): entries ``bas7_control_read`` and ``bas7_control_12h_3std_read``.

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
  and the reduced model as controller memory (R-0036; :mod:`ddma.methods.reduced_control`).
- ``ddma.jacobian_image.full_state.horizon``: the same synthesis on a grid of the full plant,
  with the state measured at every step (feedback refinement, [reissig2017feedback]).
- ``ddma.reduced_control.bt.k<r>.measured`` (r = 2, 3): as ``bt.k<r>``, but the plant state is
  measured at every step through the interface :math:`u = \\hat u + K (x - V \\hat x - x_s)`
  ([girard2009hierarchical], Thm. 2, in discrete time), with exact per-step ranges of the output
  error and of the feedback part of the input and cell-input pairs restricted so that the input
  stays in ``U`` (R-0038). ``K``: discrete-time LQR gain, output weight
  ``options["lqr_weight"]`` (default 10).
- ``ddma.hierarchical_control.invariant.k<r>.measured`` (r = 2, 3): as
  ``bt.k<r>.measured``, but the reduced model is the abstraction of [girard2009hierarchical]
  Sec. 4.3 and Thm. 4: an :math:`A`-invariant subspace of dimension r (the most dominant
  modes) that complements :math:`\\ker C`, so the abstract model is the exact restriction of
  the plant and the matching condition holds with :math:`Q = 0`
  (:func:`ddma.methods.hierarchical_control.invariant_reduction`); same interface and exact ranges
  (R-0038).
- ``ddma.data_reduced_models.free_run``: reduced model, interface and error bound from recorded
  trajectories, no model identified ([samari2026hierarchical]; R-0155); needs only the bound and
  the direction of the disturbance (:mod:`ddma.methods.data_reduced_models_recipe`).
- ``ddma.data_balanced_truncation.plan.k<r>`` (r = 2, 3, 4): balanced truncation with Gramians that
  hold for every system consistent with the same trajectories ([burohman2023data]; R-0170), inputs
  planned on the reduced model (:mod:`ddma.methods.data_balanced_truncation_recipe`).
- ``ddma.reduced_control.measured_plan``: the measured reference without reduction (R-0038,
  Proposition 4 (b)): an input plan from one LP per initial state, plus the feedback
  :math:`K (x_k - \\hat x_k)` on the measured deviation from the nominal run; output and input
  constraints tightened by the exact ranges of the deviation's effect. With ``K = 0`` it is
  ``open_loop_exact``.

Both LP references solve with every constraint tightened by 1e-9 and accept a plan only if it
meets the untightened constraints exactly (before 2026-12-08 the open-loop reference rejected
plans that the solver returned 1e-15 outside a constraint, which made it miss certifiable
states on longer horizons).
"""

from __future__ import annotations

import numpy as np

from ..benchmarks.building_control import ENTRIES as _BAS
from ..benchmarks.building_control import OUTPUT_SAFETY_CONTROL
from ..core import (
    Box,
    LinearSystem,
    is_discrete_time,
)
from ._core import (
    PRESETS,
    Budget,
    Metric,
    Outcome,
    Task,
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
                "lqr_weight": 10.0,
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
                "lqr_weight": 10.0,
            },
        )  # fmt: skip
        for bid in _BAS
    }
)


#: the low-dimensional entry read with an error (batch H2): two states, two inputs. Reading
#: cells of 0.1 (quick) / 0.05 (full) on X + V = [-1.1, 1.1]^2; knowledge cells of the same
#: size on X = [-1, 1]^2 (both methods read on the same grid), so reading and knowledge edges
#: line up (pitfall of ddma.core.build_knowledge_abstraction); 5 input points per axis; LQR
#: output weight 0.1 (with 10 the feedback leaves no room in U = [-1, 1]^2).
_THERMAL_READ = "thermal_two_zone_read"
PRESETS["quick"][_THERMAL_READ] = Budget(
    n_test=500,
    options={
        "cells_k1": 100,
        "cells_reading": (22, 22),
        "cells_knowledge": (20, 20),
        "input_points": 5,
        "n_sim": 50,
        "lqr_weight": 0.1,
    },
)
PRESETS["full"][_THERMAL_READ] = Budget(
    n_test=2_000,
    options={
        "cells_k1": 400,
        "cells_reading": (44, 44),
        "cells_knowledge": (40, 40),
        "input_points": 5,
        "n_sim": 200,
        "lqr_weight": 0.1,
    },
)

#: input points: eight evenly spaced values of U, as in the source (abate2025archcomp,
#: Sec. 5.3.2: "eight evenly spaced input values from the input space [15, 22]")
N_INPUTS = 8

#: the six-state system of Samari et al. 2026 (two inputs, two outputs)
_SIX = "six_state_samari"
PRESETS["quick"][_SIX] = Budget(
    n_test=500,
    options={"cells_k2": 40, "cells_k3": 12, "input_points": 7, "n_sim": 50, "lqr_weight": 1.0},
)
PRESETS["full"][_SIX] = Budget(
    n_test=2_000,
    options={"cells_k2": 100, "cells_k3": 30, "input_points": 9, "n_sim": 200, "lqr_weight": 1.0},
)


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
    V = b.sets.get("V")
    if V is not None and not (
        isinstance(V, Box)
        and V.lo.size == b.system.A.shape[0]
        and np.all(np.isfinite(V.lo))
        and np.all(np.isfinite(V.hi))
    ):
        return "a reading error V must be a bounded box of the state's dimension"
    return None


def _test_points(b, budget):
    rng = np.random.default_rng([int(budget.seed), 7031])
    X0 = b.sets["X0"]
    return rng.uniform(X0.lo, X0.hi, (int(budget.n_test), X0.lo.size))


def exact_reading(view):
    """None, or the reason a method that reads the exact state does not apply: the entry has a
    reading error ``sets["V"]`` (see the module)."""
    if view.sets.get("V") is not None:
        return "reads the exact state; the entry reads it with an error (sets['V'])"
    return None


def reading_error(view):
    """The entry's box of reading errors ``sets["V"]``, or None."""
    return view.sets.get("V")


def _reading(x, V, rng):
    """A reading :math:`x + v`, :math:`v \\in V` (per coordinate an end point with probability
    1/2, else uniform); ``x`` itself when ``V`` is None."""
    if V is None:
        return x
    end = np.where(rng.random(V.lo.size) < 0.5, V.lo, V.hi)
    v = np.where(rng.random(V.lo.size) < 0.5, end, rng.uniform(V.lo, V.hi))
    return x + v


def closed_loop(
    system, controller, x0, W: Box, steps: int, rng, return_inputs: bool = False, V=None
):
    """One closed-loop run of the plant from ``x0`` (a certified initial state) under
    ``controller`` with a random vertex of ``W`` at every step. Returns the outputs
    (steps + 1, p), or None when the controller gives no input before the horizon; with
    ``return_inputs`` the pair ``(outputs, inputs)`` (inputs (steps, m)), or None. ``V``: a
    box of reading errors; the controller then gets readings :math:`x_k + v_k` (module)."""
    x = np.asarray(x0, float).copy()
    mem = controller.start(_reading(x, V, rng))  # None is also a static controller's memory
    ys, us = [system.C @ x], []
    for _ in range(steps):
        u, p = controller.choose(_reading(x, V, rng), mem, pick="random", rng=rng)
        if u is None:
            return None
        w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
        u = np.atleast_1d(np.asarray(u, float))
        us.append(u)
        x = system.A @ x + system.B @ u + system.E @ w + system.c
        mem = controller.update(mem, p, _reading(x, V, rng))
        ys.append(system.C @ x)
    if return_inputs:
        return np.array(ys), np.array(us).reshape(steps, -1)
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
    U = benchmark.sets["U"]
    bad = undefined = 0
    for i in idx:
        run = closed_loop(
            benchmark.system,
            ctrl,
            pts[i],
            benchmark.sets["W"],
            N,
            rng,
            return_inputs=True,
            V=benchmark.sets.get("V"),
        )
        if run is None:
            undefined += 1
            continue
        ys, us = run
        out_bad = np.any(ys < safe.lo) or np.any(ys > safe.hi)
        in_bad = us.size and (np.any(us < U.lo) or np.any(us > U.hi))  # no tolerance
        if out_bad or in_bad:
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
    out = ()
    if "n_std" in b.setup:
        out += (
            f"deterministic version of a stochastic benchmark (disturbance bounded by mean +- "
            f"{b.setup['n_std']:g} std, worst case); the source's probabilities are not "
            "comparable",
        )
    if b.sets.get("V") is not None:
        V = b.sets["V"]
        big = float(max(-V.lo.min(), V.hi.max()))
        out += (
            f"the controller reads the state with an error in V (largest {big:g}); "
            "certified_fraction counts true initial states safe for every reading",
        )
    return out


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
