"""SCOTS in the comparison: SCOTS builds its own abstraction of each entry it can take.

Methods (model track; the entry's continuous-time vector field, sampled with its period):

- ``ddma.abstraction_tools.scots.reach`` (task ``reach_avoid``): SCOTS v0.2's growth-bound
  abstraction ([rungger2016scots] Sec. 2.1, Alg. 1; ``Abstraction::compute_gb``) and its
  reachability game (Sec. 2.3; ``solve_reachability_game``);
- ``ddma.abstraction_tools.scots.safety`` (task ``invariant_set``): the same abstraction and
  SCOTS's invariance game (``solve_invariance_game``).

The entry is set up the way SCOTS's own examples set up a system (the "vehicle" and "dcdc"
examples of SCOTS v0.2): the centre successor is a fixed-step classical Runge-Kutta
integration of the vector field over the sampling period, and the radius is the same scheme
applied to the growth-bound ODE ``r' = L(u) r + w`` of [reissig2017feedback] Thm. VIII.5.
SCOTS's driver (``ddma_scots_abstract``, ddma's C++ code compiled against SCOTS) has the
vector field in C++: any field affine in the state for each input point (its matrices are
read from the entry by evaluation and passed in a file), and the vehicle of
[reissig2017feedback] Sec. IX-A. Before each run the C++ successors are checked against the
entry's own vector field (same scheme, Python) and the entry against the sampled system the
run uses.

Grid: SCOTS's cells tile the state set X (grid box = X), so SCOTS's rule "a pair whose
reach box is not strictly inside the grid box gets no successors" keeps every successor in
X, as the specification needs (the harness counts leaving X as a violation). SCOTS gets as
many cells per axis as the shared grid: with an aligned shared grid these are exactly the
shared cells; with a centred one (whose face cells are cut to X, which SCOTS's uniform
cells cannot be) SCOTS's cells are slightly narrower and shifted, so SCOTS and the
centred methods compare at the same number of cells but not on the same cells. Inputs: the
shared input points (reach-avoid) or the points other grid methods use for safety, which
must be evenly spaced per axis (SCOTS's input grid is uniform).

SCOTS only runs in GitHub Actions (workflow ``outside-tools-scots.yml``); elsewhere the
runs are reported as not applicable. The guarantee is conditional
(``outside_tool_abstraction``: the Runge-Kutta error of the centre and of the radius is not
bounded; for a growth matrix with positive entries the Runge-Kutta radius is slightly below
the exact solution of the growth-bound ODE), and the harness's sampled checks test it.
"""

from __future__ import annotations

import math

import numpy as np

from ...catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ...catalogue._helpers import CellSet, _summary, grid_domain
from ...catalogue._reach import _avoid_boxes, _metrics, reach_grid
from ...catalogue._records import grid_record
from ...comparison._core import register
from ...core import Box, Citation, FiniteSet
from ...core.guarantee.builders import Scope

#: classical Runge-Kutta steps per sampling period: at least 5 (SCOTS's "dcdc" example and
#: the tool paper's vehicle, [rungger2016scots] Sec. 4.1: 5 steps of 0.06 s) and steps of at
#: most 0.1 (the "dcdc" example: 5 steps over tau = 0.5); option ``rk4_steps``
MIN_RK4_STEPS, MAX_RK4_STEP = 5, 0.1
#: Runge-Kutta steps per period of the check that the entry is the system the run samples
CHECK_STEPS = 400
#: largest grid (cells x inputs) SCOTS gets in the comparison
MAX_PAIRS = 5e7

SCOTS_CITE = Citation("rungger2016scots", "Sec. 2.1, Alg. 1 (abstraction); Sec. 2.3 (games)")
CODE_CITE = Citation(
    "rungger2017scotsv02", "Abstraction::compute_gb, solve_reachability_game, "
    "solve_invariance_game; examples vehicle and dcdc"
)  # fmt: skip
GROWTH_CITE = Citation("reissig2017feedback", "Thm. VIII.5 (growth bound); Sec. IX-A (vehicle)")


def rk4_steps(tau: float, options) -> int:
    """Runge-Kutta steps per period: ``options['rk4_steps']`` if given, else
    ``max(5, ceil(tau / 0.1))`` (see :data:`MIN_RK4_STEPS`)."""
    if "rk4_steps" in options:
        k = int(options["rk4_steps"])
        if k < 1:
            raise ValueError("rk4_steps must be at least 1")
        return k
    return max(MIN_RK4_STEPS, math.ceil(tau / MAX_RK4_STEP - 1e-9))


def _continuous(view):
    """The entry's continuous-time system from the benchmark registry (``None`` if the run
    is not of a sampled continuous-time entry)."""
    from ...benchmarks import get
    from ...core import is_continuous_time

    if "sampled" not in view.tags:
        return None
    try:
        sys_ = get(view.id).system
    except Exception:
        return None
    return sys_ if is_continuous_time(sys_) else None


def _w_box(sys_):
    """``(centre, half-width)`` of the disturbance (zeros of length 0 without one); a string
    when it is not a bounded box."""
    n_w = int(getattr(sys_, "n_w", 0) or 0)
    if n_w == 0:
        return np.zeros(0), np.zeros(0)
    d = getattr(sys_, "disturbance", None)
    W = getattr(d, "support", d)
    if not isinstance(W, Box) or not (np.all(np.isfinite(W.lo)) and np.all(np.isfinite(W.hi))):
        return "needs a bounded box of disturbances"
    lo, hi = np.asarray(W.lo, float), np.asarray(W.hi, float)
    return (lo + hi) / 2, (hi - lo) / 2


def _field(sys_, wc):
    """``g(x, u)``: the entry's vector field at the centre of the disturbances (rows)."""

    def g(x, u):
        x = np.atleast_2d(x)
        u = np.broadcast_to(np.atleast_2d(u), (len(x), np.atleast_2d(u).shape[1]))
        w = None if wc.size == 0 else np.tile(wc, (len(x), 1))
        return np.asarray(sys_.rhs(x, u, w), float)

    return g


def _is_vehicle(sys_) -> bool:
    from ...benchmarks import vehicle_maze

    return getattr(sys_, "vector_field", None) is vehicle_maze.dynamics


def _disturbance_matrix(sys_, X, inputs, wc, wh, rng):
    """E with ``f(x, u, w) = f(x, u, wc) + E (w - wc)`` (columns where ``wh > 0``), read by
    evaluation at the first input point and checked on random states of X widened threefold
    and random input points of ``inputs``; a string when the disturbance does not enter
    additively with the same E for every input."""
    U0 = inputs[0]
    n = len(X.lo)
    E = np.zeros((n, wc.size))
    if wc.size == 0:
        return E
    x0 = (np.asarray(X.lo) + np.asarray(X.hi)) / 2
    f0 = np.asarray(sys_.rhs(x0[None], U0[None], wc[None]), float)[0]
    for k in np.flatnonzero(wh > 0):
        w = wc.copy()
        w[k] += wh[k]
        E[:, k] = (np.asarray(sys_.rhs(x0[None], U0[None], w[None]), float)[0] - f0) / wh[k]
    c, h = (np.asarray(X.lo) + np.asarray(X.hi)) / 2, 1.5 * (np.asarray(X.hi) - np.asarray(X.lo))
    k = max(8, min(64, len(inputs)))
    xs = rng.uniform(c - h, c + h, (k, n))
    ws = rng.uniform(wc - wh, wc + wh, (k, wc.size))
    us = inputs[rng.integers(len(inputs), size=k)]
    us[0] = U0
    got = np.asarray(sys_.rhs(xs, us, ws), float)
    want = np.asarray(sys_.rhs(xs, us, np.tile(wc, (k, 1))), float) + (ws - wc) @ E.T
    if not np.allclose(got, want, rtol=1e-9, atol=1e-12 * (1 + np.abs(want).max())):
        return "needs a disturbance that enters the vector field additively"
    return E


def scots_system(view, inputs, rng=None):
    """The :class:`~ddma.tools.abstraction.scots.ScotsSystem` of a sampled continuous-time
    entry for the input points ``inputs`` (ddma order), or a string saying why there is
    none. Affine fields: ``(A_p, b_p)`` read from ``n + 1`` evaluations on X widened
    threefold and checked on random points there (the Runge-Kutta stages may leave X);
    growth matrix ``L_p`` = ``A_p`` with its off-diagonal entries in absolute value (the
    entrywise smallest matrix [reissig2017feedback] Thm. VIII.5 allows, since the Jacobian of
    an affine field is ``A_p``; the growth bound itself is not tight). Vehicle: ``L(u)`` of
    [reissig2017feedback] Sec. IX-A (entries (1,3), (2,3) equal to
    ``|u1| sqrt(tan(u2)^2 / 4 + 1)``). The disturbance enters as ``E (w - wc)``: its centre
    goes into ``b_p``, ``w = |E| wh`` into the growth bound."""
    from .scots import ScotsSystem

    sys_ = _continuous(view)
    if sys_ is None:
        return "needs a sampled continuous-time entry (SCOTS samples the vector field itself)"
    rng = np.random.default_rng(0) if rng is None else rng
    X = view.sets["X"]
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    wb = _w_box(sys_)
    if isinstance(wb, str):
        return wb
    wc, wh = wb
    inputs = np.atleast_2d(np.asarray(inputs, float))
    E = _disturbance_matrix(sys_, X, inputs, wc, wh, rng)
    if isinstance(E, str):
        return E
    w = np.abs(E) @ wh if wh.size else np.zeros(len(lo))
    n, M = len(lo), len(inputs)
    if _is_vehicle(sys_):
        u1, u2 = inputs[:, 0], inputs[:, 1]
        ell = np.abs(u1) * np.sqrt(np.tan(u2) ** 2 / 4 + 1)
        L = np.zeros((M, 3, 3))
        L[:, 0, 2] = L[:, 1, 2] = ell
        b = np.tile(E @ wc if wc.size else np.zeros(3), (M, 1))
        # the C++ vehicle is f; the entry's field at the disturbance centre must be f + E wc
        return ScotsSystem("vehicle", np.zeros((M, 3, 3)), b, L, w)
    g = _field(sys_, wc)
    c, h = (lo + hi) / 2, 1.5 * (hi - lo)  # X widened threefold
    test = rng.uniform(c - h, c + h, (8, n))
    A, b = np.zeros((M, n, n)), np.zeros((M, n))
    for p, u in enumerate(inputs):
        Y = g(np.vstack([c, c + np.diag(h)]), u)
        A[p] = ((Y[1:] - Y[0]) / h[:, None]).T
        b[p] = Y[0] - A[p] @ c
        res = np.abs(g(test, u) - (test @ A[p].T + b[p])).max()
        if not (np.all(np.isfinite(Y)) and res <= 1e-9 * (1 + np.abs(Y).max())):
            return (
                "SCOTS's driver has the vector field in C++ for affine fields and the "
                "vehicle only; this entry's field is neither"
            )
    L = np.abs(A)
    idx = np.arange(n)
    L[:, idx, idx] = A[:, idx, idx]
    return ScotsSystem("affine", A, b, L, w)


def _check(view, system, input_grid, inputs, tau, steps, rng):
    """None when SCOTS's C++ successors equal the entry's vector field under the same
    scheme, and the entry is the system the run samples; else the reason."""
    from .scots import rk4_period, scots_post

    sys_ = _continuous(view)
    wc, _ = _w_box(sys_)
    g = _field(sys_, wc)
    X = view.sets["X"]
    x = rng.uniform(X.lo, X.hi, (8, len(X.lo)))
    p = rng.integers(len(inputs), size=8)
    u = inputs[p]
    r = rng.uniform(0, 1, x.shape) * (np.asarray(X.hi) - np.asarray(X.lo)) / 10
    xp, rp = scots_post(system, input_grid, tau, steps, x, p, r)
    mine = rk4_period(lambda y: g(y, u), x, tau, steps)
    if not np.allclose(xp, mine, rtol=1e-9, atol=1e-9 * (1 + np.abs(mine).max())):
        return "SCOTS's C++ vector field differs from the entry's (internal error)"
    for k in range(len(x)):
        L = system.L[p[k]]
        want = rk4_period(lambda y, L=L: y @ L.T + system.w, r[k], tau, steps)[0]
        if not np.allclose(rp[k], want, rtol=1e-9, atol=1e-12 * (1 + np.abs(want).max())):
            return "SCOTS's C++ growth bound differs from ddma's (internal error)"
    fine = rk4_period(lambda y: g(y, u), x, tau, CHECK_STEPS)
    w = None if wc.size == 0 else np.tile(wc, (len(x), 1))
    run = np.asarray(view.system.step(x, u, w), float)
    if not np.allclose(run, fine, rtol=1e-6, atol=1e-8 * (1 + np.abs(fine).max())):
        return "the entry's continuous-time system does not match the sampled system run"
    return None


def _applies(task):
    def applies(view):
        from .scots import driver_path

        if driver_path("ddma_scots_abstract") is None:
            return (
                "needs SCOTS (driver ddma_scots_abstract, DDMA_SCOTS_BIN; built in the "
                "outside-tools-scots workflow)"
            )
        if _continuous(view) is None:
            return "needs a sampled continuous-time entry (SCOTS samples the vector field itself)"
        if getattr(view.time, "period", None) is None:
            return "needs the sampling period"
        X = view.sets.get("X")
        if not isinstance(X, Box) or not (np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
            return "needs a bounded box X (SCOTS's grid box)"
        if len(X.lo) > 6:
            return "SCOTS's grid is out of reach above 6 state dimensions"
        if task == "reach_avoid":
            if view.spec.kind != "reach_avoid" or "target" not in view.spec.sets:
                return "needs a reach-avoid specification with a target"
            if _avoid_boxes(view.spec.sets.get("avoid")) is None:
                return "needs an avoid set made of boxes"
            if not isinstance(view.spec.sets["target"], Box):
                return "needs a box target"
        else:
            if grid_domain(view) is not X:
                return "needs a bounded safe set inside a bounded X"
        return None

    return applies


def _input_points(view, ctx):
    """Input points of the safety runs (those of the other grid methods): the points of a
    finite U, else the centres of options['input_cells'] (default budget cells) cells per
    axis."""
    U = view.sets["U"]
    if isinstance(U, FiniteSet):
        return np.atleast_2d(np.asarray(U.points, float))
    k = int(ctx.budget.options.get("input_cells", ctx.budget.cells))
    lo, hi = np.asarray(U.lo, float), np.asarray(U.hi, float)
    axes = [lo[j] + (np.arange(k) + 0.5) * (hi[j] - lo[j]) / k for j in range(len(lo))]
    return np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(lo), -1).T


def _grids(X, cells, inputs):
    """SCOTS's state grid (``cells`` per axis tiling X) and input grid (the points
    ``inputs``, which must be the C-order product of evenly spaced axes)."""
    from .scots import UniformGrid, axis_grid

    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    eta = (hi - lo) / np.asarray(cells, float)
    sg = UniformGrid(eta, lo + eta / 2, hi - eta / 2)
    axes = [np.unique(inputs[:, j]) for j in range(inputs.shape[1])]
    try:
        ig = axis_grid(axes)
    except ValueError as exc:
        raise NotApplicable(str(exc)) from None
    pts = ig.points()
    if pts.shape != inputs.shape or not np.allclose(pts, inputs, rtol=0, atol=1e-9):
        raise NotApplicable("SCOTS needs the input points to be a product of axes")
    if float(sg.size) * ig.size > MAX_PAIRS:
        raise NotApplicable(f"more than {MAX_PAIRS:.0e} (cell, input) pairs for SCOTS")
    return sg, ig


def _cell_masks(sg):
    lo, hi = sg.partition().cell_boxes(np.arange(sg.size))
    return lo, hi


def _run(view, ctx, task):
    from ...synthesis.controllers import reach_avoid, safety
    from .scots import abstract_with_scots

    X = view.sets["X"]
    tau = float(view.time.period)
    steps = rk4_steps(tau, ctx.budget.options)
    rng = ctx.rng("scots-check")
    if task == "reach_avoid":
        _, inputs, (cells, _) = reach_grid(view, ctx)
    else:
        inputs = _input_points(view, ctx)
        cells = np.full(view.n_x, int(ctx.budget.cells))
    sg, ig = _grids(X, cells, inputs)
    system = scots_system(view, inputs, rng)
    if isinstance(system, str):
        raise NotApplicable(system)
    why = _check(view, system, ig, inputs, tau, steps, rng)
    if why:
        raise NotApplicable(why)
    clo, chi = _cell_masks(sg)
    if task == "reach_avoid":
        T = view.spec.sets["target"]
        avoid = np.zeros(sg.size, bool)
        for B in _avoid_boxes(view.spec.sets.get("avoid")):
            avoid |= np.all((chi >= B.lo) & (clo <= B.hi), axis=1)
        target = np.all((clo >= T.lo) & (chi <= T.hi), axis=1) & ~avoid
        out = abstract_with_scots(system, sg, ig, tau, steps, target=target, avoid=avoid)
        ctrl = reach_avoid(out.abstraction, target, avoid)
    else:
        S = view.spec.sets["safe"]
        safe = np.all((clo >= S.lo) & (chi <= S.hi), axis=1)
        out = abstract_with_scots(system, sg, ig, tau, steps, safe=safe)
        ctrl = safety(out.abstraction, safe)
    if not np.array_equal(np.asarray(ctrl.domain, bool), out.winning):
        raise RuntimeError(
            "SCOTS's winning set differs from ddma's fixed point on SCOTS's abstraction"
        )
    abst = out.abstraction
    if task == "reach_avoid":
        from ...methods.grid_reach import GridReachController

        result_ctrl = GridReachController(ctrl, abst.guarantee, time=view.time)
    else:
        from ...methods.growth_bound import GrowthBoundController

        # the safety controller of a feedback-refinement grid abstraction (Tabuada 2009,
        # Thm. 6.6; Reissig et al. 2017, Thm. VI.3); SCOTS's disabled pairs play the role of
        # the overflow symbols, as for ddma's own growth-bound abstraction
        result_ctrl = GrowthBoundController(ctrl.abstraction, ctrl.allowed, ctrl.domain)
    metrics = _metrics(abst, ctrl, abst.n_states * abst.n_inputs)
    metrics["scots_abstraction_s"] = out.info.get("t_abs", float("nan"))
    notes = (
        f"SCOTS v0.2 abstraction and {'reachability' if task == 'reach_avoid' else 'invariance'}"
        f" game; {steps} Runge-Kutta steps per period of {tau:g} for centre and growth bound "
        f"({system.kind} vector field in C++); {sg.shape} cells tiling X, {ig.size} inputs; "
        f"{100 * float(np.mean(abst.enabled)):.1f} % of (cell, input) pairs enabled",
        "SCOTS's winning set equals ddma's fixed point on SCOTS's abstraction; the "
        "controller table is ddma's (SCOTS keeps one input per cell for reach)",
    )
    record = grid_record(abst, view)
    return Outcome(
        _summary(result_ctrl.guarantee), CellSet(result_ctrl), metrics, "winning cells", notes,
        record=record,
    )  # fmt: skip


_PARAMETERS = {
    "tool": "SCOTS v0.2 (pinned public copy), sparse Abstraction::compute_gb and its games",
    "integrator": "classical Runge-Kutta, max(5, ceil(tau / 0.1)) steps per period (option "
    "rk4_steps), for the centre and for the growth-bound ODE r' = L r + w",
    "vector field": "affine per input point (read from the entry) or the vehicle, in C++",
    "grid": "the shared number of cells per axis, tiling X (aligned shared grid: the same "
    "cells; centred: same count, other cells)",
}


def _complexity(game):
    return Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P| (k n_x^2 + successor cells)) for k Runge-Kutta steps",
                None,
                "derived from rungger2016scots Alg. 1: one integration of the centre and "
                "one of the radius per (cell, input), then the cells of the reach box",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| + T)" if game == "reach" else "O(T)",
                None,
                "derived: SCOTS's games visit each transition a bounded number of times "
                "(T transitions)",
            ),
        )
    )


@register(
    "ddma.abstraction_tools.scots.reach",
    scope=Scope(time=("sampled",)),
    task="reach_avoid",
    applies=_applies("reach_avoid"),
    sources=[SCOTS_CITE, CODE_CITE, GROWTH_CITE],
    parameters=_PARAMETERS,
    description="SCOTS (Rungger-Zamani 2016) builds its own growth-bound abstraction of the "
    "entry (Runge-Kutta centre and growth bound, as its examples) and solves the "
    "reachability game",
    access="model",
    complexity=_complexity("reach"),
    version="1",
)
def _scots_reach(view, ctx):
    return _run(view, ctx, "reach_avoid")


@register(
    "ddma.abstraction_tools.scots.safety",
    scope=Scope(time=("sampled",)),
    task="invariant_set",
    applies=_applies("invariant_set"),
    sources=[SCOTS_CITE, CODE_CITE, GROWTH_CITE],
    parameters=_PARAMETERS,
    description="SCOTS (Rungger-Zamani 2016) builds its own growth-bound abstraction of the "
    "entry (Runge-Kutta centre and growth bound, as its examples) and solves the invariance "
    "game",
    access="model",
    complexity=_complexity("safety"),
    version="1",
)
def _scots_safety(view, ctx):
    return _run(view, ctx, "invariant_set")
