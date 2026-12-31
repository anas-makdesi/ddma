"""The built-in tasks and metrics of the comparison harness.

Every task metric is computed from the result's capabilities only, the same way for every
method, so that a method with another kind of set or model is measured with the same ruler.
Estimated metrics are Monte Carlo estimates with ``Budget.n_test`` points.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from ..catalogue import AnyOf, MemoryController
from ..core import Box, is_discrete_time, is_static_map
from ._core import (
    POINTWISE,
    Answering,
    BoxBounds,
    Family,
    Membership,
    Metric,
    Outcome,
    StaticController,
    Task,
    register_family,
    register_metric,
    register_task,
)
from ._criteria import CommonRegionCriterion, register_common_criterion

# The six starting families of the criteria decision doc (D3, accepted 2026-12-07); the
# set is open: register_family adds more.
for _f in (
    Family(
        "soundness",
        "whether the claimed guarantee survives the harness's checks; a gate: a refuted or "
        "vacuous run is reported but never ranked",
        gate=True,
    ),
    Family("guarantee", "strength of the claimed guarantee (kind, relation, parameters)"),
    Family("coverage", "how much of the domain the result says something about"),
    Family("tightness", "how conservative the result is where it says something"),
    Family("outcome", "how well the result serves the task (safe set size, robustness)"),
    Family("cost", "resources used: data, time, memory, size of the result"),
):
    register_family(_f)

#: Family and kind of each built-in metric, and tie tolerances. Timings within 20 % (or
#: 10 ms) of each other count as a tie: one wall-time measurement varies by about that
#: much between runs. The 20 % and 10 ms are a proposal (new, no source). Timings are soft
#: criteria (maintainer, 2026-12-07: noisy, not fully trusted; compared by their mean).
_TAGS = {
    "n_samples": dict(family="cost", kind="cost"),
    # the harness's own count, shown beside n_samples: ranking both would count samples twice
    "samples_drawn": dict(family="cost", kind="cost", use_in_dominance=False),
    "runtime_s": dict(family="cost", kind="cost", rtol=0.2, atol=0.01, soft=True),
    "query_time_s": dict(family="cost", kind="cost", rtol=0.2, atol=0.01, soft=True),
    "representation_size": dict(family="cost", kind="representation"),
    "n_abstract_states": dict(family="cost", kind="representation"),
    "n_abstract_inputs": dict(family="cost", kind="representation"),
    "n_transitions": dict(family="cost", kind="representation"),
    "bounded_fraction": dict(family="coverage", kind="semantic"),
    # mu on a method's own region is shown, not ranked: it rewards declining the hard part
    # of the domain; the dominance relation uses mu_common (criteria decision doc, D2)
    "mu": dict(family="tightness", kind="semantic", use_in_dominance=False),
    "mu_common": dict(family="tightness", kind="semantic"),
    "soundness_rate": dict(family="soundness", kind="semantic"),
    "soundness_rate_vertices": dict(family="soundness", kind="semantic"),
    "safe_set_fraction": dict(family="outcome", kind="semantic"),
    "invariance_violation_rate": dict(family="soundness", kind="semantic"),
    "invariance_violation_rate_boundary": dict(family="soundness", kind="semantic"),
    "invariance_violation_rate_boundary_vertices": dict(family="soundness", kind="semantic"),
    "disturbance_margin": dict(family="outcome", kind="semantic"),
    "invariance_violation_rate_vertices": dict(family="soundness", kind="semantic"),
}

# Metrics reported by methods themselves (the harness adds runtime_s).
for _m in (
    Metric("n_samples", "data points (transitions or map samples) the method used", "", "lower"),
    Metric(
        "samples_drawn",
        "samples of the system the harness counted (rows of recorded data and simulator "
        "answers); reported only under a sample limit",
        "",
        "lower",
    ),
    Metric("runtime_s", "wall time of the method (learning, abstraction, synthesis)", "s", "lower"),
    Metric(
        "representation_size",
        "size of the result in the method's own units (see the run's representation)",
    ),
    Metric("n_abstract_states", "states of the finite abstraction"),
    Metric("n_abstract_inputs", "inputs of the finite abstraction"),
    Metric("n_transitions", "transitions of the finite abstraction (state, input, successor)"),
    # model task
    Metric(
        "bounded_fraction",
        "fraction of the domain where the model gives finite bounds",
        "",
        "higher",
        True,
    ),
    Metric(
        "mu",
        "conservatism: volume of the model's value set over the volume of W, averaged "
        "over the domain where it is bounded (>= 1 for a sound model); criterion mu of "
        "[makdesi2024datadriven], Sec. V-A, as a Monte Carlo average. Compare mu only "
        "together with bounded_fraction: a model that declines to bound the hard part of "
        "the domain gets a lower mu",
        "",
        "lower",
        True,
    ),
    Metric(
        "mu_common",
        "mu averaged over the test points where every compared method gives finite bounds "
        "(criteria decision doc, D2): in the score table the region common to all ranked "
        "methods, in the dominance relation the region common to each pair. Not a "
        "per-run metric: computed from the runs' per-point values when methods are compared",
        "",
        "lower",
        True,
    ),
    Metric("query_time_s", "time to evaluate the model at the n_test test points", "s", "lower"),
    Metric(
        "soundness_rate",
        "fraction of random (z, w) whose true value lies in the model's set (1 for a sound model)",
        "",
        "higher",
        True,
    ),
    Metric(
        "soundness_rate_vertices",
        "fraction of random z whose true value lies in the model's set for every vertex w of "
        "W and for the random w (the worst case for an additive box W; 1 for a sound "
        "worst-case model)",
        "",
        "higher",
        True,
    ),
    # invariant_set task
    Metric(
        "safe_set_fraction",
        "volume of the certified set over the volume of the safe set (both within the "
        "evaluation region when the safe set is unbounded: its infinite bounds taken from "
        "the entry's evaluation box)",
        "",
        "higher",
        True,
    ),
    Metric(
        "invariance_violation_rate",
        "fraction of random states in the set whose certified input leads outside the "
        "set, or outside the safe set, for a random disturbance (0 for a sound method)",
        "",
        "lower",
        True,
    ),
    Metric(
        "invariance_violation_rate_boundary",
        "fraction of states near the boundary of the set (found by bisection between a "
        "state in the set and a state of the safe set S outside it) whose certified "
        "input leads outside the set, or outside S, for a random disturbance (0 for a "
        "sound method). An underestimated disturbance makes a set fail only where some "
        "successor lies within about the size of W of the set's boundary; for a slow "
        "system those states are near the boundary too, where uniform states rarely fall. "
        "The part of the set's boundary on the boundary of S is not sampled, and a set "
        "equal to S has no such states (no value)",
        "",
        "lower",
        True,
    ),
    Metric(
        "invariance_violation_rate_boundary_vertices",
        "as invariance_violation_rate_boundary, counting a state as a violation if the "
        "random w or any vertex of W leads outside (0 for a sound worst-case method)",
        "",
        "lower",
        True,
    ),
    Metric(
        "disturbance_margin",
        "smallest factor by which W, scaled about its centre, makes a vertex lead some "
        "tested state outside the set or outside the safe set S (a search over the "
        "uniform and boundary states and local perturbations of the closest calls; values "
        "from the ladder 1, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 100; 0 if a tested state has "
        "no valid certified input; inf if none fails). At most 1 means a counterexample to "
        "a worst-case claim was found; a sound worst-case method scores above 1. Any finite "
        "value is an observed failure; above 2 it is found by bisection, exact for a convex "
        "set and an additive disturbance and a heuristic otherwise (it can overstate the "
        "margin of a union of cells); above 1 the scaled vertices lie outside W, so beyond "
        "1 it is a diagnostic only",
        "",
        "higher",
        True,
    ),
    Metric(
        "invariance_violation_rate_vertices",
        "fraction of random states in the set whose certified input leads outside the "
        "set, or outside the safe set, for at least one vertex of W or the random w (the "
        "worst case for an additive disturbance and a convex set; 0 for a sound "
        "worst-case method)",
        "",
        "lower",
        True,
    ),
):
    register_metric(replace(_m, **_TAGS.get(_m.name, {})))

register_common_criterion(CommonRegionCriterion("mu_common", "mu"))


# ----------------------------------------------------------------------------- answers (CR-8)

#: Shown, not ranked (a proposal, review queue D31): a no is only as good as the claim it
#: rests on, and ranking undecided would favour pairs over methods that only answer yes.
_TAGS.update(
    answer_yes_fraction=dict(family="outcome", kind="semantic", use_in_dominance=False),
    answer_no_fraction=dict(family="outcome", kind="semantic", use_in_dominance=False),
    answer_undecided_fraction=dict(family="outcome", kind="semantic", use_in_dominance=False),
    answer_conflict_rate=dict(family="soundness", kind="semantic"),
)
for _m in (
    Metric(
        "answer_yes_fraction",
        "fraction of the task's test points the result answers yes: the points in its set, "
        "where a controller is certified under the result's guarantee (core requirement 9, "
        "CR-8)",
        "",
        "higher",
        True,
    ),
    Metric(
        "answer_no_fraction",
        "fraction of the task's test points the result answers no (proven that no "
        "controller exists, under the conditions of its no guarantee; only results with "
        "answer_at(x), such as a lower abstraction, answer no; 0 for the others)",
        "",
        "higher",
        True,
    ),
    Metric(
        "answer_undecided_fraction",
        "fraction of the task's test points the result answers neither yes nor no",
        "",
        "lower",
        True,
    ),
    Metric(
        "answer_conflict_rate",
        "fraction of the task's test points the result answers both yes (in its set) and no "
        "(answer_at): one of its guarantees is wrong (0 for a sound result; only for results "
        "with answer_at)",
        "",
        "lower",
        True,
    ),
):
    register_metric(replace(_m, **_TAGS[_m.name]))

ANSWER_METRICS = (
    "answer_yes_fraction",
    "answer_no_fraction",
    "answer_undecided_fraction",
    "answer_conflict_rate",
)


def answer_metrics(result, pts, yes=None) -> dict:
    """Yes / no / undecided over the test points ``pts`` (CR-8), and the per-point answers.

    Yes is membership in the result's set (``yes``, or ``result.contains(pts)``); no comes
    from ``result.answer_at(pts)`` (capability :class:`~ddma.catalogue.Answering`, -1 for
    no), absent for results that only answer yes. A result with ``certifies_points = False``
    (a set found on a relation that holds for most states of a cell only, R-0097) promises
    nothing about a given point, so it answers yes nowhere. Returns the metrics
    ``answer_yes_fraction``, ``answer_no_fraction``, ``answer_undecided_fraction`` (with
    ``answer_conflict_rate`` they sum to 1: a conflicting point is in none of the three),
    ``answer_conflict_rate`` (points both yes and no; only with ``answer_at``) and,
    under :data:`POINTWISE`, ``answer``: 1, 0 or -1 per point (NaN at a conflict), which
    :meth:`ddma.comparison.Results.answer_conflicts` compares between methods. Fractions of
    the same test points, so comparable across methods whatever their grids [elementary]."""
    n = max(1, len(pts))
    yes = np.asarray(result.contains(pts) if yes is None else yes, bool).reshape(-1)
    if not getattr(result, "certifies_points", True):
        yes = np.zeros(len(pts), bool)
    out = {}
    no = np.zeros(len(pts), bool)
    if isinstance(result, Answering):
        no = np.asarray(result.answer_at(pts)).reshape(-1) == -1
        both = yes & no
        out["answer_conflict_rate"] = float(both.sum() / n)
    else:
        both = np.zeros(len(pts), bool)
    ans = np.where(yes, 1.0, np.where(no, -1.0, 0.0))
    ans[both] = np.nan
    out["answer_yes_fraction"] = float((yes & ~both).sum() / n)
    out["answer_no_fraction"] = float((no & ~both).sum() / n)
    out["answer_undecided_fraction"] = float((~yes & ~no).sum() / n)
    out[POINTWISE] = {"answer": ans}
    return out


def _merge_pointwise(out: dict, extra: dict) -> dict:
    pw = dict(out.pop(POINTWISE, None) or {})
    pw.update(extra.pop(POINTWISE, None) or {})
    out.update(extra)
    if pw:
        out[POINTWISE] = pw
    return out


# ----------------------------------------------------------------------------- disturbances

#: Most vertices of W tested per point; above, the two extreme corners and random vertices.
MAX_VERTICES = 64


def disturbance_vertices(W, rng: np.random.Generator | None = None, max_vertices=MAX_VERTICES):
    """The vertices of the box ``W`` as rows (shape ``(n_v, n_w)``), or ``None`` without W.

    All ``2**n_w`` vertices when there are at most ``max_vertices``; otherwise the lower and
    upper corners plus ``max_vertices - 2`` distinct random vertices drawn with ``rng``. A
    degenerate side (``lo == hi``) gives repeated rows, which only repeats a test. Above the
    cap, the random vertices are drawn once and shared by all test points.

    Why vertices: for an additive disturbance, ``f(x, u) + W`` with ``W`` a box is the box
    with corners ``f(x, u) + w_lo`` and ``f(x, u) + w_hi`` (the model of
    [makdesi2021efficient], Sec. 3, eq. (2)), so a box contains every successor if and only
    if it contains the successors at the vertices of ``W``. The same holds for any convex
    set and any ``f`` affine in ``w`` (the successors are then the convex hull of the vertex
    successors). This step is elementary, not taken from a source. For a non-convex set (a
    union of cells) or ``f`` not affine in ``w``, the vertex test is not exact: a gap of the
    set inside the successors can be missed by every vertex. The vertex metrics therefore
    also count the failures of the random check, so they are never below it.
    """
    if max_vertices < 2:
        raise ValueError(f"max_vertices must be at least 2, got {max_vertices}")
    if W is None:
        return None
    lo, hi = np.asarray(W.lo, float), np.asarray(W.hi, float)
    n = lo.size
    if n < 63 and 2**n <= max_vertices:
        bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    else:
        rng = np.random.default_rng(0) if rng is None else rng
        picked = {(0,) * n, (1,) * n}
        while len(picked) < max_vertices:
            picked.add(tuple(rng.integers(0, 2, n)))
        bits = np.array(sorted(picked))
    return np.where(bits.astype(bool), hi, lo)


# ----------------------------------------------------------------------------- model


def _value_box(benchmark):
    """W in output units for a map F(z) = f(z) + w; None when it is not of that form."""
    s, W = benchmark.system, benchmark.noise.process
    if not is_static_map(s) or W is None or W.dim != s.n_r or s.n_w != s.n_r:
        return None
    return W


def evaluate_model(benchmark, outcome: Outcome, ctx) -> dict:
    """Metrics of a set-valued model of a static map F(z) = f(z) + w.

    Uses ``outcome.result.bounds(z) -> (lo, hi)`` (arrays ``(K, n_r)``). The test points are
    uniform on ``sets["Z"]``; ``w`` is drawn from the benchmark's noise.
    """
    model = outcome.result
    n = ctx.budget.n_test
    rng = ctx.rng("model-test")
    Z = benchmark.sets["Z"].sample(rng, n)
    t0 = time.perf_counter()
    lo, hi = model.bounds(Z)
    query = time.perf_counter() - t0
    lo = np.asarray(lo, float).reshape(n, -1)
    hi = np.asarray(hi, float).reshape(n, -1)
    bounded = np.all(np.isfinite(lo) & np.isfinite(hi), axis=1)
    w = benchmark.noise.sample(rng, n)
    y = benchmark.system.evaluate(Z, w)
    tol = 1e-9 * (1.0 + np.abs(y))
    inside = np.all((lo <= y + tol) & (y - tol <= hi), axis=1)
    out = {
        "query_time_s": query,
        "bounded_fraction": float(bounded.mean()),
        "soundness_rate": float(inside.mean()),
    }
    V = disturbance_vertices(benchmark.noise.process, ctx.rng("model-vertices"))
    if V is not None:
        # one vertex at a time keeps memory at the size of the random check
        sound = inside.copy()
        for v in V:
            yv = np.asarray(benchmark.system.evaluate(Z, np.tile(v, (n, 1))), float)
            yv = yv.reshape(n, -1)
            tv = 1e-9 * (1.0 + np.abs(yv))
            sound &= np.all((lo <= yv + tv) & (yv - tv <= hi), axis=1)
        out["soundness_rate_vertices"] = float(sound.mean())
    W = _value_box(benchmark)
    if W is not None and bounded.any():
        vol_w = float(np.prod(W.hi - W.lo))
        if vol_w > 0:
            ratio = np.full(n, np.nan)
            ratio[bounded] = np.prod(np.maximum(hi[bounded] - lo[bounded], 0.0), axis=1) / vol_w
            out["mu"] = float(ratio[bounded].mean())
            # per test point, for mu_common (the test points depend on the budget only)
            out[POINTWISE] = {"mu": ratio}
    return out


def _model_applies(b):
    if not is_static_map(b):
        return "needs a static map (the model task compares models of maps)"
    if "Z" not in b.sets:
        return "needs the map's domain sets['Z']"
    return None


def _model_vacuous(m):
    if m.get("bounded_fraction") == 0:
        return "bounded at no test point"
    return None


def _model_refuted(m):
    bad = [
        f"{k} = {m[k]:.3g}"
        for k in ("soundness_rate", "soundness_rate_vertices")
        if m.get(k, 1) < 1
    ]
    return ", ".join(bad) or None


register_task(
    Task(
        "model",
        "a set-valued model F(z) of a static map with noise, compared on the map's domain",
        evaluate_model,
        ("query_time_s", "bounded_fraction", "mu", "soundness_rate", "soundness_rate_vertices"),
        applies=_model_applies,
        capabilities=(BoxBounds,),
        vacuous=_model_vacuous,
        refuted=_model_refuted,
    )
)


# ----------------------------------------------------------------------------- invariance


def safe_box(benchmark):
    """The safe set of a safety specification, as specified (a ``Box``).

    A well-posed safety specification has its safe set inside X (maintainer's decision,
    2026-12-07); the ``invariant_set`` task does not apply to an entry whose safe set is not
    (:func:`safe_set_problem`), so successors are tested against this set alone, and
    leaving X is not a separate violation.
    """
    return benchmark.spec.sets["safe"]


#: Keys of ``Benchmark.sets`` that can give the bounded box on which an unbounded safe set
#: is measured, in order of preference.
EVALUATION_KEYS = ("X_eval", "X_data")


def evaluation_region(benchmark):
    """The bounded box on which the one-step checks sample states and the volume fraction
    is measured: the safe set itself when it is bounded; otherwise the safe set with each
    infinite bound replaced by the bound of the entry's evaluation box (``sets["X_eval"]``,
    else the data domain ``sets["X_data"]``). Finite bounds of the safe set are kept, so the
    box never cuts off a part of the certified set near a finite bound, where violations
    occur. ``None`` when there is no such bounded, non-empty box.

    An unbounded safe set inside an unbounded X is well-posed (for example a lower-closed
    safe set, [makdesi2026synthesis], Sec. 2.2 and 3, whose Sec. 6.1 example is unbounded;
    that X is lower-closed too is ddma's encoding, maintainer's decision 2026-12-07). The
    methods get the safe set as specified, only the harness's measurement is restricted to
    the box; states of the set outside the box are never tested.
    """
    safe = benchmark.spec.sets["safe"]
    if np.all(np.isfinite(safe.lo)) and np.all(np.isfinite(safe.hi)):
        return safe
    for key in EVALUATION_KEYS:
        E = benchmark.sets.get(key)
        if isinstance(E, Box):
            lo = np.where(np.isfinite(safe.lo), safe.lo, E.lo)
            hi = np.where(np.isfinite(safe.hi), safe.hi, E.hi)
            if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi):
                return Box(lo, hi)
    return None


def safe_set_problem(benchmark) -> str | None:
    """Why the safe set of a safety specification is unusable for the one-step checks, or
    ``None``: it must be a box inside X (else the specification is ill-posed, maintainer's
    decision 2026-12-07; relative tolerance 1e-12 per bound), and the checks need a bounded
    box to sample (:func:`evaluation_region`)."""
    safe, X = benchmark.spec.sets.get("safe"), benchmark.sets.get("X")
    if not isinstance(safe, Box) or not isinstance(X, Box):
        return "needs a box safe set and a box state set X"
    with np.errstate(invalid="ignore"):
        tol_lo = 1e-12 * np.maximum(1.0, np.abs(X.lo))
        tol_hi = 1e-12 * np.maximum(1.0, np.abs(X.hi))
        outside = np.any(safe.lo < X.lo - tol_lo) or np.any(safe.hi > X.hi + tol_hi)
    if outside:
        return (
            "the safe set is not inside X (a well-posed safety specification has it "
            "inside X; encode the safe set as its part inside X)"
        )
    if evaluation_region(benchmark) is None:
        given = [k for k in EVALUATION_KEYS if k in benchmark.sets]
        why = f" ({', '.join(given)} given, but unbounded or empty there)" if given else ""
        return (
            "the safe set is unbounded and the entry gives no usable evaluation box "
            f"(sets['X_eval'] or sets['X_data'], bounded where the safe set is not){why}"
        )
    D = benchmark.sets.get("X_data", X)
    if not (isinstance(D, Box) and np.all(np.isfinite(D.lo)) and np.all(np.isfinite(D.hi))):
        return "needs a bounded data domain (sets['X_data'], else X) to draw data from"
    return None


#: Bisection steps of the boundary check: the inner point ends within 2**-20 of the
#: segment's length of a point where membership changes. Not more: a state within
#: rounding error of the boundary of an exactly invariant set can step one ulp outside
#: it, which would be a false counterexample (PR 40 review).
N_BISECT = 20


def _one_step(benchmark, res, S, cand, rng, V):
    """Violation counts of the one-step check at the states ``cand`` (rows in the set).

    Returns ``(bad, bad_v)``: states whose certified input is missing, outside U, or leads
    outside the set or the safe set ``S`` for a random w drawn with ``rng``; and the same
    where also any vertex of W (rows of ``V``, or ``None``) counts.
    """
    U = benchmark.sets["U"]
    s = benchmark.system
    if getattr(res, "hold_input", None) is not None:
        return _held_steps(benchmark, res, S, cand, rng, V)
    us, ok = certified_inputs(res, cand, U, s.n_u)
    bad = int(np.sum(~ok))
    xs, us = np.asarray(cand, float)[ok], us[ok]
    bad_v = bad
    if len(xs):
        w = benchmark.noise.sample(rng, len(xs))
        nxt = s.step(xs, us, w)
        ok = np.asarray(res.contains(nxt), bool) & np.asarray(S.contains(nxt), bool)
        bad += int(np.sum(~ok))
        if V is not None:
            # a point fails if the random w or any vertex of W leads outside
            k, nv = len(xs), len(V)
            nxt = s.step(np.repeat(xs, nv, axis=0), np.repeat(us, nv, axis=0), np.tile(V, (k, 1)))
            okv = np.asarray(res.contains(nxt), bool) & np.asarray(S.contains(nxt), bool)
            bad_v += int(np.sum(~(ok & np.all(okv.reshape(k, nv), axis=1))))
    return bad, bad_v


def _held_steps(benchmark, res, S, cand, rng, V):
    """:func:`_one_step` for a sample-and-hold result (``res.hold_input(x) -> (u, n)``, e.g. a
    multi-layered controller, :class:`ddma.methods.multilayer.MultiLayerController`): the
    input is held for its ``n`` base steps; every state on the way must lie in the safe set
    ``S``, and the state after the ``n`` steps in the set and in ``S``. The random check
    draws a fresh disturbance at each base step; the vertex check holds each vertex of W
    over the ``n`` steps (constant disturbances only: a subset of the vertex signals). A
    design of ddma (batch H3 of the comparison), as the one-step check."""
    U = benchmark.sets["U"]
    s = benchmark.system
    xs = np.atleast_2d(np.asarray(cand, float))
    k = len(xs)
    us = np.full((k, s.n_u), np.nan)
    ns = np.zeros(k, int)
    ok = np.zeros(k, bool)
    for i, x in enumerate(xs):
        u, n = res.hold_input(x)
        if u is not None and int(n) >= 1:
            u = np.asarray(u, float).reshape(-1)
            if U.contains(u):
                ok[i], us[i], ns[i] = True, u, int(n)
    bad = int(np.sum(~ok))
    bad_v = bad
    xs, us, ns = xs[ok], us[ok], ns[ok]
    if not len(xs):
        return bad, bad_v

    def run(x, u, n, w_of):
        good = np.ones(len(x), bool)
        for t in range(int(n.max())):
            live = t < n
            if not live.any():
                break
            nxt = s.step(x[live], u[live], w_of(int(live.sum())))
            x = x.copy()
            x[live] = nxt
            good[live] &= np.asarray(S.contains(nxt), bool)
        return good & np.asarray(res.contains(x), bool) & np.asarray(S.contains(x), bool)

    good = run(xs, us, ns, lambda m: benchmark.noise.sample(rng, m))
    bad += int(np.sum(~good))
    if V is not None:
        nv = len(V)
        rep = lambda a: np.repeat(a, nv, axis=0)  # noqa: E731
        Vt = np.tile(V, (len(xs), 1))
        okv = np.ones(len(Vt), bool)
        x, u, n = rep(xs), rep(us), rep(ns)
        for t in range(int(n.max())):
            live = t < n
            if not live.any():
                break
            nxt = s.step(x[live], u[live], Vt[live])
            x[live] = nxt
            okv[live] &= np.asarray(S.contains(nxt), bool)
        okv &= np.asarray(res.contains(x), bool) & np.asarray(S.contains(x), bool)
        bad_v += int(np.sum(~(good & np.all(okv.reshape(len(xs), nv), axis=1))))
    return bad, bad_v


def boundary_points(contains, inner, outer, rng, n, steps=N_BISECT):
    """Up to ``n`` states of a set near its boundary, found with ``contains`` only.

    Draws ``n`` random pairs (a row of ``inner``, in the set; a row of ``outer``, not in
    it) and bisects each segment ``steps`` times, keeping the end in the set. The returned
    rows are in the set and within ``2**-steps`` of the segment's length of a point where
    membership changes, so for any set shape (a box, a union of cells, a level set) they
    lie at its boundary. Returns an empty array when ``inner`` or ``outer`` is empty.
    """
    if len(inner) == 0 or len(outer) == 0 or n <= 0:
        return np.empty((0, inner.shape[1] if inner.ndim == 2 else 0))
    a = inner[rng.integers(0, len(inner), n)].copy()
    b = outer[rng.integers(0, len(outer), n)].copy()
    for _ in range(steps):
        m = (a + b) / 2
        inside = np.asarray(contains(m), bool)
        a[inside] = m[inside]
        b[~inside] = m[~inside]
    # a stays in the set unless contains is not deterministic; keep only those that are
    return a[np.asarray(contains(a), bool)]


#: Scales of W tried by the margin search (1 is W itself).
MARGIN_LADDER = (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def certified_inputs(res, xs, U, n_u):
    """Certified inputs of the result ``res`` at the rows of ``xs``: ``(us, ok)``.

    ``us`` (len(xs), n_u) holds the inputs (the width of the result's inputs if it gives
    another one), ``ok`` marks the rows that have one in ``U``
    (rows not marked hold no meaningful value). A result with the batched capability
    :class:`BatchController` (``safe_inputs(xs) -> (us, has)``) answers all rows in one
    call; any other result is asked one state at a time with ``safe_input(x)``, where
    ``None`` or an input outside ``U`` means no certified input. Both give the same rows
    and inputs when ``safe_inputs`` agrees with ``safe_input`` row by row.
    """
    xs = np.asarray(xs, float)
    k = len(xs)
    batch = getattr(res, "safe_inputs", None)
    if batch is not None and k:
        us, has = batch(xs)
        ok = np.array(has, bool).reshape(k)
        if not ok.any():
            return np.full((k, n_u), np.nan), ok
        us = np.asarray(us, float).reshape(k, -1)
        ok[ok] = np.asarray(U.contains(us[ok]), bool).reshape(-1)
        return us, ok
    rows, ok = [None] * k, np.zeros(k, bool)
    for i, x in enumerate(xs):
        u = res.safe_input(x)
        if u is not None:
            u = np.asarray(u, float).reshape(-1)
            if U.contains(u):
                ok[i], rows[i] = True, u
    m = next((len(r) for r in rows if r is not None), n_u)
    us = np.full((k, m), np.nan)
    for i in np.flatnonzero(ok):
        us[i] = rows[i]
    return us, ok


#: Ladder scales tested one by one (the rest by bisection, see :func:`_margins`).
N_LINEAR = 4


def _margins(benchmark, res, S, xs, us, V):
    """Smallest scale of :data:`MARGIN_LADDER` at which a scaled vertex of W leads each row
    of ``xs`` (with input ``us``) outside the set or ``S``; ``inf`` when none does.

    The first :data:`N_LINEAR` scales (1 to 2) are tested one by one, scale 1 with the
    vertices ``V`` themselves. Above, a bisection over the ladder assumes that a larger W
    fails whenever a smaller one does. That holds for a convex set and a successor affine
    in w (the successors at scale t' < t are convex combinations of those at t and of the
    nominal one at the centre of W, which is in the set when the scale-t vertices are);
    for a non-convex set, such as a union of cells, values above 2 are a heuristic and
    can overstate the margin. Any finite value is an observed failure.
    """
    W = benchmark.noise.process
    c = (np.asarray(W.lo, float) + np.asarray(W.hi, float)) / 2
    k, nv = len(xs), len(V)
    ladder = np.asarray(MARGIN_LADDER)
    if k == 0:
        return np.full(0, np.inf)

    def fails(idx, t):
        """Whether the states ``idx`` fail at their scales ``t`` (one per state)."""
        m = len(idx)
        Vt = np.tile(V, (m, 1))
        t = np.repeat(t, nv)[:, None]
        w = np.where(t == 1.0, Vt, c + t * (Vt - c))  # scale 1: the vertices exactly
        nxt = benchmark.system.step(
            np.repeat(xs[idx], nv, axis=0), np.repeat(us[idx], nv, axis=0), w
        )
        ok = np.asarray(res.contains(nxt), bool) & np.asarray(S.contains(nxt), bool)
        return ~np.all(ok.reshape(m, nv), axis=1)

    out = np.full(k, np.inf)
    act = np.arange(k)
    for t in ladder[:N_LINEAR]:
        if not len(act):
            break
        f = fails(act, np.full(len(act), t))
        out[act[f]] = t
        act = act[~f]
    # bisection on the remaining indices: lo = largest index known to pass, hi = smallest
    # index known to fail (len: none yet)
    lo = np.full(k, N_LINEAR - 1)
    hi = np.full(k, len(ladder))
    act = act[hi[act] - lo[act] > 1]
    while len(act):
        mid = (lo[act] + hi[act]) // 2
        f = fails(act, ladder[mid])
        hi[act[f]] = mid[f]
        lo[act[~f]] = mid[~f]
        act = act[hi[act] - lo[act] > 1]
    found = np.isinf(out) & (hi < len(ladder))
    out[found] = ladder[hi[found]]
    return out


def margin_search(
    benchmark, res, S, start, V, rng, rounds=6, keep=200, spread=5, n_start=2_000, region=None
):
    """The disturbance margin of a set: a local search for the state that fails first.

    Starts from the rows of ``start`` (states in the set; a random ``n_start`` of them if
    there are more). Each round keeps the ``keep`` states with the smallest margin
    (:func:`_margins`), perturbs each ``spread`` times with Gaussian steps of
    ``0.02 / 2**round`` of the width of ``region`` (default ``S``) per axis, keeps the
    perturbations that are in the set and in ``region``, and scores them. Returns the smallest
    margin found (``inf`` if no scaled vertex ever leads outside). A state without a valid
    certified input has margin 0. New heuristic (M1 review, finding H1), not from a source:
    it finds counterexamples, it proves nothing.
    """
    U = benchmark.sets["U"]
    R = S if region is None else region
    width = np.asarray(R.hi, float) - np.asarray(R.lo, float)

    def score(xs):
        us, ok = certified_inputs(res, xs, U, benchmark.system.n_u)
        m = np.zeros(len(xs))
        if ok.any():
            m[ok] = _margins(benchmark, res, S, xs[ok], us[ok], V)
        return m

    xs = np.asarray(start, float)
    if len(xs) > n_start:
        xs = xs[rng.choice(len(xs), n_start, replace=False)]
    m = score(xs)
    for r in range(rounds):
        if len(xs) == 0 or m.min() <= MARGIN_LADDER[0]:  # a counterexample: done
            break
        base = xs[np.argsort(m, kind="stable")[:keep]]
        cand = np.repeat(base, spread, axis=0)
        cand = cand + rng.standard_normal(cand.shape) * (0.02 / 2**r) * width
        cand = cand[np.asarray(res.contains(cand), bool) & np.asarray(R.contains(cand), bool)]
        if len(cand):
            xs = np.vstack([xs, cand])
            m = np.concatenate([m, score(cand)])
    return float(m.min()) if len(m) else float("inf")


def evaluate_invariant_set(benchmark, outcome: Outcome, ctx, n_check: int | None = None) -> dict:
    """Metrics of a certified controlled invariant set for a safety specification.

    Uses ``outcome.result.contains(x)`` (rows) and ``outcome.result.safe_input(x)`` (one
    state, returns an input or ``None``). The volume fraction is estimated with
    ``n_test`` uniform points in the evaluation region R (:func:`evaluation_region`: S
    itself when it is bounded, else S with its infinite bounds taken from the entry's
    evaluation box; R is not passed to the method). Two one-step checks follow; each applies
    the certified input and a disturbance drawn from the benchmark's noise, and counts
    successors outside the set or outside S (or missing inputs):

    - the *uniform* check takes up to ``n_check`` of the test points that lie in the set
      (``invariance_violation_rate``);
    - the *boundary* check takes up to ``n_check`` states at the boundary of the set, found
      by bisection between test points in the set and test points of R outside it
      (:func:`boundary_points`; ``invariance_violation_rate_boundary``). A set computed
      with an underestimated disturbance fails only within about the size of W of its
      boundary, where uniform points almost never fall (M1 review, finding H1).

    When the benchmark has a disturbance set ``W``, both checks also test every vertex of
    ``W`` (:func:`disturbance_vertices`); a state counts as a violation if the random
    disturbance or any vertex leads outside (the ``_vertices`` rates, never below the
    random ones). Counting successors outside S catches a set that is not contained in S
    (successors that land in the set but outside S); the checks test the invariance of the
    part of the set inside S, which is what safety needs, not containment in S itself.

    When W is given, :func:`margin_search` then looks for the state that fails first under
    a scaled W, starting from up to ``n_check`` of the tested states
    (``disturbance_margin``; at most 1 is a counterexample to a worst-case claim).

    A sample-and-hold result (``hold_input(x) -> (u, n)``) is checked over its held steps
    instead of one step (:func:`_held_steps`: safe at every base step, in the set at the
    end), and gets no ``disturbance_margin``.

    ``n_check`` defaults to ``budget.options["n_check"]``, else 2,000. When no test point
    lies in the set, only ``safe_set_fraction`` (0) is reported, and the run is marked
    vacuous.

    S is the safe set as specified (:func:`safe_box`); the task applies only when it lies
    inside X.
    """
    res = outcome.result
    if n_check is None:
        n_check = int(ctx.budget.options.get("n_check", 2_000))
    S = safe_box(benchmark)
    R = evaluation_region(benchmark)
    rng = ctx.rng("invariance-test")
    pts = R.sample(rng, ctx.budget.n_test)
    inside = np.asarray(res.contains(pts), bool)
    out = {"safe_set_fraction": float(inside.mean())}
    _merge_pointwise(out, answer_metrics(res, pts, inside))
    cand = pts[inside][:n_check]
    if len(cand) == 0:
        return out
    V = disturbance_vertices(benchmark.noise.process, ctx.rng("invariance-vertices"))
    bad, bad_v = _one_step(benchmark, res, S, cand, rng, V)
    out["invariance_violation_rate"] = bad / len(cand)
    if V is not None:
        out["invariance_violation_rate_vertices"] = bad_v / len(cand)
    # boundary check: its own generator, so the uniform check above is unchanged
    rng_b = ctx.rng("invariance-boundary")
    edge = boundary_points(res.contains, pts[inside], pts[~inside], rng_b, n_check)
    if len(edge):
        bad, bad_v = _one_step(benchmark, res, S, edge, rng_b, V)
        out["invariance_violation_rate_boundary"] = bad / len(edge)
        if V is not None:
            out["invariance_violation_rate_boundary_vertices"] = bad_v / len(edge)
    if V is not None and getattr(res, "hold_input", None) is None:
        # the margin search applies one input per step: not for sample-and-hold results
        rng_m = ctx.rng("invariance-margin")
        start = np.vstack([cand, edge]) if len(edge) else cand
        out["disturbance_margin"] = margin_search(
            benchmark, res, S, start, V, rng_m, n_start=n_check, region=R
        )
    return out


#: Entries whose safe set is itself invariant under a constant input, so the volume
#: fraction 1 is attainable without any method (M1 review, finding H8; checked by
#: ``tests/test_comparison.py::test_trivially_invariant_entries``). On these entries
#: ``safe_set_fraction`` measures conservatism against a known answer. [elementary] With
#: u = 0: the chains give |x_i+| <= 0.5 * 2 + 0.1 + 0.1 = 1.2 < 2; the Lotka-Volterra
#: Euler step is increasing in its own state (derivative >= 1 + 0.1 (1 - 3.6 - 0.3) > 0)
#: and decreasing in the other, so its range on [0.5, 1.5]^2 is [0.505, 1.365]; the DC motor
#: gives |x1+| <= 0.005, |x2+| <= 0.055 < 0.5; the ring of Samari et al. gives
#: |x_i+| <= 0.6 * 0.25 + 0.06 * 0.25 + 0.0089 = 0.174 < 0.25.
TRIVIALLY_INVARIANT = {
    "dc_motor_lavaei": "u = 0",
    "lotka_volterra_2d_euler": "u = 0",
    "nonlinear_chain_10d": "u = 0",
    "nonlinear_chain_10d_open": "u = 0",
    "nonlinear_ring_samari": "u = 0",
}


def _invariant_notes(b):
    u = TRIVIALLY_INVARIANT.get(b.id)
    if u is None:
        return ()
    return (
        f"the safe set itself is invariant under the constant input {u} (no disturbance; "
        "checked on random points and every vertex), so safe_set_fraction 1 is attainable "
        "trivially",
    )


def _invariant_applies(b):
    if not is_discrete_time(b):
        return (
            "needs a discrete-time system, or a continuous-time one with a sampling period "
            "(setup['tau'] or Budget.options['tau']), which the harness then samples"
        )
    if b.spec.kind != "safety":
        return f"needs a safety specification (entry has {b.spec.kind!r})"
    problem = safe_set_problem(b)
    if problem is not None:
        return problem
    if "U" not in b.sets:
        return "needs an input set U"
    return None


def _invariant_vacuous(m):
    if m.get("safe_set_fraction") == 0:
        return "no test point in the set"
    return None


_INV_RATES = (
    "invariance_violation_rate",
    "invariance_violation_rate_vertices",
    "invariance_violation_rate_boundary",
    "invariance_violation_rate_boundary_vertices",
)


def _invariant_refuted(m):
    bad = [f"{k} = {m[k]:.3g}" for k in (*_INV_RATES, "answer_conflict_rate") if m.get(k, 0) > 0]
    if m.get("disturbance_margin", np.inf) <= 1:
        bad.append(f"disturbance_margin = {m['disturbance_margin']:.3g}")
    return ", ".join(bad) or None


register_task(
    Task(
        "invariant_set",
        "a certified controlled invariant subset of the safe set of a safety specification",
        evaluate_invariant_set,
        ("safe_set_fraction", *_INV_RATES, "disturbance_margin", *ANSWER_METRICS),
        applies=_invariant_applies,
        capabilities=(Membership, StaticController),
        vacuous=_invariant_vacuous,
        refuted=_invariant_refuted,
        notes=_invariant_notes,
    )
)


# ----------------------------------------------------------------------------- reach-avoid

#: Default closed-loop horizon (steps) and number of start states of the reach-avoid check.
REACH_HORIZON = 1_000
REACH_N_CHECK = 300

_TAGS.update(
    winning_fraction=dict(family="outcome", kind="semantic"),
    initial_states_won=dict(family="outcome", kind="semantic"),
    reach_violation_rate=dict(family="soundness", kind="semantic"),
    reach_violation_rate_vertices=dict(family="soundness", kind="semantic"),
    # averaged over each method's own winning set, so not comparable across methods
    steps_to_target=dict(family="outcome", kind="semantic", use_in_dominance=False),
    # proven worst-case times (CR-5: time to target is the default comparison cost)
    time_to_target=dict(family="outcome", kind="semantic"),
    time_to_target_common=dict(family="outcome", kind="semantic"),
    time_bound_violation_rate=dict(family="soundness", kind="semantic"),
)
for _m in (
    Metric(
        "winning_fraction",
        "fraction of the free state set (X minus the avoid set) in the result's set, from "
        "which the result claims the target is reached",
        "",
        "higher",
        True,
    ),
    Metric(
        "initial_states_won",
        "fraction of the source's initial states (sets['X0'], when the source states one) "
        "in the result's set: whether the method solves the source's own problem",
        "",
        "higher",
    ),
    Metric(
        "reach_violation_rate",
        "fraction of closed-loop runs from states of the set that hit the avoid set, leave "
        "X, get no admissible input, or miss the target within the horizon (random "
        "disturbance at each step; avoid and X checked at the sampling instants only)",
        "",
        "lower",
        True,
    ),
    Metric(
        "reach_violation_rate_vertices",
        "as reach_violation_rate, with a random vertex of W at each step",
        "",
        "lower",
        True,
    ),
    Metric(
        "steps_to_target",
        "mean number of steps to the target over the closed-loop runs that reached it",
        "",
        "lower",
        True,
    ),
    Metric(
        "time_to_target",
        "worst-case time to the target from the source's initial states, certified under "
        "the result's guarantee: the largest of the controller's bounds over sets['X0'] "
        "(steps times the sampling period; in steps for a discrete-time entry without a "
        "period), against every disturbance in W. Only when the result wins every initial "
        "state and its controller proves a step "
        "count (ddma's reach-avoid value, Reissig and Rungger 2019, Thm. IV.1 with cost 1 "
        "per step); the default comparison cost (CR-5)",
        "s (steps without a sampling period)",
        "lower",
    ),
    Metric(
        "time_to_target_common",
        "certified worst-case time to the target (as time_to_target), averaged over the test "
        "points where every compared method proves one (common region)",
        "s (steps without a sampling period)",
        "lower",
    ),
    Metric(
        "time_bound_violation_rate",
        "fraction of the closed-loop runs with a finite bound that reached the target later "
        "than the controller's bound (random disturbance or vertex of W; 0 for a sound "
        "bound). A sound run whose bound exceeds the horizon is counted in "
        "reach_violation_rate instead (choose the horizon above the bounds)",
        "",
        "lower",
        True,
    ),
):
    register_metric(replace(_m, **_TAGS[_m.name]))

# mean of the proven times over the region where every compared method proves one
register_common_criterion(CommonRegionCriterion("time_to_target_common", "time_to_target_bound"))


def _reach_applies(b):
    if not is_discrete_time(b):
        return (
            "needs a discrete-time system, or a continuous-time one with a sampling period "
            "(setup['tau'] or Budget.options['tau']), which the harness then samples"
        )
    if b.spec.kind != "reach_avoid":
        return f"needs a reach-avoid specification (entry has {b.spec.kind!r})"
    X = b.sets.get("X")
    if not (isinstance(X, Box) and np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
        return "needs a bounded box state set X (test states are drawn from it)"
    if "target" not in b.spec.sets:
        return "needs a target set (spec.sets['target'])"
    if "U" not in b.sets:
        return "needs an input set U"
    return None


def _closed_loop(benchmark, res, starts, rng, V, horizon):
    """Run the closed loop from each row of ``starts``; returns (failed, steps) with
    ``steps`` the step at which the target was reached (NaN if never)."""
    s, X, U = benchmark.system, benchmark.sets["X"], benchmark.sets["U"]
    target = benchmark.spec.sets["target"]
    avoid = benchmark.spec.sets.get("avoid")
    k = len(starts)
    x = np.array(starts, float)
    failed = np.zeros(k, bool)
    steps = np.full(k, np.nan)
    # a start in the avoid set or outside X fails at once; one in the target has reached it
    bad0 = ~np.asarray(X.contains(x), bool)
    if avoid is not None:
        bad0 |= np.asarray(avoid.contains(x), bool)
    failed[bad0] = True
    there = np.asarray(target.contains(x), bool) & ~bad0
    steps[there] = 0
    active = ~there & ~bad0
    # sample-and-hold results (e.g. multi-layered controllers) give an input and the number
    # of base steps to hold it: ``res.hold_input(x) -> (u, n)``
    hold = getattr(res, "hold_input", None)
    held = np.zeros((k, s.n_u))
    left = np.zeros(k, int)
    # controllers with memory (e.g. :class:`ddma.core.TrackingController`, which tracks an
    # abstract state): ``res.start(x) -> memory``, ``res.choose(x, memory) -> (u, a)``,
    # ``res.update(memory, a, x, x_next) -> memory`` (RelationError: the run fails; other
    # errors propagate). Marked by ``memory_controller = True`` (MemoryController), since
    # other results have methods of these names with other signatures (RefinedController)
    tracking = getattr(res, "memory_controller", False) is True and hold is None
    memory: list = [None] * k
    picked: list = [None] * k
    if tracking:
        for i in np.flatnonzero(active):
            memory[i] = res.start(x[i])
    for t in range(1, horizon + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        if tracking:
            us = np.zeros((idx.size, s.n_u))
            ok = np.ones(idx.size, bool)
            for j, i in enumerate(idx):
                u, a = res.choose(x[i], memory[i])
                if u is None or not U.contains(np.asarray(u, float).reshape(-1)):
                    ok[j] = False
                else:
                    us[j], picked[i] = np.asarray(u, float).reshape(-1), a
        elif hold is None:
            us, ok = certified_inputs(res, x[idx], U, s.n_u)
        else:
            us = np.zeros((idx.size, s.n_u))
            ok = np.ones(idx.size, bool)
            for j, i in enumerate(idx):
                if left[i] > 0:
                    us[j] = held[i]
                    left[i] -= 1
                    continue
                u, n_hold = hold(x[i])
                if u is None or not U.contains(np.asarray(u, float).reshape(-1)):
                    ok[j] = False
                else:
                    us[j] = np.asarray(u, float).reshape(-1)
                    held[i], left[i] = us[j], int(n_hold) - 1
        failed[idx[~ok]] = True
        active[idx[~ok]] = False
        idx, us = idx[ok], us[ok]
        if idx.size == 0:
            break
        if V is None:
            w = benchmark.noise.sample(rng, idx.size)
        else:
            w = V[rng.integers(len(V), size=idx.size)]
        nxt = s.step(x[idx], us, w)
        if tracking:
            from ..core.relation.relations import RelationError

            for j, i in enumerate(idx):
                try:
                    memory[i] = res.update(memory[i], picked[i], x[i], nxt[j])
                except RelationError:
                    memory[i] = None  # the relation broke: no input next step, the run fails
        x[idx] = nxt
        bad = ~np.asarray(X.contains(nxt), bool)
        if avoid is not None:
            bad |= np.asarray(avoid.contains(nxt), bool)
        hit = np.asarray(target.contains(nxt), bool) & ~bad
        failed[idx[bad]] = True
        steps[idx[hit]] = t
        active[idx[bad | hit]] = False
    failed |= active  # horizon reached without the target
    return failed, steps


def time_unit(benchmark) -> float:
    """Length of one step of a discrete-time entry in seconds: the sampling period of a
    sampled entry (``setup["sampled"]["tau"]``, :func:`ddma.comparison.sampled_entry`), else
    the period of the system's time domain, else 1 (time counted in steps)."""
    tau = (benchmark.setup.get("sampled") or {}).get("tau")
    if tau is None:
        tau = getattr(getattr(benchmark.system, "time", None), "period", None)
    return 1.0 if tau is None else float(tau)


def proven_steps(result, x) -> np.ndarray | None:
    """The result's proven worst-case number of steps to the target at each row of ``x``
    (``result.steps_bound(x)``; ``inf`` where it proves none), or ``None`` when the result
    has no such bound (e.g. a sample-and-hold or switching controller; a sample-and-hold
    result whose bound counts base steps says so with ``steps_bound_counts_held = True``,
    e.g. ``ddma.durations.reach``). The bound is
    certified under the result's guarantee (as strong as its status: published, or new)."""
    bound = getattr(result, "steps_bound", None)
    # a sample-and-hold result counts its steps in held periods: no bound in base steps,
    # unless it says its bound counts the held base periods (steps_bound_counts_held)
    held = getattr(result, "hold_input", None) is not None
    if bound is None or (held and getattr(result, "steps_bound_counts_held", False) is not True):
        return None
    x = np.atleast_2d(np.asarray(x, float))
    return np.asarray(bound(x), float).reshape(len(x))


def evaluate_reach_avoid(
    benchmark, outcome: Outcome, ctx, n_check: int | None = None, horizon: int | None = None
) -> dict:
    """Metrics of a certified reach-avoid controller.

    Uses ``outcome.result.contains(x)`` (rows: the states from which the result claims the
    target is reached) and ``outcome.result.safe_input(x)`` (one state, returns an input or
    ``None``); a result with ``hold_input(x) -> (u, n)`` (a sample-and-hold controller, e.g.
    :class:`ddma.methods.multilayer.MultiLayerController`) has its input held for ``n`` steps
    instead, and a controller with memory (``start``, ``choose``, ``update``, e.g.
    :class:`ddma.core.TrackingController`) keeps one memory per run (a run whose memory cannot
    be updated, a broken relation, fails). ``winning_fraction`` is estimated with ``n_test``
    uniform points of X outside the avoid set; ``initial_states_won`` is the fraction of the
    source's initial states in the set (only when the source states an initial set:
    ``setup["X0_source"]``, finite ``sets["X0"]``). The closed-loop check then starts from up to
    ``n_check`` states of the set (the initial states in it first, then test points) and applies
    the certified input until the target is reached, with a disturbance drawn at each step from
    the benchmark's noise (``reach_violation_rate``) or a random vertex of W
    (``reach_violation_rate_vertices``, when W has vertices). A run fails when it starts in or
    hits the avoid set, leaves X, gets no admissible input, or has not reached the target after
    ``horizon`` steps (a sound controller that needs longer is counted as failing: choose
    ``horizon`` above its worst case). States are checked at the sampling instants only: a
    continuous-time trajectory between two instants is not checked (as in the sources'
    sampled-system specifications).

    ``n_check`` and ``horizon`` default to ``budget.options["n_check_reach"]`` (300) and
    ``budget.options["horizon"]`` (1,000). A design of ddma (new, no source); the metric
    names follow the invariant-set task.

    Time to target (the default comparison cost, CR-5): a result with ``steps_bound(x)``
    (e.g. :meth:`ddma.Controller.steps_bound`) proves a worst-case number of steps from
    each state of its set. ``time_to_target`` is the largest bound over the source's
    initial states, in seconds (:func:`time_unit`), when the result wins all of them; the
    per-test-point bounds (``pointwise["time_to_target_bound"]``, NaN outside the set) give
    the common-region criterion ``time_to_target_common``. ``time_bound_violation_rate``
    is the share of the checked runs that reached the target later than their start's
    bound (0 for a sound bound; the run is then refuted).
    """
    res = outcome.result
    opts = ctx.budget.options
    n_check = int(opts.get("n_check_reach", REACH_N_CHECK)) if n_check is None else n_check
    horizon = int(opts.get("horizon", REACH_HORIZON)) if horizon is None else horizon
    X = benchmark.sets["X"]
    avoid = benchmark.spec.sets.get("avoid")
    rng = ctx.rng("reach-test")
    pts = X.sample(rng, ctx.budget.n_test)
    free = np.ones(len(pts), bool) if avoid is None else ~np.asarray(avoid.contains(pts), bool)
    inside = np.asarray(res.contains(pts), bool) & free
    out = {"winning_fraction": float(inside.sum() / max(1, free.sum()))}
    # answers over the free test points; per point NaN in the avoid set
    ans = answer_metrics(res, pts[free], inside[free])
    per_answer = np.full(len(pts), np.nan)
    per_answer[free] = ans[POINTWISE]["answer"]
    ans[POINTWISE] = {"answer": per_answer}
    _merge_pointwise(out, ans)
    unit = time_unit(benchmark)
    bound_pts = proven_steps(res, pts)
    # no finite bound at any test point of the set (a rank or a cost, not a step count, or
    # a set the test points miss): no per-point values
    if bound_pts is not None and np.any(np.isfinite(bound_pts) & inside):
        per_point = np.where(inside & np.isfinite(bound_pts), bound_pts * unit, np.nan)
        _merge_pointwise(out, {POINTWISE: {"time_to_target_bound": per_point}})
    starts = pts[inside][:n_check]
    X0 = benchmark.sets.get("X0")
    if "X0_source" in benchmark.setup and hasattr(X0, "points"):
        won = np.asarray(res.contains(X0.points), bool)
        out["initial_states_won"] = float(won.mean())
        starts = np.vstack([X0.points[won], starts])[:n_check] if won.any() else starts
        if bound_pts is not None and won.all():
            b0 = proven_steps(res, X0.points)
            if np.all(np.isfinite(b0)):
                out["time_to_target"] = float(b0.max() * unit)
    if len(starts) == 0:
        return out
    bound = None if bound_pts is None else proven_steps(res, starts)
    failed, steps = _closed_loop(
        benchmark, res, starts, ctx.rng("reach-disturbance"), None, horizon
    )
    out["reach_violation_rate"] = float(failed.mean())
    if np.any(~np.isnan(steps)):
        out["steps_to_target"] = float(np.nanmean(steps))
    late = None if bound is None else ~np.isnan(steps) & (steps > bound)
    V = disturbance_vertices(benchmark.noise.process, ctx.rng("reach-vertices"))
    if V is not None:
        failed_v, steps_v = _closed_loop(
            benchmark, res, starts, ctx.rng("reach-disturbance-vertices"), V, horizon
        )
        out["reach_violation_rate_vertices"] = float(failed_v.mean())
        if late is not None:
            late |= ~np.isnan(steps_v) & (steps_v > bound)
    if late is not None and np.any(np.isfinite(bound)):
        # over the starts with a finite bound only (an infinite bound claims nothing)
        out["time_bound_violation_rate"] = float(late[np.isfinite(bound)].mean())
    return out


def _reach_vacuous(m):
    if m.get("winning_fraction") == 0 and not m.get("initial_states_won"):
        return "no test point in the set"
    return None


def _reach_refuted(m):
    bad = [
        f"{k} = {m[k]:.3g}"
        for k in (
            "reach_violation_rate",
            "reach_violation_rate_vertices",
            "time_bound_violation_rate",
            "answer_conflict_rate",
        )
        if m.get(k, 0) > 0
    ]
    return ", ".join(bad) or None


register_task(
    Task(
        "reach_avoid",
        "a certified set of states from which a controller reaches the target of a "
        "reach-avoid specification while avoiding its avoid set, and the controller",
        evaluate_reach_avoid,
        (
            "winning_fraction",
            "initial_states_won",
            "reach_violation_rate",
            "reach_violation_rate_vertices",
            "steps_to_target",
            "time_to_target",
            "time_bound_violation_rate",
            *ANSWER_METRICS,
        ),
        applies=_reach_applies,
        capabilities=(Membership, AnyOf(StaticController, MemoryController)),
        vacuous=_reach_vacuous,
        refuted=_reach_refuted,
    )
)
