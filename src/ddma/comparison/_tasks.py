"""The built-in tasks and metrics of the comparison harness.

Every task metric is computed from the result's capabilities only, the same way for every
method, so that a method with another kind of set or model is measured with the same ruler.
Estimated metrics are Monte Carlo estimates with ``Budget.n_test`` points.
"""

from __future__ import annotations

import time

import numpy as np

from ..core import is_static_map
from ._core import Metric, Outcome, Task, register_metric, register_task

# Metrics reported by methods themselves (the harness adds runtime_s).
for _m in (
    Metric("n_samples", "data points (transitions or map samples) the method used", "", "lower"),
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
        "[makdesi2024datadriven], Sec. V-A, as a Monte Carlo average",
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
        "volume of the certified set over the volume of the safe set",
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
    register_metric(_m)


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
            vol = np.prod(np.maximum(hi[bounded] - lo[bounded], 0.0), axis=1)
            out["mu"] = float(vol.mean() / vol_w)
    return out


register_task(
    Task(
        "model",
        "a set-valued model F(z) of a static map with noise, compared on the map's domain",
        evaluate_model,
        ("query_time_s", "bounded_fraction", "mu", "soundness_rate", "soundness_rate_vertices"),
    )
)


# ----------------------------------------------------------------------------- invariance


def safe_box(benchmark):
    """The safe set of a safety specification, intersected with X (a ``Box``)."""
    from ..core import Box

    safe, X = benchmark.spec.sets["safe"], benchmark.sets["X"]
    return Box(np.maximum(safe.lo, X.lo), np.minimum(safe.hi, X.hi))


def evaluate_invariant_set(benchmark, outcome: Outcome, ctx, n_check: int = 2_000) -> dict:
    """Metrics of a certified controlled invariant set for a safety specification.

    Uses ``outcome.result.contains(x)`` (rows) and ``outcome.result.safe_input(x)`` (one
    state, returns an input or ``None``). The volume fraction is estimated with
    ``n_test`` uniform points in the safe set; the one-step check takes up to ``n_check``
    of those that lie in the set, applies the certified input and a disturbance drawn from
    the benchmark's noise, and counts successors outside the set or outside the safe set (or
    missing inputs). When the benchmark has a disturbance set ``W``, the same points are
    also tested at every vertex of ``W`` (:func:`disturbance_vertices`), and a point counts
    as a violation if the random disturbance or any vertex leads outside: this rate is
    reported next to the random one and is never below it. Counting successors outside
    the safe set can catch a set that is not contained in the safe set (successors that
    land in the set but outside the safe set);
    the check tests the invariance of the part of the set inside the safe set, which is what
    safety needs, but does not test containment in the safe set itself.
    """
    res = outcome.result
    S = safe_box(benchmark)
    rng = ctx.rng("invariance-test")
    pts = S.sample(rng, ctx.budget.n_test)
    inside = np.asarray(res.contains(pts), bool)
    out = {"safe_set_fraction": float(inside.mean())}
    cand = pts[inside][:n_check]
    if len(cand) == 0:
        return out
    U = benchmark.sets["U"]
    s = benchmark.system
    bad = 0
    xs, us = [], []
    for x in cand:
        u = res.safe_input(x)
        if u is None or not U.contains(np.asarray(u, float).reshape(-1)):
            bad += 1
            continue
        xs.append(x)
        us.append(np.asarray(u, float).reshape(-1))
    V = disturbance_vertices(benchmark.noise.process, ctx.rng("invariance-vertices"))
    bad_v = bad
    if xs:
        xs, us = np.array(xs), np.array(us)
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
    out["invariance_violation_rate"] = bad / len(cand)
    if V is not None:
        out["invariance_violation_rate_vertices"] = bad_v / len(cand)
    return out


register_task(
    Task(
        "invariant_set",
        "a certified controlled invariant subset of the safe set of a safety specification",
        evaluate_invariant_set,
        (
            "safe_set_fraction",
            "invariance_violation_rate",
            "invariance_violation_rate_vertices",
        ),
    )
)
