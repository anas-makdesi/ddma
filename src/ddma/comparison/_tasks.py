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
):
    register_metric(_m)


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
    y = benchmark.system(np.zeros((n, 0)), Z, w)
    tol = 1e-9 * (1.0 + np.abs(y))
    inside = np.all((lo <= y + tol) & (y - tol <= hi), axis=1)
    out = {
        "query_time_s": query,
        "bounded_fraction": float(bounded.mean()),
        "soundness_rate": float(inside.mean()),
    }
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
        ("query_time_s", "bounded_fraction", "mu", "soundness_rate"),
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
    missing inputs). Counting successors outside the safe set can catch a set that is not
    contained in the safe set (successors that land in the set but outside the safe set);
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
    if xs:
        xs, us = np.array(xs), np.array(us)
        w = benchmark.noise.sample(rng, len(xs))
        nxt = s(xs, us, w)
        ok = np.asarray(res.contains(nxt), bool) & np.asarray(S.contains(nxt), bool)
        bad += int(np.sum(~ok))
    out["invariance_violation_rate"] = bad / len(cand)
    return out


register_task(
    Task(
        "invariant_set",
        "a certified controlled invariant subset of the safe set of a safety specification",
        evaluate_invariant_set,
        ("safe_set_fraction", "invariance_violation_rate"),
    )
)
