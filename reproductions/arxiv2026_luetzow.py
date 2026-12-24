"""Lützow, Kochenderfer and Althoff, "Data-Driven Identification of Uncertainty Sets with
Conformance Guarantees" (arXiv:2611.31127v1, 2026), Sec. VI, recomputed with
``ddma.methods.conformant_identification``.

1. Example 6: the coverage bound for the pendulum.
2. Fig. 3: coverage of new runs by the identified pendulum models, against both bounds of Thm. 4.
3. Fig. 4: the planar quadrotor with and without compensation of the linearisation errors.
4. Table III: ConfID against its ablation with a data split and a residual box.

Differences from the paper: set sizes are areas of the reachable zonotopes of the linearised
model (the paper samples the nonlinear model). In item 4, "covered" means covered by the
linearised model, which implies covered by the compensated nonlinear model (Cor. 1); the paper
searches for a run of the nonlinear model. In item 3, one step of the quadrotor is linear in the
squared commands, so the simulation relation is decided exactly.

Not here: the robot data (item 4 and Table IV of the paper need the KUKA KR300 benchmark), and
the run times of Table IV.

Run: ``python reproductions/arxiv2026_luetzow.py [--full]``. Without ``--full`` fewer draws.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations

import numpy as np
from conformance_systems import MODELS, draw_runs, nominal
from scipy.optimize import least_squares

from ddma.methods.bound_estimators import scenario_violation
from ddma.methods.conformant_identification import (
    RELATIONS,
    calibration_size,
    conditions,
    error_bounds,
    gauges,
    identify,
    linearise,
    random_rotations,
)
from ddma.methods.scenario_growth import binomial_tail


def confid(system, runs, relation, rng):
    """The setting of Sec. VI-A: |M_eval| = 10, n_v = 8 rotations (1 for one output)."""
    model = MODELS[system][0]
    p = model.dims[2]
    cost_runs = nominal(system, 10, runs.u.shape[1], rng)
    return identify(
        model, runs, relation, cost_runs=cost_runs,
        rotations=random_rotations(p, 8, rng) if p > 1 else None,
    )  # fmt: skip


# ----------------------------------------------------------------------- 1. and 2. the pendulum


def example_6() -> None:
    print("1. Example 6 (pendulum, d = 5)")
    print(f"   500 runs: P(coverage < 0.95) <= {binomial_tail(500, 0.05, 5):.2e}  (paper: < 1e-6)")
    n = 500
    while scenario_violation(n, 5, 1e-6) > 0.02:
        n += 1
    print(f"   runs for coverage 0.98 with confidence 1 - 1e-6: {n}  (paper: about 1160)")


def fig3_draw(args):
    n, i, support = args
    rng = np.random.default_rng([3, n, i])
    runs, new = draw_runs("pendulum", n, rng), draw_runs("pendulum", 1000, rng)
    out = []
    for relation in RELATIONS:
        seed = int(rng.integers(2**31))
        got = confid("pendulum", runs, relation, np.random.default_rng(seed))
        out += [got.conforms(new).mean(), support_size(runs, got, seed) if support else np.nan]
    return out


def support_size(runs, got, seed) -> int:
    """How many recorded runs change the result when they are left out."""
    con = conditions(got.model, runs, got.relation, got.Gx, got.Gu)
    tight = np.unique(con.run[gauges(con, got.scales) > 1 - 1e-6])
    count = 0
    for m in tight:
        rest = runs[np.delete(np.arange(len(runs)), m)]
        other = confid("pendulum", rest, got.relation, np.random.default_rng(seed))
        count += np.any(np.abs(other.scales - got.scales) > 1e-9 + 1e-5 * got.scales)
    return count


def fig3(pool, full: bool) -> None:
    sizes, draws = ((50, 100, 150, 200), 200) if full else ((50, 200), 12)
    print(f"2. Fig. 3: pendulum, coverage of 1000 new runs ({draws} draws)")
    print("   n    relation    mean   lowest  bound (25a)  bound (25b), 0.99  draws below  support")
    below = 0
    for n in sizes:
        got = np.array(list(pool.map(fig3_draw, [(n, i, i < 20) for i in range(draws)])))
        for j, relation in enumerate(RELATIONS):
            d = 3 if relation == "simulation" else 5
            cov, low = got[:, 2 * j], 1 - scenario_violation(n, d, 0.01)
            mean = 1 - d / (n + 1)
            below += int((cov < low).sum())
            print(
                f"   {n:<4d} {relation:10s} {cov.mean():.3f}  {cov.min():.3f}   {mean:.3f}"
                f"        {low:.3f}              {(cov < low).sum()}          "
                f"{np.nanmean(got[:, 2 * j + 1]):.1f}"
            )
    print(f"   draws below (25b): {below} of {3 * len(sizes) * draws}  (paper: 5 of 2400)")
    print("   paper: support 2.2 to 2.7 (reachset, trace), 2.8 to 2.9 (simulation)")


# --------------------------------------------------------------------------- 3. the quadrotor


def quadrotor_step_covered(got, x, u, z, bounds=None):
    """Rows (x, u, z = (next state, output)): is there a command, disturbance, noise (and model
    error) within the sets that gives z? Exact: with q = squared commands the step is linear in
    (q1 + q2, q1 - q2)."""
    s, h = got.scales_u, 1e-9
    zero = np.zeros((len(x), 8))
    lo, hi = (zero, zero) if bounds is None else bounds
    a = np.maximum(u[:, :2] - s[:2], 0) ** 2, (u[:, :2] + s[:2]) ** 2  # commands are near 1
    still = np.zeros_like(u)
    r = z - np.hstack([got.model.step(x, still), got.model.output(x, still)])
    slack = np.r_[s[2:8], s[8:10]] + h
    lo_r, hi_r = r - slack - hi, r + slack - lo  # what the commands must produce
    ok = np.all((lo_r[:, [0, 1, 2, 6, 7]] <= 0) & (hi_r[:, [0, 1, 2, 6, 7]] >= 0), axis=1)
    one = np.zeros_like(u)
    one[:, 0] = 1.0
    unit = got.model.step(x, one) - got.model.step(x, still)  # effect of q1 = 1
    sl, sh = a[0].sum(axis=1), a[1].sum(axis=1)
    for j in (3, 4):
        c = unit[:, j]
        ends = np.sort(np.stack([lo_r[:, j], hi_r[:, j]]) / np.where(c == 0, 1e-300, c), axis=0)
        sl, sh = np.maximum(sl, ends[0]), np.minimum(sh, ends[1])
    c = unit[:, 5]
    # d between these lines (offset, slope in s)
    low = [(lo_r[:, 5] / c, 0), (2 * a[0][:, 0], -1), (-2 * a[1][:, 1], 1)]
    up = [(hi_r[:, 5] / c, 0), (2 * a[1][:, 0], -1), (-2 * a[0][:, 1], 1)]
    for l0, l1 in low:
        for u0, u1 in up:
            k = u1 - l1  # need l0 - u0 <= k s
            if k == 0:
                ok &= l0 - u0 <= h
            elif k > 0:
                sl = np.maximum(sl, (l0 - u0) / k)
            else:
                sh = np.minimum(sh, (l0 - u0) / k)
    return ok & (sl <= sh + h)


def simulation_covered(got, runs, compensated):
    M, _, N, p = runs.y.shape
    n = got.model.dims[0]
    x = runs.x[:, 0, :-1].reshape(M * N, n)
    u = runs.u.reshape(M * N, -1)
    z = np.hstack([runs.x[:, 0, 1:].reshape(M * N, n), runs.y.reshape(M * N, p)])
    bounds = None
    if compensated:
        E = error_bounds(got, x, u[:, None])
        bounds = np.hstack([E.x_lo[:, 0], E.y_lo[:, 0]]), np.hstack([E.x_hi[:, 0], E.y_hi[:, 0]])
    return quadrotor_step_covered(got, x, u, z, bounds).reshape(M, N).all(axis=1)


class Found(Exception):
    """Raised inside a search when its goal is reached."""


def trace_covered(got, runs):
    """Without compensation: search for deviations within the sets that reproduce every output of
    the nonlinear model (largest error 1e-6) by nonlinear least squares, as in the paper. The
    search is local, so the answer "no" can be wrong."""
    model, n = got.model, got.model.dims[0]
    use = got.scales > 0
    ok = np.zeros(len(runs), bool)
    for m in range(len(runs)):
        x0, u = runs.x0[[m]], runs.u[[m]]
        steps = u.shape[1]
        scale = np.concatenate([got.scales_x, np.tile(got.scales_u, steps)])
        keep = np.concatenate([use[:n], np.tile(use[n:], steps)])

        @lru_cache(maxsize=1)
        def linearised_at(key, x0=x0, u=u, scale=scale, keep=keep):
            full = np.zeros(len(scale))
            full[keep] = np.frombuffer(key)
            full = full * scale
            return linearise(model, x0 + full[:n], u + full[n:].reshape(u.shape))

        def gap(v, y=runs.y[m, 0], at=linearised_at):
            e = (at(v.tobytes()).reference[0] - y).ravel()
            if np.abs(e).max() <= 1e-6:
                raise Found
            return e

        def slope(v, at=linearised_at, scale=scale, keep=keep):
            G = at(v.tobytes()).generators[0]
            return (G * scale).reshape(-1, len(scale))[:, keep]

        try:
            least_squares(gap, np.zeros(keep.sum()), slope, bounds=(-1 - 1e-6, 1 + 1e-6),
                          ftol=1e-12, gtol=1e-14, xtol=1e-12, max_nfev=60)  # fmt: skip
        except Found:
            ok[m] = True
    return ok


def area(G) -> np.ndarray:
    """Volumes of the zonotopes with generators G (..., p, q), p = 1 or 2."""
    if G.shape[-2] == 1:
        return 2 * np.abs(G).sum(axis=(-2, -1))
    i, j = np.array(list(combinations(range(G.shape[-1]), 2))).T
    return 4 * np.abs(G[..., 0, i] * G[..., 1, j] - G[..., 1, i] * G[..., 0, j]).sum(axis=-1)


def generators(got, runs, compensated=False):
    """Generators of the reachable output sets (M, N, p, q), with the model errors if asked."""
    lin = linearise(got.model, runs.x0, runs.u, got.Gx, got.Gu)
    G = lin.generators * got.scales[lin.factor]
    if not compensated:
        return G
    E = error_bounds(got, runs.x0, runs.u)
    M, N, p = lin.reference.shape
    n = got.model.dims[0]
    S, more = np.zeros((M, n, 0)), []
    for k in range(N):
        A, _, C, _ = got.model.jacobians(lin.states[:, k], runs.u[:, k])
        half = (E.y_hi[:, k] - E.y_lo[:, k]) / 2
        out = np.zeros((M, p, N * n + p))
        out[:, :, : S.shape[2]] = C @ S
        out[:, range(p), range(N * n, N * n + p)] = half
        more.append(out)
        new = np.zeros((M, n, n))
        new[:, range(n), range(n)] = (E.x_hi[:, k] - E.x_lo[:, k]) / 2
        S = np.concatenate([A @ S, new], axis=2)
    return np.concatenate([G, np.stack(more, 1)], axis=3)


def size_ratio(G, H) -> float:
    """sigma: mean over the runs of (sum of volumes of G / sum of volumes of H)^(1 / n_y)."""
    return float(np.mean((area(G).sum(axis=1) / area(H).sum(axis=1)) ** (1 / G.shape[2])))


def fig4_draw(args):
    s, i, with_trace = args
    rng = np.random.default_rng([4, int(100 * s), i])
    runs = draw_runs("quadrotor", 100, rng, scale=s)
    new = draw_runs("quadrotor", 100, rng, scale=s)
    got = confid("quadrotor", runs, "simulation", rng)
    out = [simulation_covered(got, r, c).mean() for c in (True, False) for r in (runs, new)]
    out.append(size_ratio(generators(got, new, True), generators(got, new)))
    if with_trace:
        t = confid("quadrotor", runs, "trace", rng)
        out += [t.conforms(runs).mean(), t.conforms(new).mean()]
        out += [trace_covered(t, r).mean() for r in (runs, new)]
    return out


def fig4(pool, full: bool) -> None:
    scales, draws = ((0.25, 0.5, 1.0, 2.0, 4.0), 20) if full else ((0.25, 4.0), 4)
    print(f"3. Fig. 4: planar quadrotor, 100 runs, {draws} draws, uncertainty scaled by s")
    print("   simulation relation:  compensated       not compensated   size")
    print("   s      recorded  new   recorded  new     ratio")
    jobs = [(s, i, full or (i == 0 and s < 1)) for s in scales for i in range(draws)]
    rows = list(pool.map(fig4_draw, jobs))
    for s in scales:
        a = np.mean([r[:5] for r, j in zip(rows, jobs) if j[0] == s], axis=0)
        print(f"   {s:<5g}  {a[0]:.2f}      {a[1]:.2f}  {a[2]:.2f}      {a[3]:.2f}    {a[4]:.2f}")
    print("   paper: 1.00, 0.96 at every s; new runs 0.90 (s = 0.25) to 0.70 (s = 4); 1.07 to 1.30")
    a = np.mean([r[5:] for r in rows if len(r) > 5], axis=0)
    print(f"   trace relation: compensated {a[0]:.2f} recorded, {a[1]:.2f} new; "
          f"not compensated {a[2]:.2f}, {a[3]:.2f}")  # fmt: skip
    print("   paper: 1.00, 0.95; 0.95, 0.93")


# ------------------------------------------------------------------------------- 4. Table III


def split_calibrated(system, runs, relation, rng):
    """The ablation: scales from the first runs, one factor from the others."""
    model = MODELS[system][0]
    n, m, _ = model.dims
    d = m if relation == "simulation" else n + m
    cut = len(runs) - calibration_size(len(runs), d)
    got = confid(system, runs[:cut], relation, rng)
    con = conditions(model, runs[cut:], relation, got.Gx, got.Gu)
    return got.scaled(gauges(con, got.scales).max())


def residual_box(system, runs, relation, new):
    """The baseline: (coverage per relation, generators) of the nominal model with a box of
    prediction errors, scaled around its centre with the runs kept aside."""
    model = MODELS[system][0]
    n, m, p = model.dims
    cut = len(runs) - calibration_size(len(runs), m if relation == "simulation" else n + m)

    def outputs(r):  # errors of the nominal run, (M, N, p)
        return r.y[:, 0] - linearise(model, r.x0, r.u).reference

    def steps(r):  # errors of single steps from the measured states, (M, N, n + p)
        x, u = r.x[:, 0, :-1].reshape(-1, n), r.u.reshape(-1, m)
        z = np.hstack([r.x[:, 0, 1:].reshape(-1, n), r.y.reshape(-1, p)])
        return (z - np.hstack([model.step(x, u), model.output(x, u)])).reshape(len(r), -1, n + p)

    errors = steps if relation == "simulation" else outputs
    e, rest = errors(runs[:cut]), errors(runs[cut:])
    lo, hi = e.min(axis=(0, 1)), e.max(axis=(0, 1))
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    half = half * (np.abs(rest - mid) / half).max()
    inside = (np.abs(errors(new) - mid) <= half).all(axis=(1, 2)).mean()
    M, N = new.u.shape[:2]
    if relation != "simulation":
        return [inside, inside, 0.0], np.broadcast_to(np.diag(half), (M, N, p, p))
    # the box of one-step errors as an uncertain input of the linearised nominal model
    lin = linearise(model, new.x0, new.u)
    S, G = np.zeros((M, n, 0)), []
    for k in range(N):
        A, _, C, _ = model.jacobians(lin.states[:, k], new.u[:, k])
        out = np.zeros((M, p, N * n + p))
        out[:, :, : S.shape[2]] = C @ S
        out[:, :, N * n :] = np.diag(half[n:])
        G.append(out)
        S = np.concatenate([A @ S, np.broadcast_to(np.diag(half[:n]), (M, n, n))], axis=2)
    return [np.nan, np.nan, inside], np.stack(G, 1)


def table3_draw(args):
    system, i = args
    rng = np.random.default_rng([5, len(system), i])
    runs, new = draw_runs(system, 200, rng), draw_runs(system, 100, rng)
    rows, reference = [], None
    for method in (confid, split_calibrated):
        for relation in RELATIONS:
            got = method(system, runs, relation, rng)
            G = generators(got, new)
            reference = G if reference is None else reference
            rows.append(
                [*(got.conforms(new, r).mean() for r in RELATIONS), size_ratio(G, reference)]
            )
    for relation in ("trace", "simulation"):
        cover, G = residual_box(system, runs, relation, new)
        rows.append([*cover, size_ratio(G, reference)])
    return rows


PAPER = {
    "pendulum": (
        "0.99 0.00 0.00 1.00", "0.99 0.98 0.05 1.00", "1.00 1.00 0.99 1.30",
        "0.97 0.00 0.00 1.00", "0.98 0.98 0.05 1.00", "1.00 1.00 0.99 1.31",
        "0.98 0.98 0.00 1.61", "1.00 1.00 0.99 1.31",
    ),
    "quadrotor": (
        "0.97 0.00 0.00 1.00", "0.98 0.97 0.00 1.01", "1.00 1.00 0.98 1.67",
        "0.93 0.00 0.00 1.00", "0.94 0.93 0.00 1.01", "1.00 1.00 0.98 1.68",
        "0.91 0.91 0.00 1.30", "1.00 1.00 0.97 1.75",
    ),
}  # fmt: skip


def table3(pool, full: bool) -> None:
    draws = 50 if full else 4
    print(f"4. Table III: 200 runs, 100 new runs, {draws} draws")
    names = [f"{m:12s} {r}" for m in ("ConfID", "data split") for r in RELATIONS]
    names += [f"{'residual box':12s} {r}" for r in ("trace", "simulation")]
    for system in ("pendulum", "quadrotor"):
        got = np.array(list(pool.map(table3_draw, [(system, i) for i in range(draws)])))
        mean, low = got.mean(axis=0), got.min(axis=0)
        print(f"   {system}: coverage reachset, trace, simulation; size | paper | lowest coverage")
        for j, name in enumerate(names):
            target = RELATIONS.index(name.split()[-1])
            values = " ".join("  - " if np.isnan(v) else f"{v:.2f}" for v in mean[j])
            print(f"   {name:24s} " + values
                  + f" | {PAPER[system][j]} | {low[j, target]:.2f}")  # fmt: skip


def main(full: bool = False) -> None:
    example_6()
    # one thread per process
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), context) as pool:
        fig3(pool, full)
        fig4(pool, full)
        table3(pool, full)


if __name__ == "__main__":
    main("--full" in sys.argv[1:])
