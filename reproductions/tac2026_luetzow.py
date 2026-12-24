"""Lützow and Althoff, "Reachset-Conformant System Identification", IEEE Trans. Autom. Control
71(5), 3014-3029, 2026 (read as arXiv:2407.11692v3), Sec. VII-B, Table II, recomputed with
``ddma.methods.conformant_identification``.

Four systems (pedestrian in state-space and in ARX form, Lorenz, NARX1), random test suites of
20 test cases with 10 executions each. Per suite, the cost of a model relative to the cost of the
true model with the true sets:

- White: the true nominal model, scales and centres identified (Alg. 1);
- WhiteAdd: the same with measurement errors only;
- GraySeq: unknown parameters and centres first (largest errors, eq. (24)), then the scales;
- GraySeq2: the same with squared errors (eq. (25)).

Then the ARX form of the pedestrian: the printed parameters p2 = -2, p4 = -1 are swapped.

Not here: BlackCGP and BlackGP (genetic programming), GraySim (it calls the linear program inside
a nonlinear search), the vehicle data, and the run times of Tables I and II.

The paper does not print the time step of the Lorenz system (0.01 is used here) and the nominal
inputs (standard normal here). It does not say how the deviations are drawn (here uniformly, with
probability 0.3 at a corner of the set).

Run: ``python reproductions/tac2026_luetzow.py [--full]`` (6 suites per system, with ``--full`` the
paper's 100).
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ddma.methods.conformant_identification import (
    InputOutputModel,
    LinearModel,
    Runs,
    SmoothModel,
    fit_parameters,
    identify,
    linearise,
    width_cost,
)

I2, O2 = np.eye(2), np.zeros((2, 2))
H_LORENZ = 0.01


def pedestrian(p):
    """State-space model of the pedestrian; p = (p1, p2, p3, p4)."""
    A = np.block([[p[0] * I2, p[1] * I2], [O2, p[0] * I2]])
    B = np.block([[p[2] * I2, O2], [p[3] * I2, O2]])
    return LinearModel(A, B, np.hstack([I2, O2]), np.hstack([O2, I2]))


def pedestrian_arx(p):
    """ARX form with the paper's structure; p = (p1, p2, p3, p4)."""
    B = [np.hstack([O2, I2]), np.hstack([p[2] * I2, p[3] * I2]), np.hstack([p[2] * I2, I2])]
    return InputOutputModel.arx([p[0] * I2, p[1] * I2], [B[0], B[1], B[2]])


def lorenz(p):
    """Forward Euler model of the Lorenz system; the inputs are added to the parameters."""
    h = H_LORENZ

    def f(x, u):
        a, b, c = (p[i] + u[:, i] for i in range(3))
        x1, x2, x3 = x.T
        return x + h * np.stack([a * (x2 - x1), b * x1 - x2 - x1 * x3, x1 * x2 - c * x3], 1)

    def derivatives(x, u):
        a, b, c = (p[i] + u[:, i] for i in range(3))
        x1, x2, x3 = x.T
        o, one = np.zeros(len(x)), np.ones(len(x))
        A = np.array([[-a, a, o], [b - x3, -one, -x1], [x2, x1, -c]])
        B = np.array([[x2 - x1, o, o], [o, x1, o], [o, o, -x3]])
        C = np.tile(np.eye(2, 3), (len(x), 1, 1))
        D = np.zeros((len(x), 2, 3))
        return np.eye(3) + h * np.moveaxis(A, 2, 0), h * np.moveaxis(B, 2, 0), C, D

    return SmoothModel(f, lambda x, u: x[:, :2], derivatives, 3, 3, 2)


def narx1(p):
    """NARX1: y1 = a1 / (1 + a2^2) + p1 u1(k-1), y2 = a1 a2 / (1 + a2^2) + p2 u2(k-2)."""

    def h(Y, U):
        a, b = Y[:, 0, 0], Y[:, 0, 1]
        return np.stack(
            [a / (1 + b * b) + p[0] * U[:, 1, 0], a * b / (1 + b * b) + p[1] * U[:, 2, 1]], 1
        )

    def derivatives(Y, U):
        a, b = Y[:, 0, 0], Y[:, 0, 1]
        q = 1 + b * b
        dY = np.zeros((len(Y), 2, 2, 2))
        dY[:, 0, 0, 0], dY[:, 0, 0, 1] = 1 / q, -2 * a * b / q**2
        dY[:, 0, 1, 0], dY[:, 0, 1, 1] = b / q, a * (1 - b * b) / q**2
        dU = np.zeros((len(Y), 3, 2, 2))
        dU[:, 1, 0, 0], dU[:, 2, 1, 1] = p[0], p[1]
        return dY, dU

    return InputOutputModel(h, derivatives, 2, 2, 2)


#: name: (family, true parameters, additive measurement-error templates)
SYSTEMS = {
    "pedestrian": (pedestrian, [1.0, 0.01, 5e-5, 0.01]),
    "pedestrian ARX": (pedestrian_arx, [2.0, -1.0, 5e-5, -2.0]),
    "Lorenz": (lorenz, [10.0, 28.0, 8 / 3]),
    "NARX1": (narx1, [0.8, 1.2]),
}


def prediction_errors(model, runs, centre):
    """Measured minus nominal outputs, (M, S, K, 2)."""
    M, S, N, p = runs.y.shape
    if isinstance(model, InputOutputModel):
        y = runs.y.reshape(M * S, N, p)
        u = np.repeat(runs.u, S, 0)
        lin = linearise(model, None, u, None, None, y[:, : model.order], centre[1])
        return (y[:, lin.first :] - lin.reference).reshape(M, S, -1, p)
    lin = linearise(model, runs.x0 + centre[0], runs.u, None, None, None, centre[1])
    return runs.y - lin.reference[:, None]


def additive_cost(model, runs, centre):
    """WhiteAdd: the reachable set is the same box around every nominal output, so the smallest
    one is the box of the prediction errors. Its centre moves for linear models only (Alg. 1)."""
    e = prediction_errors(model, runs, centre)
    half = np.abs(e).max(axis=(0, 1, 2))
    if model.linear:
        half = (e.max(axis=(0, 1, 2)) - e.min(axis=(0, 1, 2))) / 2
    return float(half.sum()) * len(runs) * e.shape[2]


def draw(rng, *shape):
    """Uniform in [-1, 1], but with probability 0.3 a corner of the box (last axis)."""
    v = rng.uniform(-1, 1, shape)
    return np.where(rng.random((*shape[:-1], 1)) < 0.3, np.sign(v), v)


def suite(name, rng, nm=20, ns=10):
    """One conformance test suite and the true sets."""
    family, p = SYSTEMS[name]
    model = family(np.array(p))
    n, m, _ = model.dims
    o = model.order if isinstance(model, InputOutputModel) else 0
    N = o + 6
    cx, cu = rng.uniform(-1, 1, n), rng.uniform(-1, 1, m)
    sx, su = np.abs(rng.uniform(-0.25, 0.25, n)), np.abs(rng.uniform(-0.25, 0.25, m))
    u = rng.standard_normal((nm, N, m))
    uu = np.repeat(u, ns, 0) + cu + draw(rng, nm * ns, N, m) * su
    if o:
        Y = np.zeros((nm * ns, N, 2))
        Y[:, :o] = np.repeat(rng.standard_normal((nm, o, 2)), ns, 0)
        for k in range(o, N):
            Y[:, k] = model.h(Y[:, k - 1 :: -1][:, :o], uu[:, k::-1][:, : o + 1])
        return Runs(u, Y.reshape(nm, ns, N, 2)), (cx, cu, sx, su)
    x0 = rng.standard_normal((nm, n))
    x = np.repeat(x0, ns, 0) + cx + draw(rng, nm * ns, n) * sx
    Y = np.zeros((nm * ns, N, 2))
    for k in range(N):
        Y[:, k] = model.output(x, uu[:, k])
        x = model.step(x, uu[:, k])
    return Runs(u, Y.reshape(nm, ns, N, 2), x0), (cx, cu, sx, su)


def moved(runs, centre):
    """The runs with the nominal first states and inputs moved by known centres."""
    x0 = None if runs.x0 is None else runs.x0 + centre[0]
    return Runs(runs.u + centre[1], runs.y, x0)


def true_cost(model, runs, truth):
    """Cost of the true sets with the true model."""
    cx, cu, sx, su = truth
    r = moved(runs, (cx, cu))
    first = runs.y[:, 0, : model.order] if runs.x0 is None else None
    lin = linearise(model, r.x0, r.u, None, None, first)
    return float(width_cost(lin) @ np.concatenate([sx, su]))


def gray(name, runs, truth, rng, loss):
    """(cost, root mean squared parameter error) of GraySeq ("max") or GraySeq2 ("squares")."""
    family, p = SYSTEMS[name]
    k, linear = len(p), family(np.array(p)).linear
    n, m, _ = family(np.array(p)).dims
    if name == "Lorenz":  # nonlinear with known centres
        known = moved(runs, truth[:2])
        q = fit_parameters(family, rng.normal(0, 0.01, k), known, loss)
        return identify(family(q), known).cost, np.sqrt(np.mean((q - p) ** 2))
    q = fit_parameters(
        lambda q: family(q[:k]), rng.normal(0, 0.01, k + n + m), runs, loss, lambda q: q[k:]
    )
    model, c = family(q[:k]), (q[k : k + n], q[k + n :])
    cost = (
        identify(model, runs, centre=True).cost if linear else identify(model, moved(runs, c)).cost
    )
    return cost, np.sqrt(np.mean((q[:k] - p) ** 2))


def one(name, i, gray_box=True):
    """Relative costs (White, WhiteAdd, GraySeq, GraySeq2) and parameter errors on suite i."""
    rng = np.random.default_rng([2026, i])
    runs, truth = suite(name, rng)
    family, p = SYSTEMS[name]
    model = family(np.array(p))
    ref = true_cost(model, runs, truth)
    if model.linear:
        zero = tuple(np.zeros(d) for d in model.dims[:2])
        out = [identify(model, runs, centre=True).cost, additive_cost(model, runs, zero)]
    else:
        out = [identify(model, moved(runs, truth[:2])).cost, additive_cost(model, runs, truth[:2])]
    g = [gray(name, runs, truth, rng, loss) for loss in ("max", "squares")] if gray_box else []
    return np.array([*out, *(c for c, _ in g)]) / ref, [e for _, e in g]


def arx_form() -> None:
    """The ARX form of the pedestrian with the printed parameters and with p2, p4 swapped."""
    print("ARX form of the pedestrian: does it reproduce the state-space model?")
    ss, rng = pedestrian(np.array(SYSTEMS["pedestrian"][1])), np.random.default_rng(0)
    u, x = rng.standard_normal((1, 13, 4)), rng.standard_normal((1, 4))
    y = np.zeros((1, 13, 2))
    for k in range(13):
        y[:, k] = ss.output(x, u[:, k])
        x = ss.step(x, u[:, k])
    for label, p2, p4 in (
        ("printed p2 = -2, p4 = -1", -2.0, -1.0),
        ("swapped p2 = -1, p4 = -2", -1.0, -2.0),
    ):
        model = pedestrian_arx([2.0, p2, 5e-5, p4])
        lin = linearise(model, None, u, None, None, y[:, :2])
        unit = np.abs(lin.generators[0, [0, 1, 5, 9], 0]).sum(axis=1)
        print(
            f"  {label}: largest error {np.abs(y[:, 2:] - lin.reference).max():.1e}, "
            f"poles {np.abs(np.roots([1, -2.0, -p2])).round(3)}, half width of the reachable set "
            f"at k = 2, 3, 7, 11 for unit inputs {unit.round(1)}"
        )


def main(suites: int = 6) -> None:
    arx_form()
    print(f"Table II, cost relative to the true model with the true sets ({suites} suites)")
    print("paper, mean over the systems: White 1.00, WhiteAdd 1.88, GraySeq 1.02, GraySeq2 1.16")
    columns = "White WhiteAdd GraySeq GraySeq2"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), context) as pool:
        for name in SYSTEMS:
            got = list(pool.map(one, [name] * suites, range(suites)))
            cost, err = np.array([g[0] for g in got]), np.array([g[1] for g in got])
            print(f"{name}: {columns}")
            # Not part of the output that check_numbers.py compares (shown on the side): the mean
            # and the largest cost of the ARX form, set by the few suites whose local search ends
            # in a wrong minimum, and the parameter error, because the cost is nearly flat in some
            # parameters. Both change with the processor (mean of GraySeq2: 7.8 or 8.1).
            aside = sys.stderr if name == "pedestrian ARX" else sys.stdout
            for label, v, file in (
                ("median", np.median(cost, axis=0), sys.stdout),
                ("mean", cost.mean(axis=0), aside),
                ("largest", cost.max(axis=0), aside),
            ):
                print(f"  {label:8s}" + " ".join(f"{x:7.2f}" for x in v), file=file)
            print(
                "  parameter error (median of the root mean squares) of GraySeq, GraySeq2: "
                + ", ".join(f"{x:.3f}" for x in np.median(err, axis=0)),
                file=sys.stderr,
            )


if __name__ == "__main__":
    main(100 if "--full" in sys.argv[1:] else 6)
