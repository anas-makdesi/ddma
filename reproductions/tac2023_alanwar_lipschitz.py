"""Reproduce the stirred-tank example of Alanwar, Koch, Allgöwer and Johansson (IEEE TAC 68(5),
2023), Sec. VI-C: data-driven reachable sets of a nonlinear system with Algorithm 6, Fig. 3(c);
and show that the margin printed in Algorithm 6 is too small (theory register R-0099).

Sources: `alanwar2023datadriven`, Secs. V-B and VI-C, Fig. 3(c). The reactor is the CSTR of
Bravo, Alamo and Camacho, "Robust MPC of constrained discrete-time nonlinear systems based on
approximated reachable sets", Automatica 42(10), 2006 (`bravo2006robust`), Sec. 6 (reference [39]), with
its feedback u = [-3 -6.9] x. Its time discretisation is printed in neither paper; it is the
one of the model `cstrDiscr` of the CORA toolbox, which the authors' code calls
(github.com/aalanwar/Data-Driven-Reachability-Analysis, examples-basic/a_nonlinearDT.m).

Set-up as printed: X0 = <[-1.9 -20], diag(0.005, 0.3)>, U_k = <[0.01 0.01], diag(0.1, 0.2)>,
Z_w = <0, 5e-6 [1 1]> (one generator). Not printed: the sampling time 0.015 and the data (30
trajectories of 20 steps, inputs at the corners of U; code), and the number delta behind the
figure. The random draws are ddma's (the authors' run is not saved).

The exact reference: on D = [-1.95, -1.6] x [-20.5, -12] every partial derivative of f is >= 0
(closed form below), and the noise moves both states together, so the interval hull of the exact
reachable set comes from the lowest and the highest corner [elementary].

Head-to-head with the bounded-derivative method (`makdesi2024datadriven`, growth form): the same
transitions and the same true derivative ranges on D as the "jacobian" margin of Alg. 6.

Run: python reproductions/tac2023_alanwar_lipschitz.py          (about 20 s)
     add --plot to draw Fig. 3(c) into reproductions/results/tac2023_alanwar_lipschitz.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ddma import BoundedDerivativeModel, RectangularPartition
from ddma.core import Zonotope
from ddma.methods.matrix_zonotope_lipschitz import (
    covering_radius,
    lipschitz_reachable_sets,
    nearest_neighbour_radius,
)
from ddma.methods.matrix_zonotope_nonlinear import (
    MonomialBasis,
    consistent_coefficients,
    polynomial_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import consistent_models, reachable_sets

# the reactor (Bravo et al. 2006, Sec. 6; offsets: the operating point)
RHO, CP, DH, E_R, K0, UA = 1000.0, 0.239, -5e4, 8750.0, 7.2e10, 5e4
Q, TF, V, CAF, CA0, T0, TC0 = 100.0, 350.0, 100.0, 1.0, 0.5, 350.0, 300.0
GAIN = np.array([-3.0, -6.9])
DT = 0.015
D1 = 1 + Q * DT / (2 * V)
D2 = 1 + Q * DT / (2 * V) + DT * UA / (2 * V * RHO * CP)

X0 = Zonotope(np.array([-1.9, -20.0]), np.diag([0.005, 0.3]))
U = Zonotope(np.array([0.01, 0.01]), np.diag([0.1, 0.2]))
W_SIZE = 5e-6
W = Zonotope(np.zeros(2), W_SIZE * np.ones((2, 1)))
STEPS = 3
SEED = 2023
DRAWS = 10
ORDER = 100
D_LO, D_HI = np.array([-1.95, -20.5]), np.array([-1.6, -12.0])

#: read off Fig. 3(c) (vector figure at 400 dpi, about 0.001 and 0.02): hull of the sets of
#: Alg. 6 at steps 1-3 (step 3 is cut on the right by the axes)
FIG_ALG6 = np.array(
    [[-1.874, -1.845, -17.38, -16.92], [-1.842, -1.795, -15.46, -15.08],
     [-1.810, np.nan, -14.19, -13.84]]
)  # fmt: skip
#: the covering radius that gives the margin of the figure's first set in x1 (fitted)
FIG_DELTA = 0.016


def f(x, u):
    """One step of the reactor in closed loop, rows (k, 2) and (k, 2)."""
    a, b = x[:, 0] + CA0, x[:, 1] + T0
    e = K0 * DT * np.exp(-E_R / b)
    y1 = ((1 - Q * DT / (2 * V) - e) * a + Q / V * CAF * DT) / D1 + u[:, 0] * DT
    heat = DT * (TF * Q / V + UA * (x @ GAIN + TC0) / (V * RHO * CP))
    y2 = (b * (2 - D2) + heat - a * DH / (RHO * CP) * e) / D2 + u[:, 1] * DT
    return np.stack([y1 - CA0, y2 - T0], axis=1)


def derivative_ranges(lo=D_LO, hi=D_HI):
    """The exact ranges ``(J_lo, J_hi)`` of the partial derivatives over [lo, hi] x U, order
    (x1, x2, u1, u2). With a = x1 + 0.5 < 0 and b = x2 + 350, the terms e = k exp(-E/b) and
    e' = e E / b^2 increase with b (E > 2 b), and the derivatives are affine in e, or in a e', so
    the extremes are at the corners [elementary]."""
    if hi[0] + CA0 >= 0:
        raise ValueError("the corner argument needs x1 < -0.5")
    out = []
    for x1 in (lo[0], hi[0]):
        for x2 in (lo[1], hi[1]):
            a, b = x1 + CA0, x2 + T0
            e = K0 * DT * np.exp(-E_R / b)
            de = e * E_R / b**2
            g = DT * UA / (V * RHO * CP)
            h = DH / (RHO * CP)
            out.append(
                [[(1 - Q * DT / (2 * V) - e) / D1, -de * a / D1, DT, 0.0],
                 [(g * GAIN[0] - h * e) / D2, (2 - D2 + g * GAIN[1] - h * a * de) / D2, 0.0, DT]]
            )  # fmt: skip
    return np.min(out, axis=0), np.max(out, axis=0)


def collect(rng, trajectories=30, length=20):
    """The transitions (X, U, X+) of the authors' code: inputs at the corners of U."""
    Xs, Us, Xn = [], [], []
    x = X0.sample(rng, trajectories)
    for _ in range(length):
        u = U.center + rng.choice([-1.0, 1.0], (trajectories, 2)) * np.diag(U.generators)
        y = f(x, u) + rng.uniform(-1, 1, (trajectories, 1)) * W_SIZE
        Xs.append(x)
        Us.append(u)
        Xn.append(y)
        x = y
    return np.concatenate(Xs), np.concatenate(Us), np.concatenate(Xn)


def exact_hulls(steps=STEPS):
    """Interval hull of the exact reachable set at steps 0..steps (monotone on D)."""
    bx, bu = X0.box_hull(), U.box_hull()
    lo, hi = [np.asarray(bx.lo)], [np.asarray(bx.hi)]
    for _ in range(steps):
        lo.append(f(lo[-1][None], np.asarray(bu.lo)[None])[0] - W_SIZE)
        hi.append(f(hi[-1][None], np.asarray(bu.hi)[None])[0] + W_SIZE)
    return np.array(lo), np.array(hi)


def bounded_derivative_hulls(X, Uu, Xn, J, steps=STEPS, cells=20):
    """Interval hulls from the bounded-derivative model (growth form), one box per step."""
    bu, b0 = U.box_hull(), X0.box_hull()
    use = np.all((X >= D_LO) & (X <= D_HI), axis=1)
    J_lo, J_hi = J
    lo, hi = [np.asarray(b0.lo)], [np.asarray(b0.hi)]
    shape = [cells, cells, 1, 1]
    idx = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1).reshape(-1, 4)
    for _ in range(steps):
        if np.any(lo[-1] < D_LO) or np.any(hi[-1] > D_HI):
            raise RuntimeError("a set leaves D: the derivative bounds do not cover it")
        part = RectangularPartition.uniform(np.r_[lo[-1], bu.lo], np.r_[hi[-1], bu.hi], shape)
        model = BoundedDerivativeModel.from_data(
            X[use], Uu[use], Xn[use], part, J_lo[:, :2], J_hi[:, :2], J_lo[:, 2:], J_hi[:, 2:],
            -W_SIZE, W_SIZE, method="growth",
        )  # fmt: skip
        slo, shi = model.f_bounds_at(idx)
        lo.append(slo.min(axis=0))
        hi.append(shi.max(axis=0))
    return np.array(lo), np.array(hi)


def text(lo, hi):
    """One interval hull as text."""
    return f"[{lo[0]:.3f}, {hi[0]:.3f}] x [{lo[1]:.2f}, {hi[1]:.2f}]"


# ------------------------------------------------------------------- counterexamples (R-0099)


def fold(x):
    """The identity up to x = 1, then turning back with slope -1 (twice differentiable, slopes in
    [-1, 1]): slope 1 - 2 s(t) with the smooth step s(t) = 3 t^2 - 2 t^3, t = 10 (x - 1)."""
    x = np.asarray(x, float)
    t = np.clip((x - 1) / 0.1, 0, 1)
    return x - 2 * (0.1 * (t**3 - t**4 / 2) + np.maximum(x - 1.1, 0))


def counterexamples():
    """Theorem 5 on two scalar systems without input or noise, both with L = 1, data at -1, 0, 1
    and one step: ``(name, printed, with L delta, corrected, exact)`` intervals."""
    X = np.array([[-1.0], [0.0], [1.0]])
    out = []
    for name, g, start in (
        ("f(x) = sin(pi x) / pi from [-1, 1]", lambda x: np.sin(np.pi * x) / np.pi, (-1.0, 1.0)),
        ("f folds back after x = 1, from the point 1.5", fold, (1.5, 1.5)),
    ):
        S = Zonotope(np.array([np.mean(start)]), np.array([[(start[1] - start[0]) / 2]]))
        delta = 0.5  # [-1, 1]: midpoints; 1.5: distance to the data point 1
        sets = []
        for kw in (
            {"margin": "printed", "delta": delta},
            {"margin": "printed", "delta": 2 * delta},
            {"margin": "lipschitz"},
        ):
            r = lipschitz_reachable_sets(
                X, S, np.zeros(0), None, 1, lipschitz=1.0, inputs=np.zeros((3, 0)),
                successors=g(X), **kw,
            )  # fmt: skip
            lo, hi = r.interval_hulls()
            sets.append((lo[1, 0], hi[1, 0]))
        y = g(np.linspace(*start, 100_001))
        out.append((name, *sets, (y.min(), y.max())))
    return out


# ------------------------------------------------------------------------------------- main


def alg6(X, Uu, Xn, **kw):
    """Alg. 6 with one margin; ``None`` when a set leaves D."""
    kw.setdefault("domain", (np.r_[D_LO, U.box_hull().lo], np.r_[D_HI, U.box_hull().hi]))
    try:
        return lipschitz_reachable_sets(
            X, X0, U, W, STEPS, inputs=Uu, successors=Xn, order=ORDER, **kw
        )
    except ValueError as err:
        if "leaves the domain" not in str(err):
            raise
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="draw Fig. 3(c)")
    args = ap.parse_args()

    print("Alanwar et al. 2023 (TAC), Sec. V-B, Algorithm 6: the printed margin L delta / 2")
    for name, half, full, fixed, exact in counterexamples():
        print(f"  {name}: exact next set [{exact[0]:.3f}, {exact[1]:.3f}]")
        for label, s in (("printed, L delta / 2", half), ("L delta", full), ("corrected", fixed)):
            ok = s[0] <= exact[0] + 1e-12 and s[1] >= exact[1] - 1e-12
            print(f"    {label}: [{s[0]:.3f}, {s[1]:.3f}], {'contains' if ok else 'MISSES'} it")

    print("Sec. VI-C, stirred-tank reactor, 30 trajectories x 20 steps (T = 600)")
    J = derivative_ranges()
    L = np.linalg.norm(np.maximum(np.abs(J[0]), np.abs(J[1])), axis=1)
    print("  derivative ranges on D x U:")
    for i in range(2):
        print("    " + "  ".join(f"[{a:.4f}, {b:.4f}]" for a, b in zip(J[0][i], J[1][i])))
    print(f"  Lipschitz constants (2-norm): {L[0]:.3f}, {L[1]:.3f}")
    X, Uu, Xn = collect(np.random.default_rng(SEED))
    Z = np.hstack([X, Uu])
    b0, bu = X0.box_hull(), U.box_hull()
    delta = covering_radius(Z, np.r_[b0.lo, bu.lo], np.r_[b0.hi, bu.hi])
    print(
        f"  covering radius of the data on X0 x U: at most {delta:.3f}; estimate of Remark 9 "
        f"{nearest_neighbour_radius(Z):.3f}; behind Fig. 3(c) (fitted) {FIG_DELTA}"
    )

    elo, ehi = exact_hulls()
    # inputs at two values per axis cannot tell u_i^2 from 1 and u_i: those monomials are left out
    full = MonomialBasis.up_to_degree(2, 2, 2).exponents
    basis = MonomialBasis(full[np.all(full[:, 2:] < 2, axis=1)], 2)
    M1 = consistent_models(X, W, Uu, Xn)
    M5 = consistent_coefficients(X, W, basis, Uu, Xn)
    runs = {
        "Alg. 1 (linear)": reachable_sets(M1, X0, U, W, STEPS, order=ORDER),
        "Alg. 5 (degree 2, no u_i^2)": polynomial_reachable_sets(
            M5, basis, X0, U, W, STEPS, order=ORDER
        ),
        "Alg. 6, printed margin, fitted delta": alg6(
            X, Uu, Xn, margin="printed", lipschitz=L, delta=FIG_DELTA, domain=None
        ),
        "Alg. 6, corrected, Lipschitz constants": alg6(X, Uu, Xn, lipschitz=L),
        "Alg. 6, corrected, derivative bounds": alg6(X, Uu, Xn, jacobian=J),
        "Alg. 6, corrected, derivative bounds, near data": alg6(X, Uu, Xn, jacobian=J, near=0.5),
    }
    hulls = {k: r.interval_hulls() for k, r in runs.items() if r is not None}
    hulls["bounded derivatives"] = bounded_derivative_hulls(X, Uu, Xn, J)
    for k in range(1, STEPS + 1):
        print(f"  step {k}: exact hull {text(elo[k], ehi[k])}")
        for name, (lo, hi) in hulls.items():
            loose = (hi[k] - lo[k]) / (ehi[k] - elo[k])
            inside = np.all(lo[k] <= elo[k] + 1e-9) and np.all(hi[k] >= ehi[k] - 1e-9)
            print(
                f"    {name}: {text(lo[k], hi[k])}, width over exact {loose[0]:.2f}, "
                f"{loose[1]:.2f}, {'contains' if inside else 'MISSES'} the exact hull"
            )
        a = FIG_ALG6[k - 1]
        print(f"    (Fig. 3(c), Alg. 6: [{a[0]}, {a[1]}] x [{a[2]}, {a[3]}])")
    for name, r in runs.items():
        if r is None:
            print(f"  {name}: stops, a set leaves D before step {STEPS}")

    ratio = {"near data": [], "bounded derivatives": []}
    for seed in range(DRAWS):
        data = collect(np.random.default_rng([SEED, seed]))
        lo, hi = alg6(*data, jacobian=J, near=0.5).interval_hulls()
        ratio["near data"].append(((hi - lo) / (ehi - elo))[-1])
        lo, hi = bounded_derivative_hulls(*data, J)
        ratio["bounded derivatives"].append(((hi - lo) / (ehi - elo))[-1])
    for name, w in ratio.items():
        w = np.array(w)
        label = "Alg. 6, derivative bounds, near data" if name == "near data" else name
        print(
            f"  step-3 width over exact, {DRAWS} data draws, {label}: "
            + ", ".join(
                f"x{i + 1} median {np.median(w[:, i]):.2f} [{w[:, i].min():.2f}, "
                f"{w[:, i].max():.2f}]"
                for i in range(2)
            )
        )
    if args.plot:
        plot(runs, elo, ehi)


def plot(runs, elo, ehi):
    """Fig. 3(c) with the corrected sets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tac2023_alanwar import polygon

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(*polygon(X0).T, "k-", lw=2, label="initial set $X_0$")
    styles = dict(zip(runs, ("k-", "k.-", "r-", "m-", "c-", "g-")))
    for k in range(1, STEPS + 1):
        (a, b), (c, d) = elo[k], ehi[k]
        ax.fill([a, c, c, a], [b, b, d, d], color="0.8", label="exact hull" if k == 1 else None)
        for name, r in runs.items():
            if r is not None:
                label = name if k == 1 else None
                ax.plot(*polygon(r.sets[k]).T, styles[name], ms=3, lw=0.8, label=label)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower right", fontsize=7)
    out = Path(__file__).resolve().parent / "results" / "tac2023_alanwar_lipschitz.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
