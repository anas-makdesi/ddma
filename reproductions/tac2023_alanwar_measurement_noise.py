"""Reproduce the measurement-noise example of Alanwar, Koch, Allgöwer and Johansson (IEEE TAC
68(5), 2023), Sec. VI-A, Fig. 3(a): reachable sets of the five-state system of eq. (56) from
noisy state measurements, with Props. 3 and 4 and Algorithm 4.

Source: `alanwar2023datadriven`, Secs. IV-C and VI-A, eqs. (37)-(46), Alg. 4, Fig. 3(a) (read
2026-12-22); the authors' MATLAB code (github.com/aalanwar/Data-Driven-Reachability-Analysis,
examples-cmz/b_linearDT_measnoise.m) for what the paper does not print.

Set-up as printed: the system, X0, U_k and Z_w of Fig. 2(a) (`tac2023_alanwar.py`), Z_v =
<0, [0.002 ... 0.002]^T>, M_o = M_v - A_tr M_v assumed known. From the authors' code: 10
trajectories of 2 steps (T = 20), the first state of each trajectory measured without error,
Girard reduction to order 390. The random draws are not printed: without an argument this
script uses ddma's seed; with the path of the authors' saved workspace
(workspace/paper/run_3appIn10S2_0_005w_0_002v_red390.mat of their repository, no licence, so not
copied here) it uses their data and compares every set with the one they saved.

What is printed:

- the true [A_tr B_tr] lies in the model sets of Props. 3 and 4;
- interval hulls on x1, x2 per step: model, Prop. 3, Prop. 4, Alg. 4;
- the model-based set inside each data-driven set (support functions in 74 directions, a
  necessary test); for Alg. 4, which has no guarantee, also over 200 data draws;
- the paper's check of Alg. 4: [A_tr B_tr] in (M~ [Y-; U-] + M_AV) [X-; U-]^+ (exact states);
- with the authors' data: the largest difference of the interval hulls to their sets.

Differences found (method page, Known issues): the authors' code has the sign of the
constraints of Prop. 4 against that of the generators (F-238), so its set of models misses the
true model on the authors' data; and it leaves out Z_v in the first step of Alg. 4 (line 7
has it in every step). Runs named "as the code" repeat both on purpose.

Run: python reproductions/tac2023_alanwar_measurement_noise.py          (Prop. 4 for 2 steps)
     add --full for all six steps, PATH.mat for the authors' data, --plot for the figure
     (reproductions/results/tac2023_alanwar_measurement_noise.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tac2023_alanwar import discretise, hull, model_sets, polygon, worst_excess

from ddma.core import ConstrainedMatrixZonotope, ConstrainedZonotope, MatrixZonotope, Zonotope
from ddma.methods.matrix_zonotope_measurement_noise import (
    consistent_models_measured,
    consistent_models_measured_constrained,
    measurement_error_zonotope,
    practical_model,
    practical_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import reachable_sets

STEPS = 6
QUICK_STEPS = 2
ORDER = 390
SEED = 2023
TRAJECTORIES, LENGTH = 10, 2
#: data draws for the coverage of Alg. 4
DRAWS = 200
X0 = Zonotope(np.ones(5), 0.1 * np.eye(5))
U = Zonotope(np.array([10.0]), np.array([[0.25]]))
W = Zonotope(np.zeros(5), 0.005 * np.ones((5, 1)))
V = Zonotope(np.zeros(5), 0.002 * np.ones((5, 1)))
#: step-6 interval hulls read off Fig. 3(a) (x1, x2; about +-0.05)
FIG_STEP6 = {
    "model": ((0.18, 0.50), (4.12, 4.58)),
    "Prop. 3": ((-0.53, 1.12), (2.93, 5.65)),
    "Prop. 4": ((-0.43, 1.12), (2.97, 5.52)),
    "Alg. 4": ((0.08, 0.50), (3.98, 4.60)),
}
#: positions of the authors' saved sets of steps 1-6 (tac2023_alanwar_authors.object_properties)
AUTHORS = {
    "model": (141, 144, 147, 150, 153, 156),
    "Prop. 3": (81, 84, 87, 90, 93, 96),
    "Prop. 4": (104, 109, 114, 119, 124, 129),
    "Alg. 4": (60, 63, 66, 69, 72, 75),
}


def collect(A, B, rng):
    """Rows (y, u, y+, x): measurements of runs from uniform points of X0 with uniform inputs
    and noise; the first state of a run is measured exactly, as in the authors' code."""
    ys, us, yn, xs = [], [], [], []
    for _ in range(TRAJECTORIES):
        x = X0.sample(rng, 1)[0]
        y = x
        for _ in range(LENGTH):
            u = U.sample(rng, 1)[0]
            x1 = A @ x + B @ u + W.sample(rng, 1)[0]
            y1 = x1 + V.sample(rng, 1)[0]
            ys.append(y)
            us.append(u)
            yn.append(y1)
            xs.append(x)
            x, y = x1, y1
    return tuple(np.array(a) for a in (ys, us, yn, xs))


def practical_as_the_code(model, steps):
    """Alg. 4 without Z_v in the first step, as the authors' code computes it."""
    sets = [X0]
    for k in range(steps):
        sets.append(model.step(sets[-1], U, inflate=k > 0).reduce(ORDER))
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mat", nargs="?", help="the authors' saved workspace (.mat)")
    ap.add_argument("--full", action="store_true", help="all six steps of Prop. 4")
    ap.add_argument("--plot", action="store_true", help="draw Fig. 3(a)")
    args = ap.parse_args()
    cmz_steps = STEPS if args.full else QUICK_STEPS

    A, B = discretise()
    AB = np.hstack([A, B])
    print("Alanwar et al. 2023 (TAC), Sec. VI-A, eq. (56) with measurement noise, Fig. 3(a)")
    if args.mat:
        from scipy.io import loadmat

        m = loadmat(args.mat, variable_names=["X_0T", "X_1T", "U_full", "X_0T_pure"])
        Y, Uu, Yn, X = (m[k].T for k in ("X_0T", "U_full", "X_1T", "X_0T_pure"))
        source = "the authors' data"
    else:
        Y, Uu, Yn, X = collect(A, B, np.random.default_rng(SEED))
        source = "ddma's data"
    print(f"  {source}: T = {len(Y)}; Girard reduction to order {ORDER}")

    Zo = measurement_error_zonotope(V, A)
    M = consistent_models_measured(Y, W, Zo, Uu, Yn)
    N = consistent_models_measured_constrained(Y, W, Zo, Uu, Yn)
    P = practical_model(Y, W, V, Uu, Yn)
    print(
        f"  Prop. 3: {M.n_generators} model generators; Prop. 4: {N.n_constraints} constraints "
        "(independent rows)"
    )
    print(
        f"  true [A_tr B_tr] in the models of Prop. 3: {M.contains(AB)}, Prop. 4: {N.contains(AB)}"
    )
    slip = ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b)
    print(f"  with the sign of the authors' code, Prop. 4: {slip.contains(AB)}")
    # the paper's check of Alg. 4 (exact states X_-, known in simulation)
    fit = MatrixZonotope.from_zonotope_columns(P.mismatch, len(Y))
    fit = fit.minkowski_sum(P.matrix @ np.vstack([Y.T, Uu.T]))
    fit = fit.right_multiply(np.linalg.pinv(np.vstack([X.T, Uu.T])))
    print(f"  true [A_tr B_tr] in (M~ [Y-; U-] + M_AV) [X-; U-]^+ (Alg. 4): {fit.contains(AB)}")

    R = {
        "model": model_sets(A, B, X0, U, W, STEPS),
        "Prop. 3": reachable_sets(M, X0, U, W, STEPS, order=ORDER).sets,
        "Prop. 4": reachable_sets(N, X0, U, W, cmz_steps, order=ORDER).sets,
        "Alg. 4": practical_reachable_sets(P, X0, U, STEPS, order=ORDER).sets,
    }
    print(f"  interval hulls on x1 x x2 ({', '.join(R)}):")
    H = {name: [hull(S) for S in sets] for name, sets in R.items()}
    for k in range(1, STEPS + 1):
        parts = []
        for name in R:
            if k < len(H[name]):
                lo, hi = H[name][k]
                parts.append(f"[{lo[0]:.3f}, {hi[0]:.3f}] x [{lo[1]:.3f}, {hi[1]:.3f}]")
        print(f"    k = {k}: " + " | ".join(parts))
    for name, sets in H.items():
        if len(sets) > STEPS:
            lo, hi = sets[STEPS]
            fig = FIG_STEP6[name]
            print(
                f"  step 6, {name}: x1 [{lo[0]:.2f}, {hi[0]:.2f}], x2 [{lo[1]:.2f}, "
                f"{hi[1]:.2f}]; Fig. 3(a): x1 {list(fig[0])}, x2 {list(fig[1])}"
            )

    D = np.vstack([np.eye(5), -np.eye(5), np.random.default_rng(0).normal(size=(64, 5))])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    for name in ("Prop. 3", "Prop. 4", "Alg. 4"):
        n = len(R[name])
        worst = max(worst_excess(R["model"][k], R[name][k], D) for k in range(1, n))
        verdict = "yes" if worst <= 1e-6 else f"NO (by {worst:.4f})"
        print(f"  R_k inside the {name} sets at all {n - 1} steps (74 directions): {verdict}")

    if args.mat:
        compare_with_authors(args.mat, R, slip, P, cmz_steps, D)
    else:
        missed, by = 0, 0.0
        for seed in range(DRAWS):
            Ys, Us, Yns, _ = collect(A, B, np.random.default_rng([SEED, seed]))
            sets = practical_reachable_sets(
                practical_model(Ys, W, V, Us, Yns), X0, U, STEPS, order=ORDER
            ).sets
            worst = max(worst_excess(R["model"][k], sets[k], D) for k in range(1, STEPS + 1))
            missed += worst > 1e-9
            by = max(by, worst)
        print(
            f"  Alg. 4 over {DRAWS} data draws: the model-based set leaves the computed sets in "
            f"{missed} draws" + (f" (by at most {by:.4f})" if missed else "")
        )
    if args.plot:
        plot(R)


def compare_with_authors(mat, R, slip, P, cmz_steps, D):
    """Largest difference of the interval hulls (all five states) to the authors' sets."""
    from tac2023_alanwar_authors import object_properties

    props = object_properties(mat)

    def theirs(i, constrained):
        Z = np.asarray(props[i], float)
        if not constrained:
            return Zonotope(Z[:, 0], Z[:, 1:])
        A, b = np.asarray(props[i - 2], float), np.asarray(props[i - 1], float).ravel()
        return ConstrainedZonotope(Z[:, 0], Z[:, 1:], A, b)

    runs = {name: (name, sets) for name, sets in R.items()}
    runs["Prop. 4, as the code"] = (
        "Prop. 4",
        reachable_sets(slip, X0, U, W, cmz_steps, order=ORDER, algorithm="P4").sets,
    )
    runs["Alg. 4, as the code"] = ("Alg. 4", practical_as_the_code(P, STEPS))
    print("  largest difference of the interval hulls to the authors' saved sets:")
    for label, (name, sets) in runs.items():
        gaps = []
        for k in range(1, len(sets)):
            a, b = hull(sets[k]), hull(theirs(AUTHORS[name][k - 1], name == "Prop. 4"))
            gaps.append(float(np.max(np.abs(np.array(a) - np.array(b)))))
        print(f"    {label}: " + ", ".join(f"{g:.1e}" for g in gaps) + " (steps 1, 2, ...)")
    worst = max(
        worst_excess(R["model"][k], theirs(AUTHORS["Prop. 4"][k - 1], True), D)
        for k in range(1, len(R["Prop. 4"]))
    )
    print(
        f"  R_k inside the authors' Prop. 4 sets at all {len(R['Prop. 4']) - 1} steps "
        f"({len(D)} directions): {'yes' if worst <= 1e-6 else f'NO (by {worst:.4f})'}"
    )


def plot(R):
    """Fig. 3(a): the sets projected on x1, x2."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        "model": {"color": "tab:blue"},
        "Prop. 3": {"color": "black"},
        "Prop. 4": {"color": "tab:red"},
        "Alg. 4": {"color": "black", "marker": "+", "markersize": 4},
    }
    fig, ax = plt.subplots(figsize=(5, 6))
    for name, sets in R.items():
        for k in range(1, len(sets)):
            P = polygon(sets[k])
            ax.plot(P[:, 0], P[:, 1], lw=0.9, label=name if k == 1 else None, **style[name])
    P = polygon(X0)
    ax.plot(P[:, 0], P[:, 1], "k-", lw=1.5)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower left")
    out = Path(__file__).resolve().parent / "results" / "tac2023_alanwar_measurement_noise.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  figure: {out}")


if __name__ == "__main__":
    main()
