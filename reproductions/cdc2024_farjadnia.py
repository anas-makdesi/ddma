"""Both examples of Farjadnia et al. (CDC 2024), predictive control with tubes from measurements,
replayed from the authors' saved data, and ddma's proven version on the first one.

The authors' code (github.com/mahsafarjadnia/tzpc, MIT licence) comes with its saved workspaces:
measurements, gain, tube, tightened limits and the two runs behind the figures. The numbers used
here are in ``data/cdc2024_farjadnia.npz``; ``--authors PATH`` reads them again from a copy of that
repository and compares. The noise of the runs is recovered from the saved states, so the runs can
be repeated step by step with a different solver.

1. **Example 1** (two states, 15 steps from (-5, -2)). The replay gives the authors' states and
   inputs to 2e-7, with the cost of their code, which has ||x|| where the paper prints ||x||^2.
2. **Example 2** (a building, 188 steps of 4 minutes). The set of models is not saved, but it can be
   read off the saved reachable sets. The replay agrees to 1e-4.
3. **What does not hold.** The set S of Fig. 1(a) is not a tube: a nominal run within all limits of
   problem (12) exists, with noise within Z_w, along which the true system of Example 1 leaves
   x_nominal + S after two steps and the state limits after seven. The cause is Lemma 2 (R-0397).
   Assumption 5(iii) fails in Example 1, Assumptions 4 and 5(ii) in Example 2.
4. **ddma's version** (:mod:`ddma.methods.tube_predictive`) on the data, noise and limits of
   Example 1: the tube is proven, every plan is checked, and the run settles by a proven step.

Not reproduced: the computing times (one machine and several toolboxes) and the runs of the two
other methods in Fig. 1 and in the text (ZPC, TZDDPC). Source: `farjadnia2024robust`, Sec. V.
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

from ddma.core import Box, Zonotope
from ddma.methods.matrix_zonotope_reachability import consistent_models
from ddma.methods.tube_predictive import TubeController, TubeNotFound, design_tube

DATA = Path(__file__).parent / "data" / "cdc2024_farjadnia.npz"
#: Example 1, eq. (24) of the paper: the unknown system, noise, limits
A1, B1 = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.5], [1.0]])
G1 = np.array([[0.02, 0.01], [0.01, 0.02]])
X1, U1 = Box([-7.5, -2.0], [0.5, 2.0]), Box([-1.3], [1.3])
#: Example 2: limits around the set-point (22, 21.371) and 28.622, as in the authors' code (the
#: paper prints 20.5 +- 1.25 for the wall in place of 20.25 +- 2)
X2 = Box([-2.0, 18.25 - 21.37142857142857], [2.0, 22.25 - 21.37142857142857])


def read_authors(path) -> dict:
    """The numbers of the data file, from a copy of the authors' repository."""
    from scipy.io import loadmat
    from tac2023_alanwar_authors import object_properties

    out = {}
    runs = ("Tobeplotted-TZPC-N7.mat", "188_Tobeplotted-TZPC-Building--N11.mat")
    for e, run in zip((1, 2), runs):
        base = Path(path) / f"Example {e}" / "Saved Workspace"

        def get(file, *names, base=base):
            d = loadmat(base / file)
            return np.hstack([np.asarray(d[n], float) for n in names])

        out |= {
            f"K{e}": get("Localcontrol_info.mat", "K"),
            f"P{e}": get("Localcontrol_info.mat", "P"),
            f"S{e}": get("S_info.mat", "S_inf", "S_sup"),
            f"X{e}": get("tight_Xconst.mat", "tight_Xcons_inf", "tight_Xcons_sup"),
            f"U{e}": get("tight_Uconst.mat", "tight_Ucons_inf", "tight_Ucons_sup"),
            f"alpha{e}": get("alpha.mat", "alpha"),
            f"x{e}": get(run, "x_t"),
            f"u{e}": get(run, "realu"),
        }
    base = Path(path) / "Example 1" / "Saved Workspace"
    out |= {k: np.asarray(loadmat(base / "data.mat")[k], float) for k in ("X_0", "U_0", "X_1")}
    base = Path(path) / "Example 2" / "Saved Workspace"
    system = loadmat(base / "building_sys.mat")
    out |= {k: np.asarray(system[k], float) for k in ("Ad", "Bd")}
    # Example 2: generator i of every saved set is M_i (x, u) for the model generator M_i
    sets = [np.asarray(a, float) for a in object_properties(base / runs[1])
            if np.ndim(a) == 2 and a.shape[0] == 2 and a.shape[1] > 100]  # fmt: skip
    Z = np.vstack([out["x2"][:, :-1], out["u2"]])
    models = [np.linalg.lstsq(Z.T, np.array([a[:, i] for a in sets]), rcond=None)[0].T
              for i in range(sets[0].shape[1])]  # fmt: skip
    kept = [M for M in models[1:] if np.max(np.abs(M)) > 1e-9][:100]
    # each generator is (noise generator) x (row of the pseudo-inverse of the data)
    w = 2 * out["Bd"][:, 1]
    out["center2"], out["rows2"] = models[0], np.array([w @ M / (w @ w) for M in kept])
    return out


def replay(d, e: int, A, B, noise, nominal, horizon: int, squared: bool) -> dict:
    """Repeat run ``e`` with the authors' tube, gain, limits and noise (problem (12))."""
    x, u, S, P, K = (d[f"{k}{e}"] for k in "xuSPK")
    X, U, alpha = d[f"X{e}"], d[f"U{e}"][0], d[f"alpha{e}"].item()
    w = x[:, 1:] - A @ x[:, :-1] - B @ u
    parts = np.linalg.lstsq(noise, w, rcond=None)[0]
    xs, us, first = cp.Variable((2, horizon + 1)), cp.Variable((1, horizon)), cp.Parameter(2)
    size = cp.sum_squares if squared else cp.norm
    last = cp.sum_squares(np.linalg.cholesky(P).T @ xs[:, horizon])
    cost = sum(size(xs[:, k]) + 0.01 * cp.abs(us[0, k]) for k in range(horizon)) + last
    limits = [
        xs[:, 1:] == nominal[:, :2] @ xs[:, :-1] + nominal[:, 2:] @ us,
        us >= U[0], us <= U[1], last <= alpha,
        first <= xs[:, 0] + S[:, 1], first >= xs[:, 0] + S[:, 0],
        xs[:, :horizon] >= X[:, :1], xs[:, :horizon] <= X[:, 1:],
    ]  # fmt: skip
    problem = cp.Problem(cp.Minimize(cost), limits)
    state, states, inputs, times = x[:, 0], [x[:, 0]], [], []
    for t in range(u.shape[1]):
        first.value = state
        start = time.perf_counter()
        problem.solve(solver="CLARABEL")
        times.append(time.perf_counter() - start)
        v = us.value[:, 0] + K @ (state - xs.value[:, 0])
        state = A @ state + B @ v + w[:, t]
        states.append(state)
        inputs.append(v)
    return {
        "x": float(np.max(np.abs(np.array(states).T - x))),
        "u": float(np.max(np.abs(np.array(inputs).T - u))),
        "noise": float(np.max(np.abs(parts))),
        "seconds": float(np.median(times)),
    }


def models_of_example_2(d) -> tuple:
    """Centre and generators of the set of models of Example 2."""
    w = 2 * d["Bd"][:, 1]
    return d["center2"], np.array([np.outer(w, row) for row in d["rows2"]])


def table(d, e: int, X: Box, U) -> dict:
    """The tightened limits and alpha of the tables in Figs. 1(a) and 2(a), from S and K. Without
    the set-point inside the limits no alpha > 0 fits (0)."""
    S, K, P = d[f"S{e}"], d[f"K{e}"][0], d[f"P{e}"]
    c, r = S.mean(axis=1), (S[:, 1] - S[:, 0]) / 2
    KS = np.array([K @ c - np.abs(K) @ r, K @ c + np.abs(K) @ r])
    inv = np.linalg.inv(P)
    x, u = np.c_[X.lo - S[:, 0], X.hi - S[:, 1]], np.asarray(U, float) - KS
    faces = np.r_[(x**2 / np.diag(inv)[:, None]).ravel(), u**2 / (K @ inv @ K)]
    inside = np.all(x[:, 0] < 0) and np.all(x[:, 1] > 0) and u[0] < 0 < u[1]
    return {"x": x, "u": u, "alpha": float(np.min(faces)) if inside else 0.0}


def decrease(P, K, models, Q) -> float:
    """The largest eigenvalue of (A + B K)' P (A + B K) - P + Q over ``models``. Assumption 5(iii)
    needs it to be at most 0 for the nominal model, with Q + K' R K for Q; Assumption 4 needs it to
    be negative without Q for every model of the paper's set."""
    top = -np.inf
    for M in models:
        F = M[:, :2] + M[:, 2:] @ K
        top = max(top, np.linalg.eigvalsh(F.T @ P @ F - P + Q)[-1])
    return float(top)


def leave_the_tube(d, nominal, steps: int) -> dict:
    """A nominal run that meets every limit of problem (12) and noise within Z_w for which the true
    system of Example 1 is far outside x_nominal + S after ``steps`` steps. Found by a convex
    program, then followed again with plain arithmetic."""
    S, K, P, X, U = d["S1"], d["K1"], d["P1"], d["X1"], d["U1"][0]
    N = 7
    A, B = nominal[:, :2], nominal[:, 2:]
    xs, us = cp.Variable((N + 1, 2)), cp.Variable((N, 1))
    real, noise = cp.Variable((steps + 1, 2)), cp.Variable((steps, 2))
    room = 1e-6
    limits = [
        xs[1:] == xs[:-1] @ A.T + us @ B.T,
        xs[:-1] >= X[:, 0][None] + room, xs[:-1] <= X[:, 1][None] - room,
        us >= U[0] + room, us <= U[1] - room, cp.abs(noise) <= 1, real[0] == xs[0],
        cp.sum_squares(np.linalg.cholesky(P).T @ xs[N]) <= d["alpha1"].item() * (1 - room),
    ]  # fmt: skip
    limits += [
        real[k + 1] == A1 @ real[k] + B1 @ (us[k] + K @ (real[k] - xs[k])) + G1 @ noise[k]
        for k in range(steps)
    ]
    goal = real[steps, 0] if steps == N else real[steps, 0] - xs[steps, 0]
    cp.Problem(cp.Maximize(goal), limits).solve(solver="CLARABEL")
    u, w = us.value, np.clip(noise.value, -1, 1)
    x = z = xs.value[0]
    ok = True
    for k in range(N):
        ok &= bool(np.all((x >= X[:, 0]) & (x <= X[:, 1])) and U[0] <= u[k, 0] <= U[1])
        if k < steps:
            z = A1 @ z + B1 @ (u[k] + K @ (z - x)) + G1 @ w[k]
        x = A @ x + B @ u[k]
        if k == steps - 1:
            error = z - x
    ok &= bool(x @ P @ x <= d["alpha1"].item())
    return {
        "start": xs.value[0], "inputs": u[:steps, 0], "error": error, "state": z, "limits kept": ok,
        "outside": float(np.max(np.r_[error - S[:, 1], S[:, 0] - error])),
    }  # fmt: skip


def proven_version(d, steps: int = 20) -> tuple:
    """ddma's design on the data of Example 1 and one run from (-5, -2)."""
    data = {"inputs": d["U_0"].T, "successors": d["X_1"].T}
    W = Zonotope(np.zeros(2), G1)
    design = design_tube(d["X_0"].T, W, X1, U1, R=[[0.01]], x_s=[0, 0], **data)
    control, rng = TubeController(design), np.random.default_rng(0)
    x, inside, run = np.array([-5.0, -2.0]), True, []
    for _ in range(steps):
        step = control.step(x)
        tube = design.set_at(step.nominal)
        inside &= bool(np.all(tube.H @ x <= tube.k + 1e-9) and X1.contains(x))
        run.append((x, step.input, step.source))
        x = A1 @ x + B1 @ step.input + G1 @ rng.uniform(-1, 1, 2)
    return design, control, run, inside


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--authors", help="a copy of the authors' repository: read the data from it")
    ap.add_argument("--times", action="store_true", help="also print computing times")
    a = ap.parse_args(argv)
    if a.authors:
        d = read_authors(a.authors)
        if DATA.exists():
            old = np.load(DATA)
            same = all(np.allclose(d[k], old[k], rtol=0, atol=1e-9) for k in old.files)
            print("the data file agrees with the authors' files:", same)
        else:
            np.savez_compressed(DATA, **d)
    d = dict(np.load(DATA))
    out = {}

    H = np.linalg.pinv(np.vstack([d["X_0"], d["U_0"]]))
    center = d["X_1"] @ H
    gens = np.array([np.outer(g, row) for g in G1.T for row in H])
    lower = center - np.abs(gens).sum(axis=0)  # the authors' nominal model

    print("Example 1, 15 steps: largest difference from the authors' run")
    for squared, text in ((False, "cost with ||x|| (their code)"), (True, "cost with ||x||^2")):
        r = replay(d, 1, A1, B1, G1, lower, 7, squared)
        out["ex1 squared" if squared else "ex1"] = r
        same = "equal to 1e-6" if max(r["x"], r["u"]) < 1e-6 else f"{r['x']:.2f}, {r['u']:.2f}"
        print(f"  {text}: states, inputs {same}")
    print(f"  noise used: {out['ex1']['noise']:.3f} of the largest allowed")
    center2, gens2 = models_of_example_2(d)
    r = out["ex2"] = replay(d, 2, d["Ad"], d["Bd"][:, :1], d["Bd"][:, 1:], center2, 11, False)
    print("Example 2, 188 steps: largest difference from the authors' run")
    print(f"  states below 1e-4: {r['x'] < 1e-4}, inputs below 1e-3: {r['u'] < 1e-3}")
    if a.times:
        print(f"  seconds per plan: {out['ex1']['seconds']:.4f}, {r['seconds']:.4f}")

    print("tables of Figs. 1(a) and 2(a), from S and K")
    # the paper prints radius 7 around 35 for U; in the coordinates of the set-point 28.622
    U2 = np.array([28.0, 42.0]) - 28.62199
    for e, X, U in ((1, X1, (-1.3, 1.3)), (2, X2, U2)):
        t = out[f"table{e}"] = table(d, e, X, U)
        off = max(np.max(np.abs(t["x"] - d[f"X{e}"])), np.max(np.abs(t["u"] - d[f"U{e}"][0])))
        print(f"  Example {e}: limits differ by {off:.4f} at most; largest alpha that fits "
              f"{t['alpha']:.4f}, saved {d[f'alpha{e}'].item():.4f}")  # fmt: skip
        out[f"limits{e}"] = off
    print("  Example 2: wall temperature within 20.5 +- 1.25 (printed), 20.25 +- 2 (saved limits)")
    print(f"  Example 2: inputs left for the nominal plan, less that of the set-point: "
          f"[{d['U2'][0, 0]:.3f}, {d['U2'][0, 1]:.3f}] (0 is not in it)")  # fmt: skip

    print("what does not hold")
    for steps in (2, 7):
        r = out[f"leave {steps}"] = leave_the_tube(d, lower, steps)
        what = (f"x - x_nominal is outside S by {r['outside']:.3f}" if steps == 2
                else f"x_1 = {r['state'][0]:.3f} (limit 0.5)")  # fmt: skip
        print(f"  Example 1, true system after {steps} steps: {what}; nominal plan within all "
              f"limits: {r['limits kept']}")  # fmt: skip
    K, P = d["K1"], d["P1"]
    out["decrease 1"] = decrease(P, K, [lower], np.eye(2) + 0.01 * K.T @ K)
    out["decrease 1 without Q"] = decrease(P, K, [lower], np.zeros((2, 2)))
    print(f"  Example 1, Assumption 5(iii), their nominal model: eigenvalue "
          f"{out['decrease 1']:.3f}, without the stage cost "
          f"{out['decrease 1 without Q']:.3f} (must be <= 0)")  # fmt: skip
    signs = [np.sign(d["rows2"] @ s) for s in itertools.product([-1.0, 1.0], repeat=3)]
    inside = [center2 + np.tensordot(s, gens2, 1) for s in signs]
    radius = max(np.max(np.abs(np.linalg.eigvals(M[:, :2] + M[:, 2:] @ d["K2"]))) for M in inside)
    out["decrease 2"] = decrease(d["P2"], d["K2"], inside, np.zeros((2, 2)))
    out["radius 2"] = float(radius)
    print(f"  Example 2, Assumption 4, models of M_D: eigenvalue {out['decrease 2']:.3f} without "
          f"the stage cost, spectral radius with K {radius:.3f} (needs < 1)")  # fmt: skip

    start = time.perf_counter()
    design, control, run, inside = proven_version(d)
    seconds = time.perf_counter() - start
    r = design.half_widths
    switch = next(k for k, s in enumerate(run) if s[2] == "end")
    settled = control.settles(0.1).claim
    out |= {"tube": r, "switch": switch, "inside": inside, "settles": settled.steps,
            "seconds": seconds}  # fmt: skip
    print("ddma, Example 1 (data, noise and limits of the paper)")
    print(f"  proven tube: half-widths ({r[0]:.3f}, {r[1]:.3f}); printed S: "
          f"({np.diff(d['S1'])[0, 0] / 2:.3f}, {np.diff(d['S1'])[1, 0] / 2:.3f})")  # fmt: skip
    print(f"  run of 20 steps from (-5, -2): in the tube and the limits: {inside}; the end rule "
          f"takes over at step {switch}; proven near the set-point (0.1 in the norm of P) from "
          f"step {settled.steps}")  # fmt: skip
    whole = consistent_models(d["X_0"].T, Zonotope(np.zeros(2), G1), d["U_0"].T, d["X_1"].T)
    try:
        design_tube(None, Zonotope(np.zeros(2), G1), X1, U1, models=whole, R=[[0.01]], x_s=[0, 0])
        out["paper's models"] = "fits"
    except TubeNotFound as exc:
        out["paper's models"] = str(exc)
    print("  with the paper's larger set of models:", out["paper's models"])
    if a.times:
        print(f"  {seconds:.1f} s for the design and the run")
    return out


if __name__ == "__main__":
    main()
