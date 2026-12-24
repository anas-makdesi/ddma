"""Aspeel and Ozay, "A simulation preorder for Koopman-like lifted control systems",
IFAC-PapersOnLine 58(11), 25-30, 2024 (read as arXiv:2401.14909v2), Sec. 5, recomputed with
``ddma.methods.lifted_systems``.

The system is Duffing's equation x'' = 2 x - 2 x^3 - 0.5 x' + u, explicit Euler with step 0.1,
x in [-2, 2], x' in [-3, 3], u in [-50, 50]. Three lifted affine models contain it, with

    psi_1 = (x, x'),   psi_2 = (x, x', x^2),   psi_3 = (x, x', x^2, x^3).

1. The three models, by the paper's sums of squares and by ddma's linear programs, with the
   proven error boxes. The paper does not print its models.
2. Which model simulates which. The paper: its method was inconclusive for every pair of
   different models.
3. The same after every bound of the error box of the simulating model was moved out by 10. The
   paper: model i is simulated by the enlarged model j for i in {2, 3} and j <= i.
4. (Not in the paper.) A controller computed for model 1 keeps Duffing's system safe.

Run: ``python reproductions/ifac2024_aspeel.py`` (needs SciPy and cvxpy).
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box
from ddma.methods.lifted_systems import (
    PolynomialSystem,
    compare_lifted_systems,
    fit_lifted_system,
)

LIFTINGS = {1: None, 2: lambda x: [x[0] ** 2], 3: lambda x: [x[0] ** 2, x[0] ** 3]}


def duffing():
    def step(x, u):
        return [x[0] + 0.1 * x[1], x[1] + 0.1 * (2 * x[0] - 2 * x[0] ** 3 - 0.5 * x[1] + u[0])]

    return PolynomialSystem(step, Box([-2, -3], [2, 3]), Box([-50], [50]), "duffing")


def item_1(system):
    models = {}
    for method in ("sos", "cutting"):
        for i, psi in LIFTINGS.items():
            r = fit_lifted_system(system, psi, method=method)
            models[method, i] = r.model
            half = (r.model.W.hi - r.model.W.lo) / 2 + 0.0
            print(
                f"1. {method:7s} psi_{i}: cost {r.objective:.3f}, half widths of W "
                + " ".join(f"{h:.3f}" for h in half)
            )
    a = models["cutting", 1]
    print(f"   model 1, second row: {np.round(np.r_[a.A[1], a.B[1]], 6) + 0.0}")
    return models


def table(models, method, by):
    print(f"   {method:7s}      " + "  ".join(f"{'model ' + str(j):9s}" for j in LIFTINGS))
    for i in LIFTINGS:
        row = []
        for j in LIFTINGS:
            c = compare_lifted_systems(models[method, i], models[method, j].inflate(by))
            how = ""
            if c.refinement is not None:
                assert c.refinement.check()
                how = f"T{c.refinement.theorem}"
            if c.counterexample is not None:
                assert c.counterexample.check()
                how = f"{len(c.counterexample.inputs)} st"
            row.append(f"{c.answer} {how}".ljust(9))
        print(f"   model {i} <= " + "  ".join(row).rstrip())


def item_4(system, model):
    """With s = x + 0.1 x' (the next x) and u = -6 x - 10.5 x', model 1 has x+ = s and
    x'+ = -s + w, |w| <= 0.4, so |x|, |s| <= 2 is kept: |s+| <= 0.9 |s| + 0.04."""
    k = np.array([-6.0, -10.5])
    s = np.array([1, 0.1])
    M = model.A + model.B @ k[None, :]
    w = np.maximum(np.abs(model.W.lo), np.abs(model.W.hi))
    assert np.allclose(M, [s, -s], atol=1e-9)
    rng = np.random.default_rng(0)
    x = system.X.sample(rng, 4000)
    x = x[np.abs(x @ s) <= 2]
    top = np.zeros(2)
    for _ in range(200):
        u = x @ k[:, None]
        assert np.all(np.abs(u) <= 50)
        x = system.step(x, u)
        top = np.maximum(top, np.abs(x).max(axis=0))
    print(
        f"4. u = -6 x - 10.5 x' on model 1, from |x + 0.1 x'| <= 2: later |x| <= 2, |x'| <= "
        f"{2 + w[1]:.3f} for ever; largest values in {len(x)} runs of Duffing's system: "
        f"{top[0]:.3f}, {top[1]:.3f}"
    )


if __name__ == "__main__":
    s = duffing()
    m = item_1(s)
    print("2. row simulated by column (T7, T6: theorem used; st: steps of the counterexample)")
    for method in ("sos", "cutting"):
        table(m, method, 0)
    print("3. the same with W of the column enlarged by 10")
    for method in ("sos", "cutting"):
        table(m, method, 10)
    item_4(s, m["cutting", 1])
