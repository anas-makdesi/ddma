"""Fig. 3(b) of Alanwar et al. (TAC 2023) from the authors' own data and against their sets.

The authors' repository (github.com/aalanwar/Data-Driven-Reachability-Analysis) holds the
MATLAB workspace the figure is drawn from, ``workspace/paper/run_poly2.mat`` (T = 140, as the
paper says; ``run_poly.mat`` and ``run_poly3.mat`` are the same run with 120 and 112
transitions). This script computes the sets of Alg. 5 and of the polynomial variants of
Algs. 2-3 with ddma from the same transitions and compares them with the sets their code
(CORA) saved. The repository has no licence, so the file is not copied into ddma; download it
and run

    python reproductions/tac2023_alanwar_polynomial_authors.py PATH/run_poly2.mat

(about a minute; ``--steps 3`` for all steps of Algs. 2-3, several minutes). The script
`tac2023_alanwar_polynomial.py` needs no download and runs in check_numbers.

What the file shows:

- Their data matrix lists the constant monomial twice, so it has rank 15 with 16 rows and
  misses the full row rank that Lemma 2 and Thm. 4 require. The sets are not affected: with
  h' = (1, h), the pseudo-inverse splits the constant's column in two halves, and since both
  copies are the point 1 in the interval of monomials the product is the same
  [elementary]. ddma uses the 15 distinct monomials and gets their Alg. 5 sets to rounding.
- Their constrained sets repeat the sign slip of the linear example (finding F-188;
  ``b_polyDT_sideInfo.m`` subtracts the centre of N_w but keeps its generators +G): the set of
  coefficients with +G does not contain the true ones. Repeating the slip in ddma gives their
  sets back; the runs named "sign of the code" do this on purpose.

Source: `alanwar2023datadriven`, Secs. V-A, VI-B.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.io import loadmat
from tac2023_alanwar_authors import object_properties
from tac2023_alanwar_polynomial import (
    BASIS,
    ORDER,
    STEPS,
    X0,
    U,
    W,
    exact_hulls,
    f_p,
    side_information,
    text,
    true_coefficients,
)

from ddma.core import ConstrainedMatrixZonotope, ConstrainedZonotope
from ddma.methods.matrix_zonotope_nonlinear import (
    consistent_coefficients,
    consistent_coefficients_constrained,
    contains_coefficients,
    polynomial_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import with_side_information

#: positions of the sets of steps 1-3 among the saved objects' properties (see
#: tac2023_alanwar_authors.py); constrained sets keep A and b in the two places before [c G]
AUTHORS_MODEL = (18, 21, 24)
AUTHORS_ALG5 = (49, 52, 55)
AUTHORS_ALG2 = (63, 68, 73)
AUTHORS_ALG3 = (81, 86, 91)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mat", help="run_poly2.mat of the authors")
    ap.add_argument("--steps", type=int, default=1, help="steps of Algs. 2-3")
    args = ap.parse_args()

    m = loadmat(args.mat, variable_names=["X_0T", "X_1T", "U_full", "data"])
    X, Xn, Uu = m["X_0T"].T, m["X_1T"].T, m["U_full"].T
    noise = Xn - f_p(X, Uu)
    print(
        f"T = {len(X)}; noise recovered with eq. (57): at most {np.abs(noise).max():.3e} "
        f"(bound 7e-05); their data matrix: {m['data'].shape[0]} rows, rank "
        f"{np.linalg.matrix_rank(m['data'])}"
    )
    props = object_properties(args.mat)

    def hull(i, constrained):
        Z = np.asarray(props[i], float)
        if not constrained:
            r = np.abs(Z[:, 1:]).sum(axis=1)
            return Z[:, 0] - r, Z[:, 0] + r
        A, b = np.asarray(props[i - 2], float), np.asarray(props[i - 1], float).ravel()
        B = ConstrainedZonotope(Z[:, 0], Z[:, 1:], A, b).box_hull()
        return np.asarray(B.lo), np.asarray(B.hi)

    N = consistent_coefficients_constrained(X, W, BASIS, Uu, Xn)
    slip = ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b)
    slip.annotations = N.annotations
    side = side_information()
    models = {
        "Alg. 5": (consistent_coefficients(X, W, BASIS, Uu, Xn), AUTHORS_ALG5),
        "Alg. 2": (N, AUTHORS_ALG2),
        "Alg. 2, sign of the code": (slip, AUTHORS_ALG2),
        "Alg. 3": (with_side_information(N, *side), AUTHORS_ALG3),
        "Alg. 3, sign of the code": (with_side_information(slip, *side), AUTHORS_ALG3),
    }
    Th = true_coefficients()
    elo, ehi = exact_hulls()
    for k, i in enumerate(AUTHORS_MODEL, 1):
        theirs = text(*hull(i, False))
        print(f"step {k}: exact hull {text(elo[k], ehi[k])}, their model-based {theirs}")
    print("interval hulls, ddma / the authors' saved sets")
    for name, (S, where) in models.items():
        plain = S.n_constraints == 0
        steps = STEPS if plain else args.steps
        # the reduction differs from CORA's (ddma tightens the factors), so a single
        # constrained step is compared without it
        order = ORDER if plain or steps > 1 else None
        lo, hi = polynomial_reachable_sets(S, BASIS, X0, U, W, steps, order=order).interval_hulls()
        print(f"  {name}: Theta_tr in the set of coefficients: {contains_coefficients(S, Th)}")
        for k in range(1, steps + 1):
            tlo, thi = hull(where[k - 1], not plain)
            diff = max(np.abs(lo[k] - tlo).max(), np.abs(hi[k] - thi).max())
            print(f"    step {k}: {text(lo[k], hi[k])} / {text(tlo, thi)}, difference {diff:.1e}")


if __name__ == "__main__":
    main()
