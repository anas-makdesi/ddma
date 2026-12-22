"""Fig. 2(a) of Alanwar et al. (TAC 2023) from the authors' own data and against their sets.

The paper does not print its random data, but the authors' repository
(github.com/aalanwar/Data-Driven-Reachability-Analysis) holds the MATLAB workspace the figure
is drawn from: ``workspace/paper/run_side001In10S3_0_005w_red200.mat``. It contains the 30
transitions and the sets their code (CORA) computed for steps 1-6. This script computes the
sets of Algs. 1-3 with ddma from the same transitions and compares them with the authors'
sets, step by step (interval hulls on x1 and x2). The repository has no licence, so the file
is not copied into ddma; download it and run

    python reproductions/tac2023_alanwar_authors.py PATH/run_side001In10S3_0_005w_red200.mat

(add ``--steps 2`` for a quick run: the linear programs of Algs. 2-3 take minutes at six).
The script `tac2023_alanwar.py` needs no download and runs in check_numbers.

Result: the model-based sets and Alg. 1 agree with the authors' sets to rounding. Algs. 2-3 do
not, because of a sign in the authors' code (``examples-cmz/b_linearDT_sideInfo.m``): it forms
X+ - N_w (eq. (27)) by subtracting the centre of N_w but keeps its generators +G. Without
constraints the sign is irrelevant (the factors are symmetric); with the constraints of
eq. (31), which are written for the noise +sum beta_i G_i, the model is X+ - C - sum beta_i G_i,
so the generators must be -G. With +G the set of models does not contain the true system on
the authors' own data. The runs named "sign of the code" repeat the slip on purpose: they
agree with the authors' sets (step 1 to 1e-6, step 6 to 0.002, because ddma's reduction also
tightens the factors; the correct sign differs by up to 0.06), which pins the difference to this
sign. The paper's formulas (and ddma) have the right sign.

Facts read from the file: 10 trajectories of 3 steps (the paper's text says 3 of length 10),
six reachability steps, reduction order 200. Source: `alanwar2023datadriven`, Sec. VI-A.
"""

from __future__ import annotations

import argparse
import io

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader
from tac2023_alanwar import ORDER, R_SIDE, discretise, hull, model_sets, worst_excess

from ddma.core import ConstrainedMatrixZonotope, ConstrainedZonotope, Zonotope
from ddma.methods.matrix_zonotope_reachability import (
    consistent_models,
    consistent_models_constrained,
    reachable_sets,
    with_side_information,
)

#: positions of the sets of steps 1-6 among the saved objects' properties (found by their
#: sizes); a constrained zonotope {c + G xi : A xi = b} is stored as A, b, [c G]
AUTHORS_ALG1 = (50, 53, 56, 59, 62, 65)
AUTHORS_ALG2 = (73, 78, 83, 88, 93, 98)
AUTHORS_ALG3 = (106, 111, 116, 121, 126, 131)
AUTHORS_MODEL = (137, 140, 143, 146, 149, 152)


def object_properties(path):
    """The property arrays of the MATLAB objects saved in ``path`` (SciPy does not decode
    objects; their properties are in the file's hidden function workspace)."""
    raw = loadmat(path, variable_names=["__function_workspace__"])["__function_workspace__"]
    raw = raw.tobytes()
    reader = MatFile5Reader(io.BytesIO(b" " * 124 + raw[:4] + raw[8:]))
    reader.initialize_read()
    reader.mat_stream.seek(128)
    header, _ = reader.read_var_header()
    top = reader.read_var_array(header, process=False)
    return top["MCOS"][0, 0]["_ObjectMetadata"][0].ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mat", help="run_side001In10S3_0_005w_red200.mat of the authors")
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()

    m = loadmat(args.mat, variable_names=["X_0T", "X_1T", "U_full"])
    X, Xn, Uu = m["X_0T"].T, m["X_1T"].T, m["U_full"].T
    props = object_properties(args.mat)
    X0 = Zonotope(np.ones(5), 0.1 * np.eye(5))
    U = Zonotope(np.array([10.0]), np.array([[0.25]]))
    W = Zonotope(np.zeros(5), 0.005 * np.ones((5, 1)))
    M = consistent_models(X, W, Uu, Xn)
    N = consistent_models_constrained(X, W, Uu, Xn)
    slip = ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b)
    side = (np.eye(5), np.zeros((5, 6)), R_SIDE)
    models = {
        "Alg. 1": M,
        "Alg. 2": N,
        "Alg. 3": with_side_information(N, *side),
        "Alg. 2, sign of the code": slip,
        "Alg. 3, sign of the code": with_side_information(slip, *side),
    }
    A, B = discretise()
    AB = np.hstack([A, B])
    print("true [A_tr B_tr] in the set of models (authors' data):")
    for name, S in models.items():
        print(f"  {name}: {S.contains(AB)}")

    def theirs(i, constrained):
        Z = np.asarray(props[i], float)
        if not constrained:
            return Zonotope(Z[:, 0], Z[:, 1:])
        A, b = np.asarray(props[i - 2], float), np.asarray(props[i - 1], float).ravel()
        return ConstrainedZonotope(Z[:, 0], Z[:, 1:], A, b)

    ours = {"model": model_sets(A, B, X0, U, W, args.steps)}
    for name, S in models.items():
        ours[name] = reachable_sets(S, X0, U, W, args.steps, order=ORDER).sets
    where = {
        "model": AUTHORS_MODEL,
        "Alg. 1": AUTHORS_ALG1,
        "Alg. 2": AUTHORS_ALG2,
        "Alg. 3": AUTHORS_ALG3,
        "Alg. 2, sign of the code": AUTHORS_ALG2,
        "Alg. 3, sign of the code": AUTHORS_ALG3,
    }
    D = np.vstack([np.eye(5), -np.eye(5), np.random.default_rng(0).normal(size=(64, 5))])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    print("interval hulls on x1 | x2, ddma against the authors' saved sets")
    for name, idx in where.items():
        constrained = name[:6] in ("Alg. 2", "Alg. 3")
        worst, outside = 0.0, []
        for k in range(1, args.steps + 1):
            a = np.array(hull(ours[name][k]))[:, :2].T
            S = theirs(idx[k - 1], constrained)
            b = np.array(hull(S))[:, :2].T
            if worst_excess(ours["model"][k], S, D) > 1e-6:
                outside.append(k)
            worst = max(worst, float(np.abs(a - b).max()))
            print(f"  {name}, step {k}: {np.round(a, 4).tolist()} / {np.round(b, 4).tolist()}")
        print(
            f"  {name}: largest difference {worst:.1e}; model-based set inside the authors' set "
            f"(74 directions): {'fails at steps ' + str(outside) if outside else 'all steps'}"
        )


if __name__ == "__main__":
    main()
