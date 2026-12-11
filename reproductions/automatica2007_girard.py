"""Girard and Pappas, "Approximate bisimulation relations for constrained linear systems",
Automatica 43(8), 2007 (read as the preprint in Anas's Zotero; section numbers of the
preprint), and the continuous examples of Girard and Pappas, "Approximation metrics for
discrete and continuous systems", IEEE TAC 52(5), 2007 (preprint numbering), recomputed
with ``ddma.methods.approximate_bisimulation``.

1. **Example 3.4** (Automatica). The bisimulation function
   V = sqrt((z1 - x)^2 + (z2 - z3 - x)^2) is checked (rate 0: (4.5)-(4.7) of Thm. 4.2;
   Delta_1 is unstable, so ddma's own search does not apply) and the initial-state game of
   Thm. 2.9 is solved on I1 = {6 <= z1 <= 8, -3 <= z2 <= -2, -1 <= z1 - z2 + z3 <= 1}
   (the printed "-2 <= z2 <= -3" is empty; read as -3 <= z2 <= -2). The two sides of the
   game are 1/sqrt(2) and 1/2, as the paper computes, but the paper then states the precision
   delta = 1/2, which does not follow from Thm. 2.9 with this V: the theorem gives the
   maximum, 1/sqrt(2) (literature erratum, minor).
2. **Example 4.7** (Automatica): M = C^T C, lambda = 1 gives alpha = 1, i.e.
   V = max(|x1 - x2|, 1), as printed; ddma's search over rates gives 1.005 (its rates
   stay strictly inside the admissible interval).
3. **Example 8.1** (TAC): the paper proves precision 1 with the non-quadratic function
   |x1 - y1 - z1| + |y1 + z1 - x2|. ddma's truncated quadratic functions (Lyapunov and SDP
   variants) give slightly more (printed), and the reach-set bound [-2, 6] follows the same way.
4. **Sec. 6.2, heat rod** (Automatica): 101 interior nodes (h = 1/102), heat source at x = 1/3
   with u in [1, 1.1], output T(2/3). The paper does not print the diffusivity: alpha = 0.01
   is inferred (steady output 1/(9 alpha) u = 11.1-12.2, the level of its Fig. 2). Projection
   on the 10 and 20 modes with the largest input-output weight (ddma's reading of the
   heuristic of Sec. 5), Lyapunov variant: precisions 1.28 and 0.322 against the reported
   1.27 and 0.32.
5. **Sec. 6.1, ten-dimensional system** (Automatica): the paper's projections (ASILIS
   heuristic) are not printed. ddma tries every invariant subspace of dimension 5 and 7
   (spectral projection along the other modes), Lyapunov variant, and prints the best,
   then the SDP variant on that subspace; the reported 2.016 (SDP) / 4.636 (Lyapunov) at
   dimension 5 and 0.359 / 4.072 at dimension 7 cannot be matched without the paper's H.

Run: ``python reproductions/automatica2007_girard.py [--quick]`` (``--quick`` skips the SDP
runs of item 5).
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

from ddma.core import Box, ContinuousTime, LinearSystem
from ddma.methods.approximate_bisimulation import (
    approximate_bisimulation,
    bisimulation_function,
    initial_precision,
    projection_bisimulation,
    spectral_projection,
)
from ddma.numerics.certificates import QuadraticCertificate, sdp_available


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def system(A, B, C, U, X0):
    """A continuous-time :class:`ddma.core.LinearSystem` with inputs in ``U`` and initial
    states in ``X0``."""
    A = np.atleast_2d(np.asarray(A, float))
    return LinearSystem(
        A=A,
        B=np.atleast_2d(np.asarray(B, float)),
        C=np.atleast_2d(np.asarray(C, float)),
        state_space=_free(A.shape[0]),
        input_space=U,
        initial=X0,
        time=ContinuousTime(),
    )


# ----------------------------------------------------------------------------- Example 3.4


def example_3_4():
    """Example 3.4 in the coordinates q = (z1, z2, w), w = z1 - z2 + z3 (I1 is then a box)."""
    T = np.array([[1, 0, 0], [0, 1, 0], [-1, 1, 1.0]])  # z = T q
    Ti = np.linalg.inv(T)
    A1 = np.array([[-8, 7, -7], [3, 1, 4], [2, 3, 2.0]])
    B1 = np.array([[1, 0], [0, 1], [-1, 1.0]])
    s1 = system(
        Ti @ A1 @ T, Ti @ B1, np.array([[1, 0, 0.0]]) @ T,
        Box([-1, 0], [1, 2]), Box([6, -3, -1], [8, -2, 1]),
    )  # fmt: skip
    s2 = system([[-1]], [[1]], [[1]], Box([-1], [1]), Box([5.5], [8.5]))
    R = np.array([[1, 0, 0, -1], [0, 1, -1, -1.0]])  # V = |R (z, x)|
    G = np.block([[T, np.zeros((3, 1))], [np.zeros((1, 3)), np.eye(1)]])
    M = G.T @ R.T @ R @ G
    bf = bisimulation_function(
        s1, s2, certificate=QuadraticCertificate(M, 0.0, "continuous", "given", (0.0, 0.0))
    )
    from ddma.methods.approximate_bisimulation import _box, _min_point_box, _mnorm, _vertices

    L = bf.certificate.factor()
    X1, X2 = _box(s1.initial, "X1"), _box(s2.initial, "X2")
    side1 = max(
        _mnorm(M, np.r_[x, _min_point_box(L[:, 3:], L[:, :3] @ x, X2)]) for x in _vertices(X1)
    )
    side2 = max(
        _mnorm(M, np.r_[_min_point_box(L[:, :3], L[:, 3:] @ x, X1), x]) for x in _vertices(X2)
    )
    beta, _ = initial_precision(bf, X1, X2)
    return {"alpha": bf.alpha, "side1": side1, "side2": side2, "delta": max(bf.alpha, beta)}


# ----------------------------------------------------------------------------- Example 4.7


def example_4_7():
    """Example 4.7: the printed M = C^T C at lambda = 1, and ddma's search."""
    s1 = system([[-1]], [[1]], [[1]], Box([-1], [1]), Box([0], [0]))
    s2 = system([[-1]], np.zeros((1, 1)), [[1]], Box([0], [0]), Box([0], [0]))
    M = np.array([[1, -1], [-1, 1.0]])
    bf = bisimulation_function(
        s1, s2, certificate=QuadraticCertificate(M, 1.0, "continuous", "given", (0.0, 0.0))
    )
    ab = approximate_bisimulation(s1, s2)
    return {"alpha_printed_M": bf.alpha, "delta_search": ab.delta}


# ----------------------------------------------------------------------------- TAC Example 8.1


def example_8_1(methods=("lyapunov", "sdp")):
    """TAC Example 8.1 in the coordinates q = (a, y1, z1), a = x1 - y1 - z1."""
    A1 = np.array([[-2, 1, 1], [-1, 0, 1], [1, -1, -2.0]])
    T = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1.0]])  # (x1, y1, z1) = T q
    Ti = np.linalg.inv(T)
    s1 = system(
        Ti @ A1 @ T, Ti @ np.array([[1], [1], [0.0]]), np.array([[1, 0, 0.0]]) @ T,
        Box([-1], [1]), Box([-1, 8, -6], [1, 9, -4]),
    )  # fmt: skip
    s2 = system([[-1]], [[1]], [[1]], Box([-1], [1]), Box([2], [5]))
    out = {}
    for m in methods:
        if m == "sdp" and not sdp_available():
            continue
        out[m] = approximate_bisimulation(s1, s2, method=m).delta
    return out


# ----------------------------------------------------------------------------- Sec. 6.2


def heat_rod(n=101, diffusivity=0.01):
    """The heat-rod system of Sec. 6.2 (finite differences, ``n`` interior nodes)."""
    h = 1.0 / (n + 1)
    A = (
        diffusivity
        / h**2
        * (np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1))
    )
    B = np.zeros((n, 1))
    B[round(1 / (3 * h)) - 1] = 1.0 / h  # x = 1/3 is node 34 of 101
    C = np.zeros((1, n))
    C[0, round(2 / (3 * h)) - 1] = 1.0  # x = 2/3 is node 68
    return system(A, B, C, Box([1.0], [1.1]), Box(np.zeros(n), np.zeros(n)))


def heat_precisions(orders=(10, 20)):
    """Precisions of the projections of the heat rod (modal heuristic, Lyapunov)."""
    s = heat_rod()
    margin = -np.max(np.linalg.eigvalsh(s.A))
    rates = list(margin * np.r_[np.linspace(0.05, 0.95, 10), 0.97, 0.98, 0.99, 0.995])
    return {k: projection_bisimulation(s, k, basis="modal", rates=rates)[1].delta for k in orders}


# ----------------------------------------------------------------------------- Sec. 6.1


def ten_dim():
    """The ten-dimensional system of Sec. 6.1."""
    A = np.zeros((10, 10))
    A[0, :3] = [-0.1, 1, 1]
    A[1, [0, 1, 5]] = [-1, -0.1, 2]
    A[2, 2:4] = [-0.3, 1]
    A[3, 3:5] = [-0.1, -8]
    A[4, 3:5] = [8, -0.1]
    A[5, 5:8] = [-0.1, 1, 1]
    A[6, 5:7] = [-0.1, -0.1]
    A[7, 7:10] = [-0.6, -1, 1]
    A[8, 7:9] = [1, -0.6]
    A[9, 9] = -0.1
    B = np.zeros((10, 1))
    B[9] = 1
    C = np.zeros((2, 10))
    C[0, 0] = C[1, 1] = 1
    X0 = Box([9, 0, -0.1, -0.1, -2] + [-0.1] * 5, [10, 1, 0.1, 0.1, 1] + [0.1] * 5)
    return system(A, B, C, Box([-0.05], [0.05]), X0)


def _blocks(A):
    w = np.linalg.eigvals(A)
    out, seen = [], set()
    for i in range(len(w)):
        if i in seen:
            continue
        if abs(w[i].imag) > 1e-9:
            j = next(k for k in range(len(w)) if k != i and abs(w[k] - np.conj(w[i])) < 1e-9)
            out.append((i, j))
            seen |= {i, j}
        else:
            out.append((i,))
            seen.add(i)
    return w, out


def ten_dim_precisions(orders=(5, 7), sdp=True):
    """Best invariant subspace per order (Lyapunov), then the SDP variants on it."""
    s = ten_dim()
    w, blocks = _blocks(s.A)
    rates = list(np.linspace(0.002, 0.098, 13))
    out = {}
    for k in orders:
        best = None
        for r in range(1, len(blocks) + 1):
            for comb in itertools.combinations(blocks, r):
                if sum(map(len, comb)) != k:
                    continue
                modes = [i for b in comb for i in b]
                H = spectral_projection(s.A, modes)
                d = projection_bisimulation(s, basis=H, rates=rates)[1].delta
                if best is None or d < best[0]:
                    best = (d, modes, H)
        row = {"lyapunov": best[0], "modes": sorted(np.round(w[best[1]], 3), key=lambda z: z.real)}
        if sdp and sdp_available():
            for obj in (None, "precision"):
                ab = projection_bisimulation(
                    s, basis=best[2], method="sdp", objective=obj, rates=rates[::3]
                )[1]
                row["sdp_" + (obj or "trace")] = ab.delta
        out[k] = row
    return out


def main(quick: bool = False):
    """Print every item of the module docstring."""
    r = example_3_4()
    print("Example 3.4 (Automatica): given V checked (alpha = %.3g, rate 0)" % r["alpha"])
    print(
        "  game sides: sup_x1 inf_x2 V = %.4f (paper 1/sqrt(2) = 0.7071), "
        "sup_x2 inf_x1 V = %.4f (paper 1/2)" % (r["side1"], r["side2"])
    )
    print("  precision by Thm. 2.9 = %.4f (paper states 1/2, which does not follow)" % r["delta"])
    r = example_4_7()
    print(
        "Example 4.7 (Automatica): alpha with the printed M at lambda = 1: %.4f (paper 1); "
        "ddma search: %.4f" % (r["alpha_printed_M"], r["delta_search"])
    )
    r = example_8_1()
    print(
        "Example 8.1 (TAC): paper 1 (non-quadratic V); ddma truncated quadratic: "
        + ", ".join(f"{k} {v:.4f}" for k, v in r.items())
    )
    d = min(r.values())
    print(f"  reach set of T1 inside [{-1 - d:.3f}, {5 + d:.3f}] (paper [-2, 6])")
    r = heat_precisions()
    print(
        "Sec. 6.2 heat rod (alpha = 0.01 inferred): k = 10: %.3f (paper 1.27), "
        "k = 20: %.3f (paper 0.32)" % (r[10], r[20])
    )
    r = ten_dim_precisions(sdp=not quick)
    for k, row in r.items():
        rep = {5: "2.016 (SDP) / 4.636 (Lyapunov)", 7: "0.359 (SDP) / 4.072 (Lyapunov)"}[k]
        extra = "".join(f", {n} {v:.3f}" for n, v in row.items() if n.startswith("sdp"))
        print(
            f"Sec. 6.1 dimension {k}: best subspace (Lyapunov) {row['lyapunov']:.3f}{extra} "
            f"(paper {rep}; paper's H not printed)"
        )
        print("  modes kept: " + ", ".join(f"{z.real:g}{z.imag:+g}i" for z in row["modes"]))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
