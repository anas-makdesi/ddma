"""Megawati and van der Schaft, "Bisimulation equivalence of differential-algebraic systems",
International Journal of Control 91(1), 45-56, 2018 (preprint arXiv:1512.04689), Example 1,
recomputed with :class:`ddma.core.LinearDescriptorSystem` and
:mod:`ddma.methods.subspace_bisimulation` (roadmap M5.11, theory register R-0087).

Example 1 (Sec. 4) compares two systems with two states and one input:

* system 1: :math:`M_1 = \\mathrm{diag}(1, 0)`, :math:`A_1 = I`, :math:`B_1 = (0, 1)^\\top`,
  :math:`C_1 = (1\\; 1)`;
* system 2: :math:`M_2 = \\mathrm{diag}(0, 1)`, :math:`A_2 = I`, :math:`B_2 = (1, 0)^\\top`,
  :math:`C_2 = (1\\; 1)`

(the paper writes :math:`E` for :math:`M`). The paper states that both pencils are regular,
that both transfer matrices are equal, and that no bisimulation relation exists because the
consistent subsets of both systems are empty. ddma recomputes the first three facts: the
consistent subspaces (eq. (2)), regularity (Def. 3) and the transfer matrices (here
:math:`-1` at every :math:`s` that is not a pole), and the last one with the largest
bisimulation relation of Thm. 2 / Algorithm 1 (:func:`maximal_bisimulation`: none).

The paper has no other numerical example. The script also checks its other claims on
constructed systems:

2. Thm. 5 with invertible descriptor matrices: equal transfer matrices give the bisimulation
   relation of eq. (55), read with :math:`E_2^{-1} A_2` in the second row (the printed
   :math:`E_2^{-1} A_1` is a typo; that version fails the conditions on this example).
3. Sec. 3.2 (eqs. (45)-(49)): :math:`\\dot x = A x + B u + G d` and the descriptor system
   :math:`G^\\perp \\dot x = G^\\perp (A x + B u)` without the disturbance have the same
   largest bisimulation relation with a similar system.
4. An index-1 DAE (:math:`\\dot x_1 = -x_1 + u`, :math:`0 = x_2 - x_1`, :math:`y = x_2`) is
   bisimilar to :math:`\\dot x = -x + u`, :math:`y = x` (Def. 2: the relation projects onto
   the consistent line, not onto :math:`\\mathbb{R}^2`).
5. Sec. 5 (abstraction, eq. (63)) on a DAE whose consistent subspace is a line: the graph
   restricted to :math:`\\mathcal{V}^*` is a simulation relation; the whole graph, as the
   paper states it, fails condition (b) (R-0087 step 2).

Run: ``python reproductions/ijc2018_megawati.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import null_space

from ddma.core import Box, ContinuousTime, LinearDescriptorSystem
from ddma.methods.subspace_bisimulation import (
    SubspaceRelation,
    bisimilar,
    check_relation,
    maximal_bisimulation,
    projected_abstraction,
    relation_guarantee,
    simulated_by,
    unconstrained_descriptor_system,
    unconstrained_system,
)

S_POINTS = (2.0, -3.0 + 1.0j, 0.5j)


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def systems():
    """The two systems of Example 1 as LinearDescriptorSystem records."""
    common = dict(A=np.eye(2), C=[[1.0, 1.0]], state_space=_free(2), input_space=_free(1))
    s1 = LinearDescriptorSystem(
        M=np.diag([1.0, 0.0]), B=[[0.0], [1.0]], time=ContinuousTime(), name="system 1", **common
    )
    s2 = LinearDescriptorSystem(
        M=np.diag([0.0, 1.0]), B=[[1.0], [0.0]], time=ContinuousTime(), name="system 2", **common
    )
    return s1, s2


def example_1() -> dict:
    """Consistent subspaces, regularity and transfer matrices of the two systems."""
    s1, s2 = systems()
    return {
        "bisimulation": maximal_bisimulation(s1, s2),
        "consistent_empty": [s.consistent_basis() is None for s in (s1, s2)],
        "regular": [s.is_regular() for s in (s1, s2)],
        "transfer": np.array(
            [[complex(s.transfer_matrix(p)[0, 0]) for p in S_POINTS] for s in (s1, s2)]
        ),
    }


def krylov(M, A, B, k):
    Mi = np.linalg.inv(M)
    F, X, out = Mi @ A, Mi @ B, []
    for _ in range(k):
        out.append(X)
        X = F @ X
    return np.hstack(out)


def other_claims():
    """Thm. 5, Sec. 3.2, an index-1 DAE and the abstraction of Sec. 5 on constructed systems."""
    # 2. Thm. 5 with invertible descriptor matrices
    M1 = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    A1 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, -2.0, -3.0]])
    B1 = np.array([[0.0], [0.0], [1.0]])
    C1 = np.array([[1.0, 0.0, 0.0]])
    S = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    T = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    M2, A2, B2, C2 = S @ M1 @ T, S @ A1 @ T, S @ B1, C1 @ T
    t1 = unconstrained_descriptor_system(M1, A1, B1, C1, name="Sigma_a")
    t2 = unconstrained_descriptor_system(M2, A2, B2, C2, name="Sigma_b")
    eqG = all(np.allclose(t1.transfer_matrix(s), t2.transfer_matrix(s)) for s in (0.5, 2.0, 1j))
    Z = np.vstack([krylov(M1, A1, B1, 3), krylov(M2, A2, B2, 3)])
    Mi = np.linalg.inv(M2)
    printed = np.vstack(
        [
            krylov(M1, A1, B1, 3),
            np.hstack([Mi @ B2, Mi @ A1 @ Mi @ B2, Mi @ A2 @ Mi @ A2 @ Mi @ B2]),
        ]
    )
    R55 = SubspaceRelation.from_spanning(Z, 3, 3)
    Rmax = maximal_bisimulation(t1, t2)
    print("2. Thm. 5, invertible descriptor matrices (equivalent pair: S M T, S A T, S B, C T)")
    print(f"  transfer matrices equal: {eqG}")
    print(
        f"  eq. (55) with E_2^-1 A_2: dim {R55.dim}, bisimulation: "
        f"{check_relation(R55, t1, t2).holds}; inside the largest (dim {Rmax.dim}): "
        f"{Rmax.includes(R55)}"
    )
    print(f"  eq. (55) as printed (E_2^-1 A_1): fails {check_relation(printed, t1, t2).failed()}")
    print(f"  bisimilar: {bisimilar(t1, t2)}; guarantee: {relation_guarantee(Rmax, t1, t2).status}")

    # 3. Sec. 3.2: disturbance eliminated by an annihilator
    A = np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [1.0, 0.0, -3.0]])
    B = np.array([[1.0], [0.0], [1.0]])
    C = np.array([[1.0, 1.0, 0.0]])
    G = np.array([[0.0], [1.0], [1.0]])
    Ti = np.linalg.inv(T)
    A2, B2, C2, G2 = T @ A @ Ti, T @ B, C @ Ti, T @ G
    o1, o2 = unconstrained_system(A, B, C, G), unconstrained_system(A2, B2, C2, G2)
    P1, P2 = null_space(G.T).T, null_space(G2.T).T
    d1 = unconstrained_descriptor_system(P1, P1 @ A, P1 @ B, C)
    d2 = unconstrained_descriptor_system(P2, P2 @ A2, P2 @ B2, C2)
    Ro, Rd = maximal_bisimulation(o1, o2), maximal_bisimulation(d1, d2)
    print("3. Sec. 3.2: x' = A x + B u + G d against G^perp x' = G^perp (A x + B u)")
    print(
        f"  largest bisimulation dims: with d {Ro.dim}, eliminated {Rd.dim}; equal: "
        f"{Ro.includes(Rd) and Rd.includes(Ro)}; mixed pair bisimilar: {bisimilar(o1, d2)}"
    )

    # 4. index-1 DAE against its ODE
    dae = unconstrained_descriptor_system(
        [[1, 0], [0, 0]], [[-1, 0], [-1, 1]], [[1], [0]], [[0, 1]], name="dae"
    )
    ode = unconstrained_system([[-1.0]], [[1.0]], [[1.0]], name="ode")
    R = maximal_bisimulation(dae, ode)
    print("4. Index-1 DAE x1' = -x1 + u, 0 = x2 - x1, y = x2 against x' = -x + u, y = x")
    print(
        f"  largest bisimulation dim {R.dim}, projection onto the DAE dim {R.left_dim} "
        f"(= dim V* {dae.consistent_basis().shape[1]}); bisimilar: {bisimilar(dae, ode)}"
    )

    # 5. Sec. 5 abstraction, V* a line
    s = unconstrained_descriptor_system(
        [[1, 0], [0, 0]], [[-1, 0], [-1, 1]], [[1], [0]], [[1, 1]], name="dae2"
    )
    H = np.array([[1.0, 1.0]])
    pa = projected_abstraction(s, H)
    full = check_relation(SubspaceRelation.graph(H), s, pa.system, one_sided=True)
    print("5. Sec. 5 abstraction on z = x1 + x2 of x1' = -x1 + u, 0 = x2 - x1, y = x1 + x2")
    print(
        f"  abstraction: {pa.system.n_eq} equations, {pa.system.n_x} unknown, "
        f"{pa.system.n_w} disturbance columns"
    )
    print(
        f"  graph restricted to V*: simulation "
        f"{check_relation(pa.relation, s, pa.system, one_sided=True).holds}; "
        f"simulated_by: {simulated_by(s, pa.system)}"
    )
    print(f"  whole graph (as printed): fails {full.failed()}")


def main():
    out = example_1()
    print("Megawati and van der Schaft 2018, Example 1")
    for i in range(2):
        g = ", ".join(f"{z.real:.6f}" for z in out["transfer"][i])
        imag = float(np.max(np.abs(out["transfer"][i].imag)))
        print(
            f"system {i + 1}: consistent subspace empty = {out['consistent_empty'][i]}, "
            f"regular = {out['regular'][i]}, transfer matrix at s = 2, -3+1j, 0.5j: {g} "
            f"(imaginary parts below 1e-12: {imag < 1e-12})"
        )
    same = bool(np.allclose(out["transfer"][0], out["transfer"][1]))
    print(f"equal transfer matrices: {same}")
    print(f"largest bisimulation relation (Thm. 2, Algorithm 1): {out['bisimulation']}")
    print(
        "paper: both regular, equal transfer matrices, both consistent subsets empty, "
        "no bisimulation relation"
    )
    other_claims()


if __name__ == "__main__":
    main()
