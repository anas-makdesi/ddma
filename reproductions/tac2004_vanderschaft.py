"""Bisimulation of continuous-time linear systems (van der Schaft 2004), as restated in
Megawati and van der Schaft 2018 with the descriptor matrices equal to the identity.

What this script checks (quick tier, a fraction of a second):

1. Thm. 5 of Megawati and van der Schaft 2018 (E_i = I): two systems with equal transfer
   matrices are bisimilar through the span of the stacked columns [B; A B; A^2 B; ...]
   (eq. (55)); here a minimal system and a non-minimal realization of it.
2. Different transfer matrices: no bisimulation relation (Thm. 4: a bisimulation forces
   equal transfer matrices).
3. Non-determinism (disturbances): x' = w, y = x and x' = 0, y = x. The second is
   simulated by the first, not conversely; no bisimulation.
4. Prop. 7: when each system simulates the other, the largest simulation relations and the
   largest bisimulation relation coincide.
5. Sec. 5 (abstraction by a linear map), in the explicit form of ddma: the graph of H is a
   simulation relation.

The examples of van der Schaft 2004 itself are NOT reproduced yet: the paper's open copies
are on hosts this environment cannot reach (docs/REPRODUCTION.md, "Not yet reproduced").
"""

import numpy as np

from ddma.methods.subspace_bisimulation import (
    SubspaceRelation,
    bisimilar,
    check_relation,
    maximal_bisimulation,
    maximal_simulation,
    projected_abstraction,
    relation_guarantee,
    simulated_by,
    unconstrained_system,
)


def markov(A, B, C, k):
    out, M = [], B
    for _ in range(k):
        out.append(C @ M)
        M = A @ M
    return np.concatenate(out, axis=1)


def main():
    # 1. a minimal system and a non-minimal realization with the same transfer matrix
    A1 = np.array([[0.0, 1.0], [-2.0, -3.0]])
    B1 = np.array([[0.0], [1.0]])
    C1 = np.array([[1.0, 0.0]])
    A2 = np.block([[A1, np.zeros((2, 1))], [np.array([[1.0, 1.0]]), np.array([[-1.0]])]])
    B2 = np.vstack([B1, [[0.0]]])
    C2 = np.hstack([C1, [[0.0]]])
    s1 = unconstrained_system(A1, B1, C1, name="Sigma1")
    s2 = unconstrained_system(A2, B2, C2, name="Sigma2")
    same = np.allclose(markov(A1, B1, C1, 6), markov(A2, B2, C2, 6))
    Z = np.hstack(
        [np.vstack([np.linalg.matrix_power(A1, k) @ B1, np.linalg.matrix_power(A2, k) @ B2])
         for k in range(3)]
    )  # fmt: skip
    reach = SubspaceRelation.from_spanning(Z, 2, 3)
    R = maximal_bisimulation(s1, s2)
    print("1. Equal transfer matrices (minimal 2-state vs non-minimal 3-state realization)")
    print(f"  Markov parameters equal: {same}")
    print(
        f"  span of [B; AB; A^2 B] (eq. (55)): dim {reach.dim}, "
        f"bisimulation: {check_relation(reach, s1, s2).holds}"
    )
    print(
        f"  largest bisimulation: dim {R.dim}, projections {R.left_dim}/{R.n1} and "
        f"{R.right_dim}/{R.n2}, contains eq. (55): {R.includes(reach)}"
    )
    print(
        f"  bisimilar (Def. 2): {bisimilar(s1, s2)}; "
        f"guarantee: {relation_guarantee(R, s1, s2).status}"
    )

    # 2. a different transfer matrix
    s3 = unconstrained_system(np.array([[0.0, 1.0], [-2.0, -4.0]]), B1, C1, name="Sigma3")
    print("2. Different transfer matrices")
    print(f"  largest bisimulation: {maximal_bisimulation(s1, s3)}")

    # 3. non-determinism in the output
    free = unconstrained_system([[0.0]], np.zeros((1, 0)), [[1.0]], E=[[1.0]])
    still = unconstrained_system([[0.0]], np.zeros((1, 0)), [[1.0]])
    print("3. x' = w, y = x  against  x' = 0, y = x")
    print(
        f"  bisimulation: {maximal_bisimulation(free, still)}; "
        f"still simulated by free: {simulated_by(still, free)}; "
        f"free simulated by still: {simulated_by(free, still)}"
    )
    print(
        f"  diagonal fails condition(s): "
        f"{check_relation(np.array([[1.0], [1.0]]), free, still).failed()}"
    )

    # 4. simulation both ways (with a disturbance)
    E = np.array([[1.0], [0.0]])
    T = np.array([[1.0, 1.0], [0.0, 2.0]])
    Ti = np.linalg.inv(T)
    d1 = unconstrained_system(A1, B1, C1, E)
    d2 = unconstrained_system(T @ A1 @ Ti, T @ B1, C1 @ Ti, T @ E)
    S, Tm, Rb = maximal_simulation(d1, d2), maximal_simulation(d2, d1), maximal_bisimulation(d1, d2)
    eq = S.includes(Tm.inverse()) and Tm.inverse().includes(S)
    eq = eq and S.includes(Rb) and Rb.includes(S)
    print("4. Prop. 7 on a pair with a disturbance (similar systems)")
    print(f"  dims: S_max {S.dim}, T_max {Tm.dim}, R_max {Rb.dim}; S_max = T_max^-1 = R_max: {eq}")

    # 5. abstraction by z = Hx
    A4 = np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [1.0, 0.0, -3.0]])
    B4 = np.array([[1.0], [0.0], [1.0]])
    C4 = np.array([[1.0, 1.0, 0.0]])
    s4 = unconstrained_system(A4, B4, C4, name="Sigma4")
    pa = projected_abstraction(s4, np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    print("5. Abstraction on z = Hx (H = [[1, 1, 0], [0, 0, 1]])")
    print(
        f"  abstract states {pa.system.n_x}, disturbance columns {pa.system.n_w}; "
        f"graph of H is a simulation: "
        f"{check_relation(pa.relation, s4, pa.system, one_sided=True).holds}; "
        f"bisimilar: {bisimilar(s4, pa.system)}"
    )


if __name__ == "__main__":
    main()
