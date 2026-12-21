"""Bisimulation of continuous-time linear systems (van der Schaft 2004, IEEE TAC 49(12)).

Read from the open copy in the University of Groningen repository (the author's 24-page
version marked "to appear"); numbers of theorems and equations are those of that copy.

Part A (quick tier, a fraction of a second) checks the results on constructed systems, in
the numbering of Megawati and van der Schaft 2018 (descriptor matrices equal to the
identity), which restates them:

1. Thm. 5 (vdS 2004: Thm. 6.3): equal transfer matrices give a bisimulation relation, the
   span of the stacked columns [B; A B; A^2 B; ...] (eq. (55)); a minimal system and a
   non-minimal realization of it.
2. Different transfer matrices: no bisimulation relation.
3. Non-determinism: x' = w, y = x against x' = 0, y = x; simulation one way only.
4. Prop. 7 (vdS 2004: Prop. 5.4): when each system simulates the other, the largest
   simulation relations and the largest bisimulation relation coincide.
5. Sec. 5 (vdS 2004: eqs. (45)-(49)): the graph of H is a simulation relation.

Part B reproduces what van der Schaft 2004 itself states:

6. Example 2.15: x1' = x2, x2' = d1, y1 = x1 and z' = d2, y2 = z have no bisimulation
   relation ("consider condition (14a)"). ddma additionally finds that the first is simulated
   by the second and not conversely (not stated in the paper).
7. Example 7.10, last sentence: with x1' = x2 + d1, x2' = d2, y = x1 the system is
   (linearly) bisimilar to z' = d, y = z, and reduces to it by bisimulation (Sec. 4).
8. Cor. 6.4: without disturbances the largest self-bisimulation factors out the
   unobservable subspace and leaves an observable system; Prop. 4.3: the reduction is
   bisimilar to the system and is minimal (its own largest self-bisimulation is the
   identity).
9. Thm. 6.3, eq. (54): a bisimulation relation exists iff the Markov parameters agree,
   and the largest one projects onto subspaces containing the reachable subspaces.
10. Remark 6.6, eq. (57): for bisimilar deterministic systems the largest relation is the
    kernel of the stacked [C1 A1^k, -C2 A2^k], k < max(n1, n2); with the second system
    observable it is the graph of W2^-1 W1. Cor. 6.5, eq. (56): with both observable it is
    the graph of the unique S with S A1 S^-1 = A2, S B1 = B2, C1 = C2 S.
11. Sec. 5 (text after eq. (49), via Thm. 4.2): the graph of H is a bisimulation relation
    iff ker H is controlled invariant (A ker H in ker H + im E).

Not reproduced (docs/REPRODUCTION.md, "Not yet reproduced"): Sec. 7 (nonlinear systems,
including the nonlinear system (71) of Example 7.10) and Thm. 4.4 (the reduced relation (40)
between two reduced systems).
"""

import numpy as np
from scipy.linalg import null_space

from ddma.methods.subspace_bisimulation import (
    SubspaceRelation,
    bisimilar,
    bisimulation_reduction,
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

    part_b()


def _same(R1, R2):
    return R1.includes(R2) and R2.includes(R1)


def obsv(A, C, k):
    return np.vstack([C @ np.linalg.matrix_power(A, j) for j in range(k)])


def part_b():
    no_u = np.zeros((2, 0))
    print("Part B: van der Schaft 2004 itself")

    # 6. Example 2.15
    ex1 = unconstrained_system([[0.0, 1.0], [0.0, 0.0]], no_u, [[1.0, 0.0]], E=[[0.0], [1.0]])
    ex2 = unconstrained_system([[0.0]], np.zeros((1, 0)), [[1.0]], E=[[1.0]])
    output_eq = SubspaceRelation.from_spanning(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), 2, 1)
    print("6. Example 2.15: x1' = x2, x2' = d1, y = x1  against  z' = d2, y = z")
    print(
        f"  largest bisimulation: {maximal_bisimulation(ex1, ex2)}; "
        f"{{y1 = y2}} fails condition(s) {check_relation(output_eq, ex1, ex2).failed()}"
    )
    print(
        f"  [ddma, not in the paper] first simulated by second: {simulated_by(ex1, ex2)}; "
        f"second by first: {simulated_by(ex2, ex1)}"
    )

    # 7. Example 7.10, linear variant
    lin = unconstrained_system([[0.0, 1.0], [0.0, 0.0]], no_u, [[1.0, 0.0]], E=np.eye(2))
    red = bisimulation_reduction(lin)
    print("7. Example 7.10 (linear variant): x1' = x2 + d1, x2' = d2, y = x1  against  z' = d")
    print(
        f"  bisimilar: {bisimilar(lin, ex2)}; "
        f"factored out: span {np.round(red.kernel.T, 6).tolist()}; "
        f"reduced states {red.system.n_x}, "
        f"reduced bisimilar to z' = d: {bisimilar(red.system, ex2)}"
    )

    # 8. Cor. 6.4 and Prop. 4.3: reduction of a deterministic non-minimal system
    A = np.array([[-1.0, 0.0, 0.0], [1.0, -2.0, 0.0], [0.0, 1.0, -3.0]])
    B = np.array([[1.0], [0.0], [0.0]])
    C = np.array([[1.0, 0.0, 0.0]])  # x2, x3 unobservable
    T = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    Ti = np.linalg.inv(T)
    TA = T @ A @ Ti
    TA[np.abs(TA) < 1e-12] = 0.0  # structural zeros (round-off would be refused)
    s = unconstrained_system(TA, T @ B, C @ Ti, name="Sigma5")
    red = bisimulation_reduction(s)
    Ob = obsv(s.A, s.C, 3)
    unobs = SubspaceRelation.from_spanning(red.kernel, 3, 0)
    kal = SubspaceRelation.from_spanning(null_space(Ob, rcond=1e-10), 3, 0)
    rs = red.system
    rank_obs = np.linalg.matrix_rank(obsv(rs.A, rs.C, rs.n_x))
    self_r = maximal_bisimulation(rs, rs)
    ident = SubspaceRelation.graph(np.eye(rs.n_x))
    print(
        "8. Cor. 6.4, Prop. 4.3: reduction of a 3-state system with a 2-dim unobservable subspace"
    )
    print(
        f"  factored out = unobservable subspace: {_same(unobs, kal)} (dim {red.kernel.shape[1]}); "
        f"reduced states {rs.n_x}, observable: {rank_obs == rs.n_x}; bisimilar: {bisimilar(s, rs)}"
    )
    print(
        f"  transfer function kept: "
        f"{np.allclose(markov(s.A, s.B, s.C, 6), markov(rs.A, rs.B, rs.C, 6))}; "
        f"largest self-bisimulation of the reduction = identity: {_same(self_r, ident)}"
    )

    # 9. Thm. 6.3, eq. (54): an uncontrollable pair with equal transfer matrices
    A1 = np.array([[-1.0, 0.0], [0.0, -2.0]])
    B1 = np.array([[1.0], [0.0]])  # x2 not reachable
    C1 = np.array([[1.0, 1.0]])
    s1 = unconstrained_system(A1, B1, C1)
    s2 = unconstrained_system([[-1.0]], [[1.0]], [[1.0]])
    R = maximal_bisimulation(s1, s2)

    def contains_reach(rows, A, B):
        P = R.basis[rows]
        reach = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(A.shape[0])])
        return bool(np.linalg.norm(reach - P @ np.linalg.lstsq(P, reach, rcond=None)[0]) < 1e-9)

    in1 = contains_reach(slice(0, 2), A1, B1)
    in2 = contains_reach(slice(2, 3), s2.A, s2.B)
    print("9. Thm. 6.3: equal Markov parameters, first system not controllable")
    print(
        f"  Markov equal: {np.allclose(markov(A1, B1, C1, 6), markov(s2.A, s2.B, s2.C, 6))}; "
        f"relation exists: {R is not None}; eq. (54) pi_i(R) contains Reach(Sigma_i): "
        f"{in1} and {in2}; bisimilar: {bisimilar(s1, s2)}"
    )

    # 10. Remark 6.6 (eq. (57)) and Cor. 6.5 (eq. (56))
    A1 = np.array([[0.0, 1.0], [-2.0, -3.0]])
    B1 = np.array([[0.0], [1.0]])
    C1 = np.array([[1.0, 0.0]])
    A2 = np.block([[A1, np.zeros((2, 2))], [np.array([[1.0, 0.0], [0.0, 1.0]]), -np.eye(2)]])
    B2 = np.vstack([B1, np.zeros((2, 1))])
    C2 = np.hstack([C1, np.zeros((1, 2))])
    m1 = unconstrained_system(A1, B1, C1)
    m2 = unconstrained_system(A2, B2, C2)  # 4 states, 2 unobservable
    R = maximal_bisimulation(m1, m2)
    n = 4
    stacked = np.hstack([obsv(A1, C1, n), -obsv(A2, C2, n)])
    eq57 = SubspaceRelation.from_spanning(null_space(stacked, rcond=1e-10), 2, 4)
    print("10. Remark 6.6, eq. (57): 2-state system against a 4-state non-minimal realization")
    print(
        f"  bisimilar: {bisimilar(m1, m2)}; "
        f"R* = eq. (57) with k < 4: {_same(R, eq57)} (dim {R.dim})"
    )
    Rr = maximal_bisimulation(m2, m1)  # now the second system (m1, n = 2 states) is observable
    W1, W2 = obsv(A2, C2, 2), obsv(A1, C1, 2)  # W2 invertible
    graph = SubspaceRelation.graph(np.linalg.solve(W2, W1))
    print(f"  second system observable: R* = graph of W2^-1 W1: {_same(Rr, graph)}")
    Tm = np.array([[2.0, 1.0], [1.0, 1.0]])
    o2 = unconstrained_system(Tm @ A1 @ np.linalg.inv(Tm), Tm @ B1, C1 @ np.linalg.inv(Tm))
    Ro = maximal_bisimulation(m1, o2)
    print(
        f"  both observable (Cor. 6.5): R* = graph of the unique S = T: "
        f"{_same(Ro, SubspaceRelation.graph(Tm))} (dim {Ro.dim})"
    )

    # 11. Sec. 5: graph of H is a bisimulation iff ker H is controlled invariant
    A = np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [1.0, 0.0, -3.0]])
    E = np.array([[0.0], [1.0], [0.0]])
    C = np.array([[1.0, 0.0, 0.0]])
    sys = unconstrained_system(A, np.zeros((3, 0)), C, E)
    print("11. Sec. 5: graph of H a bisimulation iff A ker H in ker H + im E")
    for label, H in (
        ("H = [[1, 0, 0], [0, 0, 1]] (ker H = im E)", np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])),
        ("H = [[1, 0, 0], [0, 1, 0]] (ker H = e3)", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
    ):
        K = null_space(H, rcond=1e-10)
        ci = np.linalg.matrix_rank(np.hstack([K, E, A @ K])) == np.linalg.matrix_rank(
            np.hstack([K, E])
        )
        pa = projected_abstraction(sys, H)
        bis = check_relation(pa.relation, sys, pa.system).holds
        print(f"  {label}: controlled invariant {ci}, graph a bisimulation {bis}")


if __name__ == "__main__":
    main()
