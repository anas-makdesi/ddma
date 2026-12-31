"""Tests of ddma.methods.subspace_bisimulation on descriptor (DAE) systems (Megawati and van
der Schaft 2018, IJC; R-0087)."""

import numpy as np
import pytest
from scipy.linalg import null_space

from ddma.core import ContinuousTime, DiscreteTime, LinearDescriptorSystem
from ddma.core.geometry.sets import Box
from ddma.methods.subspace_bisimulation import (
    SubspaceRelation,
    bisimilar,
    check_relation,
    maximal_bisimulation,
    maximal_simulation,
    projected_abstraction,
    relation_guarantee,
    simulated_by,
    unconstrained_descriptor_system,
    unconstrained_system,
)


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def _krylov(M, A, B, k):
    Mi = np.linalg.inv(M)
    F, X, out = Mi @ A, Mi @ B, []
    for _ in range(k):
        out.append(X)
        X = F @ X
    return np.hstack(out)


def _index1_pair():
    # x1' = -x1 + u, 0 = x2 - x1, y = x2   and   x' = -x + u, y = x
    dae = unconstrained_descriptor_system(
        [[1, 0], [0, 0]], [[-1, 0], [-1, 1]], [[1], [0]], [[0, 1]], name="dae"
    )
    ode = unconstrained_system([[-1.0]], [[1.0]], [[1.0]], name="ode")
    return dae, ode


def test_example_1_empty_consistent_sets_no_bisimulation():
    # Megawati and van der Schaft 2018, Example 1: regular, equal transfer matrices, no
    # bisimulation relation because both consistent subsets are empty
    s1 = unconstrained_descriptor_system([[1, 0], [0, 0]], np.eye(2), [[0], [1]], [[1, 1]])
    s2 = unconstrained_descriptor_system([[0, 0], [0, 1]], np.eye(2), [[1], [0]], [[1, 1]])
    assert s1.is_regular() and s2.is_regular()
    for s in (0.3, 2.0, 5.0 + 1.0j):
        assert np.allclose(s1.transfer_matrix(s), s2.transfer_matrix(s))
    assert s1.consistent_basis() is None and s2.consistent_basis() is None
    assert maximal_bisimulation(s1, s2) is None
    assert maximal_simulation(s1, s2) is None
    assert not bisimilar(s1, s2) and not simulated_by(s1, s2)
    chk = check_relation(np.eye(4), s1, s2)
    assert not chk.holds and chk.failed()[0] == "consistent"


def test_index_one_dae_is_bisimilar_to_its_ode():
    dae, ode = _index1_pair()
    R = maximal_bisimulation(dae, ode)
    assert R is not None and R.dim == 1
    assert R.contains([1.0, 1.0], [1.0])
    assert not R.contains([1.0, 0.0], [1.0])  # an inconsistent state is not related
    assert R.left_dim == 1  # pi_1(R) = V_1* (a line), not all of R^2
    assert bisimilar(dae, ode) and bisimilar(ode, dae)
    g = relation_guarantee(R, dae, ode)
    assert g.results == ("R-0086", "R-0087")
    assert "eq. (30)" in g.sources[0].location


def test_identity_descriptor_matches_the_ordinary_answer(rng):
    A, B, C, E = (rng.normal(size=s) for s in ((3, 3), (3, 1), (1, 3), (3, 1)))
    T = rng.normal(size=(3, 3))
    Ti = np.linalg.inv(T)
    o1 = unconstrained_system(A, B, C, E)
    o2 = unconstrained_system(T @ A @ Ti, T @ B, C @ Ti, T @ E)
    d1 = unconstrained_descriptor_system(np.eye(3), A, B, C, E)
    d2 = unconstrained_descriptor_system(np.eye(3), T @ A @ Ti, T @ B, C @ Ti, T @ E)
    Ro, Rd, Rm = (
        maximal_bisimulation(o1, o2),
        maximal_bisimulation(d1, d2),
        maximal_bisimulation(d1, o2),
    )
    assert Ro.includes(Rd) and Rd.includes(Ro) and Ro.includes(Rm) and Rm.includes(Ro)


def test_disturbance_eliminated_form_has_the_same_relations(rng):
    # Sec. 3.2, eqs. (45)-(49): x' = A x + B u + G d and G^perp x' = G^perp (A x + B u) have
    # the same bisimulation relations
    A, B, C, G = (rng.normal(size=s) for s in ((3, 3), (3, 1), (1, 3), (3, 1)))
    T = rng.normal(size=(3, 3))
    Ti = np.linalg.inv(T)
    A2, B2, C2, G2 = T @ A @ Ti, T @ B, C @ Ti, T @ G

    def perp(X):
        return null_space(X.T).T

    o1, o2 = unconstrained_system(A, B, C, G), unconstrained_system(A2, B2, C2, G2)
    P1, P2 = perp(G), perp(G2)
    d1 = unconstrained_descriptor_system(P1, P1 @ A, P1 @ B, C)
    d2 = unconstrained_descriptor_system(P2, P2 @ A2, P2 @ B2, C2)
    Ro, Rd = maximal_bisimulation(o1, o2), maximal_bisimulation(d1, d2)
    assert Ro.includes(Rd) and Rd.includes(Ro)
    assert check_relation(Ro, d1, d2).holds and check_relation(Rd, o1, o2).holds
    assert bisimilar(d1, o2) and bisimilar(o1, d2)


def test_theorem_5_invertible_descriptor_matrices(rng):
    A, B, C, M1 = (rng.normal(size=s) for s in ((3, 3), (3, 1), (1, 3), (3, 3)))
    S, T = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    M2, A2, B2, C2 = S @ M1 @ T, S @ A @ T, S @ B, C @ T
    s1 = unconstrained_descriptor_system(M1, A, B, C)
    s2 = unconstrained_descriptor_system(M2, A2, B2, C2)
    assert np.allclose(s1.transfer_matrix(0.7), s2.transfer_matrix(0.7))
    Z = np.vstack([_krylov(M1, A, B, 3), _krylov(M2, A2, B2, 3)])  # eq. (55), corrected
    assert check_relation(Z, s1, s2).holds
    assert maximal_bisimulation(s1, s2).includes(SubspaceRelation.from_spanning(Z, 3, 3))
    # eq. (55) as printed (E_2^{-1} A_1 in the second row) is not a relation in general
    Mi = np.linalg.inv(M2)
    row2 = np.hstack([Mi @ B2, Mi @ A @ Mi @ B2, Mi @ A2 @ Mi @ A2 @ Mi @ B2])
    assert not check_relation(np.vstack([_krylov(M1, A, B, 3), row2]), s1, s2).holds
    # a different transfer matrix: no relation
    s3 = unconstrained_descriptor_system(M1, A + np.eye(3), B, C)
    assert maximal_bisimulation(s1, s3) is None


def test_free_algebraic_variable_and_output():
    # one equation in two unknowns: x1' = u, x2 free
    d = unconstrained_descriptor_system([[1, 0]], [[0, 0]], [[1]], [[1, 0]])
    o = unconstrained_system([[0.0]], [[1.0]], [[1.0]])
    assert bisimilar(d, o)
    # the free x2 reaches the output: the ODE is simulated by the DAE, not conversely
    d2 = unconstrained_descriptor_system([[1, 0]], [[0, 0]], [[1]], [[1, 1]])
    assert not bisimilar(d2, o)
    assert simulated_by(o, d2) and not simulated_by(d2, o)


def test_simulation_both_ways_gives_the_bisimulation():
    # Prop. 7 on the index-1 pair
    dae, ode = _index1_pair()
    S, T, R = (
        maximal_simulation(dae, ode),
        maximal_simulation(ode, dae),
        maximal_bisimulation(dae, ode),
    )
    assert S.includes(R) and R.includes(S)
    assert R.includes(T.inverse()) and T.inverse().includes(R)


def test_abstraction_needs_the_graph_restricted_to_the_consistent_subspace():
    # x1' = -x1 + u, 0 = x2 - x1, y = x1 + x2 on z = x1 + x2 (ker H = ker C)
    s = unconstrained_descriptor_system([[1, 0], [0, 0]], [[-1, 0], [-1, 1]], [[1], [0]], [[1, 1]])
    H = np.array([[1.0, 1.0]])
    pa = projected_abstraction(s, H)
    assert isinstance(pa.system, LinearDescriptorSystem)
    assert pa.relation.dim == 1 and pa.relation.contains([1.0, 1.0], [2.0])
    assert check_relation(pa.relation, s, pa.system, one_sided=True).holds
    assert simulated_by(s, pa.system)
    # the whole graph {(x, Hx)}, as Sec. 5 states it, fails (b): it relates inconsistent states
    full = check_relation(SubspaceRelation.graph(H), s, pa.system, one_sided=True)
    assert not full.holds and full.failed() == ("b",)
    assert pa.guarantee.results == ("R-0086", "R-0087")


def test_abstraction_when_every_state_is_consistent(rng):
    # with V* = R^n the restricted graph is the whole graph
    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # 2 equations, 3 unknowns
    A, B = rng.normal(size=(2, 3)), rng.normal(size=(2, 1))
    C = np.array([[1.0, 1.0, 0.0]])
    s = unconstrained_descriptor_system(M, A, B, C)
    assert s.consistent_basis().shape == (3, 3)
    H = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pa = projected_abstraction(s, H)
    assert pa.relation.includes(SubspaceRelation.graph(H))
    assert simulated_by(s, pa.system)


def test_abstraction_refuses_empty_consistent_subspace_and_bad_maps():
    s = unconstrained_descriptor_system([[1, 0], [0, 0]], np.eye(2), [[0], [1]], [[1, 1]])
    with pytest.raises(ValueError, match="consistent subspace is empty"):
        projected_abstraction(s, [[1.0, 1.0]])
    dae, _ = _index1_pair()
    with pytest.raises(ValueError, match="ker C"):
        projected_abstraction(dae, [[1.0, 0.0]])
    with pytest.raises(ValueError, match="surjective"):
        projected_abstraction(dae, [[0.0, 1.0], [0.0, 2.0]])


def test_refuses_discrete_time_feedthrough_and_custom_output():
    _, ode = _index1_pair()
    free = Box([-np.inf] * 2, [np.inf] * 2)
    u = Box([-np.inf], [np.inf])
    dt = LinearDescriptorSystem(
        M=[[1, 0], [0, 0]], A=[[-1, 0], [-1, 1]], B=[[1], [0]], C=[[0, 1]],
        state_space=free, input_space=u, time=DiscreteTime(),
    )  # fmt: skip
    with pytest.raises(ValueError, match="continuous time"):
        maximal_bisimulation(dt, ode)
    ft = LinearDescriptorSystem(
        M=[[1, 0], [0, 0]], A=[[-1, 0], [-1, 1]], B=[[1], [0]], C=[[0, 1]], D=[[1.0]],
        state_space=free, input_space=u, time=ContinuousTime(),
    )  # fmt: skip
    with pytest.raises(ValueError, match="D = 0"):
        maximal_bisimulation(ft, ode)
    cm = LinearDescriptorSystem(
        M=[[1, 0], [0, 0]], A=[[-1, 0], [-1, 1]], B=[[1], [0]], C=[[0, 1]],
        state_space=free, input_space=u, time=ContinuousTime(), output_map=lambda x: x[..., :1],
    )  # fmt: skip
    with pytest.raises(ValueError, match="custom output map"):
        maximal_bisimulation(cm, ode)


def test_scaling_of_the_equations_does_not_change_the_answer():
    # every equation multiplied by its own number: same solutions, same answer (review of
    # PR 200: the stacked scale check used to refuse such pairs)
    dae, ode = _index1_pair()
    for S in (np.diag([1e3, 1e-3]), 1e-8 * np.eye(2)):
        scaled = unconstrained_descriptor_system(S @ dae.M, S @ dae.A, S @ dae.B, dae.C)
        assert bisimilar(scaled, ode) and bisimilar(scaled, dae)


def test_ill_conditioned_invertible_descriptor_matches_its_ode():
    # review of PR 200: with cond(M) ~ 1e3 the recursion used to lose the diagonal; the
    # prepared form (x = W x~, equations scaled to diag(I, 0)) keeps it
    rng = np.random.default_rng(2)
    for _ in range(100):
        M, A = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
        B, C = rng.normal(size=(4, 1)), rng.normal(size=(1, 4))
        s = unconstrained_descriptor_system(M, A, B, C)
        o = unconstrained_system(np.linalg.solve(M, A), np.linalg.solve(M, B), C)
        assert bisimilar(s, s) and bisimilar(s, o)


def test_ill_conditioned_singular_descriptor_is_bisimilar_to_itself():
    rng = np.random.default_rng(9)
    for _ in range(60):
        U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        W = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        M = U @ np.diag([1.0, 10 ** rng.uniform(-3.5, 0), 10 ** rng.uniform(-3.5, 0), 0.0]) @ W
        A, B, C = rng.normal(size=(4, 4)), M @ rng.normal(size=(4, 1)), rng.normal(size=(1, 4))
        s = unconstrained_descriptor_system(M, A, B, C)
        R = maximal_bisimulation(s, s)
        V = s.consistent_basis()
        assert R is not None and R.includes(SubspaceRelation(np.vstack([V, V]), 4, 4))
