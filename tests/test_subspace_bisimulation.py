"""Tests of ddma.methods.subspace_bisimulation (van der Schaft 2004, as restated in Megawati
and van der Schaft 2018 with the descriptor matrices equal to the identity; R-0086)."""

import numpy as np
import pytest
from scipy.linalg import expm, null_space

from ddma.core import ContinuousTime, LinearSystem
from ddma.core.geometry.sets import Box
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

NO_U = np.zeros((1, 0))


def _random_system(rng, n=3, m=1, p=1):
    return rng.normal(size=(n, n)), rng.normal(size=(n, m)), rng.normal(size=(p, n))


def _markov(A, B, C, k):
    out, M = [], B
    for _ in range(k):
        out.append(C @ M)
        M = A @ M
    return np.concatenate(out, axis=1)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def test_similar_systems_are_bisimilar_and_graph_is_inside(rng):
    A, B, C = _random_system(rng)
    T = rng.normal(size=(3, 3))
    Ti = np.linalg.inv(T)
    s1 = unconstrained_system(A, B, C)
    s2 = unconstrained_system(T @ A @ Ti, T @ B, C @ Ti)
    R = maximal_bisimulation(s1, s2)
    assert R is not None and bisimilar(s1, s2)
    graph = SubspaceRelation.graph(T)
    assert check_relation(graph, s1, s2).holds
    assert R.includes(graph)


def test_deterministic_maximal_relation_is_unobservable_subspace_of_product(rng):
    # with no disturbances, (b) and (d) say: R is A_x-invariant and inside ker C_x, so the
    # largest such R is the unobservable subspace of (C_x, A_x) (Kalman)
    A1, B1, C1 = _random_system(rng)
    T = rng.normal(size=(3, 3))
    A2, B2, C2 = T @ A1 @ np.linalg.inv(T), T @ B1, C1 @ np.linalg.inv(T)
    s1, s2 = unconstrained_system(A1, B1, C1), unconstrained_system(A2, B2, C2)
    R = maximal_bisimulation(s1, s2)
    Ax = np.block([[A1, np.zeros((3, 3))], [np.zeros((3, 3)), A2]])
    Cx = np.hstack([C1, -C2])
    obs = np.vstack([Cx @ np.linalg.matrix_power(Ax, k) for k in range(6)])
    N = null_space(obs, rcond=1e-9)
    assert R.dim == N.shape[1] == 3
    assert R.includes(SubspaceRelation(N, 3, 3))


def test_equal_transfer_matrices_give_the_reachable_relation(rng):
    # Megawati and van der Schaft 2018, Thm. 5 with E_i = I: equal transfer matrices give the
    # bisimulation relation spanned by the stacked columns of [B, AB, A^2 B, ...] (eq. (55))
    A1, B1, C1 = _random_system(rng, n=2)
    A2 = np.block([[A1, np.zeros((2, 2))], [rng.normal(size=(2, 2)), -np.eye(2)]])
    B2 = np.vstack([B1, np.zeros((2, 1))])
    C2 = np.hstack([C1, np.zeros((1, 2))])  # a non-minimal realization: same transfer matrix
    assert np.allclose(_markov(A1, B1, C1, 6), _markov(A2, B2, C2, 6))
    s1, s2 = unconstrained_system(A1, B1, C1), unconstrained_system(A2, B2, C2)
    Z = np.hstack(
        [np.vstack([np.linalg.matrix_power(A1, k) @ B1, np.linalg.matrix_power(A2, k) @ B2])
         for k in range(4)]
    )  # fmt: skip
    reach = SubspaceRelation.from_spanning(Z, 2, 4)
    assert check_relation(reach, s1, s2).holds
    R = maximal_bisimulation(s1, s2)
    assert R.includes(reach)
    assert bisimilar(s1, s2)


def test_different_transfer_matrices_give_no_bisimulation(rng):
    A, B, C = _random_system(rng)
    s1 = unconstrained_system(A, B, C)
    s2 = unconstrained_system(A + 0.1 * np.eye(3), B, C)
    assert maximal_bisimulation(s1, s2) is None
    assert not bisimilar(s1, s2)
    assert not simulated_by(s1, s2)


def test_bisimilar_systems_have_equal_outputs_along_trajectories(rng):
    # Prop. 4 (bisimilar => same external behaviour), checked on a deterministic pair: from
    # related initial states the outputs agree under a piecewise-constant input
    A, B, C = _random_system(rng)
    A = A - 3 * np.eye(3)
    T = rng.normal(size=(3, 3))
    s1 = unconstrained_system(A, B, C)
    s2 = unconstrained_system(T @ A @ np.linalg.inv(T), T @ B, C @ np.linalg.inv(T))
    R = maximal_bisimulation(s1, s2)
    z = R.basis @ rng.normal(size=R.dim)
    x1, x2 = z[:3], z[3:]
    h = 0.05
    M1 = expm(np.block([[s1.A, s1.B], [np.zeros((1, 4))]]) * h)
    M2 = expm(np.block([[s2.A, s2.B], [np.zeros((1, 4))]]) * h)
    for _ in range(40):
        u = rng.normal(size=1)
        x1 = M1[:3, :3] @ x1 + M1[:3, 3:] @ u
        x2 = M2[:3, :3] @ x2 + M2[:3, 3:] @ u
        assert np.allclose(C @ x1, s2.C @ x2, atol=1e-8)
        assert R.contains(x1, x2, atol=1e-7)


def test_nondeterministic_output_is_not_bisimilar():
    # x' = w, y = x can move its output freely; x' = 0, y = x cannot follow
    free = unconstrained_system([[0.0]], NO_U, [[1.0]], E=[[1.0]])
    still = unconstrained_system([[0.0]], NO_U, [[1.0]])
    assert maximal_bisimulation(free, still) is None
    assert simulated_by(still, free)
    assert not simulated_by(free, still)
    chk = check_relation(np.array([[1.0], [1.0]]), free, still)
    assert chk.failed() == ("a",)


def test_hidden_nondeterminism_is_bisimilar_to_a_stable_state():
    # outputs zero in both: x' = w and x' = -x relate every pair
    s1 = unconstrained_system([[0.0]], NO_U, [[0.0]], E=[[1.0]])
    s2 = unconstrained_system([[-1.0]], NO_U, [[0.0]])
    R = maximal_bisimulation(s1, s2)
    assert R is not None and R.dim == 2 and bisimilar(s1, s2)


def test_simulation_both_ways_gives_the_bisimulation(rng):
    # Megawati and van der Schaft 2018, Prop. 7: S_max = (T_max)^-1 = R_max when each
    # system simulates the other
    A, B, C = _random_system(rng)
    E = rng.normal(size=(3, 1))
    T = rng.normal(size=(3, 3))
    Ti = np.linalg.inv(T)
    s1 = unconstrained_system(A, B, C, E)
    s2 = unconstrained_system(T @ A @ Ti, T @ B, C @ Ti, T @ E)
    S = maximal_simulation(s1, s2)
    Tm = maximal_simulation(s2, s1)
    R = maximal_bisimulation(s1, s2)
    assert S is not None and Tm is not None and R is not None
    inv = Tm.inverse()
    assert S.includes(inv) and inv.includes(S)
    assert S.includes(R) and R.includes(S)


def test_projected_abstraction_simulates(rng):
    A, B, _ = _random_system(rng, n=4)
    C = np.array([[1.0, 2.0, 0.0, 0.0]])
    s = unconstrained_system(A, B, C)
    H = np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    pa = projected_abstraction(s, H)
    assert pa.system.n_x == 2
    assert check_relation(pa.relation, s, pa.system, one_sided=True).holds
    assert simulated_by(s, pa.system)
    assert pa.guarantee.status == "published"
    assert "R-0086" in pa.guarantee.results


def test_projected_abstraction_on_an_unobservable_invariant_kernel_is_deterministic(rng):
    # ker H = an A-invariant subspace inside ker C: H A K = 0, so no disturbance is added
    A1, B1, C1 = _random_system(rng, n=2)
    A = np.block([[A1, np.zeros((2, 1))], [rng.normal(size=(1, 2)), np.array([[-1.0]])]])
    s = unconstrained_system(A, np.vstack([B1, [[0.0]]]), np.hstack([C1, [[0.0]]]))
    pa = projected_abstraction(s, np.hstack([np.eye(2), np.zeros((2, 1))]))
    assert pa.system.n_w == 0
    assert bisimilar(s, pa.system)


def test_projected_abstraction_refuses_bad_maps(rng):
    A, B, _ = _random_system(rng)
    s = unconstrained_system(A, B, [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="ker C"):
        projected_abstraction(s, [[0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="surjective"):
        projected_abstraction(s, [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])


def test_scaling_does_not_change_the_answer(rng):
    A, B, C = _random_system(rng)
    T = rng.normal(size=(3, 3))
    Ti = np.linalg.inv(T)
    k = 1e-9
    s1 = unconstrained_system(k * A, k * B, C)
    s2 = unconstrained_system(k * T @ A @ Ti, k * T @ B, C @ Ti)
    assert bisimilar(s1, s2)


def test_guarantee_and_dict():
    s = unconstrained_system([[-1.0]], [[1.0]], [[1.0]])
    R = maximal_bisimulation(s, s)
    g = relation_guarantee(R, s, s)
    assert g.status == "published"
    assert {c.key for c in g.sources} == {
        "megawati2018bisimulation", "vanderschaft2004equivalence"
    }  # fmt: skip
    d = g.claim.to_dict()
    assert d["kind"] == "linear_relation_holds" and d["relation"]["dim"] == R.dim
    # simulation: van der Schaft 2004, Def. 5.1 and Prop. 5.2 (read 2026-12-21), and Megawati
    gs = relation_guarantee(maximal_simulation(s, s), s, s, one_sided=True)
    assert {c.key for c in gs.sources} == {
        "megawati2018bisimulation", "vanderschaft2004equivalence"
    }  # fmt: skip


def test_guarantee_refuses_a_relation_that_fails():
    free = unconstrained_system([[0.0]], NO_U, [[1.0]], E=[[1.0]], name="free")
    still = unconstrained_system([[0.0]], NO_U, [[1.0]], name="still")
    with pytest.raises(ValueError, match="fails condition"):
        relation_guarantee(SubspaceRelation.graph(np.eye(1)), free, still)
    g = relation_guarantee(SubspaceRelation.graph(np.eye(1)), still, free, one_sided=True)
    assert g.claim.systems == ("still", "free")


def test_spanning_sets_need_the_right_shape():
    with pytest.raises(ValueError, match="rows"):
        SubspaceRelation.from_spanning(np.hstack([np.eye(2), np.eye(2)]), 2, 2)
    one = SubspaceRelation.from_spanning(np.array([1.0, 1.0]), 1, 1)
    assert one.dim == 1


def test_small_spanning_sets_are_kept():
    R = SubspaceRelation.from_spanning(1e-11 * np.ones((2, 1)), 1, 1)
    assert R.dim == 1


def test_far_apart_time_scales_are_refused():
    s1 = unconstrained_system(np.diag([-1e6, -1e-6]), [[1.0], [1.0]], [[1.0, 1.0]])
    s2 = unconstrained_system(np.diag([-1e6, 0.0]), [[1.0], [1.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match="too far apart"):
        bisimilar(s1, s2)


def test_refuses_systems_outside_the_setting():
    box = Box([-np.inf], [np.inf])
    dt = LinearSystem(A=[[0.5]], B=[[1.0]], C=[[1.0]], state_space=box, input_space=box)
    ct = unconstrained_system([[0.5]], [[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="continuous time"):
        maximal_bisimulation(dt, ct)
    with_c = LinearSystem(
        A=[[0.5]], B=[[1.0]], C=[[1.0]], c=[1.0], state_space=box, input_space=box,
        time=ContinuousTime(),
    )  # fmt: skip
    with pytest.raises(ValueError, match="constant term"):
        maximal_bisimulation(with_c, ct)
    two_in = unconstrained_system([[0.5]], [[1.0, 1.0]], [[1.0]])
    with pytest.raises(ValueError, match="input dimension"):
        maximal_bisimulation(two_in, ct)
    with pytest.raises(TypeError):
        maximal_bisimulation("not a system", ct)


def test_relation_helpers():
    R = SubspaceRelation.graph([[2.0]])
    assert R.contains([1.0], [2.0]) and not R.contains([1.0], [1.0])
    assert R.inverse().contains([2.0], [1.0])
    assert R.total_left() and R.total_right() and R.dim == 1
    S = R + SubspaceRelation(np.array([[0.0], [1.0]]), 1, 1)
    assert S.dim == 2 and S.includes(R) and not R.includes(S)
    assert R.to_dict()["n1"] == 1


# ----------------------------------------------------------------------------- van der Schaft 2004


def _classical_vstar(A, E, C, tol=1e-9):
    """Largest controlled invariant subspace in ker C (Wonham's recursion V_{k+1} = ker C
    cap A^{-1}(V_k + im E)), computed independently of the module."""
    n = A.shape[0]
    V = null_space(C, rcond=tol)
    for _ in range(n + 1):
        S = np.hstack([V, E]) if E.size else V
        P = np.eye(n) - S @ np.linalg.pinv(S) if S.size else np.eye(n)
        W = null_space(np.vstack([C, P @ A]), rcond=tol)
        if W.shape[1] == V.shape[1]:
            return W
        V = W
    return V


def _same(R1, R2):
    return R1.includes(R2) and R2.includes(R1)


def test_example_2_15_has_no_bisimulation():
    # vdS 2004, Example 2.15: equal (smooth) behaviours, no bisimulation (condition (14a))
    s1 = unconstrained_system(
        [[0.0, 1.0], [0.0, 0.0]], np.zeros((2, 0)), [[1.0, 0.0]], [[0.0], [1.0]]
    )
    s2 = unconstrained_system([[0.0]], NO_U, [[1.0]], E=[[1.0]])
    assert maximal_bisimulation(s1, s2) is None and not bisimilar(s1, s2)
    rel = SubspaceRelation.from_spanning(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), 2, 1)
    assert check_relation(rel, s1, s2).failed() == ("a",)


def test_example_7_10_linear_variant_reduces_to_free_integrator():
    lin = unconstrained_system([[0.0, 1.0], [0.0, 0.0]], np.zeros((2, 0)), [[1.0, 0.0]], np.eye(2))
    free = unconstrained_system([[0.0]], NO_U, [[1.0]], E=[[1.0]])
    assert bisimilar(lin, free)
    red = bisimulation_reduction(lin)
    assert red.system.n_x == 1 and bisimilar(red.system, free)
    assert np.allclose(np.abs(red.kernel.ravel()), [0.0, 1.0])
    assert red.guarantee.status == "published"


def test_reduction_kernel_is_largest_controlled_invariant_subspace(rng):
    # vdS 2004, Sec. 4: R-bar* of the largest self-bisimulation = largest controlled
    # invariant subspace in ker C; checked against Wonham's recursion
    for _ in range(5):
        n = 5
        A = rng.normal(size=(n, n))
        E = rng.normal(size=(n, 1))
        C = rng.normal(size=(2, n))
        s = unconstrained_system(A, rng.normal(size=(n, 1)), C, E)
        red = bisimulation_reduction(s)
        Vs = _classical_vstar(A, E, C)
        assert _same(
            SubspaceRelation.from_spanning(red.kernel, n, 0),
            SubspaceRelation.from_spanning(Vs, n, 0),
        )
        assert red.system.n_x == n - Vs.shape[1]
        assert bisimilar(s, red.system)
        # (A + E K) R-bar inside R-bar (eq. (31))
        AK = (A + E @ red.feedback) @ red.kernel
        assert np.linalg.norm(AK - red.kernel @ (red.kernel.T @ AK)) < 1e-8


def test_reduction_without_disturbance_is_observable_and_minimal(rng):
    # Cor. 6.4 and Prop. 4.3: the unobservable subspace is factored out; the reduction's own
    # largest self-bisimulation is the identity
    A = np.diag([-1.0, -2.0, -3.0, -4.0])
    A[1, 0] = 1.0
    B = np.array([[1.0], [1.0], [1.0], [0.0]])
    C = np.array([[1.0, 0.0, 1.0, 0.0]])
    T = rng.normal(size=(4, 4))
    Ti = np.linalg.inv(T)
    s = unconstrained_system(T @ A @ Ti, T @ B, C @ Ti)
    red = bisimulation_reduction(s)
    rs = red.system
    Ob = np.vstack([s.C @ np.linalg.matrix_power(s.A, k) for k in range(4)])
    assert red.kernel.shape[1] == 4 - np.linalg.matrix_rank(Ob, tol=1e-8)
    assert (
        np.linalg.matrix_rank(
            np.vstack([rs.C @ np.linalg.matrix_power(rs.A, k) for k in range(rs.n_x)])
        )
        == rs.n_x
    )
    assert np.allclose(_markov(s.A, s.B, s.C, 8), _markov(rs.A, rs.B, rs.C, 8))
    assert bisimilar(s, rs)
    assert _same(maximal_bisimulation(rs, rs), SubspaceRelation.graph(np.eye(rs.n_x)))


def test_reduction_with_a_given_kernel_and_refusals():
    A = np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]])
    C = np.array([[1.0, 0.0, 0.0]])
    E = np.array([[0.0], [1.0], [0.0]])
    s = unconstrained_system(A, np.zeros((3, 0)), C, E)
    red = bisimulation_reduction(s, kernel=[0.0, 0.0, 1.0])  # A e3 = (0, 1, -3) in e3 + im E
    assert red.system.n_x == 2 and bisimilar(s, red.system)
    with pytest.raises(ValueError, match="controlled invariant"):
        bisimulation_reduction(s, kernel=[0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="ker C"):
        bisimulation_reduction(s, kernel=[1.0, 0.0, 0.0])
    zero_out = unconstrained_system(A, np.zeros((3, 0)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="no state"):
        bisimulation_reduction(zero_out)


def test_remark_6_6_largest_relation_from_stacked_outputs(rng):
    # eq. (57): for bisimilar deterministic systems, R* = ker [C1 A1^k, -C2 A2^k], k < max n
    A1, B1, C1 = _random_system(rng, n=2)
    A2 = np.block([[A1, np.zeros((2, 2))], [rng.normal(size=(2, 2)), -np.eye(2)]])
    B2 = np.vstack([B1, rng.normal(size=(2, 1))])
    C2 = np.hstack([C1, np.zeros((1, 2))])
    s1, s2 = unconstrained_system(A1, B1, C1), unconstrained_system(A2, B2, C2)
    assert bisimilar(s1, s2)
    W = np.hstack(
        [np.vstack([C1 @ np.linalg.matrix_power(A1, k) for k in range(4)]),
         -np.vstack([C2 @ np.linalg.matrix_power(A2, k) for k in range(4)])]
    )  # fmt: skip
    eq57 = SubspaceRelation.from_spanning(null_space(W, rcond=1e-10), 2, 4)
    assert _same(maximal_bisimulation(s1, s2), eq57)


def test_graph_of_h_bisimulation_iff_kernel_controlled_invariant(rng):
    # vdS 2004, text after eq. (49) (via Thm. 4.2)
    seen = set()
    A = np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [1.0, 0.0, -3.0]])
    E = np.array([[0.0], [1.0], [0.0]])
    s = unconstrained_system(A, rng.normal(size=(3, 1)), np.array([[1.0, 0.0, 0.0]]), E)
    for H in (
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
    ):
        K = null_space(H)
        ci = np.linalg.matrix_rank(np.hstack([K, E, A @ K]), tol=1e-9) == np.linalg.matrix_rank(
            np.hstack([K, E]), tol=1e-9
        )
        pa = projected_abstraction(s, H)
        assert check_relation(pa.relation, s, pa.system).holds == ci
        seen.add(bool(ci))
    assert seen == {True, False}


def test_round_off_is_refused_and_cleaning_it_works():
    # size alone cannot tell round-off from a real small gain (a 1e-15 coupling changes the
    # transfer function), so round-off is refused; set known zeros to zero first
    A = np.array([[-1.0, 0.0, 0.0], [1.0, -2.0, 0.0], [0.0, 1.0, -3.0]])
    T = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    Ti = np.linalg.inv(T)
    TA = T @ A @ Ti
    B, C = T @ np.array([[1.0], [0.0], [0.0]]), np.array([[1.0, 0.0, 0.0]]) @ Ti
    if np.any((TA != 0) & (np.abs(TA) < 1e-12)):
        with pytest.raises(ValueError, match="round-off"):
            bisimilar(unconstrained_system(TA, B, C), unconstrained_system(TA, B, C))
    clean = np.where(np.abs(TA) < 1e-12, 0.0, TA)
    s = unconstrained_system(clean, B, C)
    assert bisimilar(s, s)
    tiny = unconstrained_system([[0.0, 1e-15], [0.0, -1.0]], [[0.0], [1.0]], [[1.0, 0.0]])
    zero = unconstrained_system([[0.0, 0.0], [0.0, -1.0]], [[0.0], [1.0]], [[1.0, 0.0]])
    with pytest.raises(ValueError, match="too far apart"):
        bisimilar(tiny, zero)


def test_reduction_refuses_descriptor_systems():
    from ddma.methods.subspace_bisimulation import unconstrained_descriptor_system

    s = unconstrained_descriptor_system(
        np.diag([1.0, 0.0]), -np.eye(2), [[1.0], [0.0]], [[1.0, 1.0]]
    )
    with pytest.raises(ValueError, match="descriptor system is not covered"):
        bisimulation_reduction(s)
