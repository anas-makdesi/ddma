"""Stochastic bisimulation functions (Julius and Pappas 2009, R-0110)."""

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma.benchmarks.jump_linear import ALPHAS, chain_automaton
from ddma.methods import stochastic_bisimulation as sb
from ddma.numerics.certificates import CertificateError

KIND = "stochastic_simulation_function"
B = benchmarks.get("jump_linear_julius")
S = B.system
ONE = np.ones(6)
NO_U = core.Box([], [])


def line(n=1):
    return core.Box([-np.inf] * n, [np.inf] * n)


def scalar(a, f=0.0, jumps=(), **kw):
    return core.LinearJumpDiffusion(
        A=[[a]], F=[[[f]]], jumps=jumps, state_space=line(), input_space=NO_U, **kw
    )


@pytest.fixture(scope="module")
def found():
    pytest.importorskip("cvxpy")
    simple = sb.keep_states(S, range(4))
    return sb.stochastic_bisimulation(S, simple, (ONE, ONE[:4]))


# ---------------------------------------------------------------- the function


def test_both_inequalities_hold_and_the_levels_follow(found):
    joint = core.joint_system(found.concrete, found.abstract)
    M = found.M
    assert np.linalg.eigvalsh(M - joint.C.T @ joint.C)[0] > -1e-8
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 10))
    assert np.all(joint.generator(core.Quadratic(M), X) <= 1e-7 * np.sum(X**2, axis=1))
    assert found.level(0.25) == pytest.approx(3.477, abs=0.002)
    assert found.probability(found.level(0.25)) == pytest.approx(0.25)
    # Cor. 6: 10 phi_0 at 90 %, 20 phi_0 at 95 %
    assert found.level(0.1) ** 2 == pytest.approx(10 * found.v0, rel=1e-6)
    assert found.level(0.05) ** 2 == pytest.approx(20 * found.v0, rel=1e-6)
    assert found.value(ONE, ONE[:4]) == pytest.approx(found.v0)
    assert found.risk_bound(0.1, found.level(0.25)) == pytest.approx(0.35)
    assert found.risk_bound(0.9, found.level(0.25)) == 1.0


def test_a_case_solved_by_hand():
    """dx = -x dt and dx' = -2 x' dt, both with a noise term that does nothing: with M >= C'C the
    smallest phi(1, 1) is at least (1 - 1)^2 = 0, and the true largest gap is
    max(e^-t - e^-2t) = 1/4. The bound must respect it: phi(1, 1) >= 1/16."""
    pytest.importorskip("cvxpy")
    f = sb.stochastic_bisimulation(scalar(-1.0), scalar(-2.0), ([1.0], [1.0]))
    assert 1 / 16 <= f.v0 < 0.2
    # identical systems: M = (1, -1)'(1, -1) is optimal, phi = 0 at equal starts
    same = sb.stochastic_bisimulation(scalar(-1.0, 0.3), scalar(-1.0, 0.3), ([1.0], [1.0]))
    assert 0 <= same.v0 < 1e-5


def test_several_starts_cover_their_convex_hull(found):
    simple = found.abstract
    X = np.vstack([ONE, [1, -1, 1, 1, 0.5, 0]])
    f = sb.stochastic_bisimulation(S, simple, (X, X[:, :4]))
    values = [f.value(x, x[:4]) for x in X]
    assert f.v0 == pytest.approx(max(values)) and f.v0 >= found.v0 - 1e-6
    for w in np.linspace(0, 1, 7):
        x = w * X[0] + (1 - w) * X[1]
        assert f.value(x, x[:4]) <= f.v0 + 1e-9


def test_simulated_gaps_respect_the_bound(found):
    joint = core.joint_system(found.concrete, found.abstract)
    _, X = joint.simulate(np.random.default_rng(1), np.ones(10), 4.0, 2000, runs=300)
    gap = np.linalg.norm(X @ joint.C.T, axis=2).max(axis=0)
    assert np.mean(gap >= found.level(0.25)) < 0.25
    assert np.mean(gap >= found.level(0.5)) < 0.5


def test_the_printed_matrix_has_one_wrong_sign():
    simple = sb.keep_states(S, B.setup["kept_states"])
    starts = (ONE, ONE[:4])
    with pytest.raises(ValueError, match="does not decrease on average"):
        sb.stochastic_bisimulation(S, simple, starts, M=B.setup["M_printed"])
    fixed = np.array(B.setup["M_corrected"])
    with pytest.raises(ValueError, match="positive semidefinite"):  # by the printed digits only
        sb.stochastic_bisimulation(S, simple, starts, M=fixed)
    f = sb.stochastic_bisimulation(S, simple, starts, M=1.0001 * fixed)
    assert f.method == "given" and f.level(0.25) == pytest.approx(4.108, abs=0.002)
    # no other single sign change repairs the matrix
    M = np.array(B.setup["M_printed"])
    good = []
    for i in range(10):
        for j in range(i + 1, 10):
            N = M.copy()
            N[i, j] = N[j, i] = -N[i, j]
            try:
                sb.stochastic_bisimulation(S, simple, starts, M=1.0001 * N)
                good.append((i, j))
            except ValueError:
                pass
    assert good == [(3, 8)]


# ---------------------------------------------------------------- the relation


def test_abstraction_and_its_guarantees(found):
    a = found.as_abstraction(probability=0.25)
    r = a.relation
    assert r.kind == KIND and r.two_sided and r.left == "concrete"
    assert r.transfers == {"verification_with_probability", "control_with_probability"}
    assert r.precision.delta == 0.25 and r.precision.epsilon == found.level(0.25)
    assert r.witness.contains(ONE, ONE[:4]) and not r.witness.contains(3 * ONE, ONE[:4])
    assert a.time_scope.kind == "all_times"
    assert all(g.status == "published" for g in a.guarantees)
    claim = a.guarantees[1].claim
    assert claim.kind == "largest_output" and claim.horizon is None
    assert claim.probability == pytest.approx(0.25) and claim.level == found.level(0.25)
    assert r.to_dict()["witness"]["function"]["type"] == "stochastic_bisimulation_function"
    b = found.as_abstraction(level=5.0)
    assert b.relation.precision.delta == pytest.approx(found.v0 / 25, rel=1e-6)
    for bad in ({}, {"level": 1.0, "probability": 0.1}, {"level": 0.0}):
        with pytest.raises(ValueError):
            found.as_abstraction(**bad)
    with pytest.raises(ValueError):
        found.level(0.0)
    with pytest.raises(NotImplementedError):  # no controller refinement for this kind
        core.refine(lambda x: x, a)


def test_side_conditions_of_the_kind(found):
    from dataclasses import replace

    good = found.as_abstraction(probability=0.25)
    k = core.relation_kind(KIND)
    assert k.stochastic and k.compose is None and k.results == ("R-0110", "R-0115")

    def build(concrete=good.concrete, abstract=good.abstract, **kw):
        relation = replace(good.relation, **kw)
        holds = replace(good.guarantees[0], claim=core.RelationHolds(relation))
        return core.Abstraction(concrete, abstract, relation, (holds,), good.method)

    build()
    with pytest.raises(core.RelationError, match="witness"):
        build(witness=None)
    with pytest.raises(core.RelationError, match="distance"):
        build(output_match=core.Equal(), precision=core.Precision(0.0, 0.1))
    with pytest.raises(core.RelationError, match="one number"):
        build(precision=core.Precision([1.0, 1.0], 0.1))
    still = core.LinearSystem(-np.eye(4), np.zeros((4, 0)), line(4), NO_U, C=np.eye(2, 4),
                              time=core.ContinuousTime(), output_space=line(2))  # fmt: skip
    with pytest.raises(core.RelationError, match="both in continuous time"):
        build(abstract=still)
    # with inputs the concrete side needs an interface to answer those of the abstract one
    s = replace(good.concrete, B=np.ones((6, 1)), input_space=core.Box([-1.0], [1.0]))
    with pytest.raises(core.RelationError, match="interface"):
        build(concrete=s, left="abstract", two_sided=False)
    build(concrete=s, two_sided=False)
    build(concrete=s, left="abstract", two_sided=False, interface=core.SameInput())


# ---------------------------------------------------------------- hybrid automata


def test_automaton_as_one_system():
    """Locations of different size, a transition that changes the dimension, a self-loop."""
    H = sb.LinearHybridAutomaton(
        (
            sb.Location([[-1.0]], [[2.0]], [[0.5]]),
            sb.Location([[-2.0, 1.0], [0.0, -3.0]], [[1.0, 1.0]]),
        ),
        (
            sb.Transition(0, 1, 0.4, [[1.0], [-1.0]]),
            sb.Transition(1, 0, 0.7, [[0.5, 0.0]]),
            sb.Transition(1, 1, 0.2, 0.5 * np.eye(2)),
        ),
    )
    s = H.to_system()
    assert s.n_x == 3 and s.n_brownian == 1 and len(s.jumps) == 3
    x = H.state(0, [3.0])
    np.testing.assert_allclose(x + s.jumps[0].displacement(x[None])[0], [0, 3, -3])
    np.testing.assert_allclose(s.jumps[1].displacement(x[None])[0], 0)  # not active here
    z = H.state(1, [2.0, 4.0])
    np.testing.assert_allclose(z + s.jumps[1].displacement(z[None])[0], [1, 0, 0])
    np.testing.assert_allclose(z + s.jumps[2].displacement(z[None])[0], [0, 1, 2])
    np.testing.assert_allclose(s.output_map(z[None])[0], [6.0])
    assert list(H.location_of([x, z, 0 * x])) == [0, 1, -1]
    # the average output against the equations of the automaton, location by location
    mean, _ = s.moments(x, 0.8)
    R01, R10, R11 = (np.array(t.R) for t in H.transitions)
    A0, A1 = H.locations[0].A, H.locations[1].A
    G = np.block([[A0 - 0.4 * np.eye(1), 0.7 * R10],
                  [0.4 * R01, A1 - 0.9 * np.eye(2) + 0.2 * R11]])  # fmt: skip
    from scipy.linalg import expm

    np.testing.assert_allclose(mean, expm(0.8 * G) @ x, atol=1e-10)


def test_simulated_automaton_stays_in_one_block():
    H = chain_automaton(0.02, 5)
    _, X = H.to_system().simulate(np.random.default_rng(0), H.state(2, [1, 1]), 10.0, 10000,
                                  runs=20)  # fmt: skip
    # a simulation step moves the source block and empties it at the same time, so a small rest of
    # the size of one step stays behind; the exact system has none
    blocks = np.sort(np.linalg.norm(X.reshape(*X.shape[:2], 5, 2), axis=3), axis=2)
    assert np.quantile(blocks[..., -2] / blocks[..., -1], 0.95) < 0.05
    assert len(np.unique(H.location_of(X[-1]))) > 1


def test_fig_7_for_the_whole_chain():
    pytest.importorskip("cvxpy")
    alpha, printed = 0.01, ALPHAS[0.01]
    H = chain_automaton(alpha)
    middle = sb.LinearHybridAutomaton((H.locations[10],))
    f = sb.stochastic_bisimulation(H, middle, (H.state(10, [1, 1]), [1, 1]))
    assert f.level(0.1) == pytest.approx(printed, abs=0.02)
    assert f.level(0.1) == pytest.approx(0.843, abs=0.002)


def test_automaton_input_errors():
    a = sb.Location([[-1.0]], [[1.0]])
    b = sb.Location(-np.eye(2), [[1.0, 0.0]])
    H = sb.LinearHybridAutomaton
    with pytest.raises(ValueError, match="changes the dimension"):
        H((a, b), (sb.Transition(0, 1, 1.0),))
    with pytest.raises(ValueError, match="shape"):
        H((a, b), (sb.Transition(0, 1, 1.0, np.eye(2)),))
    with pytest.raises(ValueError, match="no such location"):
        H((a,), (sb.Transition(0, 1, 1.0),))
    with pytest.raises(ValueError, match="same number of outputs"):
        H((a, sb.Location([[-1.0]], [[1.0], [1.0]])))
    with pytest.raises(ValueError):
        sb.Location([[-1.0]], [[1.0, 0.0]])
    with pytest.raises(TypeError):
        H(())
    assert H((a,)).to_system().n_brownian == 1  # no noise at all is allowed


# ---------------------------------------------------------------- simpler systems, refusals


def test_simpler_systems():
    small = sb.keep_states(S, [0, 1, 2, 3])
    np.testing.assert_array_equal(small.F[0], 0.5 * np.eye(4))  # F' of eq. (49)
    np.testing.assert_array_equal(small.jumps[0].R, 0.7 * np.eye(4))
    np.testing.assert_array_equal(small.C, S.C[:, :4])
    assert np.array_equal(sb.keep_states(S, slice(4)).A, small.A)
    quiet, still = sb.without_noise(S), sb.without_jumps(S)
    assert not np.any(quiet.F) and len(quiet.jumps) == 1
    assert not still.jumps and np.array_equal(still.F, S.F)
    for bad in ([], [0, 0], [0, -6]):
        with pytest.raises(ValueError):
            sb.keep_states(S, bad)


def test_what_is_refused():
    pytest.importorskip("cvxpy")
    ok = scalar(-1.0, 0.1)
    with_input = core.LinearJumpDiffusion(
        A=[[-1.0]], B=[[1.0]], F=[[[0.1]]], state_space=line(), input_space=core.Box([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="inputs"):
        sb.stochastic_bisimulation(with_input, ok, ([1.0], [1.0]))
    constant = core.LinearJumpDiffusion(A=[[-1.0]], G=[[0.1]], state_space=line(), input_space=NO_U)
    with pytest.raises(ValueError, match="constant"):
        sb.stochastic_bisimulation(ok, constant, ([1.0], [1.0]))
    with pytest.raises(TypeError):
        sb.stochastic_bisimulation(ok, "no system", ([1.0], [1.0]))
    with pytest.raises(CertificateError, match="mean square"):  # -2 + 1.5^2 > 0
        sb.stochastic_bisimulation(scalar(-1.0, 1.5), ok, ([1.0], [1.0]))
    with pytest.raises(ValueError, match="length 1"):
        sb.stochastic_bisimulation(ok, ok, ([1.0, 2.0], [1.0]))


@pytest.mark.parametrize("size", [1e-6, 1e5])
def test_the_bound_scales_with_the_starts_and_outputs(found, size):
    from dataclasses import replace

    simple = found.abstract
    f = sb.stochastic_bisimulation(S, simple, (size * ONE, size * ONE[:4]))
    assert f.level(0.25) == pytest.approx(size * found.level(0.25), rel=1e-3)
    big, small = replace(S, C=S.C * size), replace(simple, C=simple.C * size)
    g = sb.stochastic_bisimulation(big, small, (ONE, ONE[:4]))
    assert g.level(0.25) == pytest.approx(size * found.level(0.25), rel=1e-3)


def test_start_at_zero(found):
    f = sb.stochastic_bisimulation(S, found.abstract, (0 * ONE, 0 * ONE[:4]))
    assert f.v0 == 0 and f.probability(0.1) == 0
