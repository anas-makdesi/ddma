"""One certificate per part of a network, joined by contracts (R-0331)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.benchmarks import get
from ddma.core import (
    AffineFeedback,
    Box,
    BoxUnion,
    CertificateNotProven,
    Contract,
    Ellipsoid,
    LinearCoupling,
    LinearSystem,
    PolynomialFunction,
    PolynomialSystem,
    Polytope,
    Quadratic,
    check_contracts,
    falsify_contracts,
    interconnect,
    split_system,
)
from ddma.core.network.contracts import _own_first_states
from ddma.methods.network_certificates import (
    LevelSet,
    PartFunction,
    certify_network,
    find_certificates,
)

pytest.importorskip("scipy")
NONE = Box(np.zeros(0), np.zeros(0))
SQUARE = Quadratic([[1.0]])
EACH_OTHER = LinearCoupling(np.kron([[0, 1], [1, 0]], np.eye(2)), np.zeros((4, 0)))


def script():
    """The reproduction script as a module."""
    folder = Path(__file__).resolve().parents[1] / "reproductions"
    spec = importlib.util.spec_from_file_location("hscc", folder / "hscc2020_jagtap.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    return module


def two(reads="state", C=None, X=10.0, F=1.0):
    """x_i+ = 0.5 x_i + 0.25 z_j + d_i with |d_i| <= 1; z is the state or the output C x."""
    part = LinearSystem([[0.5]], None, Box([-X], [X]), NONE, E=[[0.25, 1.0]], C=C,
                        disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    return interconnect(
        [part, part], reads=reads, disturbance=Box([-1, -1], [1, 1]),
        disturbance_coupling=LinearCoupling(
            [[0, F], [0, 0], [F, 0], [0, 0]], [[0, 0], [1, 0], [0, 0], [0, 1]]
        ),
    )  # fmt: skip


def carts(p, order=None, k=0.05, h=0.2, w=0.02):
    """A chain of carts, position and speed each; ``order``: a permutation of the 2 p states."""
    n = 2 * p
    A, B, E = np.eye(n), np.zeros((n, p)), np.zeros((n, p))
    for i in range(p):
        A[2 * i, 2 * i + 1] = h
        B[2 * i + 1, i], E[2 * i + 1, i] = h, 1.0
        if i:
            A[2 * i + 1, 2 * i - 2] += k * h
            A[2 * i + 1, 2 * i] -= k * h
    at = np.arange(n) if order is None else np.asarray(order)
    one = np.ones
    system = LinearSystem(A[np.ix_(at, at)], B[at], Box(-one(n), one(n)), Box(-one(p), one(p)),
                          E=E[at], disturbance=Box(-w * one(p), w * one(p)))  # fmt: skip
    where = np.argsort(at)
    states = [tuple(int(j) for j in where[2 * i : 2 * i + 2]) for i in range(p)]
    return split_system(system, states, [(i,) for i in range(p)])


def runs_stay(net, found, steps=60, runs=300, seed=0):
    """Runs of the whole system from the sets of the parts, with extreme outside signals."""
    rng = np.random.default_rng(seed)
    s = net.system
    parts = [c.initial.sample(rng, runs) for c in found.closed.components]
    x = np.zeros((runs, s.n_x))
    for at, z in zip(net.state_index, parts):
        x[:, at] = z
    W = found.closed.system.disturbance
    W = getattr(W, "support", W)
    W = W.box_hull() if hasattr(W, "box_hull") else W
    for _ in range(steps):
        assert np.all(found.contains(x))
        w = np.where(rng.random((runs, W.dim)) < 0.5, W.lo, W.hi)
        x = s.step(x, found.control(x), w)


def test_example_by_hand():
    """0.5 * 4 + 0.25 * 4 + 1 = 4 is kept; 0.5 * 3 + 0.25 * 3 + 1 = 3.25 > 3 is not."""
    net = two()
    found = certify_network(net, [PartFunction(SQUARE, 16.0)] * 2)
    assert found.promises[0].hi[0] == pytest.approx(4, abs=1e-6)
    assert found.assumptions[0].hi == pytest.approx([4, 1], abs=1e-6)
    assert found.certificates[0] is found.certificates[1]  # proven once
    assert found.report.proven and found.guarantee.status != "new_unproven"
    assert "R-0331" in found.guarantee.results
    assert found.contains([4.0, -4.0]) and not found.contains([4.1, 0.0])
    assert found.contains([[4.0, 0], [0, 4.1]]).tolist() == [True, False]
    assert falsify_contracts(found.closed) is None
    runs_stay(net, found)
    with pytest.raises(CertificateNotProven, match="part .*receiving") as e:
        certify_network(net, [PartFunction(SQUARE, 9.0)] * 2)
    assert e.value.counterexample is not None


def test_what_the_neighbour_sends_matters():
    """One part alone would accept |x| <= 4 next to a neighbour with 4, but not next to one that
    promises 6 only: 0.5 * 4 + 0.25 * 6 + 1 = 4.5."""
    with pytest.raises(CertificateNotProven):
        certify_network(two(), [PartFunction(SQUARE, 16.0), PartFunction(SQUARE, 36.0)])
    # 5 next to 6: 2.5 + 1.5 + 1 = 5, and 3 + 1.25 + 1 = 5.25 <= 6
    found = certify_network(two(), [PartFunction(SQUARE, 25.0), PartFunction(SQUARE, 36.0)])
    assert found.assumptions[1].hi[0] == pytest.approx(5, abs=1e-6)
    # weaker outside signals leave room for smaller sets: 1.5 + 0.75 + 0.7 = 2.95 <= 3
    certify_network(
        two(), [PartFunction(SQUARE, 9.0)] * 2, disturbance=Box([-0.7, -0.7], [0.7, 0.7])
    )


def test_output_reads():
    """The neighbour reads y = 2 x with weight 1/2 less in the coupling: the same system."""
    found = certify_network(two("output", [[2.0]], F=0.5), [PartFunction(SQUARE, 16.0)] * 2)
    assert found.promises[0].hi[0] == pytest.approx(8, abs=1e-6)
    assert found.assumptions[0].hi[0] == pytest.approx(4, abs=1e-6)
    with pytest.raises(CertificateNotProven):  # without the weight 1/2: 2 + 0.25 * 8 + 1 = 5
        certify_network(two("output", [[2.0]]), [PartFunction(SQUARE, 16.0)] * 2)


def test_first_states():
    f = [PartFunction(SQUARE, 16.0)] * 2
    small = [Box([-4], [4]), Box([0], [1])]
    found = certify_network(two(), f, start=small)
    assert falsify_contracts(found.closed) is None
    with pytest.raises(CertificateNotProven):
        certify_network(two(), f, start=[Box([-4], [4.1]), small[1]])


def test_state_set_is_the_safe_set():
    """With the state set [-3, 3] the set {x^2 <= 16} is cut at 3, and 3.25 leaves it."""
    with pytest.raises(CertificateNotProven):
        certify_network(two(X=3.0), [PartFunction(SQUARE, 16.0)] * 2)


def mixed():
    """Three parts of different kinds and sizes: two states with an input (ellipsoid), one state
    with a cubic step (polynomial), two states and a monotone step (box)."""
    a = LinearSystem([[1, 0.2], [0, 1]], [[0], [0.2]], Box([-1, -1], [1, 1]), Box([-1], [1]),
                     E=[[0], [0.05]], disturbance=Box([-1], [1]))  # fmt: skip
    b = PolynomialSystem.of(
        lambda x, u, w: [0.5 * x[0] - 0.1 * x[0] ** 3 + 0.2 * w[0] + 0.1 * w[1]],
        Box([-1], [1]), disturbance=Box([-1, -1], [1, 1]),
    )  # fmt: skip
    c = LinearSystem([[0.5, 0.2], [0.1, 0.5]], None, Box([-1, -1], [1, 1]), NONE,
                     E=[[0.2], [0.3]], disturbance=Box([-1], [1]))  # fmt: skip
    # the states of the network: a1 a2 b c1 c2
    F = np.zeros((4, 5))
    F[0, 2], F[1, 0], F[2, 4], F[3, 2] = 1, 1, 1, 1
    net = interconnect([a, b, c], names=["a", "b", "c"], reads="state", disturbance=NONE,
                       disturbance_coupling=LinearCoupling(F, np.zeros((4, 0))))  # fmt: skip
    from ddma.methods.invariant_ellipsoids import largest_ellipsoid

    e = largest_ellipsoid(a, design=True)
    return net, {
        "c": PartFunction(BoxUnion([[-1, -1]], [[1, 1]]), 0.0),
        "a": PartFunction(Quadratic(e.P), 1.0, AffineFeedback(e.K)),
        "b": PartFunction(PolynomialFunction.of(lambda x: x**2, 1), 0.81),
    }


def test_different_kinds_of_functions():
    pytest.importorskip("cvxpy")
    net, functions = mixed()
    found = certify_network(net, functions)
    assert len({c.rule for c in found.certificates}) == 3
    assert found.assumptions[0].hi[0] == pytest.approx(0.9, abs=1e-3)  # what b promises
    assert falsify_contracts(found.closed) is None
    rng = np.random.default_rng(1)
    x = np.hstack([c.initial.sample(rng, 200) for c in found.closed.components])
    for _ in range(50):
        assert found.contains(x).all()
        x = net.system.step(x, found.control(x), np.zeros((200, 0)))
    with pytest.raises(TypeError, match="ellipsoids"):
        found.log_volume()
    assert found.to_dict()["names"] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="one function for each"):
        certify_network(net, {"a": functions["a"]})


def test_search_two_parts():
    """The largest sets of the example: |x| <= 10 is kept, 5 + 2.5 + 1 = 8.5."""
    pytest.importorskip("cvxpy")
    found = find_certificates(two())
    assert found.promises[0].hi[0] == pytest.approx(10, abs=1e-3)
    assert found.log_volume() == pytest.approx(2 * math.log(20), abs=1e-3)


def test_search_can_miss_sets_that_exist():
    """The search uses one common factor for all parts, so it can miss sets that exist."""
    pytest.importorskip("cvxpy")
    # x1+ = 0.9 x1 + 0.5 x2, |x1| <= 1; x2+ = 0.5 x2 + 0.1 d, |x2| <= 1, |d| <= 1
    a = LinearSystem([[0.9]], None, Box([-1], [1]), NONE, E=[[0.5]], disturbance=Box([-1], [1]))
    b = LinearSystem([[0.5]], None, Box([-1], [1]), NONE, E=[[0.1]], disturbance=Box([-1], [1]))
    wires = LinearCoupling([[0, 1], [0, 0]], [[0], [1]])
    net = interconnect(
        [a, b], reads="state", disturbance=Box([-1], [1]), disturbance_coupling=wires
    )
    with pytest.raises(CertificateNotProven, match="scales"):
        find_certificates(net)  # one common factor t: 0.9 t + 0.5 t > t for every t
    found = certify_network(net, [PartFunction(SQUARE, 1.0), PartFunction(SQUARE, 0.04)])
    assert found.assumptions[0].hi[0] == pytest.approx(0.2, abs=1e-6)  # 0.9 + 0.1 = 1


def test_search_scale_and_rounds():
    """An input limit makes the factor 1 impossible; the rounds never lose volume."""
    pytest.importorskip("cvxpy")
    a = LinearSystem([[1.5]], [[1.0]], Box([-10], [10]), Box([-3], [3]), E=[[0.25, 1.0]],
                     disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    half = Box([-0.5, -0.5], [0.5, 0.5])
    wires = LinearCoupling([[0, 1], [0, 0], [1, 0], [0, 0]], [[0, 0], [1, 0], [0, 0], [0, 1]])
    net = interconnect([a, a], reads="state", disturbance=half, disturbance_coupling=wires)
    # 1.5 r - 3 + 0.25 s + 0.5 <= r: r <= 5 - 0.5 s, so r = s = 10 / 3 is the fixed point
    one = find_certificates(net, rounds=1)
    more = find_certificates(net, rounds=4)
    assert more.log_volume() >= one.log_volume() - 1e-9
    assert 2.9 < one.promises[0].hi[0] <= 10 / 3 + 1e-6
    runs_stay(net, more)


def test_state_order_does_not_matter():
    """The same carts with positions first and with the states mixed."""
    pytest.importorskip("cvxpy")
    plain = find_certificates(carts(3), rounds=1, alpha=0.95)
    for order in ([0, 2, 4, 1, 3, 5], [5, 0, 3, 2, 4, 1]):
        net = carts(3, order)
        found = find_certificates(net, rounds=1, alpha=0.95)
        assert found.log_volume() == pytest.approx(plain.log_volume(), abs=1e-3)
        runs_stay(net, found)


def test_carts_against_one_ellipsoid():
    """Four states: 61 % of the box with one ellipsoid per cart, 30 % with one for all."""
    pytest.importorskip("cvxpy")
    from ddma.methods.invariant_ellipsoids import largest_ellipsoid

    net = carts(2)
    found = find_certificates(net, rounds=1)
    share = math.exp(found.log_volume()) / 2**4
    e = largest_ellipsoid(net.system, design=True)
    one = math.exp(e.size / 2) * math.pi**2 / 2 / 2**4
    assert share == pytest.approx(0.608, abs=0.005) and one == pytest.approx(0.303, abs=0.005)
    x = np.array([0.1, 0.1, 0.0, 0.2])
    assert found.safe_input(x) == pytest.approx(found.control(x))
    assert found.safe_input(np.ones(4)) is None


def test_refusals():
    with pytest.raises(TypeError, match="Network"):
        certify_network(two().system, [])
    with pytest.raises(ValueError, match="2 parts need 2"):
        certify_network(two(), [PartFunction(SQUARE)])
    with pytest.raises(ValueError, match="first states"):
        certify_network(two(), [PartFunction(SQUARE, 16.0)] * 2, start=[None])
    with pytest.raises(ValueError, match="has an input"):
        certify_network(carts(2), [PartFunction(Quadratic(np.eye(2)))] * 2)
    with pytest.raises(ValueError, match="scales"):
        find_certificates(two(), scales=[2.0])
    with pytest.raises(ValueError, match="rounds"):
        find_certificates(two(), rounds=0)
    ring = script().room_ring(3)
    with pytest.raises(TypeError, match="not linear"):
        find_certificates(ring)


def test_a_proof_counts_for_its_own_contract_only():
    found = certify_network(two(), [PartFunction(SQUARE, 16.0)] * 2)
    part = found.closed.components[0]
    c = part.contract
    assert part.certify_contract(c, reads="state").proven
    assert part.certify_contract(c, reads="output") is None
    other = Contract(Box([-1], [1]), disturbances=c.disturbances)
    assert part.certify_contract(other, reads="state") is None
    wide = part.certify_contract(c, reads="state", initial=Box([-5], [5]))
    assert not wide.proven


def test_first_states_that_are_no_box():
    """The box around an ellipsoid is not kept, the ellipsoid is: the contracts must start from
    the ellipsoid (check and search for a counterexample)."""
    pytest.importorskip("cvxpy")
    found = find_certificates(carts(2), rounds=1)
    S = found.closed.components[0].initial
    assert isinstance(S, LevelSet)
    assert not S.contains(S.box_hull().hi)
    assert check_contracts(found.closed).proven
    assert falsify_contracts(found.closed, runs=100) is None
    assert S.contains(S.sample(np.random.default_rng(0), 50)).all()


def test_rounds_can_gain():
    """The rounds must go on from the best factor, not from the last one that was tried."""
    pytest.importorskip("cvxpy")
    numbers = [
        ([[0.1, -0.5], [-0.2, -0.2]], [[-0.6, 0.1], [0.4, 0.1]], [[-0.9, -1.0]]),
        ([[0.2, -0.5], [-0.4, -0.4]], [[0.0, 0.1], [-0.1, 0.1]], [[-0.1, 0.4]]),
    ]
    parts = [
        LinearSystem(A, None, Box([-1, -1], [1, 1]), NONE, E=E, C=C,
                     disturbance=Box([-2, -1], [2, 1]))
        for A, E, C in numbers
    ]  # fmt: skip
    wires = LinearCoupling([[0, 1], [0, 0], [1, 0], [0, 0]], [[0, 0], [1, 0], [0, 0], [0, 1]])
    outside = Box([-1, -1], [1, 1])
    net = interconnect(parts, reads="output", disturbance_coupling=wires, disturbance=outside)
    one = find_certificates(net, rounds=1, alpha=0.8).log_volume()
    more = find_certificates(net, rounds=4, alpha=0.8).log_volume()
    assert more == pytest.approx(one + 0.178, abs=0.01)


def test_a_part_that_sends_nothing():
    """An output that is always 0 gives the promise [0, 0], and the search goes on."""
    pytest.importorskip("cvxpy")
    found = find_certificates(two("output", [[0.0]]))
    assert found.promises[0].hi[0] == pytest.approx(0, abs=1e-12)


def test_declared_first_states_count():
    from dataclasses import replace

    net = two()
    far = [replace(c, initial=Box([-9], [9])) for c in net.components]
    bad = interconnect(far, reads="state", disturbance_coupling=net.disturbance_coupling,
                       disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    with pytest.raises(CertificateNotProven):
        certify_network(bad, [PartFunction(SQUARE, 16.0)] * 2)
    certify_network(bad, [PartFunction(SQUARE, 16.0)] * 2, start=[Box([-4], [4])] * 2)


def test_first_states_that_are_round():
    """A ball of first states is taken as it is, not as the box around it."""
    X = Box([-2, -2], [2, 2])
    ball = Ellipsoid(np.eye(2))
    V = PartFunction(Quadratic(np.eye(2)), 1.0)

    def pair(first):
        a = LinearSystem(0.5 * np.eye(2), None, X, NONE, E=0.1 * np.eye(2), initial=first,
                         disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
        return interconnect([a, a], reads="state", disturbance=NONE,
                            disturbance_coupling=EACH_OTHER)  # fmt: skip

    assert certify_network(pair(None), [V] * 2, start=[ball] * 2).report.proven
    assert certify_network(pair(ball), [V] * 2).report.proven
    with pytest.raises(CertificateNotProven):  # touches all sides of X, but is not all of X
        certify_network(pair(Ellipsoid(np.eye(2) / 4)), [V] * 2)


def test_first_states_beside_zero():
    """The box mirrored at 0 does not fit into this state set, the first states do."""
    pytest.importorskip("cvxpy")
    H = np.array([[1, 0], [0, 1], [1, -1]])
    X = Polytope(np.vstack([H, -H]), np.ones(6))
    a = LinearSystem(0.5 * np.eye(2), None, X, NONE, E=0.1 * np.eye(2),
                     disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    net = interconnect([a, a], reads="state", disturbance=NONE,
                       disturbance_coupling=EACH_OTHER)  # fmt: skip
    found = find_certificates(net, start=[Box([0, 0], [0.7, 0.7])] * 2, rounds=1, alpha=0.7)
    assert found.contains([0.7, 0.7, 0.7, 0.7])


def test_search_with_first_states():
    """The ellipsoid of largest volume need not contain the first states."""
    pytest.importorskip("cvxpy")
    a = LinearSystem([[1, 0.5], [0, 1]], [[0], [0.5]], Box([-1, -1], [1, 1]), Box([-0.3], [0.3]),
                     E=[[0], [0.02]], disturbance=Box([-1], [1]))  # fmt: skip
    F = np.zeros((2, 4))
    F[0, 2] = F[1, 0] = 1
    net = interconnect([a, a], reads="state", disturbance=NONE,
                       disturbance_coupling=LinearCoupling(F, np.zeros((2, 0))))  # fmt: skip
    first = Box([-0.8, -0.1875], [0.8, 0.1875])
    corner = np.r_[first.hi, first.hi]
    assert not find_certificates(net, rounds=1).contains(corner)
    found = find_certificates(net, rounds=1, start=[first, first])
    assert found.contains(corner)


def test_changed_copies_lose_the_proof():
    from dataclasses import replace

    found = certify_network(two(), [PartFunction(SQUARE, 16.0)] * 2)
    part = found.closed.components[0]
    c = part.contract
    assert part.certify_contract(c, reads="state") is not None
    assert replace(part, dynamics=lambda X, U, W: 3 * X).certify_contract(c, reads="state") is None
    larger = LevelSet(part.certificate, 64.0, Box([-8], [8]))
    assert part.certify_contract(c, reads="state", initial=larger) is None
    # another contract is checked as usual, from the box around the first states
    other = Contract(Box([-5], [5]), disturbances=Box([-5, -1], [5, 1]))
    report = check_contracts(found.closed, [other] * 2)
    assert not report.failures() or not report.proven
    # with the states in another order the parts do not start where they say
    swapped = replace(found.closed, state_index=(np.array([1]), np.array([0])))
    assert all(S is None for S in _own_first_states(swapped))


def test_draws_from_a_round_set_in_many_dimensions():
    n = 20
    a = LinearSystem(0.5 * np.eye(n), None, Box(-np.ones(n), np.ones(n)), NONE)
    net = interconnect([a], reads="state")
    found = certify_network(net, [PartFunction(Quadratic(np.eye(n)), 1.0)])
    S = found.closed.components[0].initial
    assert S.contains(S.sample(np.random.default_rng(0), 100)).all()


def test_reproduction_rooms():
    """Jagtap et al. 2020: the printed function stays above 39.8, and the condition fails."""
    s = script()
    assert s.lowest(s.ROOM["B"]) == pytest.approx(39.883, abs=1e-3)
    T, w = np.meshgrid(np.linspace(20, 23, 61), np.linspace(20, 23, 61))
    assert s.room_margin(T, w).max() < -2.4
    found = s.prove_rooms(5)
    assert found.promises[0].lo[0] > 20 and found.promises[0].hi[0] < 23
    assert len({id(c) for c in found.certificates}) == 1


def test_reproduction_oscillators():
    s = script()
    assert s.lowest(s.PHASES["first"]["B"]) == pytest.approx(2, abs=1e-3)
    assert s.lowest(s.PHASES["second"]["B"]) == pytest.approx(13, abs=1e-3)
    for case in s.PHASES:
        s.prove_phase(case)
    a = s.PHASES["first"]["start"][0]
    u = s.printed_choice("first", a, 10_000, 2 * np.pi)
    assert s.phase_step(a, 0.0, u) < s.PHASES["first"]["safe"][0]


def test_comparison_entry():
    pytest.importorskip("cvxpy")
    b = get("double_integrators_ghasemi")
    run = cmp.run_method("ddma.network_certificates.safety", b)
    assert run.status == "ok"
    assert run.metrics["invariance_violation_rate_boundary_vertices"] == 0
    # one ellipse per part: at most (pi / 4)^2 = 0.617; one ellipsoid for all: 0.276
    assert 0.3 < run.metrics["safe_set_fraction"] < 0.62
