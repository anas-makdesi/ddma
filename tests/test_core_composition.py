"""Product sets, modes, switched systems and networks in the core (core change 3)."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxBounded,
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    Enumerable,
    Euclidean,
    FiniteSet,
    IndexSet,
    LinearCoupling,
    LinearSystem,
    Modes,
    ProductSet,
    Sampleable,
    SupportFunction,
    SwitchedSystem,
    Uncertainty,
    has,
    interconnect,
    product,
)
from ddma.core.system.timedomain import ContinuousTime, DiscreteTime

# -- product sets ---------------------------------------------------------------------------


def test_euclidean_product_is_flat_and_matches_the_concatenated_box():
    A, B = Box([0, -1], [1, 1]), Box([2], [3])
    P = product(A, B, names=["a", "b"])
    big = Box([0, -1, 2], [1, 1, 3])
    assert P.flat and P.dim == 3
    for cap in (Euclidean, BoxBounded, SupportFunction, Sampleable):
        assert has(P, cap)
    assert not has(P, Enumerable)
    rng = np.random.default_rng(0)
    Z = rng.uniform(-2, 4, size=(500, 3))
    np.testing.assert_array_equal(P.contains(Z), big.contains(Z))
    assert P.contains([0.5, 0.0, 2.5]) is True
    assert P.box_hull() == big
    D = rng.normal(size=(20, 3))
    np.testing.assert_allclose(P.support(D), big.support(D))
    S = P.sample(rng, 50)
    assert S.shape == (50, 3) and np.all(P.contains(S))
    a, b = P.split(S)
    np.testing.assert_array_equal(P.join((a, b)), S)
    assert P.factor("b") is B
    assert P == product(A, B, names=["a", "b"]) and P != product(A, B)


def test_mixed_product_uses_tuples_and_offers_only_shared_capabilities():
    M, X = IndexSet(3), Box([0], [1])
    P = product(M, X)
    assert not P.flat
    assert not has(P, Euclidean) and not has(P, BoxBounded) and has(P, Sampleable)
    with pytest.raises(AttributeError):
        _ = P.dim
    assert P.contains((1, [0.5])) is True
    assert P.contains((5, [0.5])) is False
    np.testing.assert_array_equal(
        P.contains((np.array([0, 2, 7]), np.array([[0.2], [1.5], [0.3]]))), [True, False, False]
    )
    m, x = P.sample(np.random.default_rng(1), 10)
    assert np.all(M.contains(m)) and np.all(X.contains(x))
    assert P.contains((1, [0.5], 3)) is False
    with pytest.raises(ValueError):
        P.split((1, [0.5], 3))


def test_finite_products_enumerate_in_c_order():
    P = product(IndexSet(2), IndexSet(3))
    assert has(P, Enumerable) and len(P) == 6
    assert P.elements() == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    F = product(FiniteSet([[0.0], [1.0]]), FiniteSet([[5.0], [6.0]]))
    assert F.flat
    np.testing.assert_array_equal(F.elements(), [[0, 5], [0, 6], [1, 5], [1, 6]])
    assert np.all(F.contains(F.elements()))


def test_product_checks_its_factors():
    with pytest.raises(ValueError):
        ProductSet([])
    with pytest.raises(TypeError):
        ProductSet([object()])
    with pytest.raises(ValueError):
        product(Box([0], [1]), Box([0], [1]), names=["a", "a"])
    d = product(Box([0], [1]), IndexSet(2), names=["x", "m"]).to_dict()
    assert d["type"] == "product" and d["layout"] == "tuple" and d["names"] == ["x", "m"]


# -- modes and switched systems -----------------------------------------------------------


def _dt(a, n_w=0):
    def f(x, u, w):
        out = a * x + u
        return out + w if n_w else out

    return DiscreteTimeSystem(
        dynamics=f,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        disturbance=Box([-0.1], [0.1]) if n_w else None,
    )


def test_modes_have_numbers_and_names():
    M = Modes(["heat", "off"])
    assert len(M) == 2 and M.index("off") == 1 and M.name(0) == "heat"
    np.testing.assert_array_equal(M.index(np.array(["off", "heat"])), [1, 0])
    assert M.contains(1) and not M.contains(2)
    with pytest.raises(KeyError):
        M.index("cool")
    with pytest.raises(ValueError):
        Modes(["a", "a"])
    with pytest.raises(ValueError):
        Modes(0)
    assert Modes(3).name(2) == "2"


def test_controlled_switching_steps_the_chosen_mode():
    s0, s1 = _dt(0.5), _dt(-1.0)
    S = SwitchedSystem(modes=["a", "b"], systems=(s0, s1))
    assert isinstance(S.input_space, ProductSet) and S.input_space.names == ("mode", "u")
    assert S.input_space.contains((1, [0.2])) and not S.input_space.contains((2, [0.2]))
    np.testing.assert_allclose(S.step([0.4], ("b", [0.1])), s1.step([0.4], [0.1]))
    X = np.array([[0.4], [0.2], [-0.6]])
    U = np.array([[0.0], [0.1], [0.3]])
    m = np.array([0, 1, 0])
    want = np.vstack([s0.step(X[0], U[0]), s1.step(X[1], U[1]), s0.step(X[2], U[2])])
    np.testing.assert_allclose(S.step(X, (m, U)), want)
    assert S.mode_system("a") is s0
    assert S.to_dict()["chosen_by"] == "control"


def test_modes_alone_are_the_input_when_there_is_no_control_input():
    f0 = DiscreteTimeSystem(
        dynamics=lambda x, u, w: 0.5 * x, state_space=Box([-1], [1]), input_space=Box([], [])
    )
    f1 = DiscreteTimeSystem(
        dynamics=lambda x, u, w: 0.9 * x, state_space=Box([-1], [1]), input_space=Box([], [])
    )
    S = SwitchedSystem(modes=2, systems=(f0, f1))
    assert S.input_space == Modes(2)
    np.testing.assert_allclose(S.step([1.0], 1), [0.9])


def test_environment_switching_is_a_disturbance():
    s0, s1 = _dt(0.5, n_w=1), _dt(-1.0, n_w=1)
    S = SwitchedSystem(modes=2, systems=(s0, s1), chosen_by="environment")
    assert S.input_space == s0.input_space
    sup = S.disturbance.support
    assert isinstance(sup, ProductSet) and sup.factor("mode") == Modes(2)
    np.testing.assert_allclose(S.step([0.4], [0.1], (1, [0.05])), s1.step([0.4], [0.1], [0.05]))
    with pytest.raises(ValueError):
        S.step([0.4], [0.1])


def test_switched_system_checks_its_modes():
    with pytest.raises(ValueError):
        SwitchedSystem(modes=3, systems=(_dt(0.5), _dt(0.1)))
    with pytest.raises(ValueError):
        SwitchedSystem(modes=2, systems=(_dt(0.5), _dt(0.1)), chosen_by="nobody")
    two = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x, state_space=Box([-1, -1], [1, 1]), input_space=Box([-1], [1])
    )
    with pytest.raises(ValueError):
        SwitchedSystem(modes=2, systems=(_dt(0.5), two))
    ct = ContinuousTimeSystem(
        vector_field=lambda x, u, w: -x, state_space=Box([-1], [1]), input_space=Box([-1], [1])
    )
    with pytest.raises(TypeError):
        SwitchedSystem(modes=2, systems=(_dt(0.5), ct))


def test_continuous_switched_system_samples_each_mode():
    def mode(a):
        return ContinuousTimeSystem(
            vector_field=lambda x, u, w: a * x + u,
            state_space=Box([-1], [1]),
            input_space=Box([-1], [1]),
        )

    S = SwitchedSystem(modes=2, systems=(mode(-1.0), mode(-2.0)))
    np.testing.assert_allclose(S.rhs([0.5], (1, [0.0])), [-1.0])
    D = S.discretize(0.1)
    assert isinstance(D.time, DiscreteTime) and D.time.period == 0.1
    np.testing.assert_allclose(D.step([0.5], (1, [0.0])), [0.5 * np.exp(-0.2)], rtol=1e-6)
    with pytest.raises(TypeError):
        S.step([0.5], (1, [0.0]))


# -- networks -------------------------------------------------------------------------------


def test_default_network_is_the_product_of_its_components():
    s0, s1 = _dt(0.5, n_w=1), _dt(-1.0)
    net = interconnect([s0, s1], names=["x", "y"])
    T = net.system
    assert T.n_x == 2 and T.n_u == 2 and T.n_w == 1
    assert isinstance(T.state_space, ProductSet) and T.state_space.names == ("x", "y")
    x, u, w = np.array([0.2, 0.4]), np.array([0.1, -0.3]), np.array([0.05])
    want = np.concatenate([s0.step(x[:1], u[:1], w), s1.step(x[1:], u[1:])])
    np.testing.assert_allclose(T.step(x, u, w), want)
    np.testing.assert_allclose(net.part(x, "y"), x[1:])
    data = T.sample_transitions(np.random.default_rng(0), 20)
    assert np.all(T.state_space.contains(data.states))


def test_feedback_wiring_feeds_outputs_to_inputs():
    s0, s1 = _dt(0.5), _dt(-1.0)
    # u_0 = y_1, u_1 = y_0 + v: a closed loop with one external input
    net = interconnect(
        [s0, s1],
        input_coupling=LinearCoupling(F_y=[[0, 1], [1, 0]], F_v=[[0], [1]]),
        input_space=Box([-1], [1]),
    )
    x = np.array([[0.2, 0.4], [-0.5, 0.1]])
    v = np.array([[0.0], [0.3]])
    want = np.column_stack([0.5 * x[:, 0] + x[:, 1], -x[:, 1] + x[:, 0] + v[:, 0]])
    np.testing.assert_allclose(net.system.step(x, v), want)
    (u0, _), (u1, _) = net.component_inputs(x, v)
    np.testing.assert_allclose(u0[:, 0], x[:, 1])
    with pytest.raises(ValueError):
        interconnect([s0, s1], input_coupling=LinearCoupling(F_y=np.eye(3)))


def test_network_agrees_with_zamani_arcak_interconnection():
    """The core network with w = M y_2 is the system of Zamani and Arcak 2018, Def. 4.1, as
    ddma.methods.compositional builds it."""
    from ddma.methods.compositional import LinearSubsystem
    from ddma.methods.compositional import interconnect as za_interconnect

    rng = np.random.default_rng(3)
    subs = []
    for n, m, p, q2 in ((2, 1, 1, 1), (3, 2, 2, 1)):
        subs.append(
            LinearSubsystem(
                A=rng.normal(size=(n, n)),
                B=rng.normal(size=(n, m)),
                C1=rng.normal(size=(1, n)),
                C2=rng.normal(size=(q2, n)),
                D=rng.normal(size=(n, p)),
            )
        )
    M = rng.normal(size=(3, 2))
    comps = [
        LinearSystem(
            A=s.A,
            B=s.B,
            E=s.D,
            C=s.C2,
            state_space=Box(np.full(s.n, -np.inf), np.full(s.n, np.inf)),
            input_space=Box(np.full(s.m, -np.inf), np.full(s.m, np.inf)),
            time=ContinuousTime(),
        )
        for s in subs
    ]
    net = interconnect(comps, disturbance_coupling=LinearCoupling(F_y=M))
    ref = za_interconnect(subs, M)
    X = rng.normal(size=(50, 5))
    U = rng.normal(size=(50, 3))
    np.testing.assert_allclose(net.system.rhs(X, U), ref.rhs(X, U), atol=1e-12)


def test_state_reading_coupling_and_static_measurement_channel():
    """A coupling may read states (Tabuada 2009, Def. 1.6 allows state synchronisation) and
    add an external disturbance, the form of a noisy measurement fed to another component."""
    plant, ctrl = _dt(0.5), _dt(0.0)

    def beta(y, d):
        return np.zeros((y.shape[0], 0))

    def alpha(y, v):
        # controller input = plant state + noise v; plant input = controller state
        return np.column_stack([y[:, 1], y[:, 0] + v[:, 0]])

    net = interconnect(
        [plant, ctrl],
        input_coupling=alpha,
        input_space=Box([-0.01], [0.01]),
        disturbance_coupling=beta,
        reads="state",
    )
    np.testing.assert_allclose(net.system.step([0.2, 0.3], [0.01]), [0.4, 0.21])


def test_network_refuses_mixed_time_and_periods():
    ct = ContinuousTimeSystem(
        vector_field=lambda x, u, w: -x, state_space=Box([-1], [1]), input_space=Box([-1], [1])
    )
    with pytest.raises(ValueError, match="fixed times"):  # no period is known
        interconnect([_dt(0.5), ct])
    a = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        time=DiscreteTime(period=0.1),
    )
    b = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        time=DiscreteTime(period=0.2),
    )
    with pytest.raises(ValueError):
        interconnect([a, b])
    with pytest.raises(ValueError):
        interconnect([a, a], names=["p", "p"])


def test_network_record_and_contracts():
    from ddma.core import Contract

    with pytest.raises(TypeError, match="Contract"):
        interconnect([_dt(0.5), _dt(0.1)], contracts={"0": "anything"})
    c = Contract(Box([-1], [1]))
    net = interconnect([_dt(0.5), _dt(0.1)], contracts={"0": c})
    d = net.to_dict()
    assert d["type"] == "network" and d["contracts"] == [c.to_dict(), None]
    assert d["system"]["class"] == "DiscreteTimeSystem"
    assert isinstance(net.system.initial, ProductSet)
    assert isinstance(Uncertainty(support=net.system.state_space).support, ProductSet)


def test_network_output_is_the_stacked_component_outputs():
    """Default output (H_1(x_1), ..., H_N(x_N)), as in Tabuada 2009, Def. 1.6."""
    a = LinearSystem(
        A=np.eye(2),
        B=np.zeros((2, 1)),
        C=[[1.0, 1.0]],
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1], [1]),
    )
    net = interconnect([a, _dt(0.5)])
    x = np.array([[0.2, 0.3, -0.4], [0.0, 1.0, 0.5]])
    np.testing.assert_allclose(net.system.output(x), [[0.5, -0.4], [1.0, 0.5]])
    np.testing.assert_allclose(net.system.output(x[0]), [0.5, -0.4])
    assert net.system.output_space.dim == 2


class _Law:
    def __init__(self, c):
        self.c = c

    def sample(self, rng, n):
        return np.full((n, 1), self.c)


def test_network_keeps_disturbance_laws_and_refuses_measurement_noise():
    s0 = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x + w,
        state_space=Box([-1], [1]),
        input_space=Box([], []),
        disturbance=Uncertainty(support=Box([-1], [1]), distribution=_Law(0.25)),
    )
    s1 = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x + w,
        state_space=Box([-1], [1]),
        input_space=Box([], []),
        disturbance=Uncertainty(support=Box([-1], [1]), distribution=_Law(-0.5)),
    )
    net = interconnect([s0, s1])
    np.testing.assert_allclose(
        net.system.disturbance.distribution.sample(np.random.default_rng(0), 2),
        [[0.25, -0.5], [0.25, -0.5]],
    )
    noisy = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        measurement_noise=Box([-0.1], [0.1]),
    )
    with pytest.raises(ValueError):
        interconnect([noisy, _dt(0.5)])


def test_review_edge_cases():
    """Cases found by the code review of PR 129."""
    s0, s1 = _dt(0.5), _dt(-1.0)
    S = SwitchedSystem(modes=2, systems=(s0, s1))
    # one control row for several states, and a 1-D per-row control when n_u = 1
    X = np.array([[0.1], [0.2], [0.3]])
    np.testing.assert_allclose(S.step(X, (0, np.ones((1, 1)))), 0.5 * X + 1)
    np.testing.assert_allclose(
        S.step(X, (np.array([0, 1, 0]), np.array([1.0, 2.0, 3.0]))),
        [[1.05], [1.8], [3.15]],
    )
    with pytest.raises(TypeError, match="non-Euclidean input"):
        interconnect([S])
    # n_w > 0 without a disturbance set
    bare = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x + w,
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
        n_w=1,
    )
    assert interconnect([bare]).system.n_w == 1
    # an output that depends directly on the input: fine alone, refused in a loop
    ft = LinearSystem(
        A=np.eye(1),
        B=np.eye(1),
        C=np.eye(1),
        D=np.eye(1),
        state_space=Box([-1], [1]),
        input_space=Box([-1], [1]),
    )
    assert np.allclose(interconnect([ft]).system.output([1.0], [0.5]), 1.5)
    with pytest.raises(ValueError, match="'0' needs its own output at the same instant"):
        interconnect([ft], input_coupling=LinearCoupling(F_y=[[0.5]]))
    # no dim on a mixed product: the usual "no dimension" refusal
    with pytest.raises(ValueError, match="no dimension"):
        DiscreteTimeSystem(
            dynamics=lambda x, u, w: x,
            state_space=product(Modes(2), Box([0], [1])),
            input_space=Box([-1], [1]),
        )
    # empty samples, non-elements, names
    assert product(Box([0], [1]), Box([0, 0], [1, 1])).sample(
        np.random.default_rng(0), 0
    ).shape == (0, 3)
    assert product(Modes(2), Box([0], [1])).contains(3) is False
    assert Modes(3).index(Modes(3).name(1)) == 1
    assert Modes("on") == Modes(["on"])
    assert (IndexSet(3) == Modes(3)) and (Modes(3) == IndexSet(3))
    assert hash(IndexSet(3)) == hash(Modes(3))
