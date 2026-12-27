"""One system taken apart into a Network (ddma.core.split_system), and what a Network says about
its parts."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTimeSystem,
    Contract,
    DiscreteTimeSystem,
    FiniteSet,
    LinearCoupling,
    LinearSystem,
    ProductSet,
    finest_parts,
    interconnect,
    split_system,
)

RNG = np.random.default_rng


def test_finest_parts():
    J = np.zeros((4, 7))
    J[:, :4] = 1
    J[0, 4] = J[2, 4] = J[1, 5] = 1  # u1 moves states 1 and 3, u2 state 2, u3 nothing
    assert finest_parts(J) == (((0, 2), (1,), (3,)), ((0, 2), (1,), ()))
    assert finest_parts(np.eye(2)) == (((0,), (1,)), ((), ()))
    with pytest.raises(ValueError):
        finest_parts(np.zeros((3, 2)))


def matrices(rng=None):
    """Four states, three inputs, two disturbances; input 2 moves states of two parts."""
    rng = RNG(0) if rng is None else rng
    A, B, E = rng.normal(size=(4, 4)), np.zeros((4, 3)), rng.normal(size=(4, 2))
    A[0, 1] = A[3, 2] = A[0, 3] = 0
    B[[0, 2], 0] = 1, 2
    B[1, 1] = B[3, 2] = B[1, 2] = 0.5
    return A, B, E


SPLIT = [(2, 0), (1,), (3,)], [(0,), (1,), (2,)]


def systems(time):
    A, B, E = matrices()
    X, U, W = Box([-1, -2, -3, -4], [1, 2, 3, 4]), Box([-1, 0, 2], [1, 1, 3]), Box([-1, 0], [1, 1])
    depends = np.hstack([A, B])
    if time == "linear":
        s = LinearSystem(A, B, state_space=X, input_space=U, E=E, c=np.arange(4.0), disturbance=W)
        return s, None

    def f(x, u, w):
        return np.sin(x) @ A.T + u @ B.T + w @ E.T

    if time == "discrete":
        return DiscreteTimeSystem(f, X, U, disturbance=W), depends
    return ContinuousTimeSystem(f, X, U, disturbance=W), depends


@pytest.mark.parametrize("time", ["linear", "discrete", "continuous"])
def test_the_parts_together_are_the_system(time):
    s, depends = systems(time)
    net = split_system(s, *SPLIT, depends=depends, names="abc")
    assert net.system is s and net.names == ("a", "b", "c") and net.reads == "state"
    assert net.neighbours == ((1, 2), (0, 2), (0, 1))
    rng = RNG(1)
    x, u = rng.uniform(s.state_space.lo, s.state_space.hi, (50, 4)), rng.normal(size=(50, 3))
    d = rng.uniform(-1, 1, (50, 2))
    after = []
    for part, xi, (ui, wi) in zip(net.components, net.split(x), net.component_inputs(x, u, d)):
        assert ui.shape[1] == part.n_u and wi.shape[1] == part.n_w
        after.append((part.rhs if time == "continuous" else part.step)(xi, ui, wi))
    want = (s.rhs if time == "continuous" else s.step)(x, u, d)
    assert np.allclose(net.join(after), want, atol=1e-12)
    assert np.array_equal(net.join(net.split(x)), x)
    assert np.array_equal(net.part(x, "a"), x[:, [2, 0]])
    a, b = net.components[0], net.components[1]
    assert a.state_space.hi.tolist() == [3, 1]
    assert b.n_u == 2 and b.input_space.hi.tolist() == [1, 3]  # hears input 2
    assert [i.tolist() for i in net.input_index] == [[0], [1], [2]]
    json = net.to_dict()
    assert json["state_index"] == [[2, 0], [1], [3]] and json["input_index"] == [[0], [1], [2]]


def test_wiring_and_splitting_agree():
    """Two parts wired by interconnect, and the composed system taken apart again."""
    S, U = Box([-1], [1]), Box([-2], [2])
    parts = [
        LinearSystem([[0.5]], [[1.0]], state_space=S, input_space=U, E=[[1.0]]) for _ in range(2)
    ]
    F = np.array([[0.0, 0.1], [0.2, 0.0]])
    net = interconnect(parts, disturbance_coupling=LinearCoupling(F), reads="state")
    assert net.neighbours == ((1,), (0,))
    for index in (net.state_index, net.input_index):
        assert [i.tolist() for i in index] == [[0], [1]]
    back = split_system(net.system, depends=np.hstack([np.eye(2) + F, np.eye(2)]))
    assert back.neighbours == net.neighbours
    x, u = RNG(0).uniform(-1, 1, (2, 20, 2))
    one = [
        n.join([c.step(p, *i) for c, p, i in zip(n.components, n.split(x), pairs)])
        for n, pairs in ((net, net.component_inputs(x, u)), (back, back.component_inputs(x, u)))
    ]
    assert np.allclose(*one)
    # an input coupling hides who decides, unless the caller says so
    kw = dict(input_coupling=LinearCoupling(None, np.eye(2)), input_space=Box([-2, -2], [2, 2]))
    assert interconnect(parts, **kw).input_index is None
    assert interconnect(parts, input_index=[(1,), (0,)], **kw).input_index[0].tolist() == [1]
    with pytest.raises(ValueError, match="input_index"):
        interconnect(parts, input_index=[(0,), (0,)], **kw)


def test_neighbours_of_other_couplings():
    S = Box([-1], [1])
    p = LinearSystem([[0.5]], state_space=S, input_space=Box([], []), E=[[1.0]])
    q = LinearSystem([[0.5]], state_space=S, input_space=Box([], []))
    loop = interconnect([p, q], disturbance_coupling=LinearCoupling([[1.0, 1.0]]))
    assert loop.neighbours == ((0, 1), ())
    any_ = interconnect([p, q], disturbance_coupling=lambda y, d: y[:, 1:] ** 2)
    assert any_.neighbours == ((0, 1), ())  # not known: all that can be


@pytest.mark.parametrize("states", [[(0,), (1,)], [(1,), (0,)]])
def test_contracts_of_a_split_system(states):
    A = np.array([[0.5, 0.2], [0.1, 0.5]])
    S = Box([-1, -2], [1, 2])
    s = LinearSystem(A, state_space=S, input_space=Box([], []))
    net = split_system(s, states, [(), ()])
    good = []
    for i, part in enumerate(net.components):
        near = net.state_index[1 - i]
        good.append(Contract(part.state_space, disturbances=Box(S.lo[near], S.hi[near])))
    assert net.check_contracts(good).holds
    small = [Contract(Box(c.guarantee.lo / 9, c.guarantee.hi / 9)) for c in good]
    assert not net.check_contracts(small).holds


def test_the_initial_set_is_cut_at_the_parts():
    """Two factors for two parts, but of other sizes."""
    s = LinearSystem(
        0.5 * np.eye(3), state_space=Box([-1] * 3, [1] * 3), input_space=Box([], []),
        initial=ProductSet([Box([-1, -1], [1, 1]), Box([-0.05], [0.05])]),
    )  # fmt: skip
    net = split_system(s, [(0,), (1, 2)], [(), ()])
    small = [Contract(Box([-1], [1])), Contract(Box([-0.1, -1], [0.1, 1]))]
    assert not net.check_contracts(small).proven
    good = [Contract(Box([-1], [1])), Contract(Box([-1, -0.1], [1, 0.1]))]
    assert net.check_contracts(good).proven


def test_a_shared_input_cannot_be_chosen_twice():
    from ddma.methods.attractivity_contracts import attractivity_contracts

    U, S, T = Box([-0.5], [0.5]), Box([-1, -1], [1, 1]), Box([-0.5], [0.5])
    s = LinearSystem(0.9 * np.eye(2), [[1.0], [1.0]], state_space=S, input_space=U, c=[0.3, -0.3])
    net = split_system(s, [(0,), (1,)], [(0,), ()])
    assert not net.own_inputs
    points = np.linspace(-0.5, 0.5, 5)[:, None]
    with pytest.raises(ValueError, match="own input"):
        attractivity_contracts(net, [T, T], [20, 20], [points, points])
    assert split_system(systems("linear")[0], *SPLIT).own_inputs is False
    alone = LinearSystem(np.eye(2), np.eye(2), state_space=S, input_space=S)
    assert split_system(alone, [(1,), (0,)], [(1,), (0,)]).own_inputs
    assert interconnect([alone, alone]).own_inputs


def test_input_sets_of_points():
    U = FiniteSet([[0.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
    s = LinearSystem(np.eye(2), np.eye(2), state_space=Box([-1, -1], [1, 1]), input_space=U)
    a, b = split_system(s).components
    assert a.input_space.points.tolist() == [[0], [1]]
    assert b.input_space.points.tolist() == [[1], [2]]


def test_refusals():
    from ddma.core import GaussianNoise, StochasticSystem

    s, depends = systems("discrete")
    assert len(split_system(s).components) == 1  # without a word, all depends on all
    with pytest.raises(ValueError, match="both"):
        split_system(s, SPLIT[0])
    with pytest.raises(ValueError, match="exactly once"):
        split_system(s, [(0, 1), (1, 2, 3)], [(0,), (1, 2)], depends=depends)
    with pytest.raises(ValueError, match="needs a state"):
        split_system(s, [(0, 1, 2, 3), ()], [(0,), (1, 2)], depends=depends)
    with pytest.raises(ValueError, match="distinct"):
        split_system(s, *SPLIT, depends=depends, names="aab")
    with pytest.raises(ValueError, match="shape"):
        split_system(s, depends=np.eye(4))
    with pytest.raises(ValueError, match="misses"):
        split_system(systems("linear")[0], depends=np.eye(4, 7))
    X, U = Box([-1], [1]), Box([], [])
    noisy = StochasticSystem(
        lambda x, u, w, v: x + v, X, U, noise=GaussianNoise([0.0], [[1.0]])
    )  # fmt: skip
    with pytest.raises(TypeError, match="random"):
        split_system(noisy)
