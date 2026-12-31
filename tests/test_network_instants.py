"""Networks with controllers that react at once, or act at fixed times (R-0376)."""

import dataclasses
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from ddma.core import (
    Box,
    ContinuousTime,
    ContinuousTimeSystem,
    Contract,
    Coupling,
    DirectOutput,
    DiscreteTime,
    DiscreteTimeSystem,
    LinearCoupling,
    LinearSystem,
    SampledFrom,
    interconnect,
    time_scope,
)
from ddma.methods.given_controller import FinishedController, check_controller, pid_controller


def free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def linear(A, B, C=None, D=None, E=None, time=None, **kw):
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    n_w = 0 if E is None else np.atleast_2d(E).shape[1]
    kw = {"disturbance": free(n_w)} | kw if n_w else kw
    return LinearSystem(
        A, B, free(len(A)), free(B.shape[1]), C=C, D=D, E=E, time=time or DiscreteTime(), **kw
    )


def tank(**kw):
    """x' = u + w: what flows in, plus a leak."""
    return linear([[0.0]], [[1.0]], E=[[1.0]], time=ContinuousTime(), **kw)


SWAP = LinearCoupling(F_y=[[0, 1], [1, 0]])
D1 = DiscreteTime(1.0)


def test_a_pi_controller_that_acts_every_second_by_hand():
    # x' = u, u = -(0.5 x + 0.1 I), I+ = I + x: from x = 1, I = 0
    # u = -0.5, so x(1) = 0.5, I = 1; then u = -0.25 - 0.1 = -0.35, so x(2) = 0.15, I = 1.5
    plant = linear([[0.0]], [[1.0]], time=ContinuousTime())
    pi = linear([[1.0]], [[1.0]], C=[[-0.1]], D=[[-0.5]], time=DiscreteTime(1.0))
    net = interconnect([plant, pi], names=["tank", "PI"], input_coupling=SWAP, input_space=free(0))
    x = net.system.simulate([1.0, 0.0], np.zeros((2, 0)))
    assert np.allclose(x, [[1, 0], [0.5, 1], [0.15, 1.5]], atol=1e-12)
    assert net.sampled == (1,) and net.neighbours == ((1,), (0,))
    assert net.system.time == DiscreteTime(1.0)
    assert time_scope(net.system).kind == "sampling_instants"
    assert net.system.time.sampled_from.scheme == "exact"
    assert net.system.time.sampled_from.disturbance == "none"
    # the command is that of the same instant, and needs no external input to be known
    assert np.allclose(net.system.output([1.0, 0.0]), [1.0, -0.5])
    one = net.linear_system()
    assert np.allclose(one.A, [[0.5, -0.1], [1, 1]]) and np.allclose(one.C, [[1, 0], [-0.5, -0.1]])
    assert net.to_dict()["sampled"] == [1]


def test_the_same_loop_in_discrete_time_is_that_of_the_finished_controller():
    plant = linear([[1.2]], [[1.0]], E=[[1.0]], disturbance=Box([-0.1], [0.1]), name="plant")
    pi = pid_controller(0.8, 0.2, tau=1.0, limits=1.0, integral_limits=2.0, target=0.3)
    net = interconnect(
        [plant, pi.as_system()],
        input_coupling=SWAP,
        input_space=free(0),
        disturbance_coupling=LinearCoupling(F_v=[[1.0]]),
        disturbance=Box([-0.1], [0.1]),
    )
    known = dataclasses.replace(plant, input_space=Box([-1], [1]))
    loop = check_controller(known, pi, Box([-3], [3]), [8], memory_cells=5, inputs=None).loop
    rng = np.random.default_rng(0)
    z = rng.uniform(-3, 3, (200, 2)) * [1, 0.6]
    w = rng.uniform(-0.1, 0.1, (200, 1))
    assert np.allclose(net.system.step(z, np.zeros((200, 0)), w), loop.step(z, w), atol=1e-14)
    assert np.allclose(net.components[1].initial.lo, 0)


def test_controllers_without_memory_and_with_a_first_memory():
    p = pid_controller(2.0, tau=0.5, limits=1.0).as_system(0.5)
    assert p.n_x == 0 and np.allclose(p.output(np.zeros((2, 0)), [[0.2], [3.0]]), [[-0.4], [-1.0]])
    net = interconnect(
        [linear([[0.0]], [[1.0]], time=ContinuousTime()), p],
        input_coupling=SWAP,
        input_space=free(0),
    )
    assert np.allclose(net.system.step([[0.2], [3.0]], None), [[0.0], [2.5]])
    d = pid_controller(1.0, kd=1.0, tau=1.0, limits=1.0, filter_time=0.5).as_system(1.0)
    assert np.isinf(d.initial.hi[0])  # the first memory depends on the first reading
    gain = FinishedController([[2.0]]).as_system()
    assert isinstance(gain, LinearSystem) and gain.output(np.zeros(0), [1.5]) == 3.0


def random_parts(rng, times):
    """Three linear parts; the outputs of part 0 need no input, 1 reads 0, 2 reads both."""
    parts = []
    for i, t in enumerate(times):
        A = rng.normal(size=(2, 2)) * 0.5
        parts.append(
            linear(
                A, rng.normal(size=(2, 2)), C=rng.normal(size=(2, 2)),
                D=None if i == 0 else rng.normal(size=(2, 2)), E=rng.normal(size=(2, 1)),
                c=rng.normal(size=2), time=t,
            )
        )  # fmt: skip
    F = rng.normal(size=(6, 6))
    F[2:4, 2:] = 0  # part 1 reads part 0
    F[4:, 4:] = 0  # part 2 reads parts 0 and 1
    return parts, dict(
        input_coupling=LinearCoupling(F, rng.normal(size=(6, 2))),
        input_space=free(2),
        disturbance_coupling=LinearCoupling(rng.normal(size=(3, 6)), rng.normal(size=(3, 1))),
        disturbance=free(1),
    )


D, C = DiscreteTime(0.3), ContinuousTime()


@pytest.mark.parametrize("times", [(D, D, D), (C, C, C), (C, D, D), (D, C, C), (C, D, C)])
def test_linear_networks_against_the_equations(times):
    """The outputs against the solution of y = C x + D u(y), and one step against small steps."""
    rng = np.random.default_rng(3)
    parts, wiring = random_parts(rng, times)
    net = interconnect(parts, **wiring)
    assert [list(o) for o in net.order] == [[2, 3], [4, 5]]
    x, v, d = rng.normal(size=6), rng.normal(size=2), rng.normal(size=1)

    def big(name):
        M = [getattr(p, name) for p in parts]
        out = np.zeros((sum(m.shape[0] for m in M), sum(m.shape[1] for m in M)))
        r = c = 0
        for m in M:
            out[r : r + m.shape[0], c : c + m.shape[1]] = m
            r, c = r + m.shape[0], c + m.shape[1]
        return out

    F, G = wiring["input_coupling"].F_y, wiring["input_coupling"].F_v
    y = np.linalg.solve(np.eye(6) - big("D") @ F, big("C") @ x + big("D") @ G @ v)
    assert np.allclose(net.system.output(x, v), y)
    one = net.linear_system()
    assert np.allclose(one.output(x, v), y)
    move = "rhs" if times == (C, C, C) else "step"
    got = getattr(net.system, move)(x, v, d)
    assert np.allclose(getattr(one, move)(x, v, d), got, atol=1e-12)

    held = np.repeat([t is D for t in times], 2)

    def rate(z, y0):
        """Rates of all states, with the outputs of the sampled parts at y0."""
        keep = np.diag((~held).astype(float))
        rhs = keep @ (big("C") @ z + big("D") @ G @ v) + held * y0
        y = np.linalg.solve(np.eye(6) - keep @ big("D") @ F, rhs)
        u, w = F @ y + G @ v, wiring["disturbance_coupling"](y, d)
        return big("A") @ z + big("B") @ u + big("E") @ w + np.concatenate([p.c for p in parts])

    want = rate(x, y)
    if D in times and C in times:
        z, n = x.copy(), 200
        for _ in range(n):  # the midpoint rule
            half = np.where(held, z, z + 0.15 / n * rate(z, y))
            z = np.where(held, z, z + 0.3 / n * rate(half, y))
        want = np.where(held, want, z)
    assert np.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("times", [(C, D, D), (C, D, C)])
def test_exact_and_numerical_steps_agree(times):
    rng = np.random.default_rng(5)
    parts, wiring = random_parts(rng, times)
    exact = interconnect(parts, **wiring)
    a = wiring["input_coupling"]
    wiring["input_coupling"] = Coupling(lambda y, v: y @ a.F_y.T + v @ a.F_v.T, a.F_y)
    other = interconnect(parts, substeps=40, **wiring)
    assert other.system.time.sampled_from.scheme == "numerical"
    x, v, d = rng.normal(size=(5, 6)), rng.normal(size=2), rng.normal(size=1)
    assert np.allclose(exact.system.step(x, v, d), other.system.step(x, v, d), atol=1e-6)
    with pytest.raises(TypeError, match="couplings must be linear"):
        other.linear_system()


def test_a_nonlinear_plant_moves_between_the_actions():
    """x1' = -x1^2 + x2 and x2' = u act on each other all the time, the controller each 0.2."""
    a = ContinuousTimeSystem(lambda x, u, w: -(x**2) + u, free(1), free(1))
    b = ContinuousTimeSystem(lambda x, u, w: u, free(1), free(1))
    k = pid_controller(1.0, 0.5, tau=0.2, limits=0.4, integral_limits=1.0).as_system(0.2)
    net = interconnect(
        [a, k, b],
        input_coupling=LinearCoupling(F_y=[[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
        input_space=free(0),
    )
    got = net.system.step([1.0, 0.1, 0.5], None)
    u = np.clip(-1.0 - 0.05, -0.4, 0.4)
    z = np.array([1.0, 0.5])
    for _ in range(4000):
        z = z + 0.2 / 4000 * np.array([-(z[0] ** 2) + z[1], u])
    # e = 0 - x1 = -1, so the integral goes from 0.1 to -0.1
    assert np.allclose(got, [z[0], 0.1 - 0.2, z[1]], atol=1e-4)
    assert "Runge-Kutta" in net.system.time.sampled_from.method


def test_loops_at_the_same_instant_are_refused_by_name():
    direct = linear([[0.5]], [[1.0]], D=[[0.5]])
    slow = linear([[0.5]], [[1.0]])
    ring = LinearCoupling(F_y=[[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    names = ["a", "b", "c"]
    with pytest.raises(ValueError, match="'a', 'b', 'c' need each other's.*'a' -> 'b' -> 'c'"):
        interconnect([direct] * 3, names=names, input_coupling=ring, input_space=free(0))
    interconnect([direct, slow, direct], input_coupling=ring, input_space=free(0))
    # also when only one of the two acts at fixed times
    plant = linear([[0.0]], [[1.0]], D=[[1.0]], time=ContinuousTime())
    pi = linear([[1.0]], [[1.0]], D=[[-0.5]], time=DiscreteTime(1.0))
    with pytest.raises(ValueError, match="same instant"):
        interconnect([plant, pi], input_coupling=SWAP, input_space=free(0))
    # two parts that read each other through different channels are no loop
    two = linear(np.eye(2), np.eye(2), D=[[0, 0], [1.0, 0]])
    F = np.zeros((4, 4))
    F[0, 2] = F[2, 0] = 1  # each reads the first output of the other, which needs no input
    assert len(
        interconnect([two, two], input_coupling=LinearCoupling(F), input_space=free(0)).order
    )
    # a plain function may read everything; a Coupling says what it reads
    with pytest.raises(ValueError, match="same instant"):
        interconnect([slow, direct], input_coupling=lambda y, v: y[:, ::-1], input_space=free(0))
    interconnect(
        [slow, direct],
        input_coupling=Coupling(lambda y, v: y[:, ::-1], [[0, 1], [1, 0]]),
        input_space=free(0),
    )


def test_an_output_without_a_link_beside_one_with_a_link():
    two = linear(np.eye(2), np.eye(2), D=[[0, 0], [1.0, 0]])  # y = (x1, x2 + u1)
    F = np.zeros((4, 4))
    F[0, 2] = F[2, 0] = 1
    net = interconnect([two, two], input_coupling=LinearCoupling(F), input_space=free(0))
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(net.system.output(x), [1, 5, 3, 5])
    assert np.allclose(net.linear_system().output(x), [1, 5, 3, 5])
    assert np.allclose(net.system.step(x, None), [4, 2, 4, 4])
    shown = interconnect(
        [two, two], names="ab", outputs="b", input_coupling=LinearCoupling(F), input_space=free(0)
    )
    assert np.allclose(shown.system.output(x), [3, 5]) and shown.system.output_space.dim == 2
    assert np.allclose(shown.linear_system().output(x), [3, 5])
    with pytest.raises(ValueError, match="not both"):
        interconnect([two], outputs=["0"], output_map=lambda x: x)


def test_a_wrong_claim_about_a_link_is_found():
    slow = linear([[0.5]], [[1.0]])
    liar = DiscreteTimeSystem(
        lambda x, u, w: x, free(1), free(1), output_map=DirectOutput(lambda x, u: x + u, [[0]])
    )
    net = interconnect([slow, liar], input_coupling=SWAP, input_space=free(0))
    assert np.allclose(net.system.output([1.0, 1.0]), [1, 2])  # a chain: right all the same
    net = interconnect([liar, liar], input_coupling=SWAP, input_space=free(0))
    with pytest.raises(ValueError, match="leaves out a link"):
        net.system.step([1.0, 1.0], None)
    direct = linear([[0.5]], [[1.0]], D=[[0.5]])
    net = interconnect(
        [slow, direct], input_coupling=Coupling(lambda y, v: y[:, ::-1], np.zeros((2, 2))),
        input_space=free(0),
    )  # fmt: skip
    assert net.system.step([1.0, 1.0], None).shape == (2,)  # here the order is right by luck
    net = interconnect(
        [direct, direct], input_coupling=Coupling(lambda y, v: y[:, ::-1], np.zeros((2, 2))),
        input_space=free(0),
    )  # fmt: skip
    with pytest.raises(ValueError, match="leaves out a link"):
        net.system.step([1.0, 1.0], None)
    with pytest.raises(ValueError, match="one row per output"):
        bad = DirectOutput(lambda x, u: x + u, [[1, 1]])
        interconnect([dataclasses.replace(liar, output_map=bad)])


def test_what_cannot_be_wired_together():
    plant = linear([[0.0]], [[1.0]], time=ContinuousTime())

    def part(time):
        return linear([[1.0]], [[1.0]], time=time)

    for time, why in (
        (DiscreteTime(), "must act at fixed times"),
        (DiscreteTime(durations=(1.0, 2.0)), "must act at fixed times"),
        (DiscreteTime(1.0, sampled_from=SampledFrom("exact")), "not held between"),
    ):
        with pytest.raises(ValueError, match=why):
            interconnect([plant, part(time)])
    with pytest.raises(ValueError, match="different sampling periods"):
        interconnect([plant, part(DiscreteTime(1.0)), part(DiscreteTime(2.0))])
    pi = linear([[1.0]], [[1.0]], D=[[-0.5]], time=DiscreteTime(1.0))
    with pytest.raises(ValueError, match='use reads="output"'):
        interconnect([plant, pi], reads="state")


def test_contracts_ask_for_joined_parts():
    """Each room with its controller is one part; then contracts work as before."""
    pi = linear([[0.5]], [[1.0]], C=[[-0.1]], D=[[-0.6]])
    room = linear([[1.0]], [[1.0]], E=[[0.1]], disturbance=Box([-1], [1]))
    all_four = interconnect(
        [room, pi, room, pi],
        input_coupling=LinearCoupling(F_y=np.kron(np.eye(2), [[0, 1], [1, 0]])),
        input_space=free(0),
        disturbance_coupling=LinearCoupling(F_y=[[0, 0, 1, 0], [1, 0, 0, 0]]),
        disturbance=free(0),
    )
    box = Contract(Box([-1], [1]), disturbances=Box([-1], [1]))
    with pytest.raises(NotImplementedError, match="Join each controller"):
        all_four.check_contracts([box, None, box, None])
    joined = interconnect(
        [room, pi],
        input_coupling=SWAP,
        input_space=free(0),
        disturbance_coupling=LinearCoupling(F_v=[[1.0]]),
        disturbance=Box([-1], [1]),
        outputs=["0"],
        initial=Box([0, 0], [0, 0]),
    ).linear_system()
    # |x+| <= 0.4 + 0.1 * 2 + 0.1 = 0.7 and |I+| <= 1 + 0.5 * 2 = 2 on |x| <= 1, |I| <= 2
    box = dataclasses.replace(box, invariant=Box([-1, -2], [1, 2]))
    two = interconnect(
        [joined, joined], disturbance_coupling=SWAP, disturbance=free(0), contracts=[box, box]
    )
    assert two.check_contracts().proven
    x = np.array([0.5, 0.2, -0.4, 0.1])
    assert np.allclose(two.system.step(x, None), all_four.system.step(x, None))


def test_sampled_networks_are_refused_by_methods_for_single_parts():
    plant = linear([[-1.0]], [[1.0]], time=ContinuousTime())
    slow = linear([[0.5]], [[1.0]], time=DiscreteTime(1.0))
    net = interconnect([plant, slow], reads="state")
    with pytest.raises(NotImplementedError, match="fixed times"):
        net.check_contracts([None, None])
    assert np.allclose(net.linear_system().A, np.diag([np.exp(-1), 0.5]))
    assert np.allclose(net.system.step([1.0, 1.0], [0.0, 0.0]), [np.exp(-1), 0.5])


def test_the_link_to_continuous_time_is_kept_whatever_the_order():
    link = SampledFrom("numerical")
    a = linear([[1.0]], [[1.0]], time=DiscreteTime(1.0, sampled_from=link))
    b = linear([[1.0]], [[1.0]], time=DiscreteTime(1.0))
    for parts in ([a, b], [b, a]):
        assert interconnect(parts).system.time.sampled_from is link


def test_direct_outputs_as_records():
    s = linear([[0.5]], [[1.0]], D=[[2.0]])
    again = pickle.loads(pickle.dumps(s))
    assert again.output([1.0], [1.0]) == 3.0
    assert s.output_space is None
    with pytest.raises(TypeError, match="H\\(x\\) is not defined"):
        s.as_discrete_time_system().output([1.0])
    assert s.as_discrete_time_system().output([1.0], [1.0]) == 3.0
    own = DiscreteTimeSystem(
        lambda x, u, w: x, free(1), free(1), output_map=DirectOutput(lambda x, u: x * u)
    )
    assert own.output_space is None and own.to_dict()["output"] == "direct_output"
    assert np.allclose(own.output([[1.0], [2.0]], [[3.0], [4.0]]), [[3], [8]])


def test_sampled_parts_that_read_each_other_are_no_sample_of_the_real_network():
    # x_i' = 1.5 x_j + u_i, u_i = -2.5 x_i(k). From (1, 1): joined first 0; really -1.3211
    plant = linear([[0.0]], [[1.0]], E=[[1.5]], time=ContinuousTime())
    gain = linear(np.zeros((0, 0)), np.zeros((0, 1)), C=np.zeros((1, 0)), D=[[-2.5]], time=D1)
    pair = interconnect(
        [plant, gain], input_coupling=SWAP, input_space=free(0), outputs=["0"],
        disturbance_coupling=LinearCoupling(F_v=[[1.0]]), disturbance=free(1),
    ).linear_system()  # fmt: skip
    joined = interconnect([pair, pair], disturbance_coupling=SWAP, disturbance=free(0))
    real = interconnect(
        [plant, gain, plant, gain],
        input_coupling=LinearCoupling(F_y=np.kron(np.eye(2), [[0, 1], [1, 0]])),
        input_space=free(0),
        disturbance_coupling=LinearCoupling(F_y=[[0, 0, 1, 0], [1, 0, 0, 0]]),
        disturbance=free(0),
    )
    assert np.allclose(joined.system.step([1.0, 1.0], None), 0)
    assert np.allclose(real.system.step([1.0, 1.0], None), -1.32112605)
    assert time_scope(pair).kind == time_scope(real.system).kind == "sampling_instants"
    assert time_scope(joined.system).kind == "steps"
    assert "'0' reads '1'" in joined.system.time.sampled_from.method
    assert joined.linear_system().n_w == 0  # an empty set of disturbances is none


def test_side_by_side_the_weakest_link_counts():
    def part(link):
        return linear([[1.0]], [[1.0]], time=DiscreteTime(1.0, sampled_from=link))

    exact, rough = SampledFrom("exact"), SampledFrom("numerical", disturbance="none")
    for links in ((exact, rough), (rough, exact), (None, exact, rough)):
        got = interconnect([part(k) for k in links]).system.time.sampled_from
        assert (got.scheme, got.disturbance) == ("numerical", "constant")


def test_values_that_are_not_known_yet_do_no_harm():
    # u1 = v, u2 = 1 / y1 in one part with y = u: from v = 2 the outputs are 2 and 0.5
    part = linear(np.zeros((0, 0)), np.zeros((0, 2)), C=np.zeros((2, 0)), D=np.eye(2))
    net = interconnect(
        [part],
        input_coupling=Coupling(
            lambda y, v: np.column_stack([v[:, 0], 1 / y[:, 0]]), [[0, 0], [1, 0]]
        ),
        input_space=free(1),
    )
    with np.errstate(all="raise"):
        assert np.allclose(net.system.output(np.zeros(0), [2.0]), [2, 0.5])


def test_a_wrong_claim_about_the_external_input_is_found():
    liar = DiscreteTimeSystem(
        lambda x, u, w: x, free(1), free(1), output_map=DirectOutput(lambda x, u: x + u, [[0]])
    )
    net = interconnect([liar])
    assert net.system.step([0.0], [0.0]) == 0
    with pytest.raises(ValueError, match="leaves out a link"):
        net.system.step([0.0], [5.0])


def test_a_controller_that_only_adds_up_does_not_react_at_once():
    k = pid_controller(0.0, 0.5, tau=1.0, limits=1.0, integral_limits=4.0).as_system(1.0)
    assert np.allclose(k.output([[1.0], [3.0]]), [[0.5], [1.0]]) and k.output([1.0]).shape == (1,)
    interconnect([linear([[0.0]], [[1.0]], time=ContinuousTime()), k], reads="state")


def test_systems_made_from_one_with_a_direct_output():
    from ddma.core import SwitchedSystem
    from ddma.core.system.durations import with_durations

    c = ContinuousTimeSystem(
        lambda x, u, w: u, free(1), free(1), output_map=DirectOutput(lambda x, u: x + u, [[1]])
    )
    timed = with_durations(c, (0.5, 1.0))
    assert np.allclose(timed.output([1.0], [1.0, 0.5]), [2.0])
    assert timed.output_map.depends.tolist() == [[True, False]]
    s = SwitchedSystem.from_inputs(c, [[0.5], [1.0]])
    assert np.allclose(s.mode_system(1).output([1.0]), [2.0])
    assert np.allclose(s.output([[1.0], [1.0]], [0, 1]), [[1.5], [2.0]])
    with pytest.raises(TypeError, match="environment"):
        SwitchedSystem.from_inputs(c, [[0.5], [1.0]], chosen_by="environment")


def test_simulate_without_inputs_refuses_inputs():
    s = linear([[0.5]], np.zeros((1, 0)))
    assert np.allclose(s.simulate([1.0], np.zeros((2, 0)))[:, 0], [1, 0.5, 0.25])
    with pytest.raises(ValueError):
        s.simulate([1.0], np.zeros((3, 2)))


def test_small_gain_reads_the_same_wiring_in_both_forms():
    from ddma.methods.small_gain import PowerGain, compose

    gain = SimpleNamespace(rho_int=PowerGain(0.5), eps=0.1, sigma=None)
    slow = linear([[0.5]], [[1.0]], E=[[1.0]])
    direct = linear([[0.5]], [[1.0]], D=[[1.0]], E=[[1.0]])
    own = Coupling(lambda y, d: y, np.eye(2))
    net = interconnect([slow, slow], disturbance_coupling=own, disturbance=free(0))
    with pytest.raises(ValueError, match="own neighbour"):
        compose([gain, gain], net)
    net = interconnect([slow, direct], disturbance_coupling=SWAP, disturbance=free(0))
    with pytest.raises(NotImplementedError, match="depends directly"):
        compose([gain, gain], net)


def test_a_value_that_is_infinite_outside_the_input_set_refuses_nothing():
    # 1 / u is infinite at 0, which is not an allowed input; by hand: 1/2, 1, 2 * 1, 2 * 2
    inverse = DiscreteTimeSystem(
        lambda x, u, w: x, free(1), free(1), output_map=DirectOutput(lambda x, u: 1 / u)
    )
    slow, twice = linear([[0.5]], [[1.0]]), linear([[0.0]], [[0.0]], C=[[0.0]], D=[[2.0]])
    F = np.zeros((4, 4))
    F[2, 1] = F[3, 2] = 1
    net = interconnect(
        [inverse, slow, twice, twice],
        input_coupling=LinearCoupling(F_y=F, F_v=[[1.0], [0.0], [0.0], [0.0]]),
        input_space=Box([0.5], [3.0]),
    )
    assert np.allclose(net.system.output([0.0, 1.0, 0.0, 0.0], [2.0]), [0.5, 1, 2, 4])


def test_steps_of_chosen_length_are_kept_in_every_order():
    from ddma.core.system.durations import with_durations

    flow = LinearSystem([[-1.0]], [[1.0]], free(1), free(1), time=ContinuousTime())
    chosen, plain = with_durations(flow, (0.5, 1.0)), linear([[0.5]], [[1.0]])
    for parts in ([chosen, plain], [plain, chosen]):
        time = interconnect(parts).system.time
        assert tuple(time.durations) == (0.5, 1.0)
        assert time_scope(interconnect(parts).system).kind == "chosen_instants"
    # two of them may take steps of different length: no common instants
    assert time_scope(interconnect([chosen, chosen]).system).kind == "steps"


def test_a_sampled_part_that_disturbs_itself_is_no_sample():
    # x' = w with w = x: held over a period 1 becomes 2, really e = 2.718
    link = DiscreteTime(1.0, sampled_from=SampledFrom("exact"))
    part = linear([[1.0]], [[1.0]], E=[[1.0]], time=link)
    loop = interconnect([part], disturbance_coupling=LinearCoupling([[1.0]]), disturbance=free(0))
    assert loop.system.step([1.0], [0.0]) == 2 and time_scope(loop.system).kind == "steps"
    # fed back to its input it is a controller that acts at fixed times
    held = interconnect([part], input_coupling=LinearCoupling([[1.0]]), input_space=free(0))
    assert time_scope(held.system).kind == "sampling_instants"


def test_the_mode_systems_claim_no_wrong_output_set():
    from ddma.core import SwitchedSystem

    one = Box([-1.0], [1.0])
    s = DiscreteTimeSystem(
        lambda x, u, w: x, one, free(1), output_map=DirectOutput(lambda x, u: x + u)
    )
    modes = SwitchedSystem.from_inputs(s, [[5.0], [1.0]])
    assert modes.mode_system(0).output([1.0]) == 6
    assert modes.mode_system(0).output_space is None
    with pytest.raises(ValueError, match="unknown mode"):
        modes.output([1.0], -1)
