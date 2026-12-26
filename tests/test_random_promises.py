"""Promises with a probability between the parts of a network (core part 14c, R-0241)."""

import dataclasses
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    Contract,
    DiscreteTimeSystem,
    GaussianNoise,
    LinearCoupling,
    LinearSystem,
    Promise,
    SampledNoise,
    StochasticSystem,
    UniformNoise,
    check_component,
    check_contracts,
    estimate_contracts,
    falsify_contracts,
    interconnect,
    joint_probability,
    share_probability,
)
from ddma.methods.promise_control import control_part
from ddma.methods.random_promise_control import FiniteRandomPart, control_random_part

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))

SWAP = LinearCoupling([[0, 1], [1, 0]])
ALWAYS = Box([0.0], [1.0])


class Shared:
    """One uniform number for all parts; ``flip`` turns it round for some of them."""

    def __init__(self, flip):
        self.flip, self.dim = np.asarray(flip, bool), len(flip)

    def sample(self, rng, n):
        s = rng.uniform(size=(n, 1))
        return np.where(self.flip, 1 - s, s)


def level(v, r=0.25):
    return Box([v - r], [v + r])


# ------------------------------------------------------------------------------ the two rules


def test_ten_rooms_product_and_sum():
    assert joint_probability([0.99] * 10) == pytest.approx(0.99**10)
    assert joint_probability([0.99] * 10, [range(10)]) == pytest.approx(0.90)
    # two groups with the same weather inside each
    assert joint_probability([0.9, 0.8, 0.7], [(0, 2), (1,)]) == pytest.approx(0.6 * 0.8)
    assert joint_probability([0.3, 0.4], [(0, 1)]) == 0.0
    with pytest.raises(ValueError):
        joint_probability([0.9, 0.9], [(0,)])
    with pytest.raises(ValueError):
        joint_probability([1.1])


@pytest.mark.parametrize("groups", [None, [range(5)], [(0, 3), (1,), (2, 4)]])
@pytest.mark.parametrize("weights", [None, [1, 2, 3, 4, 5]])
def test_shares_give_back_the_total(groups, weights):
    p = share_probability(0.93, 5, weights=weights, groups=groups)
    assert joint_probability(p, groups) == pytest.approx(0.93, abs=1e-12)
    if weights is None and groups is None:
        assert np.ptp(p) == 0
    if weights is not None and groups != [(0, 3), (1,), (2, 4)]:
        assert np.all(np.diff(p) < 0)  # a larger weight may fail more often


# --------------------------------------------------------------- finite parts, checked by hand


def random_part(rng, n_received, S=3, P=2):
    """Shows 0, 1 or, when it has failed, 2; the received value 0 or 1 chooses the law."""
    T = rng.dirichlet(np.ones(S) * 0.7, size=(n_received, S, P))
    T[..., 2] *= 0.3
    T /= T.sum(axis=-1, keepdims=True)
    return FiniteRandomPart([[0.0], [1.0], [2.0]], [level(0), level(1)], T)


def by_histories(part, q, k):
    """The best probability of never showing 2 for ``k`` more steps against an opponent who picks
    the received value after the input, by walking through all histories."""
    if q == 2:
        return 0.0
    if k == 0:
        return 1.0
    return max(
        min(
            sum(part.laws[r][q, p, q2] * by_histories(part, q2, k - 1) for q2 in range(3))
            for r in range(len(part.laws))
        )
        for p in range(part.laws[0].shape[1])
    )


def assumes(values=(0, 1)):
    """The received value is one of the values (up to 0.25), as a promise."""
    return Promise((tuple((level(v), 0) for v in values),))


def test_the_value_of_a_part_is_the_worst_case_over_reacting_signals():
    rng = np.random.default_rng(1)
    for _ in range(5):
        part = random_part(rng, 2)
        c = control_random_part(part, Contract(ALWAYS, disturbances=assumes(), horizon=3))
        assert np.allclose(c.value, [by_histories(part, q, 3) for q in range(3)], atol=1e-12)


def exact_network(parts, loops, joint, N):
    """The true probability that both parts (each hears the other) never show 2: all states of the
    network, step by step. ``joint(a, b)`` is the joint law of two parts with the laws a and b."""
    now = {(0, 1): 1.0}
    for k in range(N):
        new: dict = {}
        for (q1, q2), mass in now.items():
            laws = []
            for part, loop, q, w in ((parts[0], loops[0], q1, q2), (parts[1], loops[1], q2, q1)):
                u, _ = loop.controller.act([[0, loop.controller.initial[1], k]], [[float(q)]])
                laws.append(part.laws[w][q, int(u[0, 0])])
            J = joint(*laws)
            for a, b in itertools.product(range(2), range(2)):
                new[a, b] = new.get((a, b), 0.0) + mass * J[a, b]
        now = new
    return sum(now.values())


def coupled(flip):
    """Both next states from one uniform number (turned round for the second part)."""

    def joint(a, b):
        cuts = np.unique(np.r_[0, np.cumsum(a), 1 - np.cumsum(b) if flip else np.cumsum(b), 1])
        cuts = cuts[(cuts >= 0) & (cuts <= 1)]
        mid, J = (cuts[1:] + cuts[:-1]) / 2, np.zeros((3, 3))
        i = np.searchsorted(np.cumsum(a), mid).clip(max=2)
        j = np.searchsorted(np.cumsum(b), 1 - mid if flip else mid).clip(max=2)
        np.add.at(J, (i, j), np.diff(cuts))
        return J

    return joint


def test_both_rules_hold_in_random_networks_and_the_product_needs_independence():
    rng = np.random.default_rng(2)
    product_fails = 0
    for _ in range(40):
        parts = [random_part(rng, 2) for _ in range(2)]
        loops = [
            control_random_part(
                part, Contract(ALWAYS, disturbances=assumes(), horizon=3)
            ).closed_loop(Box([q], [q]))
            for part, q in zip(parts, (0, 1))
        ]
        p = [loop.contract.probability for loop in loops]
        assert exact_network(parts, loops, np.outer, 3) >= joint_probability(p) - 1e-12
        for flip in (False, True):
            true = exact_network(parts, loops, coupled(flip), 3)
            assert true >= joint_probability(p, [(0, 1)]) - 1e-12
            product_fails += true < joint_probability(p) - 1e-9
    assert product_fails > 0


def lamp(p_fail):
    """Works (shows 0) until it fails (shows 2); hears its neighbour but does not care."""
    T = np.array([[[1 - p_fail, p_fail]], [[0.0, 1.0]]])
    return FiniteRandomPart([[0.0], [2.0]], [Box([-9.0], [9.0])], [T])


def test_shared_noise_one_in_a_hundred_each():
    contract = Contract(ALWAYS, disturbances=ALWAYS, horizon=1)
    loop = control_random_part(lamp(0.01), contract).closed_loop(Box([0], [0]))
    assert loop.contract.probability == pytest.approx(0.99)
    alone = interconnect([loop] * 2, disturbance_coupling=SWAP, contracts=[loop.contract] * 2)
    r = check_contracts(alone)
    assert r.proven and r.probability == pytest.approx(0.9801) and r.horizon == 1
    assert r.guarantee.results[0] == "R-0241"
    assert r.guarantee.claim.to_dict()["probability"] == r.probability
    # the same random number decides, but in opposite directions: together exactly 0.98
    same = interconnect(
        [loop] * 2,
        disturbance_coupling=SWAP,
        contracts=[loop.contract] * 2,
        noise=Shared([False, True]),
    )
    r = check_contracts(same)
    assert r.proven and r.probability == pytest.approx(0.98)
    assert any(a.name == "own_noise" for a in r.guarantee.assumptions)
    sim = estimate_contracts(same, runs=40_000)
    assert sim.lo <= 0.98 <= sim.hi and not sim.contradicts(r.probability)
    assert sim.contradicts(0.99)


def coin():
    """States: fresh, shows toss 0, shows toss 1, remembers 0, remembers 1, fine, failed. It fails
    exactly when it receives its own toss back one step after showing it."""
    values = [[0.5], [0.0], [1.0], [0.5], [0.5], [0.5], [2.0]]
    laws = np.zeros((3, 7, 1, 7))
    laws[:, 0, 0, [1, 2]] = 0.5
    laws[:, 1, 0, 3] = laws[:, 2, 0, 4] = 1
    laws[:, 5, 0, 5] = laws[:, 6, 0, 6] = 1
    for r, back in enumerate((0, None, 1)):
        for toss in (0, 1):
            laws[r, 3 + toss, 0, 6 if back == toss else 5] = 1
    return FiniteRandomPart(values, [level(0), level(0.5), level(1)], laws)


def test_the_coin_that_comes_back():
    part = coin()
    contract = Contract(ALWAYS, disturbances=assumes((0, 0.5, 1)), horizon=3)
    c = control_random_part(part, contract)
    start = Box([0], [0])
    assert c.probability(start) == 0.0  # against a neighbour that reacts
    for signal in itertools.product(range(3), repeat=3):  # against every signal fixed in advance
        law = np.eye(7)[0]
        for r in signal:
            law = law @ part.laws[r][:, 0]
        assert 1 - law[6] >= 0.5
    echo = np.zeros((3, 3, 1, 3))  # the neighbour passes on what it received
    for r in range(3):
        echo[r, :, 0, r] = 1
    echo = FiniteRandomPart([[0.0], [0.5], [1.0]], part.received, echo)
    back = control_random_part(echo, contract).closed_loop(Box([1], [1]))
    assert back.contract.probability == 1.0
    loops = [c.closed_loop(start), back]
    net = interconnect(
        loops, disturbance_coupling=SWAP, contracts=[loop.contract for loop in loops]
    )
    assert check_contracts(net).probability == 0.0
    assert estimate_contracts(net, runs=300).frequency == 0.0


def test_received_values_without_a_law_are_refused():
    control_random_part(coin(), Contract(ALWAYS, disturbances=ALWAYS, horizon=2))  # all have one
    with pytest.raises(ValueError, match="no law"):
        control_random_part(coin(), Contract(ALWAYS, disturbances=Box([0], [3]), horizon=2))


# ------------------------------------------------------------------------------ parts on a grid


def room(noise, limit=1.0, start=0.0, wide=None):
    wide = limit if wide is None else wide
    quiet = LinearSystem(
        [[0.8]],
        [[1.0]],
        E=[[0.1]],
        state_space=Box([-limit], [limit]),
        input_space=Box([-1], [1]),
        disturbance=Box([-wide], [wide]),
        initial=Box([-start], [start]),
    )
    return StochasticSystem.from_nominal(quiet, noise)


HEAT = np.linspace(-1, 1, 9)
B1 = Box([-1.0], [1.0])


def pair(loop, **more):
    return interconnect(
        [loop] * 2, disturbance_coupling=SWAP, contracts=[loop.contract] * 2, **more
    )


def test_two_rooms_and_a_simulation():
    contract = Contract(B1, disturbances=B1, horizon=5)
    c = control_random_part(room(GaussianNoise(std=[0.35])), contract, HEAT, cells=60)
    net = pair(c.closed_loop())
    r = check_contracts(net)
    sim = estimate_contracts(net, runs=20_000)
    assert r.proven and r.probability == c.probability(Box([0], [0])) ** 2
    assert 0.8 < r.probability < sim.lo and sim.hi < r.probability + 0.05
    with pytest.raises(TypeError, match="estimate_contracts"):
        falsify_contracts(net)
    finer = control_random_part(room(GaussianNoise(std=[0.35])), contract, HEAT, cells=240)
    assert finer.probability(Box([0], [0])) > c.probability(Box([0], [0]))


def test_the_assumed_values_count_not_the_sets_of_the_part():
    contract = Contract(B1, disturbances=B1, horizon=5)
    noise = GaussianNoise(std=[0.35])
    values = [
        control_random_part(room(noise, wide=w), contract, HEAT, cells=30).value
        for w in (0.1, 1.0, 4.0)
    ]
    assert np.array_equal(values[0], values[1]) and np.array_equal(values[1], values[2])
    larger = Contract(B1, disturbances=Box([-3], [3]), horizon=5)
    assert np.all(control_random_part(room(noise), larger, HEAT, cells=30).value < values[0])


def test_with_disturbance_refuses_what_it_cannot_know():
    s = room(GaussianNoise(std=[0.1]))
    one = (np.array([[0.0]]), np.array([[0.1]]), np.zeros((1, 1)), np.zeros((1, 1)))
    target = Box([0], [0.5])
    wide = s.with_disturbance(Box([-2], [2])).landing_range(*one, target)
    own = s.landing_range(*one, target)
    assert wide.lo[0, 0] < own.lo[0, 0] and wide.hi[0, 0] > own.hi[0, 0]
    given = StochasticSystem.from_nominal(
        DiscreteTimeSystem(lambda x, u, w: x + w, B1, B1, disturbance=B1),
        GaussianNoise(std=[0.1]),
        nominal_box=lambda a, b, c, d: (a - 1, b + 1),
    )
    assert given.with_disturbance(Box([-0.5], [0.5])).n_w == 1
    with pytest.raises(ValueError, match="own disturbance set"):
        given.with_disturbance(Box([-2], [2]))


def test_bounded_noise_and_sure_promises_agree():
    """With noise in [-0.1, 0.1] the starts with probability 1 are those that the controller for
    sure promises wins when the noise is a disturbance."""
    limits = [2.0, 1.7, 1.4, 1.2, 1.0]
    table = Promise.timetable([Box([-s], [s]) for s in limits])
    contract = Contract(table, disturbances=table, horizon=8)
    c = control_random_part(
        room(UniformNoise([-0.1], [0.1]), limit=2.0), contract, 0.1213 * HEAT, cells=80
    )
    sure = LinearSystem(
        [[0.8]],
        [[1.0]],
        E=[[0.1, 1.0]],
        state_space=Box([-2], [2]),
        input_space=Box([-1], [1]),
        disturbance=Box([-2, -0.1], [2, 0.1]),
    )
    w = Promise.stack([table, Box([-0.1], [0.1])])
    d = control_part(sure, Contract(table, disturbances=w), 80, 0.1213 * HEAT[:, None])
    assert 0.5 < d.winning_fraction() < 1
    assert np.array_equal(c.value > 1 - 1e-9, d.winning)


@pytest.mark.parametrize("knows", ["time", "received"])
def test_a_deadline_with_a_probability(knows):
    goal = Promise.deadline(Box([-0.5], [0.5]), 4, before=Box([-3], [3]), then=B1)
    contract = Contract(goal, disturbances=goal, horizon=8)
    part = room(GaussianNoise(std=[0.25]), limit=3.0, start=2.0)
    c = control_random_part(part, contract, HEAT, cells=60, knows=knows)
    net = pair(c.closed_loop())
    r = check_contracts(net)
    sim = estimate_contracts(net, runs=4000)
    assert r.proven and 0.6 < r.probability <= sim.hi
    if knows == "received":
        less = control_random_part(part, contract, HEAT, cells=60)
        assert np.all(c.value >= less.value - 1e-12)


def test_a_promise_can_be_smaller_than_proven_but_not_larger():
    contract = Contract(B1, disturbances=B1, horizon=5, probability=0.9)
    c = control_random_part(room(GaussianNoise(std=[0.35])), contract, HEAT, cells=60)
    p = c.probability(Box([0], [0]))
    loop = c.closed_loop()
    assert loop.contract.probability == 0.9 < p

    def ask(probability, horizon, **more):
        k = Contract(more.get("G", B1), disturbances=B1, horizon=horizon, probability=probability)
        return check_component(loop, k, reads="output")

    assert ask(p, 5).proven and ask(0.5, 3).proven
    assert not ask(p + 1e-3, 5).proven and ask(p + 1e-3, 5).holds
    assert not ask(0.5, 6).proven
    assert not ask(0.5, None).proven
    assert not ask(0.5, 5, G=Box([-0.9], [0.9])).proven
    assert "needs a probability" in ask(None, 5).how


def test_sure_and_random_parts_together():
    contract = Contract(B1, disturbances=B1, horizon=5)
    loop = control_random_part(
        room(GaussianNoise(std=[0.35])), contract, HEAT, cells=60
    ).closed_loop()
    wall = LinearSystem(
        [[0.5]],
        E=[[0.5]],
        state_space=B1,
        input_space=Box([], []),
        disturbance=B1,
        initial=Box([0], [0]),
    )
    sure = Contract(B1, disturbances=B1, invariant=B1)
    net = interconnect([loop, wall], disturbance_coupling=SWAP, contracts=[loop.contract, sure])
    r = check_contracts(net)
    assert r.proven and r.probability == pytest.approx(loop.contract.probability)
    assert net.to_dict()["noise_groups"] == [[0], [1]]


# --------------------------------------------------------------------------- the joint noise


def test_groups_of_parts_that_share_noise():
    contract = Contract(B1, disturbances=B1, horizon=5)
    loop = control_random_part(
        room(GaussianNoise(std=[0.35])), contract, HEAT, cells=30
    ).closed_loop()
    s2 = 0.35**2
    ring = LinearCoupling(np.roll(np.eye(3), 1, axis=1))

    def three(**more):
        return interconnect(
            [loop] * 3, disturbance_coupling=ring, contracts=[loop.contract] * 3, **more
        )

    cov = s2 * np.array([[1, 0, 0.5], [0, 1, 0], [0.5, 0, 1]])
    net = three(noise=GaussianNoise(cov=cov))
    assert net.noise_groups == ((0, 2), (1,)) and net.noise_checked
    p = loop.contract.probability
    assert check_contracts(net).probability == pytest.approx(p * (1 - 2 * (1 - p)))
    assert three().noise_groups == ((0,), (1,), (2,))
    with pytest.raises(ValueError, match="correlated"):
        three(noise=GaussianNoise(cov=cov), noise_groups=[["0"], ["1"], ["2"]])
    with pytest.raises(ValueError, match="another law"):
        three(noise=GaussianNoise(cov=2 * cov))
    with pytest.raises(ValueError, match="coordinates"):
        three(noise=GaussianNoise(std=[0.35]))
    with pytest.raises(ValueError, match="noise="):
        three(noise_groups=[["0", "1", "2"]])


def test_a_joint_law_with_other_noise_than_the_parts_have_is_refused():
    contract = Contract(B1, disturbances=B1, horizon=5)

    def loop(noise):
        return control_random_part(room(noise), contract, HEAT, cells=30).closed_loop()

    uniform, gauss = loop(UniformNoise([-0.1], [0.1])), loop(GaussianNoise(std=[0.35]))
    cut = loop(GaussianNoise(std=[0.35], support=Box([-1], [1])))
    lamps = control_random_part(
        lamp(0.01), Contract(ALWAYS, disturbances=ALWAYS, horizon=1)
    ).closed_loop(Box([0], [0]))
    two = Box([-1, -1], [1, 1])
    corr = 0.35**2 * np.array([[1, -0.99], [-0.99, 1]])
    for part, noise in (
        (uniform, GaussianNoise(std=[5, 5])),
        (lamps, GaussianNoise(std=[1, 1])),
        (gauss, UniformNoise([-3, -3], [3, 3])),
        (gauss, GaussianNoise(std=[0.35, 0.35], support=two)),
        (cut, GaussianNoise(std=[0.35, 0.35])),
        (cut, GaussianNoise(cov=corr, support=two)),
    ):
        with pytest.raises(ValueError, match="another law"):
            pair(part, noise=noise)
    with pytest.raises(ValueError, match="correlated"):
        corr2 = 0.35**2 * np.array([[1, 0.5], [0.5, 1]])
        pair(gauss, noise=GaussianNoise(cov=corr2), noise_groups=[["0"], ["1"]])
    for part, noise in (
        (uniform, UniformNoise([-0.1, -0.1], [0.1, 0.1])),
        (cut, GaussianNoise(std=[0.35, 0.35], support=two)),
        (lamps, UniformNoise([0, 0], [1, 1])),
    ):
        net = pair(part, noise=noise)
        assert net.noise_groups == ((0,), (1,)) and net.noise_checked


def test_a_changed_part_loses_its_proof():
    contract = Contract(B1, horizon=5)  # the assumption: the part's own set
    loop = control_random_part(
        room(GaussianNoise(std=[0.35])), contract, HEAT, cells=30
    ).closed_loop()
    assert np.array_equal(loop.contract.disturbances.hi, [1.0])
    assert check_contracts(pair(loop)).proven
    for change in (
        {"noise": GaussianNoise(std=[1.0])},
        {"dynamics": lambda x, u, w, s: 3 * x},
        {"output_map": lambda x: 5 * x[:, :1]},
        {"disturbance": Box([-0.1], [0.1])},
    ):
        assert not check_contracts(pair(dataclasses.replace(loop, **change))).proven
    with pytest.raises(ValueError):
        loop.with_disturbance(Box([-30], [30]))


def test_random_systems_with_box_successors_pickle():
    s = pickle.loads(pickle.dumps(room(GaussianNoise(std=[0.35]))))
    assert s.with_disturbance(Box([-2], [2])).disturbance.support.hi[0] == 2


def test_a_part_that_shows_something_else_than_its_state_is_refused():
    quiet = LinearSystem(
        [[0.8]], [[1.0]], C=[[2.0]], E=[[0.1]], state_space=B1, input_space=B1, disturbance=B1
    )
    part = StochasticSystem.from_nominal(quiet, GaussianNoise(std=[0.35]))
    with pytest.raises(ValueError, match="whole state"):
        control_random_part(part, Contract(B1, horizon=3), HEAT, cells=10)


def test_noise_is_only_for_random_parts():
    part = LinearSystem([[0.5]], state_space=B1, input_space=Box([], []))
    with pytest.raises(ValueError, match="random components"):
        interconnect([part], noise=GaussianNoise(std=[1.0]))


def test_what_is_not_covered_says_so():
    s = room(GaussianNoise(std=[0.1]))
    with pytest.raises(ValueError, match="last step"):
        control_random_part(s, Contract(B1), HEAT, cells=10)
    with pytest.raises(ValueError, match="cells"):
        control_random_part(s, Contract(B1, horizon=3))
    samples = room(SampledNoise(np.zeros((10, 1))))
    with pytest.raises(TypeError, match="only from samples"):
        control_random_part(samples, Contract(B1, horizon=3), HEAT, cells=10)
    with pytest.raises(ValueError):
        Contract(B1, probability=1.5)
    with pytest.raises(ValueError):
        Contract(B1, horizon=-1)


def test_plain_contracts_look_as_before():
    d = Contract(B1).to_dict()
    assert "probability" not in d and "horizon" not in d
    assert Contract(B1, probability=0.9, horizon=3).to_dict()["probability"] == 0.9


# ------------------------------------------------------------------------------ the two papers


def test_lavaei_table_1():
    """The arithmetic of Table 1, and ddma's proven numbers, which must not be below it."""
    import ojcsys2023_lavaei as m

    for n, one, eps, low, _ in m.TABLE.values():
        steps = 0.5 * ((1 + eps) ** n - (1 - eps) ** n)
        assert one**n - steps == pytest.approx(low, abs=6e-5)
    warm = Box([17.0], [18.0])
    contract = Contract(warm, disturbances=Promise.stack([warm, warm]), horizon=5)
    c = control_random_part(m.room(), contract, m.HEAT, cells=60)
    assert c.value.min() > 0.9999 and c.value.min() ** 20 > m.TABLE["rooms"][3]


def test_kazemi_rooms_need_a_better_promise():
    import aaai2024_kazemi as m

    # both neighbours at 17, full heating: the room cannot reach 21
    x = np.array([[17.0]])
    for _ in range(200):
        x = m.step(x, np.array([[1.0]]), np.array([[17.0, 17.0]]))
    assert 19 < x[0, 0] < 21
