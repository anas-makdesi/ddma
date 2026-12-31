"""Goals met with probability 1 from the support of the noise (majumdar2024symbolic, M4.18)."""

import numpy as np
import pytest
from test_stochastic_synthesis import AGAIN

from ddma import RectangularPartition
from ddma.benchmarks import bistable_switch as switch
from ddma.core import Box, DiscreteTimeSystem, FinitePointPartition, FiniteSet
from ddma.core.finite_model.random_abstraction import interval_abstraction
from ddma.core.system.noise import (
    GaussianNoise,
    IndependentNoise,
    SampledNoise,
    Uniform1D,
    UniformNoise,
)
from ddma.core.system.stochastic import StochasticSystem
from ddma.methods.support_games import almost_sure_control, support_boxes
from ddma.synthesis.almost_sure import ListedSupport, almost_sure


def grid(n, box=switch.D):
    return RectangularPartition.uniform(box.lo, box.hi, (n,) * box.dim)


def controlled(number, n):
    S, X = switch.controlled(), grid(n)
    goal, sets = switch.controlled_goal(number, X)
    return almost_sure_control(S, X, FinitePointPartition(S.input_space.points), goal, sets)


def shifted(noise, X=None, clip=None, scale=None, slope=1.0):
    """x+ = slope x + u + (scale) noise with inputs -1 and 1."""
    X = Box([-10.0], [10.0]) if X is None else X
    U = FiniteSet([[-1.0], [1.0]])
    nominal = DiscreteTimeSystem(lambda x, u, w: slope * x + u, X, U)
    return StochasticSystem.from_nominal(
        nominal, noise, scale=scale, nominal_box=lambda a, b, c, d: (slope * a + c, slope * b + d),
        clip_to=clip,
    )  # fmt: skip


# ------------------------------------------------------------------ the printed table
@pytest.mark.parametrize(
    "number, n, printed",
    [(1, 8, 7.0), (1, 16, 6.6), (1, 32, 4.0), (2, 8, 11.0), (2, 16, 6.8), (2, 32, 2.0)],
)
def test_approximation_errors_of_table_1(number, n, printed):
    r = controlled(number, n)
    assert np.all(r.possible[r.sure])
    assert abs(r.error - printed) < 0.1  # printed with one digit, cut or rounded


def test_simulated_runs_meet_goal_2():
    """(GF B -> F C) & (F D -> G !C): in the long run, runs sit in B; so C comes and D never does,
    before or after it."""
    r = controlled(2, 32)
    rng = np.random.default_rng(0)
    q = np.flatnonzero(r.sure)
    lo, hi = r.partition.cell_boxes(rng.choice(q, 30))
    for x0 in lo + rng.random(lo.shape) * (hi - lo):
        xs, memory, us = r.closed_loop(x0, rng, 150)
        assert len(us) == 150  # the controller never runs out of inputs
        seen = [r.propositions(x) for x in xs]
        c = [t for t, s in enumerate(seen) if "C" in s]
        d = [t for t, s in enumerate(seen) if "D" in s]
        b = [t for t, s in enumerate(seen) if "B" in s]
        assert not (c and d)
        assert c or not b or max(b) < 100


# ------------------------------------------------------------------ the two sets
def constant(v):
    return lambda x, *_: np.full((len(x), 1), v)


def test_sets_by_their_definition():
    """A cell is a must successor when, for every value of the noise-free successor and of the scale
    in their ranges, the noise can lead into it; the four extreme pairs decide."""
    rng = np.random.default_rng(1)
    U = FiniteSet([[0.0]])
    found = 0
    for _ in range(300):
        edges = np.unique(rng.integers(-6, 7, 6).astype(float))
        if edges.size < 3:
            continue
        X = RectangularPartition([edges])
        m = np.sort(rng.integers(-8, 9, 2) / 2 + 0.13)
        s = np.sort(rng.integers(0, 4, 2) / 2)
        a, b = np.sort(rng.integers(-6, 7, 2) / 2 + 0.05)
        clip = Box([edges[0]], [edges[-1]]) if rng.random() < 0.5 else None
        nominal = DiscreteTimeSystem(lambda x, u, w: x, Box([-9.0], [9.0]), U)
        S = StochasticSystem.from_nominal(
            nominal,
            UniformNoise([a], [b + 0.01]),
            scale=constant(s[0]),
            nominal_box=lambda *c, m=m: (constant(m[0])(*c), constant(m[1])(*c)),
            scale_box=lambda *c, s=s: (constant(s[0])(*c), constant(s[1])(*c)),
            clip_to=clip,
        )
        g = support_boxes(S, X, FinitePointPartition(U.points))
        low, high = edges[:-1].copy(), edges[1:].copy()
        if clip is not None:
            low[0], high[-1] = -np.inf, np.inf
        ranges = [(r + t * a, r + t * (b + 0.01)) for r in m for t in s]
        must = np.all([(low <= hi) & (high > lo) for lo, hi in ranges], axis=0)
        widest = min(lo for lo, _ in ranges), max(hi for _, hi in ranges)
        may = (low <= widest[1]) & (high > widest[0])
        leaves = clip is None and (widest[0] < edges[0] or widest[1] >= edges[-1])
        assert np.all(g.closed[:, 0] == (leaves or not may.any()))
        if not g.closed[0, 0]:
            for i, W in enumerate(np.eye(X.n_cells, dtype=bool)):
                assert g.meets(True, W)[0, 0] == must[i]
                assert g.meets(False, W)[0, 0] == may[i]
            found += must.any()
    assert found > 50


def test_a_wide_cell_is_a_must_successor():
    """The formula of the source calls no cell here a must successor: the noise-free successor
    ranges over [4, 5], the noise over [-0.1, 0.1], so all states have no successor in common. Yet
    each of them can reach the cell [-5, 5)."""
    S = shifted(UniformNoise([-0.1], [0.1]))
    X = RectangularPartition([[-10.0, -5.0, 5.0, 6.0]])
    g = support_boxes(S, X, FinitePointPartition(S.input_space.points))
    assert not g.none_sure[2, 0]
    assert g.meets(True, np.array([False, True, False]))[2, 0]


@pytest.mark.parametrize(
    "noise, clip",
    [
        (UniformNoise([-0.7], [0.4]), False),
        (UniformNoise([-0.7], [0.4]), True),
        (GaussianNoise(0.1, std=[0.5], support=Box([-0.6], [0.9])), True),
        (GaussianNoise(0.0, std=[0.5]), True),
    ],
)
def test_same_answer_through_the_interval_model(noise, clip):
    """The probabilities of the interval model say nothing more about this question."""
    D = Box([-3.0], [3.0])
    S = shifted(noise, D, D if clip else None, slope=0.9)
    X, U = grid(12, D), FinitePointPartition(S.input_space.points)
    goal = np.arange(12) % 5 == 3
    r = almost_sure_control(S, X, U, AGAIN, {"p0": goal})
    model = interval_abstraction(S, X, U).abstract.stochastic_transitions()
    sets = ListedSupport.of(model)
    # the extra state "outside" is not allowed: the automaton of "again and again p0" cannot tell,
    # but p0 never holds there and the state is never left
    masks = {"p0": np.append(goal, False)}
    np.testing.assert_array_equal(almost_sure(sets, AGAIN, masks).states[:-1], r.sure)
    np.testing.assert_array_equal(
        almost_sure(sets, AGAIN, masks, helped=True).states[:-1], r.possible
    )
    assert r.sure.any()


def test_only_the_support_of_the_noise_counts():
    D = Box([-3.0], [3.0])
    X = grid(24, D)
    masks = []
    for noise in (
        UniformNoise([-0.4], [0.4]),
        GaussianNoise(0.0, std=[0.01], support=Box([-0.4], [0.4])),
        IndependentNoise([Uniform1D(-0.4, 0.4)]),
    ):
        S = shifted(noise, D, slope=0.8)
        U = FinitePointPartition(S.input_space.points)
        masks.append(almost_sure_control(S, X, U, AGAIN, {"p0": Box([0.0], [1.0])}))
    for r in masks[1:]:
        np.testing.assert_array_equal(r.sure, masks[0].sure)
        np.testing.assert_array_equal(r.possible, masks[0].possible)


def test_the_grid_may_be_left_only_against_the_controller():
    """Without a boundary the outermost cells are closed; a pair from which every state can leave
    is lost also with a helpful opponent."""
    S = shifted(UniformNoise([-0.2], [0.2]), Box([-3.0], [3.0]))
    g = support_boxes(S, grid(6, Box([-3.0], [3.0])), FinitePointPartition(S.input_space.points))
    # cell [2, 3) with u = 1 goes to [2.8, 4.2]; cell [1, 2) to [1.8, 3.2]
    assert g.closed[5, 1] and g.lost[5, 1] and g.closed[4, 1] and not g.lost[4, 1]
    assert not g.closed[3, 1]


def test_sets_cut_through_cells_and_enabled():
    """A set that cuts a cell leaves its label open."""
    D = Box([-3.0], [3.0])
    S, X = shifted(UniformNoise([-0.4], [0.4]), D, D), grid(12, D)
    U = FinitePointPartition(S.input_space.points)
    r = almost_sure_control(S, X, U, AGAIN, {"p0": Box([0.1], [0.4])})
    assert r.possible.all() and not r.sure.any()
    assert r.error == pytest.approx(6.0)
    off = np.zeros((12, 2), bool)
    r = almost_sure_control(S, X, U, AGAIN, {"p0": Box([0.0], [1.0])}, enabled=off)
    assert not r.possible.any()
    u, memory = r.choose([0.2])
    assert u is None and memory == 0


def test_refused_systems():
    U = FinitePointPartition([[-1.0], [1.0]])
    X = grid(6, Box([-3.0], [3.0]))
    with pytest.raises(TypeError, match="every value of a box"):
        support_boxes(shifted(SampledNoise(np.zeros((5, 1)))), X, U)
    with pytest.raises(TypeError, match="StochasticSystem"):
        nominal = DiscreteTimeSystem(lambda x, u, w: x, Box([-3.0], [3.0]), Box([-1.0], [1.0]))
        support_boxes(nominal, X, U)
    with pytest.raises(TypeError, match="RectangularPartition"):
        support_boxes(shifted(UniformNoise([-1.0], [1.0])), U, U)
    with pytest.raises(ValueError, match="boundary"):
        support_boxes(shifted(UniformNoise([-1.0], [1.0]), clip=Box([-1.0], [1.0])), X, U)
    with pytest.raises(ValueError, match="one boolean per cell"):
        S = shifted(UniformNoise([-1.0], [1.0]))
        almost_sure_control(S, X, U, AGAIN, {"p0": np.ones(5, bool)})


def test_unbounded_ranges_are_refused():
    """x+ = log(x) + noise has no lowest successor on the cell [0, 1)."""
    D = Box([0.0], [4.0])
    U = FiniteSet([[0.0]])
    nominal = DiscreteTimeSystem(lambda x, u, w: np.log(x), D, U)

    def box(a, b, c, d):
        with np.errstate(divide="ignore"):
            return np.log(a), np.log(b)

    S = StochasticSystem.from_nominal(
        nominal, GaussianNoise(0.0, std=[0.5]), nominal_box=box, clip_to=D
    )
    with pytest.raises(ValueError, match="finite"):
        support_boxes(S, grid(4, D), FinitePointPartition(U.points))


def test_a_grid_that_is_exactly_invariant_is_not_left():
    """x+ = x / 2 + noise on [-1, 1] keeps [-2, 2]; the last cells reach the edges exactly."""
    U = FiniteSet([[0.0]])
    D = Box([-2.0], [2.0])
    nominal = DiscreteTimeSystem(lambda x, u, w: 0.5 * x, D, U)
    S = StochasticSystem.from_nominal(
        nominal, UniformNoise([-1.0], [1.0]), nominal_box=lambda a, b, c, d: (0.5 * a, 0.5 * b)
    )
    r = almost_sure_control(
        S, grid(8, D), FinitePointPartition(U.points), AGAIN, {"p0": np.arange(8) == 4}
    )
    assert r.sure.all()
