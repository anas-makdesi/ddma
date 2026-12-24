"""ddma.methods.reaction_diffusion (Le Coënt and Fribourg 2020; R-0165)."""

import itertools

import numpy as np
import pytest

from ddma.methods.reaction_diffusion import (
    DiffusionSystem,
    HorizonPlanner,
    Reaction,
    SpaceReduction,
    bistable_reaction,
    certify_plan,
    interpolation,
    pair_average,
    reaction_diffusion,
    source_euler_error,
    source_substep_limit,
)

REACTION = bistable_reaction(0.3)
LEVELS = [0, 0.2, 0.4, 0.6, 0.8, 1]


def equation(points, levels=LEVELS, sigma=1.0):
    return reaction_diffusion(points, REACTION, levels, sigma=sigma, length=4)


def corners(n):
    return np.array(list(itertools.product([0.0, 1.0], repeat=n)))


@pytest.mark.parametrize("theta", [0.1, 0.3, 0.5, 0.9])
def test_bistable_bounds_are_the_exact_ranges(theta):
    r = bistable_reaction(theta)
    y = np.linspace(0, 1, 100001)
    d1 = -3 * y**2 + 2 * (1 + theta) * y - theta
    d2 = 2 * (1 + theta) - 6 * y
    assert np.allclose(np.gradient(r.f(y), y)[1:-1], d1[1:-1], atol=1e-6)
    assert r.slope == pytest.approx((d1.min(), d1.max()), abs=1e-8)
    assert r.curvature == pytest.approx(np.abs(d2).max())


def test_space_grid_is_the_centred_difference():
    D = reaction_diffusion(9, Reaction(lambda y: 0 * y, (0, 0), 0), [[0.2, 0.7]], sigma=2, length=5)
    x = np.arange(1, 10) / 10
    assert np.allclose(D.vector_field(0.2 + 0.5 * x, 0), 0, atol=1e-12)  # affine: y_xx = 0
    s = 0.2 + 0.5 * x - x * (1 - x) / 2  # y_xx = 1 / L^2 in the variable 5 x
    assert np.allclose(D.vector_field(s, 0), 2 / 25)


def test_constants_bound_the_vector_field():
    D = equation(4)
    rng = np.random.default_rng(0)
    a, b = rng.uniform(size=(2, 4000, 4))
    m = rng.integers(0, D.n_modes, 4000)
    dF, d = D.vector_field(a, m) - D.vector_field(b, m), a - b
    assert np.all(np.sum(dF * d, axis=1) <= D.one_sided_lipschitz * np.sum(d * d, axis=1) + 1e-12)
    assert np.all(np.linalg.norm(dF, axis=1) <= D.lipschitz * np.linalg.norm(d, axis=1) + 1e-12)
    speeds = [np.linalg.norm(D.vector_field(corners(4), k), axis=1).max() for k in range(6)]
    assert max(speeds) <= D.speed + 1e-12
    assert D.speed <= 1.3 * max(speeds)
    # Example 1 of the source: lambda = sup f' - 0.603
    assert equation(5).one_sided_lipschitz == pytest.approx(-0.33955, abs=1e-5)


def test_speed_covers_a_steep_reaction():
    # the entry's own part A_ii y + f(y) rises here, so its extremes are not at the ends
    f = Reaction(lambda y: 40 * y * (1 - y) * (y - 0.3), (-28, 10.6), 136)
    D = reaction_diffusion(2, f, [0, 1], length=4)
    Y = np.stack(np.meshgrid(*[np.linspace(0, 1, 201)] * 2), -1).reshape(-1, 2)
    assert max(np.linalg.norm(D.vector_field(Y, m), axis=1).max() for m in (0, 1)) <= D.speed


def test_euler_error_covers_the_true_error():
    D = equation(5)
    rng = np.random.default_rng(1)
    Y = np.vstack([corners(5), rng.uniform(size=(50, 5))])
    for n in (5, 50):
        for m in (0, 5):
            exact = D.euler(Y, m, 0.1, 20000)
            gap = np.linalg.norm(D.euler(Y, m, 0.1, n) - exact, axis=1).max()
            assert gap <= D.euler_error(0.1, n)
            assert gap >= 0.02 * D.euler_error(0.1, n)


def test_euler_scheme_stays_in_the_cube_or_is_refused():
    D = equation(5)
    n = int(np.ceil(0.5 / D.max_step()))
    for m in range(6):
        Y = D.euler(corners(5), m, 0.5, n)
        assert Y.min() >= -1e-12 and Y.max() <= 1 + 1e-12
    with pytest.raises(ValueError, match="substeps"):
        D.euler(corners(5), 0, 0.5, n - 1)


def test_source_euler_bound():
    D = equation(5)
    lam, C, e0 = D.one_sided_lipschitz, D.lipschitz * D.speed, np.sqrt(5) / 30
    t = source_substep_limit(e0, C, lam)
    assert np.all(source_euler_error(np.linspace(0, t, 50), e0, C, lam) <= e0 + 1e-12)  # Lemma 1
    # Prop. 1, one step, start e0 apart
    rng = np.random.default_rng(2)
    z = rng.uniform(0.2, 0.8, (200, 5))
    y = z + e0 * (d := rng.normal(size=(200, 5))) / np.linalg.norm(d, axis=1)[:, None]
    gap = np.linalg.norm(D.euler(y, 5, t, 2000) - D.euler(z, 5, t, 1), axis=1)
    assert np.all(gap <= source_euler_error(t, e0, C, lam))
    # the printed step lengths follow from the printed constants with e0 = eta / 2
    assert source_substep_limit(1 / 30, 11.85, -0.322) == pytest.approx(0.00155, rel=0.02)
    assert source_substep_limit(1 / 30, 10.33, -0.322) == pytest.approx(0.00178, rel=0.02)
    with pytest.raises(ValueError):
        source_substep_limit(e0, C, 0.1)


def test_certificate_covers_a_ball_of_starts():
    D = equation(8)
    y0, modes, rng = np.full(8, 0.5), [0, 5, 2, 0], np.random.default_rng(3)
    c = certify_plan(D, y0, modes, 0.3, tau=0.1, substeps=100, radius=0.3)
    d = rng.normal(size=(100, 8))
    Y = np.vstack([y0, y0 + 0.3 * d / np.linalg.norm(d, axis=1)[:, None]])
    for j, m in enumerate(modes):
        Y = D.euler(Y, m, 0.1, 5000)
        assert np.linalg.norm(Y - c.states[j + 1], axis=1).max() <= c.radius[j + 1]
    assert np.linalg.norm(Y - 0.3, axis=1).max() <= c.upper
    assert c.guarantee.status == "new_unproven"
    for bad in (dict(y0=1.2), dict(modes=[6]), dict(modes=[-1]), dict(radius=-1)):
        kw = dict(y0=y0, modes=modes, radius=0.0) | bad
        with pytest.raises(ValueError):
            certify_plan(D, kw["y0"], kw["modes"], 0.3, tau=0.1, substeps=10, radius=kw["radius"])


@pytest.mark.parametrize("word", [1, 2])
def test_plan_is_optimal_on_the_grid_and_the_bounds_hold(word):
    D = equation(2, [0, 0.4, 1])
    P = HorizonPlanner(D, 0.2, cells=40, substeps=100, word=word)
    y0, k = np.array([0.7, 0.35]), 4 // word
    plan = P.plan(y0, 4, 0.3)
    grid, true = [], []
    e = P.precision(k, np.linalg.norm(P.points(P.nearest(y0)) - y0))
    for modes in itertools.product(range(3), repeat=4):
        z, y = P.points(P.nearest(y0)), y0[None]
        for j, m in enumerate(modes):
            z, y = D.euler(z, m, 0.2, 100)[0], D.euler(y, m, 0.2, 3000)
            if (j + 1) % word == 0:
                z = P.points(P.nearest(z))
                assert np.linalg.norm(z - y[0]) <= e[(j + 1) // word]  # R-0165, item 3
        grid.append(np.linalg.norm(z - 0.3))
        true.append(np.linalg.norm(y[0] - 0.3))
    assert plan.grid_value == pytest.approx(min(grid), abs=1e-12)
    chosen = int("".join(map(str, plan.modes)), 3)
    assert grid[chosen] == pytest.approx(min(grid), abs=1e-12)
    assert plan.lower <= min(true) <= true[chosen] <= plan.upper


def test_plan_arguments():
    P = HorizonPlanner(equation(2), 0.1, cells=10, word=2)
    with pytest.raises(ValueError, match="multiple"):
        P.plan([0.5, 0.5], 3, 0.3)
    with pytest.raises(ValueError):
        HorizonPlanner(equation(2), 0.1, cells=0)
    with pytest.raises(ValueError, match="word"):
        P.symbolic_model()


def test_step_at_the_limit_works_for_longer_words():
    D = equation(2, [0, 1])
    P = HorizonPlanner(D, 17 * D.max_step(), cells=10, substeps=17, word=3)
    assert P.plan([0.5, 0.5], 3, 0.3).upper > 0


def test_symbolic_model_is_the_same_grid():
    P = HorizonPlanner(equation(2), 0.1, cells=20, substeps=50)
    model = P.symbolic_model()
    index = P.nearest(model.points)
    assert model.n_states == 21**2 and np.allclose(P.points(index), model.points)
    assert np.allclose(P.points(P.successors(index)), model.points[model.successor])
    limit = P.precision(2000)[-1]
    assert model.eps == pytest.approx(limit, rel=1e-6)
    assert np.all(np.diff(P.precision(50)) > 0)
    assert model.guarantee.status == "new_unproven"


def test_theorem_3_of_the_source_is_false():
    # y = 0.3 is at rest on both grids; sqrt(2) times the pair mean maps it to 0.424
    f = Reaction(lambda y: 0.3 - y, (-1, -1), 0)
    fine, coarse = (reaction_diffusion(n, f, [0.3], length=3) for n in (2, 1))
    rest = np.full(2, 0.3)
    assert np.allclose(fine.vector_field(rest, 0), 0, atol=1e-15)
    P = np.sqrt(2) * pair_average(1)
    y1 = coarse.euler(P @ rest, 0, 20.0, 1000)
    K2 = np.abs((P @ fine.A - coarse.A @ P) @ corners(2).T).max()
    bound = K2 / -coarse.one_sided_lipschitz
    assert bound == pytest.approx(np.sqrt(2) / 17)
    assert abs((P @ rest)[0] - y1[0, 0]) == pytest.approx(0.3 * (np.sqrt(2) - 1), abs=1e-9)
    assert 0.3 * (np.sqrt(2) - 1) > 1.4 * bound
    # the same with f in [0, 1] and boundary values 0, as the source's Sec. 2 asks
    g = Reaction(lambda y: 1 - y, (-1, -1), 0)
    a, b = (reaction_diffusion(n, g, [0.0], length=3) for n in (2, 1))
    y2, y1 = a.euler(np.zeros(2), 0, 20.0, 1000), b.euler(np.zeros(1), 0, 20.0, 1000)
    assert (P @ y2[0])[0] - y1[0, 0] == pytest.approx(np.sqrt(2) / 2 - 9 / 17, abs=1e-9)
    assert np.sqrt(2) / 2 - 9 / 17 > 2 * bound
    with pytest.raises(ValueError, match="weights"):
        SpaceReduction(fine, coarse, P)
    # with the mean the two systems agree here
    assert np.allclose(SpaceReduction(fine, coarse, pair_average(1)).residual(rest, 0), 0)


def test_theorem_3_is_false_with_means_for_nonlinear_reactions():
    # with weak diffusion the pair mean of two solutions of y' = f(y) is not a solution
    f = Reaction(lambda y: 1 - y / 2 - y**2 / 2, slope=(-1.5, -0.5), curvature=1.0)
    fine, coarse = (reaction_diffusion(n, f, [0.0], sigma=0.01, length=3) for n in (2, 1))
    P, y2 = pair_average(1), np.array([0.0, 1.0])
    K2 = np.abs(P @ fine.A - coarse.A @ P).sum()  # the entries have one sign: largest at (1, 1)
    bound = K2 / abs(coarse.one_sided_lipschitz)
    assert bound == pytest.approx(0.01 / 9 / (0.5 + 0.08 / 9))
    error = P @ fine.euler(y2[None], 0, 0.56, 5000)[0] - coarse.euler([P @ y2], 0, 0.56, 5000)[0]
    assert abs(error[0]) == pytest.approx(0.0277, abs=2e-4)
    assert abs(error[0]) > 10 * bound
    assert abs(error[0]) <= SpaceReduction(fine, coarse, P).error_bound


@pytest.mark.parametrize("projection", [None, pair_average(3)])
def test_reduction_bound(projection):
    fine, coarse = equation(6), equation(3)
    R = SpaceReduction(fine, coarse, projection)
    rng = np.random.default_rng(4)
    Y = np.vstack([corners(6), rng.uniform(size=(2000, 6))])
    worst = max(np.linalg.norm(R.residual(Y, m), axis=1).max() for m in range(6))
    assert worst <= R.residual_bound() <= 2 * worst
    assert R.vacuous


def test_reduction_relation_is_kept_when_the_bound_is_small():
    # strong decay towards 0.5 and little diffusion: the bound is far below the cube's diameter
    f = Reaction(lambda y: 5 * (0.5 - y) + 0.5 * (0.5 - y) ** 2, (-5.5, -4.5), 1.0)
    fine, coarse = (reaction_diffusion(n, f, [0, 1], sigma=0.02, length=4) for n in (4, 2))
    R = SpaceReduction(fine, coarse, pair_average(2))
    assert not R.vacuous and R.error_bound < 0.2
    A = R.as_abstraction(0.2)
    rel, rng = A.relation, np.random.default_rng(5)
    assert rel.two_sided and rel.left == "abstract"
    for _ in range(200):
        y2 = rng.uniform(size=4)
        d = rng.normal(size=2)
        y1 = np.clip(R.projection @ y2 + 0.9999 * R.error_bound * d / np.linalg.norm(d), 0, 1)
        assert rel.witness.contains(y2, y1)
        u = fine.inputs[rng.integers(2)]
        n2, n1 = A.concrete.step(y2, u), A.abstract.step(y1, u)
        assert rel.witness.contains(n2, n1)
        out = A.concrete.output_map(n2)
        assert rel.output_match.matches(out, n1, rel.precision)


def test_reduction_record_refuses_unstable_steps_and_names_the_integration():
    R = SpaceReduction(equation(40), equation(20), pair_average(20))
    with pytest.raises(ValueError, match="substeps"):
        R.as_abstraction(0.1, 10)
    names = {a.name for a in R.as_abstraction(0.1, 100).guarantees[0].assumptions}
    assert {"integration", "initial_state", "space_grid"} <= names


def test_interpolation():
    for n, N in ((5, 10), (5, 5), (3, 7), (1, 40)):
        P = interpolation(n, N)
        x = np.arange(1, N + 1) / (N + 1)
        assert np.allclose(P.sum(axis=1), 1) and np.all(P >= 0)
        assert np.allclose(P @ x, np.arange(1, n + 1) / (n + 1))
    assert np.array_equal(interpolation(4, 4), np.eye(4))
    with pytest.raises(ValueError):
        interpolation(5, 4)
    with pytest.raises(ValueError, match="onto"):
        f = Reaction(lambda y: -y, (-1, -1), 0)
        a, b = (reaction_diffusion(n, f, [0, 1]) for n in (4, 3))
        SpaceReduction(a, b).as_abstraction(0.1, 100)


def test_invalid_systems():
    f = Reaction(lambda y: 0 * y, (0, 0), 0)
    with pytest.raises(ValueError, match="leaves the cube"):
        reaction_diffusion(3, f, [1.2])
    with pytest.raises(ValueError, match="symmetric"):
        DiffusionSystem([[-1, 0], [1, -1]], np.eye(2), f, [[0, 0]])
    with pytest.raises(ValueError, match="diagonal"):
        DiffusionSystem([[-1, -1], [-1, -1]], np.eye(2), f, [[0, 0]])
    with pytest.raises(ValueError, match="same reaction"):
        SpaceReduction(equation(4), reaction_diffusion(2, f, LEVELS, length=4))
    with pytest.raises(ValueError):
        bistable_reaction(1.5)


def test_two_dimensional_domain():
    # 3 x 3 inner nodes of a square with one boundary value: only A and B change
    one = reaction_diffusion(3, REACTION, LEVELS, length=4)
    L, E = one.A, np.eye(3)
    A = np.kron(L, E) + np.kron(E, L)
    D = DiffusionSystem(A, -A.sum(axis=1)[:, None], REACTION, np.array(LEVELS)[:, None])
    c = certify_plan(D, 0.8, [0] * 10, 0.3, tau=0.1, substeps=400, radius=0.1)
    assert D.one_sided_lipschitz < 0 and c.radius[-1] < 0.1
    assert np.allclose(c.states[-1].reshape(3, 3), c.states[-1].reshape(3, 3).T)
