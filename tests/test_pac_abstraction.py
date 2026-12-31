"""Sampled abstraction of Devonport, Saoud and Arcak 2021 (ddma.methods.pac_abstraction)."""

import math

import numpy as np
import pytest

import ddma
from ddma import benchmarks, core
from ddma import comparison as cmp
from ddma.benchmarks import marine_vessel as mv
from ddma.core.system.statespace import rk4_step
from ddma.methods.pac_abstraction import (
    PacReachController,
    build_pac_abstraction,
    pac_sample_size,
    visited_failure_bound,
)


def _line(n=6, width=1.0):
    return ddma.RectangularPartition.uniform([0.0], [n * width], [n])


def test_sample_size_of_the_source():
    assert pac_sample_size(3375, 3375 * 64, 0.1, 1e-6) == 23655  # Sec. IV


def test_visited_sample_size_is_the_smallest():
    for z, D, k in [(0.1, 27, 216000), (0.3, 2, 10), (0.5, 1, 1), (0.05, 8, 1000)]:
        M = pac_sample_size(9, k, z, 0.01, bound="visited", max_visited=D)
        assert visited_failure_bound(M, z, D) <= 0.01 / k < visited_failure_bound(M - 1, z, D)
        direct = sum(math.comb(M, d) * (1 - z) ** (M - d) for d in range(1, D + 1))
        assert visited_failure_bound(M, z, D) == pytest.approx(direct, rel=1e-9)
    assert visited_failure_bound(5, 0.1, 5) == 1.0
    # does not grow with the grid, only with the number of pairs
    a = pac_sample_size(10, 100, 0.1, 0.01, bound="visited", max_visited=4)
    assert a == pac_sample_size(10**6, 100, 0.1, 0.01, bound="visited", max_visited=4)


@pytest.mark.parametrize("probs", [[0.5, 0.3, 0.2], [0.85, 0.05, 0.05, 0.05], [0.6, 0.4]])
def test_visited_bound_holds_exactly(probs):
    """Exact probability that the samples of one pair hit at most D cells and miss more than
    zeta, by enumeration of the visited sets, against the bound."""
    from itertools import combinations

    z, n = 0.12, len(probs)
    for M in (3, 10, 30):
        for D in range(1, n + 1):
            exact = 0.0
            for d in range(1, D + 1):
                for V in combinations(range(n), d):
                    if 1 - sum(probs[i] for i in V) <= z:
                        continue
                    # exactly the set V is hit: inclusion and exclusion
                    exact += sum(
                        (-1) ** (d - r) * sum(probs[i] for i in S) ** M
                        for r in range(1, d + 1)
                        for S in combinations(V, r)
                    )
            assert exact <= visited_failure_bound(M, z, D) + 1e-12


def test_bad_arguments():
    X = _line()
    f = lambda x, u: x  # noqa: E731
    for kw in [
        dict(bound="other"), dict(max_visited=3), dict(bound="visited", max_visited=0),
        dict(periodic=(1,)), dict(periodic=(0,), translation=(0,)), dict(n_samples=0),
    ]:  # fmt: skip
        with pytest.raises(ValueError):
            build_pac_abstraction(f, X, [[0.0]], 0.1, 0.1, **kw)
    with pytest.raises(ValueError):
        build_pac_abstraction(f, X, [[0.0]], 1.0, 0.1)
    with pytest.raises(ValueError):
        pac_sample_size(5, 5, 0.1, 0.1, bound="visited")
    uneven = ddma.RectangularPartition([[0.0, 1.0, 3.0]])
    with pytest.raises(ValueError, match="uniform"):
        build_pac_abstraction(f, uneven, [[0.0]], 0.1, 0.1, translation=(0,))


def test_successors_and_disabled_pairs():
    X = _line()
    A = build_pac_abstraction(
        lambda x, u: x + u, X, [[0.5], [-0.5], [2.0]], 0.1, 0.01, rng=np.random.default_rng(0)
    )
    assert A.successor_cells(2, 0).tolist() == [2, 3]
    assert A.successor_cells(2, 2).tolist() == [4]
    # leaves the grid from the last cells to the right and the first one to the left
    assert A.enabled.tolist() == [
        [True, False, True], [True, True, True], [True, True, True], [True, True, True],
        [True, True, False], [False, True, False],
    ]  # fmt: skip
    assert A.n_visited[5, 0] == 0 and A.n_visited[2].tolist() == [2, 2, 1]


def test_pairs_that_hit_too_many_cells_are_disabled():
    X = _line()
    A = build_pac_abstraction(
        lambda x, u: 3 * (x % 1.0) + 1 if u[0] else x, X, [[0.0], [1.0]], 0.2, 0.05,
        bound="visited", max_visited=2, rng=np.random.default_rng(0),
    )  # fmt: skip
    assert A.enabled[:, 0].all() and not A.enabled[:, 1].any()
    assert (A.n_visited[:, 1] == 3).all()


def test_translation_and_periodic_match_the_direct_build():
    X = ddma.RectangularPartition.uniform([0, 0, -np.pi], [4, 3, np.pi], [4, 3, 4])
    U = [[0.6, 0.0, 0.8], [0.3, -0.4, -0.8]]

    def step(x, u):  # shifts that depend on the heading, every hit cell with probability > 0.05
        side = np.where(x[:, 2] > 0, 1.0, -1.0)
        return x + np.stack([side * u[0], side * u[1], np.full(len(x), u[2])], axis=1)

    kw = dict(violation=0.1, beta=0.01, periodic=(2,), n_samples=2_000)
    A = build_pac_abstraction(step, X, U, rng=np.random.default_rng(0), **kw)
    B = build_pac_abstraction(step, X, U, rng=np.random.default_rng(1), translation=(0, 1), **kw)
    assert B.n_drawn_pairs == 8 and A.n_drawn_pairs == 96
    assert np.array_equal(A.enabled, B.enabled) and A.enabled.any()
    assert np.array_equal(A.succ_ptr, B.succ_ptr) and np.array_equal(A.succ_idx, B.succ_idx)
    assert np.array_equal(A.first, B.first) and np.array_equal(A.last, B.last)
    names = [a.name for a in B.guarantee.assumptions]
    assert names == ["uniform_iid_samples", "translation_invariance", "periodicity"]
    # the heading wraps: cell 3 reaches cell 0
    assert 0 in A.successor_cells(int(np.ravel_multi_index((1, 1, 3), (4, 3, 4))), 0) % 4


def test_fixed_sample_size_gives_its_confidence():
    X = _line()
    f = lambda x, u: x  # noqa: E731
    A = build_pac_abstraction(f, X, [[0.0]], 0.1, 0.5, n_samples=200)
    assert A.beta == pytest.approx(6 * 2**6 * math.exp(-0.1 * 200))
    B = build_pac_abstraction(f, X, [[0.0]], 0.1, 0.5, n_samples=200, bound="visited")
    assert B.beta == pytest.approx(6 * visited_failure_bound(200, 0.1, 3))
    assert build_pac_abstraction(f, X, [[0.0]], 0.1, 0.5, n_samples=2).guarantee.confidence == 0.0


def test_confidence_on_repeated_builds():
    """The share of builds with a bad pair stays below beta (one pair, 3 cells hit)."""
    cuts = np.array([0.75, 0.88])  # cells 0, 1, 2 with probability 0.75, 0.13, 0.12
    f = lambda x, u: np.searchsorted(cuts, x[:, 0] % 1.0)[:, None] + 0.5  # noqa: E731
    rng, z, beta = np.random.default_rng(0), 0.1, 0.3
    M = pac_sample_size(3, 1, z, beta, bound="visited", max_visited=3)
    bad = 0
    for _ in range(300):
        hit = np.unique(f(rng.random((M, 1)), None))
        bad += sum(p for c, p in zip((0.5, 1.5, 2.5), (0.75, 0.13, 0.12)) if c not in hit) > z
    assert bad / 300 <= beta


def test_record_and_refusals():
    X = _line()
    A = build_pac_abstraction(
        lambda x, u: x + u, X, [[0.5], [2.0]], 0.1, 0.01, bound="visited",
        rng=np.random.default_rng(0),
    )  # fmt: skip
    R = A.as_abstraction()
    assert R.relation.kind == "pac_alternating_simulation"
    assert R.relation.coverage.violation == 0.1 and A.precision == 0.5
    np.testing.assert_allclose(R.abstract.output_map(np.arange(6))[:, 0], np.arange(6) + 0.5)
    assert A.guarantee.status == "published" and A.guarantee.confidence == pytest.approx(0.99)
    paper = build_pac_abstraction(lambda x, u: x, X, [[0.0]], 0.1, 0.01)
    assert paper.guarantee.status == "published"
    ctrl = ddma.reach_avoid(A, np.arange(6) == 5, np.zeros(6, bool), model_only=True)
    with pytest.raises(ValueError, match="most states"):
        core.refine(ctrl, R)
    c = PacReachController(ctrl, A)
    assert c.steps > 1 and not c.proves_steps and np.isinf(c.steps_bound([[0.5]])).all()
    g = c.guarantee
    assert g.claim.reading == "redrawn" and g.claim.probability == pytest.approx(0.9**c.steps)
    # the plain controller proves nothing per state either, live or stored
    assert not ctrl.proves_steps and np.isinf(ctrl.steps_bound([[1.5]])).all()
    from ddma.catalogue._helpers import CellSet
    from ddma.comparison._store import GridWinningSet, _encode_cellset
    from ddma.comparison._tasks import answer_metrics

    pts = np.linspace(0.1, 5.9, 50)[:, None]
    for live in (CellSet(ctrl), CellSet(c)):
        stored = GridWinningSet(*_encode_cellset(live, "sets"))
        assert live.contains(pts).any() and np.array_equal(live.contains(pts), stored.contains(pts))
        for s in (live, stored):
            assert answer_metrics(s, pts)["answer_yes_fraction"] == 0.0
    d = PacReachController(ctrl, A, density_ratio=2.0).guarantee
    assert d.claim.probability == pytest.approx(0.9 * 0.8 ** (c.steps - 1))
    assert d.status == "new_unproven"


def test_vessel_flow_and_knowledge():
    rng = np.random.default_rng(0)
    b = cmp.sampled_entry(benchmarks.get("marine_vessel"))
    x, u = b.sets["X"].sample(rng, 200), b.sets["U"].sample(rng, 200)
    u[0, 2] = 0.0
    y = b.system.step(x, u, np.zeros((200, 0)))
    ref = rk4_step(lambda a, uu, w: mv.vector_field(a, uu), x, u, None, mv.TAU, 200)
    np.testing.assert_allclose(y, ref, atol=1e-9)
    from ddma.catalogue._knowledge import knowledge

    k, z, h = knowledge(b), np.hstack([x, u]), 1e-6
    for j in range(6):
        e = h * np.eye(6)[j]
        J = (mv.flow((z + e)[:, :3], (z + e)[:, 3:]) - mv.flow((z - e)[:, :3], (z - e)[:, 3:])) / (
            2 * h
        )
        assert np.all(J >= k.J_lo[:, j] - 1e-7) and np.all(J <= k.J_hi[:, j] + 1e-7)
        used = [j in f for f in k.features]
        assert np.all(np.abs(J[:, ~np.array(used)]) < 1e-9)
    r = np.array([0.3, 0.2, 0.2])
    for i in range(50):
        d = mv.flow(x[i] + rng.uniform(-r, r, (100, 3)), u[i][None]) - mv.flow(x[i], u[i])
        assert np.all(np.abs(d) <= k.growth_bound(r, u[i]) + 1e-12)


def test_comparison_run_promises_nothing_per_state():
    budget = cmp.Budget(
        n_data=100, n_test=2_000, options={"cells_per_axis": [15, 15, 12], "input_axes": [
            [0.0, 0.18], [-0.05, 0.05], [-0.1, 0.0, 0.1]], "zeta": 0.3},
    )  # fmt: skip
    r = cmp.compare(
        benchmarks=["marine_vessel"], methods=["ddma.pac_abstraction.reach"], budgets=budget,
        raise_errors=True,
    ).runs[0]  # fmt: skip
    assert r.status == "ok" and r.metrics["winning_fraction"] > 0.01
    assert r.metrics["answer_yes_fraction"] == 0.0
    assert r.guarantee.kind == "probabilistic" and r.guarantee.probability <= 0.7


def test_comparison_refuses_disturbed_entries():
    rs = cmp.compare(
        benchmarks=["vehicle_reach_course"], methods=["ddma.pac_abstraction.reach"]
    ).runs
    assert [r.status for r in rs] != ["ok"] and "deterministic" in str(rs[0])


def test_periodic_record_and_read_only_simulator():
    X = _line(4)

    def f(x, u):
        y = x + 0.5
        y.flags.writeable = False
        return y

    A = build_pac_abstraction(f, X, [[0.0]], 0.1, 0.01, periodic=(0,), n_samples=500)
    assert A.successor_cells(3, 0).tolist() == [0, 3]
    assert int(A.relation.witness.abstract_state(np.array([4.2]))) == 0
    assert "periodicity" in [a.name for a in A.guarantee.assumptions]
    assert A.guarantee.status == "published"
    A.as_abstraction()  # the side conditions hold
    B = build_pac_abstraction(
        lambda x, u: x + 0.5, X, [[0.0], [1.0]], 0.1, 0.01, translation=(0,), n_samples=500
    )
    assert B.guarantee.status == "new_unproven" and B.coverage.law.per_input


def test_progress_facts_are_refused():
    from types import SimpleNamespace

    A = build_pac_abstraction(lambda x, u: x + 0.5, _line(4), [[0.0]], 0.1, 0.01)
    ctrl = ddma.reach_avoid(A, np.arange(4) == 3, np.zeros(4, bool), model_only=True)
    fake = SimpleNamespace(value=ctrl.value, progress=("fact",))
    with pytest.raises(ValueError, match="progress"):
        PacReachController(fake, A)
