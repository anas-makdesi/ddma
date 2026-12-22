"""Abstraction with memory from randomly explored runs (Coppola, Peruffo and Mazo 2026)."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma import comparison as cmp
from ddma.benchmarks import mountain_car as mc
from ddma.methods.random_exploration import (
    BLANK,
    EXIT,
    ExplorationReachController,
    build_exploration_abstraction,
    explore_runs,
    longer_run_factor,
    minimum_unseen_run_bound,
    settling_steps,
    unseen_run_bound,
)

EDGES = np.asarray(mc.POSITION_EDGES)
LENGTHS = np.diff(EDGES) / 1.8


def region(x):
    return np.searchsorted(EDGES[1:-1], np.atleast_2d(x)[:, 0], side="right")


def car(n, seed=0):
    draw = lambda rng, k: rng.uniform(mc.X.lo, mc.X.hi, (k, 2))  # noqa: E731
    return explore_runs(
        mc.dynamics, draw, region, mc.INPUTS, n, 5, np.random.default_rng(seed), batch=30_000
    )


@pytest.fixture(scope="module")
def car_model():
    ys, us = car(100_000)
    return build_exploration_abstraction(
        ys, us, 2, 1e-3, mc.INPUTS, n_outputs=6, measure=LENGTHS, law="uniform on X"
    )


# ------------------------------------------------------------------- probability of the unseen


def test_unseen_run_bound_solves_its_equation_and_is_monotone():
    for s, n, beta in [(0, 5, 0.1), (1, 7, 0.01), (3, 12, 0.2), (11, 12, 0.05)]:
        eps = Fraction(unseen_run_bound(s, n, beta))
        total = sum(
            Fraction(math.comb(m, s), math.comb(n, s)) / (1 - eps) ** (n - m) for m in range(s, n)
        )
        assert float(total * Fraction(beta) / n) == pytest.approx(1.0, rel=1e-4)
        assert total * Fraction(beta) / n >= 1  # rounded to the safe side
    values = [unseen_run_bound(s, 200, 1e-3) for s in range(201)]
    assert np.all(np.diff(values) > 0) and values[-1] == 1.0
    # the source's numbers (Sec. 6, mountain car)
    assert unseen_run_bound(633, 10**6, 1e-3) == pytest.approx(7.49e-4, rel=2e-3)
    assert minimum_unseen_run_bound(10**4, 1e-3) == unseen_run_bound(1, 10**4, 1e-3)
    for bad in [(-1, 5, 0.1), (6, 5, 0.1), (1, 0, 0.1), (1, 5, 0.0), (1, 5, 1.0)]:
        with pytest.raises(ValueError):
            unseen_run_bound(*bad)


def test_unseen_run_bound_holds_on_repeated_draws():
    """Runs that show one of 40 symbols each: the chance of a new symbol exceeds the bound in
    at most a share beta of the data sets."""
    rng, p, beta = np.random.default_rng(0), np.linspace(1, 9, 40), 0.1
    p = p / p.sum()
    bad = 0
    for _ in range(400):
        seen = np.unique(rng.choice(40, 60, p=p))
        bad += 1 - p[seen].sum() > unseen_run_bound(len(seen), 60, beta)
    assert bad <= 400 * beta


# ------------------------------------------------------------------------------------- words


def test_words_equal_those_listed_one_by_one():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n, h = rng.integers(1, 8), rng.integers(1, 8)
        mem, n_y, n_u = rng.integers(0, h), rng.integers(1, 4), rng.integers(1, 3)
        ys, us = rng.integers(0, n_y, (n, h + 1)), rng.integers(0, n_u, (n, h))
        for i in range(n):
            if rng.random() < 0.3:
                ys[i, rng.integers(1, h + 1) :] = -1  # leaves the state set
        want = set()
        for y, u in zip(ys, us):
            for k in range(h + 1):
                if k and y[k - 1] < 0:
                    break
                w = []
                for j in range(k - mem - 1, k + 1):
                    w.append(BLANK if j < 0 else (y[j] if y[j] >= 0 else EXIT))
                    if j < k:
                        w.append(BLANK if j < 0 else u[j])
                want.add(tuple(map(int, w)))
        A = build_exploration_abstraction(ys, us, mem, 0.01, np.arange(n_u)[:, None], n_outputs=n_y)
        assert {tuple(map(int, w)) for w in A.words} == want
        assert A.follows(ys, us).all() and 1 <= A.complexity <= n


def test_complexity_counts_runs_needed_to_show_every_word():
    # runs 0 and 1 together show all words; run 2 adds nothing
    ys = [[0, 1, 1], [1, 0, 0], [0, 1, 1]]
    A = build_exploration_abstraction(ys, np.zeros((3, 2), int), 0, 0.1, [[0.0]])
    assert A.complexity == 2 and A.violation == unseen_run_bound(2, 3, 0.1)
    B = build_exploration_abstraction(
        ys[:2], np.zeros((2, 2), int), 0, 0.1, [[0.0]], n_runs=3
    )  # repeated run left out
    assert B.violation == A.violation and np.array_equal(B.words, A.words)


def test_builder_refuses_bad_tables():
    ok = dict(outputs=[[0, 1, 0]], inputs=[[0, 0]], memory=1, beta=0.1, input_points=[[0.0]])
    build_exploration_abstraction(**ok)
    for change in (
        {"memory": 2},
        {"outputs": [[0, 1]]},
        {"outputs": [[-1, -1, -1]]},
        {"outputs": [[0, -1, 0]]},
        {"inputs": [[0, 1]]},
        {"n_outputs": 1},
        {"n_runs": 0},
        {"measure": [0.5]},
        {"measure": [0.9, 0.9]},
    ):
        with pytest.raises(ValueError):
            build_exploration_abstraction(**{**ok, **change})


# ---------------------------------------------------------------------- mountain car (Sec. 6)


def test_mountain_car_matches_the_source(car_model):
    """1e5 runs instead of 1e6: every start is won within the source's 5 moves."""
    A = car_model
    ctrl = ExplorationReachController(A, [5], output=region)
    assert ctrl.first_value[:5].tolist() == [2, 4, 5, 4, 3] and ctrl.steps == 5
    assert A.failure_bound() == pytest.approx(32 * A.violation)
    assert A.failure_bound(2) == pytest.approx(4 * A.violation)
    assert ctrl.success == pytest.approx(1 - A.failure_bound())
    ys, us = car(50_000, seed=7)
    assert 0 < 1 - A.follows(ys, us).mean() <= A.violation
    # share of starts with SOME unseen input sequence, all 32 tried
    x = np.random.default_rng(3).uniform(mc.X.lo, mc.X.hi, (4_000, 2))
    bad = np.zeros(len(x), bool)
    for code in range(32):
        us = np.tile([(code >> k) & 1 for k in range(5)], (len(x), 1))
        z, out = x, [region(x)]
        for k in range(5):
            z = mc.dynamics(z, 2.0 * us[:, [k]] - 1.0)
            out.append(region(z))
        bad |= ~A.follows(np.stack(out, axis=1), us)
    assert 0 < bad.mean() <= A.failure_bound()


def test_controller_closed_loop_and_guarantee(car_model):
    ctrl = ExplorationReachController(car_model, [5], output=region)
    assert ctrl.certifies_points is False and np.isinf(ctrl.steps_bound([[0.0, 0.0]])).all()
    x = np.random.default_rng(5).uniform(mc.X.lo, mc.X.hi, (200, 2))
    assert ctrl.contains(x).all()
    reached = 0
    for x0 in x:
        z, m = x0, ctrl.start(x0)
        for _ in range(6):
            u, p = ctrl.choose(z, m)
            if u is None:
                break
            z2 = mc.dynamics(z, u)[0]
            m, z = ctrl.update(m, p, z, z2), z2
        reached += z[0] >= 0.5
    assert reached >= 199
    g = ctrl.guarantee
    assert g.claim.kind == "satisfied_for_most_states" and g.status == "published"
    assert g.claim.probability == ctrl.success and g.chain()[1].confidence == 0.999
    json.dumps(g.to_dict())
    A, centre = car_model, (EDGES[:-1] + EDGES[1:]) / 2
    q, p, y = next(
        (q, p, y)
        for q in range(A.n_states)
        for p in range(2)
        for y in range(6)
        if A.finite_transitions().enabled_mask[q, p] and A.advance(q, p, y)[0] < 0
    )
    with pytest.raises(core.RelationError, match="no explored run"):
        ctrl.update(q, p, None, [centre[y], 0.0])


def test_steps_beyond_the_runs_need_knowledge(car_model):
    A = car_model
    with pytest.raises(ValueError, match="nothing follows"):
        A.failure_bound(6)
    assert A.failure_bound(6, growth=1.0) == pytest.approx(2 * A.failure_bound())
    g = A.as_abstraction(steps=6, growth=1.0).guarantees[0]
    assert g.status == "new_unproven" and g.conditional
    assert "preimage_growth" in [a.name for a in g.assumptions]


def test_controller_without_a_useful_bound_wins_only_the_target():
    ys, us = car(300)
    A = build_exploration_abstraction(ys, us, 2, 1e-3, mc.INPUTS, n_outputs=6, measure=LENGTHS)
    ctrl = ExplorationReachController(A, [5], output=region)
    assert A.failure_bound() == 1.0
    with pytest.raises(ValueError, match="too few runs"):
        A.coverage()
    ys, us = car(20)
    A = build_exploration_abstraction(ys, us, 2, 1e-3, mc.INPUTS, n_outputs=6, measure=LENGTHS)
    ctrl = ExplorationReachController(A, [5], output=region)
    assert ctrl.steps == 0 and not ctrl.won[:5].any()
    with pytest.raises(ValueError, match="outside the target"):
        print(ctrl.guarantee)


def test_upper_face_of_an_avoid_box_is_avoided():
    from types import SimpleNamespace

    from ddma.methods.random_exploration_recipe import _output_grid

    X, B = core.Box([0.0], [3.0]), core.Box([1.0], [2.0])
    view = SimpleNamespace(
        n_x=1,
        sets={"X": X},
        spec=SimpleNamespace(sets={"target": core.Box([2.5], [3.0]), "avoid": B}),
    )
    g = _output_grid(view, {"exploration_cells": 1})
    cell = lambda v: int(g.locate(np.array([[v]]))[0, 0])  # noqa: E731
    assert cell(2.0) == cell(1.5) != cell(2.1) and cell(0.9) != cell(1.0)


def test_leaving_the_state_set_is_never_won():
    # x+ = x + u on [0, 3): input +1 from the last cell leaves
    out = lambda x: np.where((x >= 0) & (x < 3), np.floor(x), -1)[:, 0].astype(int)  # noqa: E731
    ys, us = explore_runs(
        lambda x, u: x + u, lambda r, k: r.uniform(0, 3, (k, 1)), out, [[1.0], [-1.0]],
        4_000, 3, np.random.default_rng(0),
    )  # fmt: skip
    A = build_exploration_abstraction(ys, us, 0, 1e-3, [[1.0], [-1.0]], n_outputs=3)
    assert A.exits.sum() == 1 and A.follows(ys, us).all()
    ctrl = ExplorationReachController(A, [2], output=out)
    assert ctrl.first_value.tolist() == [2, 1, 0]
    assert ctrl.choose(None, ctrl.start([1.5]))[0].tolist() == [1.0]
    with pytest.raises(ValueError, match="measure"):
        print(ctrl.guarantee)


# --------------------------------------------------------------------------------- longer runs


def test_longer_run_factor_on_the_rotation():
    """R-0105: on a rotation the source's Prop. 24 is too small, the corrected factor exact."""
    assert longer_run_factor(2, 1, 0, 1.0) == 3.0  # the printed form gives 1 + 1 = 2
    assert longer_run_factor(0, 3, 1, 5.0) == 1.0
    # for extra <= horizon - memory both are 1 + growth^extra (source: 11.4 for its system)
    lam = 3 / abs(np.linalg.det(np.array([[1, 2], [-1.8, 1]]) / 4))
    assert longer_run_factor(1, 4, 2, lam) == pytest.approx(11.4, abs=0.05)
    sector = np.random.default_rng(0).uniform(0, 10, 200_000)
    hit = [np.floor((sector + k) % 10) == 4 for k in range(9)]
    for h in (1, 2, 3):
        first = np.any(hit[:h], axis=0).mean()
        for extra in range(1, 6):
            both = np.any(hit[: h + extra], axis=0).mean()
            assert both <= first * longer_run_factor(extra, h, 0, 1.0) + 5e-3
    assert longer_run_factor(10**4, 2, 0, 10.0) == math.inf
    for bad in [(1, 1, 1, 1.0), (-1, 2, 0, 1.0), (1, 2, 0, -1.0)]:
        with pytest.raises(ValueError):
            longer_run_factor(*bad)


def test_longer_run_factor_on_expanding_and_contracting_maps():
    """Doubling map on the circle (one input): preimages keep their length, growth 1; and
    x -> x / 2 on [-1, 1]: growth 2. The unseen word is a piece of the circle or interval."""
    x = (np.arange(200_000) + 0.5) / 200_000
    for f, growth, hit in [
        (lambda z: (2 * z) % 1.0, 1.0, lambda z: (z > 0.3) & (z < 0.34)),
        (lambda z: z / 2, 2.0, lambda z: (z > 0.02) & (z < 0.025)),
    ]:
        z, seen = x.copy(), []
        for _ in range(8):
            seen.append(hit(z))
            z = f(z)
        for h in (1, 2, 3):
            for extra in range(1, 5):
                a = np.any(seen[:h], axis=0).mean()
                b = np.any(seen[: h + extra], axis=0).mean()
                assert b <= a * longer_run_factor(extra, h, 0, growth) + 3e-3


def test_settled_output_needs_the_completed_words():
    """R-0105: f(x) = x / 10, output 1 iff |x| > 0.5: the source's Prop. 27 fails on the plain
    abstraction, the completed one keeps its share of failures for every number of moves."""
    x = np.random.default_rng(0).uniform(-1, 1, 2_000)
    ys = np.stack([np.abs(x / 10.0**k) > 0.5 for k in range(7)], axis=1).astype(int)
    # two inputs without effect; two runs of two moves from 0.8, the word 0 a 0 stays unseen
    A = build_exploration_abstraction(
        [[1, 0, 0]] * 2, [[0, 1], [1, 1]], 0, 1e-3, [[0.0], [1.0]], n_outputs=2
    )

    def share(B, m):  # starts that some input sequence takes outside B
        inside = np.ones(len(x), bool)
        for code in range(2**m):
            us = np.tile([(code >> j) & 1 for j in range(m)], (len(x), 1))
            inside &= B.follows(ys[:, : m + 1], us)
        return 1 - inside.mean()

    assert share(A, 1) == pytest.approx(0.5, abs=0.05) and share(A, 2) == 1.0
    C = A.with_settled_output(0, 1)
    assert [share(C, m) for m in (1, 2, 6)] == [share(C, 1)] * 3 and share(C, 1) <= share(A, 1)
    for bad in [(2, 1), (0, 3)]:
        with pytest.raises(ValueError):
            A.with_settled_output(*bad)


def test_settled_output_with_inputs_and_memory():
    """x+ = 0.2 x + u, |u| <= 0.1, output 1 iff |x| > 0.5: settled from step 1 on."""
    out = lambda x: (np.abs(x[:, 0]) > 0.5).astype(int)  # noqa: E731
    f, U = (lambda x, u: 0.2 * x + u), [[-0.1], [0.1]]
    k = settling_steps(0.2, 1.0, 0.5, 0.1 / 0.8)
    assert k == 1
    with pytest.raises(ValueError, match="need not settle"):
        settling_steps(0.2, 1.0, 0.1, 0.125)
    draw = lambda r, m: r.uniform(-1, 1, (m, 1))  # noqa: E731
    ys, us = explore_runs(f, draw, out, U, 2_000, 3, np.random.default_rng(0))
    A = build_exploration_abstraction(ys, us, 2, 1e-3, U, n_outputs=2, measure=[0.5, 0.5])
    C = A.with_settled_output(0, k)
    assert C.failure_bound(100) == C.failure_bound(1) == pytest.approx(2 * A.violation)
    ys, us = explore_runs(f, draw, out, U, 2_000, 12, np.random.default_rng(1))
    assert C.follows(ys, us).mean() == 1.0
    # with few runs: a run inside for k moves stays inside, on the completed abstraction only
    few_y, few_u = explore_runs(f, draw, out, U, 6, 3, np.random.default_rng(2))
    few = build_exploration_abstraction(few_y, few_u, 2, 1e-3, U, n_outputs=2)
    done = few.with_settled_output(0, k)
    inside = few.follows(ys[:, : k + 1], us[:, :k])
    assert 0 < inside.mean() and np.all(done.follows(ys, us)[inside])
    assert not np.all(few.follows(ys, us)[inside])
    g = C.as_abstraction(steps=100).guarantees[0]
    assert g.status == "new_unproven" and g.conditional


# ------------------------------------------------------------------------ records, comparison


def test_relation_record_and_side_conditions(car_model):
    from dataclasses import replace

    A = car_model.as_abstraction()
    r = A.relation
    assert r.kind == "sampled_run_alternating_simulation"
    assert r.transfers == {"control_most_states"} and r.kind_record.partial
    assert r.coverage.to_dict() == {
        "type": "most_states", "violation": car_model.failure_bound(), "law": "uniform on X",
        "moves": 5, "start": "all",
    }  # fmt: skip
    per_cell = core.MostStates(0.1)
    for change, why in [
        ({"left": "concrete"}, "on the left"),
        ({"coverage": per_cell}, "one law over all"),
        ({"output_match": core.Distance("2")}, "Equal"),
        ({"interface": core.InputPoints([[5.0], [6.0]])}, "not in the concrete input set"),
    ]:
        with pytest.raises(core.RelationError, match=why):
            r.kind_record.check(A.concrete, A.abstract, replace(r, **change))
    noisy = core.UnknownSystem(
        A.concrete.state_space, A.concrete.input_space, output_space=A.concrete.output_space,
        disturbance=core.Uncertainty(core.Box([0.0], [0.1])),
    )  # fmt: skip
    with pytest.raises(core.RelationError, match="deterministic"):
        r.kind_record.check(noisy, A.abstract, r)
    with pytest.raises(ValueError, match="most states"):
        core.refine(None, A)


def test_coverage_with_one_law_needs_the_probability_of_the_won_starts():
    c = core.MostStates(0.1, moves=3, start="all")
    assert core.success_probability(c, 3, won=0.5) == pytest.approx(0.8)
    assert core.success_probability(c, 1, won=0.05) == 0.0
    for kw in [{}, {"won": 0.0}, {"won": 0.5, "redrawn": True}]:
        with pytest.raises(ValueError):
            core.success_probability(c, 3, **kw)
    with pytest.raises(ValueError, match="covers 3"):
        core.success_probability(c, 4, won=0.5)
    with pytest.raises(ValueError, match="start='all'"):
        core.success_probability(core.MostStates(0.1), 1, won=0.5)
    with pytest.raises(ValueError, match="start must be"):
        core.MostStates(0.1, start="some")


def test_mountain_car_entry():
    b = benchmarks.get("mountain_car")
    x = b.sets["X"].sample(np.random.default_rng(0), 50)
    u = np.where(np.arange(50) % 2, 1.0, -1.0)[:, None]
    z, w = x.copy(), None
    for _ in range(mc.HOLD):  # the update of Gymnasium's MountainCar-v0, written out
        v = np.clip(z[:, 1] + u[:, 0] * 0.001 + np.cos(3 * z[:, 0]) * (-0.0025), -0.07, 0.07)
        p = np.clip(z[:, 0] + v, -1.2, 0.6)
        z = np.stack([p, np.where((p == -1.2) & (v < 0), 0.0, v)], axis=1)
    np.testing.assert_allclose(b.system.step(x, u, w), z, atol=1e-12)
    assert b.sets["X"].contains(z).all()


def test_comparison_runs():
    budget = cmp.Budget(
        n_data=100, n_test=1_000, options={"cells_per_axis": [18, 14], "input_axes": [[-1.0, 1.0]],
                                           "exploration_edges": [list(EDGES), [-0.07, 0.07]],
                                           "exploration_runs": 150_000},
    )  # fmt: skip
    name = "ddma.random_exploration.reach"
    r = cmp.compare(benchmarks=["mountain_car"], methods=[name], budgets=budget,
                    raise_errors=True).runs[0]  # fmt: skip
    assert r.status == "ok" and r.metrics["winning_fraction"] == 1.0
    assert r.metrics["answer_yes_fraction"] == 0.0 and r.guarantee.kind == "probabilistic"
    assert 0.5 < r.guarantee.probability < 1.0 and r.guarantee.confidence == 0.999
    few = cmp.Budget(n_data=100, n_test=100, options={
        "input_axes": [[-1.0, 1.0]], "exploration_cells": 20, "exploration_runs": 5_000,
    })  # fmt: skip
    r = cmp.compare(benchmarks=["mountain_car"], methods=[name], budgets=few).runs[0]
    assert r.status == "not_applicable" and "outside the target" in r.message
    for bid, why in [
        ("vehicle_reach_course", "deterministic"),
        ("marine_vessel", "prove nothing for 27 inputs"),
    ]:
        r = cmp.compare(benchmarks=[bid], methods=[name]).runs[0]
        assert r.status == "not_applicable" and why in r.message
