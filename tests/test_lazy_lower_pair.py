"""Yes from the lazy method (Ivanova et al. 2022) paired with no from the lower-sparse
abstraction (Saoud et al. 2026) on one system, and yes / no / undecided in the comparisons
(CR-8 follow-up)."""

import numpy as np
import pytest
from test_comparison_time_to_target import (
    _flow_bound_outcome,
    corridor,  # noqa: F401 (fixture)
)

from ddma import RectangularPartition, core
from ddma import comparison as cmp
from ddma.comparison._core import Budget, Run
from ddma.methods.sparse_monotone import GridAndBelow, MonotoneMap, OpenBelowGrid, SparsePair

# ---------------------------------------------------------------- vehicle, Sec. VI


@pytest.fixture(scope="module")
def vehicle():
    from ddma.benchmarks import vehicle_saoud as vs

    sysd = vs.discretize_2d(vs.benchmark_2d().system)
    model = MonotoneMap.from_intervals(
        lambda x, u, d: sysd.step(x, u, d), 2, 1, [([vs.D_LO], [vs.D_HI])], [-1],
        state_signs=[-1, 1], input_signs=[1],
    )  # fmt: skip
    U = np.linspace(vs.U_MIN, vs.U_MAX, 10)[:, None]

    def exact(X, steps=40):  # as reproductions/arxiv2026_saoud.py
        x = np.array(X, float)
        ok = np.ones(len(x), bool)
        u = np.full((len(x), 1), vs.U_MIN)
        d = np.full((len(x), 1), vs.D_LO)
        for _ in range(steps):
            ok &= x[:, 0] >= 0
            x = sysd.step(x, u, d)
        return ok

    grid = RectangularPartition.uniform([0.0, 0.0], [vs.H_MAX, vs.V_MAX], [20, 14])
    pair = SparsePair(model, grid, U, input_box=([vs.U_MIN], [vs.U_MAX]))
    safe = ([0.0, -np.inf], [np.inf, vs.V_MAX])
    return vs, pair, safe, exact


def test_vehicle_lazy_pair_counts_soundness_and_evaluations(vehicle):
    vs, pair, safe, exact = vehicle
    answers, lazy, r_lo = pair.lazy_answers(*safe)
    ga = pair.grid_answers(answers)
    # the same cells as the sparse pair (Fig. 4: 229 / 49 / 2) ...
    assert {k: int((ga == k).sum()) for k in (1, 0, -1)} == {1: 229, 0: 49, -1: 2}
    assert np.array_equal(ga, pair.cell_answers(*safe))
    # ... with the yes side evaluating f at 186 of the 280 x 10 upper corners
    assert lazy.stats["pairs_evaluated"] == 186 and lazy.stats["pairs_total"] == 2800
    # sound against the exact maximal safe set, also below the grid (h > 70)
    P = np.random.default_rng(1).uniform([0, 0], [vs.H_MAX + 30, vs.V_MAX], (20000, 2))
    at, ex = answers.at(P), exact(P)
    assert not np.any((at == core.YES) & ~ex)
    assert not np.any((at == core.NO) & ex)
    assert np.any((at == core.YES) & (P[:, 0] > vs.H_MAX))  # yes below the grid in the order
    # both pieces are about the base system (f itself), so both count
    assert {p.system for p in answers.pieces} == {""}
    assert len(answers.counted()) == 2
    yes = next(p for p in answers.pieces if p.value == core.YES)
    assert "ivanova2022lazy" in {c.key for c in yes.guarantee.sources}
    assert isinstance(yes.partition, OpenBelowGrid)


def test_lazy_domain_is_the_upper_abstraction_with_upper_faces(vehicle):
    _, pair, safe, _ = vehicle
    up = SparsePair(pair.model, pair.grid, pair.inputs, pair.input_box, faces="upper").upper()
    _, lazy, _ = pair.lazy_answers(*safe)
    assert np.array_equal(up.safety(*safe).winning, lazy.domain)
    # deterministic: one successor cell per enabled pair and interval
    T = up.transitions
    assert np.array_equal(T.first, T.last)


def test_upper_faces_record_checks_def_3():
    f = lambda x, u, d: 2.0 * x + u + d  # noqa: E731
    model = MonotoneMap.from_intervals(f, 1, 1, [([0.0], [0.2])], [1])
    grid = RectangularPartition.uniform([-2.0], [1.0], [10])
    U = np.linspace(-1.0, 1.0, 5)[:, None]
    pair = SparsePair(model, grid, U, input_box=([-1.0], [1.0]), faces="upper")
    sys = core.DiscreteTimeSystem(
        lambda x, u, w: 2.0 * x + u + w,
        core.Box([-np.inf], [1.0]),
        core.Box([-1.0], [1.0]),
        disturbance=core.Uncertainty(core.Box([0.0], [0.2])),
    )
    rec = pair.upper().as_abstraction(sys)
    assert rec.relation.kind == "upper_alternating_simulation"
    assert "upper faces" in rec.guarantees[0].note
    with pytest.raises(ValueError, match="faces"):
        SparsePair(model, grid, U, input_box=([-1.0], [1.0]), faces="open")


def test_face_rule_matters_on_the_identity():
    # x+ = x, safe x <= 1, grid [0, 2] in 4 cells. Exact: safe iff x <= 1. Each upper corner
    # is its own image, on a shared face: with closed cells it also moves to the cell above,
    # so the closed upper abstraction loses everything; with upper faces it stays put.
    model = MonotoneMap.from_intervals(lambda x, u, d: x + 0.0 * u, 1, 1, [([0.0], [0.0])], [1])
    grid = RectangularPartition.uniform([0.0], [2.0], [4])
    pair = SparsePair(model, grid, [[0.0]], input_box=([0.0], [0.0]))
    safe = ([-np.inf], [1.0])
    closed = pair.cell_answers(*safe)
    lazy = pair.grid_answers(pair.lazy_answers(*safe)[0])
    assert closed.tolist() == [0, 0, 0, -1]
    assert lazy.tolist() == [1, 1, 0, -1]


def test_lazy_answers_refusals():
    f = lambda x, u, d: 2.0 * x + u + d  # noqa: E731
    grid = RectangularPartition.uniform([-2.0], [1.0], [10])
    U = np.linspace(-1.0, 1.0, 5)[:, None]
    two = MonotoneMap.from_intervals(f, 1, 1, [([0.0], [0.1]), ([0.15], [0.2])], [1])
    with pytest.raises(ValueError, match="one disturbance interval"):
        SparsePair(two, grid, U, input_box=([-1.0], [1.0])).lazy_answers([-np.inf], [1.0])
    no_best = MonotoneMap(f, 1, 1, worst=[[0.2]])
    with pytest.raises(ValueError, match="bottom"):
        SparsePair(no_best, grid, U, input_box=([-1.0], [1.0])).lazy_answers([-np.inf], [1.0])
    one = MonotoneMap.from_intervals(f, 1, 1, [([0.0], [0.2])], [1])
    assert one.best.tolist() == [[0.0]]
    with pytest.raises(ValueError, match="no inflate"):
        SparsePair(one, grid, U, ([-1.0], [1.0]), inflate=[0.1]).lazy_answers([-np.inf], [1.0])
    with pytest.raises(ValueError, match="shape of worst"):
        MonotoneMap(f, 1, 1, worst=[[0.2]], best=[[0.0], [0.1]])


def test_grid_and_below_reads_the_upper_cells():
    grid = RectangularPartition.uniform([0.0, 0.0], [1.0, 1.0], [3, 2])
    lo, up = GridAndBelow(grid, [1, -1]), OpenBelowGrid(grid, [1, -1])
    idx = lo.parent_cells(up)
    assert idx[:6].tolist() == list(range(6)) and idx[6] == -1
    assert lo.parent_cells(OpenBelowGrid(grid, [1, 1])) is None
    assert lo.parent_cells(GridAndBelow(grid, [1, -1])) is None


# ---------------------------------------------------------------- comparison


def test_comparison_reports_answers_and_pairs_agree():
    methods = [
        "ddma.sparse_monotone.pair",
        "ddma.sparse_monotone.lazy_lower",
        "ddma.lazy_monotone.safety",
    ]
    res = cmp.compare(["vehicle_ct_saoud"], methods=methods, raise_errors=True)
    m = {r.method: r.metrics for r in res.runs}
    for name in methods:
        r = m[name]
        total = r["answer_yes_fraction"] + r["answer_no_fraction"] + r["answer_undecided_fraction"]
        assert total == pytest.approx(1.0)
        assert r["answer_yes_fraction"] == r["safe_set_fraction"]
    pair, lazy, alone = (m[n] for n in methods)
    # the lazy yes side certifies the same set as the upper abstraction here, and the no side
    # is the same lower abstraction: identical answers, far fewer evaluations
    for k in ("answer_yes_fraction", "answer_no_fraction", "answer_undecided_fraction"):
        assert lazy[k] == pair[k]
    assert pair["answer_no_fraction"] > 0 and lazy["answer_conflict_rate"] == 0.0
    assert lazy["n_transitions"] < pair["n_transitions"] / 10
    # a method that only answers yes: no "no", no conflict metric
    assert alone["answer_no_fraction"] == 0.0 and "answer_conflict_rate" not in alone
    assert res.answer_conflicts("invariant_set", "vehicle_ct_saoud") == []
    for r in res.runs:
        assert r.pointwise["answer"].shape == (r.budget.n_test,)
        assert r.refuted is None


def test_answer_metrics_find_conflicts():
    class Both:
        def contains(self, x):
            return np.asarray(x)[:, 0] < 0.5

        def answer_at(self, x):
            return np.where(np.asarray(x)[:, 0] > 0.25, -1, 1)

    class YesOnly:
        def contains(self, x):
            return np.asarray(x)[:, 0] < 0.5

    pts = np.linspace(0.0, 1.0, 11)[:, None]
    out = cmp.answer_metrics(Both(), pts)
    a = out[cmp.POINTWISE]["answer"]
    assert out["answer_conflict_rate"] == pytest.approx(2 / 11)  # x = 0.3 and 0.4
    assert np.isnan(a).sum() == 2 and out["answer_yes_fraction"] == pytest.approx(3 / 11)
    assert out["answer_no_fraction"] == pytest.approx(6 / 11)
    out = cmp.answer_metrics(YesOnly(), pts)
    assert out["answer_no_fraction"] == 0 and "answer_conflict_rate" not in out
    assert out["answer_yes_fraction"] + out["answer_undecided_fraction"] == pytest.approx(1)
    # between methods: one says yes where the other says no
    b = Budget(n_test=4)
    yes = Run("A", "e", "invariant_set", "ok", budget=b,
              pointwise={"answer": np.array([1.0, 1.0, 0.0, 0.0])})  # fmt: skip
    no = Run("B", "e", "invariant_set", "ok", budget=b,
             pointwise={"answer": np.array([-1.0, 0.0, 0.0, -1.0])})  # fmt: skip
    got = cmp.Results((yes, no)).answer_conflicts("invariant_set", "e")
    assert got == [{"yes": "A", "no": "B", "points": 1, "of": 4}]


def test_reach_avoid_reports_answers(corridor):  # noqa: F811
    run, _ = _flow_bound_outcome(corridor)
    m = run.metrics
    assert m["answer_yes_fraction"] == pytest.approx(m["winning_fraction"])
    assert m["answer_no_fraction"] == 0.0
    a = run.pointwise["answer"]
    assert a.shape == run.pointwise["time_to_target_bound"].shape


@pytest.mark.parametrize("faces", ["closed", "upper"])
def test_undefined_or_infinite_images(faces):
    # an image infinite below the grid is clipped onto it; an undefined one disables the pair
    def f(x, u, d):
        y = np.array(x, float)
        y[x[:, 0] < 0.6, 0] = -np.inf  # far below the grid in x1: clipped onto the bottom
        y[(x[:, 0] >= 0.6) & (x[:, 1] > 0.6), 1] = np.nan  # undefined: no successor
        return y

    model = MonotoneMap(f, 2, 1, worst=[[0.0, 0.0]])
    grid = RectangularPartition.uniform([0.0, 0.0], [1.0, 1.0], [2, 2])
    up = SparsePair(model, grid, [[0.0]], input_box=([0.0], [0.0]), faces=faces).upper()
    T = up.transitions
    # cell (0, 1): image (-inf, 1) lies in the cells (0, 1) [both rules], never in (0, 0)
    q = np.ravel_multi_index((0, 1), (2, 2))
    assert T.enabled_arr[q, 0] and T.successors(q, 0).tolist() == [q]
    # cell (1, 1): image (1, nan) is undefined: disabled
    assert not T.enabled_arr[np.ravel_multi_index((1, 1), (2, 2)), 0]


def test_results_are_picklable_and_old_pairs_still_answer():
    import pickle

    from ddma.benchmarks import get
    from ddma.comparison._core import Context, _run_method_body, default_budget, get_method

    b = get("vehicle_ct_saoud")
    for name in ("ddma.sparse_monotone.lazy_lower", "ddma.sparse_monotone.pair"):
        _, out = _run_method_body(get_method(name), Context(b, default_budget(b.id)), True)
        res = pickle.loads(pickle.dumps(out.result))
        x = np.array([[60.0, 1.0], [1.0, 14.0]])
        assert np.array_equal(res.answer_at(x), out.result.answer_at(x))
    # a pair result stored before answers existed answers yes or undecided, never fails
    del res.__dict__["answers"]
    assert set(res.answer_at(x).tolist()) <= {0, 1}
