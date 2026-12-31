"""CR-11: data that keeps arriving (ddma.core.bound.updates)."""

import numpy as np
import pytest

from ddma import (
    BoundedDerivativeModel,
    RectangularPartition,
    SymbolicAbstraction,
    affine_bounds,
    safety,
)
from ddma.core import (
    Assumption,
    Citation,
    DataBasis,
    DataResponse,
    Guarantee,
    ModelContainment,
    TransitionData,
    after_update,
    data_basis,
    data_responses,
    register_data_response,
    row_fingerprints,
    update_safety,
    with_data,
)

# pendulum of tutorial 4, on a coarser grid
T, D = 0.1, 0.005


def _f(X, U):
    return T * (-np.sin(X[:, 0]) - 0.2 * X[:, 1] + U[:, 0])


def _known(X, U):
    return np.stack([X[:, 0] + T * X[:, 1], X[:, 1]], axis=1)


def _plant(X, U, rng):
    Xn = _known(X, U)
    Xn[:, 1] += _f(X, U) + rng.uniform(-D, D, len(X))
    return Xn


Px = RectangularPartition.uniform([-1, -1.5], [1, 1.5], [30, 30])
Pu = RectangularPartition.uniform([-2], [2], [5])
P = RectangularPartition.product(Px, Pu)
A_lo, A_hi = np.array([[0, 0], [-0.3, -0.1]]), np.array([[0, 0], [0.1, 0.05]])
B_lo, B_hi = np.array([[0], [0.05]]), np.array([[0], [0.15]])
G = affine_bounds([[1, T], [0, 1]], np.zeros((2, 1)))


def _data(n, r0, seed):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-r0, r0, n), rng.uniform(-1.5 * r0, 1.5 * r0, n)])
    U = rng.uniform(-2, 2, (n, 1))
    return TransitionData(X, U, _plant(X, U, rng))


def _model(d):
    return BoundedDerivativeModel.from_data(
        d.states, d.inputs, d.successors, P, A_lo, A_hi, B_lo, B_hi,
        w_lo=[0, -D], w_hi=[0, D], g=_known, g_bounds=G, method="growth", local="slab",
    )  # fmt: skip


@pytest.fixture(scope="module")
def setup():
    d0 = _data(1000, 0.3, 1)
    model = _model(d0)
    abst = SymbolicAbstraction(Px, Pu, model)
    safe = abst.cells_inside([-0.8, -1.2], [0.8, 1.2])
    return d0, abst, safe, safety(abst, safe)


def _given_guarantee(d):
    return with_data(
        Guarantee(ModelContainment(), sources=(), status="new_unproven"),
        data_basis(d, "tightens"),
    )


# --------------------------------------------------------------------- fingerprints
def test_fingerprints_equal_rows_equal_and_order_free():
    d = _data(20, 0.5, 3)
    fp = row_fingerprints(d)
    assert fp.shape == (20,) and len(set(fp.tolist())) == 20
    rev = d.select(np.arange(19, -1, -1))
    assert sorted(row_fingerprints(rev).tolist()) == sorted(fp.tolist())
    b = data_basis(d, "tightens")
    assert b.same_as(rev) and b.covered_by(d.extend(_data(5, 0.5, 4)))
    assert not b.covered_by(d.select(np.arange(10)))
    # -0.0 and 0.0 are one value
    z = TransitionData(np.array([[0.0]]), np.zeros((1, 0)), np.array([[1.0]]))
    m = TransitionData(np.array([[-0.0]]), np.zeros((1, 0)), np.array([[1.0]]))
    assert row_fingerprints(z)[0] == row_fingerprints(m)[0]


def test_repeats_count_once_and_outputs_ignored():
    d = _data(5, 0.5, 5)
    twice = TransitionData.concatenate(d, d)
    assert data_basis(twice, "tightens").n == 5
    assert data_basis(twice, "tightens").same_as(d) and data_basis(d, "tightens").covered_by(twice)
    # measured outputs of state data are not part of a transition
    y = TransitionData(d.states, d.inputs, d.successors, outputs=d.states,
                       successor_outputs=d.successors)  # fmt: skip
    assert np.array_equal(row_fingerprints(y), row_fingerprints(d))


# --------------------------------------------------------------------- verdicts
def test_verdict_unchanged_holds_and_removed():
    d = _data(30, 0.5, 6)
    g = _given_guarantee(d)
    assert after_update(g, d).state == "unchanged"
    v = after_update(g, d.extend(_data(7, 0.5, 7)))
    assert v.state == "holds" and v.keeps and v.added == 7
    v = after_update(g, d.select(np.arange(29)))
    assert v.state == "to_recompute" and "not in the new data" in v.reasons[0]


def test_verdict_changes_response_and_estimated_assumption():
    d = _data(30, 0.5, 8)
    more = d.extend(_data(3, 0.5, 9))
    g = with_data(Guarantee(ModelContainment(), status="new_unproven"), data_basis(d, "changes"))
    assert after_update(g, d).state == "unchanged"
    assert after_update(g, more).state == "to_recompute"
    est = Assumption("growth_inequality", origin="estimated", certified=False, confidence=0.99)
    g2 = with_data(
        Guarantee(ModelContainment(), assumptions=(est,), status="new_unproven"),
        data_basis(d, "tightens"),
    )
    v = after_update(g2, more)
    assert v.state == "to_recompute" and "estimated" in v.reasons[0]


def test_verdict_is_worst_over_chain():
    d = _data(30, 0.5, 10)
    more = d.extend(_data(3, 0.5, 11))
    base = with_data(Guarantee(ModelContainment(), status="new_unproven"), data_basis(d, "changes"))
    top = with_data(
        Guarantee(ModelContainment(), status="new_unproven", depends_on=(base,)),
        data_basis(d, "tightens"),
    )
    v = after_update(top, more)
    assert v.state == "to_recompute" and len(v.reasons) == 2
    # no data basis anywhere: unchanged
    assert after_update(Guarantee(ModelContainment(), status="new_unproven"), more).state == (
        "unchanged"
    )


def test_guarantee_records_and_describes_data():
    d = _data(12, 0.5, 12)
    g = _given_guarantee(d)
    assert g.to_dict()["data"] == {
        "n": 12, "response": "tightens", "batches": [], "scheme": "unknown", "note": "",
        "columns": None,
    }  # fmt: skip
    assert "on 12 transitions (tightens)" in g.describe()
    assert "data" not in Guarantee(ModelContainment(), status="new_unproven").to_dict()


def test_registry_rules():
    assert set(data_responses()) >= {"tightens", "changes"}
    assert data_responses()["tightens"].keeps and data_responses()["tightens"].sources
    with pytest.raises(ValueError, match="needs a source"):
        register_data_response(DataResponse("free_lunch", True, "no source"))
    with pytest.raises(ValueError, match="already registered"):
        register_data_response(DataResponse("changes", False, "again"))
    with pytest.raises(ValueError, match="unknown data response"):
        DataBasis(np.zeros(1, np.uint64), "nope")
    with pytest.raises(TypeError):
        with_data(Guarantee(ModelContainment(), status="new_unproven"), "not a basis")


# --------------------------------------------------------------------- update step
@pytest.mark.parametrize("window", [None, 2])
def test_update_step_keeps_old_set_and_equals_recompute(setup, window):
    d0, _, safe, _ = setup
    model = _model(d0)
    abst = SymbolicAbstraction(Px, Pu, model)
    ctrl = safety(abst, safe)
    new = _data(400, 0.8, 21)
    res = update_safety(abst, ctrl, safe, d0, new, window=window)
    assert res.verdict.state == "holds" and res.kept
    assert np.all(res.controller.domain[ctrl.domain])  # the safe set never shrinks
    assert res.grown == res.controller.domain.sum() - ctrl.domain.sum() >= 0
    assert len(res.data) == len(d0) + len(new)
    # same maximal set as a from-scratch synthesis on the updated abstraction
    assert np.array_equal(res.controller.domain, safety(abst, safe).domain)
    if window is None:
        assert res.recomputed.all()
        # the batch update gives the same model as a refit on all the data
        ref = safety(SymbolicAbstraction(Px, Pu, _model(res.data)), safe)
        assert np.array_equal(res.controller.domain, ref.domain)


def test_update_step_grows_on_this_example(setup):
    d0, _, safe, _ = setup
    model = _model(d0)
    abst = SymbolicAbstraction(Px, Pu, model)
    ctrl = safety(abst, safe)
    res = update_safety(abst, ctrl, safe, d0, _data(3000, 0.8, 22))
    assert res.grown > 0


def test_update_step_recomputes_from_scratch_when_not_kept(setup):
    d0, _, safe, _ = setup
    model = _model(d0)
    abst = SymbolicAbstraction(Px, Pu, model)
    ctrl = safety(abst, safe)
    g = with_data(ctrl.guarantee, data_basis(d0, "changes"))
    res = update_safety(abst, ctrl, safe, d0, _data(50, 0.8, 23), guarantee=g)
    assert res.verdict.state == "to_recompute" and not res.kept
    assert np.array_equal(res.controller.domain, safety(abst, safe).domain)


def test_update_step_empty_batch(setup):
    d0, _, safe, _ = setup
    abst = SymbolicAbstraction(Px, Pu, _model(d0))
    ctrl = safety(abst, safe)
    empty = d0.select(np.zeros(len(d0), bool))
    res = update_safety(abst, ctrl, safe, d0, empty)
    assert res.verdict.state == "unchanged" and res.grown == 0 and not res.recomputed.any()


def test_closed_loop_run_never_leaves_safe_set(setup):
    """Learning while running (makdesi2024online, Sec. 5, in small): run the certified
    controller, record the closed-loop transitions, update every 25 steps."""
    d0, _, safe, _ = setup
    abst = SymbolicAbstraction(Px, Pu, _model(d0))
    ctrl = safety(abst, safe)
    rng = np.random.default_rng(31)
    dom = np.flatnonzero(ctrl.domain)
    lo, hi = Px.cell_bounds(Px.all_indices()[[rng.choice(dom)]])
    x = rng.uniform(lo[0], hi[0])
    data, rows, sizes = d0, [], [int(ctrl.domain.sum())]
    for k in range(1, 201):
        u = ctrl(x, pick="random", rng=rng)
        assert u is not None
        xn = _plant(x[None], np.atleast_1d(u)[None], rng)[0]
        assert np.all(np.abs(xn) <= [0.8, 1.2])
        rows.append((x, np.atleast_1d(u), xn))
        x = xn
        if k % 25 == 0:
            X, U, Xn = (np.array(v) for v in zip(*rows))
            new = TransitionData(X, U, Xn, run=np.zeros(len(X), int), step=np.arange(len(X)))
            res = update_safety(abst, ctrl, safe, data, new, window=2)
            assert res.kept
            ctrl, data, rows = res.controller, res.data, []
            sizes.append(int(ctrl.domain.sum()))
    assert sizes == sorted(sizes)


def test_model_records_its_data_and_controller_chain_carries_it(setup):
    d0, _, safe, _ = setup
    model = _model(d0)
    assert model.data_basis.n == len(d0) and model.data_basis.same_as(d0)
    assert model.guarantee.data is not None
    ctrl = safety(SymbolicAbstraction(Px, Pu, model), safe)
    bases = [g.data for g in ctrl.guarantee.chain() if g.data is not None]
    assert bases and all(b.n == len(d0) for b in bases)
    new = _data(5, 0.5, 40)
    model.update_local(new.states, new.inputs, new.successors, window=1)
    model.update(new)
    assert model.data_basis.n == len(d0) + 5  # the same 5 transitions, learnt twice
    assert after_update(model.guarantee, d0.extend(new)).state == "unchanged"


def test_estimated_assumptions_force_recompute(setup):
    from ddma.core import estimated_bounds_assumptions

    d0, _, safe, _ = setup
    model = _model(d0)
    model.assumption_records = estimated_bounds_assumptions(
        100, 0.01, 2, np.r_[A_lo[1], B_lo[1]], np.r_[A_hi[1], B_hi[1]], [0, D]
    )
    abst = SymbolicAbstraction(Px, Pu, model)
    ctrl = safety(abst, safe)
    res = update_safety(abst, ctrl, safe, d0, _data(50, 0.8, 41), window=2)
    assert res.verdict.state == "to_recompute" and not res.kept
    assert any("estimated" in r for r in res.verdict.reasons)


def test_confidence_below_one_or_unrecorded_data_recompute():
    d = _data(30, 0.5, 50)
    more = d.extend(_data(3, 0.5, 51))
    g = with_data(
        Guarantee(ModelContainment(), confidence=0.95, status="new_unproven"),
        data_basis(d, "tightens"),
    )
    v = after_update(g, more)
    assert v.state == "to_recompute" and "confidence" in v.reasons[0]
    # no basis anywhere: deterministic -> unchanged; random -> recompute
    assert after_update(Guarantee(ModelContainment(), status="new_unproven"), more).keeps
    v = after_update(Guarantee(ModelContainment(), confidence=0.9, status="new_unproven"), more)
    assert v.state == "to_recompute"


def test_room_for_responses_that_survive_reestimation():
    """Room for Anas's research question (2026-12-16): a response whose source proves
    that old results survive re-estimated bounds lifts the estimated-assumption rule."""
    from ddma.core.bound.updates import _RESPONSES

    with pytest.raises(ValueError, match="with_estimated"):
        register_data_response(DataResponse("x_estimated", False, "s", with_estimated=True))
    r = register_data_response(
        DataResponse(
            "test_regrows", True, "test only", (Citation("test", "none"),), with_estimated=True
        )  # fmt: skip
    )
    try:
        d = _data(30, 0.5, 52)
        est = Assumption("growth_inequality", origin="estimated", certified=True)
        g = with_data(
            Guarantee(ModelContainment(), assumptions=(est,), status="new_unproven"),
            data_basis(d, r.name),
        )
        assert after_update(g, d.extend(_data(3, 0.5, 53))).state == "holds"
    finally:
        del _RESPONSES["test_regrows"]


def test_update_step_falls_back_when_old_set_refused(setup):
    d0, _, safe, _ = setup
    abst = SymbolicAbstraction(Px, Pu, _model(d0))
    ctrl = safety(abst, safe)
    smaller = safe & ~ctrl.domain  # the old winning set is not inside it
    smaller[np.flatnonzero(ctrl.domain)[1:]] = True
    res = update_safety(abst, ctrl, smaller, d0, _data(20, 0.8, 54))
    assert not res.kept and "refused" in res.verdict.reasons[-1]
    assert np.array_equal(res.controller.domain, safety(abst, smaller).domain)


def test_unrecorded_model_is_recomputed(setup):
    d0, _, safe, _ = setup
    model = _model(d0)
    model._seen = None
    abst = SymbolicAbstraction(Px, Pu, model)
    ctrl = safety(abst, safe)
    # a model that records nothing (e.g. pickled before CR-11) still updates
    assert model.data_basis is None
    res = update_safety(abst, ctrl, safe, d0, _data(20, 0.8, 55))
    assert not res.kept and "records its data" in res.verdict.reasons[0]
    del model._seen
    model.update(_data(3, 0.5, 56))
    assert model.data_basis.n == 3


@pytest.mark.parametrize("method", ["lin_growth", "lin_mono"])
def test_lp_models_never_loosen(method):
    """A re-solved LP is exact only up to the solver's accuracy; the model keeps the
    tighter of the old and new bounds, so more data never loosen it."""
    Pc = RectangularPartition.product(
        RectangularPartition.uniform([-1, -1.5], [1, 1.5], [8, 8]), Pu
    )
    d = _data(300, 0.8, 57)
    m = BoundedDerivativeModel.from_data(
        d.states, d.inputs, d.successors, Pc, A_lo, A_hi, B_lo, B_hi,
        w_lo=[0, -D], w_hi=[0, D], g=_known, g_bounds=G, method=method,
    )  # fmt: skip
    idx = Pc.all_indices()
    lo0, hi0 = m.f_bounds_at(idx)
    m.update(_data(200, 0.8, 58))
    lo1, hi1 = m.f_bounds_at(idx)
    assert np.all(hi1 <= hi0) and np.all(lo1 >= lo0)


def test_estimated_bound_can_grow_with_more_data():
    """The guide's example: the TAC Sec. IV disturbance bound on y = sin(3z) + noise,
    z uniform on [-1, 1], noise uniform on [-0.05, 0.05], is larger with more data."""
    from ddma import estimate_derivative_bounds

    rng = np.random.default_rng(0)
    Z = rng.uniform(-1, 1, (4000, 1))
    R = (np.sin(3 * Z[:, 0]) + rng.uniform(-0.05, 0.05, 4000))[:, None]
    w = [
        float(np.ravel(estimate_derivative_bounds(
            Z[:k], R[:k], rng=np.random.default_rng(1), n_lp_pairs=5000, n_w_pairs=0
        )[2])[0])
        for k in (200, 4000)
    ]  # fmt: skip
    assert round(w[0], 2) == 0.46 and round(w[1], 2) == 0.60


# ------------------------------------------------------- reach-avoid and other solvers
def _reach_setup(d0):
    abst = SymbolicAbstraction(Px, Pu, _model(d0))
    target = abst.cells_inside([-0.3, -1.5], [0.3, 1.5])
    avoid = ~abst.cells_inside([-0.9, -1.4], [0.9, 1.4])
    return abst, target, avoid


@pytest.mark.parametrize("window", [None, 2])
def test_reach_avoid_update_keeps_old_set_and_steps(setup, window):
    from ddma import reach_avoid
    from ddma.core import update_reach_avoid

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    ctrl = reach_avoid(abst, target, avoid)
    assert ctrl.domain.any()
    res = update_reach_avoid(abst, ctrl, target, avoid, d0, _data(2000, 0.8, 31), window=window)
    assert res.verdict.state == "holds" and res.kept
    new = res.controller
    assert np.all(new.domain[ctrl.domain]) and res.grown >= 0
    assert np.all(new.value[ctrl.domain] <= ctrl.value[ctrl.domain])
    # the recomputed controller is the one of a fresh synthesis on the updated abstraction
    ref = reach_avoid(abst, target, avoid)
    assert np.array_equal(new.domain, ref.domain) and np.array_equal(new.value, ref.value)
    # the guarantee of the new controller carries the whole data set
    assert after_update(new.guarantee, res.data).state == "unchanged"


def test_reach_avoid_update_grows_on_this_example(setup):
    from ddma import reach_avoid
    from ddma.core import update_reach_avoid

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    ctrl = reach_avoid(abst, target, avoid)
    res = update_reach_avoid(abst, ctrl, target, avoid, d0, _data(3000, 0.8, 32))
    assert res.grown > 100  # 259 -> 410 winning cells


def test_update_controller_any_solver_and_failed_check(setup):
    from ddma import generalized_buchi
    from ddma.core import update_controller

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    targets = [target, abst.cells_inside([-0.6, -0.3], [-0.3, 0.3])]

    def solve(a):
        return generalized_buchi(a, targets, avoid)

    ctrl = solve(abst)
    g = abst.guarantee  # the Büchi controller has no guarantee of its own: use the chain's
    res = update_controller(abst, ctrl, d0, _data(1000, 0.8, 33), solve, guarantee=g)
    assert res.verdict.state == "holds" and res.kept
    assert np.all(res.controller.domain[ctrl.domain])
    # a check that fails is reported, the controller is the recomputed one
    res2 = update_controller(abst, res.controller, res.data, _data(10, 0.8, 34), solve,
                             guarantee=g, compare=lambda o, n: "forced")  # fmt: skip
    assert res2.verdict.state == "to_recompute" and not res2.kept
    assert any("forced" in r for r in res2.verdict.reasons)
    with pytest.raises(TypeError):
        update_controller(abst, ctrl, d0, d0, "not callable")


def test_update_controller_not_kept_when_data_changes(setup):
    from ddma import reach_avoid
    from ddma.core import update_reach_avoid

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    ctrl = reach_avoid(abst, target, avoid)
    g = with_data(ctrl.guarantee, data_basis(d0, "changes"))
    res = update_reach_avoid(abst, ctrl, target, avoid, d0, _data(50, 0.8, 35), guarantee=g)
    assert res.verdict.state == "to_recompute" and not res.kept


def test_update_marks_recompute_when_new_data_disable_pairs(setup):
    """A point far outside the model's bounds (data contradicting the assumptions) empties
    successor boxes: pairs enabled before are disabled, and the result is not kept."""
    from ddma import reach_avoid
    from ddma.core import update_reach_avoid

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    ctrl = reach_avoid(abst, target, avoid)
    x = np.array([[0.0, 0.0]])
    liar = TransitionData(x, np.array([[0.0]]), _known(x, None) + np.array([[0.0, 1.0]]))
    res = update_reach_avoid(abst, ctrl, target, avoid, d0, liar, window=1)
    assert res.verdict.state == "to_recompute" and not res.kept
    assert any("disabled" in r for r in res.verdict.reasons)


def test_update_controller_default_guarantee_for_buchi(setup):
    from ddma import generalized_buchi
    from ddma.core import update_controller

    d0 = setup[0]
    abst, target, avoid = _reach_setup(d0)
    targets = [target, abst.cells_inside([-0.6, -0.3], [-0.3, 0.3])]
    ctrl = generalized_buchi(abst, targets, avoid)
    res = update_controller(abst, ctrl, d0, _data(100, 0.8, 37),
                            lambda a: generalized_buchi(a, targets, avoid))  # fmt: skip
    assert res.verdict.state == "holds" and res.kept
