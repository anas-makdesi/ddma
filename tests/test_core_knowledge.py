"""Tests for ddma.core.controller.knowledge (controllers that remember their readings, CR-6 step
2)."""

import numpy as np
import pytest

import ddma
from ddma.core import (
    Box,
    BoxMeasurement,
    KnowledgeController,
    build_knowledge_abstraction,
    build_measured_abstraction,
)
from ddma.methods.interval_reachability import MonotoneReachability

# position p and an unknown constant speed v: p+ = p + v + u, v+ = v; only p is read.
# |v| <= 6 and the box X is 10 wide, so a controller that forgets v cannot keep p in X;
# one that remembers two readings knows v.
X = Box([0.0, -6.0], [10.0, 6.0])
INPUTS = np.arange(-6.0, 7.0)[:, None]


def step(x, u, w=None):
    """One step for rows x (k, 2), u (k, 1)."""
    return np.stack([x[:, 0] + x[:, 1] + u[:, 0], x[:, 1]], axis=1)


ORACLE = MonotoneReachability(step, eps=[0, 0], origin="p+ increases with p and v")
MEAS = BoxMeasurement(2, 0.05, measured=(0,))


@pytest.fixture(scope="module")
def abst():
    return build_knowledge_abstraction(ORACLE, MEAS, X, INPUTS, [40], [40, 24], first_inputs=(6,))


@pytest.fixture(scope="module")
def ctrl(abst):
    return ddma.safety(abst, abst.inside(X))


def test_memoryless_controller_fails():
    a = build_measured_abstraction(ORACLE, MEAS, X, INPUTS, [40])
    c = ddma.safety(a, ddma.core.cells_inside(a, X))
    assert not c.domain.any()


def test_memory_recovers_a_controller(abst, ctrl):
    assert ctrl.domain.any()
    kc = KnowledgeController(ctrl)
    # blind first input u = 0, then the controller knows v from two readings
    x = np.array([[5.0, 1.0], [5.0, -2.5], [9.0, 4.0]])
    g = kc.guaranteed(x, first_input=6)
    assert g[0] and g[1]
    assert not g[2]  # 9 + 4 leaves X during the blind first step
    assert not kc.guaranteed(x).any()  # without a blind step: the start box has all speeds


def test_start_boxes_and_labels(abst):
    lo, hi = abst.boxes(abst.start[abst.start >= 0])
    assert np.all(lo[:, 1] == -6.0) and np.all(hi[:, 1] == 6.0)  # v unknown at the start
    inside = abst.inside(X)
    assert inside.all()
    small = Box([2.0, -6.0], [8.0, 6.0])
    assert abst.inside(small).sum() < abst.n_states
    assert (abst.meeting(small) | ~abst.inside(small)).all()


def test_invariant_true_state_in_box(abst):
    """Random runs of the update rule: the true state always lies in the knowledge box, and
    every box met is a successor of the previous one in the abstraction."""
    rng = np.random.default_rng(0)
    T = abst.finite_transitions()
    for _ in range(40):
        x = np.array([rng.uniform(0, 10), rng.uniform(-6, 6)])
        y = MEAS.read(x[None], rng)[0]
        q = abst.start[abst.reading_cell(y)]
        for _k in range(6):
            lo, hi = abst.boxes([q])
            assert np.all(lo[0] - 1e-9 <= x) and np.all(x <= hi[0] + 1e-9)
            ok = [p for p in range(abst.n_inputs) if abst.enabled[q, p]]
            if not ok:
                break
            p = int(rng.choice(ok))
            x = step(x[None], INPUTS[p][None])[0]
            y = MEAS.read(x[None], rng)[0]
            q2 = abst.update(q, p, abst.reading_cell(y))
            assert q2 in T.successors(q, p)
            q = q2


def test_closed_loop_stays_safe(ctrl):
    kc = KnowledgeController(ctrl)
    rng = np.random.default_rng(3)
    for v in (-2.5, 0.7, 3.0):
        x0 = np.array([5.0, v])
        assert kc.guaranteed(x0[None], first_input=6)[0]
        run = kc.closed_loop(
            x0, lambda x, u: step(x[None], u[None])[0], 30, rng, pick="random", first_input=6
        )
        assert np.all(run.xs[:, 0] >= 0) and np.all(run.xs[:, 0] <= 10)
        lo, hi = kc.abstraction.boxes(run.states)
        assert np.all(lo - 1e-9 <= run.xs) and np.all(run.xs <= hi + 1e-9)
        assert all(ctrl.domain[q] for q in run.states[1:])


def test_guarantee_records(abst, ctrl):
    g = KnowledgeController(ctrl).guarantee
    assert "R-0076" in g.results
    assert g.status == "published"
    assert abst.guarantee.sources[0].key == "majumdar2020abstraction"
    assert abst.method_parameters()["knowledge_cells"] == [40, 24]


def test_errors(abst, ctrl):
    with pytest.raises(ValueError):
        build_knowledge_abstraction(ORACLE, MEAS, Box([0.0], [1.0]), INPUTS, [4], [4])
    with pytest.raises(ValueError):
        build_knowledge_abstraction(ORACLE, MEAS, X, INPUTS, [40], [40, 24], max_states=10)
    with pytest.raises(ValueError):
        abst.reading_cell([100.0])
    kc = KnowledgeController(ctrl)
    with pytest.raises(ValueError):
        kc.observe(0, [5.0])
    with pytest.raises(TypeError):
        a = build_measured_abstraction(ORACLE, MEAS, X, INPUTS, [10])
        KnowledgeController(ddma.safety(a, ddma.core.cells_inside(a, X)))


def test_majumdar_example_grids():
    """Majumdar, Ozay, Schmuck 2020, Ex. 5.1 (reproductions/hscc2020_majumdar.py): no
    controller with the block size 1, a controller with knowledge cells of 1/15."""
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent.parent / "reproductions" / "hscc2020_majumdar.py"
    spec = importlib.util.spec_from_file_location("hscc2020_majumdar", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not mod.solve(3)[1]
    abst, ok = mod.solve(45)
    assert ok
    lo, hi = abst.boxes()
    assert np.allclose(np.round(lo * 15) / 15, lo) and np.allclose(np.round(hi * 15) / 15, hi)


class _Linear:
    """Exact successor boxes of x+ = A x + B u (interval arithmetic, no margin)."""

    name = "linear"

    def __init__(self, A, B):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)

    def box_image(self, lo, hi, u):
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        c, r = (lo + hi) / 2, (hi - lo) / 2
        m = c @ self.A.T + np.atleast_2d(u) @ self.B.T
        rr = r @ np.abs(self.A).T
        return m - rr, m + rr

    def assumption(self):
        return None


def test_readings_on_cell_faces():
    """A successor box that ends exactly on a reading-cell face (review finding, 2026-12-15):
    the reading on the face may fall in the cell above, which must be a successor."""
    Xb = Box([0.0, 0.0], [4.0, 1.0])
    meas = BoxMeasurement(2, 0.0, measured=(0,))
    orc = _Linear([[-1, 1], [0, 1]], [[1], [0]])
    ab = build_knowledge_abstraction(orc, meas, Xb, np.array([[2.0]]), [4], [4, 2])
    x0 = np.array([1.0, 1.0])
    q = ab.start[ab.reading_cell(x0[[0]])]
    lo, hi = ab.boxes([q])
    assert np.all(lo[0] <= x0) and np.all(x0 <= hi[0])
    x1 = np.array([2.0, 1.0])  # -1 + 1 + 2
    c1 = ab.reading_cell(x1[[0]])
    q1 = ab.update(q, 0, c1)
    assert q1 in ab.finite_transitions().successors(q, 0)
    lo, hi = ab.boxes([q1])
    assert np.all(lo[0] <= x1) and np.all(x1 <= hi[0])
    ctrl = ddma.safety(ab, ab.inside(Box([0.0, 0.0], [2.0, 1.0])))
    kc = KnowledgeController(ctrl)
    assert kc.guaranteed(x0[None]).shape == (1,)  # no crash with exact readings on a face


def test_blind_start_checks_the_safe_set(ctrl):
    kc = KnowledgeController(ctrl)
    x = np.array([[5.0, 1.0]])
    assert kc.guaranteed(x, first_input=6)[0]
    assert not kc.guaranteed(x, first_input=6, safe=Box([6.0, -6.0], [10.0, 6.0]))[0]
    assert not kc.guaranteed(np.array([[-0.04, 1.0]]), first_input=6)[0]  # outside X


def test_observe_refuses_disabled_pairs(abst, ctrl):
    kc = KnowledgeController(ctrl)
    kc.start([0.5])
    q = kc.state
    p_bad = int(np.flatnonzero(~abst.enabled[q])[0])
    kc.observe(6, [0.5])  # blind first input: allowed
    q = kc.state
    bad = np.flatnonzero(~abst.enabled[q])
    if bad.size:
        with pytest.raises(ValueError):
            kc.observe(int(bad[0]), [0.5])
    assert p_bad >= 0


def test_generalized_buchi_controller_is_refused(abst):
    g = ddma.generalized_buchi(abst, [abst.inside(Box([0.0, -6.0], [3.0, 6.0]))])
    with pytest.raises(TypeError):
        KnowledgeController(g)
