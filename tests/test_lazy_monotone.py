"""Lazy safety synthesis for monotone systems (ddma.methods.lazy_monotone, Ivanova et al. 2022)."""

import itertools

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.methods.lazy_monotone import LazyMonotoneSafety, MonotoneCornerModel, lazy_monotone_safety

# x+ = A x + B u + w, monotone in the order sigma = (+1, -1) (sigma_i sigma_j A_ij >= 0,
# sigma_i B_i >= 0), w in [-0.05, 0.05]^2
A = np.array([[1.1, -0.1], [-0.2, 1.05]])
B = np.array([[0.2], [-0.1]])
SIGMA = np.array([1.0, -1.0])
W = 0.05


def step(x, u, w):
    return x @ A.T + u @ B.T + w


def _solver(n=12, inputs=None, input_monotone=True):
    model = MonotoneCornerModel(step, 2, 1, state_signs=SIGMA, w_lower=[-W, W], w_upper=[W, -W])
    X = RectangularPartition.uniform([-2.0, -1.0], [1.0, 2.0], [n, n])
    U = np.linspace(-1, 1, 7)[:, None] if inputs is None else inputs
    return LazyMonotoneSafety(model, X, U, [-np.inf, -1.0], [1.0, np.inf], input_monotone)


@pytest.mark.parametrize("input_monotone", [True, False])
def test_lazy_equals_classical(input_monotone):
    r = _solver(input_monotone=input_monotone).solve()
    Z, allowed, st = _solver(input_monotone=input_monotone).classical()
    assert 0 < r.domain.sum() < r.domain.size
    assert np.array_equal(r.domain, Z)
    assert np.array_equal(r.allowed, allowed)
    assert r.stats["pairs_evaluated"] < st["pairs_evaluated"]


def test_domain_only_uses_minimal_inputs():
    s = _solver()
    s.domain()
    assert set(s._cache) == {0}  # Thm. 4: the domain needs only u_min


def _lower_closed(mask, s):
    """Whether a flat mask is lower closed in the order (product grid)."""
    A_ = mask.reshape(s.shape)
    for i in range(s.n):
        a, b = [slice(None)] * s.n, [slice(None)] * s.n
        a[i], b[i] = (
            (slice(1, None), slice(0, -1)) if s.sigma[i] > 0 else (slice(0, -1), slice(1, None))
        )
        if np.any(A_[tuple(a)] & ~A_[tuple(b)]):  # a cell in the set whose lower neighbour is not
            return False
    return True


def test_pre_matches_definition():
    """Algorithm 1 against eq. (1) on random lower-closed sets."""
    s = _solver(n=8)
    rng = np.random.default_rng(0)
    allq = np.arange(s.X.n_cells)
    for _ in range(20):
        # random lower-closed sets: lower closures of a few random cells
        def rand_lc():
            m = np.zeros(s.X.n_cells, bool)
            idx = np.array(np.unravel_index(allq, s.shape)).T * s.sigma
            for q in rng.integers(0, s.X.n_cells, 3):
                m |= np.all(idx <= idx[q], axis=1)
            return m

        Z1, Z2 = rand_lc(), rand_lc()
        assert _lower_closed(Z1, s) and _lower_closed(Z2, s)
        V = rng.choice(len(s.inputs), 3, replace=False)
        got = s.pre(Z1, V, Z2)
        succ = np.stack([s.successor_cell(allq, p) for p in V], axis=1)
        want = Z1 & ((succ >= 0) & Z2[np.maximum(succ, 0)]).any(axis=1)
        assert np.array_equal(got, want)
        assert _lower_closed(got, s)  # Lemma 2


def test_controller_is_sound_on_samples():
    """Points of domain cells, any allowed input, sampled disturbances: the successor (after
    the projection across the lower sides) lies in a domain cell inside the safe set."""
    s = _solver()
    r = s.solve()
    rng = np.random.default_rng(1)
    lo, hi = s.X.cell_bounds(s.X.all_indices())
    p_lo, p_hi = s.projection
    for q in rng.choice(np.flatnonzero(r.domain), 40, replace=False):
        x = rng.uniform(lo[q], hi[q], (30, 2))
        x = x[s.cell_of(x) == q]
        for p in np.flatnonzero(r.allowed[q]):
            w = rng.uniform(-W, W, (len(x), 2))
            y = np.clip(step(x, np.broadcast_to(s.inputs[p], (len(x), 1)), w), p_lo, p_hi)
            assert np.all(r.contains(y))
            assert np.all((y[:, 0] <= 1.0) & (y[:, 1] >= -1.0))


def test_compact_and_safe_input():
    s = _solver()
    r = s.solve()
    for q in np.flatnonzero(r.domain):
        a = np.flatnonzero(r.allowed[q])
        assert len(r.compact[q]) == 1 and r.compact[q][0] == a.max()  # total order
        assert np.all(a == np.arange(a.max() + 1))  # lower closed in the input (Prop. 3 iii)
    x = s.X.cell_centers(s.X.all_indices()[np.flatnonzero(r.domain)[0]][None])[0]
    assert r.safe_input(x)[0] == s.inputs[r.compact[s.cell_of(x[None])[0]][0], 0]
    assert r.safe_input(np.array([0.99, -0.99])) is None or r.contains(np.array([[0.99, -0.99]]))[0]
    assert r.stats["compact_entries"] < r.stats["lookup_entries"]


def test_partial_input_order():
    """Two input coordinates (componentwise order): Algorithm 3 against the classical
    computation, and the compact form keeps only the maximal allowed inputs."""
    B2 = np.array([[0.5, 0.1], [-0.3, -0.1]])

    def step2(x, u, w):
        return x @ A.T + u @ B2.T + w

    model = MonotoneCornerModel(step2, 2, 2, state_signs=SIGMA, w_lower=[-W, W], w_upper=[W, -W])
    X = RectangularPartition.uniform([-2.0, -1.0], [1.0, 2.0], [10, 10])
    U = np.array(list(itertools.product(np.linspace(-1, 1, 4), np.linspace(-1, 1, 3))))
    s = LazyMonotoneSafety(model, X, U, [-np.inf, -1.0], [1.0, np.inf])
    r = s.solve()
    Z, allowed, _ = LazyMonotoneSafety(model, X, U, [-np.inf, -1.0], [1.0, np.inf]).classical()
    assert np.array_equal(r.domain, Z) and np.array_equal(r.allowed, allowed)
    assert len(s.u_min) == 1
    for q in np.flatnonzero(r.domain):
        a = np.flatnonzero(r.allowed[q])
        for i in r.compact[q]:  # nothing allowed lies strictly above a kept input
            assert not any(s._leq[i, j] and i != j for j in a)


def test_corner_model_box_contains_samples():
    model = MonotoneCornerModel(step, 2, 1, state_signs=SIGMA, w_lower=[-W, W], w_upper=[W, -W])
    rng = np.random.default_rng(2)
    lo = rng.uniform(-1, 0, (50, 2))
    hi = lo + rng.uniform(0, 0.5, (50, 2))
    u = rng.uniform(-1, 1, (50, 1))
    blo, bhi = model.successor_box(lo, hi, u, u)
    for _ in range(20):
        x = rng.uniform(lo, hi)
        y = step(x, u, rng.uniform(-W, W, (50, 2)))
        assert np.all((y >= blo - 1e-12) & (y <= bhi + 1e-12))


def test_validation_and_guarantee():
    model = MonotoneCornerModel(step, 2, 1, state_signs=SIGMA, w_lower=[-W, W], w_upper=[W, -W])
    X = RectangularPartition.uniform([-2.0, -1.0], [1.0, 2.0], [6, 6])
    with pytest.raises(ValueError, match="lower closed"):
        LazyMonotoneSafety(model, X, [[0.0]], [-1.0, -1.0], [1.0, np.inf])
    with pytest.raises(ValueError):
        MonotoneCornerModel(step, 2, 1, state_signs=[1, 0])
    with pytest.raises(ValueError):
        MonotoneCornerModel(step, 2, 1, w_lower=[0.0, 0.0])
    r = lazy_monotone_safety(
        model, X, np.linspace(-1, 1, 5)[:, None], [-np.inf, -1.0], [1.0, np.inf]
    )
    g = r.guarantee
    assert g.claim.kind == "specification_satisfied"
    assert g.status == "published"  # (the projection step is stated as an assumption)
    assert "R-0025" in g.assumptions[0].statement
    assert g.depends_on[0].assumptions[0].name == "monotone"
    d = lazy_monotone_safety(
        model,
        X,
        np.linspace(-1, 1, 5)[:, None],
        [-np.inf, -1.0],
        [1.0, np.inf],
        controller="domain",
    )
    assert d.allowed is None and np.array_equal(d.domain, r.domain)
    assert (
        len(d.allowed_inputs(X.cell_centers(X.all_indices()[np.flatnonzero(d.domain)[:1]])[0])) > 0
    )


def test_cruise_control_example():
    """Sec. 8.2.1 at n_x = 15, n_u = 10 (reproductions/automatica2022_ivanova.py)."""
    from ddma.benchmarks import acc_force_ifac as acc

    n = 15
    dv = 30.0 / (n - 1)
    X = RectangularPartition(
        [
            np.linspace(-30, 0, n + 1),
            np.linspace(-100, -10, n + 1),
            np.r_[-dv, np.linspace(0, 30, n)],
        ]
    )
    model = MonotoneCornerModel(acc.dynamics, 3, 1, w_lower=[acc.F_MAX], w_upper=[acc.F_MIN])
    U = np.linspace(acc.F_MIN, acc.F_MAX, 10)[:, None]
    r = lazy_monotone_safety(model, X, U, [-np.inf] * 3, [np.inf, -10.0, 30.0])
    assert int(r.domain.sum()) == 1730
    assert r.stats["pairs_evaluated"] == 2719


def test_repeated_input_points():
    """Equal input points are not strictly below each other (review finding)."""
    U = np.array([[-1.0], [-1.0], [0.0], [1.0]])
    r = _solver(inputs=U).solve()
    Z, allowed, _ = _solver(inputs=U).classical()
    assert r.domain.any() and np.array_equal(r.domain, Z) and np.array_equal(r.allowed, allowed)


def test_masks_must_be_lower_closed():
    s = _solver(n=6)
    bad = np.zeros(s.X.n_cells, bool)
    bad[0] = True  # the lowest cell in x1 but the highest in x2 (sigma_2 = -1)
    if not s.is_lower_closed(bad):
        with pytest.raises(ValueError, match="lower closed"):
            s.domain(bad)
        with pytest.raises(ValueError, match="lower closed"):
            s.maximal_controller(bad)
    assert s.is_lower_closed(s.safe_cells())


def test_record_is_the_box_abstraction_with_the_same_controller():
    """The record: feedback refinement from p o f to the box abstraction (Sec. 7.2.2), whose
    maximal safety controller is the one computed on the upper-sparse abstraction (Prop. 8);
    sampled successors of p o f lie in the box abstraction's successor cells."""
    from ddma.core import FiniteTransitions, summarize_record

    s = _solver()
    r = s.solve()
    rec = r.as_abstraction()
    assert summarize_record(rec).describe() == "abstraction record (feedback_refinement)"
    assert rec.guarantees[0].status == "published"
    T = rec.abstract.finite_transitions()
    safe = s.safe_cells()
    dom = FiniteTransitions.safety(T, safe).winning
    assert np.array_equal(dom, r.domain)
    # enabled pairs agree with the upper-sparse abstraction
    allq = np.arange(s.X.n_cells)
    for p in range(len(s.inputs)):
        ok, _, _ = s.pair_boxes(allq, np.full(allq.size, p))
        assert np.array_equal(ok, s.successor_cell(allq, p) >= 0)
    rng = np.random.default_rng(1)
    sysm = rec.concrete
    for _ in range(300):
        q = int(rng.integers(s.X.n_cells))
        p = int(rng.integers(len(s.inputs)))
        succ = T.successors(q, p)
        if succ.size == 0:
            continue
        lo, hi = s._lo[q], s._hi[q]
        x = lo + rng.random(2) * (hi - lo)
        w = rng.uniform(-W, W, size=2)
        y = sysm.step(x, s.inputs[p], w)
        assert int(s.cell_of(y[None, :])[0]) in set(succ.tolist())
