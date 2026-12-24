"""ddma.interval and ddma.methods.embedding: inclusion functions and embedding systems
(Harapanahalli, Jafarpour and Coogan, ADHS 2024; Jafarpour et al., TAC 2024; Makdesi et al.,
IFAC 2026)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxMembership,
    BoxSubsets,
    DiscreteTimeSystem,
    InputBox,
    IntervalPairs,
    OutputInclusion,
)
from ddma.methods.embedding import (
    EmbeddingSystem,
    LinearFeedbackInclusion,
    build_embedding_abstraction,
    decomposition_inclusion,
    jacobian_bound_inclusion,
    jacobian_inclusion,
    mixed_jacobian_inclusion,
    natural_inclusion,
    safety_controller,
)
from ddma.numerics.interval import Interval, as_interval, natural_bounds

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("adhs2024_immrax")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def _sample(lo, hi, n, rng):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return rng.uniform(lo, hi, (n, lo.size))


# ------------------------------------------------------------------ interval arithmetic


def test_interval_arithmetic_contains_samples():
    rng = np.random.default_rng(0)
    a, b = Interval([-1.0, 0.5], [2.0, 1.5]), Interval([0.2, -3.0], [0.7, -1.0])

    def g(x, y):
        return np.sin(x) * y + np.exp(x / 3) - y**2 + np.cos(x * y) + np.tanh(y) - np.abs(x)

    box = g(a, b)
    X, Y = _sample(a.lo, a.hi, 5000, rng), _sample(b.lo, b.hi, 5000, rng)
    V = g(X, Y)
    assert np.all(V >= box.lo - 1e-12) and np.all(V <= box.hi + 1e-12)


def test_interval_special_cases():
    s = np.sin(Interval(0.0, np.pi))
    assert s.lo == 0.0 or abs(s.lo) < 1e-15 and s.lo <= 0
    assert s.hi == 1.0
    c = np.cos(Interval(-0.1, 0.1))
    assert c.hi == 1.0
    sq = Interval(-2.0, 1.0) ** 2
    assert sq.lo == 0.0 and sq.hi == 4.0
    d = 1.0 / Interval(-1.0, 1.0)
    assert d.lo == -np.inf and d.hi == np.inf
    with pytest.raises(TypeError):
        _ = Interval(0.0, 1.0) < 2.0
    with pytest.raises(ValueError):
        Interval(1.0, 0.0)


def test_interval_arrays_and_matmul():
    A = Interval(np.array([[1.0, -1.0], [0.0, 2.0]]), np.array([[2.0, 0.0], [1.0, 3.0]]))
    x = Interval([-1.0, 1.0], [1.0, 2.0])
    y = A @ x
    rng = np.random.default_rng(1)
    for _ in range(500):
        Ms = rng.uniform(A.lo, A.hi)
        xs = rng.uniform(x.lo, x.hi)
        v = Ms @ xs
        assert np.all(v >= y.lo - 1e-12) and np.all(v <= y.hi + 1e-12)
    s = np.stack([x, x])
    assert s.lo.shape == (2, 2)
    assert as_interval(np.array([Interval(0.0, 1.0), Interval(2.0, 3.0)], dtype=object)).hi[1] == 3
    lo, hi = natural_bounds(lambda p: p[0] * p[1], ([-1.0, 2.0], [1.0, 3.0]))
    assert lo == -3.0 and hi == 3.0


# ------------------------------------------------------------------ Example 8 / Table 1


def test_table1_matches_source_for_the_code_function(repro):
    """Table 1 as printed holds for the function in the source's code (x2 clamped to x1 in
    the second output); the printed f gives [-0.22, 0.22] for the mixed row (errata)."""
    code = repro.table1("code")
    for name, (lo, hi) in repro.TABLE1.items():
        np.testing.assert_allclose(code[name][0], lo, atol=5e-3)
        np.testing.assert_allclose(code[name][1], hi, atol=5e-3)
    printed = repro.table1("printed")
    np.testing.assert_allclose(printed["mixed_jacobian"][0][1], -0.22, atol=5e-3)


@pytest.mark.parametrize("which", ["code", "printed"])
def test_example8_inclusions_contain_f(repro, which):
    f, J = (repro.ex8_code, repro.ex8_code_jac) if which == "code" else (
        repro.ex8_printed, repro.ex8_printed_jac)  # fmt: skip
    rng = np.random.default_rng(2)
    lo, hi = -0.1 * np.ones(2), 0.1 * np.ones(2)
    Y = f(_sample(lo, hi, 5000, rng), np.zeros((5000, 0)), np.zeros((5000, 0)))
    for F in (
        natural_inclusion(f, 2),
        jacobian_inclusion(f, J, 2, center=np.zeros(2)),
        mixed_jacobian_inclusion(f, J, 2, center=np.zeros(2), permutation=[0, 1]),
    ):
        a, b = F(lo, hi)
        assert np.all(Y >= a - 1e-12) and np.all(Y <= b + 1e-12), F.name


# ------------------------------------------------------------------ pendulum (Sec. 4.2)


def test_pendulum_reported_constraint(repro):
    """The source's -1.40e-4 (smallest constraint at its stopping point) is reproduced with
    the published closed-loop formula; the corrected one gives -1.5e-3."""
    lo, hi = repro.pendulum_tube("published")
    assert repro.constraint_min(lo, hi) == pytest.approx(-1.3962e-4, abs=2e-8)
    lo_c, hi_c = repro.pendulum_tube("corrected")
    assert repro.constraint_min(lo_c, hi_c) == pytest.approx(-1.5064e-3, abs=2e-7)


def test_published_closed_loop_formula_is_not_an_inclusion(repro):
    *_, (gap, x, w), gap_corrected = repro.counterexample()
    assert gap > 0.1
    assert gap_corrected == 0.0


def test_continuous_time_pendulum_does_not_swing_up(repro):
    """The certificate is for Euler steps; the continuous-time pendulum (4) under the same
    feedforward ends far from the upright position (errata)."""
    theta = repro._ct_nominal_end()[0]
    assert theta == pytest.approx(0.829, abs=2e-3)
    assert repro.nominal()[-1, 0] == pytest.approx(3.111, abs=2e-3)


def test_euler_map_embedding_contains_the_euler_closed_loop(repro):
    """The discrete-time corrected embedding of the Euler map contains every sampled
    Euler closed-loop run (the continuous-time tube does not, errata)."""
    lo, hi = repro.euler_map_tube()
    S = repro.closed_loop_samples("euler", n=60)
    assert np.all(S >= lo[None] - 1e-12) and np.all(S <= hi[None] + 1e-12)


# ------------------------------------------------------------------ relations to other methods


def test_decomposition_inclusion_equals_coogan_arcak_box():
    from ddma.methods.mixed_monotone import sign_stable_decomposition

    def F(x, u, w):
        return np.stack([0.9 * x[:, 0] - 0.1 * x[:, 1] + 0.1 * u[:, 0] + w[:, 0],
                         0.2 * x[:, 0] + 0.8 * x[:, 1] - 0.05 * x[:, 1] ** 3], axis=1)  # fmt: skip

    W = Box([-0.01], [0.01])
    D = sign_stable_decomposition(F, [[1, -1], [1, 1]], [[1], [0]], W=W)
    emb = EmbeddingSystem(decomposition_inclusion(D, 2, 1), W=W)
    lo, hi = np.array([[0.0, -0.5]]), np.array([[0.4, 0.5]])
    u = np.array([[0.3]])
    e_lo, e_hi = emb.successor(lo, hi, u)
    d_lo, d_hi = D.box_image(lo, hi, u)
    np.testing.assert_allclose(e_lo, d_lo, rtol=0, atol=1e-11)
    np.testing.assert_allclose(e_hi, d_hi, rtol=0, atol=1e-11)


def test_jacobian_bound_inclusion_equals_thesis_box():
    from ddma.methods.jacobian_image import JacobianBoundImage

    def f(x, u):
        return np.stack([0.9 * x[:, 0] + 0.1 * np.sin(x[:, 1]), 0.7 * x[:, 1] + 0.1 * u[:, 0]], 1)

    img = JacobianBoundImage(f, [[0.9, -0.1], [0, 0.7]], [[0.9, 0.1], [0, 0.7]])
    F = jacobian_bound_inclusion(img, n_u=1)
    lo, hi, u = np.array([[0.0, 0.0]]), np.array([[1.0, 2.0]]), np.array([[0.5]])
    a, b = F(lo, hi, u)
    c, d = img.computed_box(lo, hi, u)  # the embedding widens the box itself
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b, d)


# ------------------------------------------------------------------ embedding system record


def _toy():
    def f(x, u, w):
        return np.stack([0.9 * x[:, 0] + 0.1 * np.sin(x[:, 1]) + 0.1 * u[:, 0],
                         0.8 * x[:, 1] - 0.1 * x[:, 0] ** 2 + w[:, 0]], axis=1)  # fmt: skip

    X, U, W = Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.5], [0.5]), Box([-0.05], [0.05])
    conc = DiscreteTimeSystem(dynamics=f, state_space=X, input_space=U, disturbance=W)
    return f, X, U, W, conc


def test_embedding_record_and_relation():
    f, X, U, W, conc = _toy()
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=X, U=U)
    assert isinstance(emb.state_space, IntervalPairs) and emb.state_space.dim == 4
    assert isinstance(emb.output_space, BoxSubsets)
    assert emb.output([0, 0, 0.5, 0.5]).hi.tolist() == [0.5, 0.5]
    A = emb.as_abstraction(conc)
    r = A.relation
    assert r.kind == "alternating_simulation" and r.left == "abstract"
    assert isinstance(r.output_match, OutputInclusion)
    assert isinstance(r.witness, BoxMembership) and isinstance(r.interface, InputBox)
    g = A.guarantees[0]
    assert g.status == "new_unproven" and "R-0034" in g.results  # disturbance: R-0034
    # without disturbance, discrete time: published (IFAC 2026 Prop. 1)
    g0 = lambda x, u, w: f(x, u, np.zeros((len(x), 1)))  # noqa: E731
    conc0 = DiscreteTimeSystem(dynamics=g0, state_space=X, input_space=U)
    emb0 = EmbeddingSystem(natural_inclusion(lambda x, u: g0(x, u, None), 2, 1), X=X, U=U)
    assert emb0.as_abstraction(conc0).guarantees[0].status == "published"
    with pytest.raises(ValueError):
        EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, U=U).as_abstraction(conc)


def test_output_inclusion_matches():
    m = OutputInclusion()
    assert m.matches(np.array([0.1, 0.2]), Box([0, 0], [1, 1]))
    assert not m.matches(np.array([1.1, 0.2]), Box([0, 0], [1, 1]))


def test_embedding_steps_contain_concrete_successors():
    """Monte Carlo: discrete-time and continuous-time successors lie in the next box."""
    f, X, U, W, _ = _toy()
    rng = np.random.default_rng(3)
    lo, hi = np.array([[-0.3, 0.1]]), np.array([[0.2, 0.4]])
    ulo, uhi = np.array([[-0.2]]), np.array([[0.1]])
    for F in (natural_inclusion(f, 2, 1, 1),
              mixed_jacobian_inclusion(f, lambda x, u, w: _toy_jac(x, u, w), 2, 1, 1)):  # fmt: skip
        emb = EmbeddingSystem(F, W=W, X=X, U=U)
        a, b = emb.successor(lo, hi, ulo, uhi)
        n = 4000
        Y = f(_sample(lo[0], hi[0], n, rng), _sample(ulo[0], uhi[0], n, rng),
              _sample(W.lo, W.hi, n, rng))  # fmt: skip
        assert np.all(Y >= a) and np.all(Y <= b), F.name
    # continuous time: the vector field f, sampled at tau with u, w held constant
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), time="continuous", tau=0.2, W=W,
                          X=Box([-3, -3], [3, 3]), U=U, substeps=20)  # fmt: skip
    a, b = emb.successor(lo, hi, ulo, uhi)
    x = _sample(lo[0], hi[0], 500, rng)
    u, w = _sample(ulo[0], uhi[0], 500, rng), _sample(W.lo, W.hi, 500, rng)
    h = 0.2 / 200
    for _ in range(200):
        x = x + h * f(x, u, w)
    assert np.all(x >= a - 1e-3) and np.all(x <= b + 1e-3)


def _toy_jac(x, u, w):
    z = 0 * x[:, 0]
    r1 = np.stack([z + 0.9, 0.1 * np.cos(x[:, 1]), z + 0.1, z], axis=1)
    r2 = np.stack([-0.2 * x[:, 0], z + 0.8, z, z + 1.0], axis=1)
    return np.stack([r1, r2], axis=1)


def test_successor_leaving_X_is_disabled():
    f, X, U, W, _ = _toy()
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=Box([-0.1, -0.1], [0.1, 0.1]))
    a, b = emb.successor([[0.0, 0.0]], [[0.1, 0.1]], [[0.5]])
    assert np.all(a > b)
    a, b = emb.successor([[0.0, 0.0]], [[0.1, 0.1]], [[0.5]], check_X=False)
    assert np.all(a <= b)


def test_grid_abstraction_and_safety_controller():
    f, X, U, W, _ = _toy()
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=X, U=U)
    inputs = np.linspace(-0.5, 0.5, 5).reshape(-1, 1)
    ab = build_embedding_abstraction(emb, X, inputs, [10, 10])
    ctrl = safety_controller(ab, X.lo, X.hi)
    assert 0 < ctrl.winning_fraction() <= 1
    assert ctrl.guarantee.status == "published"
    assert ab.as_abstraction().method.name == "ddma.embedding.grid"


def test_linear_feedback_corrected_cites_r0035(repro):
    lf = LinearFeedbackInclusion(repro.pendulum_f, repro.pendulum_jac, 2, 1, 1, repro.K_GAIN)
    F = lf.at([0.0, 0.0], [0.0], [0.0])
    assert F.assumption().results == ("R-0035",) and F.certified
    Fp = LinearFeedbackInclusion(repro.pendulum_f, repro.pendulum_jac, 2, 1, 1, repro.K_GAIN,
                                 variant="published").at([0.0, 0.0], [0.0], [0.0])  # fmt: skip
    assert not Fp.certified


def test_as_abstraction_checks_disturbance_inputs_and_period():
    f, X, U, W, conc = _toy()
    small_W = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=([0.0], [0.0]), X=X, U=U)
    with pytest.raises(ValueError, match="W must contain"):
        small_W.as_abstraction(conc)
    wide_U = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=X, U=([-1.0], [1.0]))
    with pytest.raises(ValueError, match="U must lie"):
        wide_U.as_abstraction(conc)
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=X, U=U)
    with pytest.raises(ValueError, match="must lie in U"):
        emb.successor([[0.0, 0.0]], [[0.1, 0.1]], [[-0.6]], [[0.0]])


def test_continuous_grid_route_disables_rows_leaving_X_midway():
    """A box whose flow leaves X between nodes (and comes back) is disabled in the grid
    route: the inclusion function is assumed on X only."""

    def f(x, u, w):  # rotation: from near (0.9, 0) the flow passes (0, 0.9), above X
        return np.stack([-x[:, 1], x[:, 0]], axis=1)

    X = Box([-1.0, -1.0], [1.0, 0.5])
    emb = EmbeddingSystem(natural_inclusion(f, 2), time="continuous", tau=np.pi, X=X,
                          substeps=40)  # fmt: skip
    lo, hi = emb.box_dynamics().box_image([[0.85, -0.05]], [[0.95, 0.05]], np.zeros((1, 0)))
    assert np.all(lo < X.lo) and np.all(hi > X.hi)
    end = EmbeddingSystem(natural_inclusion(f, 2), time="continuous", tau=np.pi, substeps=40)
    lo, hi = end.successor([[0.85, -0.05]], [[0.95, 0.05]])
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))  # without X: a finite box


def test_interval_review_fixes():
    x = Interval([1.0, 2.0], [2.0, 3.0])
    assert (x @ x).lo == 5.0 and (x @ x).hi == 13.0
    A = Interval(np.arange(4.0).reshape(2, 2))
    np.testing.assert_array_equal((x @ A).lo, [4.0, 7.0])
    r = Interval(1.0, 4.0) ** -0.5
    assert r.lo == 0.5 and r.hi == 1.0
    t = np.tan(Interval(np.pi / 2 - 1e-17, np.pi / 2 + 1e-9))
    assert t.lo == -np.inf and t.hi == np.inf
    with pytest.raises(ValueError):
        Interval(np.nan, 1.0)


def test_code_review_fixes():
    # a box mapped exactly onto X stays enabled (X checked with the builder's slack)
    def clip(x, u, w):
        return np.minimum(np.maximum(x, 0.0), 1.0)

    emb = EmbeddingSystem(natural_inclusion(clip, 1), X=([0.0], [1.0]))
    lo, hi = emb.successor([[0.0]], [[1.0]])
    assert np.all(lo <= hi)
    # no inputs: build_embedding_abstraction(..., None, ...)
    half = EmbeddingSystem(natural_inclusion(lambda x, u, w: 0.5 * x, 1), X=([-1.0], [1.0]))
    ab = build_embedding_abstraction(half, Box([-1.0], [1.0]), None, [4])
    assert ab is not None
    # an integration that inverts boxes disables the row instead of raising or passing
    stiff = EmbeddingSystem(natural_inclusion(lambda x, u, w: -50 * x, 1), time="continuous",
                            tau=0.1, X=([-1.0], [1.0]), method="euler", substeps=1)  # fmt: skip
    lo, hi = stiff.successor([[-0.5]], [[0.5]])
    assert np.all(lo > hi)  # not enabled (empty), not a silently inverted box
    lo, hi = stiff.box_dynamics().box_image([[-0.5]], [[0.5]], np.zeros((1, 0)))
    assert np.all(lo < -1.0) and np.all(hi > 1.0)
    build_embedding_abstraction(stiff, Box([-1.0], [1.0]), None, [4])  # no exception
    # equality and truth value of intervals are refused
    with pytest.raises(TypeError):
        _ = Interval(-1.0, 1.0) == 0
    with pytest.raises(TypeError):
        bool(Interval(0.0, 1.0))


def test_jacobian_bound_inclusion_carries_its_disturbance():
    from ddma.methods.jacobian_image import JacobianBoundImage

    def f(x, u):
        return 0.5 * x

    X = Box([-1.0], [1.0])
    img = JacobianBoundImage(f, [[0.5]], [[0.5]], w_lo=[-0.1], w_hi=[0.1])
    emb = EmbeddingSystem(jacobian_bound_inclusion(img), X=X)
    conc = DiscreteTimeSystem(dynamics=lambda x, u, w: 0.5 * x + w, state_space=X,
                              input_space=Box(np.zeros(0), np.zeros(0)),
                              disturbance=Box([-0.1], [0.1]))  # fmt: skip
    g = emb.as_abstraction(conc).guarantees[0]
    assert "R-0034" in g.results
    conc_big = DiscreteTimeSystem(dynamics=lambda x, u, w: 0.5 * x + w, state_space=X,
                                  input_space=Box(np.zeros(0), np.zeros(0)),
                                  disturbance=Box([-0.2], [0.2]))  # fmt: skip
    with pytest.raises(ValueError, match="disturbance box must contain"):
        emb.as_abstraction(conc_big)


def _assert_same_tree(new, saved, path="ref"):
    if isinstance(new, dict):
        assert isinstance(saved, dict) and new.keys() == saved.keys(), path
        for k in new:
            _assert_same_tree(new[k], saved[k], f"{path}.{k}")
    elif isinstance(new, (bool, str)) or new is None:
        assert new == saved, path
    elif (
        isinstance(new, list)
        and new
        and isinstance(new[0], list)
        and len({len(r) for r in new}) > 1
    ):
        assert isinstance(saved, list) and len(new) == len(saved), path  # ragged (edges)
        for i, (a, b) in enumerate(zip(new, saved)):
            _assert_same_tree(a, b, f"{path}[{i}]")
    else:
        np.testing.assert_allclose(
            np.asarray(new, float), np.asarray(saved, float), rtol=1e-12, atol=1e-15, err_msg=path
        )


def test_matlab_reference_is_current():
    """matlab/tests/reference_embedding.json matches what the Python code computes now
    (run_embedding_tests.m compares MATLAB with it)."""
    import json
    from importlib import util

    ref = ROOT / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_embedding", ref / "make_reference_embedding.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_embedding.json").read_text())
    _assert_same_tree(new, saved)


def test_grid_route_checks_X_and_keeps_the_period():
    """Code review of the MATLAB port (PR 86): the grid's box must lie in the embedding's X,
    and the grid abstraction records the embedding's period."""
    f, X, U, W, _ = _toy()
    emb = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), W=W, X=X, U=U)
    with pytest.raises(ValueError, match="embedding's X"):
        build_embedding_abstraction(emb, Box([-2.0, -2.0], [2.0, 2.0]), [[0.0]], [4, 4])
    ct = EmbeddingSystem(natural_inclusion(f, 2, 1, 1), time="continuous", tau=0.3, W=W, X=X,
                         U=U)  # fmt: skip
    ab = build_embedding_abstraction(ct, X, [[0.0]], [4, 4])
    assert ab.time.period == 0.3
