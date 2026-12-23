"""Abstractions from Gaussian processes (Hashimoto et al. 2022, R-0123 items 5 and 6)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box  # noqa: E402
from ddma.methods.gp_abstraction import (  # noqa: E402
    AffineImage,
    GPOracle,
    Residual,
    definition5_box,
    definition5_margin,
    gp_safety,
    safe_exploration,
)
from ddma.numerics.rkhs_regression import (  # noqa: E402
    NoisyGaussianProcess,
    RadialKernel,
    polynomial_rkhs_norm,
)

REPRO = Path(__file__).resolve().parents[1] / "reproductions"
KERNEL = RadialKernel("matern32")
COEF = [0.1, 0.4, -0.3]  # d(x) on [-1, 1]
X = Box([-1.0, -1.0], [1.0, 1.0])
A, B = np.array([[0.7, 0.2], [0.0, 0.9]]), np.array([[0.0], [1.0]])
KNOWN = AffineImage(A, B, np.zeros(2))
INPUTS = np.linspace(-0.5, 0.5, 11)[:, None]
NOISE = np.array([0.02, 0.0])


def d(v):
    return np.polynomial.polynomial.polyval(v, COEF)


def step(x, u, w):
    y = x @ A.T + u @ B.T + w
    y[:, 0] += d(x[:, 1])
    return y


def process(T=40, seed=0):
    v = np.random.default_rng(seed).uniform(-1, 1, T)
    bound = 1.2 * polynomial_rkhs_norm(COEF, -1, 1, KERNEL)
    e = np.random.default_rng(seed + 1).uniform(-NOISE[0], NOISE[0], T)
    return NoisyGaussianProcess(KERNEL, v, d(v) + e, bound, NOISE[0], bound="both")


def oracle(**kw):
    return GPOracle(KNOWN, [Residual(0, (1,), process())], NOISE, **kw)


def everywhere(lo, hi):
    return np.ones(len(lo), bool)


def test_every_successor_lies_in_a_successor_cell():
    ctrl = gp_safety(oracle(), X, INPUTS, [20, 20], everywhere)
    abst = ctrl.abstraction
    rng = np.random.default_rng(1)
    assert abst.enabled.any()
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    for _ in range(300):
        q, p = rng.integers(abst.n_states), rng.integers(abst.n_inputs)
        x = lo[q] + rng.uniform(size=(20, 2)) * (hi[q] - lo[q])
        w = rng.choice([-1.0, 1.0], (20, 2)) * NOISE
        y = step(x, np.repeat(INPUTS[p : p + 1], 20, 0), w)
        if abst.enabled[q, p]:
            assert np.isin(abst.cell_of(y), abst.successor_cells(q, p)).all()


def test_closed_loop_stays_in_the_winning_set():
    ctrl = gp_safety(oracle(), X, INPUTS, [20, 20], everywhere)
    assert 0 < ctrl.domain.sum()
    rng = np.random.default_rng(2)
    lo, hi = ctrl.abstraction.X.cell_boxes(np.arange(ctrl.abstraction.n_states))
    for q in rng.choice(np.flatnonzero(ctrl.domain), 20):
        x = (lo[q] + hi[q]) / 2
        for _ in range(60):
            u = ctrl(x, "random", rng)
            x = step(x[None], np.atleast_2d(u), rng.uniform(-1, 1, (1, 2)) * NOISE)[0]
            assert ctrl.input_cells(x).size


def test_guarantee_and_record():
    abst = gp_safety(oracle(), X, INPUTS, [6, 6], everywhere).abstraction
    g = abst.guarantee
    assert g.assumptions[0].name == "rkhs_norm_bound" and g.assumptions[0].certified
    keys = {c.key for c in g.sources}
    assert {"hashimoto2022learning", "srinivas2012information", "reed2025error"} <= keys
    assert abst.as_abstraction().relation.kind == "feedback_refinement"
    clipped = oracle(clip={0: (-1, 1)})
    assert not clipped.assumption().certified and "not checked" in clipped.assumption().statement


def test_never_coarser_than_definition_5():
    """On lattice points: the box of the oracle at a point plus the margins of Def. 5 lies in the
    box of Def. 5; Def. 5 also adds the margins to coordinates without an unknown part."""
    gp = process()
    res = [Residual(0, (1,), gp)]
    x = np.random.default_rng(0).uniform(-0.9, 0.9, (30, 2))
    u = np.zeros((30, 1))
    eps = eta = 0.05
    norm = float(np.abs(A).sum(axis=1).max())
    m = definition5_margin(eps, eta, norm, [gp.norm_bound * np.sqrt(2 * KERNEL.slope()), 0], 0.02)
    lo, hi = definition5_box(lambda x, u: x @ A.T + u @ B.T, res, x, u, m)
    a, b = GPOracle(KNOWN, res, NOISE).box_image(x - eps, x + eps, u)
    assert np.all((lo <= a) & (b <= hi))
    with pytest.raises(ValueError, match="epsilon"):
        definition5_margin(0.1, 0.2, 1.0, 0.0, 0.0)


def test_definition_5_relates_nearby_states():
    """Prop. 1: a state within epsilon of a lattice point has its successor within epsilon of a
    lattice point of the box."""
    gp, eps, eta = process(), 0.1, 0.1
    norm = float(np.abs(A).sum(axis=1).max())
    m = definition5_margin(eps, eta, norm, [KERNEL.holder_constant(gp.norm_bound), 0], NOISE[0])
    rng = np.random.default_rng(4)
    xq = np.round(rng.uniform(-0.8, 0.8, (200, 2)) / eta) * eta
    u = np.zeros((200, 1))
    lo, hi = definition5_box(lambda x, u: x @ A.T + u @ B.T, [Residual(0, (1,), gp)], xq, u, m)
    y = step(xq + rng.uniform(-eps, eps, (200, 2)), u, rng.uniform(-1, 1, (200, 2)) * NOISE)
    near = np.round(y / eta) * eta
    assert np.all((lo <= near + 1e-9) & (near <= hi + 1e-9))


def test_updates_only_tighten_and_freeze_saves_work():
    first = oracle(freeze=0.0)
    lo = np.stack(np.meshgrid(np.arange(-1, 1, 0.2), np.arange(-1, 1, 0.2)), -1).reshape(-1, 2)
    hi, u = lo + 0.2, np.zeros((len(lo), 1))
    a, b = first.box_image(lo, hi, u)
    assert first.n_ranges_computed == 10  # one per distinct box of the feature x2
    v = np.linspace(-1, 1, 60)
    more = [first.residuals[0].gp.add(v[:, None], d(v))]
    second = first.update(more)
    c, e = second.box_image(lo, hi, u)
    assert np.all((c >= a - 1e-12) & (e <= b + 1e-12)) and np.any(e - c < b - a - 1e-3)
    assert second.n_ranges_computed == 20
    lazy = oracle(freeze=10.0)
    lazy.box_image(lo, hi, u)
    again = lazy.update(more)
    np.testing.assert_array_equal(again.box_image(lo, hi, u), (a, b))
    assert again.n_ranges_computed == 10


def test_two_updates_keep_the_ranges_of_the_first_model():
    first = oracle()
    lo, hi, u = np.array([[-0.1, 0.1]]), np.array([[0.1, 0.3]]), np.zeros((1, 1))
    a, b = first.box_image(lo, hi, u)
    weak = [NoisyGaussianProcess(KERNEL, np.zeros((0, 1)), [], 2.0, NOISE[0])]
    np.testing.assert_allclose(first.update(weak).update(weak).box_image(lo, hi, u), (a, b))


def test_exploration_refuses_a_process_that_expects_less_noise():
    v = np.linspace(-1, 1, 20)
    exact = NoisyGaussianProcess(KERNEL, v, d(v), 2.0)
    with pytest.raises(ValueError, match="assumes errors up to 0"):
        safe_exploration(
            None, None, GPOracle(KNOWN, [Residual(0, (1,), exact)], NOISE), X, INPUTS, [8, 8],
            everywhere, [0.0, 0.0], steps=1,
        )  # fmt: skip


def test_exploration_grows_the_set_and_stays_safe():
    rng = np.random.default_rng(0)
    start = GPOracle(KNOWN, [Residual(0, (1,), process(4))], NOISE, parts=8)
    r = safe_exploration(
        lambda x, u: step(x[None], u[None], rng.uniform(-1, 1, (1, 2)) * NOISE)[0],
        lambda x, u: x @ A.T + u @ B.T,
        start, X, INPUTS, [16, 16], everywhere, [0.0, 0.0], steps=15, max_rounds=6,
    )  # fmt: skip
    assert r.sizes == sorted(r.sizes) and r.sizes[-1] > r.sizes[0] > 0
    states = np.vstack([q.states for q in r.rounds])
    assert np.all(np.abs(states) <= 1)
    assert r.rounds[1].n_data == r.rounds[0].n_data + 15
    # a fresh solution with the last model gives the same set as the one that reuses cells
    fresh = gp_safety(r.oracle, X, INPUTS, [16, 16], everywhere)
    np.testing.assert_array_equal(fresh.domain, r.rounds[-1].winning)


def test_exploration_refuses_a_state_outside_the_first_set():
    """The gap of Alg. 2: the first invariant set is not empty, but the state is not in it."""
    ctrl = gp_safety(oracle(), X, INPUTS, [16, 16], everywhere)
    lo, hi = ctrl.abstraction.X.cell_boxes(np.arange(ctrl.abstraction.n_states))
    out = np.flatnonzero(~ctrl.domain)
    assert ctrl.domain.any() and out.size
    with pytest.raises(ValueError, match="initial controller"):
        safe_exploration(
            lambda x, u: x, lambda x, u: x @ A.T + u @ B.T, oracle(), X, INPUTS, [16, 16],
            everywhere, (lo[out[0]] + hi[out[0]]) / 2, steps=3,
        )  # fmt: skip


def test_bad_arguments():
    r = Residual(0, (1,), process())
    with pytest.raises(ValueError, match="at most one"):
        GPOracle(KNOWN, [r, r], NOISE)
    with pytest.raises(ValueError, match="does not exist"):
        GPOracle(KNOWN, [Residual(5, (1,), r.gp)], NOISE)
    with pytest.raises(ValueError, match="dimension"):
        GPOracle(KNOWN, [Residual(0, (0, 1), r.gp)], NOISE)


# ---------------------------------------------------------------- the paper's example


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(REPRO))
    try:
        import automatica2022_hashimoto as m
    finally:
        sys.path.remove(str(REPRO))
    return m


def test_paper_norms_and_printed_model(paper, capsys):
    paper.part1()
    out = capsys.readouterr().out
    assert "inf" in out and "1.262" in out and "1.194" in out
    paper.part2()
    assert capsys.readouterr().out.count("winning speeds 0 of 51") == 3


def test_paper_example_is_solved_with_a_valid_kernel(paper):
    """300 exact observations win almost what the known friction wins, and more than the paper's
    uniform range; the counts are in reproductions/expected."""
    v = np.random.default_rng(1).uniform(15, 25, 300)
    gp = paper.NoisyGaussianProcess(paper.MATERN, v, paper.d(v), 2.0)
    assert paper.count(gp) == 392066
