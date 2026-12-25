"""Conformance of two controllers and the distance of their closed loops (R-0222, R-0223)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, PerStep
from ddma.methods.controller_conformance import (
    append_layers,
    as_abstraction,
    best_bound,
    compare_closed_loops,
    conformance_gap,
    deviation_bound,
    merge_networks,
)
from ddma.methods.neural_network import NeuralNetwork

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import tcad2024_habeeb as paper  # noqa: E402


def _net(rng, widths, scale=1.0, **kw):
    W = [rng.normal(size=(q, p)) * scale / np.sqrt(p) for p, q in itertools.pairwise(widths)]
    return NeuralNetwork(W, [0.3 * rng.normal(size=w.shape[0]) for w in W], **kw)


def _change(N, rng, size):
    return NeuralNetwork(
        [W + size * rng.normal(size=W.shape) for W in N.weights],
        N.biases,
        slope=N.slope,
        activation=N.activation,
    )


def _gap_on_grid(N1, N2, L, lo, hi, k):
    g = np.stack(np.meshgrid(*[np.linspace(a, b, k) for a, b in zip(lo, hi)]), -1)
    g = g.reshape(-1, len(lo))
    dy = np.abs(N1(g)[:, None] - N2(g)[None]).sum(-1)
    return (dy - L * np.abs(g[:, None] - g[None]).sum(-1)).max()


@pytest.mark.parametrize(
    "widths,kw",
    [
        ((2, 8, 6, 1), {}),
        ((2, 7, 2), {}),
        ((1, 6, 4), {}),  # more outputs than signs are tried for
        ((2, 6, 5, 1), {"activation": "tanh"}),
        ((2, 6, 2), {"slope": 0.1}),
        ((2, 1), {}),  # affine controllers
    ],
)
@pytest.mark.parametrize("L", [0.0, 0.3, 5.0])
def test_gap_contains_the_maximum(widths, kw, L):
    rng = np.random.default_rng(3)
    N1 = _net(rng, widths, **kw)
    N2 = _change(N1, rng, 0.1)
    lo, hi = np.array([-1.0, 0.0])[: widths[0]], np.array([2.0, 1.5])[: widths[0]]
    g = conformance_gap(N1, N2, L, (lo, hi), tol=0.02, max_pairs=400_000)
    assert g.lower <= g.upper <= g.lower + 0.02 + 1e-9
    assert _gap_on_grid(N1, N2, L, lo, hi, 25 if widths[0] == 2 else 400) <= g.upper + 1e-9
    # the witness is in the domain and has the value that is claimed
    for x in (g.x1, g.x2):
        assert np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12)
    d, y = np.abs(g.x1 - g.x2).sum(), np.abs(N1(g.x1[None]) - N2(g.x2[None])).sum()
    assert (g.delta, g.gamma) == pytest.approx((d, y))
    assert g.lower == pytest.approx(y - L * d)
    assert g.conformant(g.upper) is True and g.conformant(g.lower - 1e-6) is False
    if g.upper > g.lower + 1e-6:
        assert g.conformant(0.5 * (g.lower + g.upper)) is None


def test_gap_of_affine_controllers_by_hand():
    # |x1 - (x2 + 0.5)| - L |x1 - x2| on [-1, 3]: 4.5 at L = 0, 0.5 from L = 1 on
    K1, K2 = NeuralNetwork([[[1.0]]], [[0.0]]), NeuralNetwork([[[1.0]]], [[0.5]])
    dom = Box([-1.0], [3.0])
    for L, eps in [(0, 4.5), (0.25, 3.5), (1, 0.5), (7, 0.5)]:
        g = conformance_gap(K1, K2, L, dom, tol=1e-9)
        assert g.lower == pytest.approx(eps) and g.upper == pytest.approx(eps)


def test_gap_equals_the_same_input_difference_above_the_slope():
    # R-0223, item 2; the gap is convex and does not grow with L (item 1)
    rng = np.random.default_rng(0)
    N1 = _net(rng, (2, 10, 1))
    N2 = _change(N1, rng, 0.05)
    lip = np.prod([np.abs(W).sum(0).max() for W in N1.weights])
    x = rng.uniform(-1, 1, (20000, 2))
    same = np.abs(N1(x) - N2(x)).max()
    dom = (-np.ones(2), np.ones(2))
    g = [conformance_gap(N1, N2, v, dom, tol=1e-3) for v in (0.0, lip / 2, lip, 10 * lip)]
    for r in g[2:]:
        assert same <= r.upper + 1e-9 and r.lower <= same + 0.01
    assert g[0].upper > 5 * g[2].upper
    assert all(b.lower <= a.upper for a, b in itertools.pairwise(g))
    assert g[1].lower <= 0.5 * (g[0].upper + g[2].upper)


def test_gap_can_stop_at_a_question_or_a_budget():
    rng = np.random.default_rng(1)
    N1 = _net(rng, (2, 8, 8, 1))
    N2 = _change(N1, rng, 0.1)
    dom = (-np.ones(2), np.ones(2))
    full = conformance_gap(N1, N2, 0.1, dom, tol=1e-3)
    yes = conformance_gap(N1, N2, 0.1, dom, tol=1e-3, eps=2 * full.upper)
    no = conformance_gap(N1, N2, 0.1, dom, tol=1e-3, eps=0.5 * full.lower)
    assert yes.conformant(2 * full.upper) is True and no.conformant(0.5 * full.lower) is False
    assert yes.pairs < full.pairs and no.pairs < full.pairs
    short = conformance_gap(N1, N2, 0.1, dom, tol=1e-9, max_pairs=10)
    assert short.lower <= full.upper and full.lower <= short.upper


def test_append_and_merge():
    rng = np.random.default_rng(2)
    N1, N2 = _net(rng, (3, 7, 5, 2)), _net(rng, (3, 4, 2))
    x1, x2 = rng.normal(size=(2, 200, 3))
    more = append_layers(N2, 3)
    assert more.hidden == (4, 4, 4, 4)
    np.testing.assert_allclose(more(x1), N2(x1), atol=1e-12)
    want = np.abs(x1 - x2).sum(1), np.abs(N1(x1) - N2(x2)).sum(1)
    M = merge_networks(N1, N2)
    assert M.hidden == (7 + 4 + 6, 5 + 4 + 1, 2 * 2 + 1)
    np.testing.assert_allclose(M(np.hstack([x1, x2])).T, want, atol=1e-10)
    # the source's version clips negative outputs
    S = merge_networks(N1, N2, relu_outputs=True)
    assert S.hidden == (17, 10, 5, 5)
    clip = np.abs(np.maximum(N1(x1), 0) - np.maximum(N2(x2), 0)).sum(1)
    got = S(np.hstack([x1, x2]))
    np.testing.assert_allclose(got.T, (want[0], clip), atol=1e-10)
    assert np.max(np.abs(got[:, 1] - want[1])) > 0.1
    with pytest.raises(ValueError, match="ReLU"):
        merge_networks(N1, _net(rng, (3, 4, 2), activation="tanh"))


def test_deviation_bound():
    A, B = [[0.5, 0.1], [0.0, 0.4]], [0.0, 2.0]
    # |A| = 0.5, |B| = 2, L = 0.1: h = 0.7
    d = deviation_bound(A, B, 0.1, 0.3, 5)
    np.testing.assert_allclose(d, [0.6 * (1 - 0.7**k) / 0.3 for k in range(6)])
    # h = 1 (the second case of the theorem) and a start distance
    np.testing.assert_allclose(deviation_bound(A, B, 0.25, 0.3, 4), 0.6 * np.arange(5))
    np.testing.assert_allclose(deviation_bound(A, B, 0.1, 0, 2, start=1.0), [1, 0.7, 0.49])
    assert deviation_bound(A, B, 1e3, 1, 200)[-1] == np.inf
    with pytest.raises(ValueError, match=">= 0"):
        deviation_bound(A, B, -1, 1, 3)


PLANT = np.array([[0.9, 0.1], [-0.1, 0.8]]), np.array([[0.0], [0.3]])


def _loops():
    rng = np.random.default_rng(5)
    N1 = _net(rng, (2, 8, 8, 1), 0.7)
    return N1, _change(N1, rng, 0.02)


def test_closed_loops_from_a_box():
    A, B = PLANT
    N1, N2 = _loops()
    X0 = Box([-0.5, -0.5], [0.5, 0.5])
    r = compare_closed_loops(A, B, N1, N2, X0, Box([-3, -3], [3, 3]), 20, cells=4, tol=1e-2)
    assert r.valid == 20 and r.reason == "" and np.all(np.isfinite(r.delta))
    rng = np.random.default_rng(0)
    lo, hi = r.second_loop()
    for x0 in rng.uniform(X0.lo, X0.hi, (50, 2)):
        x1, x2 = r.simulate(x0)
        assert np.all(np.abs(x1 - x2).sum(1) <= r.delta + 1e-12)
        assert np.any(np.all((r.lo <= x1 + 1e-12) & (x1 <= r.hi + 1e-12), axis=(1, 2)))
        assert np.any(np.all((lo <= x2 + 1e-12) & (x2 <= hi + 1e-12), axis=(1, 2)))
    # the smallest of all bounds
    for g in r.bound.gaps:
        assert np.all(r.delta <= deviation_bound(A, B, g.L, g.upper, 20) + 1e-15)


def test_bound_is_false_outside_the_domain_and_is_not_given_there():
    # Two controllers that agree on [-1, 1] and differ outside. With the source's reading (check on
    # a box, then use the bound for all steps) the bound is 0; the runs drift apart.
    K1 = NeuralNetwork([[[1.0]], [[0.0]]], [[0.0], [0.0]])  # 0
    K2 = NeuralNetwork([[[1.0]], [[1.0]]], [[-1.0], [0.0]])  # max(x - 1, 0)
    dom = Box([-1.0], [1.0])
    g = conformance_gap(K1, K2, 0, dom, tol=1e-9)
    assert g.upper == pytest.approx(0, abs=1e-12)
    r = compare_closed_loops([[1.5]], [[1.0]], K1, K2, [0.5], dom, 6, gaps=g)
    x1, x2 = r.simulate([0.5])
    assert deviation_bound([[1.5]], [[1.0]], 0, g.upper, 6)[-1] < 1e-9 < np.abs(x1 - x2)[-1, 0]
    # 0.5, 0.75, 1.125: outside at step 2, and the bound is still proven there
    assert r.valid == 2 and "step 2" in r.reason
    assert np.all(np.isnan(r.delta[3:])) and np.abs(x1 - x2)[2, 0] <= r.delta[2] + 1e-12


def test_boxes_that_shrink_to_a_point():
    # lower and upper edges are computed apart and may cross by rounding
    A, B = np.array([[0.3, 0.1], [-0.1, 0.4]]), np.array([[0.02], [0.03]])
    X0, dom = Box([-0.5, -0.5], [0.5, 0.5]), Box([-2, -2], [2, 2])
    for seed in range(40):
        N1 = _net(np.random.default_rng(seed), (2, 6, 1), activation="tanh")
        N2 = NeuralNetwork(N1.weights, [N1.biases[0], N1.biases[1] + 0.01], activation="tanh")
        r = compare_closed_loops(A, B, N1, N2, X0, dom, 100, L=[1.0], tol=0.1)
        assert np.all(r.lo <= r.hi)


def test_many_outputs_against_an_affine_controller():
    # the affine controller has no gap of its own, but its box must be split as well
    x = np.linspace(-1, 1, 400)[:, None]
    for seed in range(3):
        N = _net(np.random.default_rng(seed), (1, 5, 4), activation="tanh")
        c = np.linalg.lstsq(np.hstack([x, np.ones_like(x)]), N(x), rcond=None)[0]
        K = NeuralNetwork([c[:1].T], [c[1]])
        g = conformance_gap(N, K, 30, ([-1], [1]), tol=1e-2, max_pairs=50_000)
        assert g.upper - g.lower <= 0.01 + 1e-9
        assert np.abs(N(x) - K(x)).sum(1).max() <= g.upper + 1e-9


def test_best_bound_beats_a_single_L():
    # R-0223, item 3: the smallest L is not the best one, against the remark in the source
    K1, K2 = NeuralNetwork([[[1.0]]], [[0.0]]), NeuralNetwork([[[1.0]]], [[0.001]])
    A, B, dom = [[0.5]], [[0.1]], Box([-10.0], [10.0])
    r = best_bound(A, B, K1, K2, dom, 50, L=[0, 1], tol=1e-9)
    small, large = (deviation_bound(A, B, g.L, g.upper, 50)[-1] for g in r.gaps)
    assert small == pytest.approx(0.1 * 20.001 / 0.5) and large == pytest.approx(0.0001 / 0.4)
    assert r.delta[-1] == pytest.approx(large) and r.L[-1] == 1
    # and with a plant that amplifies, a small L wins in the long run
    clip = [[1.0], [1.0]], [[1.0, -1.0]]
    K1, K2 = (NeuralNetwork(clip, [[0.001, -0.001], [b]]) for b in (-0.001, 0.0))
    r = compare_closed_loops([[0.95]], B, K1, K2, [0.0], Box([-1], [1]), 200, L=[0, 1], tol=1e-9)
    assert r.valid == 200 and r.delta[-1] == pytest.approx(0.006, rel=1e-3)
    assert r.bound.L[1] == 1 and r.bound.L[-1] == 0


def test_record():
    A, B = PLANT
    N1, N2 = _loops()
    r = compare_closed_loops(A, B, N1, N2, [0.4, -0.2], Box([-3, -3], [3, 3]), 6, tol=1e-2)
    ab = as_abstraction(r)
    rel = ab.relation
    assert rel.two_sided and isinstance(rel.precision.epsilon, PerStep)
    x1, x2 = r.simulate([0.4, -0.2])
    z1, z2 = (0, x1[0]), (0, x2[0])
    for k in range(7):
        np.testing.assert_allclose(z1[1], x1[k])
        assert rel.output_match.matches(z1, z2, rel.precision)
        far = (k, x2[k] + 2 * r.delta[k] + 0.1)
        assert not rel.output_match.matches(z1, far, rel.precision)
        if k < 6:
            z1, z2 = ab.concrete.step(z1, [0.0]), ab.abstract.step(z2, [0.0])
    ab.to_dict()


def test_wrong_inputs():
    N1, N2 = _loops()
    dom = Box([-1, -1], [1, 1])
    with pytest.raises(ValueError, match="same numbers"):
        conformance_gap(N1, _net(np.random.default_rng(0), (1, 3, 1)), 1, dom)
    with pytest.raises(ValueError, match="bounded box"):
        conformance_gap(N1, N2, 1, Box([-np.inf, 0], [1, 1]))
    with pytest.raises(ValueError, match="L must"):
        conformance_gap(N1, N2, -1, dom)
    g = conformance_gap(N1, N2, 1, dom, tol=0.1)
    with pytest.raises(ValueError, match="does not contain"):
        compare_closed_loops(*PLANT, N1, N2, [0, 0], Box([-2, -1], [1, 1]), 3, gaps=g)


# ------------------------------------------------------------------------------ the source


def test_printed_bounds():
    got = paper.bounds()
    bad = {t: [r[0] for r in rows if not r[3]] for t, rows in got.items()}
    assert {t: len(rows) for t, rows in got.items()} == {"III": 12, "VI": 5, "VII": 5, "VIII": 40}
    assert bad == {
        "III": [f"L = {L}, plant ({p})" for L in (1, 2) for p in (4, 5)],
        "VI": [],
        "VII": [],
        "VIII": ["L = 1000, k = 10", "L = 1000, k = 100"],
    }
    # the row L = 1000 of Table VIII was computed with L = 100
    d = deviation_bound(*paper.PLANT6, 100, 400, 100)
    assert paper.same_digits(d[10], 4.81e16, 3) and paper.same_digits(d[100], 2.25e161, 3)


def test_sizes_of_table_4():
    rng = np.random.default_rng(0)
    for a, b, want in paper.TABLE4:
        nets = [_net(rng, (2, *(q,) * 5, 1)) for q in (a, b)]
        M = merge_networks(*nets, relu_outputs=True)
        assert (M.n_in, *M.hidden, M.n_out) == want


def test_example_network():
    N1, N2 = paper.example()
    np.testing.assert_allclose(N1(np.array([[1.0, -1.0]]))[0], [6, 19])
    M = merge_networks(N1, append_layers(N2, 1), relu_outputs=True)
    assert (M.n_in, *M.hidden, M.n_out) == (4, 10, 6, 6, 5, 5, 2)  # Fig. 6
    x = np.random.default_rng(0).uniform(-2, 2, (50, 4))
    gamma = np.abs(N1(x[:, :2]) - N2(x[:, 2:])).sum(1)  # no output is negative here
    np.testing.assert_allclose(M(x)[:, 1], gamma, atol=1e-10)


def test_small_change_of_a_steep_network():
    # Table V: at L = 1 the gap measures the slope of one network, not the change
    N, P = paper.perturbed(1e-4)
    box = ([0, 0], [10, 10])
    at_1, above = (conformance_gap(N, P, L, box, tol=0.01) for L in (1, 1e4))
    assert at_1.lower > 1000 and above.upper < 0.2
