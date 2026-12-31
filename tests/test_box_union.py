"""Certificates that are a union of boxes, and the rule that checks them box by box (R-0309)."""

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    BoxUnion,
    CertificateNotProven,
    DataDrivenSystem,
    Decrease,
    FiniteSet,
    LinearSystem,
    PieceInputs,
    SomeInput,
    barrier_decrease,
    certificate_rules,
    check_certificate,
    invariant_set,
    register_certificate_rule,
)
from ddma.methods.monotone_invariants import MonotoneStep, check_lower_set

BARRIER = barrier_decrease(0.0)

# Saoud and Arcak, Sec. 8.1
A = {1: np.array([[1.2, 0.1], [0.2, 0.5]]), 2: np.array([[0.4, 0.1], [0.1, 1.1]])}
CORNERS = np.array([[50.0, 25], [25, 50], [36, 31]])


def two_modes(states=None):
    def f(x, u, d):
        return np.where(u == 1, x @ A[1].T, x @ A[2].T) + d

    m = MonotoneStep(f, 2, 1, d_least=[0, 0], d_largest=[0.2, 0.2])
    return m.system(states or Box([0, 0], [50, 50]), FiniteSet([[1.0], [2.0]]))


def random_union(rng, n=2, k=5):
    lo = rng.uniform(-3, 2, (k, n))
    hi = lo + rng.uniform(0, 2, (k, n))
    lo[rng.random((k, n)) < 0.2] = -np.inf
    hi[rng.random((k, n)) < 0.2] = np.inf
    return BoxUnion(lo, hi, rng.uniform(0.5, 2, n))


# --------------------------------------------------------------------------------- the function


def test_the_value_is_the_formula_and_its_sign_is_membership():
    rng = np.random.default_rng(0)
    for _ in range(20):
        V = random_union(rng)
        x = rng.uniform(-4, 5, (200, 2))
        slow = [
            min(
                max(max((a[i] - p[i]), (p[i] - h[i])) / V.scale[i] for i in range(2))
                for a, h in zip(V.lo, V.hi)
            )
            for p in x
        ]
        assert np.allclose(V(x), slow)
        inside = np.any(np.all((x[:, None] >= V.lo) & (x[:, None] <= V.hi), axis=2), axis=1)
        assert np.array_equal(V(x) <= 0, inside)
        assert V(x[0]) == V(x)[0]


def test_bounds_hold_and_the_lower_one_is_the_least_value():
    rng = np.random.default_rng(1)
    for _ in range(40):
        V = random_union(rng)
        a = rng.uniform(-4, 4, 2)
        b = a + rng.uniform(0, 2, 2)
        low, high = V.bounds(a, b)
        g = np.stack(np.meshgrid(*np.linspace(a, b, 81).T), -1).reshape(-1, 2)
        v = V(g)
        assert low[0] <= v.min() + 1e-12 and v.max() <= high[0] + 1e-12
        assert v.min() <= low[0] + 0.1  # 81 points per side, slope at most 2


def test_bounds_of_unbounded_boxes():
    V = BoxUnion.lower_set([[1.0, 2.0]])
    low, high = V.bounds([[-np.inf, -np.inf], [0, 0]], [[1, 2], [np.inf, 0]])
    assert low[0] == -np.inf and high[0] == 0
    assert low[1] == -1 and high[1] == np.inf


def test_pieces_are_the_level_set():
    rng = np.random.default_rng(2)
    V = random_union(rng)
    x = rng.uniform(-4, 5, (2000, 2))
    for level in (-0.3, 0.0, 0.4):
        lo, hi = V.pieces(level)
        inside = np.any(np.all((x[:, None] >= lo) & (x[:, None] <= hi), axis=2), axis=1)
        assert np.array_equal(V(x) <= level, inside)
    assert len(BoxUnion([0.0], [1.0]).pieces(-0.6)[0]) == 0


def test_the_largest_linear_value_on_the_set():
    V = BoxUnion.lower_set([[3.0, 1.0], [1.0, 3.0]])
    D = Box([0, 0], [2, 9])
    got = V.largest_on([[1, 0], [1, 1], [-1, 0], [0, 0]], 0.0, D)
    assert np.allclose(got, [2, 4, 0, 0])  # (2, 1) and (1, 3)
    assert V.largest_on([[1, 0]], 0.0, Box([5, 5], [6, 6]))[0] == -np.inf


def test_lower_sets_follow_the_signs():
    V = BoxUnion.lower_set([[3.0, 1.0]], signs=[-1, 1])
    assert V([3.0, 1.0]) == 0 and V([9.0, -5.0]) < 0 and V([2.0, 1.0]) == 1


@pytest.mark.parametrize(
    "make",
    [
        lambda: BoxUnion([1.0], [0.0]),
        lambda: BoxUnion([np.nan], [0.0]),
        lambda: BoxUnion([np.inf], [np.inf]),
        lambda: BoxUnion(np.zeros((0, 2)), np.zeros((0, 2))),
        lambda: BoxUnion([0.0], [1.0], scale=0.0),
        lambda: BoxUnion.lower_set([[1.0, 2.0]], signs=[1, 2]),
        lambda: BoxUnion.lower_set([[np.inf]]),
        lambda: PieceInputs([[0.0]], [[1.0]], [[1.0]], [[0.0]]),
        lambda: PieceInputs([[0.0]], [[1.0]], [[0.0], [0.0]], [[1.0], [1.0]]),
        lambda: PieceInputs([[0.0]], [[1.0]], [[-np.inf]], [[1.0]]),
    ],
)
def test_wrong_boxes_are_refused(make):
    with pytest.raises(ValueError):
        make()


# ------------------------------------------------------------------------------------- the rule


def test_the_rule_comes_before_the_one_that_cuts_the_region():
    names = certificate_rules()
    assert names.index("pieces") < names.index("boxes")
    with pytest.raises(ValueError, match="come before"):
        register_certificate_rule("never", None, None, before="no such rule")
    assert certificate_rules() == names


def test_published_example_corner_by_corner():
    """A2 (50, 25) + 0.2 = (22.7, 32.7), A1 (25, 50) + 0.2 = (35.2, 30.2),
    A1 (36, 31) + 0.2 = (46.5, 22.9)."""
    c = check_lower_set(two_modes(), CORNERS)
    assert c.rule == "pieces" and c.problem.controller.u_lo.ravel().tolist() == [2, 1, 2]
    s = two_modes()
    nxt = [s.model.highest(a, [m])[0] for a, m in zip(CORNERS, (2, 1, 1))]
    assert np.allclose(nxt, [[22.7, 32.7], [35.2, 30.2], [46.5, 22.9]])
    # least room: (25, 50) goes to (35.2, 30.2), 0.8 inside the corner (36, 31)
    assert np.isclose(c.slacks["decrease"], 0.8)
    g = c.safety()
    assert g.status == "published" and "monotone" == g.depends_on[0].assumptions[0].name


def test_a_corner_that_fails_refutes_the_set():
    with pytest.raises(CertificateNotProven) as e:
        check_lower_set(two_modes(), CORNERS[:2])
    ce = e.value.counterexample
    assert np.allclose(ce["state"], [25, 50]) and np.allclose(ce["successor"], [35.2, 30.2])
    check_lower_set(two_modes(), CORNERS[1:])  # the first corner is not needed


def test_the_corner_test_is_exact():
    """Random scalar-gain systems on a lattice: the rule says yes exactly when brute force does."""
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(150):
        M = rng.integers(0, 3, (2, 2, 2)) / 2.0  # one matrix per mode, entries 0, 1/2, 1
        shift = rng.integers(-2, 2, (2, 2)) * 1.0

        def f(x, u, d, M=M, shift=shift):
            k = u[:, 0].astype(int)
            return np.einsum("kij,kj->ki", M[k], x) + shift[k] + d

        m = MonotoneStep(f, 2, 1, d_least=[-1, 0], d_largest=[0, 1])
        s = m.system(Box([-np.inf] * 2, [6, 6]), FiniteSet([[0.0], [1.0]]))
        a = rng.integers(-2, 7, (3, 2)) * 1.0
        V = BoxUnion.lower_set(a)
        # every state of a grid that contains the corners, every mode, every extreme disturbance
        g = np.stack(np.meshgrid(*[np.arange(-4.0, 7.0)] * 2), -1).reshape(-1, 2)
        g = g[V(g) <= 0]
        ok = np.zeros(len(g), bool)
        for mode in (0.0, 1.0):
            good = np.ones(len(g), bool)
            for d in ([-1.0, 0.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 1.0]):
                y = f(g, np.full((len(g), 1), mode), np.tile(d, (len(g), 1)))
                good &= (V(y) <= 0) & np.all(y <= 6, axis=1)
            ok |= good
        try:
            check_lower_set(s, a)
            yes = True
        except CertificateNotProven as e:
            yes = False
            assert e.counterexample is not None
        assert yes == ok.all()
        seen.add(yes)
    assert seen == {True, False}


def test_boxes_that_are_not_lower_sets_are_sufficient_only():
    """x+ = x / 2 on [-2, -1] and [-1, 0] and [0, 1]: the set can be kept. The first box goes to
    [-1, -0.5], inside one box; with the cut at -0.7 it goes into two, and the rule can't tell."""
    s = LinearSystem([[0.5]], np.zeros((1, 0)), state_space=Box([-9], [9]),
                     input_space=Box(np.zeros(0), np.zeros(0)))  # fmt: skip
    yes = BoxUnion([[-2.0], [-1.0], [0.0]], [[-1.0], [0.0], [1.0]])
    assert check_certificate(s, yes, BARRIER, rule="pieces").slacks["decrease"] == 0
    no = BoxUnion([[-2.0], [-0.7]], [[-0.7], [1.0]])
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, no, BARRIER, rule="pieces")
    assert e.value.counterexample is None


def test_every_input_is_asked_for_when_no_controller_is_given():
    s = two_modes()
    with pytest.raises(CertificateNotProven):
        check_certificate(s, BoxUnion.lower_set(CORNERS), BARRIER)
    calm = MonotoneStep(lambda x, u, d: 0.5 * x + u, 1, 1, input_signs=[1])
    X = Box([-np.inf], [np.inf])
    V = BoxUnion.lower_set([[2.0]])
    c = check_certificate(calm.system(X, Box([-1], [1])), V, BARRIER)  # 0.5 * 2 + 1 = 2
    assert c.rule == "pieces" and c.slacks["decrease"] == 0
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(calm.system(X, Box([-1], [1.1])), V, BARRIER)
    assert np.allclose(e.value.counterexample["input"], [1.1])


def test_a_given_controller_is_checked_and_must_cover_the_set():
    s, V = two_modes(), BoxUnion.lower_set(CORNERS)
    good = PieceInputs(V.lo, V.hi, [[2.0], [1.0], [1.0]], [[2.0], [1.0], [1.0]])
    c = check_certificate(s, V, BARRIER, good)
    assert c.problem.controller is good
    wrong = PieceInputs(V.lo, V.hi, [[1.0], [1.0], [1.0]], [[1.0], [1.0], [1.0]])
    with pytest.raises(CertificateNotProven) as e:  # 1.2 * 50 + 0.1 * 25 + 0.2 = 62.7
        check_certificate(s, V, BARRIER, wrong)
    assert np.allclose(e.value.counterexample["successor"][0], 62.7)
    part = PieceInputs(V.lo[:2], V.hi[:2], [[2.0], [1.0]], [[2.0], [1.0]])
    with pytest.raises(CertificateNotProven, match="not shown to cover the set"):
        check_certificate(s, V, BARRIER, part)
    outside = PieceInputs(V.lo, V.hi, [[2.0], [1.0], [1.5]], [[2.0], [1.0], [1.5]])
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, V, BARRIER, outside)
    assert "input" in str(e.value)


def test_boxes_of_the_controller_cover_the_set_together():
    """x+ = 2x + u + w, |w| <= 0.5: [-1, 1] is one box of V, each quarter has an input."""
    s = LinearSystem([[2.0]], [[1.0]], Box([-8], [8]), Box([-4], [4]), E=[[1.0]],
                     disturbance=Box([-0.5], [0.5]))  # fmt: skip
    edge = np.linspace(-1, 1, 5)[:, None]
    quarters = PieceInputs(edge[:-1], edge[1:], -(edge[:-1] + edge[1:]), -(edge[:-1] + edge[1:]))
    c = check_certificate(s, BoxUnion([[-1.0]], [[1.0]]), BARRIER, quarters)
    assert c.contains([1.0]) and not c.contains([1.01])
    three = PieceInputs(edge[:-2], edge[1:-1], *[-(edge[:-2] + edge[1:-1])] * 2)
    with pytest.raises(CertificateNotProven, match="not shown to cover the set"):
        check_certificate(s, BoxUnion([[-1.0]], [[1.0]]), BARRIER, three)
    with pytest.raises(CertificateNotProven, match="not shown to cover the set"):
        check_certificate(s, BoxUnion([[2.0]], [[3.0]]), BARRIER, quarters)


def test_a_box_of_inputs_per_piece():
    m = MonotoneStep(lambda x, u, d: x + u, 1, 1, input_signs=[1])
    s = m.system(Box([-np.inf], [np.inf]), Box([-3], [3]))
    V = BoxUnion.lower_set([[5.0]])
    c = check_certificate(s, V, BARRIER, PieceInputs(V.lo, V.hi, [[-3.0]], [[0.0]]))
    assert c.correct([4.0], [2.0])[0] == 0.0 and c.correct([4.0], [-2.0])[0] == -2.0
    with pytest.raises(ValueError, match="not in the set"):
        c.correct([5.5], [0.0])
    with pytest.raises(ValueError, match="checked for the level"):
        c.correct([4.0], [0.0], level=0.5)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, BARRIER, PieceInputs(V.lo, V.hi, [[-3.0]], [[0.5]]))


def test_the_found_inputs_keep_simulated_runs_inside():
    s = two_modes()
    c = check_lower_set(s, CORNERS)
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 50, (500, 2))
    x = x[c.contains(x, 0.0)]
    for _ in range(60):
        u = c.problem.controller.answer(x)
        d = np.where(rng.random(x.shape) < 0.8, 0.2, 0.0)
        x = s.model.f(x, u, d)
        assert np.all(c.contains(x, 0.0)) and np.all((x >= 0) & (x <= 50))


def test_leaving_through_a_lower_side_is_seen():
    """x+ = x - 1 on [0, 9]: it stays below 5 but leaves the state set at 0."""
    m = MonotoneStep(lambda x, u, d: x - 1, 1, 0)
    with pytest.raises(CertificateNotProven) as e:
        check_lower_set(m.system(Box([0], [9])), [[5.0]])
    assert "stays" in str(e.value)


def test_the_two_conditions_must_hold_for_the_same_input():
    """At [0, 5]: u = 1 goes to [1, 6], too high; u = -1 goes to [-1, 4], out at the bottom."""
    m = MonotoneStep(lambda x, u, d: x + u, 1, 1)
    s = m.system(Box([0], [9]), FiniteSet([[-1.0], [1.0]]))
    with pytest.raises(CertificateNotProven):
        check_lower_set(s, [[5.0]])


def test_the_allowance_is_counted_per_side():
    """A corner coordinate of 1e9 does not excuse a miss of 1e-3 in the other coordinate."""
    m = MonotoneStep(lambda x, u, d: x + np.array([0.0, 1e-3]), 2, 0)
    with pytest.raises(CertificateNotProven):
        check_lower_set(m.system(Box([-np.inf] * 2, [np.inf] * 2)), [[1e9, 1.0]])


def test_a_miss_within_rounding_is_named():
    m = MonotoneStep(lambda x, u, d: x * (1 + 1e-12), 1, 0)
    c = check_lower_set(m.system(Box([-np.inf], [np.inf])), [[1.0]])
    assert c.slacks["decrease"] < 0
    assert not all(a.certified for a in c.safety().assumptions)


def test_nan_and_infinite_successors_are_never_proven():
    for bad in (np.nan, np.inf):
        m = MonotoneStep(lambda x, u, d, bad=bad: np.full_like(x, bad), 1, 0)
        with pytest.raises(CertificateNotProven):
            check_lower_set(m.system(Box([-np.inf], [np.inf])), [[1.0]])


def test_a_level_and_a_smaller_c():
    """x+ = x / 2, corner 4, V <= 1 is x <= 5: the next state is at most 2.5."""
    m = MonotoneStep(lambda x, u, d: 0.5 * x, 1, 0)
    s = m.system(Box([-np.inf], [np.inf]))
    V = BoxUnion.lower_set([[4.0]])
    c = check_certificate(s, V, Decrease(0.0, -1.0, level=1.0), rule="pieces")
    assert np.isclose(c.slacks["decrease"], 0.5)  # 2.5 <= 3


def test_problems_the_rule_does_not_take():
    s = LinearSystem([[0.5]], [[1.0]], state_space=Box([-9], [9]), input_space=Box([-1], [1]))
    V = BoxUnion([[-1.0]], [[1.0]])
    for d, c in ((Decrease(0.5, 0.0), None), (BARRIER, AffineFeedback([[0.0]])),
                 (BARRIER, SomeInput())):  # fmt: skip
        with pytest.raises(TypeError):
            check_certificate(s, V, d, c, rule="pieces")


def test_the_certificate_offers_the_usual_views():
    c = check_lower_set(two_modes(), CORNERS)
    assert invariant_set(c).contains([36.0, 31.0]) and not invariant_set(c).contains([40.0, 40.0])
    assert c.safety(Box([0, 0], [50, 50])).claim.specification == "safety"
    with pytest.raises(CertificateNotProven):
        c.safety(Box([0, 0], [49, 50]))
    assert c.as_abstraction() is not None


def test_a_model_without_signs_uses_its_box():
    class Shrink:
        def successor_box(self, a, b, u, v):
            return 0.5 * a, 0.5 * b

    s = DataDrivenSystem(Box([-9], [9]), Box(np.zeros(0), np.zeros(0)), model=Shrink())
    c = check_certificate(s, BoxUnion([[-1.0]], [[1.0]]), BARRIER, rule="pieces")
    assert np.isclose(c.slacks["decrease"], 0.5) and "boxes" in c.note


def test_plain_data():
    V = BoxUnion.lower_set([[1.0]])
    assert V.to_dict()["hi"] == [[1.0]] and V.n_pieces == 1 and V.dim == 1
    P = PieceInputs(V.lo, V.hi, [[0.0]], [[1.0]])
    assert P.to_dict()["u_hi"] == [[1.0]]
    assert P.nearest([2.0], [0.0]) is None and P.answer([2.0])[0] == 0.5


# ------------------------------------------------------------- findings of the two first reviews


def test_no_refutation_when_another_input_fails_only_at_the_bottom():
    """On [0, 5]^2 the set can be kept (input 1 for x1 <= 4, input 2 for x1 >= 1), but not with one
    input for the whole box: not proven, and not refuted."""

    def f(x, u, d):
        right = np.stack([x[:, 0] + 1, 0 * x[:, 0]], 1)
        left = np.stack([x[:, 0] - 1, 0 * x[:, 0] + 3], 1)
        return np.where(u == 1, right, left)

    m = MonotoneStep(f, 2, 1)
    with pytest.raises(CertificateNotProven) as e:
        check_lower_set(m.system(Box([0, 0], [5, 5]), FiniteSet([[1.0], [2.0]])), [[10.0, 5.0]])
    assert e.value.counterexample is None


@pytest.mark.parametrize(
    "f, corner",
    [
        (lambda x, u, d: 3 * x + 3 * 0.1 - 0.3, 0.0),  # 5.6e-17 in rounded numbers
        (lambda x, u, d: x * np.nan, 1.0),
    ],
)
def test_rounding_and_nan_refute_nothing(f, corner):
    m = MonotoneStep(f, 1, 0)
    with pytest.raises(CertificateNotProven) as e:
        check_lower_set(m.system(Box([-np.inf], [np.inf])), [[corner]])
    assert e.value.counterexample is None


def test_an_unbounded_input_refutes_nothing():
    m = MonotoneStep(lambda x, u, d: np.minimum(u, 1), 1, 1, input_signs=[1])
    s = m.system(Box([-np.inf], [np.inf]), Box([-np.inf], [np.inf]))
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, BoxUnion.lower_set([[2.0]]), BARRIER, rule="pieces")
    assert e.value.counterexample is None


def test_a_gain_is_left_to_the_other_rules():
    s = LinearSystem([[0.5]], [[1.0]], state_space=Box([-9], [9]), input_space=Box([-1], [1]))
    with pytest.raises(TypeError):
        V = BoxUnion([[-1.0]], [[1.0]])
        check_certificate(s, V, Decrease(0, 0, 1.0, level=0), rule="pieces")


@pytest.mark.parametrize("given", [False, True])
def test_listed_inputs_of_a_linear_system(given):
    s = LinearSystem([[2.0]], [[1.0]], state_space=Box([-10], [10]),
                     input_space=FiniteSet([[0.0], [1.0]]))  # fmt: skip
    V = BoxUnion([[-5.0]], [[5.0]])
    c = PieceInputs(V.lo, V.hi, [[0.0]], [[0.0]]) if given else SomeInput()
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, BARRIER, c)
