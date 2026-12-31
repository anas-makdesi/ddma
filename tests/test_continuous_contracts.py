"""Contracts between the parts of a continuous-time network (ddma.methods.continuous_contracts,
Saoud, Girard and Fribourg 2021; R-0159)."""

import math

import numpy as np
import pytest

from ddma.core import Box, ContinuousTime, ContinuousTimeSystem, LinearCoupling, LinearSystem
from ddma.core.network.interconnection import interconnect
from ddma.methods.continuous_contracts import (
    InvarianceContract,
    check_invariant_box,
    check_network_contracts,
    composition_rule,
    falsify_network_contracts,
)
from ddma.methods.embedding import natural_inclusion

NONE = Box([], [])
WIDE = Box([-100.0], [100.0])


def scalar(a, e, *, c=0.0, initial=None, C=None):
    return LinearSystem(
        A=[[a]], E=[[e]], c=[c], C=C, state_space=WIDE, input_space=NONE, disturbance=WIDE,
        initial=initial, time=ContinuousTime(),
    )  # fmt: skip


def ring(parts, F_y, **kw):
    return interconnect(parts, disturbance_coupling=LinearCoupling(F_y=F_y), **kw)


def root_part(minus_x):
    half = Box([0.0], [np.inf])

    def f(x, u, w):
        return np.sqrt(np.maximum(w, 0.0)) - (x if minus_x else 0.0)

    def bounds(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        less = (x_hi, x_lo) if minus_x else (0.0, 0.0)
        return np.sqrt(np.maximum(w_lo, 0)) - less[0], np.sqrt(np.maximum(w_hi, 0)) - less[1]

    return ContinuousTimeSystem(f, half, NONE, half, initial=Box([0.0], [0.0])), bounds


# ------------------------------------------------------------------ the rule


def test_rule_picks_the_theorem():
    chain, loop = [(0, 1), (1, 2)], [(0, 1), (1, 2), (2, 0)]
    assert composition_rule(chain).theorem == 1
    assert composition_rule(chain, closed=False).theorem == 1
    assert composition_rule(loop, lipschitz_invariants=True).theorem == 3
    assert composition_rule(loop, strong=[1]).theorem == 2
    no = composition_rule(loop)
    assert not no and set(no.open_loop) == {0, 1, 2}
    # Example 9: Theorem 2 needs closed guarantees
    assert composition_rule(loop, strong=[0, 1, 2], closed=False).theorem is None


def test_every_loop_needs_a_strong_part():
    two = [(0, 1), (1, 0), (1, 2), (2, 1)]
    assert composition_rule(two, strong=[1]).theorem == 2
    r = composition_rule(two, strong=[0])
    assert r.theorem is None and set(r.open_loop) == {1, 2}
    assert composition_rule([(3, 3)]).open_loop == (3,)


# ----------------------------------------------------------------- the faces


def test_faces_of_a_linear_part_are_exact():
    # x1' = -x1 + 0.1 x2 + w, on [-1, 1] x [-10, 10], |w| <= 0: speed at x1 = 1 is at most 0
    s = LinearSystem(
        A=[[-1, 0.125], [0, -1]], E=[[1], [0]], state_space=Box([-9, -99], [9, 99]),
        input_space=NONE, disturbance=Box([-1], [1]), time=ContinuousTime(),
    )  # fmt: skip
    K = Box([-1, -4], [1, 4])
    tight = check_invariant_box(s, K, disturbances=Box([-0.5], [0.5]))
    assert tight.proven and tight.how == "exact" and tight.slack == 0.0
    over = check_invariant_box(s, K, disturbances=Box([-0.5], [math.nextafter(0.5, 1)]))
    assert not over.holds
    j, side, x, u, w = over.worst
    # the witness is a point of the face where the field points outwards
    assert (j, side) == (0, "upper") and x[0] == 1.0
    assert s.rhs(x, u, w + 1e-3)[0] > 0


def test_faces_against_dense_sampling():
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(60):
        A = rng.normal(size=(2, 2)) - 2.5 * np.eye(2)
        s = LinearSystem(
            A=A, B=rng.normal(size=(2, 1)), E=rng.normal(size=(2, 1)), c=rng.normal(size=2),
            state_space=Box([-9, -9], [9, 9]), input_space=Box([-0.5], [0.5]),
            disturbance=Box([-0.5], [0.5]), time=ContinuousTime(),
        )  # fmt: skip
        K = Box([-1.0, -1.0], [1.0, 1.0])
        got = check_invariant_box(s, K)
        corners = np.array(np.meshgrid(*[[-1, 1]] * 4)).reshape(4, -1).T * [1, 1, 0.5, 0.5]
        v = s.rhs(corners[:, :2], corners[:, 2:3], corners[:, 3:])
        slack = min((-corners[:, j] * v[:, j]).min() for j in range(2))
        assert got.slack == pytest.approx(slack, abs=1e-12)
        assert got.proven == (slack >= 0) or abs(slack) < 1e-12
        seen.add(got.proven)
    assert seen == {True, False}


def test_unbounded_sides_and_sets():
    s = scalar(-1.0, 1.0)
    up = check_invariant_box(s, Box([0.0], [np.inf]), disturbances=Box([0.0], [np.inf]))
    assert up.proven and up.slack == 0.0
    down = check_invariant_box(s, Box([0.0], [np.inf]), disturbances=Box([-np.inf], [0.0]))
    assert not down.holds and down.slack == -math.inf
    everything = check_invariant_box(s, Box([-np.inf], [np.inf]))
    assert everything.proven and everything.slack == math.inf


def test_nonlinear_part_with_bounds_or_samples():
    def f(x, u, w):
        return -(x**3) + w

    s = ContinuousTimeSystem(f, WIDE, NONE, Box([-1], [1]))
    K = Box([-1.0], [1.0])
    F = natural_inclusion(f, 1, 0, 1)
    assert check_invariant_box(s, K, bounds=F).proven
    r = check_invariant_box(s, K, bounds=F, disturbances=Box([-1], [1.1]))
    assert not r.proven and r.slack == pytest.approx(-0.1)
    sampled = check_invariant_box(s, K)
    assert sampled.holds and not sampled.proven and not sampled
    bad = check_invariant_box(s, K, disturbances=Box([-1], [1.5]))
    j, side, x, u, w = bad.worst
    assert not bad.holds and side == "upper" and f(x, u, w)[0] == pytest.approx(-bad.slack)


@pytest.mark.parametrize("use_bounds", [True, False])
def test_nan_is_never_proven(use_bounds):
    s = ContinuousTimeSystem(lambda x, u, w: x * np.nan, WIDE, NONE, None)
    b = (lambda *a: (np.array([np.nan]), np.array([np.nan]))) if use_bounds else None
    r = check_invariant_box(s, Box([0.0], [1.0]), bounds=b)
    assert not r.proven and r.slack == -math.inf


# --------------------------------------------------------------- the examples


def test_example_6_weak_contracts_do_not_close_a_loop():
    part, bounds = root_part(False)
    net = ring([part], [[1.0]])
    zero = Box([0.0], [0.0])
    c = InvarianceContract(zero, disturbances=zero, lipschitz="state", bounds=bounds)
    r = check_network_contracts(net, [c])
    assert r.faces[0].proven and r.guarantee is None and r.rule.theorem is None
    # the runaway solution t^2/4 of the loop
    t = np.linspace(0, 3, 7)[:, None]
    assert np.allclose(net.system.rhs(t**2 / 4, None), t / 2)
    # a margin cannot repair it: the enlarged guarantee does not fit the assumption
    m = InvarianceContract(zero, disturbances=zero, margin=0.1, lipschitz="state", bounds=bounds)
    r = check_network_contracts(net, [m])
    assert r.rule.theorem == 2 and not r and "outside the assumption" in r.failures[0]


@pytest.mark.parametrize("eps, ok", [(0.0, False), (0.5, True), (2.0, True), (2.01, False)])
def test_example_10_margin(eps, ok):
    part, bounds = root_part(True)
    net = ring([part], [[1.0]])
    c = InvarianceContract(
        Box([0.0], [2.0]), disturbances=Box([0.0], [4.0]), margin=eps, lipschitz="state",
        signal_set=Box([0.0], [np.inf]),
        bounds=bounds,
    )  # fmt: skip
    r = check_network_contracts(net, [c])
    assert r.proven == ok
    if ok:
        assert r.rule.theorem == 2 and r.guarantee.status == "published"
        assert {a.name for a in r.guarantee.assumptions} == {
            "environment", "lipschitz", "vector_field_bounds", "bounds_rounding", "signal_set",
        }  # fmt: skip
        assert falsify_network_contracts(net, [c], horizon=5, step=0.05) is None


def test_example_11():
    b = 3.0
    parts = [scalar(-a, a, initial=Box([0], [bi])) for a, bi in ((1.0, 1.0), (2.0, b))]
    net = ring(parts, [[0, 1], [1, 0]])
    cs = [InvarianceContract(Box([0.0], [b]))] * 2
    r = check_network_contracts(net, cs)
    assert r and r.rule.theorem == 3 and [f.slack for f in r.faces] == [0.0, 0.0]
    assert r.guarantee.results == ("R-0159",)
    assert [a.name for a in r.guarantee.assumptions] == ["environment"]
    assert r.guarantee.to_dict()["claim"]["names"] == ["0", "1"]
    small = check_network_contracts(net, [InvarianceContract(Box([0], [v])) for v in (1.0, b)])
    assert not small


# ------------------------------------------------------------------ networks


def test_contracts_agree_with_the_whole_network():
    """Certified parts give an invariant box of the composed linear system; when every part reads
    each signal once and never itself, the converse holds too (cherkaoui2026invariance,
    Thm. 4.1)."""
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(80):
        n = 3
        a, e = -rng.uniform(1, 4, n), rng.uniform(-1, 1, (n, n))
        np.fill_diagonal(e, 0)
        c = rng.normal(size=n) * 0.5
        parts = [
            LinearSystem(
                A=[[a[i]]], E=[e[i]], c=[c[i]], state_space=WIDE, input_space=NONE,
                disturbance=Box([-9] * n, [9] * n), time=ContinuousTime(),
            )
            for i in range(n)
        ]  # fmt: skip
        net = ring(parts, np.vstack([np.eye(n)] * n))
        half = rng.uniform(0.5, 1.5, n)
        cs = [InvarianceContract(Box([-h], [h])) for h in half]
        r = check_network_contracts(net, cs, initial="invariant")
        whole = LinearSystem(
            A=np.diag(a) + e, c=c, state_space=Box([-9] * n, [9] * n), input_space=NONE,
            time=ContinuousTime(),
        )  # fmt: skip
        assert r.proven == check_invariant_box(whole, Box(-half, half)).proven
        if r:
            assert falsify_network_contracts(net, cs, horizon=2, step=0.1, runs=20) is None
        seen.add(r.proven)
    assert seen == {True, False}


def test_chain_uses_theorem_1_with_less_smoothness():
    first = scalar(-1.0, 0.0, initial=Box([0], [1]))
    part, bounds = root_part(True)
    net = ring([first, part], [[0, 0], [1, 0]])
    cs = [
        InvarianceContract(Box([0.0], [1.0])),
        InvarianceContract(Box([0.0], [1.0]), lipschitz="state", bounds=bounds),
    ]
    r = check_network_contracts(net, cs)
    assert r and r.rule.theorem == 1


def test_missing_premises_are_named():
    part, bounds = root_part(True)
    net = ring([scalar(-1.0, 0.0, initial=Box([0], [1])), part], [[0, 0], [1, 0]])
    ok = InvarianceContract(Box([0.0], [1.0]))
    second = Box([0.0], [1.0])
    r = check_network_contracts(net, [ok, InvarianceContract(second, bounds=bounds)])
    assert not r and any("Lipschitz" in f for f in r.failures)
    r = check_network_contracts(net, [ok, InvarianceContract(second, lipschitz="state")])
    assert not r and any("sampled" in f for f in r.failures)
    late = InvarianceContract(Box([0.5], [1.0]))
    r = check_network_contracts(net, [late, InvarianceContract(second, lipschitz="state")])
    assert any("start outside" in f for f in r.failures)
    narrow = InvarianceContract(Box([0.0], [1.0]), guarantee=Box([0.0], [0.5]))
    r = check_network_contracts(net, [narrow, InvarianceContract(second, lipschitz="state")])
    assert any("leave the guarantee" in f for f in r.failures)


def test_outputs_external_signals_and_names():
    # y = 2 x; the second part receives y1 + d with |d| <= 1
    parts = [scalar(-1.0, 1.0, C=[[2.0]]), scalar(-1.0, 1.0)]
    net = interconnect(
        parts, names=("a", "b"),
        disturbance_coupling=LinearCoupling(F_y=[[0, 0.25], [1, 0]], F_v=[[0], [1]]),
        disturbance=Box([-1.0], [1.0]),
    )  # fmt: skip
    cs = {"a": InvarianceContract(Box([-1], [1])), "b": InvarianceContract(Box([-3], [3]))}
    r = check_network_contracts(net, cs, initial="invariant")
    assert r and r.rule.theorem == 3
    assert r.assumptions[1][1].hi[0] == 3.0 and r.assumptions[0][1].hi[0] == 0.75
    more = check_network_contracts(net, cs, initial="invariant", disturbances=Box([-1.0], [1.5]))
    assert not more
    assert not check_network_contracts(net, cs)  # no initial set: the whole state set
    out = falsify_network_contracts(net, cs, disturbances=Box([4.0], [5.0]), horizon=9, step=0.1)
    assert out is not None and out[2] == "b"


def test_margin_uses_the_exact_sum_and_only_theorem_2():
    # with everything Lipschitz the margin is not needed and not applied
    net = ring([scalar(-1.0, 1.0)], [[1.0]])
    c = InvarianceContract(Box([0.0], [1.0]), disturbances=Box([0.0], [1.0]), margin=0.5)
    r = check_network_contracts(net, [c], initial="invariant")
    assert r and r.rule.theorem == 3


def test_refusals():
    net = ring([scalar(-1.0, 1.0)], [[1.0]])
    K = InvarianceContract(Box([0.0], [1.0]))
    with pytest.raises(TypeError, match="linear coupling"):
        bent = interconnect(
            [scalar(-1.0, 1.0)], disturbance_coupling=lambda y, d: np.sin(y), disturbance=NONE
        )
        check_network_contracts(bent, [K])
    dt = LinearSystem(A=[[0.5]], state_space=WIDE, input_space=NONE)
    with pytest.raises(TypeError, match="continuous-time"):
        check_network_contracts(interconnect([dt]), [K])
    with pytest.raises(TypeError, match="continuous-time"):
        check_invariant_box(dt, K.invariant)
    with pytest.raises(ValueError, match="one contract per"):
        check_network_contracts(net, [K, K])
    with pytest.raises(ValueError, match="unknown"):
        check_network_contracts(net, {"z": K})
    with pytest.raises(TypeError, match="InvarianceContract"):
        check_network_contracts(net, [None])
    with pytest.raises(ValueError, match="margin"):
        InvarianceContract(Box([0], [1]), margin=-1.0)
    with pytest.raises(ValueError, match="lipschitz"):
        InvarianceContract(Box([0], [1]), lipschitz="yes")


# ------------------------------------------------- found by the reviews of PR 303


@pytest.mark.parametrize("bad", [0, 1])
@pytest.mark.parametrize("use_bounds", [True, False])
def test_nan_on_one_face_is_not_forgotten(bad, use_bounds):
    def speed(x):
        v = np.where(np.asarray(x) == bad, np.nan, 0.5 - np.asarray(x))
        return v

    s = ContinuousTimeSystem(lambda x, u, w: speed(x), WIDE, NONE, None)
    b = (lambda x_lo, x_hi, *a: (speed(x_lo), speed(x_lo))) if use_bounds else None
    r = check_invariant_box(s, Box([0.0], [1.0]), bounds=b)
    assert not r.proven and r.slack == -math.inf
    assert r.worst[1] == ("lower", "upper")[bad]


def test_bounds_with_a_nan_upper_end_or_the_wrong_order():
    s = ContinuousTimeSystem(lambda x, u, w: x, WIDE, NONE, None)
    K = Box([0.0], [1.0])
    r = check_invariant_box(s, K, bounds=lambda *a: (np.array([np.nan]), np.array([0.0])))
    assert not r.proven
    with pytest.raises(ValueError, match="above the upper"):
        check_invariant_box(s, K, bounds=lambda *a: (np.array([1.0]), np.array([-1.0])))


def test_coarse_bounds_are_not_a_violation():
    def f(x, u, w):
        return w * x - w * x - 0.1 * x

    s = ContinuousTimeSystem(f, WIDE, NONE, Box([-1], [1]))
    r = check_invariant_box(s, Box([-1.0], [1.0]), bounds=natural_inclusion(f, 1, 0, 1))
    assert r.holds and not r.proven and r.slack < 0
    net = interconnect([s])
    c = InvarianceContract(
        Box([-1.0], [1.0]), lipschitz="all", bounds=natural_inclusion(f, 1, 0, 1)
    )
    rep = check_network_contracts(net, [c], initial="invariant")
    assert not rep and "do not exclude" in rep.failures[0]


def test_the_state_set_does_not_cut_the_margin():
    """x' = sqrt(w - 1), w = x, on X = K = [0, 1]: x = 1 + t^2/4 leaves at once."""

    def f(x, u, w):
        return np.sqrt(np.maximum(w - 1, 0.0))

    def bounds(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        return f(None, None, w_lo), f(None, None, w_hi)

    K = Box([0.0], [1.0])
    part = ContinuousTimeSystem(f, K, NONE, WIDE, initial=Box([1.0], [1.0]))
    net = ring([part], [[1.0]])
    c = InvarianceContract(K, disturbances=K, margin=0.5, lipschitz="state", bounds=bounds)
    r = check_network_contracts(net, [c])
    assert r.rule.theorem == 2 and not r and "outside the assumption" in r.failures[0]
    with pytest.raises(ValueError, match="does not contain its guarantee"):
        small = InvarianceContract(K, margin=0.5, lipschitz="state", signal_set=Box([0], [0.5]))
        check_network_contracts(net, [small])


def test_initial_set_of_the_wrong_size():
    net = ring([scalar(-1.0, 0.5)] * 2, [[0, 1], [1, 0]], initial=Box([0.0], [0.1]))
    with pytest.raises(ValueError, match="initial set"):
        check_network_contracts(net, [InvarianceContract(Box([-1.0], [1.0]))] * 2)
    big = ring([scalar(-1.0, 0.5)] * 2, [[0, 1], [1, 0]], initial=Box([0.0] * 3, [0.1] * 3))
    with pytest.raises(ValueError, match="initial set"):
        check_network_contracts(big, [InvarianceContract(Box([-1.0], [1.0]))] * 2)


def test_initial_set_without_dim_is_measured_by_its_box():
    class Hull:
        dim = None

        def __init__(self, n):
            self.n = n

        def box_hull(self):
            return Box([0.0] * self.n, [0.1] * self.n)

    cs = [InvarianceContract(Box([-1.0], [1.0]))] * 2
    parts, W = [scalar(-1.0, 0.5)] * 2, [[0, 1], [1, 0]]
    assert check_network_contracts(ring(parts, W, initial=Hull(2)), cs)
    with pytest.raises(ValueError, match="initial set"):
        check_network_contracts(ring(parts, W, initial=Hull(3)), cs)


def test_given_bounds_list_their_rounding_as_an_assumption():
    def f(x, u, w):
        return -(x**3) + w

    net = interconnect([ContinuousTimeSystem(f, WIDE, NONE, Box([-1], [1]))])
    c = InvarianceContract(
        Box([-1.0], [1.0]), lipschitz="all", bounds=natural_inclusion(f, 1, 0, 1)
    )
    g = check_network_contracts(net, [c], initial="invariant").guarantee
    assert "bounds_rounding" in [a.name for a in g.assumptions]


def test_signal_set_of_the_wrong_size_is_refused_with_every_theorem():
    net = ring([scalar(-1.0, 0.5)] * 2, [[0, 1], [1, 0]])
    c = InvarianceContract(Box([-1.0], [1.0]), signal_set=Box([-2, -2], [2, 2]))
    with pytest.raises(ValueError, match="signal set"):
        check_network_contracts(net, [c] * 2, initial="invariant")


def test_reported_boxes_are_rounded_outwards():
    from fractions import Fraction

    from ddma.methods.continuous_contracts import _float_box, _within

    third = Fraction(1, 3)
    for v in (third, -third, Fraction(1, 10), -Fraction(1, 10)):
        lo, hi = _float_box(([v], [v]))
        assert Fraction(float(lo[0])) < v < Fraction(float(hi[0]))
    with pytest.raises(ValueError):
        _within(([0], [1]), ([0, 0], [1, 1]))


def test_a_part_that_reads_itself_can_fail_alone():
    """x' = x - w with w = x: the network stands still, the part alone leaves [0, 1] (R-0159, 7)."""
    K = Box([0.0], [1.0])
    net = ring([scalar(1.0, -1.0)], [[1.0]])
    r = check_network_contracts(net, [InvarianceContract(K)], initial="invariant")
    assert not r and r.faces[0].slack == -1.0
    assert falsify_network_contracts(net, [InvarianceContract(K)], horizon=1, step=0.1) is None


def test_output_map_is_recognised_by_its_class():
    class _LinearOutput:  # same name as the core's class, another map
        def __call__(self, x):
            return 5 * np.asarray(x)

    part = LinearSystem(
        A=[[-1.0]], E=[[1.0]], state_space=WIDE, input_space=NONE, disturbance=WIDE,
        time=ContinuousTime(), output_map=_LinearOutput(),
    )  # fmt: skip
    net = ring([part], [[1.0]])
    c = InvarianceContract(Box([-1.0], [1.0]), lipschitz="all")
    assert not check_network_contracts(net, [c], initial="invariant")


def test_very_large_numbers_do_not_raise():
    s = scalar(-1e308, 1.0)
    r = check_invariant_box(s, Box([-10.0], [10.0]), disturbances=Box([0.0], [0.0]))
    assert r.proven and r.slack >= 1e308
    r = check_invariant_box(s, Box([10.0], [20.0]), disturbances=Box([0.0], [0.0]))
    assert not r.holds and r.slack == -math.inf
