"""Cases in which an early version of the certificate check said yes wrongly, or failed.

Each test is one finding of the two reviews of the common base for certificates (R-0295)."""

import math

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    Decrease,
    LinearSystem,
    MaxAffine,
    Polytope,
    SomeInput,
    SystemPair,
    barrier_decrease,
    check_certificate,
)


def absolute(*scale):
    n = len(scale)
    A = np.diag(scale)
    return MaxAffine(np.vstack([A, -A])[: 2 * n], np.zeros(2 * n))


def linear(a, X, b=None, U=None, c=None, w=None):
    a = np.atleast_2d(a)
    kw = {} if w is None else {"E": np.eye(len(a)), "disturbance": Box([-w], [w])}
    B = np.zeros((len(a), 0)) if b is None else np.atleast_2d(b)
    U = Box(np.zeros(0), np.zeros(0)) if U is None else U
    return LinearSystem(a, B, state_space=X, input_space=U, c=c, **kw)


def certified(g):
    return all(a.certified for a in g.assumptions)


# ------------------------------------------------------------- the allowance is counted per row


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_a_wide_coordinate_does_not_excuse_a_miss_in_another(rule):
    s = linear(np.diag([0.5, 1.5]), Box([-1e9, -1], [1e9, 1]))
    V = MaxAffine([[1e-9, 0], [-1e-9, 0]], [0, 0])
    with pytest.raises(CertificateNotProven):  # x2 = 1 goes to 1.5
        check_certificate(s, V, Decrease(0.5), rule=rule)


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_a_wide_input_does_not_excuse_a_miss_in_another(rule):
    U = Box([-1, -1e9], [1, 1e9])
    s = linear(1.0, Box([-4], [4]), b=[[1.0, 0.0]], U=U)
    with pytest.raises(CertificateNotProven):  # u1 = -2 at x = 4
        check_certificate(
            s, absolute(1.0), Decrease(0.5, 0.5, level=4), AffineFeedback([[-0.5], [0]]), rule=rule
        )


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_the_allowance_follows_small_numbers(rule):
    s = linear(2.0, Box([-10], [10]))
    with pytest.raises(CertificateNotProven):
        check_certificate(s, absolute(1e-10), barrier_decrease(1e-10), rule=rule)


def test_a_miss_within_the_allowance_is_said_in_the_guarantee():
    s = linear(1 + 5e-10, Box([-1], [1]))
    c = check_certificate(s, absolute(1.0), Decrease(1.0, level=1))
    g = c.safety()
    assert [a.name for a in g.assumptions] == ["rounding"] and not certified(g)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, absolute(1.0), Decrease(1.0, level=1), tol=0)
    clean = check_certificate(linear(0.5, Box([-4], [4]), w=1.0), absolute(1.0), Decrease(0.5, 1))
    assert certified(clean.safety(level=4)) and certified(clean.settles(Box([-2.5], [2.5])))


# ------------------------------------------------------------------------------- the gain


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_no_input_gives_no_zero_in_the_maximum(rule):
    s = linear(0.0, Box([-2], [2]), c=[1.5])
    V = MaxAffine([[1.0], [-1.0]], [-2, -2])  # |x| - 2; the successor has V = -0.5 > -1
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(1, -1, form="max"), rule=rule)


def test_a_curved_gain_is_checked_at_every_input():
    U = Box([-2], [2])
    s = linear(0.5, Box([-10], [10]), b=1.0, U=U)
    gain = Decrease(0.5, 0, lambda nu: nu**2)
    with pytest.raises(CertificateNotProven):  # u = 0.5 adds 0.5 > 0.25
        check_certificate(s, absolute(1.0), gain, max_boxes=5000)
    with pytest.raises(TypeError):
        check_certificate(s, absolute(1.0), gain, rule="linear")


# ------------------------------------------------------------------------------- numbers


def test_growth_away_from_a_fixed_point():
    d = Decrease(1.25, -0.25)
    assert d.bound(1, 200) == 1 and d.bound(1, 10**5) == 1
    assert d.bound(0.5, 1) == pytest.approx(0.375) and d.bound(0.5, 5000) == -math.inf
    c = Decrease(-1, -1, time="continuous")
    assert c.bound(1, 40) == 1 and c.bound(1, 800) == 1
    t = Decrease(-2, 1, time="continuous").settling_time(-1, -3)
    assert t == pytest.approx(math.log(5) / 2)  # V + 1/2 runs from -1/2 to -5/2
    assert Decrease(-2, 1, time="continuous").settling_time(-0.5, -3) == math.inf


def test_overflow_in_the_maximum_form():
    assert Decrease(2, 0, form="max").bound(0, 3000) == 0
    assert Decrease(2, 1, form="max").bound(0, 3000) == math.inf


# --------------------------------------------------------------------------- sets and models


class _Log:
    dim = 1

    def __call__(self, x):
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(x)[:, 0])

    def bounds(self, lo, hi):
        with np.errstate(divide="ignore"):
            return np.log(lo[:, 0]), np.log(hi[:, 0])


def test_an_unknown_lower_end_proves_nothing():
    s = linear(0.5, Box([0], [1]), c=[1e-3])
    with pytest.raises(CertificateNotProven):  # at x = 0 the next V is log(0.001), not -inf
        check_certificate(s, _Log(), Decrease(1.0), max_boxes=5000)


class _Disk:
    dim = 2

    def box_hull(self):
        return Box([-1, -1], [1, 1])

    def contains(self, x, tol=0.0):
        return np.linalg.norm(np.atleast_2d(x), axis=1) <= 1 + tol


def test_a_round_state_set_is_refused():
    turn = np.array([[0.7, 0.7], [-0.7, 0.7]])
    with pytest.raises(TypeError, match="polytope"):
        check_certificate(linear(turn, _Disk()), absolute(1.0, 1.0), Decrease(1.0))


def test_other_outputs_noise_and_periods_are_refused():
    X, U = Box([-1], [1]), Box([-0.1], [0.1])
    s = LinearSystem(0.5, 1.0, state_space=X, input_space=U)
    sq = LinearSystem(0.5, 1.0, state_space=X, input_space=U, output_map=lambda x: x**2)
    V = MaxAffine.gap(1.0, 1.0)
    c = check_certificate(SystemPair(sq, s), V, Decrease(0.5, level=1))
    with pytest.raises(TypeError, match="output map"):
        c.precision()
    noisy = LinearSystem(0.5, 1.0, state_space=X, input_space=U, measurement_noise=X)
    with pytest.raises(ValueError, match="measurement_noise"):
        check_certificate(noisy, absolute(1.0), Decrease(0.5), AffineFeedback([[0.0]]))
    slow = LinearSystem(0.5, 1.0, state_space=X, input_space=U, time=type(s.time)(2.0))
    fast = LinearSystem(0.5, 1.0, state_space=X, input_space=U, time=type(s.time)(1.0))
    with pytest.raises(ValueError, match="length"):
        check_certificate(SystemPair(slow, fast), V, Decrease(0.5, level=1))


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_two_systems_without_inputs(rule):
    X = Box([-1], [1])
    s = linear(0.5, X)
    c = check_certificate(SystemPair(s, s), MaxAffine.gap(1.0, 1.0), Decrease(0.6, 0.1, level=1),
                          rule=rule)  # fmt: skip
    assert c.precision() == pytest.approx(1, abs=2e-3)


def test_a_counterexample_far_from_zero():
    s = linear(1.1, Box([2000], [3000]))
    with pytest.raises(CertificateNotProven) as e:
        check_certificate(s, absolute(1.0), Decrease(1.0))
    assert 2000 <= e.value.counterexample["state"][0] <= 3000


# ---------------------------------------------------------------------------------- conclusions


def test_settling_from_a_start_below_the_limit():
    s = linear(0.5, Box([-10], [10]), w=1.0)
    c = check_certificate(s, absolute(1.0), Decrease(0.5, 1))
    assert c.settles(Box([-2.5], [2.5]), start=Box([-1], [1])).claim.steps == 0


def test_an_empty_level_set_is_not_safe():
    s = linear(0.5, Box([-10], [10]))
    c = check_certificate(s, absolute(1.0), Decrease(0.5))
    with pytest.raises(CertificateNotProven):
        c.safety(level=-1)


def test_a_start_set_must_lie_in_the_level_set():
    s = linear(0.5, Box([-10], [10]), w=1.0)
    c = check_certificate(s, absolute(1.0), Decrease(0.5, 1))
    assert certified(c.safety(level=4, start=Box([-4], [4])))
    with pytest.raises(CertificateNotProven):
        c.safety(level=4, start=Box([-5], [4]))


def test_corrected_runs_never_leave_a_tight_set():
    rng = np.random.default_rng(1)
    A = np.array([[1.0, 0.1], [0.0, 1.0]])
    X, U = Box([-5, -5], [5, 5]), Box([-3], [3])
    s = LinearSystem(A, [[0.005], [0.1]], state_space=X, input_space=U)
    K = AffineFeedback([[-1.0, -1.5]])
    M = A + np.array([[0.005], [0.1]]) @ K.K
    rows = [np.eye(2)]  # the largest set never left: rows of M^k
    for _ in range(80):
        rows.append(rows[-1] @ M)
    H = np.vstack(rows)
    c = check_certificate(s, MaxAffine(np.vstack([H, -H]), np.zeros(2 * len(H))),
                          barrier_decrease(1.0), K)  # fmt: skip
    for _ in range(5):
        x = np.array([0.0, 0.0])
        for _ in range(60):
            x = s.step(x[None], c.correct(x, rng.uniform(-3, 3, 1))[None])[0]
            assert c.value(x) <= 1 + 1e-8


# ----------------------------------------------------- "some input exists": x+ = 2x + u + w


def pusher():
    """x+ = 2 x + u + w with |u| <= 5 and |w| <= 1."""
    return LinearSystem(2.0, 1.0, state_space=Box([-10], [10]), input_space=Box([-5], [5]),
                        E=1.0, disturbance=Box([-1], [1]))  # fmt: skip


def test_level_4_is_never_left_and_level_5_can_be():
    c = check_certificate(pusher(), absolute(1.0), barrier_decrease(4.0), SomeInput())
    assert c.rule == "vertices" and certified(c.safety(Box([-4], [4])))
    S = c.safe_inputs([4.0])  # 8 + u + 1 <= 4 leaves u = -5 only
    assert S.contains([-5.0]) and not S.contains([-4.9])
    assert c.correct([4.0], [0.0]) == pytest.approx([-5.0])
    assert c.correct([1.0], [0.0]) == pytest.approx([0.0])  # 2 + 1 <= 4
    with pytest.raises(CertificateNotProven, match="no input") as e:
        check_certificate(pusher(), absolute(1.0), barrier_decrease(5.0), SomeInput())
    assert abs(e.value.counterexample["state"][0]) == pytest.approx(5)
    assert e.value.slacks["decrease"] == pytest.approx(-1)  # 10 - 5 + 1 = 6


def test_a_given_rule_for_the_input_gives_the_same_answer():
    c = check_certificate(pusher(), absolute(1.0), barrier_decrease(4.0), AffineFeedback([[-1.25]]))
    assert c.slacks["decrease"] == pytest.approx(0, abs=1e-12)
    with pytest.raises(CertificateNotProven):
        check_certificate(pusher(), absolute(1.0), barrier_decrease(5.0), AffineFeedback([[-1.0]]))


def test_some_input_against_random_play():
    rng = np.random.default_rng(3)
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]])
    s = LinearSystem(A, B, state_space=Box([-2, -2], [2, 2]), input_space=Box([-1], [1]),
                     E=np.eye(2), disturbance=Box([-0.004] * 2, [0.004] * 2))  # fmt: skip
    # |x1| <= 1, |x2| <= 0.7 and |x1 + x2| <= 1
    V = MaxAffine(np.array([[1, 0], [-1, 0], [0, 1 / 0.7], [0, -1 / 0.7], [1, 1], [-1, -1]]),
                  np.zeros(6))  # fmt: skip
    c = check_certificate(s, V, barrier_decrease(1.0), SomeInput())
    x = np.zeros(2)
    for _ in range(200):
        u = c.correct(x, rng.uniform(-1, 1, 1))
        x = A @ x + B @ u + rng.choice([-0.004, 0.004], 2)
        assert c.value(x) <= 1 + 1e-9
    P = Polytope(V.A, np.ones(6))
    assert c.inside(P)


def test_some_input_needs_the_barrier_inequality():
    with pytest.raises(TypeError):
        check_certificate(pusher(), absolute(1.0), Decrease(0.5, 2, level=4), SomeInput())
    with pytest.raises(TypeError):
        SomeInput().answer([1.0])


# ---------------------------------------------------------------------------- the second review


def test_some_input_aims_at_the_offset_not_at_the_level():
    s = linear(0.0, Box([0], [100]), b=1.0, U=Box([-200], [200]))
    c = check_certificate(s, MaxAffine([[1.0]]), Decrease(0, 1, level=50), SomeInput())
    x = np.linspace(0, 50, 11)[:, None]
    assert np.all(s.step(x, c.problem.controller.answer(x)) <= 1 + 1e-9)
    s = LinearSystem([[0.1, -0.1], [-0.7, 0.4]], [[0.0], [-0.9]], Box([-1, -2], [1, 4]),
                     Box([-2.0], [2.0]))  # fmt: skip
    V = MaxAffine([[-0.8, 1.0]])
    c = check_certificate(s, V, Decrease(0, 1.69, level=3.0), SomeInput())
    x = np.random.default_rng(0).uniform([-1, -2], [1, 4], (200, 2))
    x = np.vstack([x[V(x) <= 3], [[0.12558418, 0.43703046]]])
    assert np.all(V(s.step(x, c.problem.controller.answer(x))) <= 1.69 + 1e-9)
    with pytest.raises(TypeError, match="input"):
        check_certificate(linear(0.5, Box([-1], [1])), absolute(1.0), barrier_decrease(1.0),
                          SomeInput())  # fmt: skip


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_large_numbers_elsewhere_do_not_excuse_a_miss(rule):
    V = MaxAffine([[1.0], [-1.0], [0.0]], [0, 0, -1e12])  # the third row is never the largest
    with pytest.raises(CertificateNotProven):
        check_certificate(linear(2.0, Box([-10], [10])), V, barrier_decrease(1.0), rule=rule)
    far = linear(0.5, Box([-1e10], [1e10]), c=[1.0])
    with pytest.raises(CertificateNotProven):
        check_certificate(far, absolute(1.0), Decrease(0.5), rule=rule, **(
            {"max_boxes": 5000} if rule == "boxes" else {}))  # fmt: skip


@pytest.mark.parametrize("rule", ["linear", "boxes"])
def test_a_gain_counts_as_zero_in_the_maximum_without_inputs(rule):
    s = linear(0.0, Box([-2], [2]), c=[1.5])
    V = MaxAffine([[1.0], [-1.0]], [-2, -2])
    c = check_certificate(s, V, Decrease(1, -1, 1.0, form="max"), rule=rule)
    assert c.slacks["decrease"] == pytest.approx(0.5)


def test_the_two_cell_model_needs_a_first_state_in_the_set():
    def driven(initial):
        return LinearSystem(0.5, 1.0, Box([-10], [10]), Box([-1], [1]), initial=initial)

    def certificate(initial):
        return check_certificate(driven(initial), absolute(1.0), barrier_decrease(4.0),
                                 AffineFeedback([[0.0]]))  # fmt: skip

    with pytest.raises(CertificateNotProven, match="first state"):
        certificate(Box([8], [9])).as_abstraction()
    assert certified(certificate(Box([3], [9])).as_abstraction().guarantee)


def test_settling_times_near_the_edge():
    for k in (1e-18, 1e-14):
        assert Decrease(k, -1, time="continuous").settling_time(10, 0) == pytest.approx(10)
    assert Decrease(0, 0, form="max").settling_time(1, 0) == 1
    assert Decrease(0, 1).next(math.inf) == 1
    assert Decrease(1 - 1e-9, 1).bound(0, 10) == pytest.approx(10 - 45e-9, abs=1e-13)
