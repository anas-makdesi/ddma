"""Certificates proven from single steps and slope limits (ddma.core.certificate.sample_check,
R-0319)."""

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Assumption,
    Box,
    CertificateNotProven,
    Decrease,
    MaxAffine,
    PolynomialFeedback,
    PolynomialFunction,
    Quadratic,
    SystemFromSamples,
    TransitionData,
    barrier_decrease,
    check_certificate,
)
from ddma.core.geometry.polytope import Polytope
from ddma.methods.sampled_certificates import (
    find_barrier,
    find_controller,
    largest_level,
    recording,
)
from ddma.numerics.polynomials import Polynomial

SQUARE = PolynomialFunction.of(lambda x: x**2, 1)
LINE = Box([-1.5], [1.5])


def cubic(x, u=None):
    return 0.5 * x + 0.125 * x**3


def scalar(**more):
    more.setdefault("ask", cubic)
    return SystemFromSamples(LINE, [[0.5]], [[1.4]], **more)


def steps(f, X, U=None):
    X = np.asarray(X, float)
    U = np.zeros((len(X), 0)) if U is None else np.asarray(U, float)
    return TransitionData(X, U, f(X, U))


def test_example_by_hand():
    # x+ = 0.5 x, V = x^2, slope exact. The step from 0 goes to 0, and on [-1, 1]
    # V(x+) = (0.5 x)^2 <= 0.25, so the slack of "V(x+) <= 1" is 0.75
    s = SystemFromSamples(LINE, [[0.5]], [[0.5]], data=steps(lambda x, u: 0.5 * x, [[0.0]]))
    proof = check_certificate(s, SQUARE, barrier_decrease(1.0))
    assert proof.rule == "samples"
    assert 0 < proof.slacks["decrease"] <= 0.75
    g = proof.safety(start=Box([-1], [1]))
    assert not g.conditional()
    assert "jacobian_bounds" in {a.name for a in g.all_assumptions()}
    assert any("R-0319" in part.results for part in g.chain())


@pytest.mark.parametrize("noise", [None, 0.1])
def test_a_cubic_map(noise):
    W = None if noise is None else Box([-noise], [noise])
    c = check_certificate(scalar(disturbance=W), SQUARE, barrier_decrease(1.0))
    true = 1 - (0.625 + (noise or 0)) ** 2
    assert 0 <= c.slacks["decrease"] <= true
    # at x = 1 the next V is 0.39, more than 0.3
    with pytest.raises(CertificateNotProven):
        check_certificate(scalar(disturbance=W), SQUARE, Decrease(0.3, level=1.0))


def test_recorded_steps_only():
    few = scalar(ask=None, data=steps(cubic, np.linspace(-1.5, 1.5, 3)[:, None]))
    enough = scalar(ask=None, data=steps(cubic, np.linspace(-1.5, 1.5, 9)[:, None]))
    with pytest.raises(CertificateNotProven, match="none of the 3 steps is near enough"):
        check_certificate(few, SQUARE, Decrease(0.5, 0.05, level=1.0))
    c = check_certificate(enough, SQUARE, Decrease(0.5, 0.05, level=1.0))
    assert 0 <= c.slacks["decrease"] <= 0.05


def test_a_step_that_was_seen_refutes():
    data = steps(lambda x, u: 1.2 * x, [[0.9], [0.1]])
    s = SystemFromSamples(LINE, [[1.0]], [[1.4]], data=data)
    with pytest.raises(CertificateNotProven, match="step that was seen") as err:
        check_certificate(s, SQUARE, barrier_decrease(1.0))
    assert err.value.counterexample["state"] == [0.9]


def test_an_equality_is_not_proven():
    # x+ = x keeps every level, with equality: no margin, so this rule cannot prove it
    s = SystemFromSamples(LINE, [[1.0]], [[1.0]], ask=lambda x, u: x)
    with pytest.raises(CertificateNotProven):
        check_certificate(s, SQUARE, barrier_decrease(1.0), max_boxes=2000)


def test_steps_outside_the_sets_are_left_out():
    # outside [-1.5, 1.5] the slope limits need not hold; this step would "prove" too much
    data = TransitionData([[1.6]], np.zeros((1, 0)), [[0.0]])
    s = SystemFromSamples(LINE, [[-0.9]], [[0.9]], data=data)
    with pytest.raises(CertificateNotProven, match="no step starts"):
        check_certificate(s, SQUARE, barrier_decrease(1.0))


def test_estimated_slopes_are_named():
    known = Assumption("lipschitz_estimate", "1.1 times the largest one seen", certified=False)
    c = check_certificate(scalar(slope_assumption=known), SQUARE, barrier_decrease(1.0))
    g = c.safety(start=Box([-1], [1]))
    assert g.conditional() and "lipschitz_estimate" in {a.name for a in g.all_assumptions()}


def test_wrong_descriptions_are_refused():
    ask = dict(ask=cubic)
    with pytest.raises(ValueError, match="give data"):
        SystemFromSamples(LINE, [[0.5]], [[1.4]])
    with pytest.raises(ValueError, match="shape"):
        SystemFromSamples(LINE, [[0.5, 1]], [[1.4]], **ask)
    with pytest.raises(ValueError, match="larger"):
        SystemFromSamples(LINE, [[2.0]], [[1.4]], **ask)
    with pytest.raises(ValueError, match="dimensions"):
        SystemFromSamples(LINE, [[0.5]], [[1.4]], data=steps(lambda x, u: x, [[1.0, 2.0]]))
    from ddma.core.geometry.sets import UnionSet

    with pytest.raises(TypeError, match="straight line"):
        SystemFromSamples(UnionSet((LINE, Box([3], [4]))), [[0.5]], [[1.4]], **ask)
    bad = scalar(ask=lambda x, u: np.full_like(x, np.nan))
    with pytest.raises(ValueError, match="finite"):
        check_certificate(bad, SQUARE, barrier_decrease(1.0))


# ----------------------------------------------------------------- random systems against the truth


def _random_case(rng):
    """A random polynomial map with true slope limits, a function and a controller."""
    n, m = int(rng.integers(1, 3)), int(rng.integers(0, 2))
    N = n + m
    maps = []
    for _ in range(n):
        terms = {tuple(int(v) for v in rng.multinomial(d, [1 / N] * N)): float(rng.normal() * 0.3)
                 for d in (0, 1, 1, 2, 3)}  # fmt: skip
        maps.append(Polynomial(N, terms))
    lo, hi = -rng.uniform(0.5, 1, N), rng.uniform(0.5, 1, N)
    J = [[PolynomialFunction(q.derivative(j)).bounds(lo[None], hi[None]) for j in range(N)]
         for q in maps]  # fmt: skip
    J0, J1 = (np.array([[float(e[k][0]) for e in row] for row in J]) for k in (0, 1))

    def f(x, u):
        Z = np.hstack([x, u])
        return np.stack([PolynomialFunction(q)(Z) for q in maps], axis=1)

    kind = rng.integers(3)
    if kind == 0:
        L = rng.normal(size=(n, n))
        V = Quadratic(L @ L.T + 0.3 * np.eye(n))
    elif kind == 1:
        V = MaxAffine(rng.normal(size=(3, n)), rng.normal(size=3) * 0.2)
    else:
        V = PolynomialFunction(Polynomial(n, {
            tuple(int(v) for v in rng.multinomial(d, [1 / n] * n)): float(rng.normal())
            for d in (0, 1, 2, 3, 4)}))  # fmt: skip
    control = None
    if m and rng.random() < 0.6:
        room = 0.9 * min(-lo[n], hi[n])
        if rng.random() < 0.5:
            control = AffineFeedback(rng.uniform(-1, 1, (1, n)) * room / n)
        else:
            e = tuple(int(v) for v in 2 * np.eye(n, dtype=int)[0])
            control = PolynomialFeedback([Polynomial(n, {e: float(room), (0,) * n: 0.05 * room})])
    W = Box(-np.full(n, 0.05), np.full(n, 0.1)) if rng.random() < 0.5 else None
    return n, m, lo, hi, J0, J1, f, V, control, W


@pytest.mark.parametrize("seed", range(60))
def test_random_systems_against_dense_points(seed):
    """The rule never proves more than a dense set of true steps allows, and proves a claim with
    room to spare."""
    rng = np.random.default_rng(seed)
    n, m, lo, hi, J0, J1, f, V, control, W = _random_case(rng)
    U = Box(lo[n:], hi[n:]) if m else None
    grid = np.stack(np.meshgrid(*[np.linspace(a, b, 41) for a, b in zip(lo, hi)]), -1)
    grid = grid.reshape(-1, n + m)
    x = grid[:, :n]
    u = grid[:, n:] if control is None else control.answer(x).reshape(len(x), -1)
    y = f(x, u)
    ends = [np.zeros(n)]
    if W is not None:
        corners = np.ndindex(*[2] * n)
        ends = [np.array([[W.lo, W.hi][k][i] for i, k in enumerate(c)]) for c in corners]
    after = np.max([np.asarray(V(y + w)) for w in ends], axis=0)
    # successors must stay in the state set for a proof: ask for V <= level only where they do
    kappa = float(rng.choice([0.0, 0.5, 0.9, 1.0]))
    gain = float(rng.choice([0.0, 0.2])) if m and control is None else 0.0
    here = kappa * np.asarray(V(x))
    room = gain * np.abs(u[:, 0]) if gain else 0.0
    # sum: V+ <= kappa V + c + gain |u|;  max: V+ <= max(kappa V, c, gain |u|)
    form = str(rng.choice(["sum", "max"]))
    c_true = float(np.max(after - here - room))
    if form == "max":
        above = after > np.maximum(here, room) if gain else after > here
        if not above.any():
            return  # true for every c
        c_true = float(after[above].max())

    def ask(a, b):
        w = 0.0 if W is None else W.lo + (W.hi - W.lo) * rng.random(a.shape)
        return f(a, b) + w

    s = SystemFromSamples(Box(lo[:n], hi[:n]), J0, J1, ask=ask, input_space=U, disturbance=W)
    size = float(np.ptp(np.asarray(V(x)))) + 1e-3
    small = dict(max_boxes=6000, max_samples=6000)
    # a false claim, false by little: never proven
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(kappa, c_true - 1e-6 * size, gain, form), control, **small)
    # true with room: the slack of "decrease" must not be larger than the true one
    stays = np.all((y + ends[-1] <= hi[:n]) & (y + ends[0] >= lo[:n]))
    try:
        spare = 4.0 * size
        c = check_certificate(s, V, Decrease(kappa, c_true + spare, gain, form), control, **small)
    except CertificateNotProven as err:
        assert not stays or err.counterexample is None
    else:
        assert stays
        assert form == "max" or c.slacks["decrease"] <= spare * (1 + 1e-9)


def test_the_slack_never_passes_the_truth_on_boxes():
    """The bound itself, on random boxes and steps, against points of the box."""
    from ddma.core.certificate.certificates import CertificateProblem
    from ddma.core.certificate.sample_check import _Check

    for seed in range(60):
        rng = np.random.default_rng(1000 + seed)
        n, m, lo, hi, J0, J1, f, V, control, W = _random_case(rng)
        U = Box(lo[n:], hi[n:]) if m else None
        s = SystemFromSamples(Box(lo[:n], hi[:n]), J0, J1, ask=f, input_space=U, disturbance=W)
        d = Decrease(0.8, 0.1, 0.3 if m and control is None else 0.0,
                     "max" if seed % 2 else "sum")  # fmt: skip
        p = CertificateProblem(s, V, d, control)
        check = _Check(p)
        q = n + p.n_free
        ends = np.sort(rng.uniform(lo[:q], hi[:q], (20, 2, q)), axis=1)
        if seed % 3 == 0:  # small boxes
            ends[:, 1] = np.minimum(ends[:, 0] + 0.02, hi[:q])
        xs = rng.uniform(lo[:n], hi[:n], (20, n))
        us = rng.uniform(lo[n:], hi[n:], (20, m))
        wide = (np.zeros(n), np.zeros(n)) if W is None else (W.lo, W.hi)
        ys = f(xs, us) + rng.uniform(*wide, (20, n))
        names, M, _ = check.slacks((ends[:, 0], ends[:, 1]), (xs, us, ys))
        for _ in range(50):
            z = ends[:, 0] + rng.random((20, q)) * (ends[:, 1] - ends[:, 0])
            u = check.input_at(z)
            y = f(z[:, :n], u) + rng.uniform(*wide, (20, n))
            nu = np.max(np.abs(z[:, n:]), axis=1, initial=0.0)
            side = [d.next(float(a), float(b)) for a, b in zip(np.asarray(V(z[:, :n])), nu)]
            true = {"decrease": np.array(side) - np.asarray(V(y)),
                    "stays": np.min(np.hstack([hi[:n] - y, y - lo[:n]]), axis=1)}  # fmt: skip
            if m and control is not None:
                true["input"] = np.min(np.hstack([hi[n:] - u, u - lo[n:]]), axis=1)
            for k, name in enumerate(names):
                assert np.all(M[:, k] <= true[name] + 1e-9), (seed, name)


def test_inputs_in_a_polytope():
    # x+ = 0.5 x + 0.5 (u1 + u2) with |u1| + |u2| <= 0.8: |x+| <= 0.9 from |x| <= 1, while the box
    # of the inputs would allow 1.3
    H = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)
    U = Polytope(H, np.full(4, 0.8))
    s = SystemFromSamples(LINE, [[0.5] * 3], [[0.5] * 3], input_space=U,
                          ask=lambda x, u: 0.5 * x + 0.5 * u.sum(1, keepdims=True))  # fmt: skip
    c = check_certificate(s, SQUARE, barrier_decrease(1.0))
    assert 0 <= c.slacks["decrease"] <= 1 - 0.9**2 + 1e-12


# ------------------------------------------------------------------------------ the searches


def test_find_barrier_asks_few_steps():
    # the supply and demand model of Aminzadeh et al.
    s = SystemFromSamples(Box([0.5], [2.7]), [[0.7]], [[0.9]], ask=lambda x, u: 0.8 * x + 0.5)
    start, avoid = Box([0.5], [0.6]), Box([2.6], [2.7])
    c = find_barrier(s, start, avoid)
    g = c.safety(start=start, avoid=avoid)
    assert not g.conditional()
    assert int(c.note.split()[0]) < 40


def test_find_barrier_reports_when_nothing_is_there():
    s = SystemFromSamples(LINE, [[1.1]], [[1.3]], ask=lambda x, u: 1.2 * x)
    with pytest.raises(CertificateNotProven):
        find_barrier(s, Box([0.5], [0.6]), Box([1.0], [1.5]))


def test_find_barrier_from_recorded_steps_only():
    X = np.linspace(0.5, 2.7, 60)[:, None]
    f = lambda x, u: 0.8 * x + 0.5  # noqa: E731
    s = SystemFromSamples(Box([0.5], [2.7]), [[0.7]], [[0.9]], data=steps(f, X))
    start, avoid = Box([0.5], [0.6]), Box([2.6], [2.7])
    assert find_barrier(s, start, avoid).safety(start=start, avoid=avoid) is not None


def test_largest_level():
    # x+ = 0.5 x + 0.125 x^3 grows only for |x| > 2: on [-1.5, 1.5] every level up to 2.25 is kept
    c = largest_level(scalar(), SQUARE, 2.25, accuracy=0.05)
    assert c.problem.decrease.level > 2.0
    # x+ = 2 x^2 keeps |x| <= 0.5 only
    s = SystemFromSamples(Box([-1], [1]), [[-4.0]], [[4.0]], ask=lambda x, u: 2 * x**2)
    c = largest_level(s, SQUARE, 1.0, accuracy=0.01)
    assert 0.2 < c.problem.decrease.level <= 0.25
    with pytest.raises(CertificateNotProven):
        largest_level(
            SystemFromSamples(LINE, [[1.1]], [[1.3]], ask=lambda x, u: 1.2 * x), SQUARE, 1
        )


def test_recording_keeps_every_step():
    s, known = recording(scalar())
    check_certificate(s, SQUARE, barrier_decrease(1.0))
    first = len(known())
    again, more = recording(dataclasses.replace(s, data=known()))
    check_certificate(again, SQUARE, barrier_decrease(1.0))
    assert len(more()) == first > 0


def test_find_controller_from_recorded_steps():
    pytest.importorskip("cvxpy")
    A, B = np.array([[1, 0.1], [0, 1.0]]), np.array([[0], [0.1]])

    def f(x, u):
        return x @ A.T + u @ B.T + 0.02 * np.sin(x[:, :1]) * [[0, 1]]

    rng = np.random.default_rng(0)
    X, U = rng.uniform(-1, 1, (200, 2)), rng.uniform(-3, 3, (200, 1))
    s = SystemFromSamples(
        Box([-1, -1], [1, 1]), [[1, 0.1, 0], [-0.02, 1, 0.1]], [[1, 0.1, 0], [0.02, 1, 0.1]],
        data=steps(f, X, U), input_space=Box([-3], [3]),
    )  # fmt: skip
    c = find_controller(s)
    x = rng.uniform(-1, 1, (2000, 2))
    V, level = c.problem.V, c.problem.decrease.level
    x = x[np.asarray(V(x)) <= level]
    assert len(x) > 200
    for _ in range(30):
        x = f(x, c.problem.controller.answer(x))
        assert np.all(np.asarray(V(x)) <= level)


# --------------------------------------------------------- faults that the reviews of PR 378 found


def test_the_largest_form_without_a_gain_has_no_term_0():
    # f = 9 everywhere, V = x - 10: from 0 the bound max(V, -20) is -10, but V goes to -1
    s = SystemFromSamples(
        Box([0], [9.5]), [[0]], [[0]], data=TransitionData([[9.0]], [[]], [[9.0]])
    )
    V = MaxAffine([[1.0]], [-10.0])
    with pytest.raises(CertificateNotProven):
        check_certificate(s, V, Decrease(1.0, -20.0, form="max", level=-5.0))
    # with kappa = 0 the term 0 * V = 0 is there
    assert check_certificate(s, V, Decrease(0.0, -20.0, form="max")).slacks["decrease"] <= 1


def test_no_free_input_is_lost_by_rounding():
    from ddma.core import Zonotope

    t = 1e-13  # u2 is tiny, but it is multiplied by 1 / t
    flat = Zonotope([0.0, 0.0], [[1.0, 0.0], [0.0, t]])
    corners = Polytope.from_vertices([[1, t], [1, -t], [-1, t], [-1, -t]])
    for U in (flat, corners):
        s = SystemFromSamples(
            Box([-2], [2]), [[0, 0, 1 / t]], [[0, 0, 1 / t]],
            ask=lambda x, u: u[:, 1:] / t, input_space=U,
        )  # fmt: skip
        with pytest.raises(CertificateNotProven):
            check_certificate(s, MaxAffine([[1.0], [-1.0]]), barrier_decrease(0.5), max_boxes=5000)


def test_a_simulator_that_changes_its_argument():
    def ask(x, u):
        x *= 0.9
        x += 0.9
        return x

    s = SystemFromSamples(Box([-4], [4]), [[0.8]], [[1.0]], ask=ask)
    with pytest.raises(CertificateNotProven):
        find_barrier(s, Box([0], [1]), Box([3], [4]))
    with pytest.raises(CertificateNotProven):  # runs go to 9
        largest_level(s, SQUARE, 16.0)


def test_a_far_step_can_be_the_one_that_proves():
    x = np.r_[np.linspace(0.9, 1, 40), 0.5][:, None]
    y = 0.5 * x + np.r_[np.full(40, 0.3), -0.3][:, None]
    s = SystemFromSamples(Box([-1], [1]), [[0.5]], [[0.5]], disturbance=Box([-0.3], [0.3]),
                          data=TransitionData(x, np.zeros((41, 0)), y))  # fmt: skip
    # from the last step: |x+| <= 0.5 |x| + 0.05 + 0.6 at most, 0.8 in truth
    assert check_certificate(s, SQUARE, barrier_decrease(1.0)).rule == "samples"


def test_controllers_and_input_sets():
    s = SystemFromSamples(LINE, [[0.5, 1]], [[0.5, 1]], ask=lambda x, u: 0.5 * x + u,
                          input_space=Box([-np.inf], [np.inf]))  # fmt: skip
    kept = check_certificate(s, SQUARE, barrier_decrease(1.0), AffineFeedback([[-0.1]]))
    assert kept.slacks["decrease"] > 0
    with pytest.raises(ValueError, match="one answer per input"):
        two = PolynomialFeedback([Polynomial(1, {(1,): 0.1})] * 2)
        check_certificate(s, SQUARE, barrier_decrease(1.0), two)
    seen = []

    def ask(x, u):
        seen.append(u)
        return 0.5 * x + 0.1 * u

    s = SystemFromSamples(LINE, [[0.5, 0.1]], [[0.5, 0.1]], ask=ask, input_space=Box([-1], [1]))
    with pytest.raises(CertificateNotProven):  # u = x is not allowed for |x| > 1
        find_barrier(s, Box([0], [0.1]), Box([1.4], [1.5]), controller=AffineFeedback([[1.0]]))
    assert np.max(np.abs(np.vstack(seen))) <= 1


@pytest.mark.parametrize("K", [0.0, 1e-6, 1e-3])
def test_a_weak_controller_and_recorded_inputs(K):
    # the inputs of the data are far from the controller's, and steps near in x still count
    rng = np.random.default_rng(0)
    x, u = rng.uniform(-1, 1, (2000, 2)), rng.uniform(-1, 1, (2000, 1))
    J = [[0.5, 0.1, 0.1], [0.0, 0.5, 0.1]]
    s = SystemFromSamples(
        Box([-1, -1], [1, 1]), np.subtract(J, 0.05), np.add(J, 0.05), input_space=Box([-1], [1]),
        data=steps(lambda a, b: np.hstack([a, b]) @ np.array(J).T, x, u),
    )  # fmt: skip
    V = Quadratic(np.eye(2))
    c = check_certificate(s, V, barrier_decrease(0.9), AffineFeedback([[K, 0]]), max_boxes=5000)
    assert c.slacks["decrease"] >= 0


def test_the_search_among_far_steps_is_limited():
    rng = np.random.default_rng(0)
    x, w = rng.uniform(-1, 1, (10_000, 2)), rng.uniform(-0.1, 0.1, (10_000, 2))
    w[:1000] = 0
    s = SystemFromSamples(Box([-1, -1], [1, 1]), np.full((2, 2), -0.05), np.full((2, 2), 0.05),
                          disturbance=Box([-0.1] * 2, [0.1] * 2),
                          data=TransitionData(x, np.zeros((10_000, 0)), w))  # fmt: skip
    V = MaxAffine.distance([0.0, 0.0])
    try:
        c = check_certificate(s, V, Decrease(0.0, 0.21), max_boxes=20_000)
    except CertificateNotProven as err:
        assert "it is open near" in str(err)
    else:
        assert c.slacks["decrease"] >= 0


def test_a_controller_that_is_never_allowed():
    s = SystemFromSamples(LINE, [[0.5, 0.1]], [[0.5, 0.1]], input_space=Box([-1], [1]),
                          ask=lambda x, u: 0.5 * x + 0.1 * u)  # fmt: skip
    with pytest.raises(CertificateNotProven):
        find_barrier(s, Box([0], [0.1]), Box([1], [1.5]), controller=AffineFeedback([[0.0]], [5.0]))


def test_largest_level_ends_at_zero():
    s = SystemFromSamples(Box([-1], [1]), [[-4]], [[4]], ask=lambda x, u: 2 * x**2)
    V = PolynomialFunction.of(lambda x: x**2 - 1, 1)
    c = largest_level(s, V, 0.0, low=-1.0, max_boxes=300, max_samples=300)
    assert -0.8 < c.problem.decrease.level <= -0.75


# ------------------------------------------------------------------------------ the papers


def reproduction(name):
    """A script of reproductions/ as a module."""
    folder = Path(__file__).resolve().parents[1] / "reproductions"
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    return module


def test_levels_of_bobiti_and_lazar():
    r = reproduction("arxiv2016_bobiti")
    for name, points in (("two states", 261), ("three states", 41)):
        level = r.EXAMPLES[name][4]
        assert level < min(r.from_grid(name, points))
    assert r.prove("two states", 2.0).rule == "samples"
    # a level that is too high: runs from its set leave the box
    with pytest.raises(CertificateNotProven):
        r.prove("two states", 14.0, max_boxes=3000)


def test_printed_functions_of_aminzadeh():
    r = reproduction("arxiv2024_aminzadeh")
    for name, slope in (("supply and demand", 1.1854), ("logistic growth", 0.6)):
        c = r.conditions(name, 2001)
        assert c["L1"] == pytest.approx(slope, abs=1e-3) and c["L1"] > r.ONE_STATE[name][-1]
        assert c["next"] < 0 and c["unsafe"] < 0
        V = PolynomialFunction.of(
            lambda x, c=r.ONE_STATE[name][2]: x * x * c[0] + x * c[1] + c[2], 1
        )
        assert r.steps_of(check_certificate(r.system(name), V, Decrease(0.83))) < 50


def test_the_pendulum_of_basu_is_not_safe():
    r = reproduction("arxiv2026_basu")
    steps, first = r.first_exit(0.01, 9.8)
    assert steps == 10 and np.all(np.abs(first) <= np.pi / 15 + 1e-12)
    x = np.array([0.01, 0.0])  # the energy grows in every step
    for _ in range(200):
        y = r.step(x, 0.05, 2.0)
        assert r.energy(y, 2.0) > r.energy(x, 2.0)
        x = y


def test_in_the_comparison():
    pytest.importorskip("cvxpy")
    from ddma import comparison as cmp
    from ddma.benchmarks import get

    run = cmp.run_method("ddma.sampled_certificates.safety", get("thermal_two_zone"))
    assert run.status == "ok"
    assert run.metrics["safe_set_fraction"] > 0.75
    assert run.metrics["invariance_violation_rate"] == 0
