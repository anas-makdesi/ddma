"""Invariant sets of monotone systems from their corners (R-0309)."""

import itertools

import numpy as np
import pytest

import ddma
from ddma.core import (
    Box,
    CertificateNotProven,
    FiniteSet,
    LinearSystem,
    invariant_set,
)
from ddma.methods.monotone_invariants import (
    MonotoneStep,
    box_envelope_certificate,
    check_lower_set,
    corner_above,
    envelope_certificate,
    feasible_run,
    largest_invariant,
)

INF = np.inf


def below(*top):
    return Box([-INF] * len(top), top)


# -------------------------------------------------------------------------------------- the step


def test_the_box_of_successors_holds_all_and_touches_its_ends():
    """x+ = (0.9 x1 - 0.2 x2 + u - w, -0.3 x1 + 0.5 x2): the order is (+, -), input +, w -."""

    def f(x, u, d):
        return np.stack(
            [0.9 * x[:, 0] - 0.2 * x[:, 1] + u[:, 0] - d[:, 0], -0.3 * x[:, 0] + 0.5 * x[:, 1]], 1
        )

    m = MonotoneStep(f, 2, 1, [1, -1], [1], d_least=[1.0], d_largest=[-1.0])
    assert m.violation(Box([-3, -3], [3, 3]), Box([-1], [1])) is None
    lo, hi = m.successor_box([[-1, 0]], [[1, 2]], [[0]], [[0.5]])
    rng = np.random.default_rng(0)
    x, u = rng.uniform([-1, 0], [1, 2], (4000, 2)), rng.uniform(0, 0.5, (4000, 1))
    y = f(x, u, rng.uniform(-1, 1, (4000, 1)))
    assert np.all(y >= lo - 1e-12) and np.all(y <= hi + 1e-12)
    assert np.allclose(lo, [[0.9 * -1 - 0.4 - 1, -0.3]]) and np.allclose(hi, [[0.9 + 0.5 + 1, 1.3]])


def test_a_wrong_order_is_found():
    m = MonotoneStep(lambda x, u, d: x @ np.array([[0.9, 0.2], [-0.2, 0.9]]), 2, 0)
    v = m.violation(Box([-1, -1], [1, 1]))
    assert v is not None and np.all(v["lower"][0] <= v["upper"][0])
    assert np.any(v["next"][0] > v["next"][1])
    # a wrong statement about the largest disturbance is found too
    m = MonotoneStep(lambda x, u, d: x + d, 1, 0, d_least=[1.0], d_largest=[0.0])
    assert m.violation(Box([-1], [1])) is not None


def test_from_a_system_record():
    s = LinearSystem([[0.5, 0.1], [0.0, 0.5]], [[1.0], [0.0]], E=np.eye(2),
                     state_space=below(9, 9), input_space=Box([-1], [1]),
                     disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    m = MonotoneStep.of(s, input_signs=[1])
    assert np.allclose(m.highest([2.0, 2.0], [0.0]), [[1.2 + 1, 2.0]])
    m = MonotoneStep.of(s, disturbance_signs=[1, -1])
    assert np.allclose(m.d_largest, [1, -1])


def test_an_input_without_order_is_asked_for_one_at_a_time():
    m = MonotoneStep(lambda x, u, d: x + u, 1, 1)
    with pytest.raises(ValueError, match="no order"):
        m.successor_box([[0]], [[1]], [[0]], [[1]])
    with pytest.raises(ValueError, match="input_signs"):
        feasible_run(m, [0.0], below(1), Box([-1], [1]))


@pytest.mark.parametrize(
    "kw",
    [
        {"state_signs": [1, 0]},
        {"input_signs": [1, 1]},
        {"d_least": [0.0]},
        {"d_least": [0.0], "d_largest": [0.0, 1.0]},
    ],
)
def test_wrong_descriptions_are_refused(kw):
    with pytest.raises(ValueError):
        MonotoneStep(lambda x, u, d: x, 2, 1, **kw)


# ----------------------------------------------------------------------------------------- runs


def test_a_run_that_comes_back_gives_a_set():
    """x+ = 0.5 x + 1 from 4: 4, 3, and 3 is below 4."""
    m = MonotoneStep(lambda x, u, d: 0.5 * x + 1, 1, 0)
    r = feasible_run(m, [4.0], below(5))
    assert r.verdict == "kept" and r.states.tolist() == [[4.0]]
    check_lower_set(m.system(below(5)), r.states)
    # from 1 the run climbs to 2 for ever: 1, 1.5, 1.75, ... and never comes back below itself
    assert feasible_run(m, [1.0], below(5), steps=30).verdict == "open"
    r = feasible_run(m, [1.0], below(5), steps=30, push=0.1)
    assert r.verdict == "kept" and r.states.max() < 2.2
    check_lower_set(m.system(below(5)), r.states)


def test_a_lost_state_is_lost():
    """x+ = 2 x with x <= 8: 1, 2, 4, 8, 16. From 0 it stays."""
    m = MonotoneStep(lambda x, u, d: 2 * x, 1, 0)
    r = feasible_run(m, [1.0], below(8))
    assert r.verdict == "lost" and r.states.min() == 1.0
    assert feasible_run(m, [0.0], below(8)).verdict == "kept"
    assert feasible_run(m, [9.0], below(8)).verdict == "lost"
    # a pushed run that leaves is no proof
    assert feasible_run(m, [0.0], below(8), push=0.5).verdict in ("kept", "open")


def test_a_run_that_needs_two_inputs_in_turn():
    """Each mode grows one coordinate and shrinks the other; only switching keeps both small."""

    def f(x, u, d):
        return np.where(u == 1, x * [1.5, 0.5], x * [0.5, 1.5])

    m, U = MonotoneStep(f, 2, 1), FiniteSet([[1.0], [2.0]])
    r = feasible_run(m, [2.0, 2.0], below(4, 4), U)
    assert r.verdict == "kept" and len(set(r.inputs.ravel())) == 2
    check_lower_set(m.system(below(4, 4), U), r.states)
    for u in ([[1.0]], [[2.0]]):
        assert feasible_run(m, [2.0, 2.0], below(4, 4), FiniteSet(u)).verdict == "lost"


def test_a_next_state_that_is_no_number_is_an_error():
    m = MonotoneStep(lambda x, u, d: x * np.nan, 1, 0)
    with pytest.raises(ValueError, match="not a finite"):
        feasible_run(m, [1.0], below(2))


def test_one_corner_in_a_thousand_dimensions():
    """x+ = A x + 0.1, rows of A sum to at most 0.9: a corner near 1 in each coordinate."""
    n = 1000
    rng = np.random.default_rng(0)
    M = rng.random((n, n))
    M *= 0.9 / M.sum(axis=1, keepdims=True)
    m = MonotoneStep(lambda x, u, d: x @ M.T + 0.1, n, 0)
    safe = below(*[2.0] * n)
    a = corner_above(m, np.zeros(n), safe, room=0.05)
    assert a is not None and np.all(m.highest(a, np.zeros(0)) <= a)
    c = check_lower_set(m.system(safe), a)
    assert c.contains(np.full((1, n), 0.5), 0.0)[0]
    assert m.n_evaluations < 60
    assert corner_above(m, np.zeros(n), below(*[0.9] * n)) is None


# ----------------------------------------------------------------------------------- largest set


def brute(f, modes, d_top, grid, top):
    """Largest set of lattice points kept by a system that maps the lattice into itself."""
    pts = {tuple(p) for p in grid}
    while True:
        good = set()
        for p in pts:
            for u in modes:
                y = f(np.array([p], float), np.array([[u]], float), d_top[None])[0]
                low = np.maximum(y, grid.min(axis=0))  # everything below the grid counts as in
                if np.all(y <= top) and tuple(low) in pts:
                    good.add(p)
                    break
        if good == pts:
            return pts
        pts = good


def test_the_largest_set_against_brute_force():
    rng = np.random.default_rng(5)
    grid = np.array(list(itertools.product(np.arange(-3.0, 4.0), repeat=2)))
    sizes = set()
    for _ in range(25):
        M = rng.integers(0, 2, (2, 2, 2)) * 1.0
        shift = rng.integers(-3, 2, (2, 2)) * 1.0

        def f(x, u, d, M=M, shift=shift):
            k = u[:, 0].astype(int)
            y = np.einsum("kij,kj->ki", M[k], np.maximum(x, -3.0)) + shift[k] + d
            return np.maximum(y, -3.0)

        d_top = np.array([1.0, 0.0])
        m = MonotoneStep(f, 2, 1, d_least=[0, 0], d_largest=d_top)
        U = FiniteSet([[0.0], [1.0]])
        F = largest_invariant(m, below(3, 3), Box([-3, -3], [3, 3]), U, precision=0.3)
        truth = brute(f, (0, 1), d_top, grid, 3.0)
        a = F.answer_at(grid)
        inside = np.array([tuple(p) in truth for p in grid])
        assert np.all(inside[a == 1]) and not np.any(inside[a == -1])
        assert np.mean(a == 0) < 0.35
        if F.certificate is not None and np.all(np.isfinite(F.precision)):
            for p in grid[inside]:  # the guarantee: every such state moved down is kept
                q = np.maximum(p - F.precision, -3.0)
                assert F.contains(q)[0]
        sizes.add(len(truth))
    assert len(sizes) > 3


def test_the_largest_set_of_a_vehicle_that_must_stop():
    """Distance h, speed v, brakes with 5 m/s^2; leader stands: h >= v^2 / 10 is known."""

    def f(x, u, d, T=0.5):
        z, v = x.T
        t = np.minimum(T, v / 5)
        return np.stack([z + v * t - 2.5 * t**2, v - 5 * t], 1)

    m = MonotoneStep(f, 2, 0)
    # monotone in v: a faster start stays faster and drives further
    assert m.violation(Box([-40, 0], [0, 15])) is None
    F = largest_invariant(m, below(0, 15), Box([-30, 0], [0, 15]), precision=[0.5, 0.25])
    v = np.linspace(0, 15, 61)
    stop = v**2 / 10
    assert not np.any(F.contains(np.stack([-stop + 1e-6, v], 1)))
    assert np.all(F.contains(np.stack([-stop - 1.4, v], 1)))  # 0.5 + 0.25 * slope 3
    assert np.all(F.precision <= [0.5, 0.25]) and F.n_steps > 0
    assert F.guarantee.claim.specification == "safety"
    assert F.safe_input([-30, 1]).shape == (0,) and F.safe_input([0, 9]) is None


def test_the_largest_set_offers_safe_inputs():
    m = MonotoneStep(lambda x, u, d: x + u + d, 1, 1, input_signs=[1], d_least=[-1.0],
                     d_largest=[1.0])  # fmt: skip
    F = largest_invariant(m, below(3), Box([0], [9]), Box([-1], [1]), precision=0.01)
    assert F.contains([3.0])[0] and not F.contains([3.1])[0]
    assert F.safe_input([2.0])[0] == -1 and F.safe_input([2.0], [0.7])[0] == -1


def test_nothing_can_be_kept():
    m = MonotoneStep(lambda x, u, d: x + 1, 1, 0)
    F = largest_invariant(m, below(3), Box([0], [3]), precision=0.1)
    assert F.certificate is None and F.guarantee is None and not F.contains([0.0])[0]
    assert F.answer_at([[0.0], [3.0]]).tolist() == [-1, -1]


def test_regions_that_do_not_fit_are_refused():
    m = MonotoneStep(lambda x, u, d: x, 1, 0)
    for safe, region, eps in (
        (Box([0], [1]), Box([0], [1]), 0.1),
        (below(1), Box([-INF], [1]), 0.1),
        (below(1), Box([2], [3]), 0.1),
        (below(1), Box([0], [1]), 0.0),
    ):
        with pytest.raises(ValueError):
            largest_invariant(m, safe, region, precision=eps)


def test_two_largest_disturbances_need_a_condition():
    """Why Algorithm 2 needs one largest disturbance. The state (a, b, y) with a+ = d1, b+ = d2,
    y+ = 2 a under u = 1 and 2 b under u = 2, (d1, d2) either (1, 0) or (0, 1), safe up to 1.

    Every fixed sequence of inputs is beaten by some disturbance at step 2, but the controller that
    sees a and b keeps y at 0 for ever."""
    D = [(1.0, 0.0), (0.0, 1.0)]

    def step(x, u, d):
        return (d[0], d[1], 2 * x[0] if u == 1 else 2 * x[1])

    for u1, u2 in itertools.product((1, 2), repeat=2):
        ends = []
        for d1, d2 in itertools.product(D, repeat=2):
            x1 = step((0.0, 0.0, 0.0), u1, d1)
            ends.append(max(max(x1), max(step(x1, u2, d2))))
        assert max(ends) == 2.0  # above 1: unsafe
    reach, new = {(0.0, 0.0, 0.0)}, {(0.0, 0.0, 0.0)}
    while new:
        new = {step(x, 2 if x[0] == 1 else 1, d) for x in new for d in D} - reach
        reach |= new
    assert max(max(x) for x in reach) == 1.0 and len(reach) == 3
    # the disturbance is no box with a largest element of its own, and ddma asks for one
    with pytest.raises(ValueError):
        MonotoneStep(lambda x, u, d: x, 3, 1, d_least=[0, 0])


# ------------------------------------------------------------------------------------- envelopes


def linear_data(rng, n=400, flip=None):
    s = np.ones(2) if flip is None else np.asarray(flip, float)
    M = np.outer(s, s) * np.array([[0.6, 0.1], [0.2, 0.5]])
    X, U = rng.uniform(-2, 2, (n, 2)), rng.uniform(-1, 1, (n, 1))
    Xn = X @ M.T + U * (0.3 * s) + rng.uniform(-0.02, 0.02, (n, 2))
    return M, X, U, Xn


@pytest.mark.parametrize("flip", [None, [1, -1], [-1, -1]])
def test_the_envelope_passes_the_independent_check(flip):
    _, X, U, Xn = linear_data(np.random.default_rng(1), flip=flip)
    f = np.ones(2) if flip is None else np.array(flip)
    ends = dict(x_lo=np.where(f > 0, -np.inf, -2.0), x_hi=np.where(f > 0, 2.0, np.inf))
    kw = dict(U=U, w_lo=-0.02, w_hi=0.02, **ends)
    env = ddma.monotone_envelope(X, Xn, state_signs=flip, input_signs=[1], u_lo=-1, u_hi=1, **kw)
    assert env.n_corners > 0
    c = envelope_certificate(env, X, Xn, **kw)
    assert c.rule == "pieces" and c.slacks["decrease"] >= -1e-9
    x = np.random.default_rng(2).uniform(-2, 2, (3000, 2))
    assert np.array_equal(c.contains(x, 0.0), env.contains(x))
    assert invariant_set(env).contains(env.corners[0])
    # a larger set is refused: the check is not a formality
    big = ddma.monotone_envelope(X, Xn, state_signs=flip, input_signs=[1], u_lo=-1, u_hi=1,
                                 U=U, w_lo=0, w_hi=0, **ends)  # fmt: skip
    worse = dict(kw, w_lo=-0.5, w_hi=0.5)
    with pytest.raises(CertificateNotProven):
        envelope_certificate(big, X, Xn, **worse)


def test_the_box_envelope_as_a_certificate():
    rng = np.random.default_rng(3)
    X, U = rng.uniform(-2, 2, (150, 2)), rng.uniform(-1, 1, (150, 1))
    Xn = X @ np.array([[0.5, -0.1], [0.1, 0.5]]).T + 0.2 * U
    a, b = np.array([[0.5, -0.1], [0.1, 0.5]]) - 0.05, np.array([[0.5, -0.1], [0.1, 0.5]]) + 0.05
    env = ddma.embedding_envelope(X, Xn, U, a, b, B_lo=[[0.15]] * 2, B_hi=[[0.25]] * 2)
    assert env.n_boxes > 0
    c = box_envelope_certificate(env, X, Xn, U, a, b, [[0.15]] * 2, [[0.25]] * 2)
    x = rng.uniform(-2, 2, (3000, 2))
    assert np.array_equal(c.contains(x, 0.0), env.contains(x))
    assert invariant_set(env).contains(0.5 * (env.lo[0] + env.hi[0]))
    with pytest.raises(CertificateNotProven):
        box_envelope_certificate(env, X, Xn + 0.5, U, a, b, [[0.15]] * 2, [[0.25]] * 2)


# ----------------------------------------------------------------------------- the paper's numbers


def test_the_drawn_runs_of_the_paper_are_the_exact_solution():
    """Saoud and Arcak, Sec. 8.2: the runs of Figs. 5 and 6 and the known largest set."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
    try:
        import arxiv2023_saoud as paper
    finally:
        sys.path.pop(0)
    car, fig = paper.vehicle(), paper.figures()
    edge = fig.pop("boundary")
    assert np.abs(edge[:, 0] - paper.way_to_stop(edge[:, 1])).max() < 1e-3
    for run in fig.values():
        x = run * [-1, 1]
        assert np.abs(car.highest(x[:-1], np.zeros(0)) - x[1:]).max() < 1e-3
    F = largest_invariant(car, paper.SAFE, paper.REGION, precision=1.5)
    assert paper.missing(F.corners) <= 1.5 and np.all(F.precision <= 1.5)
    v = np.linspace(0, 15, 400)
    assert not np.any(F.contains(np.stack([-paper.way_to_stop(v) + 1e-6, v], 1)))


def test_the_recipe_answers_no_only_for_the_whole_input_set():
    import ddma.comparison as cmp

    r = cmp.run_method("ddma.monotone_invariants.largest", "vehicle_ct_saoud",
                       cmp.Budget(n_data=400, cells=20, n_test=2000))  # fmt: skip
    assert r.status == "ok", r.message
    assert r.metrics["invariance_violation_rate"] == 0 and r.metrics["answer_no_fraction"] > 0
    assert r.metrics["safe_set_fraction"] > 0.9 and r.record.full


# ------------------------------------------------------------- findings of the two first reviews


def test_the_order_is_tested_at_the_least_disturbance_too():
    m = MonotoneStep(lambda x, u, d: 3 + x * d, 1, 0, d_least=[-1.0], d_largest=[0.0])
    assert m.violation(Box([1.5], [4])) is not None


def test_a_wrong_order_of_listed_inputs_is_found():
    m = MonotoneStep(lambda x, u, d: 0.5 * x - u, 1, 1, input_signs=[1])
    assert m.violation(Box([0], [1]), FiniteSet([[0.0], [1.0]])) is not None


def test_noisy_readings_are_refused():
    s = LinearSystem([[0.5]], [[1.0]], state_space=below(9), input_space=Box([-1], [1]))
    object.__setattr__(s, "measurement_noise", Box([-1], [1]))
    with pytest.raises(ValueError, match="measurement_noise"):
        MonotoneStep.of(s)


def test_a_forgotten_input_set_is_an_error():
    m = MonotoneStep(lambda x, u, d: 2 * x + 1 + u, 1, 1, input_signs=[1])
    for call in (
        lambda: feasible_run(m, [0.5], below(5)),
        lambda: corner_above(m, [0.5], below(5)),
        lambda: largest_invariant(m, below(5), Box([0], [5])),
    ):
        with pytest.raises(ValueError, match="input set"):
            call()
    F = largest_invariant(m, below(5), Box([0], [5]), Box([-10], [0]))
    assert F.answer_at([[0.5]])[0] == 1


def test_a_safe_set_with_a_lower_end_is_refused_by_the_searches():
    m = MonotoneStep(lambda x, u, d: x - 1, 1, 0)
    for search in (feasible_run, corner_above):
        with pytest.raises(ValueError, match="lower closed"):
            search(m, [0.5], Box([0], [1]))


def test_a_state_outside_the_safe_set_is_answered_no():
    m = MonotoneStep(lambda x, u, d: 0.5 * x, 1, 0)
    F = largest_invariant(m, below(5), Box([0], [10]))
    assert F.answer_at([[7.0], [4.0]]).tolist() == [-1, 1]


def test_a_miss_in_the_last_digit_does_not_make_a_state_lost():
    """0.1 + 0.2 is 0.30000000000000004 in rounded numbers."""
    m = MonotoneStep(lambda x, u, d: 0 * x + 0.1 + 0.2, 1, 0)
    F = largest_invariant(m, below(0.3), Box([-1], [0.3]))
    assert not len(F.lost) and F.answer_at([[0.0]])[0] == 0 and np.all(np.isinf(F.precision))


def test_rounding_never_discards_a_finished_search():
    """The final check computes the steps exactly as the search did, one row at a time."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        M = rng.uniform(0, 0.3, (3, 3))
        fix = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0])
        shift = fix - M @ fix
        m = MonotoneStep(lambda x, u, d, M=M, shift=shift: x @ M.T + shift, 3, 0)
        F = largest_invariant(m, below(*fix), Box(fix - 1, fix), precision=0.5)
        assert F.certificate is None or F.certificate.slacks["decrease"] >= 0


def test_an_envelope_with_fewer_inputs_than_the_data():
    X = np.array([[1.0], [2.0], [3.0]])
    Xn, U = 0.2 * X, np.array([[1.0], [2.0], [3.0]])
    env = ddma.monotone_envelope(X, Xn, U=U, w_lo=0, w_hi=0, x_hi=5, u_lo=[0], u_hi=[1.5])
    c = envelope_certificate(env, X, Xn, U, x_hi=5)
    assert c.problem.controller.u_hi.max() <= 1.5
    env = ddma.monotone_envelope(X, Xn, U=U, w_lo=0, w_hi=0, x_hi=5, u_lo=[3.5], u_hi=[5])
    if env.n_corners:
        with pytest.raises(CertificateNotProven, match="allows an input"):
            envelope_certificate(env, X, Xn, U, x_hi=5)


def test_a_box_that_ends_at_minus_zero():
    X, Xn = np.array([[-1.0], [-0.0]]), np.array([[-0.6], [-0.4]])
    env = ddma.embedding_envelope(X, Xn, None, [[0.0]], [[0.3]])
    assert env.n_boxes == 1
    box_envelope_certificate(env, X, Xn, None, [[0.0]], [[0.3]])


def test_envelopes_are_sets_without_a_further_import():
    import subprocess
    import sys

    code = (
        "import numpy as np, ddma; from ddma.core import invariant_set\n"
        "X = np.array([[1.0], [2.0]])\n"
        "e = ddma.monotone_envelope(X, 0.5 * X, w_lo=0, w_hi=0, x_hi=5)\n"
        "assert invariant_set(e).contains([1.0])"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
