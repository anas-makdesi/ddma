"""Control from one short recording (``ddma.methods.data_interface``)."""

import numpy as np
import pytest

from ddma import benchmarks
from ddma.catalogue._reach import lattice_reach
from ddma.core import Box, FiniteSet
from ddma.methods.data_interface import (
    MatchingError,
    build_interface_model,
    design_interface,
    given_interface,
    interface_safety_controller,
    record,
    source_conditions,
    source_precision,
)
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.numerics.certificates import sdp_available

needs_sdp = pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")

# printed in the source, Sec. 4
P = np.array([[5.5818, 1.6117], [1.6117, 6.1267]])
THETA = np.array([[0.1837, -0.0157], [-0.0487, 0.0135]])
K = np.array([[-1.2495, -4.9773]])
BASIS = MonomialBasis(np.array([[1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]), 2)
U = Box([-2.5], [2.5])
X = Box([-0.5, -0.5], [0.5, 0.5])
INPUTS = np.linspace(-2.5, 2.5, 21)[:, None]
SYSTEM = benchmarks.get("polynomial_samari").system


def step(x, u):
    return SYSTEM.step(np.atleast_2d(x), np.atleast_2d(u))


def trajectory(T=9, x0=(0.1, -0.2), seed=0, f=step, inputs=None):
    u = np.random.default_rng(seed).uniform(-2.5, 2.5, (T, 1)) if inputs is None else inputs
    x = [np.array(x0, float)]
    for t in range(T):
        x.append(f(x[-1], u[t])[0])
    return np.array(x[:-1]), u, np.array(x[1:])


@pytest.fixture(scope="module")
def printed():
    return given_interface(record(*trajectory(), BASIS), K, P)


@pytest.fixture(scope="module")
def model(printed):
    return build_interface_model(printed.recording, printed, INPUTS, X, U, eta=0.004)


# ------------------------------------------------------------------------------- recording


def test_the_recording_gives_every_successor():
    rec = record(*trajectory(), BASIS)
    assert rec.complete and rec.spare == 3 and rec.residual < 1e-12
    truth = [[1, 0.2, 0, 0, 0, 0], [0, 1, 0.2, 0, 0, 0.2]]
    np.testing.assert_allclose(rec.coefficients, truth, atol=1e-9)
    x = np.random.default_rng(1).uniform(-1, 1, (50, 2))
    np.testing.assert_allclose(rec.step(x, [0.7]), step(x, np.full((50, 1), 0.7)), atol=1e-9)


def test_center_scale_and_a_constant_term():
    def f(x, u):
        return step(x, u) + [0.03, -0.02]

    full = MonomialBasis.up_to_degree(2, 0, 2)
    rec = record(*trajectory(f=f), full, center=[0.2, -0.1], scale=[0.5, 2.0])
    x = np.random.default_rng(1).uniform(-1, 1, (20, 2))
    np.testing.assert_allclose(rec.step(x, [0.3]), f(x, np.full((20, 1), 0.3)), atol=1e-9)
    d = given_interface(rec, K, P)
    # closed loop = F x + const, whatever the centre
    k = d.feedback(x)
    rest = f(x, k) - x @ d.F.T
    np.testing.assert_allclose(rest, np.broadcast_to(rest[0], rest.shape), atol=1e-9)


def test_a_center_needs_a_shift_closed_list():
    with pytest.raises(ValueError, match="closed under shifts"):
        record(*trajectory(), BASIS, center=[0.1, 0.0])


def test_noise_and_missing_terms_are_refused():
    x, u, y = trajectory()
    with pytest.raises(ValueError, match="no A, B explain"):
        record(x, u, y + 1e-4 * np.random.default_rng(0).normal(size=y.shape), BASIS)
    with pytest.raises(ValueError, match="no A, B explain"):  # x1^2 is not in the list
        record(x, u, y, MonomialBasis(np.array([[1, 0], [0, 1], [0, 2]]), 2))


def test_too_few_transitions_are_refused():
    with pytest.raises(ValueError):
        record(*trajectory(T=4), BASIS)


def test_as_abstraction_carries_the_relation(model):
    a = model.as_abstraction(SYSTEM)
    assert a.relation.kind == "alternating_simulation" and a.relation.left == "abstract"
    np.testing.assert_allclose(a.relation.precision.epsilon, model.eps)
    assert a.guarantees[0].status == "new_unproven"
    unknown = model.as_abstraction()  # the method does not see the system
    assert unknown.concrete.input_space == U and unknown.concrete.state_space == X


def test_five_transitions_leave_nothing_to_design():
    # full row rank of the monomials alone (the source's Remark 5) with T = M: G is unique
    rec = record(*trajectory(T=5), BASIS)
    assert not rec.complete
    with pytest.raises(ValueError, match="depends? on the states|does not contain"):
        given_interface(rec, K, P)


def test_an_incomplete_recording_needs_step():
    # two inputs, always equal: a feedback can be designed, the successors are not determined
    def f(x, u):
        u = np.atleast_2d(u)
        return step(x, u[:, :1] + 0.5 * u[:, 1:])

    v = np.random.default_rng(0).uniform(-1, 1, (9, 1))
    rec = record(*trajectory(f=f, inputs=np.hstack([v, v])), BASIS)
    assert not rec.complete
    d = given_interface(rec, np.vstack([K, K]) / 1.5, P)
    np.testing.assert_allclose(d.F, [[1, 0.2], [0.2 * K[0, 0], 1 + 0.2 * K[0, 1]]], atol=1e-9)
    grid = np.array([[0.0, 0.0], [1.0, -1.0]])
    box = Box([-2.5, -2.5], [2.5, 2.5])
    with pytest.raises(ValueError, match="does not determine the successor"):
        build_interface_model(rec, d, grid, X, box, eta=0.01)
    m = build_interface_model(rec, d, grid, X, box, eta=0.01, step=f)
    facts = {a.name: a.certified for a in m.guarantee.assumptions}
    assert not m.from_recording and not facts["model_successors"]


# --------------------------------------------------------------------- conditions of the source


def test_printed_design_meets_the_conditions(printed):
    np.testing.assert_allclose(printed.K_nl, [[-1, 0, 0]], atol=1e-9)
    np.testing.assert_allclose(printed.F @ np.linalg.inv(P), THETA, atol=6e-5)
    second = record(*trajectory(x0=(-0.3, 0.1), seed=5), BASIS)
    for other in (second, None):  # R-0154 item 2: the first recording serves for both
        c = source_conditions(printed, 0.99, 0.01, other)
        assert max(*c["first"].values(), *c["second"].values()) < 1e-9
        assert c["min_eigenvalue"] > 0


def test_printed_numbers():
    s = source_precision(P, 1e-3, 0.99, 0.01, 0.99)
    assert s["alpha"] == pytest.approx(4.2197, abs=1e-4)
    # the printed psi = 0.0014 is not the value of its formula; psi_bar, epsilon follow from it
    assert s["psi"] == pytest.approx(7.564e-4, rel=1e-3)
    assert np.sqrt(0.0014 / (0.01 * 0.99) / s["alpha"]) == pytest.approx(0.1831, abs=1e-4)


def test_ddma_precision_is_the_best_mu(printed):
    c = printed.certificate
    ours = c.alpha_hi * 1e-3 / c.alpha_lo / (1 - c.rate)
    best = np.inf
    for mu in np.linspace(1e-3, 0.07, 400):
        gamma = (1 + mu) * c.rate**2  # smallest gamma allowed by (14c)
        if gamma < 1:
            best = min(best, source_precision(P, 1e-3, gamma, mu, 1.0)["epsilon"])
    assert ours <= best * (1 + 1e-9) and ours == pytest.approx(best, rel=1e-3)
    assert ours == pytest.approx(0.0381, abs=1e-4)


# ------------------------------------------------------------------------- R-0154: corrections


def test_theorem_2_fails_without_an_input_condition(printed):
    # item 1: x = (0, -0.5), model state 0, model input 2.5 (the source's own example)
    e = np.array([0.0, -0.5])
    allowed = 0.99 * e @ P @ e + 0.0014
    succ = step([0, 0], [2.5])[0]
    d = np.array([step(e, [u])[0] - succ for u in np.linspace(-2.5, 2.5, 1001)])
    S = np.einsum("ki,ij,kj->k", d, P, d)
    rounding = np.sqrt(np.linalg.eigvalsh(P)[-1]) * 1e-3
    assert (np.sqrt(S.min()) - rounding) ** 2 > allowed + 0.2
    # the interface's own answer lies outside U
    wanted = 2.5 + (printed.feedback([e]) - printed.feedback([[0, 0]]))[0, 0]
    assert wanted == pytest.approx(4.98865, abs=1e-6)
    # from a pair in the relation S <= psi_bar of Theorem 1, the relation is left
    e = np.array([0.0, -0.1519])
    assert e @ P @ e <= 0.1414
    d = np.array([step(e, [u])[0] - succ for u in np.linspace(-2.5, 2.5, 1001)])
    S = np.einsum("ki,ij,kj->k", d, P, d)
    assert (np.sqrt(S.min()) - rounding) ** 2 > 0.158


def test_remark_8_misses_the_cross_term():
    # item 5: x+ = x + u, k(x) = -x, P = 1; model states 2Z, model inputs -3.01 and 3.01
    beta, mu = 3.01, 100.0
    nxt = [min(np.arange(-4, 5, 2.0), key=lambda q: abs(q - v)) for v in (-beta, beta)]
    S = min(q**2 for q in nxt)  # the real successor of x = 0 with u = 0 is 0
    for delta in (1, 2):  # distance to the lattice, diameter of a cell
        assert S > (1 + 1 / mu) * (beta**2 + delta**2)
    assert S <= (1 + 1 / mu) * (beta + 1) ** 2


def cubic(x, u):  # x2^3 where the input does not act
    x, u = np.atleast_2d(x), np.atleast_2d(u)
    return np.stack([0.5 * x[:, 0] + 5 * x[:, 1] ** 3, 0.5 * x[:, 1] + u[:, 0]], 1)


@needs_sdp
def test_a_term_hidden_by_a_small_recording_is_refused_on_the_domain():
    # item 7 (found by the review): in states of size 1e-4 the uncancelled 5 x2^3 is below the
    # tolerance, on [-1, 1]^2 it is not
    rng = np.random.default_rng(1)
    x, u = rng.uniform(-1e-4, 1e-4, (12, 2)), rng.uniform(-1, 1, (12, 1))
    basis = MonomialBasis(np.array([[1, 0], [0, 1], [2, 0], [0, 3]]), 2)
    for scale in (None, [1e-4, 1e-4]):
        try:
            rec = record(x, u, cubic(x, u), basis, scale=scale)
            d = design_interface(rec)
        except MatchingError:
            continue
        with pytest.raises(ValueError, match="too small for this domain"):
            build_interface_model(
                rec, d, np.array([[-1.0], [1.0]]), Box([-1, -1], [1, 1]), None, eta=0.01
            )


@pytest.mark.parametrize("size", [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
def test_step_error_bounds_the_error_of_the_identified_step(size):
    rng = np.random.default_rng(2)
    full = MonomialBasis.up_to_degree(2, 0, 3)
    x, u = rng.uniform(-size, size, (20, 2)), rng.uniform(-2.5, 2.5, (20, 1))
    d = given_interface(record(x, u, step(x, u), full), K, P)
    q = rng.uniform(-0.5, 0.5, (2000, 2))
    y = q + rng.uniform(-0.05, 0.05, q.shape)
    v = rng.uniform(-2.5, 2.5, (2000, 1))
    real = step(y, v + d.feedback(y) - d.feedback(q))
    extra = np.abs(real - np.array([d.recording.step(q[i : i + 1], v[i])[0] for i in range(2000)])
                   - (y - q) @ d.F.T).max(axis=0)  # fmt: skip
    assert np.all(extra <= d.step_error(X, INPUTS, 0.08))
    if size >= 1e-1:
        build_interface_model(d.recording, d, INPUTS, X, U, eta=0.02)
    if size <= 1e-4:
        with pytest.raises(ValueError, match="too small for this domain"):
            build_interface_model(d.recording, d, INPUTS, X, U, eta=0.02)


@needs_sdp
def test_unmatched_nonlinearity_is_refused():
    # item 3: x1+ has the term x2^2, which the input (in x2+ only) cannot cancel
    def f(x, u):
        x = np.atleast_2d(x)
        return step(x, u) + np.stack([0.1 * x[:, 1] ** 2, 0 * x[:, 0]], 1)

    rec = record(*trajectory(f=f), BASIS)
    with pytest.raises(MatchingError, match=r"x2\^2"):
        design_interface(rec)
    with pytest.raises(MatchingError):
        given_interface(rec, K, P)


@needs_sdp
def test_an_unstabilisable_linear_part_is_refused():
    def f(x, u):
        x, u = np.atleast_2d(x), np.atleast_2d(u)
        return np.stack([1.1 * x[:, 0], 0.5 * x[:, 1] + u[:, 0]], 1)

    rec = record(*trajectory(f=f), MonomialBasis.up_to_degree(2, 0, 1))
    with pytest.raises(ValueError, match="contraction"):
        design_interface(rec, rates=(0.5, 0.98))


# ------------------------------------------------------------------------------ the interface


def test_correction_bound_holds_and_is_not_loose(printed):
    rng = np.random.default_rng(3)
    q = rng.uniform(-1, 1, (40, 2))
    level = 0.3
    bound = printed.correction_bound(q, level)[:, 0]
    d = rng.normal(size=(4000, 2))
    d *= level / np.sqrt(np.einsum("ki,ij,kj->k", d, P, d))[:, None]
    for i in range(len(q)):
        got = np.abs(printed.feedback(q[i] + d) - printed.feedback(q[i : i + 1])).max()
        assert got <= bound[i] <= 1.25 * got


def test_related_pairs_stay_related(model):
    # the falsifier of the core does not play approximate relations: sampled here
    rng = np.random.default_rng(0)
    iface, level = model.relation().interface, model.certificate.alpha_lo * model.eps
    q, a = np.nonzero(model.successor >= 0)
    worst = 0.0
    for j in rng.choice(len(q), 2000, replace=False):
        d = rng.normal(size=2)
        x = model.points[q[j]] + d * level / np.sqrt(d @ P @ d)
        u = iface.concrete_inputs(x, q[j], a[j]).points
        e = step(x, u)[0] - model.points[model.successor[q[j], a[j]]]
        worst = max(worst, np.sqrt(e @ P @ e))
        assert np.linalg.norm(x - model.points[q[j]]) <= model.eps * (1 + 1e-12)
    assert 0.98 * level < worst <= level


def test_without_the_input_check_the_interface_leaves_U(printed, model):
    free = build_interface_model(printed.recording, printed, INPUTS, X, None, eta=0.004)
    assert model.n_blocked > 0 and free.n_blocked == 0
    iface = model.relation().interface
    rng = np.random.default_rng(1)
    worst = {"checked": 0.0, "free": 0.0}
    level = model.certificate.alpha_lo * model.eps
    for name, m in (("checked", model), ("free", free)):
        q, a = np.nonzero(m.successor >= 0)
        for j in rng.choice(len(q), 3000, replace=False):
            d = rng.normal(size=2)
            d *= level / np.sqrt(d @ P @ d)
            u = iface.concrete_inputs(m.points[q[j]] + d, q[j], a[j])
            assert isinstance(u, FiniteSet)
            worst[name] = max(worst[name], abs(u.points[0, 0]))
    assert worst["checked"] <= 2.5 < worst["free"]


def test_safety_controller(model):
    c = interface_safety_controller(model, X)
    x = np.random.default_rng(2).uniform(-0.5, 0.5, (2000, 2))
    has = c.contains(x)
    assert has.mean() > 0.8
    x = x[has]
    for _ in range(40):
        u, ok = c.safe_inputs(x)
        assert ok.all() and np.abs(u).max() <= 2.5
        np.testing.assert_array_equal(u, c.safe_input(x))
        x = step(x, u)
        assert np.abs(x).max() <= 0.5
    assert np.isnan(c.safe_input([[3.0, 3.0]])).all()


def test_reach_avoid(printed):
    b = benchmarks.get("polynomial_samari_reach")
    m = build_interface_model(printed.recording, printed, INPUTS, b.sets["X"], U, eta=0.003)
    ctrl, tracking = lattice_reach(m, b)
    S = b.spec.sets
    assert ctrl.domain.any()
    for x0 in ([-0.82, -0.63], [-0.6, -0.5], [0.8, 0.0]):
        assert tracking.start(np.array(x0)) is not None
        xs, us, _ = tracking.closed_loop(
            np.array(x0), lambda x, u, rng: step(x, u)[0], int(ctrl.value[ctrl.domain].max())
        )
        xs = np.array(xs)
        hit = np.all((xs >= S["target"].lo) & (xs <= S["target"].hi), axis=1)
        assert hit.any() and np.abs(np.array(us)).max() <= 2.5
        path = xs[: int(hit.argmax()) + 1]
        assert not np.any(np.all((path > S["avoid"].lo) & (path < S["avoid"].hi), axis=1))
        assert np.abs(path).max() <= 1


# ----------------------------------------------------------------------------------- design


@needs_sdp
def test_designed_interface(printed):
    d = design_interface(printed.recording)
    x = np.random.default_rng(4).uniform(-1, 1, (30, 2))
    np.testing.assert_allclose(step(x, d.feedback(x)), x @ d.F.T, atol=1e-7)
    c = d.certificate
    p = printed.certificate
    assert c.rate < 1
    size = [v.alpha_hi / v.alpha_lo / (1 - v.rate) for v in (c, p)]
    assert size[0] < size[1] / 2  # smaller precision for the same lattice
    small = design_interface(printed.recording, rates=(0.9,), input_weights=(100.0,))
    large = design_interface(printed.recording, rates=(0.9,), input_weights=(0.0,))

    def gain(v):
        return np.sqrt((v.K @ np.linalg.inv(v.P) @ v.K.T)[0, 0])

    assert gain(small) < gain(large)


def test_few_spare_transitions_and_a_stated_data_error():
    # item 7 (second review): x+ = 1.2 x + 0.5 x^2 + u with errors 1e-8 at |x| <= 1e-3
    rng = np.random.default_rng(0)
    basis = MonomialBasis.up_to_degree(1, 0, 2)
    basis = MonomialBasis(basis.exponents[basis.exponents.sum(axis=1) > 0], 1)
    for T, known in ((3, 0.0), (3, 1e-8), (9, 0.0)):
        x, u = rng.uniform(-1e-3, 1e-3, (T, 1)), rng.uniform(-1e-3, 1e-3, (T, 1))
        y = 1.2 * x + 0.5 * x**2 + u + rng.uniform(-1e-8, 1e-8, (T, 1))
        rec = record(x, u, y, basis, tol=1e-3, data_error=known)
        d = given_interface(rec, [[-0.9]], [[1.0]], tol=1e-3)
        args = rec, d, np.linspace(-3, 3, 13)[:, None], Box([-1], [1]), Box([-3], [3])
        if T == 3 and not known:  # nothing shows the error: the guarantee says so
            facts = {
                a.name: a for a in build_interface_model(*args, eta=0.01).guarantee.assumptions
            }
            assert "too few to test" in facts["exact_data"].statement
        else:
            with pytest.raises(ValueError, match="too small for this domain"):
                build_interface_model(*args, eta=0.01)
    # a stated error is part of the assumptions, and a senseless one is refused
    x, u = rng.uniform(-1, 1, (9, 1)), rng.uniform(-1, 1, (9, 1))
    y = 1.2 * x + 0.5 * x**2 + u
    rec = record(x, u, y, basis, data_error=1e-9)
    d = given_interface(rec, [[-0.9]], [[1.0]])
    model = build_interface_model(
        rec, d, np.linspace(-3, 3, 13)[:, None], Box([-1], [1]), Box([-3], [3]), eta=0.01
    )
    facts = {a.name: a for a in model.guarantee.assumptions}
    assert "errors of at most 1e-09" in facts["exact_data"].statement
    for bad in (-1e-9, np.nan, np.inf):
        with pytest.raises(ValueError, match="data_error"):
            record(x, u, y, basis, data_error=bad)


def test_a_gain_outside_the_recording_is_refused_in_small_units():
    # the second input is never used and has a huge effect: its small gain is not harmless
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (9, 1))
    u = np.hstack([rng.uniform(-1, 1, (9, 1)), np.zeros((9, 1))])
    rec = record(x, u, 1.2 * x + u[:, :1] + 1e8 * u[:, 1:], MonomialBasis.up_to_degree(1, 0, 1))
    with pytest.raises(ValueError, match="does not contain this gain"):
        given_interface(rec, [[-1.0], [9e-8]], [[1.0]])
    assert given_interface(rec, [[-1.0], [0.0]], [[1.0]]).F == pytest.approx(0.2)


def test_goals_on_the_input_are_refused(model):
    assert model.relation().interface.inputs_follow_abstract_input is False


def test_a_long_recording():
    x = np.random.default_rng(0).uniform(-1, 1, (50_000, 2))
    u = np.random.default_rng(1).uniform(-1, 1, (50_000, 1))
    assert record(x, u, step(x, u), BASIS).residual < 1e-12


def test_guarantee_and_checks(model, printed):
    g = model.guarantee
    assert g.status == "new_unproven" and "R-0154" in g.results
    facts = {a.name: a.certified for a in g.assumptions}
    assert facts["input_set"] and not facts["exact_data"] and not facts["polynomial_system"]
    assert not model.is_published()
    assert model.relation().interface.to_dict()["n_inputs"] == len(INPUTS)
    other = record(*trajectory(seed=9), BASIS)
    with pytest.raises(ValueError, match="another recording"):
        build_interface_model(other, printed, INPUTS, X, U, eta=0.01)
    with pytest.raises(ValueError, match="columns"):
        build_interface_model(printed.recording, printed, np.zeros((3, 2)), X, U, eta=0.01)
