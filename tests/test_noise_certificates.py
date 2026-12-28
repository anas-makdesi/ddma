"""Sets that random steps seldom leave, with the noise known from samples (R-0325)."""

import math
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    Box,
    CertificateNotProven,
    Ellipsoid,
    LinearSystem,
    PolynomialFunction,
    PolynomialSystem,
    Quadratic,
    SampledNoise,
    check_with_noise_samples,
    failure_bound,
    noise_samples_needed,
)
from ddma.core.noise_check import _bernstein_in_noise
from ddma.core.sum_of_squares import solver_available
from ddma.methods.noise_certificates import find_barrier, find_safe_set, scenario_steps_bound
from ddma.numerics.polynomials import polynomial_variables

needs_solver = pytest.mark.skipif(not solver_available(), reason="needs CVXPY")


def line(slope=0.5, end=3.0):
    """x+ = slope x + w."""
    return PolynomialSystem.of(lambda x, u, w: [x[0] * slope + w[0]], Box([-end], [end]), n_w=1)


def square():
    return PolynomialFunction.of(lambda x: x**2, 1)


# --- counting ---------------------------------------------------------------------------------


def test_failure_bound_is_the_exact_binomial_bound():
    from scipy.stats import binom

    for failed, n, beta in ((0, 688, 1e-3), (3, 100, 0.05), (99, 100, 0.01), (1, 2, 0.1)):
        z = failure_bound(failed, n, beta)
        assert binom.cdf(failed, n, z) == pytest.approx(beta, rel=1e-6)
    assert failure_bound(5, 5, 0.1) == 1.0


def test_noise_samples_needed():
    assert noise_samples_needed(0.01, 1e-3) == 688  # 0.99^688 = 0.00099, 0.99^687 = 0.0010026
    for failed in (0, 2):
        n = noise_samples_needed(0.1, 0.01, failed)
        assert failure_bound(failed, n, 0.01) <= 0.1 < failure_bound(failed, n - 1, 0.01)


def test_paper_needs_more_samples():
    assert math.ceil(2 / 0.01 * (math.log(1000) + 15)) == 4382  # Thm. 2 of the paper
    assert scenario_steps_bound(4382, 15, 0.01) < 1e-3 < scenario_steps_bound(1000, 15, 0.01)


@pytest.mark.parametrize("args", [(0, 0, 0.1), (3, 2, 0.1), (-1, 2, 0.1), (0, 2, 0), (0, 2, 1)])
def test_wrong_counts(args):
    with pytest.raises(ValueError):
        failure_bound(*args)


def test_confidence_holds_over_many_draws():
    """w leaves [-1, 1] when |w| > 0.5; its true chance is above the bound in at most a share beta
    of all draws."""
    rng, true, n, beta = np.random.default_rng(0), 0.1, 40, 0.2
    failed = rng.binomial(n, true, 4000)
    wrong = np.mean([failure_bound(int(k), n, beta) < true for k in failed])
    assert wrong <= beta + 0.02


# --- the bound on a box of noise values ---------------------------------------------------------


def test_bernstein_parts_bound_the_polynomial():
    x, y, v, w = polynomial_variables(4)
    p = (x + v * w * w - y * v + 0.5) * (x * w - v) + w * w * w
    ends = ((Fraction(-1, 2), Fraction(3, 4)), (Fraction(1, 4), Fraction(2)))
    parts = list(_bernstein_in_noise(p, 2, ends))
    rng = np.random.default_rng(3)
    for _ in range(50):
        z = rng.uniform(-2, 2, 2)
        noise = [rng.uniform(float(a), float(b)) for a, b in ends]
        at = [float(q(z[None])[0]) for q in parts]
        assert min(at) - 1e-9 <= float(p(np.array([[*z, *noise]]))[0]) <= max(at) + 1e-9


# --- the check ----------------------------------------------------------------------------------


@needs_solver
def test_example_by_hand():
    """x+ = 0.5 x + w keeps [-1, 1] exactly when |w| <= 0.5."""
    W = np.array([[-0.45], [0.1], [0.3], [0.45], [0.7], [-0.9]])
    s = check_with_noise_samples(line(), square(), 1.0, W, beta=0.1)
    assert (s.n, s.failed) == (6, 2)
    assert s.zeta == failure_bound(2, 6, 0.1)
    assert s.chance(3) == pytest.approx((1 - s.zeta) ** 3)
    covered = [any(b.lo[0] <= w <= b.hi[0] for b, _ in s.proofs) for w in W[:, 0]]
    assert covered == [True, True, True, True, False, False]
    assert s.contains([0.9]) and not s.contains([1.1])
    assert list(s.contains([[0.9], [1.1]])) == [True, False]


@needs_solver
def test_never_counts_a_bad_sample_as_good():
    rng = np.random.default_rng(1)
    for slope in (0.3, 0.8, -0.6):
        W = rng.normal(0, 0.4, (60, 1))
        s = check_with_noise_samples(line(slope), square(), 1.0, W)
        bad = int(np.sum(np.abs(W) > 1 - abs(slope)))
        assert s.failed >= bad
        assert s.failed <= bad + 1  # and it is not wasteful
        for box, _ in s.proofs:
            assert max(abs(box.lo[0]), abs(box.hi[0])) <= 1 - abs(slope) + 1e-6


@needs_solver
def test_too_few_boxes_only_make_the_bound_weaker():
    W = np.random.default_rng(1).normal(0, 0.4, (60, 1))
    full = check_with_noise_samples(line(), square(), 1.0, W)
    short = check_with_noise_samples(line(), square(), 1.0, W, max_boxes=3)
    assert short.failed >= full.failed and short.zeta >= full.zeta


@needs_solver
def test_leaving_the_state_set_counts_as_failed():
    """V <= 1 holds at the next state 0.95, but the states end at 0.9."""
    system = PolynomialSystem.of(lambda x, u, w: [x[0] * 0.5 + w[0]], Box([-0.9], [0.9]), n_w=1)
    s = check_with_noise_samples(system, square(), 1.0, [[0.0], [0.5]], beta=0.1)
    assert s.failed == 1


def test_matrix_rule_for_a_linear_system():
    """The count works with every rule of the shared check, here a linear system."""
    system = LinearSystem([[0.5, 0.1], [0, 0.4]], None, Box([-5, -5], [5, 5]),
                          Box(np.zeros(0), np.zeros(0)), E=np.eye(2),
                          disturbance=Box([-1, -1], [1, 1]))  # fmt: skip
    W = np.random.default_rng(0).uniform(-0.2, 0.2, (50, 2))
    s = check_with_noise_samples(system, Quadratic(np.eye(2)), 1.0, W)
    assert s.failed == 0 and s.zeta == failure_bound(0, 50, 1e-3)


@needs_solver
def test_guarantee():
    W = np.random.default_rng(0).uniform(-0.45, 0.45, (688, 1))
    s = check_with_noise_samples(line(), square(), 1.0, W)
    assert s.failed == 0 and s.zeta <= 0.01
    assert s.steps(0.9) == 10 and s.chance(10) >= 0.9 > s.chance(11)
    g = s.safety(10, Box([-1.01], [1.01]), start=Box([-0.5], [0.5]), avoid=Box([1.5], [2.0]))
    assert g.confidence == 0.999 and g.results == ("R-0325",)
    assert "independent" in g.assumptions[0].statement
    assert s.inside(Box([-1.01], [1.01])) and not s.inside(Box([-0.9], [1.01]))
    assert s.inside(Ellipsoid(np.eye(1) / 1.1))
    for wrong in ({"safe": Box([-0.9], [0.9])}, {"start": Box([0.5], [1.5])},
                  {"avoid": Box([0.5], [2.0])}):  # fmt: skip
        with pytest.raises(CertificateNotProven):
            s.safety(10, **wrong)
    assert s.to_dict()["n"] == 688


@needs_solver
def test_nothing_proven_gives_no_guarantee():
    s = check_with_noise_samples(line(), square(), 1.0, [[0.9], [-0.8]], beta=0.1)
    assert s.failed == 2 and s.zeta == 1 and not s.proofs
    assert s.chance(0) == 1 and s.chance(1) == 0 and s.steps(0.5) == 0
    assert not s.contains([0.0]) and not s.inside(Box([-2], [2]))
    with pytest.raises(CertificateNotProven):
        s.safety(1)


def test_wrong_inputs():
    with pytest.raises(ValueError, match="coordinates"):
        check_with_noise_samples(line(), square(), 1.0, [[0.1, 0.2]])
    with pytest.raises(ValueError, match="finite"):
        check_with_noise_samples(line(), square(), math.inf, [[0.1]])
    with pytest.raises(ValueError, match="beta"):
        check_with_noise_samples(line(), square(), 1.0, [[0.1]], beta=0)
    inputs = PolynomialSystem.of(lambda x, u, w: [x[0] + u[0] + w[0]], Box([-1], [1]),
                                 input_space=Box([-1], [1]), n_w=1)  # fmt: skip
    with pytest.raises(ValueError, match="inputs"):
        check_with_noise_samples(inputs, square(), 1.0, [[0.1]])


# --- the search ---------------------------------------------------------------------------------


@needs_solver
def test_find_safe_set_and_simulate():
    """Van der Pol, the first example of the paper, with a wider noise than any sample shows."""
    system = PolynomialSystem.of(
        lambda x, u, w: [x[0] + (x[1] + x[0] * w[0]) * 0.1,
                         x[1] + (-x[0] + x[0] ** 3 / 3 - x[1]) * 0.1],
        Box([-1.07] * 2, [1.07] * 2), n_w=1)  # fmt: skip
    rng, safe = np.random.default_rng(0), Ellipsoid(np.eye(2))
    W = 1.2 * rng.beta(20, 20, (500, 1)) - 0.6
    s = find_safe_set(system, SampledNoise(W), safe, search=200)
    assert s.n == 300 and s.failed <= 3
    s.safety(5, safe)
    X = rng.uniform(-1, 1, (4000, 2))
    inside = np.asarray(safe.contains(X), bool)
    assert np.mean(s.contains(X[inside])) > 0.6
    X = X[s.contains(X)]
    stay = np.ones(len(X), bool)
    for _ in range(5):
        X = system.dynamics(X, np.zeros((len(X), 0)), 1.2 * rng.beta(20, 20, (len(X), 1)) - 0.6)
        stay &= s.contains(X)
    assert np.mean(stay) >= s.chance(5)


@needs_solver
def test_no_set_when_a_sample_drives_every_state_out():
    """x+ = 2 x + w leaves every bounded set but one point; only h = 0 is left."""
    with pytest.raises(CertificateNotProven, match="h = 0"):
        find_barrier(line(2.0), [[-0.2], [0.2]], Box([-1], [1]), degree=4)


@needs_solver
def test_search_refuses_wrong_inputs():
    with pytest.raises(ValueError, match="gamma"):
        find_barrier(line(), [[0.1]], Box([-1], [1]), gamma=0)
    with pytest.raises(ValueError, match="state set"):
        find_barrier(line(), [[0.1]], Box([-9], [9]))
    with pytest.raises(ValueError, match="both"):
        find_safe_set(line(), [[0.1]], Box([-1], [1]), search=1)
    with pytest.raises(TypeError):
        find_barrier(object(), [[0.1]], Box([-1], [1]))


def test_polynomial_system_counts_noise_coordinates():
    assert line().n_w == 1
