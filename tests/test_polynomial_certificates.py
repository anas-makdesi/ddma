"""Polynomial systems from noisy data, barrier functions and controllers (R-0315, R-0316)."""

import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.benchmarks import get
from ddma.core import Box, CertificateNotProven, Ellipsoid, PolynomialSystem, Polytope
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.methods.polynomial_certificates import (
    find_barrier,
    find_controller,
    model_from_data,
    model_from_intervals,
)

pytest.importorskip("cvxpy")
LINE = MonomialBasis([[1]], 1)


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


# ---------------------------------------------------------------------------------- the model


def test_the_example_by_hand():
    """x+ = a x + w, |w| <= 0.05, seen: 1 -> 0.52 and 2 -> 0.98. The first says a in
    [0.47, 0.57], the second a in [0.465, 0.515], so a = 0.4925 with an error of 0.0225."""
    m = model_from_data([[1.0], [2.0]], 0.05, LINE, Box([-2], [2]), successors=[[0.52], [0.98]],
                        inputs=np.zeros((2, 0)))  # fmt: skip
    assert m.center[0, 0] == pytest.approx(0.4925, abs=1e-9)
    assert (m.lo[0, 0], m.hi[0, 0]) == (pytest.approx(0.47), pytest.approx(0.515))
    assert np.sqrt(m.spread[0, 0, 0]) >= 0.0225 - 1e-12
    # at a state x the error is at most 0.0225 |x| + 0.05; the bound is near it on average
    for x in (0.0, 1.0, 2.0):
        assert m.error[0](np.array([[x]]))[0] >= (0.0225 * x + 0.05) ** 2 - 1e-12
    assert np.sqrt(m.error[0](np.array([[2.0]]))[0]) < 0.1


def test_the_real_system_is_always_inside():
    rng = np.random.default_rng(0)
    basis = MonomialBasis.up_to_degree(2, 1, 2)
    for _ in range(4):
        theta = rng.normal(size=(2, len(basis)))
        x, u = rng.uniform(-1, 1, (40, 2)), rng.uniform(-1, 1, (40, 1))
        w = rng.choice([-0.1, 0.3], (40, 2))  # not centred, at the ends
        y = basis.evaluate(np.c_[x, u]) @ theta.T + w
        m = model_from_data(x, Box([-0.1] * 2, [0.3] * 2), basis, Box([-1] * 2, [1] * 2),
                            Box([-1], [1]), inputs=u, successors=y)  # fmt: skip
        assert np.all(m.lo <= theta) and np.all(theta <= m.hi)
        z = rng.uniform(-1, 1, (500, 3))
        for end in (-0.1, 0.3):
            miss = basis.evaluate(z) @ theta.T + end
            nominal = m.system.dynamics(z[:, :2], z[:, 2:], np.zeros((500, 2)))
            rho = np.stack([r(z) for r in m.error], axis=1)
            assert np.all((miss - nominal) ** 2 <= rho + 1e-9)


def test_more_data_help():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (300, 1))
    y = 0.5 * x + rng.uniform(-0.1, 0.1, (300, 1))
    width = [
        np.ptp([m.lo, m.hi])
        for m in (
            model_from_data(x[:n], 0.1, LINE, Box([-1], [1]), inputs=np.zeros((n, 0)),
                            successors=y[:n])
            for n in (3, 30, 300)
        )
    ]  # fmt: skip
    assert width[0] > width[1] > width[2] and width[2] < 0.02


def test_data_that_do_not_fit_are_refused():
    X, none = Box([-2], [2]), np.zeros((2, 0))
    with pytest.raises(ValueError, match="no coefficients"):
        model_from_data([[1.0], [2.0]], 0.05, LINE, X, inputs=none, successors=[[0.5], [2.0]])
    with pytest.raises(ValueError, match="determine"):
        model_from_data([[0.0], [0.0]], 0.05, LINE, X, inputs=none, successors=[[0.0], [0.0]])
    with pytest.raises(ValueError, match="above 0"):
        model_from_data([[1.0], [2.0]], 0.0, LINE, X, inputs=none, successors=[[0.5], [1.0]])


def test_intervals_of_coefficients():
    """x+ = a x + w with a in [0.4, 0.6]: e^2 >= (0.1 |x| + 0.05)^2."""
    m = model_from_intervals([[0.4]], [[0.6]], 0.05, LINE, Box([-1], [1]))
    x = np.linspace(-1, 1, 21)[:, None]
    assert np.all(m.error[0](x) >= (0.1 * np.abs(x[:, 0]) + 0.05) ** 2 - 1e-12)
    assert m.system.limits and not m.guarantee.assumptions[0].certified


# ------------------------------------------------------------------------------------ barriers


def test_barrier_needs_a_factor_below_one():
    """x+ = 0.5 x + w, |w| <= 0.2: with B(x+) <= B(x) everywhere none is found (R-0317), with
    B(x+) <= 0.9 B(x) there is one."""
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] / 2 + w[0]], Box([-2], [2]), disturbance=Box([-0.2], [0.2])
    )
    start, bad = Box([-0.1], [0.1]), Box([1.0], [2.0])
    with pytest.raises(CertificateNotProven):
        find_barrier(s, start, bad, degree=2, kappas=1.0)
    found = find_barrier(s, start, bad, degree=2)
    assert found.rule == "sos"
    assert found.largest_value(start) <= found.decrease.level < found.smallest_value(bad)


def test_no_barrier_for_an_unsafe_system():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 2], Box([-2], [2]))
    with pytest.raises(CertificateNotProven):
        find_barrier(s, Box([0.4], [0.6]), Box([1.5], [2.0]), degree=4)


def test_leaving_the_state_set_counts_as_unsafe():
    """x+ = x + 0.5 leaves [-2, 2] and never meets [-2, -1.5]."""
    s = PolynomialSystem.of(lambda x, u, w: [x[0] + Fraction(1, 2)], Box([-2], [2]))
    with pytest.raises(CertificateNotProven):
        find_barrier(s, Box([0], [0.5]), Box([-2], [-1.5]), degree=2)


# --------------------------------------------------------------------------------- controllers


def push(limit=3.0):
    """x+ = 1.2 x + 0.1 x^3 + u + w, |w| <= 0.2."""
    return PolynomialSystem.of(
        lambda x, u, w: [Fraction(6, 5) * x[0] + x[0] ** 3 / 10 + u[0] + w[0]],
        Box([-2], [2]), Box([-limit], [limit]), Box([-0.2], [0.2]),
    )  # fmt: skip


def test_controller_for_a_cubic_system():
    found = find_controller(push(), Box([-1], [1]), Box([1.5], [2]), degree=2, kappas=(0.5, 0.9))
    F = found.problem.controller
    assert found.largest_value(Box([-1], [1])) <= 1 < found.smallest_value(Box([1.5], [2]))
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (500, 1))
    for _ in range(60):
        u = F.answer(x)
        assert np.all(np.abs(u) <= 3 + 1e-9)
        x = push().dynamics(x, u, rng.choice([-0.2, 0.2], (500, 1)))
        assert np.all(found.contains(x)) and np.all(np.abs(x) < 1.5)


def test_input_too_small_for_the_first_states():
    """At x = 1 the step without input goes to 1.3, plus 0.2; |u| <= 0.1 cannot bring it back."""
    with pytest.raises(CertificateNotProven):
        find_controller(push(0.1), Box([-1], [1]), degree=2, kappas=(0.5, 0.99))


def test_controller_from_noisy_data():
    rng = np.random.default_rng(0)
    x, u = rng.uniform(-2, 2, (60, 1)), rng.uniform(-3, 3, (60, 1))
    y = push().dynamics(x, u, rng.uniform(-0.01, 0.01, (60, 1)))
    m = model_from_data(x, 0.01, MonomialBasis([[1, 0], [3, 0], [0, 1]], 1), Box([-2], [2]),
                        Box([-3], [3]), inputs=u, successors=y)  # fmt: skip
    found = find_controller(m, Box([-1], [1]), kappas=(0.5, 0.9))
    F = found.problem.controller
    x = rng.uniform(-1, 1, (300, 1))
    for _ in range(40):  # the real system, not the model
        x = push().dynamics(x, F.answer(x), rng.uniform(-0.01, 0.01, (300, 1)))
        assert np.all(found.contains(x))
    names = [a.name for a in found.safety().assumptions]
    assert "polynomial_system" in str(found.safety().to_dict()) or "polynomial_system" in names


# ------------------------------------------------------------------- papers and the comparison


def test_printed_numbers_of_samari_fail():
    r = reproduction("arxiv2024_samari")
    out = {}
    for name, f, given, state, more in [
        ("jet", r.jet, r.JET, ("-2", "1"), 500.888),
        ("jet", r.jet, r.JET, ("0.026", "-0.0023"), 0.0032),
        ("Lorenz", r.lorenz, r.LORENZ, ("-12", "-4", "1.8"), 12071.9),
        ("exchanged", r.lorenz_of_the_data, r.LORENZ, ("12", "3.4", "-1.8"), 4182.4),
    ]:
        _, y, before, sure = r.check_printed(name, f, given, state, out)
        assert before < given["alpha"][0]
        assert more < sure < r.printed(given["B"], y) - before


def test_own_design_for_the_jet_engine(capsys):
    r = reproduction("arxiv2024_samari")
    terms = [(i, d - i, 0) for d in (1, 2, 3) for i in range(d, -1, -1)] + [(0, 0, 1)]
    out = {}
    r.own("jet engine", r.jet, 10, 2, terms, 1e-4, 400, (0.9995, 0.9999), out)
    assert all(v["start"] <= 1 <= v["unsafe"] for v in out.values())


def test_examples_of_oumer_admit_no_polynomial(capsys):
    r = reproduction("arxiv2025_oumer")
    out = {}
    r.two_states(out)
    r.five_states(out)
    assert max(abs(v) for v in out["five states"]["error"]) < 2.173


def test_in_the_comparison():
    run = cmp.run_method("ddma.polynomial_certificates.safety", get("polynomial_samari"))
    assert run.status == "ok"
    assert 0.7 < run.metrics["safe_set_fraction"] <= np.pi / 4 + 0.02
    assert run.metrics["invariance_violation_rate"] == 0


# --------------------------------------------------------- faults that the reviews of PR 376 found


def test_barrier_from_a_disc_or_a_diamond():
    s = PolynomialSystem.of(lambda x, u, w: [x[0] * 0.9, x[1] * 0.9], Box([-2, -2], [2, 2]))
    diamond = Polytope([[1, 1], [1, -1], [-1, 1], [-1, -1]], [1, 1, 1, 1])
    for start in (Ellipsoid(np.eye(2)), diamond):
        found = find_barrier(s, start, Box([0.8, 0.8], [1.5, 1.5]))
        found.safety(start=start, avoid=Box([0.8, 0.8], [1.5, 1.5]))


def test_controller_with_a_half_space_to_avoid():
    s = PolynomialSystem.of(
        lambda x, u, w: [x[0] * 1.2 + u[0], x[1] / 2], Box([-2, -2], [2, 2]), Box([-3], [3])
    )
    half = Polytope([[-1.0, 0.0]], [-1.5])
    find_controller(s, avoid=half, degree=0).safety(avoid=half)
    with pytest.raises(ValueError, match="origin"):
        find_controller(s, avoid=Polytope([[-1.0, 0.0]], [1.0]), degree=0)


def test_very_small_noise_and_no_inputs():
    basis = MonomialBasis([[1], [2]], 1)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, (6, 1))
        y = np.array([[float(Fraction(3, 10) * a + Fraction(7, 10) * a * a)]
                      for a in map(Fraction, x[:, 0])])  # fmt: skip
        m = model_from_data(x, 1e-12, basis, Box([-1], [1]), successors=y)
        assert np.all(m.lo[0] <= [0.3, 0.7]) and np.all([0.3, 0.7] <= m.hi[0])
