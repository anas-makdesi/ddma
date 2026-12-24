"""(gamma, delta)-similarity by one Riccati equation (Pirastehzad et al. 2024; R-0164)."""

import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma import core
from ddma.core import Box, LinearSystem
from ddma.methods.energy_similarity import (
    _positive_definite,
    _stable,
    check_energy_similarity,
    energy_similarity,
)
from ddma.numerics.certificates import CertificateError, sdp_available

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import tac2024_pirastehzad as p
    finally:
        sys.path.remove(str(ROOT / "reproductions"))
    return p


def linear(A, B, C, E=None, **kw):
    A, B, C = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C))
    args = dict(time=core.ContinuousTime(), E=None if E is None else np.atleast_2d(E),
                state_space=Box([-np.inf] * len(A), [np.inf] * len(A)),
                input_space=Box([-np.inf] * B.shape[1], [np.inf] * B.shape[1]),
                output_space=Box([-np.inf] * len(C), [np.inf] * len(C)))  # fmt: skip
    return LinearSystem(A, B, C=C, **{**args, **kw})


def random_system(rng, n, m=2, p=2, q=1):
    A = rng.normal(size=(n, n))
    A -= (np.linalg.eigvals(A).real.max() + rng.uniform(0.2, 1)) * np.eye(n)
    return linear(A, rng.normal(size=(n, m)), rng.normal(size=(p, n)),
                  rng.normal(size=(n, q)) if q else None)  # fmt: skip


def gain(sys1, sys2, weights):
    """Largest singular value over frequencies of (G1, -G2) after the inputs are scaled by a
    Cholesky factor of the weight matrix."""
    S = np.linalg.inv(np.linalg.cholesky(weights))
    out = 0.0
    for w in np.r_[0, np.logspace(-3, 4, 1500)]:
        G = [s.C @ np.linalg.solve(1j * w * np.eye(s.n_x) - s.A, s.B) for s in (sys1, sys2)]
        out = max(out, np.linalg.norm(np.hstack([G[0], -G[1]]) @ S.T, 2))
    return out


def test_without_disturbances_it_is_a_frequency_test():
    """Without disturbances the smallest delta is where the weighted gain of (G1, -G2) is 1
    (Cor. 2 and Prop. 3 of the source)."""
    rng = np.random.default_rng(0)
    for _ in range(4):
        a, b = random_system(rng, 3, q=0), random_system(rng, 2, q=0)
        r = energy_similarity(a, b, gap_weight=0.7)
        e = r.bound
        assert r.feedback.shape == (0, 5) and e.answer_weight is None
        assert 0.97 < gain(a, b, e.input_matrix(2)) < 1
        assert gain(a, b, replace(e, input_weight=e.input_weight / 1.03).input_matrix(2)) > 1
        assert gain(a, b, np.eye(4)) > 0


def test_runs_stay_within_the_bound():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 30, 3001)
    for _ in range(3):
        c, a = random_system(rng, 3), random_system(rng, 2)
        r = energy_similarity(c, a, gap_weight=1.0, answer_weight=0.1)
        on = (t < 10)[:, None]
        uc, ua = (np.repeat(rng.normal(size=(301, 2)), 10, 0)[:3001] * on for _ in range(2))
        s = r.simulate(t, uc, ua, 0.3 * uc[:, :1], x0=(rng.normal(size=3), rng.normal(size=2)))
        e = s["energies"]
        spent = r.bound.answer_weight * core.signal_energy(s["d_a"], t)
        assert e["gap"] + spent <= e["total"] * (1 + 1e-6)
        assert np.linalg.norm(s["y_c"] - s["y_a"], axis=1).max() <= e["peak"]
        assert np.allclose(s["d_a"], s["x"] @ r.feedback.T)


def test_the_check_is_exact_and_refuses_wrong_numbers():
    assert _positive_definite([[Fraction(1), Fraction(1, 2)], [Fraction(1, 2), Fraction(1)]])
    third = Fraction(1, 3)
    assert not _positive_definite([[third, third], [third, third]])  # singular, exactly
    c, a = linear(-1, 1, 1, 2), linear(-3, 1, 1, 1)
    r = energy_similarity(c, a, gap_weight=1.1, input_weight=0.05)
    assert check_energy_similarity(c, a, r.bound, r.feedback)
    factors = {"input_weight": 0.5, "answer_weight": 50.0, "disturbance_weight": 0.1}
    for name, factor in factors.items():
        worse = replace(r.bound, **{name: factor * getattr(r.bound, name)})
        assert not check_energy_similarity(c, a, worse, r.feedback)
    assert not check_energy_similarity(c, a, r.bound, -r.feedback)
    with pytest.raises(ValueError, match="1 x 2"):
        check_energy_similarity(c, a, r.bound, np.eye(3))
    with pytest.raises(ValueError, match="needs a storage"):
        check_energy_similarity(c, a, replace(r.bound, storage=None), r.feedback)
    with pytest.raises(ValueError, match="weights of the disturbances"):
        check_energy_similarity(c, a, replace(r.bound, answer_weight=None), r.feedback)


@pytest.mark.skipif(not sdp_available(), reason="needs cvxpy")
def test_the_source_program_agrees():
    """The linear matrix inequality (27a) of the source, solved for the smallest delta."""
    import cvxpy as cp

    rng = np.random.default_rng(3)
    c, a = random_system(rng, 2, 1, 1), random_system(rng, 2, 1, 1)
    eta, g = 0.5, 0.8
    r = energy_similarity(c, a, gap_weight=g, answer_weight=eta)
    A = np.block([[c.A, np.zeros((2, 2))], [np.zeros((2, 2)), a.A]])
    B, E = np.vstack([np.zeros((2, 1)), a.E]), np.vstack([c.E, np.zeros((2, 1))])
    G, C = np.block([[c.B, np.zeros((2, 1))], [np.zeros((2, 1)), a.B]]), np.hstack([c.C, -a.C])
    X, Pi = cp.Variable((4, 4), symmetric=True), cp.Variable((1, 4))
    d, mu = cp.Variable(), cp.Variable()
    W = A @ X + B @ Pi
    Q = g * np.array([[1, -1], [-1, 1]]) + d * np.eye(2)
    zero = np.zeros
    M = cp.bmat([
        [W + W.T, G, E, X @ C.T, Pi.T],
        [G.T, -Q, zero((2, 1)), zero((2, 1)), zero((2, 1))],
        [E.T, zero((1, 2)), -mu * np.eye(1), zero((1, 1)), zero((1, 1))],
        [C @ X, zero((1, 2)), zero((1, 1)), -np.eye(1), zero((1, 1))],
        [Pi, zero((1, 2)), zero((1, 1)), zero((1, 1)), -np.eye(1) / eta],
    ])  # fmt: skip
    cons = [(M + M.T) / 2 << 0, X >> 1e-9 * np.eye(4), mu <= 1e4]
    cp.Problem(cp.Minimize(d), cons).solve(solver=cp.CLARABEL)
    assert r.bound.input_weight == pytest.approx(float(d.value) * 1.01, rel=5e-3)


def test_the_record():
    c, a = linear(-1, 1, 1, 2), linear(-1, 1, 1, 1)
    r = energy_similarity(c, a, gap_weight=1.1, input_weight=0.1)
    A = r.as_abstraction()
    assert A.relation.kind == "energy_similarity" and A.time_scope.note == ""
    assert A.guarantees[0].results == ("R-0164",)
    assert not A.all_assumptions()  # the stability of the abstraction is proved exactly
    assert _stable(a.A) and not _stable(np.diag([-1.0, 1e-3]))
    # unstable; balancing loses the first entry to underflow, so it must not enter the proof
    assert not _stable([[1.2392294127517818e-119, 2.598852441411225e-113, 3.3484643974570854e299],
                        [-2.07908195312898e-112, -9.681479787123296e-122, 0],
                        [0, 0, -6.196147063758909e-120]])  # fmt: skip
    D = np.diag([1.0, 1e3, 1e-3])  # units of the states
    assert _stable(D @ np.array([[-1.0, 1, 0], [-1, -1, 1], [0, 0, -2]]) @ np.linalg.inv(D))
    back = energy_similarity(a, c, gap_weight=1.1, input_weight=0.1)
    two = core.compose(A, back.as_abstraction())
    assert two.relation.precision.epsilon.input_weight >= 0.6


def test_units_do_not_matter():
    rng = np.random.default_rng(5)
    c, a = random_system(rng, 3, 1, 1), random_system(rng, 2, 1, 1)
    want = energy_similarity(c, a, gap_weight=1, answer_weight=0.1).bound.input_weight
    for s in (1e-7, 1e7):
        states = replace(c, B=c.B * s, E=c.E * s, C=c.C / s)
        r = energy_similarity(states, a, gap_weight=1, answer_weight=0.1)
        assert r.bound.input_weight == pytest.approx(want, rel=0.01)
        answer = replace(a, E=a.E * s)
        r = energy_similarity(c, answer, gap_weight=1, answer_weight=0.1 * s**2)
        assert r.bound.input_weight == pytest.approx(want, rel=0.01)
        r = energy_similarity(c, answer, gap_weight=1, input_weight=1.5 * want)
        assert r.bound.answer_weight / s**2 > 0.09 and not r.info["unbounded"]
    for f in (1e-8, 1e8):  # seconds or other units of time: the weights of energies stay
        fast = [replace(v, A=f * v.A, B=f * v.B, E=f * v.E) for v in (c, a)]
        r = energy_similarity(*fast, gap_weight=1, answer_weight=0.1)
        assert r.bound.input_weight == pytest.approx(want, rel=0.01)
    D = np.diag([1.0, 1e-8])  # one state only
    one = replace(a, A=D @ a.A @ np.linalg.inv(D), B=D @ a.B, E=D @ a.E, C=a.C @ np.linalg.inv(D))
    r = energy_similarity(c, one, gap_weight=1, answer_weight=0.1)
    assert r.bound.input_weight == pytest.approx(want, rel=0.01)
    small = energy_similarity(c, a, gap_weight=1e-12, answer_weight=0.1).bound.input_weight
    assert small == pytest.approx(want, rel=0.5)


def test_weights_without_a_best_value_are_named():
    c = linear(-1, 1, 1, 1)
    assert energy_similarity(c, c, gap_weight=1, answer_weight=1).info["unbounded"] == (
        "input_weight",
    )
    r = energy_similarity(linear(-1, 1, 1), c, gap_weight=1, input_weight=1)  # no answer needed
    assert "answer_weight" in r.info["unbounded"]


def test_two_equal_systems():
    g = linear(-1, 1, 2)  # squared gain 4
    above, below = (energy_similarity(g, g, gap_weight=v) for v in (4.1, 3.0))
    assert above.info["unbounded"] == ("input_weight",)
    assert below.info["unbounded"] == () and below.bound.input_weight == pytest.approx(2, rel=0.03)


def test_a_solution_found_by_the_search_is_kept():
    # the equation fails for the last weight with its slack, although a harder value passed
    c = linear(-0.4, -0.1, 0.9, -1.4)
    a = linear([[-1.2, -0.3], [-1.2, -3.1]], [[1.2], [0.8]], [[-1.4, 0]], [[-1.4], [1.2]])
    r = energy_similarity(c, a, gap_weight=1, answer_weight=0.01, slack=1e-3)
    assert check_energy_similarity(c, a, r.bound, r.feedback)


def test_whole_numbers_and_changed_records():
    c, a = linear(-1, 1, 1e6), linear(-3, 1, 1e6)
    r = energy_similarity(c, a, gap_weight=1)
    assert r.bound.input_weight > 1e10
    with pytest.raises(CertificateError, match="fail the check"):
        replace(r, bound=replace(r.bound, input_weight=1.0)).as_abstraction()


def test_nearly_free_input_gap():
    c, a = linear(-1, 1, 1), linear(-3, 1, 1)
    d = [energy_similarity(c, a, gap_weight=g).bound.input_weight for g in (1e6, 1e20)]
    assert d[1] == pytest.approx(d[0], rel=0.02)


def test_what_is_refused():
    c, a = linear(-1, 1, 1, 2), linear(-1, 1, 1, 1)
    with pytest.raises(ValueError, match="no smallest value"):
        energy_similarity(c, a, gap_weight=1)
    with pytest.raises(ValueError, match="not stable"):
        energy_similarity(linear(0, 1, 1), a, gap_weight=1, input_weight=1)
    with pytest.raises(ValueError, match="continuous time"):
        energy_similarity(replace(c, time=core.DiscreteTime()), a, gap_weight=1, input_weight=1)
    with pytest.raises(ValueError, match="need as many"):
        energy_similarity(c, linear(-1, [[1, 1]], 1), gap_weight=1)
    with pytest.raises(ValueError, match="slack"):
        energy_similarity(c, a, gap_weight=1, input_weight=1, slack=0)
    with pytest.raises(ValueError, match="bounded or random"):
        small = replace(a, disturbance=Box([-0.01], [0.01]))
        energy_similarity(c, small, gap_weight=1, input_weight=1)
    r = energy_similarity(c, a, gap_weight=1.1, input_weight=0.1)
    t = np.linspace(0, 1, 11)
    for bad, message in (
        (dict(times=[0, 1e-9, 9e-9], u_c=t[:3], u_a=t[:3]), "evenly"),
        (dict(times=t, u_c=t[None, :], u_a=t), "one row per instant"),
        (dict(times=t, u_c=t, u_a=t, x0=[5.0]), "first states of both"),
        (dict(times=t, u_c=t, u_a=t, x0=5.0), "first states of both"),
        (dict(times=t, u_c=t, u_a=t, x0=([1.0, 2.0], [])), "first states of both"),
        (dict(times=t * 0, u_c=t, u_a=t), "evenly"),
    ):
        with pytest.raises(ValueError, match=message):
            r.simulate(**bad)
    pair, whole = (r.simulate(t, t, t, x0=x) for x in (([1.0], [2.0]), np.array([1.0, 2.0])))
    np.testing.assert_array_equal(pair["x"], whole["x"])
    with pytest.raises(ValueError, match="evenly"):
        r.simulate([0, 1, 1000, np.inf], np.ones(4), np.ones(4))
    late = r.simulate(1.7e9 + np.arange(1001) * 1e-6, np.ones(1001), np.ones(1001))
    assert late["x"][-1, 0] == pytest.approx(-np.expm1(-1e-3), rel=1e-3)
    with pytest.raises(ValueError, match="input_weight must be"):
        energy_similarity(c, a, gap_weight=1, input_weight=0)
    # x' = -x + u against x' = -x - u without a disturbance needs delta > 2
    wrong = linear(-1, -1, 1)
    with pytest.raises(CertificateError, match="nothing found"):
        energy_similarity(linear(-1, 1, 1), wrong, gap_weight=1, input_weight=1.99)
    assert energy_similarity(linear(-1, 1, 1), wrong, gap_weight=1, input_weight=2.01).margin > 0


def test_a_free_disturbance_makes_delta_small():
    """R-0164, item 5: the wrong sign is repaired by the answer, at a price."""
    c, a = linear(-1, 1, 1), linear(-1, -1, 1, 1)
    d = [energy_similarity(c, a, gap_weight=1, answer_weight=e).bound.input_weight
         for e in (1.0, 1e-2, 1e-4)]  # fmt: skip
    assert d[0] > 10 * d[1] / 2 and d[1] > 10 * d[2] / 2


def test_the_example_of_the_source(paper):
    M, M2 = paper.circuit(), paper.replacement()
    for c, a in ((M2, M), (M, M2)):
        r = energy_similarity(c, a, gap_weight=0.01, input_weight=0.001)
        assert check_energy_similarity(c, a, r.bound, r.feedback)
        assert r.bound.answer_weight > 1


def test_the_figures_of_the_source(paper):
    """Fig. 5: largest output 19.6; Fig. 6: d1 has its peak at 4.94, waves of 0.139, and is -0.149
    after the inputs stop. The printed data give twice the output; see the method page."""
    printed = paper.figures("C2", 30.0)
    assert printed["output"] == pytest.approx(38.8, abs=0.1) and printed["gap"] > 1
    likely = paper.figures("C3", 15.0)
    assert likely["output"] == pytest.approx(19.55, abs=0.1)
    assert likely["peak"] == pytest.approx(4.94, abs=0.03)
    assert likely["waves"] == pytest.approx(0.139, abs=0.003)
    assert likely["after"] == pytest.approx(-0.149, abs=0.003)
