"""(gamma, delta, rho)-abstraction: a small system, its interface and the exact check (Pirastehzad
et al. 2026; R-0164)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ddma import core
from ddma.core import Box, EnergyBound, LinearSystem
from ddma.methods import energy_abstraction as ea
from ddma.methods.energy_abstraction import (
    EnergyInterface,
    check_energy_abstraction,
    energy_abstraction,
    energy_interface,
)
from ddma.numerics.certificates import CertificateError, sdp_available

ROOT = Path(__file__).resolve().parents[1]
needs_sdp = pytest.mark.skipif(not sdp_available(), reason="needs cvxpy")
WEIGHTS = dict(gap_weight=1.0, input_weight=1.0, feedback_bound=0.5, virtual_weight=1.0)


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import tac2026_pirastehzad as p
    finally:
        sys.path.remove(str(ROOT / "reproductions"))
    return p


def linear(A, B, C, E, **kw):
    A, B, C, E = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C, E))
    args = dict(time=core.ContinuousTime(), E=E,
                state_space=Box([-np.inf] * len(A), [np.inf] * len(A)),
                input_space=Box([-np.inf] * B.shape[1], [np.inf] * B.shape[1]),
                output_space=Box([-np.inf] * len(C), [np.inf] * len(C)))  # fmt: skip
    return LinearSystem(A, B, C=C, **{**args, **kw})


def random_system(rng, n, m=2, p=1, q=2):
    return linear(rng.normal(size=(n, n)), rng.normal(size=(n, m)), rng.normal(size=(p, n)),
                  rng.normal(size=(n, q)))  # fmt: skip


#: by hand: x' = -x + u + w, x_a' = -4 x_a + u_a, interface u_c = -9 (x_c - x_a) - 3 x_a
PLANT, MODEL = linear(-1, 1, 1, 1), linear(-4, 1, 1, 0)
FOLLOW = EnergyInterface([[-9.0, 6.0]], [[0.0]], 1)
BY_HAND = EnergyBound(1, 1, virtual_weight=1, feedback_bound=0.5, external=1,
                      storage=[[1.0, -1.0], [-1.0, 2.0]])  # fmt: skip


def frozen_matrix(r, L):
    """Minus the matrix of the source's eq. (16) for one feedback L, written out again."""
    c, a, b, k = r.concrete, r.abstract, r.bound, r.bound.external
    nc, na, m = c.n_x, a.n_x, a.B.shape[1]
    qc, qa = c.E.shape[1] - k, a.E.shape[1] - k
    K, G, P = r.interface.K, r.interface.G, b.storage
    A = np.block([[c.A, np.zeros((nc, na))], [np.zeros((na, nc)), a.A + a.B @ L]])
    B = np.block([[c.B, np.zeros((nc, qa))], [np.zeros((na, c.B.shape[1])), a.E[:, k:]]])
    E = np.block([[c.E[:, :k], np.zeros((nc, k))], [np.zeros((na, k)), a.E[:, :k]]])
    E[:, k:] += B @ G
    F = np.block([[c.E[:, k:], np.zeros((nc, m))], [np.zeros((na, qc)), a.B]])
    C, A = np.hstack([c.C, -a.C]), A + B @ K
    W = np.hstack([P @ E, P @ F])
    R = np.diag(np.r_[np.full(qc, b.disturbance_weight or 0.0), np.full(m, b.virtual_weight)])
    Q = b.input_matrix(k)
    low = np.block([[Q, np.zeros((2 * k, qc + m))], [np.zeros((qc + m, 2 * k)), R]])
    return np.block([[-(P @ A + A.T @ P + C.T @ C), -W], [-W.T, low]]), A


def assert_holds(r, rng, trials=20):
    """Eq. (16) for random feedbacks on the limit, and a run within the bound."""
    ma, na = r.abstract.B.shape[1], r.abstract.n_x
    for _ in range(trials):
        L = rng.normal(size=(ma, na))
        L *= np.sqrt(r.bound.feedback_bound) / np.linalg.norm(L, 2)
        S, A = frozen_matrix(r, L)
        s = 1 / np.sqrt(np.diag(S))
        assert np.linalg.eigvalsh(S * np.outer(s, s))[0] > -1e-12
        assert np.linalg.eigvals(A).real.max() < 0
    t = np.linspace(0, 4, 2001)
    k, qc = r.bound.external, r.concrete.E.shape[1] - r.bound.external

    def signal(m):
        return np.repeat(rng.normal(size=(21, m)), 100, 0)[:2001]

    x0 = (rng.normal(size=r.concrete.n_x), rng.normal(size=na))
    s = r.simulate(t, L * (1 - 1e-9), signal(ma), signal(k), signal(k), signal(qc), x0)
    assert s["energies"]["gap"] <= s["energies"]["total"]
    assert np.linalg.norm(s["y_c"] - s["y_a"], axis=1).max() <= s["energies"]["peak"]
    return s


def test_the_check_by_hand():
    """V = e^2 + x_a^2, e = x_c - x_a, with e' = -10 e - u_a + w_c and x_a' = -4 x_a + u_a."""
    assert check_energy_abstraction(PLANT, MODEL, BY_HAND, FOLLOW)
    assert check_energy_abstraction(PLANT, MODEL, BY_HAND, FOLLOW, multiplier=1.0)
    assert not check_energy_abstraction(PLANT, MODEL, BY_HAND, FOLLOW, multiplier=1e-3)
    for worse in (dict(input_weight=0.01, gap_weight=0.01), dict(virtual_weight=0.01),
                  dict(feedback_bound=20.0)):  # fmt: skip
        assert not check_energy_abstraction(PLANT, MODEL, replace(BY_HAND, **worse), FOLLOW)
    wrong = EnergyInterface(-FOLLOW.K, FOLLOW.G, 1)
    assert not check_energy_abstraction(PLANT, MODEL, BY_HAND, wrong)


def test_the_check_is_the_worst_feedback():
    """Between the largest rho that passes and the feedback that breaks the inequality there is no
    room (Petersen's lemma is exact)."""
    r = ea.EnergyAbstraction(PLANT, MODEL, BY_HAND, FOLLOW, 1.0, 0.0)
    good, bad = 0.5, 20.0
    while bad / good > 1.001:
        mid = np.sqrt(good * bad)
        ok = check_energy_abstraction(PLANT, MODEL, replace(BY_HAND, feedback_bound=mid), FOLLOW)
        good, bad = (mid, bad) if ok else (good, mid)

    def low(rho):
        gains = np.array([-1, 1]) * np.sqrt(rho)
        return min(np.linalg.eigvalsh(frozen_matrix(r, np.array([[g]]))[0])[0] for g in gains)

    assert low(good) > 0 > low(bad * 1.001)


@needs_sdp
@pytest.mark.parametrize("driven", [False, True])
def test_random_systems(driven):
    rng = np.random.default_rng(4)
    for n, p in ((3, 1), (5, 2), (4, 1)):
        c = random_system(rng, n, 2, p)
        r = energy_abstraction(c, rate=3.0, driven=driven, **WEIGHTS)
        assert r.abstract.n_x == p and r.abstract.E.shape[1] == (1 + p if driven else 1)
        assert r.interface.K.shape == (2 + p * driven, n + p)
        assert np.linalg.eigvals(r.abstract.A).real.min() >= -3.0 * (1 + 1e-5)
        np.testing.assert_allclose(r.abstract.C, np.eye(p))
        np.testing.assert_allclose(c.C @ r.info["basis"], np.eye(p), atol=1e-9)
        s = assert_holds(r, rng)
        # |u_c - G w_a|^2 <= t V(x)
        x, t = s["x"], r.info["input_gain"]
        size = np.sum((x @ r.interface.K[:2].T) ** 2, axis=1)
        V = np.einsum("ij,jk,ik->i", x, r.bound.storage, x)
        assert np.all(size <= t * V * (1 + 1e-9))


@needs_sdp
@needs_sdp
def test_larger_margins_where_the_solver_misses_the_check():
    """The solver ends on the edge of the inequality: with margins of 1e-5 and less at most 3 of
    these 12 pass the exact check (on four kinds of processor)."""
    rng = np.random.default_rng(100)
    found = 0
    for _ in range(12):
        c = random_system(rng, 10, m=3, p=3, q=2)
        try:
            energy_abstraction(c, rate=3.0, driven=True, **WEIGHTS)
        except CertificateError:
            continue
        found += 1
    assert found >= 10


@needs_sdp
def test_a_system_without_an_output_space():
    c = LinearSystem(
        [[0, 1], [-1, -1]], [[0], [1]], C=[[1, 0]], E=[[0], [1]], time=core.ContinuousTime(),
        state_space=Box([-np.inf] * 2, [np.inf] * 2), input_space=Box([-np.inf], [np.inf]),
    )  # fmt: skip
    assert c.output_space is None
    r = energy_abstraction(c, rate=3.0, **{**WEIGHTS, "virtual_weight": 9.0})
    assert r.as_abstraction().concrete.output_space is not None
    assert check_energy_abstraction(c, r.abstract, r.bound, r.interface)
    assert energy_interface(c, r.abstract, **{**WEIGHTS, "virtual_weight": 9.5}).margin > 0


@needs_sdp
def test_with_d_a_the_interface_may_do_nothing():
    """R-0164 item 7: nothing can be controlled, and still there is an abstraction with d_a."""
    c = linear(-1.0, 0.0, 1.0, 1.0)
    r = energy_abstraction(c, rate=3.0, driven=True, **WEIGHTS)
    assert not np.any(r.interface.K[0])
    with pytest.raises(CertificateError):
        energy_abstraction(c, rate=3.0, **WEIGHTS)


@needs_sdp
def test_an_interface_for_a_given_system():
    rng = np.random.default_rng(7)
    c = linear([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0, 0], [1, 0.5]])
    a = linear([[-2, 0.5], [0, -3]], np.eye(2), [[1, 0.2]], [[0], [0.1]])
    r = energy_interface(c, a, **{**WEIGHTS, "virtual_weight": 2.0})
    assert r.abstract is a and r.bound.disturbance_weight > 0
    assert_holds(r, rng)
    fixed = energy_interface(c, a, disturbance_weight=1.0, **{**WEIGHTS, "virtual_weight": 2.0})
    assert fixed.bound.disturbance_weight == 1.0
    assert_holds(fixed, rng)
    # an abstraction that an allowed feedback makes unstable has no interface
    with pytest.raises(CertificateError, match="nothing found"):
        energy_interface(c, linear(-0.5, 1, 1, 0), **WEIGHTS)


@needs_sdp
def test_an_integrator_chain_needs_a_basis_with_speed():
    """y = x_1 with x_1' = x_2: the matching state of x_a holds y = x_a and a speed."""
    c = linear([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0], [1]])
    r = energy_abstraction(c, rate=2.0, basis=[1.0, -2.0], **WEIGHTS)
    assert_holds(r, np.random.default_rng(0))
    assert r.bound.disturbance_weight is None  # the system has no d_c
    r = energy_abstraction(c, rate=2.0, B=[[0.5, 0.0]], **WEIGHTS)
    assert r.abstract.B.shape == (1, 2)
    assert_holds(r, np.random.default_rng(0))


@needs_sdp
def test_units_do_not_matter():
    c = linear([[0, 1], [-1, 0.2]], [[0], [1]], [[1, 0]], [[0, 0.3], [1, 0]])
    kw = {**WEIGHTS, "rate": 3.0, "disturbance_weight": 1.0}
    want = energy_abstraction(c, **kw).info["input_gain"]

    def same(system, factor=1.0, **changed):
        got = energy_abstraction(system, **{**kw, **changed}).info["input_gain"]
        assert got / factor == pytest.approx(want, rel=0.02)

    for s in (1e-6, 1e6):
        same(replace(c, B=s * c.B, E=s * c.E, C=c.C / s))  # all states
        D = np.array([1.0, s])  # one state
        same(replace(c, A=c.A * np.outer(D, 1 / D), B=D[:, None] * c.B, E=D[:, None] * c.E,
                     C=c.C / D))  # fmt: skip
        same(replace(c, B=c.B / s), s**2)  # u_c
        same(replace(c, E=c.E * [s, 1]), gap_weight=s**2, input_weight=s**2)  # w
        same(replace(c, E=c.E * [1, s]), disturbance_weight=s**2)  # d_c
        same(
            replace(c, C=s * c.C),
            1 / s**2,
            B=[[s]],
            feedback_bound=0.5 / s**2,
            gap_weight=s**2,
            input_weight=s**2,
            virtual_weight=s**2,
            disturbance_weight=s**2,
        )  # outputs
        # time: an energy is divided by s, a storage that bounds it as well
        same(replace(c, A=s * c.A, B=s * c.B, E=s * c.E), s, B=[[s]], rate=3.0 * s)


@needs_sdp
def test_weights_that_are_too_small():
    c = linear(1, 0.0, 1, 1)  # unstable and not controlled
    with pytest.raises(CertificateError):
        energy_abstraction(c, rate=3.0, **WEIGHTS)
    c = linear(-1, 0.0, 1, 1)  # not controlled: only a weight above that of its own answer to w
    q = 1.5  # delta (2 gamma + delta) / (gamma + delta) for 1, 1
    assert energy_abstraction(c, rate=3.0, **{**WEIGHTS, "virtual_weight": 9.0}).margin > 0
    small = {**WEIGHTS, "gap_weight": 0.9 / q, "input_weight": 0.9 / q, "virtual_weight": 1e4}
    with pytest.raises(CertificateError):
        energy_abstraction(c, rate=3.0, **small)


@needs_sdp
def test_the_record():
    r = energy_abstraction(PLANT, rate=3.0, **WEIGHTS)
    A = r.as_abstraction()
    assert A.relation.kind == "energy_abstraction" and A.relation.left == "abstract"
    assert A.guarantees[0].results == ("R-0164",) and not A.all_assumptions()
    d = A.relation.to_dict()["interface"]
    assert d["n_inputs"] == 1 and np.shape(d["K"]) == (1, 2)
    u, d_a = A.relation.interface.signals([1.0], [2.0], [3.0])
    np.testing.assert_allclose(u, r.interface.K @ [1, 2] + r.interface.G @ [3])
    assert d_a.size == 0
    with pytest.raises(ValueError, match="use signals"):
        A.relation.interface.concrete_inputs([1.0], [2.0], [3.0])
    with pytest.raises(CertificateError, match="fail the check"):
        replace(r, bound=replace(r.bound, input_weight=1e-6)).as_abstraction()


@needs_sdp
def test_the_example_of_the_source(paper):
    """Sec. VI: a (1e-4, 1e-4, 1.5)-abstraction with two states exists, and the circuit follows it
    to the target 5; with d_a the target is missed here although the numbers are the same."""
    two = paper.design(paper.two_states())
    assert two.abstract.n_x == 2 and two.concrete.n_x == 21
    e = two.bound
    assert (e.gap_weight, e.input_weight, e.feedback_bound) == (1e-4, 1e-4, 1.5)
    assert check_energy_abstraction(two.concrete, two.abstract, e, two.interface)
    f = paper.figure(two)
    assert f["y_a"] == pytest.approx(5, abs=1e-3) and f["y_c"] == pytest.approx(5, abs=0.05)
    driven = paper.design(paper.two_states(), driven=True)
    assert abs(paper.figure(driven)["y_c"]) < 1


def test_the_circuit(paper):
    """At rest 1 V at the source gives 1 V at every capacitor, and 1 A from source i passes i pairs
    of resistors (one 10 Ohm each per part) on its way to the voltage source."""
    c = paper.ladder()
    rest = -np.linalg.solve(c.A, np.column_stack([c.E[:, 0], c.B]))
    np.testing.assert_allclose(rest[:11, 0], 1)
    np.testing.assert_allclose(rest[10, 1:], 20 * np.arange(1, 11))
    assert np.linalg.eigvals(c.A).real.max() < 0


def test_two_useless_answers(paper):
    """R-0164, items 6 and 7: the definition also accepts an interface that does nothing, and an
    abstraction whose output is 0."""
    idle = paper.idle()
    assert check_energy_abstraction(idle.concrete, idle.abstract, idle.bound, idle.interface)
    assert not np.any(idle.interface.K[:10])
    runs = [paper.figure(idle, target)["y_c"] for target in (0.0, 5.0)]
    assert runs[0] == runs[1]
    # x' = -x + u + w held near 0 by u = -9 x; x_a' = -4 x_a + u_a has no output
    zero = replace(MODEL, C=np.zeros((1, 1)))
    silent = EnergyInterface([[-9.0, 0.0]], [[0.0]], 1)
    bound = EnergyBound(0.02, 0.02, virtual_weight=1, feedback_bound=0.5, external=1,
                        storage=np.diag([0.1, 0.1]))  # fmt: skip
    assert check_energy_abstraction(PLANT, zero, bound, silent)


@needs_sdp
def test_what_is_refused():
    def build(c=PLANT, **kw):
        return energy_abstraction(c, **{**WEIGHTS, "rate": 3.0, **kw})

    two = linear(-np.eye(2), np.eye(2), np.eye(2), np.ones((2, 1)))
    one = linear(-np.eye(2), np.eye(2), [[1, 0]], np.ones((2, 1)))
    for kw, message in (
        (dict(rate=0.0), "rate"),
        (dict(external=2), "at least 2 columns"),
        (dict(c=linear(-1, 1, 1, np.zeros((1, 0)))), "at least 1 columns"),
        (dict(c=replace(PLANT, time=core.DiscreteTime())), "continuous time"),
        (dict(c=replace(PLANT, input_space=Box([-1], [1]))), "any input"),
        (dict(c=two, order=1), "number of outputs"),
        (dict(c=two, basis=np.ones((3, 1))), "2 rows"),
        (dict(c=two, basis=np.ones((2, 2))), "independent"),
        (dict(c=two, basis=np.eye(2), order=1), "disagree"),
        (dict(c=one, basis=[0.0, 1.0]), "no output"),
        (dict(B=np.eye(2)), "1 rows"),
        (dict(virtual_weight=0.0), "virtual_weight"),
    ):
        with pytest.raises(ValueError, match=message):
            build(**kw)
    with pytest.raises(ValueError, match="needs virtual_weight"):
        check_energy_abstraction(PLANT, MODEL, replace(BY_HAND, virtual_weight=None), FOLLOW)
    with pytest.raises(ValueError, match="must have 1 rows"):
        check_energy_abstraction(PLANT, MODEL, BY_HAND, EnergyInterface([[1.0]], [[0.0]], 1))
    with pytest.raises(ValueError, match="multiplier"):
        check_energy_abstraction(PLANT, MODEL, BY_HAND, FOLLOW, multiplier=0.0)
    for args, message in (
        (([[1.0]], [[0.0], [1.0]], 1), "as many rows"),
        (([[np.nan]], [[0.0]], 1), "finite"),
        (([[1.0]], [[0.0]], 2), "n_inputs"),
    ):
        with pytest.raises(ValueError, match=message):
            EnergyInterface(*args)
    r = ea.EnergyAbstraction(PLANT, MODEL, BY_HAND, FOLLOW, 1.0, 0.0)
    t = np.linspace(0, 1, 11)
    for kw, message in (
        (dict(times=t, L=[[2.0]]), "feedback is larger"),
        (dict(times=t**2, L=[[0.1]]), "evenly"),
        (dict(times=t, L=[[0.1]], v_a=t[:3]), "one row per instant"),
        (dict(times=t, L=[[0.1]], x0=([1.0], [1.0, 2.0])), "pair of states"),
    ):
        with pytest.raises(ValueError, match=message):
            r.simulate(**kw)
