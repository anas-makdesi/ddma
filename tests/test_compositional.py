"""Tests of ddma.methods.compositional (Zamani and Arcak 2018) and its harness method."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.benchmarks import consensus_network as cn  # noqa: E402
from ddma.methods.compositional import (  # noqa: E402
    LinearSubsystem,
    abstract_coupling,
    abstract_subsystem,
    compose,
    interconnect,
    simulate,
    storage_function,
)
from ddma.numerics.certificates import CertificateError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _integrators(k=3, i=0, B=None, A=None):
    C1 = np.zeros((1, k))
    C1[0, i] = 1.0
    A = np.zeros((k, k)) if A is None else A
    B = np.eye(k) if B is None else B
    return LinearSubsystem(A, B, C1, np.eye(k), np.eye(k))


def _pair(s, lam=1.0, kappa=None, X22=None, K=None, P=None, B_hat=None):
    k = s.n
    one = np.ones((k, 1)) if P is None else P
    a, Q = abstract_subsystem(s, one, H=one, Z=np.eye(k), W_hat=one, B_hat=B_hat)
    return storage_function(
        s, a, one, Mhat=np.eye(k), K=-lam * np.eye(k) if K is None else K,
        kappa=2 * lam if kappa is None else kappa, Z=np.eye(k), W=np.eye(k), W_hat=one,
        H=one, X11=np.zeros((k, k)), X12=np.eye(k),
        X22=np.zeros((k, k)) if X22 is None else X22, Q=Q,
    )  # fmt: skip


def _section6(n=9, lam=1.0):
    return [_pair(_integrators(3, i if n == 9 else 0), lam) for i in range(n // 3)]


def test_section6_storage_functions_and_constants():
    pairs = _section6()
    for f in pairs:
        assert np.allclose(f.interface.R, 1.0)  # (5.15): R_i = 1_{n_i}
        assert f.rate == 2.0 and f.input_coeff == 0.0 and f.alpha_coeff == 1.0
        assert np.allclose(f.abstract.A, 0) and np.allclose(f.abstract.D, 1)
        assert max(f.residuals.values()) < 1e-12


def test_section6_composition_and_bound():
    net = compose(_section6(), -cn.laplacian())
    assert np.allclose(net.coupling_hat, [[-6, 3, 3], [3, -6, 3], [3, 3, -6]])
    assert net.margin <= 1e-12 and net.how == "ones"
    assert np.allclose(net.concrete.A, -cn.laplacian())
    assert net.output_bound(20.0) == 0.0  # rho_ext = 0 and V(0) = 0
    ab = net.as_abstraction(20.0)
    g = ab.guarantees[0]
    assert g.status == "published" and "R-0046" in g.results
    x_hat0 = np.array([1.0, 2.0, 3.0])
    run = simulate(net, np.repeat(x_hat0, 3), x_hat0, lambda t, z: np.array([1.0, -1, 0]), 1.0,
                   n_eval=101)  # fmt: skip
    assert np.max(np.abs(run["y"] - run["y_hat"])) < 1e-8


@pytest.mark.parametrize("n", [9, 30, 90])
def test_scale_free_dissipativity_condition(n):
    net = compose(_section6(n), -cn.laplacian(n), search="none")
    assert net.margin <= 1e-12


def test_bound_with_input_mismatch_holds_along_runs():
    # B = e1 cannot reproduce P B_hat: rho > 0, eta = (kappa - pi) s
    B = np.zeros((3, 1))
    B[0, 0] = 1.0
    subs = [_integrators(3, i, B=B, A=-np.eye(3)) for i in range(2)]
    pairs = [_pair(s, lam=0.0, kappa=2.0, K=np.zeros((1, 3))) for s in subs]
    assert pairs[0].input_coeff > 0 and pairs[0].rate == pytest.approx(1.0)
    L = 6 * np.eye(6) - np.ones((6, 6))
    net = compose(pairs, -L)
    rng = np.random.default_rng(0)
    x_hat0 = np.array([0.5, -0.5])
    x0 = np.repeat(x_hat0, 3) + 0.2 * rng.normal(size=6)
    v0 = net.value(x0, x_hat0)
    nu = 1.0
    run = simulate(net, x0, x_hat0, lambda t, z: np.array([np.sin(3 * t), np.cos(2 * t)]), 4.0,
                   n_eval=201)  # fmt: skip
    err = np.linalg.norm(run["y"] - run["y_hat"], axis=1)
    bound = np.array([net.output_bound(nu, v0, t) for t in run["t"]])
    assert np.all(err <= bound + 1e-9)
    assert np.all(err <= net.output_bound(nu, v0) + 1e-9)
    assert np.all(run["V"] <= net.level(nu, v0) * (1 + 1e-9))


def test_storage_function_rejects_bad_certificates():
    s = _integrators()
    with pytest.raises(CertificateError):  # A + BK not decaying fast enough for kappa
        _pair(s, lam=1.0, kappa=3.0)
    with pytest.raises(CertificateError):  # X22 must be <= 0
        _pair(s, X22=np.eye(3))
    with pytest.raises(CertificateError):  # kappa must be positive
        _pair(s, lam=0.0)
    a, _ = abstract_subsystem(s, np.ones((3, 1)), np.ones((3, 1)), np.eye(3), np.ones((3, 1)))
    with pytest.raises(CertificateError):  # (5.8b) fails for a wrong P
        storage_function(
            s, a, 2 * np.ones((3, 1)), Mhat=np.eye(3), K=-np.eye(3), kappa=2.0, Z=np.eye(3),
            W=np.eye(3), W_hat=np.ones((3, 1)), H=np.ones((3, 1)), X11=np.zeros((3, 3)),
            X12=np.eye(3), X22=np.zeros((3, 3)),
        )  # fmt: skip


def test_abstract_subsystem_needs_the_geometric_conditions():
    A = np.diag([0.0, 1.0, 2.0])  # im(A 1) not in im 1 + im B for B = e1
    s = LinearSubsystem(A, np.array([[1.0], [0.0], [0.0]]), np.eye(3)[:1], np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="Lemma 5.10"):
        abstract_subsystem(s, np.ones((3, 1)), np.ones((3, 1)), np.eye(3), np.ones((3, 1)))


def test_compose_requires_positive_mu_and_the_conditions():
    pairs = _section6()
    with pytest.raises(ValueError, match="positive"):
        compose(pairs, -cn.laplacian(), mu=[1.0, 0.0, 1.0])
    with pytest.raises(CertificateError, match=r"\(4.1\)"):  # positive feedback: 2L >= 0
        compose(pairs, cn.laplacian(), search="none")
    M = -cn.laplacian()
    M[0, 4] += 0.5  # not an equitable partition any more
    with pytest.raises(ValueError, match=r"\(4.2\)"):
        abstract_coupling(pairs, M)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_compose_finds_weights_by_sdp():
    pytest.importorskip("cvxpy")
    from ddma.numerics.certificates import sdp_available

    if not sdp_available():
        pytest.skip("no SDP solver")
    # one subsystem with its supply scaled: mu = 1 fails, mu = (2, 1, 1)-like weights pass
    pairs = _section6()
    p0 = pairs[0]
    scaled = type(p0)(**{**p0.__dict__, "X": 0.5 * p0.X})
    pairs = [scaled] + pairs[1:]
    net = compose(pairs, -cn.laplacian())
    assert net.how == "sdp" and net.margin <= 1e-9 and np.all(net.mu > 0)
    assert net.mu[0] == pytest.approx(2 * net.mu[1], rel=1e-3)


def test_interconnect_shapes():
    subs = [_integrators(3, i) for i in range(3)]
    sys_ = interconnect(subs, -cn.laplacian())
    assert sys_.A.shape == (9, 9) and sys_.C.shape == (3, 9)
    with pytest.raises(ValueError):
        interconnect(subs, np.eye(4))


def test_benchmark_entry():
    from ddma import benchmarks

    b = benchmarks.get("consensus_network_zamani")
    assert b.system.n_x == 9 and "network" in b.setup
    assert b.spec.kind == "reach_avoid"
    assert np.allclose(b.system.C @ np.repeat([1.0, 2.0, 3.0], 3), [1.0, 2.0, 3.0])


def test_harness_method_wins_and_is_sound():
    from ddma.comparison import run_method

    r = run_method("ddma.compositional.aggregation.reach", "consensus_network_zamani")
    assert r.status == "ok", r.message
    m = r.metrics
    assert m["initial_states_won"] == 1.0
    assert m["reach_violation_rate"] == 0.0
    assert m["abstract_dimension"] == 3


def test_harness_method_needs_a_network():
    from ddma.benchmarks import get
    from ddma.catalogue import get_method
    from ddma.comparison import run_method, sampled_entry
    from ddma.comparison._core import MethodView

    name = "ddma.compositional.aggregation.reach"
    view = MethodView(sampled_entry(get("vehicle_reach_course")), "model")
    assert "network" in get_method(name).applies(view)
    # the harness refuses the entry earlier: the method's scope has no disturbance (FP-8)
    r = run_method(name, "vehicle_reach_course")
    assert r.status == "not_applicable" and r.message.startswith("scope: ")


@pytest.fixture
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("tcns2018_zamani")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def test_reproduction_items_1_to_3(repro, capsys):
    pairs = repro.item1()
    net = repro.item2(pairs)
    repro.item3(net)
    out = capsys.readouterr().out
    assert "M_hat from (4.2) = [[-6.0, 3.0, 3.0]" in out
    assert out.count("(4.1) holds (relative eigenvalue <= 1e-12: True)") == 3
    assert "below 1e-9: True" in out and "along the run: True" in out


def test_controller_checks_the_deviation_only_at_the_start():
    """With beta > 1 a later deviation may give beta ||e_k|| > delta: the controller still
    acts wherever the abstract state is winning (review finding)."""
    from ddma.methods.compositional_recipe import AggregationReach

    class _Win:
        def __call__(self, z):
            return np.zeros(1)

    P = np.array([[1.0], [1.0]])
    Pi = np.linalg.pinv(P)
    a = AggregationReach.__new__(AggregationReach)
    a.P, a.Pi, a.K, a.R = P, Pi, -np.eye(2), np.ones((2, 1))
    a.beta, a.delta, a.ctrl = 1.5, 0.1, _Win()

    class _Cells:
        def contains(self, z):
            return np.ones(len(z), bool)

    a.cells = _Cells()
    x = np.array([1.04, 0.96])  # ||e|| = 0.0566, beta ||e|| = 0.085 <= delta
    assert a.contains(x)[0]
    x1 = np.array([1.05, 0.95])  # ||e|| = 0.0707 <= beta ||e_0||, beta ||e|| = 0.106 > delta
    assert not a.contains(x1)[0]
    assert a.safe_input(x1) is not None


def test_abstract_coupling_rejects_a_small_non_solution():
    """A non-equitable coupling scaled down is still rejected (residual against the
    right-hand side, review finding)."""
    import ddma.methods.compositional as co

    pairs = _section6()
    M = -cn.laplacian()
    M[0, 4] += 1.0
    with pytest.raises(ValueError):
        co.abstract_coupling(pairs, 1e-9 * M)


def test_harness_record_is_the_projection_step_and_the_grid():
    """The record: (1) the sampled abstract network alternatingly simulated by the entry
    under the aggregation interface (R-0053): on related pairs, Pi x' is the abstract
    successor, the deviation measure phi does not grow, the input stays in U and outputs are
    within delta; (2) the grid's feedback refinement of the sampled abstract network."""
    import ddma.comparison as cmp
    from ddma import benchmarks
    from ddma.comparison._core import Context, _run_method, default_budget
    from ddma.core import summarize_record

    b = cmp.sampled_entry(benchmarks.get("consensus_network_zamani"))
    _, out = _run_method(
        cmp.get_method("ddma.compositional.aggregation.reach"), Context(b, default_budget(b.id)),
        True,
    )  # fmt: skip
    rec = out.record() if callable(out.record) else out.record
    s = summarize_record(rec)
    assert s.relations == ("alternating_simulation", "feedback_refinement")
    step1, step2 = rec
    assert step1.guarantees[0].status == "new_unproven"
    assert step1.guarantees[0].results == ("R-0053",)
    wit, itf = step1.relation.witness, step1.relation.interface
    delta = float(step1.relation.precision.epsilon)
    net, sysm = step1.abstract, step1.concrete
    U = b.sets["U"]
    pts = net.input_space.points
    rng = np.random.default_rng(0)
    n = sysm.n_x
    for _ in range(200):
        z = rng.uniform(-2, 2, net.n_x)
        e = rng.standard_normal(n)
        e -= wit.P @ (wit.Pi @ e)  # a deviation orthogonal to the aggregation
        e *= rng.random() * delta / wit.phi(e)[0]
        x = wit.P @ z + e
        assert wit.contains(x, z)
        uh = pts[rng.integers(len(pts))]
        u = itf.concrete_inputs(x, z, uh)
        assert np.all(U.contains(u[None, :]))
        x1 = sysm.step(x, u)
        z1 = net.step(z, uh)
        assert wit.contains(x1, z1)
        assert step1.relation.output_match.matches(x1, net.output(z1[None, :])[0],
                                                   step1.relation.precision)  # fmt: skip
    assert step2.concrete.state_space is not None
    # every abstract initial state z0 has the related concrete x0 = P z0 (Def. 9.6,
    # condition 1): the concrete initial set is all of R^n (review m1, m8)
    init = step1.concrete.initial
    assert np.all(np.isneginf(init.lo)) and np.all(np.isposinf(init.hi))
    # the floating-point checks of (S1)-(S4) are an uncertified assumption (review m4, m5)
    names = {a.name: a for a in step1.guarantees[0].assumptions}
    assert not names["sampled_identities"].certified and names["exact_linear_model"].certified
    assert step1.guarantees[0].conditional()
    # the run's own guarantee rests on that step too: new and conditional (F-94)
    g = out.result.guarantee
    assert g.status == "new_unproven" and g.conditional()
    assert step1.guarantees[0] in g.depends_on  # one shared guarantee of the step
    assert out.guarantee.unproven and out.guarantee.conditional
    assert "R-0053" in out.guarantee.results
