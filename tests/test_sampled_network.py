"""Symbolic models of the agents of an unknown network (Samari, Nejati, Lavaei 2026; R-0161)."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks
from ddma.benchmarks.ring_samari import agent, coupling, coupling_range, ring
from ddma.core import Box, UnknownSystem, finest_parts, split_system
from ddma.methods.sampled_network import (
    NetworkModel,
    build_agent_model,
    build_network_model,
    constant_certificate,
    coupling_floor,
    least_source_precision,
    source_precision,
    source_program,
)

ROOT = Path(__file__).resolve().parent.parent
X1 = Box([-0.25], [0.25])
W1 = Box(*([v] for v in coupling_range()))
U1 = np.arange(-2, 2.1, 0.5)[:, None]
A2 = np.array([[0.6, 0.2], [-0.1, 0.5]])
B2 = np.array([0.0, 0.05])


def step2(x, u, w):
    return x @ A2.T + u + w * B2


@pytest.fixture(scope="module")
def scalar():
    return build_agent_model(agent, X1, W1, U1, 40, [[0.66]], [[1.0]])


@pytest.fixture(scope="module")
def planar():
    U = np.array([[0.0, 0.0], [0.1, 0.1], [-0.1, 0.0]])
    return build_agent_model(
        step2, Box([-1, -1], [1, 1]), Box([-1], [1]), U, (20, 16), np.abs(A2), B2[:, None]
    )


def _p_norm(d, P):
    return np.sqrt(np.einsum("...i,ij,...j->...", d, P, d))


@pytest.mark.parametrize("which", ["scalar", "planar"])
def test_relation_is_kept_by_random_steps(which, request):
    """Related pairs, any coupling value: the successors are related again; extreme pairs too."""
    m = request.getfixturevalue(which)
    f = agent if which == "scalar" else step2
    rng = np.random.default_rng(0)
    n, k = m.points.shape[1], 200_000
    q, p = rng.integers(m.n_states, size=k), rng.integers(m.n_inputs, size=k)
    d = rng.normal(size=(k, n))
    r = np.where(rng.random(k) < 0.5, 1.0, rng.random(k)) * m.level
    x = m.points[q] + d * (r / _p_norm(d, m.P))[:, None]
    w = np.where(rng.random((k, 1)) < 0.5, rng.integers(2, size=(k, 1)), rng.random((k, 1)))
    w = m.couplings.lo + w * (np.asarray(m.couplings.hi) - m.couplings.lo)
    s = m.successor[q, p]
    ok = np.all((x >= m.domain.lo) & (x <= m.domain.hi), axis=1) & (s >= 0)
    assert ok.sum() > 10_000
    after = _p_norm(f(x[ok], m.inputs[p[ok]], w[ok]) - m.points[s[ok]], m.P)
    assert after.max() <= m.level
    assert after.max() >= 0.6 * m.level  # the level is not much larger than needed


def test_level_covers_the_cells_and_the_precision_is_euclidean(planar):
    half = np.array([1 / 20, 1 / 16])
    corners = np.array([[1, 1], [1, -1]]) * half
    assert _p_norm(corners, planar.P).max() <= planar.level
    rng = np.random.default_rng(1)
    d = rng.normal(size=(5000, 2))
    d *= (planar.level / _p_norm(d, planar.P))[:, None]
    assert np.linalg.norm(d, axis=1).max() <= planar.eps * (1 + 1e-12)
    assert np.all(np.abs(d).max(axis=0) <= planar.halfwidths * (1 + 1e-12))
    assert planar.eps == pytest.approx(min(planar.tried))
    assert planar.informative


def test_successors_are_the_cells_of_the_centres(scalar):
    c = scalar.points[:, 0]
    assert scalar.w_hat[0] == pytest.approx(sum(coupling_range()) / 2)
    for p, u in enumerate(U1[:, 0]):
        y = agent(c, u, scalar.w_hat[0])
        s = scalar.successor[:, p]
        inside = np.abs(y) <= 0.25
        assert np.array_equal(s >= 0, inside)
        assert np.all(np.abs(y[inside] - c[s[inside]]) <= 0.25 / 40 + 1e-12)
    assert scalar.n_simulations == (3 * 40 * 5 + 40) * 9


def test_known_linear_agent_reaches_the_formula():
    """x+ = a x + w with a fine grid: the precision tends to the floor (R-0161, item 5)."""
    a, b = 0.5, 0.2
    kw = dict(samples=5, coupling_samples=201)
    m = build_agent_model(
        lambda x, u, w: a * x + b * w, Box([-1], [1]), Box([-1], [1]), [[0.0]], 2000, [[a]], [[b]],
        **kw,
    )  # fmt: skip
    floor = coupling_floor(a, b, 1.0)
    assert floor == pytest.approx(0.4)
    assert floor < m.eps < 1.02 * floor
    # the two runs behind the floor
    x = np.zeros(2)
    for _ in range(80):
        x = a * x + b * np.array([-1.0, 1.0])
    assert (x[1] - x[0]) / 2 == pytest.approx(floor)


def test_an_agent_without_neighbours_or_inputs():
    """W without an axis and inputs without a column (a group of states no input acts on)."""
    m = build_agent_model(
        lambda x, u, w: 0.5 * x, Box([-1], [1]), Box([], []), np.empty((1, 0)), 100, [[0.5]],
        np.empty((1, 0)),
    )  # fmt: skip
    assert m.n_coupling_samples == 1 and m.eps < 0.05
    ctrl = NetworkModel((m, m)).safety()
    x = np.array([[0.5, -0.5]])
    assert ctrl.contains(x)[0] and ctrl(x).shape == (1, 0)


def test_an_agent_that_does_not_forget_gives_no_controller():
    """The vehicles of the source (Sec. VII-B): an error in the second state is never reduced."""
    A = np.array([[1.0, -1.0], [0.0, 1.0]])
    m = build_agent_model(
        lambda x, u, w: x @ A.T + u + np.hstack([0.005 * w, 0 * w]),
        Box([0, -0.15], [1, 0.55]), Box([-0.15], [0.55]), np.array([[0.0, 0.0], [0.2, 0.0]]),
        (10, 7), np.abs(A), [[0.005], [0.0]], samples=2, coupling_samples=2,
    )  # fmt: skip
    assert not m.informative
    ctrl = NetworkModel((m,)).safety()
    assert ctrl.n_winning == 0
    assert not ctrl.contains(np.array([[0.5, 0.2]]))[0]


def test_network_of_a_thousand_agents_in_closed_loop(scalar):
    net = NetworkModel((scalar,), np.zeros(1000, int))
    assert net.n_agents == 1000 and net.eps_agent == scalar.eps
    assert net.eps == pytest.approx(np.sqrt(1000) * scalar.eps)
    ctrl = net.safety()
    x = np.random.default_rng(0).uniform(-0.23, 0.23, (3, 1000))
    assert ctrl.contains(x).all()
    for _ in range(30):
        x = ring(x, ctrl(x))
        assert np.abs(x).max() <= 0.25 and ctrl.contains(x).all()
    x[0, 7] = 0.3  # one agent outside: nothing is claimed for the network
    assert list(ctrl.contains(x)) == [False, True, True]
    assert np.isnan(ctrl.safe_input(x)[0]).all()
    names = [a.name for a in ctrl.guarantee.assumptions]
    assert "couplings" in names and ctrl.guarantee.status == "new_unproven"
    with pytest.raises(ValueError, match="agent by agent"):
        net.guarantee()
    assert ctrl.contains(np.empty((0, 1000))).shape == (0,)
    assert ctrl(np.empty((0, 1000))).shape == (0, 1000)
    with pytest.raises(ValueError, match="1000 states"):
        ctrl.contains(np.zeros((1, 1001)))


def test_safe_box_smaller_than_the_domain(scalar):
    net = NetworkModel((scalar,), np.array([0, 0]))
    ctrl = net.safety(Box([-0.2, -0.25], [0.2, 0.25]))
    assert len(ctrl.controllers) == 2
    x = np.random.default_rng(0).uniform(-0.25, 0.25, (20_000, 2))
    x = x[ctrl.contains(x)]
    assert len(x) > 5000 and np.abs(x[:, 0]).max() <= 0.2
    for _ in range(30):
        x = ring(x, ctrl(x))
        assert np.abs(x[:, 0]).max() <= 0.2 and np.abs(x[:, 1]).max() <= 0.25


def test_order_of_states_and_inputs(scalar, planar):
    """Agents that own scattered coordinates give the same answers as the plain order."""
    plain = NetworkModel((planar, scalar))
    mixed = NetworkModel((planar, scalar), state_index=([2, 0], [1]), input_index=([1, 0], [2]))
    a, b = plain.safety(), mixed.safety()
    x = np.random.default_rng(0).uniform([-1, -1, -0.25], [1, 1, 0.25], (500, 3))
    y = np.empty_like(x)
    y[:, [2, 0, 1]] = x
    assert np.array_equal(a.contains(x), b.contains(y)) and a.contains(x).any()
    u, v = a(x), b(y)
    assert np.array_equal(u, v[:, [1, 0, 2]], equal_nan=True)
    assert np.array_equal(mixed.domain.hi, [1, 0.25, 1])


def test_records(scalar, planar):
    rec = scalar.as_abstraction(UnknownSystem(X1, Box([-2], [2]), disturbance=W1))
    assert rec.relation.kind == "alternating_simulation"
    coarse = build_agent_model(agent, X1, W1, U1[2:7], 8, [[0.66]], [[1.0]])
    net = NetworkModel((coarse,), np.array([0, 0]))
    pts, U, succ, eps = net._product(1e6)
    assert pts.shape == (64, 2) and U.shape == (25, 2) and succ.shape == (64, 25)
    # two agents: each is both neighbours of the other
    ok = succ >= 0
    q, p = np.nonzero(ok)
    y = ring(pts[q], U[p])
    assert np.all(np.abs(y - pts[succ[q, p]]) <= eps)
    rec = net.as_abstraction(UnknownSystem(net.domain, Box([-2, -2], [2, 2])))
    assert pickle.loads(pickle.dumps(rec)).abstract is not None
    assert scalar.guarantee.status == net.guarantee().status == "new_unproven"
    with pytest.raises(ValueError, match="more than max_states"):
        net.relation(100)
    fine = NetworkModel((scalar,), np.array([0, 0]))
    assert fine.as_abstraction(UnknownSystem(net.domain, Box([-2, -2], [2, 2])), 2e5) is not None
    with pytest.raises(ValueError, match="more than max_states"):
        fine.as_abstraction(UnknownSystem(net.domain, Box([-2, -2], [2, 2])), 1e5)
    assert rec.abstract is not None and "R-0161" in rec.guarantees[0].results
    with pytest.raises(ValueError, match="one state each"):
        NetworkModel((planar,)).relation()
    with pytest.raises(ValueError, match="agent by agent"):
        NetworkModel((scalar,), np.zeros(9, int)).relation()


def test_input_checks():
    good = dict(step=agent, X=X1, W=W1, inputs=U1, cells=5, L_x=[[0.66]], L_w=[[1.0]])
    for change, match in (
        (dict(X=Box([0.0], [0.0])), "interior"),
        (dict(X=Box([-np.inf], [0.0])), "bounded"),
        (dict(L_x=[[-1.0]]), "non-negative"),
        (dict(L_w=[1.0]), "shape"),
        (dict(inputs=np.zeros(3)), "one row per input"),
        (dict(inputs=np.zeros((0, 1))), "one row per input"),
        (dict(w_hat=[1.0]), "point of W"),
        (dict(max_values=10), "max_values"),
        (dict(shapes=[[[-1.0]]]), "positive definite"),
        (dict(step=lambda x, u, w: x + 10), "leaves X"),
        (dict(step=lambda x, u, w: x * np.nan), "finite"),
    ):
        with pytest.raises(ValueError, match=match):
            build_agent_model(**{**good, **change})
    m = build_agent_model(**good)
    for bad in (
        dict(models=()),
        dict(models=(m,), which=np.array([1])),
        dict(models=(m,), which=np.array([0.0])),
        dict(models=(m, m), state_index=([0], [0])),
    ):
        with pytest.raises(ValueError):
            NetworkModel(**bad)


# ----------------------------------------------------------------- the source's formulas


def test_constant_function_meets_the_condition_of_the_source():
    """R-0161, item 1, on an agent that does not even contract: x+ = 3 x + u + w, cut to X."""
    D, sigma, gamma = 1.0, 0.05, 0.985
    c = constant_certificate(D, sigma, gamma)
    rng = np.random.default_rng(0)
    d = rng.uniform(-D, D, 1000)
    V = np.full(1000, c["c"])
    assert np.all(-V <= c["mu"]) and np.all(c["alpha"] * d**2 - V <= c["mu"] + 1e-12)
    assert c["c"] - gamma * c["c"] - c["psi"] <= c["mu"] + 1e-12  # (14c), for any successor
    slope = np.abs(2 * c["alpha"] * d).max()
    assert slope <= c["lipschitz"]
    assert c["mu"] + c["varpi"] + c["lipschitz"] * sigma <= 1e-12  # (16)
    assert c["epsilon"] >= D
    for bad in ((0, 0.1, 0.5), (1, -1, 0.5), (1, 0.1, 1.0)):
        with pytest.raises(ValueError):
            constant_certificate(*bad)


def test_source_program_has_no_minimum_without_bounds():
    rng = np.random.default_rng(0)
    d, dn, dw = rng.uniform(-1, 1, (3, 200, 1))
    terms = [(0, 4), (0, 2)]
    assert source_program(d, 0.5 * d, dw, terms, 0.9) is None
    r = source_program(d, dn, dw, terms, 0.9, coef_bound=5.0)
    V = r["q"][0] * d**4 + r["q"][1] * d**2 + r["constant"]
    Vn = r["q"][0] * dn**4 + r["q"][1] * dn**2 + r["constant"]
    tol = 1e-7
    assert np.all(-V <= r["mu"] + tol) and np.all(d**2 - V <= r["mu"] + tol)
    assert np.all(Vn - 0.9 * V - r["rho"] * dw**2 - r["psi"] <= r["mu"] + tol)
    assert np.all(r["rho"] * dw**2 <= r["varpi"] + tol)
    assert r["epsilon"] == pytest.approx(source_precision(1.0, 0.9, r["psi"]))


def test_precision_formulas():
    assert source_precision(4.0, 0.5, 2.0) == pytest.approx(1.0)
    assert least_source_precision(1.0, 1.0, -0.5, 1.0, 0.5, agents=4) == pytest.approx(
        np.sqrt(4 * 1.0 / 0.5)
    )
    assert least_source_precision(0.0, 1.0, 0.0, 1.0, 0.5) == 0.0
    with pytest.raises(ValueError):
        source_precision(1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        coupling_floor(1.0, 1.0, 1.0)


# ----------------------------------------------------------------- benchmark and recipe


def test_coupling_range_is_tight():
    s = np.linspace(-0.25, 0.25, 501)
    g = coupling(*np.meshgrid(s, s))
    lo, hi = coupling_range()
    assert g.min() == pytest.approx(lo, abs=1e-15) and g.max() == pytest.approx(hi, abs=1e-15)


def test_agents_of_the_ring():
    from ddma.catalogue._knowledge import knowledge

    b = benchmarks.get("nonlinear_ring_samari")
    k = knowledge(b)
    J = np.maximum(np.abs(k.J_lo), np.abs(k.J_hi))
    assert finest_parts(J) == (tuple((i,) for i in range(10)),) * 2
    net = split_system(b.system, depends=J)
    assert net.neighbours[0] == (1, 9) and net.neighbours[4] == (3, 5)


def test_neighbours_of_interleaved_agents_keep_their_order(monkeypatch):
    """Agents (0, 2), (1,), (3,): agent (3,) reads 1 and 2, and the Lipschitz matrix has the
    columns in the order of its signal."""
    from types import SimpleNamespace

    from ddma.methods import sampled_network_recipe as recipe

    J = np.zeros((4, 7))
    J[:, :4] = 0.5 * np.eye(4)
    J[3, 1], J[3, 2] = 0.3, 0.0001
    J[0, 4] = J[2, 4] = J[1, 5] = J[3, 6] = 1
    X, U = Box([-1, -4, -0.1, -4], [1, 4, 0.1, 4]), Box([-1] * 3, [1] * 3)
    seen = {}

    def stop(net, inputs, cells, L_x, L_w, **kw):
        seen.update(net=net, L_w=L_w)
        raise ValueError("stop")

    monkeypatch.setattr(recipe, "build_network_model", stop)
    monkeypatch.setattr(recipe, "knowledge", lambda v: SimpleNamespace(J_lo=-J, J_hi=J))
    view = SimpleNamespace(
        sets={"X": X, "U": U}, n_x=4, simulate=lambda x, u: x @ J[:, :4].T + u @ J[:, 4:].T
    )
    ctx = SimpleNamespace(
        budget=SimpleNamespace(options={}, cells=5), fit_design=lambda cost, designs: designs[0]
    )
    with pytest.raises(recipe.NotApplicable, match="stop"):
        recipe._safety(view, ctx)
    assert [s.tolist() for s in seen["net"].state_index] == [[0, 2], [1], [3]]
    assert seen["L_w"][2].tolist() == [[0.3, 0.0001]]
    assert seen["net"].components[2].disturbance.support.box_hull().hi.tolist() == [4, 0.1]


def test_models_read_from_a_network():
    """The same models as from the agents one by one; equal agents share one."""
    from ddma.core import DiscreteTimeSystem, LinearCoupling, interconnect

    X, W, U = Box([-1, -1], [1, 1]), Box([-0.1], [0.1]), np.linspace(-0.2, 0.2, 3)[:, None]
    part = DiscreteTimeSystem(step2, X, Box([-0.2], [0.2]), disturbance=W)
    F = LinearCoupling([[0.0, 0.0, 0.1, 0.0], [0.1, 0.0, 0.0, 0.0]])
    net = interconnect([part, part], disturbance_coupling=F, reads="state")
    L = [np.abs(A2)] * 2, [np.abs(B2)[:, None]] * 2
    got = build_network_model(net, [U, U], 8, *L)
    one = build_agent_model(step2, X, W, U, 8, L[0][0], L[1][0])
    assert len(got.models) == 1 and got.which.tolist() == [0, 0] and got.n_agents == 2
    assert np.array_equal(got.models[0].successor, one.successor)
    assert got.eps_agent == one.eps
    assert len(build_network_model(net, [U, U[:2]], 8, *L).models) == 2
    with pytest.raises(ValueError, match="one entry per part"):
        build_network_model(net, [U], 8, *L)
    free = DiscreteTimeSystem(step2, X, Box([-0.2], [0.2]), n_w=1)
    net = interconnect([free, free], disturbance_coupling=F, reads="state")
    with pytest.raises(ValueError, match="needs a set"):
        build_network_model(net, [U, U], 8, *L)
    for F_u in (-np.eye(2), np.eye(2)[::-1]):
        net = interconnect(
            [part, part], disturbance_coupling=F, reads="state", input_index=[(0,), (1,)],
            input_coupling=LinearCoupling(None, F_u), input_space=Box([-0.2] * 2, [0.2] * 2),
        )  # fmt: skip
        with pytest.raises(ValueError, match="unchanged"):
            build_network_model(net, [U, U], 8, *L)


def test_reproduction_script_prints_the_expected_numbers():
    out = subprocess.run(
        [sys.executable, str(ROOT / "reproductions" / "tac2026_samari.py")],
        capture_output=True, text=True, check=True, timeout=300,
    ).stdout  # fmt: skip
    assert out == (ROOT / "reproductions" / "expected" / "tac2026_samari.txt").read_text()
