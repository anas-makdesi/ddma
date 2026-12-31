"""Networks of finite abstractions with a small-gain condition (Swikir and Zamani 2019)."""

import itertools

import numpy as np
import pytest

from ddma.benchmarks import circular_rooms as cr
from ddma.core import Box, DiscreteTimeSystem, FiniteSet, LinearSystem, interconnect, split_system
from ddma.methods import small_gain as sg
from ddma.numerics.certificates import CertificateError

RNG = np.random.default_rng


def rooms(n=3, **kw):
    s = cr.rooms(n, **kw)
    return s, (lambda x, u: s.step(x, u, None)), cr.jacobian_bounds(s.state_space)


def wired(f, lo, hi, X, U):
    """The system x+ = f(x, u) as a network, taken apart by its derivative bounds."""
    system = DiscreteTimeSystem(lambda x, u, w: f(x, u), X, U)
    return split_system(system, depends=np.maximum(np.abs(lo), np.abs(hi)))


def safety(f, lo, hi, X, U, *args, **kw):
    return sg.network_safety(wired(f, lo, hi, X, U), lo, hi, X, U, *args, **kw)


def ring(n):
    return [((i - 1) % n, (i + 1) % n) for i in range(n)]


# ------------------------------------------------------------------------------ gains


def test_power_gain_composes_and_inverts():
    f, g, s = sg.PowerGain(2.0, 0.5), sg.PowerGain(3.0, 2.0), np.array([0.0, 0.3, 7.0])
    assert np.allclose(f.after(g)(s), f(g(s)))
    assert np.allclose(f.inverse()(f(s)), s)
    with pytest.raises(ValueError):
        sg.PowerGain(0.0).inverse()
    for bad in ((-1.0, 1.0), (1.0, 0.0), (np.inf, 1.0)):
        with pytest.raises(ValueError):
            sg.PowerGain(*bad)


def test_max_form_dominates_the_sum_form():
    rng = RNG(0)
    for _ in range(300):
        k, g, o = rng.uniform(0.05, 1), rng.uniform(0, 3), rng.uniform(0, 1)
        lam, psi = rng.uniform(0.01, 5), rng.uniform(0.01, 0.99)
        f = sg.max_form(k, g, o, lam=lam, psi=psi)
        V, r = rng.uniform(0, 10), rng.uniform(0, 10)
        assert (1 - k) * V + g * r + o <= max(f.sigma(V), f.rho_int(r), f.eps) + 1e-9


def brute_cycle(L):
    n, best = len(L), 0.0
    for k in range(1, n + 1):
        for c in itertools.permutations(range(n), k):
            p = np.prod([L[c[i], c[(i + 1) % k]] for i in range(k)])
            best = max(best, p ** (1 / k))
    return best


def test_worst_cycle_is_the_largest_mean_of_all_cycles():
    rng = RNG(1)
    for _ in range(100):
        n = rng.integers(1, 6)
        L = rng.uniform(0, 2, (n, n)) * (rng.random((n, n)) < 0.6)
        assert sg.worst_cycle(L) == pytest.approx(brute_cycle(L), abs=1e-9)


def test_small_gain_decides_the_cycle_condition_and_scales():
    rng = RNG(2)
    seen = set()
    for _ in range(300):
        n = rng.integers(1, 6)
        L = rng.uniform(0, 1.6, (n, n)) * (rng.random((n, n)) < 0.6)
        phi, worst = rng.uniform(0, 1, n), brute_cycle(L)
        seen.add(worst < 1)
        if worst >= 1:
            with pytest.raises(CertificateError):
                sg.small_gain(L, phi)
            continue
        r = sg.small_gain(L, phi)
        d = np.array([g.coeff for g in r.delta])
        assert np.all(L * d[None] <= r.rate * d[:, None] * (1 + 1e-12)) and r.rate < 1
        assert np.all(d >= phi)
    assert seen == {True, False}


def test_small_gain_with_powers():
    # gamma_12(s) = 0.5 s^2, gamma_21(s) = s^(1/2): the cycle is 0.5 s or sqrt(0.5) s
    G = [[None, sg.PowerGain(0.5, 2.0)], [sg.PowerGain(1.0, 0.5), None]]
    r = sg.small_gain(G)
    s = np.array([0.01, 1.0, 50.0])
    for i, j in ((0, 1), (1, 0)):
        assert np.all(r.delta[i].inverse()(G[i][j](r.delta[j](s))) < s)
    with pytest.raises(CertificateError):
        sg.small_gain([[None, sg.PowerGain(1.1, 2.0)], [sg.PowerGain(1.0, 0.5), None]])
    with pytest.raises(ValueError, match="powers"):
        sg.small_gain([[None, sg.PowerGain(0.5, 2.0)], [sg.PowerGain(0.5, 1.0), None]])


def test_sum_form_error_is_the_smallest_kept_box():
    G, o = np.array([[0.2, 0.5], [0.9, 0.1]]), np.array([1.0, 0.0])
    e = sg.sum_form_error(G, o)
    assert np.all(G @ e + o <= e) and np.allclose(e, np.linalg.solve(np.eye(2) - G, o), rtol=1e-6)
    for bad in (np.array([[1.0]]), np.array([[0.0, 2.0], [0.6, 0.0]]), np.array([[3.0]])):
        with pytest.raises(CertificateError):
            sg.sum_form_error(bad, np.ones(len(bad)))


# ------------------------------------------------------------------- numbers of the source


@pytest.mark.parametrize("n", [3, 40])
def test_printed_error_of_the_rooms(n):
    f = sg.max_form(0.945, cr.A, 0.01)
    V = sg.compose([f] * n, ring(n), scaling="identity")
    assert V.precision() == pytest.approx(2.02 * 0.01 / 0.945, rel=2e-4)  # 2 / 0.99 = 2.0202


def test_rooms_with_the_correct_gain():
    f = sg.max_form(0.945, 2 * cr.A, 0.01)
    assert f.rho_int.coeff == pytest.approx(1.924, abs=1e-3)
    with pytest.raises(CertificateError):
        sg.compose([f] * 3, ring(3))
    _, step, J = rooms()
    e = sg.network_error(*J, 0.02)
    assert np.allclose(e, 0.01 / 0.045, rtol=1e-6)
    m = sg.network_error(*J, 0.02, bound="max", lam=0.04, psi=0.999)
    assert np.all(m >= e)
    # reached: heaters off, all rooms the same, every rounding upwards by 0.01
    x, xh, u = np.full((1, 3), 20.0), np.full((1, 3), 20.0), np.zeros((1, 3))
    for _ in range(500):
        x, xh = step(x, u), step(xh, u) + 0.01
    assert np.abs(x - xh).max() == pytest.approx(0.01 / 0.045, rel=1e-6)


def test_max_form_error_is_never_below_the_sum_form():
    rng = RNG(3)
    done = 0
    while done < 60:
        n = int(rng.integers(2, 5))
        J = np.hstack([rng.uniform(-0.4, 0.4, (n, n)), np.eye(n)])
        parts = [tuple(range(n - 1)), (n - 1,)]
        step = rng.uniform(0.01, 0.2, n)
        try:
            m = sg.network_error(J, J, step, parts=parts, bound="max", lam=0.3, psi=0.9)
        except CertificateError:
            continue
        done += 1
        assert np.all(sg.network_error(J, J, step) <= m * (1 + 1e-6))


def test_fully_connected_feedback_does_not_contract():
    a = 0.9
    for c in np.linspace(0.951, 1.899, 20):  # (a + 1) / 2 < c < a + 1
        x, y = np.pi - 1e-4, np.pi + 1e-4
        gap = abs((a - c) * (x - y) + np.sin(x) - np.sin(y))
        assert gap > abs(x - y)


def test_linear_function_and_the_corrected_inequality():
    pytest.importorskip("cvxpy")
    A, B = np.array([[1.1, 0.3], [0.0, 0.9]]), np.array([[0.0], [1.0]])
    C, D = np.eye(2), np.array([[0.02], [0.01]])
    kappa, theta, eta = 0.6, 0.1, 0.05
    K, Z = sg.stabilizing_feedback(A, B, kappa_c=kappa, theta=theta)
    f = sg.linear_function(A, B, C, D, K, Z, kappa_c=kappa, theta=theta, eta=eta)
    rng = RNG(4)

    def V(e):
        return np.sqrt(np.einsum("ni,ij,nj->n", e, Z, e))

    e, w = rng.normal(size=(5000, 2)), rng.uniform(-3, 3, (5000, 1))
    r = rng.uniform(-eta, eta, (5000, 2))
    after = V(e @ (A + B @ K).T + w @ D.T + r)
    bound = np.maximum(np.maximum(f.sigma(V(e)), f.rho_int(np.abs(w[:, 0]))), f.eps)
    assert np.all(after <= bound * (1 + 1e-9))
    assert np.all(f.alpha(np.abs(e).max(axis=1)) <= V(e) * (1 + 1e-9))
    with pytest.raises(CertificateError):  # the printed inequality accepts this one
        sg.linear_function([[1.1]], [[0.0]], [[1.0]], [[1.0]], [[0.0]], [[1.0]],
                           kappa_c=0.9, theta=1.0, eta=0.1)  # fmt: skip
    assert np.linalg.eigvalsh([[0.9, 1.1], [1.1, 3.0]])[0] > 0


def test_compose_with_rounded_internal_signals():
    f = sg.max_form(0.8, 0.1, 0.01)
    plain = sg.compose([f, f], [(1,), (0,)])
    r = sg.compose([f, f], [(1,), (0,)], rounding=0.05, lam=0.5)
    want = (1 + 1 / 0.5) * (float(f.rho_int(0.05)) + f.eps)
    assert np.allclose(r.offsets, want) and r.precision() > plain.precision()


# ------------------------------------------------------------------------------ controllers


def test_the_network_must_agree_with_the_derivative_bounds():
    A = np.array([[0.5, 0.1], [0.0, 0.5]])
    J, S = np.hstack([A, np.eye(2)]), Box([-1, -1], [1, 1])
    net = wired(lambda x, u: x @ A.T + u, J, J, S, S)
    assert sg.network_parts(net, J, J) == (((0,), (0,)), ((1,), (1,)))
    for entry, what in (((1, 0), "state 0"), ((1, 2), "input 0")):
        H = J.copy()
        H[entry] = 0.2
        with pytest.raises(ValueError, match=what):
            sg.network_safety(net, H, H, S, S, 0.05, 5)
    with pytest.raises(TypeError, match="Network"):
        sg.network_safety(lambda x, u: x, J, J, S, S, 0.05, 5)
    with pytest.raises(ValueError, match="shape"):
        sg.network_parts(net, J[:, :3], J[:, :3])


def test_a_disturbance_of_the_network_is_not_forgotten():
    S, W = Box([-1, -1], [1, 1]), Box([-0.1, 0], [0.1, 0])
    J = np.hstack([0.5 * np.eye(2), np.eye(2)])
    s = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + u + w, S, S, disturbance=W)
    net = split_system(s, depends=J)
    with pytest.raises(ValueError, match="w_lo"):
        sg.network_safety(net, J, J, S, S, 0.05, 5)
    for bad in ({"w_lo": 0, "w_hi": 0}, {"w_hi": 0.1}, {"w_lo": -0.1}):
        with pytest.raises(ValueError, match="w_lo"):
            sg.network_safety(net, J, J, S, S, 0.05, 5, **bad)
    c = sg.network_safety(net, J, J, S, S, 0.05, 5, w_lo=W.lo, w_hi=W.hi)
    assert np.array_equal(c.w_hi, W.hi)
    from ddma.methods.approximate_composition import from_bounds

    with pytest.raises(ValueError, match="w_lo"):
        from_bounds(net, J, J, S, 5, [np.zeros((1, 1))] * 2)


def test_wiring_the_rooms_gives_the_same_controller_as_splitting_the_ring():
    from ddma.core import Coupling, LinearCoupling

    s, f, J = rooms(3)
    room = DiscreteTimeSystem(
        lambda x, u, w: f(np.c_[x, w], np.c_[u, 0 * w])[:, :1], Box([19], [21]), Box([0], [0.6]),
        n_w=2,
    )  # fmt: skip
    F = np.zeros((6, 3))
    for i in range(3):
        F[2 * i, (i + 1) % 3] = F[2 * i + 1, (i + 2) % 3] = 1
    net = interconnect([room] * 3, disturbance_coupling=LinearCoupling(F), reads="state")
    args = (*J, s.state_space, s.input_space, 0.02, 21)
    a, b = sg.network_safety(net, *args), safety(f, *args)
    x = RNG(0).uniform(19, 21, (100, 3))
    assert a.contains(x).any() and np.array_equal(a.contains(x), b.contains(x))
    assert np.allclose(a.safe_inputs(x)[0], b.safe_inputs(x)[0], equal_nan=True)
    g = sg.max_form(0.8, 0.05, 0.01)
    p, q = sg.compose([g] * 3, net), sg.compose([g] * 3, ring(3))
    assert p.precision() == q.precision()
    # behind a plain function a part may read itself, so ddma has to be told what it reads
    hidden = interconnect([room] * 3, disturbance_coupling=lambda y, d: y @ F.T, reads="state")
    with pytest.raises(ValueError, match="may read itself"):
        sg.compose([g] * 3, hidden)
    told = Coupling(lambda y, d: y @ F.T, F != 0)
    known = interconnect([room] * 3, disturbance_coupling=told, reads="state")
    assert sg.compose([g] * 3, known).precision() == p.precision()
    shared = split_system(s, [(0,), (1,), (2,)], [(0,), (1, 2), ()])
    with pytest.raises(ValueError, match="own inputs"):
        sg.compose([g] * 3, shared)


def test_a_zero_bound_against_a_linear_network_is_refused():
    A, S = np.array([[0.5, 0.1], [0.0, 0.5]]), Box([-1, -1], [1, 1])
    net = split_system(LinearSystem(A, np.eye(2), state_space=S, input_space=S))
    J = np.hstack([np.diag([0.5, 0.5]), np.eye(2)])
    with pytest.raises(ValueError, match="has an entry"):
        sg.network_safety(net, J, J, S, S, 0.05, 5)


@pytest.mark.parametrize("bound", ["sum", "max"])
def test_rooms_controller_keeps_every_room_comfortable(bound):
    s, f, J = rooms(5)
    kw = {"lam": 0.04, "psi": 0.999} if bound == "max" else {}
    c = safety(f, *J, s.state_space, s.input_space, 0.01, 31, bound=bound, **kw)
    assert not c.empty and c.n_grid_points < 1000
    x = RNG(5).uniform(19, 21, (400, 5))
    x = x[c.contains(x)]
    assert len(x) > 300
    for _ in range(60):
        u, has = c.safe_inputs(x)
        assert has.all() and np.all((u >= 0) & (u <= 0.6))
        x = f(x, u)
        assert np.all((x >= 19) & (x <= 21)) and c.contains(x).all()
    assert c.safe_input(np.full(5, 25.0)) is None
    with pytest.raises(ValueError):
        c.control(np.full(5, 25.0))


def test_symmetric_gives_the_same_controller():
    s, f, J = rooms(4)
    a, b = (
        safety(f, *J, s.state_space, s.input_space, 0.02, 21, symmetric=y) for y in (False, True)
    )
    x = RNG(6).uniform(19, 21, (50, 4))
    assert np.array_equal(a.contains(x), b.contains(x))
    x = x[a.contains(x)]
    assert np.allclose(a.control(x), b.control(x))
    assert "same_parts" in [h.name for h in b.guarantee.assumptions]
    lo = s.state_space.lo.copy()
    lo[2] -= 1
    with pytest.raises(ValueError, match="symmetric"):
        safety(f, *J, Box(lo, s.state_space.hi), s.input_space, 0.02, 9, symmetric=True)


def two_tanks(rng, w=0.0):
    """Two coupled parts: states (0, 1) with input 0, state 2 with input 1, all signs."""
    A = np.array([[0.5, -0.2, 0.05], [0.1, 0.4, -0.1], [-0.05, 0.1, 1.2]])
    B = np.array([[1.0, 0.0], [0.5, 0.0], [0.0, 1.0]])

    def f(x, u):
        x = np.asarray(x)
        y = x @ A.T + u @ B.T
        y[:, 0] += 0.05 * np.sin(x[:, 2])  # derivative in [0, 0.1] with the linear 0.05
        return y

    lo, hi = np.hstack([A, B]), np.hstack([A, B])
    lo[0, 2] -= 0.05
    hi[0, 2] += 0.05
    lo[1, 2] -= 0.2  # looser bounds that change sign
    hi[1, 2] += 0.2
    return f, lo, hi


@pytest.mark.parametrize("w", [0.0, 0.02])
def test_feedback_parts_of_two_states_and_disturbance(w):
    rng = RNG(7)
    f, lo, hi = two_tanks(rng)
    K = np.array([[-0.2, 0.0, 0.0], [0.0, 0.0, -1.2]])
    S, U = Box([-1] * 3, [1] * 3), Box([-1.5, -2], [1.5, 2])
    with pytest.raises(CertificateError):
        safety(f, lo, hi, S, U, 0.05, 9)  # state 3 is unstable
    c = safety(f, lo, hi, S, U, 0.05, 15, feedback=K, w_lo=-w, w_hi=w)
    assert [p.states for p in c.parts] == [(0, 1), (2,)] and not c.empty
    x = rng.uniform(-1, 1, (2000, 3))
    x = x[c.contains(x)]
    assert len(x) > 100
    for _ in range(40):
        u = c.control(x)
        assert np.all((u >= U.lo) & (u <= U.hi))
        x = f(x, u) + rng.choice([-w, w], x.shape)
        assert np.all(np.abs(x) <= 1) and c.contains(x).all()
    with pytest.raises(ValueError, match="own state"):
        safety(f, lo, hi, S, U, 0.05, 9, feedback=np.ones((2, 3)))


def test_image_of_a_part_contains_every_successor():
    rng = RNG(8)
    f, lo, hi = two_tanks(rng)
    X, V = rng.uniform(-1, 1, (6, 2)), rng.uniform(-1, 1, (4, 1))
    box = np.full(3, -0.8), np.full(3, 0.7)
    a, b = sg._image(f, lo, hi, (0, 1), (0,), X, V, *box, np.zeros(2))
    for _ in range(500):
        i, j = rng.integers(6), rng.integers(4)
        x = np.r_[X[i], rng.uniform(-0.8, 0.7)][None]
        y = f(x, np.array([[V[j, 0], rng.uniform(-1, 1)]]))[0, :2]
        k = i * 4 + j
        assert np.all(y >= a[k] - 1e-12) and np.all(y <= b[k] + 1e-12)


def test_the_record_is_an_alternating_simulation():
    s, f, J = rooms()
    c = safety(f, *J, s.state_space, s.input_space, 0.05, 3)
    a = c.as_abstraction(s)
    ft = a.abstract.finite_transitions()
    P, U = c.network_points()
    assert a.relation.left == "abstract"
    rng = RNG(9)
    moves = 0
    for q in rng.integers(len(P), size=200):
        x = np.clip(P[q] + rng.uniform(-1, 1, 3) * c.error, 19, 21)
        assert a.relation.witness.contains(x, q)
        for p in rng.integers(len(U), size=5):
            after = ft.successors(q, p)
            if len(after):
                moves += 1
                u = a.relation.interface.concrete_inputs(x, q, p).points
                y = f(x[None], u)[0]
                assert np.any(np.all(np.abs(P[after] - y) <= c.error, axis=1))
    assert moves > 20
    big, g, H = rooms(20)
    c = safety(g, *H, big.state_space, big.input_space, 0.05, 5)
    with pytest.raises(ValueError, match="too large"):
        c.as_abstraction(big)


def test_feedback_interface_of_the_record():
    i = sg.PointFeedback(np.array([[1.0]]), np.array([[2.0, 0.0]]), np.array([[0.0, 0.0]]))
    assert np.allclose(i.concrete_inputs([0.5, 3.0], 0, 0).points, [[2.0]])


def test_finite_inputs_and_refusals():
    s, f, J = rooms()
    U = FiniteSet(np.array(list(itertools.product((0.0, 0.3, 0.6), repeat=3))))
    c = safety(f, *J, s.state_space, U, 0.02, 0)
    assert [len(p.U) for p in c.parts] == [3, 3, 3]
    with pytest.raises(ValueError, match="product"):
        safety(f, *J, s.state_space, FiniteSet(U.points[:-1]), 0.02, 0)
    with pytest.raises(ValueError, match="smaller step"):
        safety(f, *J, s.state_space, s.input_space, 0.5, 5)


def test_harness_run_store_and_scale(tmp_path):
    from ddma import comparison as cmp

    kw = dict(benchmarks=["rooms3_swikir"], methods=["ddma.small_gain.safety"])
    r = cmp.compare(**kw, store=str(tmp_path), raise_errors=True).runs[0]
    assert r.status == "ok" and r.metrics["safe_set_fraction"] > 0.99
    assert r.metrics["n_abstract_states"] == 60  # 3 x 20, not 20^3
    codec = next(c for c in _codecs(cmp) if c.name == "network_grids")
    s, f, J = rooms()
    c = safety(f, *J, s.state_space, s.input_space, 0.02, 21)
    d = codec.decode(*codec.encode(c, "set"))
    x = RNG(0).uniform(18.9, 21.1, (300, 3))
    assert np.array_equal(c.contains(x), d.contains(x))
    assert np.allclose(c.safe_inputs(x)[0], d.safe_inputs(x)[0], equal_nan=True)


def _codecs(cmp):
    c = cmp.codecs()
    return c.values() if hasattr(c, "values") else c


def test_disturbance_bounds_are_checked():
    J = np.array([[0.5, 0.1, 1.0, 0.0], [0.1, 0.5, 0.0, 1.0]])
    box = Box([-1, -1], [1, 1])
    with pytest.raises(ValueError, match="disturbance"):
        safety(lambda x, u: x @ J[:, :2].T + u, J, J, box, box, 0.05, 5, w_lo=1.9, w_hi=0)


def test_harness_steps_stay_positive_when_one_part_drives_another():
    from types import SimpleNamespace

    from ddma.methods import small_gain_recipe as recipe

    A = np.array([[0.9, 0.0], [0.3, 0.9]])
    J, S = np.hstack([A, np.eye(2)]), Box([-0.5, -0.5], [0.5, 0.5])
    for cells in (10, 20, 100):
        step = recipe._step(SimpleNamespace(J_lo=J, J_hi=J), S, cells)
        assert np.all(step > 0)
        c = safety(lambda x, u: x @ A.T + u, J, J, S, S, step, 11)
        assert all(len(p.points) >= cells for p in c.parts)
        assert c.empty == (cells < 100)  # few points mean a large error, and no safe input


def test_codec_keeps_the_assumptions():
    from ddma.methods import small_gain_recipe as recipe

    _, f, J = rooms(3)
    s = cr.rooms(3)
    c = safety(
        f, *J, s.state_space, s.input_space, 0.05, 11, w_lo=-0.001, w_hi=0.001, symmetric=True
    )
    back = recipe._decode(*recipe._encode(c, "full"))
    assert back.guarantee.to_dict() == c.guarantee.to_dict()


def test_feedback_is_accepted_by_the_function_it_is_made_for():
    pytest.importorskip("cvxpy")
    rng = RNG(3)
    for _ in range(12):
        n = int(rng.integers(1, 5))
        A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
        K, Z = sg.stabilizing_feedback(A, B)
        sg.linear_function(A, B, np.eye(n), np.eye(n), K, Z, kappa_c=0.5, theta=0.1, eta=0.1)


def test_printed_error_holds_when_the_abstract_successor_may_be_chosen():
    """R-0157, item 4: on the grid of the source (spacing eta, rounding below eta) one abstract
    successor is within max((1 - beta) V, eta); the worst one follows the 22.2 eta."""
    rng, eta = RNG(0), 0.01
    _, f, _ = rooms(4)
    xh = 19 + eta * rng.integers(20, 180, (3000, 4))
    x = xh + rng.uniform(-3 * eta, 3 * eta, xh.shape)
    V = np.abs(x - xh).max(axis=1)
    u = rng.uniform(0, 0.6, xh.shape)
    y, m = f(x, u), f(xh, u)
    low, high = eta * np.floor(m / eta), eta * np.ceil(m / eta)
    best = np.where(y >= m, high, low)
    assert np.all(np.abs(y - best).max(axis=1) <= np.maximum((1 - cr.B) * V, eta) + 1e-9)
    other = np.where(y >= m, low, high)
    assert (np.abs(y - other).max(axis=1) > np.maximum(0.955 * V, 2.14 * eta) + 1e-9).any()
