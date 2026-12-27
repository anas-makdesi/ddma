"""Search for contracts of linear networks (Ghasemi, Sadraddini and Belta 2020; R-0167)."""

from dataclasses import replace

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.benchmarks.linear_network import (
    PAPER_2020,
    PAPER_2024,
    coupled_at,
    half_widths,
    random_network,
    three_parts,
    time_varying,
)
from ddma.core import (
    Box,
    LinearCoupling,
    LinearSystem,
    ProductSet,
    Zonotope,
    interconnect,
    split_system,
)
from ddma.methods import contract_search as cs
from ddma.methods.contract_search import (
    LinearNetwork,
    evaluate_potential,
    find_contracts,
    verify_contracts,
)

APPROACHES = [("single", "full"), ("single", "box"), ("compositional", "box")]


def small(seed=0, n=3, paper=PAPER_2024, lam=0.02):
    """``n`` parts so close together that every part reads every other."""
    points = np.random.default_rng(seed).uniform(0.0, 6.0, (n, 2))
    return LinearNetwork(coupled_at(points, lam, paper))


def scalar(a, b, x, u, d, centre=(0.0, 0.0, 0.0)):
    """x+ = a x + b u + w as a part, and the set of w."""
    cx, cu, cd = centre
    B = np.zeros((1, 0)) if b is None else [[b]]
    U = Box([], []) if b is None else Zonotope([cu], [[u]])
    part = LinearSystem([[a]], B, state_space=Zonotope([cx], [[x]]), input_space=U, E=[[1.0]])
    return part, Zonotope([cd], [[d]])


def wired(parts, F=None):
    """The network of :func:`scalar` parts with the couplings ``F``."""
    n = len(parts)
    return interconnect(
        [p for p, _ in parts],
        disturbance_coupling=LinearCoupling(F, np.eye(n)),
        disturbance=ProductSet([D for _, D in parts]),
        reads="state",
    )


def simulate(net, res, rng, steps, starts=20):
    """Largest scaled excess over X_i and U_i along runs under disturbances at the corners."""
    worst, held = 0.0, True
    for _ in range(starts):
        x = []
        for c in res.contracts:
            Z = c.viable[0]
            x.append(Z.center + Z.generators @ np.sign(rng.normal(size=Z.n_generators)))
        for t in range(steps):
            when = t if net.horizon else 0
            u = res.safe_input(np.concatenate(x), when)
            if u is None:
                return worst, False
            u = np.split(u, np.cumsum(net.n_u)[:-1])
            new = []
            for i in range(len(net)):
                D = net.get(i, "D", when)
                d = D.center + D.generators @ np.sign(rng.normal(size=D.n_generators))
                y = net.get(i, "A", when) @ x[i] + net.get(i, "B", when) @ u[i] + d
                for kind, j, C in net.couplings(i, when):
                    y = y + C @ (x if kind == "x" else u)[j]
                new.append(y)
                U = net.get(i, "U", when)
                if U.dim:
                    worst = max(worst, float(np.max(np.abs(u[i] - U.center) - U.radius())))
            x = new
            after = t + 1 if net.horizon else 0
            held &= bool(res.contains(np.concatenate(x), after))
            for i in range(len(net)):
                X = net.get(i, "X", after)
                worst = max(worst, float(np.max(np.abs(x[i] - X.center) - X.radius())))
    return worst, held


@pytest.mark.parametrize("method,assumed", APPROACHES)
def test_random_networks_are_solved_proven_and_kept(method, assumed):
    net = small(seed=1, n=4)
    r = find_contracts(net, method, assumed=assumed)
    assert r and r.guarantee is not None and r.guarantee.results == ("R-0167",)
    worst, held = simulate(net, r, np.random.default_rng(2), 15, starts=8)
    assert held and worst <= 1e-9


@pytest.mark.parametrize("method,assumed", APPROACHES)
def test_horizon_with_changing_sets(method, assumed):
    net = LinearNetwork(time_varying())
    r = find_contracts(net, method, assumed=assumed)
    assert r
    # nothing disturbs the state before time 0: a point is the smallest viable set (Fig. 2)
    assert method != "single" or np.max(r.contracts[0].viable[0].radius()) <= 1e-9
    worst, held = simulate(net, r, np.random.default_rng(3), 14, starts=6)
    assert held and worst <= 1e-9


def test_input_coupling_and_split_system():
    A = np.array([[1.1, 0.05], [0.05, 0.9]])
    B = np.array([[1.0, 0.1], [0.2, 1.0]])
    s = LinearSystem(
        A,
        B,
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1, -1], [1, 1]),
        E=np.eye(2),
        disturbance=Box([-0.05, -0.05], [0.05, 0.05]),
    )
    net = LinearNetwork(split_system(s, [(0,), (1,)], [(0,), (1,)]))
    assert {k for k, _, _ in net.couplings(0)} == {"x", "u"}
    for method, assumed in APPROACHES:
        r = find_contracts(net, method, assumed=assumed)
        assert r
        worst, held = simulate(net, r, np.random.default_rng(4), 10)
        assert held and worst <= 1e-9
    whole = net.merged()
    assert len(whole) == 1 and list(whole.n_x) == [2]
    assert np.allclose(whole.get(0, "A"), A) and np.allclose(whole.get(0, "B"), B)
    with pytest.raises(ValueError):
        LinearNetwork(split_system(s, [(0,), (0, 1)], [(0,), (1,)]))


def test_shared_disturbance_is_covered_when_a_system_is_split():
    # one disturbance reaches both parts: each part must reckon with all of it
    s = LinearSystem(
        0.5 * np.eye(2),
        np.eye(2),
        state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1, -1], [1, 1]),
        E=[[1.0], [-1.0]],
        disturbance=Box([-0.3], [0.3]),
    )
    net = LinearNetwork(split_system(s, [(0,), (1,)], [(0,), (1,)]))
    assert all(np.isclose(net.get(i, "D").radius()[0], 0.3) for i in range(2))


# ------------------------------------------------------------------ the potential


def test_potential_is_convex_and_its_gradient_is_right():
    net = small(seed=3, n=3)
    rng = np.random.default_rng(0)
    size = cs._Weights(net).size
    a, b = rng.uniform(0.02, 0.2, (2, size))
    (Va, Ga), (Vb, _) = evaluate_potential(net, a, k=4), evaluate_potential(net, b, k=4)
    Vm, _ = evaluate_potential(net, (a + b) / 2, k=4)
    assert np.all(Vm <= (Va + Vb) / 2 + 1e-9)
    assert np.all(Vb >= Va + Ga @ (b - a) - 1e-8)  # subgradient
    assert Va.sum() > 1e-3
    d, h = rng.normal(size=size), 1e-6
    up, down = (evaluate_potential(net, a + s * h * d, k=4)[0] for s in (1, -1))
    assert np.allclose((up - down) / (2 * h), Ga @ d, atol=1e-5)


def test_weights_with_potential_zero_are_the_correct_ones():
    net = three_parts(0.0295, 100.0)
    r = find_contracts(net, "single", k=8)
    V, _ = evaluate_potential(net, r.weights, k=8)
    assert V.sum() <= 1e-9
    V, _ = evaluate_potential(net, 0.9 * r.weights, k=8)
    assert V.sum() > 1e-3
    path = find_contracts(net, k=8, alpha0=np.full(6, 0.3), keep_path=True)
    assert path and path.iterations == len(path.path) > 5
    with pytest.raises(ValueError):
        evaluate_potential(net, -r.weights)


# ------------------------------------------------------------- the published theorems


def test_sets_away_from_the_origin():
    """x+ = 0.5 x + 2 + d stays around 4. Theorem 2 of the 2020 paper scales the centre by
    1 / (1 - beta) too, which gives 8 for beta = 0.5 (R-0167, item 5)."""
    net = LinearNetwork(wired([scalar(0.5, None, 1.0, 0.0, 0.1, (4.0, 0.0, 2.0))]))
    r = find_contracts(net, "single", assumed="full", k=1, beta=0.5)
    assert r
    Z = r.contracts[0].viable[0]
    assert Z.center[0] == pytest.approx(4.0) and Z.radius()[0] >= 0.2 - 1e-9
    worst, held = simulate(net, r, np.random.default_rng(0), 30)
    assert held and worst <= 1e-9
    # the printed centre is not proven
    moved = replace(
        r.contracts[0],
        viable=(Zonotope(Z.center / 0.5, Z.generators),),
        states=r.contracts[0].states,
    )
    assert verify_contracts(net, [moved])[0] is None


def test_beta_with_input_and_centre():
    parts = [
        scalar(0.9, 1.0, 1.0, 0.5, 0.1, (2.0, 0.2, 0.0)),
        scalar(0.8, 1.0, 1.0, 0.5, 0.1, (-1.0, -0.2, 0.0)),
    ]
    net = LinearNetwork(wired(parts, [[0.0, 0.05], [0.05, 0.0]]))
    for beta in (0.0, 0.4):
        for method, assumed in APPROACHES:
            r = find_contracts(net, method, assumed=assumed, beta=beta, k=3)
            assert r, (beta, method, assumed)
            worst, held = simulate(net, r, np.random.default_rng(1), 20)
            assert held and worst <= 1e-9


def test_more_generators_do_not_help_a_state_without_input():
    """With beta = 0 nothing is found for x+ = 0.5 x + d, however many generators (item 6)."""
    net = LinearNetwork(wired([scalar(0.5, None, 1.0, 0.0, 0.1)]))
    assert not find_contracts(net, "single", k=1, k_max=15)
    assert not find_contracts(net, k=1, k_max=3)
    assert find_contracts(net, "single", k=1, beta=0.5)


def test_infeasible_networks_are_refused():
    net = LinearNetwork(wired([scalar(2.0, 1.0, 1.0, 0.5, 0.6)]))  # 2 r - 0.5 + 0.6 > r
    for method, assumed in APPROACHES:
        r = find_contracts(net, method, assumed=assumed, k=2)
        assert not r and r.guarantee is None and r.contracts == ()
        with pytest.raises(ValueError, match="no contracts"):
            r.contains([0.0])


# ---------------------------------------------------------------------- the proof


def test_the_proof_catches_wrong_contracts():
    net = small(seed=1, n=3)
    r = find_contracts(net, "single", k=6)
    good, failures = verify_contracts(net, r.contracts)
    assert good is not None and failures == ()
    c = r.contracts[0]

    def refused(**changes):
        guarantee, why = verify_contracts(net, (replace(c, **changes), *r.contracts[1:]))
        return guarantee is None and len(why) > 0

    Z, A, S = c.viable[0], c.actions[0], c.states[0]
    assert refused(actions=(Zonotope(A.center + 1e-4, A.generators),))
    assert refused(actions=(Zonotope(A.center, A.generators * (1 - 1e-5)),))
    assert refused(viable=(Zonotope(Z.center, Z.generators * (1 - 1e-4)),))
    assert refused(viable=(Zonotope(Z.center + 1e-4, Z.generators),))
    assert refused(states=(Zonotope(S.center, S.generators * 0.99),))
    assert refused(states=(Zonotope(S.center, S.generators * 100),))
    with pytest.raises(ValueError):
        verify_contracts(net, r.contracts[1:])


def test_the_proof_uses_what_the_neighbours_guarantee():
    net = small(seed=1, n=3)
    r = find_contracts(net, "single", k=6)
    i, j = 0, 1
    c = r.contracts[j]
    wide = [*r.contracts]
    X = net.get(j, "X")
    wide[j] = replace(c, states=(Zonotope(X.center, X.generators * (1 - 1e-9)),))
    guarantee, why = verify_contracts(net, wide)
    assert guarantee is None and any(w.startswith(f"part {i}") for w in why)


@pytest.mark.parametrize(
    "a,d,centre", [(1.0, 0.0, 9e-10), (1.0, 9e-10, 1e-10), (2.0, 1e-10, 5e-10)]
)
def test_a_tiny_disturbance_is_not_taken_for_none(a, d, centre):
    """A contract that assumes nothing at all must not be proven by a solver's tolerance."""
    D = Zonotope([centre], [[d]] if d else np.zeros((1, 0)))
    part = LinearSystem([[a]], state_space=Box([-1], [1]), input_space=Box([], []), E=[[1.0]])
    net = LinearNetwork(wired([(part, D)]))
    none = Zonotope(np.zeros(0))
    T = [[1.0]] if d and a == 1.0 else np.zeros((1, 0))
    c = cs.PartContract(
        (Zonotope([0.0], [[1.0]]),),
        (none,),
        (Zonotope([centre], np.zeros((1, 0))),),
        (Zonotope([0.0], T),),
        (Zonotope(np.zeros(0), np.zeros((0, np.shape(T)[1]))),),
    )
    guarantee, why = verify_contracts(net, [c])
    assert guarantee is None and any("step" in w for w in why)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_overflow_is_not_a_proof():
    big = 1e200
    net = LinearNetwork(wired([scalar(big, None, big, 0.0, 1.0)]))
    B, none = Zonotope([0.0], [[big]]), Zonotope(np.zeros(0), np.zeros((0, 1)))
    c = cs.PartContract((B,), (none,), (B,), (B,), (none,))
    assert verify_contracts(net, [c])[0] is None
    far = cs._inside_error(Zonotope([1.5e308], [[1.0]]), Zonotope([-1.5e308], [[1.0]]))
    assert far is not None


def test_boxes_are_rounded_to_the_safe_side():
    box = Box([-3.0], [-2.9])
    part = LinearSystem([[0.5]], state_space=box, input_space=Box([], []), E=[[1.0]])
    net = LinearNetwork(wired([(part, box)]))
    from fractions import Fraction as F

    X, D = net.get(0, "X"), net.get(0, "D")
    ends = [(F(Z.center[0]) - F(Z.radius()[0]), F(Z.center[0]) + F(Z.radius()[0])) for Z in (X, D)]
    assert F(-3.0) <= ends[0][0] and ends[0][1] <= F(-2.9)
    assert ends[1][0] <= F(-3.0) and F(-2.9) <= ends[1][1]


def test_rounding_is_counted():
    """A set that touches its limit exactly is accepted for boxes, a set beyond it is not."""
    B = Zonotope([0.0], [[1.0]])
    assert cs._inside_error(Zonotope([0.0], [[1.0]]), B) is None
    assert cs._inside_error(Zonotope([0.0], [[1.0 + 1e-15]]), B) is not None
    assert cs._inside_error(Zonotope([1e-17], [[1.0]]), B) is not None
    # 0.1 + 0.2 is above 0.3 in binary fractions
    assert cs._inside_error(Zonotope([0.0], [[0.1, 0.2]]), Zonotope([0.0], [[0.3]])) is not None


# ------------------------------------------------------------------- the controller


def test_factors_in_the_plane_agree_with_the_linear_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(0)
    for p in (2, 3, 7):
        T = rng.normal(size=(2, p))
        if p == 7:  # parallel, zero and axis-parallel generators
            T[:, 3], T[:, 4], T[1, 5], T[0, 6] = 2 * T[:, 2], 0.0, 0.0, 0.0
        Y = rng.uniform(-1, 1, (40, 2)) * np.abs(T).sum(axis=1)
        z, size = cs._planar_factors(T, Y)
        for y, zeta, s in zip(Y, z, size):
            one = np.ones((p, 1))
            r = linprog(
                np.r_[np.zeros(p), 1.0],
                np.block([[np.eye(p), -one], [-np.eye(p), -one]]),
                np.zeros(2 * p),
                np.c_[T, np.zeros(2)],
                y,
                [(None, None)] * p + [(0, None)],
            )
            assert s == pytest.approx(r.x[-1], abs=1e-7)
            if s <= 1:
                assert np.allclose(T @ zeta, y, atol=1e-12)
                assert np.max(np.abs(zeta)) == pytest.approx(s, abs=1e-9)


def test_controller_rows_and_single_states_agree():
    net = small(seed=1, n=2)
    r = find_contracts(net, "single", k=6)
    rng = np.random.default_rng(0)
    R = np.concatenate([c.viable[0].radius() for c in r.contracts])
    X = np.vstack([np.zeros(4), rng.uniform(-1.2, 1.2, (60, 4)) * R])
    u, has = r.safe_inputs(X)
    assert has[0] and 0 < has.sum() < len(X)
    assert np.array_equal(has, r.contains(X))
    for x, v, h in zip(X, u, has):
        one = r.safe_input(x)
        assert (one is not None) == h
        if h:
            assert np.allclose(one, v)
    # each part needs its own state only
    x = X[np.flatnonzero(has)[1]]
    assert np.allclose(r.local_input(1, x[2:]), r.safe_input(x)[1:])


def test_factors_in_three_dimensions():
    s = LinearSystem(
        0.5 * np.eye(3) + 0.1,
        np.eye(3),
        state_space=Box([-1] * 3, [1] * 3),
        input_space=Box([-1] * 3, [1] * 3),
        E=np.eye(3),
        disturbance=Box([-0.1] * 3, [0.1] * 3),
    )
    net = LinearNetwork(split_system(s, [range(3)], [range(3)]))
    r = find_contracts(net, "single", size="large", k=6)
    Z = r.contracts[0].viable[0]
    x = Z.center + Z.generators @ np.linspace(-0.9, 0.9, Z.n_generators)
    z = r.factors(0, x)
    assert np.max(np.abs(z)) <= 1 and np.allclose(Z.center + Z.generators @ z, x, atol=1e-8)
    assert r.factors(0, [5.0, 0, 0]) is None


# ------------------------------------------------------------------ settings, entry, harness


def test_large_sets_are_larger():
    b = benchmarks.get("double_integrators_ghasemi")
    n = b.setup["network"]
    net = LinearNetwork(split_system(b.system, n["components"], n["inputs"]))
    v = [
        find_contracts(net, "single", k=12, beta=0.5, size=s).contracts[0].viable[0].volume()
        for s in ("small", "large")
    ]
    assert v[1] > 2 * v[0] > 0


def test_settings_are_checked():
    net = small(n=2)
    for bad in (
        {"method": "other"},
        {"assumed": "other"},
        {"size": "other"},
        {"size": "large", "assumed": "full"},
        {"beta": 1.0},
        {"beta": -0.1},
        {"k": 0},
        {"k": 3, "k_max": 2},
        {"alpha0": [1.0]},
    ):
        with pytest.raises(ValueError):
            find_contracts(net, **bad)
    with pytest.raises(ValueError, match="unlimited"):
        find_contracts(time_varying(3), beta=0.5)
    with pytest.raises(ValueError):
        half_widths(0, 0, "other")


def test_plain_data_form():
    r = find_contracts(small(n=2), "single", k=6)
    d = r.contracts[0].to_dict()
    assert d["type"] == "part_contract" and set(d) > {"states", "viable", "actions", "assumed"}


def test_networks_of_the_paper():
    for n, lam, paper, k in ((5, 0.1, PAPER_2020, 6), (25, 0.01, PAPER_2020, 6)):
        net = random_network(n, lam, np.random.default_rng(n), paper)
        assert find_contracts(net, "single", k=k) and find_contracts(net, k=k)
    # the 2024 numbers need six generators
    net = random_network(5, 0.1, np.random.default_rng(5), PAPER_2024)
    assert not find_contracts(net, "single", k=5) and find_contracts(net, "single", k=6)


@pytest.mark.parametrize(
    "entry,least",
    [("thermal_two_zone", 0.99), ("dc_motor_lavaei", 0.99), ("double_integrators_ghasemi", 0.01)],
)
def test_comparison(entry, least):
    r = cmp.run_method("ddma.contract_search.safety", entry)
    assert r.status == "ok"
    assert r.metrics["safe_set_fraction"] >= least
    assert r.metrics["invariance_violation_rate"] == 0.0


def test_not_for_nonlinear_entries():
    r = cmp.run_method("ddma.contract_search.safety", "lotka_volterra_2d_euler")
    assert r.status == "not_applicable"


# ------------------------------------------------------------------ what is read


def test_what_is_read_from_a_network():
    """Outputs, inputs that reach two parts, constants, products of sets, permuted states."""
    rng = np.random.default_rng(0)
    A, B, E = rng.normal(size=(4, 4)), rng.normal(size=(4, 2)), rng.normal(size=(4, 3))
    c = np.array([0.1, 0.0, -0.2, 0.3])
    X = Box([-1, -2, -3, -4], [1, 2, 3, 4])
    s = LinearSystem(
        A, B, state_space=X, input_space=Box([-1, -2], [1, 2]), E=E, c=c,
        disturbance=ProductSet([Box([-1], [1]), Zonotope([0.5, 0.0], [[1.0, 1.0], [0.0, 1.0]])]),
    )  # fmt: skip
    states, inputs = [(2, 0), (3, 1)], [(1,), (0,)]
    net = LinearNetwork(split_system(s, states, inputs))
    for i, j in ((0, 1), (1, 0)):
        si, sj = list(states[i]), list(states[j])
        C = {k: M for k, _, M in net.couplings(i)}
        assert np.array_equal(net.get(i, "A"), A[np.ix_(si, si)])
        assert np.array_equal(net.get(i, "B"), B[np.ix_(si, inputs[i])])
        assert np.array_equal(C["x"], A[np.ix_(si, sj)])
        assert np.array_equal(C["u"], B[np.ix_(si, inputs[j])])
        assert np.allclose(net.get(i, "X").radius(), X.hi[si])
        D = net.get(i, "D")
        assert np.allclose(D.center, 0.5 * E[si, 1] + c[si])
        r = np.abs(E[si, 0]) + np.abs(E[si, 1]) + np.abs(E[si, 1] + E[si, 2])
        assert np.allclose(D.radius(), r)
    # y = C x of the neighbours, read through a coupling
    C, S = np.array([[2.0, 1.0]]), Box([-1, -1], [1, 1])
    a = LinearSystem(0.5 * np.eye(2), state_space=S, input_space=Box([], []), E=np.eye(2), C=C)
    F = np.zeros((4, 2))
    F[0, 1] = F[2, 0] = 1.0
    net = LinearNetwork(interconnect([a, a], disturbance_coupling=LinearCoupling(F)))
    assert [(k, j, M.tolist()) for k, j, M in net.couplings(1)] == [("x", 0, [[2, 1], [0, 0]])]
    assert net.get(0, "D").n_generators == 0


def test_the_controller_uses_the_order_of_the_network():
    """Parts with interleaved states give the same controller as after sorting the states."""
    A = np.kron(np.eye(2), [[1.0, 0.2], [0.0, 1.0]]) + 0.004
    B = np.kron(np.eye(2), [[0.0], [0.2]])
    p = [0, 2, 1, 3]  # interleaved: positions, positions, speeds, speeds
    r = []
    for order in (range(4), p):
        o = list(order)
        s = LinearSystem(
            A[np.ix_(o, o)], B[o], state_space=Box([-5] * 4, [5] * 4),
            input_space=Box([-5] * 2, [5] * 2), E=np.eye(4),
            disturbance=Box([-0.1] * 4, [0.1] * 4),
        )  # fmt: skip
        states = [tuple(o.index(k) for k in part) for part in ((0, 1), (2, 3))]
        r.append(find_contracts(split_system(s, states, [(0,), (1,)]), "single", k=6))
    assert all(r)
    x = r[0].contracts[0].viable[0].radius()[0] * np.array([0.3, -0.1, -0.2, 0.1])
    assert r[0].contains(x) and r[1].contains(x[p])
    assert np.allclose(r[0].safe_input(x), r[1].safe_input(x[p]))


def test_networks_that_cannot_be_read_are_refused():
    S = Box([-1, -1], [1, 1])
    a = LinearSystem(0.5 * np.eye(2), np.eye(2), state_space=S, input_space=S, E=np.eye(2))
    full, one = np.full((2, 2), 0.1), np.eye(4)
    F = np.block([[0 * full, full], [full, 0 * full]])

    def net(part=a, F=F, F_v=None, reads="state", **kw):
        return interconnect(
            [part, part], disturbance_coupling=LinearCoupling(F, F_v), reads=reads, **kw
        )

    assert LinearNetwork(net())
    with pytest.raises(ValueError, match="rounded"):
        LinearNetwork(net(replace(a, E=full + np.eye(2))))
    with pytest.raises(ValueError, match="itself"):
        LinearNetwork(net(F=one))
    kw = {"input_space": Box([-1] * 4, [1] * 4)}
    with pytest.raises(ValueError, match="input_index"):
        LinearNetwork(net(input_coupling=LinearCoupling(None, one), **kw))
    kw["input_index"] = [(0, 1), (2, 3)]
    assert LinearNetwork(net(input_coupling=LinearCoupling(None, one), **kw))
    with pytest.raises(ValueError, match="depends on the states"):
        LinearNetwork(net(input_coupling=LinearCoupling(one, one), **kw))
    with pytest.raises(TypeError, match="linear"):
        LinearNetwork(net(input_coupling=lambda y, v: v, **kw))
    with pytest.raises(TypeError, match="Network"):
        LinearNetwork([a, a])
    from ddma.core import DiscreteTimeSystem

    with pytest.raises(TypeError, match="LinearSystem"):
        LinearNetwork(interconnect([DiscreteTimeSystem(lambda x, u, w: x, S, S)]))
    with pytest.raises(ValueError, match="h >= 1"):
        LinearNetwork([net()])
    with pytest.raises(ValueError, match="same states"):
        LinearNetwork([net(), interconnect([a])])


# --------------------------------------------------------------- found by the code review


def test_zero_weights_of_sets_that_are_no_boxes_have_a_finite_potential():
    base = [Zonotope([0.0, 0.0], [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])] * 3
    net = LinearNetwork(three_parts(0.02, 100.0))
    size = cs._Weights(net, base).size
    V, G = evaluate_potential(net, np.zeros(size), k=8, base_states=base)
    assert np.all(np.isfinite(V)) and np.all(np.isfinite(G))
    assert find_contracts(net, k=8, base_states=base)


def test_a_box_disturbance_of_a_system_is_enclosed():
    from fractions import Fraction as F

    rng = np.random.default_rng(0)
    for _ in range(100):
        lo, hi = np.sort(rng.integers(-99, 99, 2) / 10)
        s = LinearSystem(
            [[0.5]],
            [[1.0]],
            state_space=Box([-1], [1]),
            input_space=Box([-1], [1]),
            E=[[1.0]],
            disturbance=Box([lo], [hi]),
        )
        D = LinearNetwork(split_system(s, [(0,)], [(0,)])).get(0, "D")
        c, r = F(D.center[0]), sum(abs(F(g)) for g in D.generators[0])
        assert c - r <= F(lo) and F(hi) <= c + r


def test_states_of_the_wrong_length_are_refused():
    r = find_contracts(small(seed=1, n=2), "single", k=6)
    for bad in ([0.1, 0.0, -0.1], [0.0] * 6):
        for call in (r.safe_input, r.safe_inputs, r.contains):
            with pytest.raises(ValueError, match="4 entries"):
                call(bad)
    with pytest.raises(ValueError, match="2 states"):
        r.local_input(1, [-0.1])


def test_members_of_a_flat_set_are_found():
    """Least squares alone gives a factor above 1 here: x = T (1, 1, 1) with parallel columns."""
    S = Box([-9] * 3, [9] * 3)
    net = LinearNetwork(
        interconnect([LinearSystem(np.eye(3), np.eye(3), state_space=S, input_space=S)])
    )
    Z = Zonotope(np.zeros(3), [[1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    c = cs.PartContract((Z,), (Z,), (Z,), (Z,), (Z,))
    r = cs.ContractSearchResult(net, True, (c,), np.zeros(0), (), (), 3, 0.0, "box")
    assert np.allclose(r.factors(0, [3.0, 1.0, 0.0]), 1.0)
    assert r.factors(0, [3.1, 1.0, 0.0]) is None and r.factors(0, [3.0, 1.0, 0.1]) is None


def test_settings_of_the_potential_are_checked():
    net = LinearNetwork(time_varying(3))
    alpha = np.full(cs._Weights(net).size, 0.5)
    with pytest.raises(ValueError, match="unlimited"):
        evaluate_potential(net, alpha, beta=0.5)
    with pytest.raises(ValueError, match="assumed"):
        evaluate_potential(net, alpha, assumed="boxx")
    with pytest.raises(ValueError, match="finite"):
        evaluate_potential(net, alpha * np.nan)
    with pytest.raises(ValueError, match="k >= 1"):
        evaluate_potential(net, alpha, k=0)
    with pytest.raises(ValueError, match="one base set per part"):
        find_contracts(net, base_states=[None])
    with pytest.raises(ValueError, match="weight_cost"):
        find_contracts(net, "single", weight_cost=[1.0, 2.0])


def test_a_small_number_of_generators_is_raised():
    net = small(seed=1, n=2)
    r = find_contracts(net, "single", k=1, k_max=12)
    assert r and r.k > 1
    with pytest.raises(ValueError, match="needs k >= 2"):
        find_contracts(net, "single", k=1)


def test_comparison_method_with_seven_states():
    n = 7
    s = LinearSystem(
        0.5 * np.eye(n),
        np.eye(n),
        state_space=Box([-1] * n, [1] * n),
        input_space=Box([-1] * n, [1] * n),
        E=np.eye(n),
        disturbance=Box([-0.1] * n, [0.1] * n),
    )
    b = benchmarks.get("dc_motor_lavaei")
    X = s.state_space
    b = replace(
        b,
        id="t",
        system=s,
        sets={"X": X, "U": s.input_space},
        spec=replace(b.spec, sets={"safe": X}),
    )
    r = cmp.run_method("ddma.contract_search.safety", b, cmp.Budget(n_test=100))
    assert r.status == "ok", r.message
