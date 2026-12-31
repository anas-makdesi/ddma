"""The benchmark entries (ddma.benchmarks) agree with the paper reproduction scripts and
cite entries of docs/references.bib."""

import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma.benchmarks import Benchmark, Box, FiniteSet, Noise, Specification, System

ROOT = Path(__file__).resolve().parents[1]
BIB_KEYS = set(re.findall(r"^@\w+\{([^,\s]+),", (ROOT / "docs/references.bib").read_text(), re.M))


@pytest.fixture(scope="module")
def repro():
    """Import a script of reproductions/ by name."""
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        pytest.importorskip("matplotlib")
        yield importlib.import_module
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


ALL = benchmarks.ids()


def _f(b):
    """The entry's point dynamics as ``f(x, u, w)``: ``step`` in discrete time, ``rhs`` in
    continuous time, and ``evaluate(z, w)`` (``x`` ignored) for a static map."""
    s = b.system
    if core.is_static_map(s):
        return lambda x, z, w=None: s.evaluate(z, w)
    if isinstance(s, core.StochasticSystem):  # the noise at a fixed value: its mean or the middle
        box = s.law.support
        mean = s.law.mean if hasattr(s.law, "mean") else 0.5 * (box.lo + box.hi)
        value = np.asarray(mean, float)

        def f(x, u, w=None):
            return s.step(x, u, w, np.broadcast_to(value, (*np.shape(x)[:-1], value.size)))

        f.noise = value
        return f
    if isinstance(s, core.JumpDiffusionSystem):  # the drift
        return s.drift_at
    return s.rhs if core.is_continuous_time(s) else s.step


def _sample_region(b):
    """The state set, or the data domain X_data where the state set is unbounded (the
    source's X is R^n, as in vehicle_patrol_reissig)."""
    X = b.sets["X"]
    if isinstance(X, Box) and not np.all(np.isfinite([X.lo, X.hi])):
        # the data domain, else the initial set (verification entries have no data)
        return b.sets.get("X_data", b.sets["X0"])
    return X


def test_registry():
    assert ALL == [
        "acc2d_l4dc",
        "acc3d_adhs",
        "acc3d_tac",
        "acc_force_ifac",
        "bas7_control",
        "bas7_control_12h_3std",
        "bas7_control_12h_3std_read",
        "bas7_control_2std",
        "bas7_control_read",
        "bistable_switch_dutreix",
        "building_bds01",
        "building_bdu01",
        "car_parking_1d",
        "car_parking_2d",
        "chain_automaton_julius",
        "consensus_network_zamani",
        "dc_motor_lavaei",
        "dc_motor_pola",
        "dc_motor_zamani",
        "dcdc_boost",
        "double_integrators_ghasemi",
        "gene_regulation_soudjani",
        "gmdp_network_lavaei",
        "gmdp_network_lavaei_linear",
        "iss_iss01",
        "iss_isu01",
        "jet_engine_lavaei",
        "jet_engine_random_lavaei",
        "jump_linear_julius",
        "lorenz_tac",
        "lotka_volterra_2d",
        "lotka_volterra_2d_euler",
        "marine_vessel",
        "mountain_car",
        "nonlinear_chain_10d",
        "nonlinear_chain_10d_open",
        "nonlinear_ring_samari",
        "office_building_haesaert",
        "pendulum_janssens",
        "pendulum_zamani",
        "polynomial_samari",
        "polynomial_samari_reach",
        "random_linear_lahijanian",
        "random_switched_jackson",
        "random_switched_lahijanian",
        "reactor_cascade_1",
        "road_girard",
        "rooms3_swikir",
        "scalar_map_tac",
        "scalar_map_thesis",
        "sirs_epidemic",
        "six_state_samari",
        "thermal_two_zone",
        "thermal_two_zone_read",
        "traffic_ring_saoud",
        "two_zone_heating_haesaert",
        "unicycle_mpc_online",
        "unicycle_mpc_safe",
        "vehicle3d_ct_saoud",
        "vehicle_ct_saoud",
        "vehicle_patrol_reissig",
        "vehicle_reach_ajeleye",
        "vehicle_reach_course",
        "vehicle_reach_kazemi",
    ]
    assert benchmarks.ids(tag="linear") == [
        "bas7_control",
        "bas7_control_12h_3std",
        "bas7_control_12h_3std_read",
        "bas7_control_2std",
        "bas7_control_read",
        "building_bds01",
        "building_bdu01",
        "consensus_network_zamani",
        "dc_motor_lavaei",
        "dc_motor_pola",
        "dc_motor_zamani",
        "dcdc_boost",
        "double_integrators_ghasemi",
        "gmdp_network_lavaei_linear",
        "iss_iss01",
        "iss_isu01",
        "road_girard",
        "six_state_samari",
        "thermal_two_zone",
        "thermal_two_zone_read",
        "traffic_ring_saoud",
    ]
    with pytest.raises(KeyError, match="unknown benchmark"):
        benchmarks.get("nope")


@pytest.mark.parametrize("bid", ALL)
def test_entry_is_consistent(bid):
    b = benchmarks.get(bid)
    assert isinstance(b, Benchmark) and b.id == bid
    assert b.source.key in BIB_KEYS
    assert re.search(r"eqs?\. \((\d|[IVX]+\.\d)|unnumbered", b.source.location), "cite the equation"
    for key in re.findall(r"\[(\w+)\]", b.source.notes + " ".join(b.notes)):
        assert key in BIB_KEYS
    s = b.system
    if core.is_static_map(s):
        assert b.sets["Z"].dim == s.n_u
    else:
        assert b.sets["X"].dim == s.n_x and b.sets["U"].dim == s.n_u
    assert (b.noise.process.dim if b.noise.process else 0) == s.n_w
    for name, box in b.spec.sets.items():
        # an output specification lives in the output space
        assert box.dim == (np.asarray(s.C).shape[0] if name == "safe_output" else s.n_x)
    assert b.status == "verified" or b.notes, "a partial entry says what is missing"
    if core.is_continuous_time(s):
        with pytest.raises(NotImplementedError):
            b.sample_data(np.random.default_rng(0), 7)
    elif _bounded(b):
        X, U, Xn = b.sample_data(np.random.default_rng(0), 7)
        assert Xn.shape == (7, s.n_r if core.is_static_map(s) else s.n_x) and np.all(
            np.isfinite(Xn)
        )


def _bounded(b):
    """Whether the data domains of ``b`` are bounded (an unstated set is unbounded)."""
    if b.system.n_x == 0:
        sets = [b.sets["Z"]]
    else:
        sets = [b.sets.get("X_data", b.sets["X"]), b.sets.get("U_data", b.sets["U"])]
    return all(not isinstance(v, Box) or np.all(np.isfinite([v.lo, v.hi])) for v in sets)


@pytest.mark.parametrize("bid", [b for b in ALL if not core.is_static_map(benchmarks.get(b))])
def test_vector_field_or_successor_is_finite(bid):
    b = benchmarks.get(bid)
    rng = np.random.default_rng(3)
    X = _sample_region(b).sample(rng, 50)
    U_set = b.sets["U"]
    can_draw = isinstance(U_set, FiniteSet) or np.all(np.isfinite([U_set.lo, U_set.hi]))
    U = U_set.sample(rng, 50) if can_draw else rng.uniform(-1, 1, (50, b.system.n_u))
    out = _f(b)(X, U, b.noise.sample(rng, 50))
    assert out.shape == (50, b.system.n_x) and np.all(np.isfinite(out))


@pytest.mark.parametrize(
    "bid",
    [b for b in ALL if core.is_discrete_time(benchmarks.get(b)) and _bounded(benchmarks.get(b))],
)
def test_entry_simulates(bid):
    b = benchmarks.get(bid)
    rng = np.random.default_rng(1)
    x0 = b.sets["X"].sample(rng, 1)[0]
    us = b.sets["U"].sample(rng, 5)
    ws = b.noise.sample(rng, 5)
    random = isinstance(b.system, core.StochasticSystem)
    noise = {"noise": np.vstack([_f(b).noise] * 5)} if random else {}
    xs = b.system.simulate(x0, us, ws, **noise)
    assert xs.shape == (6, b.system.n_x)
    np.testing.assert_array_equal(xs[1], _f(b)(x0, us[0], ws[0]))
    np.testing.assert_array_equal(xs[1:], np.vstack([_f(b)(xs[k], us[k], ws[k]) for k in range(5)]))


def _points(b, n=1000, seed=2):
    rng = np.random.default_rng(seed)
    if b.system.n_x:
        X, U = b.sets["X"].sample(rng, n), b.sets["U"].sample(rng, n)
    else:
        X, U = np.zeros((n, 0)), b.sets["Z"].sample(rng, n)
    return X, U, b.noise.sample(rng, n)


def test_acc2d_l4dc_matches_reproduction(repro):
    m, b = repro("l4dc_acc"), benchmarks.get("acc2d_l4dc")
    X, U, W = _points(b)
    np.testing.assert_array_equal(_f(b)(X, U, W), m.plant(X, U))
    assert b.sets["X_data"] == Box(m.X_LO, m.X_HI) and b.sets["U_data"] == Box(m.U_LO, m.U_HI)


def test_acc3d_adhs_matches_reproduction(repro):
    m, b = repro("adhs_acc"), benchmarks.get("acc3d_adhs")
    X, U, W = _points(b)
    np.testing.assert_array_equal(_f(b)(X, U, W), m.plant(X, U, W))
    assert b.sets["X_data"] == Box(m.XD_LO, m.XD_HI) and b.sets["U_data"] == Box(m.UD_LO, m.UD_HI)
    assert b.noise.process == Box(-m.WB * np.ones(3), m.WB * np.ones(3))
    g = b.spec.sets["guarantee"]
    np.testing.assert_array_equal(g.lo[:2], m.A_LO[:2])
    np.testing.assert_array_equal(b.spec.sets["assumption"].hi[2], m.A_HI[2])


def test_acc3d_tac_matches_reproduction(repro):
    m, b = repro("tac_acc"), benchmarks.get("acc3d_tac")
    X, U, W = _points(b)
    np.testing.assert_array_equal(_f(b)(X, U, W), m.plant(X, U, W[:, 0]))
    np.testing.assert_array_equal(b.system.known_part(X, U), m.g(X, U))
    assert b.sets["X"] == Box(m.X_LO, m.X_HI) and b.sets["U"] == Box(m.U_LO, m.U_HI)
    assert b.noise.process == Box([-m.WL], [m.WL])
    # contract bounds = first and last interior points of the reproduction's partition
    Xp = m.tac_partition(m.X_LO, m.X_HI, b.setup["K"], b.setup["c"])
    inner_lo = np.array([e[1] for e in Xp.edges])
    inner_hi = np.array([e[-2] for e in Xp.edges])
    a, g = b.spec.sets["assumption"], b.spec.sets["guarantee"]
    np.testing.assert_allclose(np.r_[g.lo[:2], a.lo[2]], inner_lo, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.r_[g.hi[:2], a.hi[2]], inner_hi, rtol=0, atol=1e-12)


def test_lorenz_tac_matches_reproduction(repro):
    m, b = repro("tac_lorenz"), benchmarks.get("lorenz_tac")
    X, U, W = _points(b)
    np.testing.assert_array_equal(_f(b)(X, U, W), m.lorenz(X, U, W))
    assert b.sets["X"] == Box(m.X_LO, m.X_HI) and b.sets["U"] == Box(m.U_LO, m.U_HI)
    assert b.noise.process == Box(-m.WB * np.ones(3), m.WB * np.ones(3))
    rep = b.reported
    pairs = [
        ("Jx_hi_data", m.PAPER["J_hi"]),
        ("Jx_lo_data", m.PAPER["J_lo"]),
        ("Ju_hi_data", m.PAPER["Ju_hi"]),
        ("Ju_lo_data", m.PAPER["Ju_lo"]),
        ("wT0_data", m.PAPER["w_T0"]),
        ("wT0_true", m.TRUE["w_T0"]),
        ("Jx_hi_true", m.TRUE["J_hi"]),
        ("Jx_lo_true", m.TRUE["J_lo"]),
    ]
    for key, expected in pairs:
        np.testing.assert_array_equal(np.asarray(rep[key]), np.asarray(expected), err_msg=key)


def test_lorenz_first_line_is_sigma_y_minus_x():
    """The entry uses sigma (y - x), not the sign printed in eq. (40) of TAC 2024."""
    b = benchmarks.get("lorenz_tac")
    x = _f(b)(np.array([0.0, 1.0, 0.0]), np.zeros(1))
    assert x[0] == pytest.approx(10 * 1 * 0.01)
    assert any("Erratum" in n for n in b.notes)


@pytest.mark.parametrize(
    "bid, script",
    [("scalar_map_tac", "tac_overapproximation"), ("scalar_map_thesis", "thesis_ch3")],
)
def test_scalar_maps_match_reproductions(repro, bid, script):
    m, b = repro(script), benchmarks.get(bid)
    X, Z, W = _points(b)
    np.testing.assert_array_equal(_f(b)(X, Z, W), m.F(Z)[:, None] + W)
    np.testing.assert_array_equal(b.system.evaluate(Z[0], W[0]), m.F(Z[:1]) + W[0])
    assert b.sets["Z"] == Box([m.LO, m.LO], [m.HI, m.HI])
    assert b.noise.process == Box([-m.WB], [m.WB])
    if bid == "scalar_map_thesis":
        np.testing.assert_array_equal(b.setup["J_lo"], m.G_LO)
        np.testing.assert_array_equal(b.setup["J_hi"], m.G_HI)


def test_records_are_frozen_and_validated():
    b = benchmarks.get("acc3d_tac")
    with pytest.raises(AttributeError):
        b.id = "x"
    with pytest.raises(TypeError):
        b.sets["X"] = None
    with pytest.raises(ValueError):
        b.sets["X"].lo[0] = 0.0
    with pytest.raises(ValueError, match="lo <= hi"):
        Box([1.0], [0.0])
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="time"):
        System(lambda x, u, w: x, "hybrid", 1, 1, 0)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="no state"):
        System(lambda x, u, w: x, "map", 1, 1, 0)
    with pytest.raises(ValueError, match="kind"):
        Specification("liveness")
    with pytest.raises(ValueError, match="unbounded"):
        Box([-np.inf], [0.0]).sample(np.random.default_rng(0), 1)


@pytest.mark.parametrize("bid", ALL)
def test_nested_record_fields_are_read_only(bid):
    """Changing a nested value of one record must not leak into later get() calls."""

    def walk(value):
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
        elif isinstance(value, dict):
            raise AssertionError("mutable dict inside a record")
        elif isinstance(value, list):
            raise AssertionError("mutable list inside a record")
        elif hasattr(value, "items"):
            for v in value.values():
                walk(v)
        elif isinstance(value, tuple):
            for v in value:
                walk(v)

    b = benchmarks.get(bid)
    for name in ("setup", "reported"):
        walk(getattr(b, name))


def test_nested_mutation_does_not_leak():
    b = benchmarks.get("acc3d_adhs")
    lo = b.setup["partition_state"]["inner_lo"]
    with pytest.raises((ValueError, TypeError)):
        lo[0] = -999.0
    with pytest.raises(TypeError):
        b.setup["partition_state"]["inner_lo"] = None
    assert benchmarks.get("acc3d_adhs").spec.sets["guarantee"].lo[0] != -999.0


def test_box_and_noise():
    box = Box([0.0, -1.0], [1.0, 1.0])
    assert box.dim == 2
    np.testing.assert_array_equal(box.contains([[0.5, 0.0], [2.0, 0.0]]), [True, False])
    assert Noise().kind == "none" and Noise().sample(np.random.default_rng(0), 3).shape == (3, 0)
    assert Noise(process=box).kind == "bounded"

    class Gauss:
        def sample(self, rng, n):
            return rng.normal(size=(n, 2))

    noise = Noise(distribution=Gauss())
    assert noise.kind == "stochastic"
    assert noise.sample(np.random.default_rng(0), 4).shape == (4, 2)


def test_finite_set():
    P = FiniteSet([[1.0], [2.0]])
    assert P.dim == 1 and P == FiniteSet([1.0, 2.0])
    np.testing.assert_array_equal(P.contains([[1.0], [1.5], [2.0]]), [True, False, True])
    np.testing.assert_array_equal(P.contains([1.0, 2.0]), [True, True])
    np.testing.assert_array_equal(P.contains(1.5), [False])
    Q = FiniteSet([[0.0, 1.0], [1.0, 0.0]])
    assert Q.contains([1.0, 0.0]) and not Q.contains([1.0, 1.0])
    assert set(P.sample(np.random.default_rng(0), 50)[:, 0]) == {1.0, 2.0}
    with pytest.raises(ValueError):
        FiniteSet(np.zeros((0, 2)))


def _jacobian(f, x, u, h=1e-6):
    """Central-difference Jacobians of f(x, u) (zero disturbance) at the rows of x, u."""
    K, n, m = x.shape[0], x.shape[1], u.shape[1]
    w = np.zeros((K, 0))
    Jx, Ju = np.empty((K, n, n)), np.empty((K, n, m))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        Jx[:, :, j] = (f(x + e, u, w) - f(x - e, u, w)) / (2 * h)
    for j in range(m):
        e = np.zeros(m)
        e[j] = h
        Ju[:, :, j] = (f(x, u + e, w) - f(x, u - e, w)) / (2 * h)
    return Jx, Ju


def test_lotka_volterra_meets_printed_derivative_bounds():
    """With a11 = a22 = 1.2 the printed bounds hold on X and are tight; without, they fail."""
    b = benchmarks.get("lotka_volterra_2d")
    rng = np.random.default_rng(4)
    X, U = b.sets["X"].sample(rng, 2000), b.sets["U"].sample(rng, 2000)
    Jx, Ju = _jacobian(b.system.dynamics, X, U)
    d = Jx[:, [0, 1], [0, 1]]
    off = Jx[:, [0, 1], [1, 0]]
    tol = 1e-6
    assert d.min() >= -1.9 - tol and d.max() <= 0.7 + tol
    assert off.min() >= -0.3 - tol and off.max() <= -0.1 + tol
    np.testing.assert_allclose(Ju, np.broadcast_to(np.eye(2), Ju.shape), atol=1e-8)
    corners = np.array([[1.5, 1.5], [0.5, 0.5]])
    Jc, _ = _jacobian(b.system.dynamics, corners, np.zeros((2, 2)))
    np.testing.assert_allclose(Jc[:, 0, 0], [-1.9, 0.7], atol=1e-6)


def test_lotka_volterra_euler_is_the_model_the_code_ran(repro):
    """The Euler entry equals the reproduction's model (dt = 0.1), its derivative bounds
    are the exact ranges on X x U, and the printed entry is the same equations with dt = 1."""
    m = repro("ifac_embeddings_lv")
    e, p = benchmarks.get("lotka_volterra_2d_euler"), benchmarks.get("lotka_volterra_2d")
    rng = np.random.default_rng(11)
    X, U = e.sets["X"].sample(rng, 500), e.sets["U"].sample(rng, 500)
    np.testing.assert_allclose(e.system.step(X, U), m.lv(X, U), rtol=0, atol=1e-14)
    np.testing.assert_allclose(p.system.step(X, U), m.lv(X, U, dt=1.0), rtol=0, atol=1e-14)
    assert e.system.time.period == 0.1 and m.DT == 0.1
    Jlo, Jhi, Ju = m.jacobian_bounds()
    d = e.setup["derivative_bounds"]
    np.testing.assert_allclose(d["dfi_dxi"], [Jlo[0, 0], Jhi[0, 0]], atol=1e-15)
    np.testing.assert_allclose(d["dfi_dxj"], [Jlo[0, 1], Jhi[0, 1]], atol=1e-15)
    assert d["dfi_dui"] == Ju[0, 0]
    # the paper's numbers belong to the run, not to the printed model
    assert e.reported["invariant_pairs"] == 279 and not p.reported


def test_chain_entries_ring_and_open():
    """The ring (as printed) and the open chain (as run) differ only at the ends: x_1 has
    no left neighbour (0.1 sin 0 = 0) and x_N sees x_{N+1} = 0 (0.1 cos 0 = 0.1)."""
    r, o = benchmarks.get("nonlinear_chain_10d"), benchmarks.get("nonlinear_chain_10d_open")
    assert r.sets["U"] == o.sets["U"] == Box(-0.1 * np.ones(10), 0.1 * np.ones(10))
    rng = np.random.default_rng(12)
    X, U = r.sets["X"].sample(rng, 300), r.sets["U"].sample(rng, 300)
    fr, fo = r.system.step(X, U), o.system.step(X, U)
    np.testing.assert_allclose(fo[:, 1:-1], fr[:, 1:-1], atol=1e-15)
    np.testing.assert_allclose(fo[:, 0] - fr[:, 0], -0.1 * np.sin(X[:, -1]), atol=1e-15)
    np.testing.assert_allclose(fo[:, -1] - fr[:, -1], 0.1 - 0.1 * np.cos(X[:, 0]), atol=1e-15)
    # both draw data now that U is bounded
    assert o.sample_data(rng, 5)[1].shape == (5, 10)
    assert o.reported and not r.reported


def test_initial_sets():
    """X0 is a view of the system's initial set: the source's where it states one (the
    unicycle start), X elsewhere; a static map has none."""
    for bid in ALL:
        b = benchmarks.get(bid)
        if core.is_static_map(b.system):
            assert "X0" not in b.sets
            continue
        assert b.sets["X0"] == b.system.initial
        if "X0_source" not in b.setup:
            assert b.sets["X0"] == b.sets["X"], bid
    u = benchmarks.get("unicycle_mpc_safe")
    assert u.sets["X0"] == Box([0.3, 0.3, -np.pi / 2], [0.3, 0.3, np.pi / 2])
    assert u.sets["X0"] != u.sets["X"] and u.sets["X"].contains(u.sets["X0"].lo[None])[0]
    with pytest.raises(ValueError, match="X0"):
        Benchmark(
            id="t",
            catalogue_id="T",
            title="t",
            system=u.system,
            sets={"X0": u.sets["X"]},
            spec=Specification("none"),
            tags=(),
            source=u.source,
        )


def test_nonlinear_chain_meets_printed_derivative_bounds():
    b = benchmarks.get("nonlinear_chain_10d")
    rng = np.random.default_rng(5)
    X, U = b.sets["X"].sample(rng, 200), rng.uniform(-1, 1, (200, 10))
    Jx, Ju = _jacobian(b.system.dynamics, X, U)
    i = np.arange(10)
    np.testing.assert_allclose(Jx[:, i, i], 0.5, atol=1e-8)
    assert np.abs(Jx[:, i, (i - 1) % 10]).max() <= 0.1 + 1e-8
    assert np.abs(Jx[:, i, (i + 1) % 10]).max() <= 0.1 + 1e-8
    mask = np.ones((10, 10), bool)
    mask[i, i] = mask[i, (i - 1) % 10] = mask[i, (i + 1) % 10] = False
    assert np.abs(Jx[:, mask]).max() < 1e-8
    np.testing.assert_allclose(Ju, np.broadcast_to(np.eye(10), Ju.shape), atol=1e-8)


def test_thermal_two_zone_matrices():
    b = benchmarks.get("thermal_two_zone")
    eye, zero = np.eye(2), np.zeros((2, 2))
    np.testing.assert_array_equal(_f(b)(eye, zero, zero), [[0.85, 0.05], [-0.25, 0.60]])
    np.testing.assert_array_equal(_f(b)(zero, eye, zero), [[0.15, 0.0], [0.0, 0.10]])
    np.testing.assert_allclose(_f(b)(zero, zero, eye), 0.1 * eye)


def test_acc_force_ifac_is_monotone_in_state_and_input():
    """In the coordinates (z, h, v_f) the Euler step is nondecreasing in x and u."""
    b = benchmarks.get("acc_force_ifac")
    rng = np.random.default_rng(6)
    X, U, W = b.sets["X"].sample(rng, 500), b.sets["U"].sample(rng, 500), b.noise.sample(rng, 500)
    base = _f(b)(X, U, W)
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = 0.01
        assert np.all(_f(b)(X + dx, U, W) >= base - 1e-12)
    assert np.all(_f(b)(X, U + 10.0, W) >= base - 1e-12)
    # saturations: a follower at rest under braking stays at rest, one just above rest
    # stops at 0 (does not go backwards), and the step stays monotone across v_f = 0
    x = np.array([[-20.0, -30.0, 0.0], [-20.0, -30.0, 0.01]])
    nxt = _f(b)(x, [[-4000.0], [-4000.0]], [[0.0], [0.0]])
    np.testing.assert_array_equal(nxt[:, 2], [0.0, 0.0])
    # leader at rest (z = 0) braked stays at rest; just above rest it stops at z = 0
    x = np.array([[0.0, -30.0, 10.0], [-0.01, -30.0, 10.0]])
    nxt = _f(b)(x, [[0.0], [0.0]], [[-4000.0], [-4000.0]])
    np.testing.assert_array_equal(nxt[:, 0], [0.0, 0.0])
    # leader at v_max pushed further stays at v_max
    x = np.array([[-30.0, -30.0, 10.0], [-29.99, -30.0, 10.0]])
    nxt = _f(b)(x, [[0.0], [0.0]], [[2687.9], [2687.9]])
    assert np.all(nxt[:, 0] == -30.0)
    # monotone on a grid that includes the bounds
    g = np.array([[z, -30.0, v] for z in (-30.0, -29.99, -15.0, -0.01, 0.0) for v in (0, 0.01, 15)])
    for u in (-4000.0, 0.0, 2600.0):
        for w in (-4000.0, 0.0, 2600.0):
            base = _f(b)(g, np.full((len(g), 1), u), np.full((len(g), 1), w))
            for j in (0, 2):
                dx = np.zeros(3)
                dx[j] = 0.005
                up = _f(b)(g + dx, np.full((len(g), 1), u), np.full((len(g), 1), w))
                ok = (g + dx)[:, 0] <= 0
                assert np.all(up[ok] >= base[ok] - 1e-12)


def test_acc_force_ifac_hard_braking_breaks_every_moving_corner():
    """Erratum of the IFAC 2026 cruise-control example: under hard braking (w = F_min) no
    certificate of Prop. 3 (corner T in X, input u, f(T, u) + W_u <= T) holds when a car
    moves at the corner.

    With v_l > 0 at T the leader slows down, so z = -v_l grows for every input (also at
    v_l = v_max); with v_l = 0 and v_f > 0 the gap shrinks, so h = -d grows. Only corners
    with both cars at rest survive. (Elementary argument from eqs. (14) to (17), made in
    ddma; see the entry's docstring.)"""
    from ddma.benchmarks import acc_force_ifac as m

    b = benchmarks.get("acc_force_ifac")
    assert any(n.startswith("Erratum (published result)") for n in b.notes)
    assert tuple(b.setup["published_run"]["w_hi"]) == (0.01, 0.01, 0.01)
    rng = np.random.default_rng(7)
    T = b.sets["X"].sample(rng, 400)  # corners in X and in the safe set
    T[:100, 0] = 0.0  # leader at rest, follower moving: h must grow
    T[:100, 2] = rng.uniform(0.01, 30.0, 100)
    T[100:, 0] = np.minimum(T[100:, 0], -0.01)  # leader moving: z must grow
    T[100:120, 0] = -m.V_MAX  # leader at v_max
    T[120:140, 2] = 0.0  # follower at rest, leader moving
    for u in np.linspace(m.F_MIN, m.F_MAX, 41):  # every input on a fine grid of U
        nxt = _f(b)(T, np.full((len(T), 1), u), np.full((len(T), 1), m.F_MIN))
        assert np.all(nxt[:100, 1] > T[:100, 1])
        assert np.all(nxt[100:, 0] > T[100:, 0])
    # a corner with both cars at rest stays put (with an input that does not push)
    rest = np.array([[0.0, -20.0, 0.0]])
    np.testing.assert_array_equal(_f(b)(rest, [[0.0]], [[m.F_MIN]]), rest)


def test_acc_force_ifac_published_setup_is_not_robust():
    """The published run's setup (one leader force per data point, W = [-0.01, 0.01] per
    state coordinate) certifies corners with ``monotone_envelope``; on this seeded sample
    every maximal certified (corner, input) pair has a moving car at its corner, so it
    leaves its lower set in one step when the leader brakes hard (as the test above
    shows in general), and some leave under a random leader force too."""
    from ddma.benchmarks import acc_force_ifac as m
    from ddma.methods.invariance import monotone_envelope

    b = benchmarks.get("acc_force_ifac")
    run = b.setup["published_run"]
    rng = np.random.default_rng(0)
    n = 200  # the paper uses 1000; 200 keeps the test fast and shows the same thing
    X, U, W = b.sets["X"].sample(rng, n), b.sets["U"].sample(rng, n), b.noise.sample(rng, n)
    env = monotone_envelope(
        X, _f(b)(X, U, W), U, run["w_lo"], run["w_hi"], x_hi=[np.inf, -10.0, 30.0],
        u_lo=[m.F_MIN], u_hi=[m.F_MAX],
    )  # fmt: skip
    T, Up = env.pairs_T, env.pairs_U
    assert env.n_corners > 0 and len(T) > 0
    moving = (T[:, 0] < 0) | (T[:, 2] > 0)
    braked = _f(b)(T, Up, np.full((len(T), 1), m.F_MIN))
    assert np.all(np.any(braked > T + 1e-9, axis=1) == moving)
    assert np.all(moving)  # on this sample (both cars at rest has probability 0)
    random = _f(b)(T, Up, b.noise.sample(rng, len(T)))
    assert np.any(np.any(random > T + 1e-9, axis=1))


def test_ifac2026_acc_reproduction(repro):
    """IFAC 2026 controlled-invariance paper, Sec. 6.1 (Fig. 1): with the author's seed and
    the placeholder W = +-0.01, the published 2,334,263 intersections and 61 skyline points
    (with their inputs) are regenerated exactly; hard braking takes every certified pair out
    of its lower set; the sound formulation (leader effect as additive w_z) certifies
    nothing."""
    m = repro("ifac2026_acc_invariant")
    X, U, A, Xn = m.published_data()
    w = np.full(3, m.W_PUBLISHED)
    env = m.envelope(X, U, Xn, -w, w)
    assert env.n_corners == 61 and len(env.pairs_T) == 183
    T, u = m.lexsorted(env.corners, m.corner_inputs(env))
    Tp, up = m.load_published()
    np.testing.assert_allclose(T, Tp, rtol=0, atol=1e-8)  # the original rounds T to 1e-8
    np.testing.assert_allclose(u, up, rtol=0, atol=1e-6)
    assert m.count_valid_intersections(X, Xn, -w, w) == 2334263
    assert m.leaving(env, m.F_MIN) == len(env.pairs_T)
    assert m.leaving_region(env, m.F_MIN) == 119 and m.leaving_region(env, 0.0) == 56
    wlo, whi = m.sound_leader_bounds()
    assert m.envelope(X, U, Xn, wlo, whi).n_corners == 0
    # the leader's effect on z lies in [wlo, whi] in all branches of (16)
    rng = np.random.default_rng(3)
    x = np.c_[rng.uniform(-30, 0, 400), rng.uniform(-50, -10, 400), rng.uniform(0, 30, 400)]
    x[:50, 0], x[50:100, 0] = 0.0, -30.0  # leader at rest, at v_max
    uu, a = rng.uniform(m.F_MIN, m.F_MAX, 400), rng.uniform(m.F_MIN, m.F_MAX, 400)
    dz = m.published_step(x, uu, a)[:, 0] - m.published_step(x, uu, 0.0)[:, 0]
    assert np.all(dz >= wlo[0] - 1e-12) and np.all(dz <= whi[0] + 1e-12)
    # the script's step agrees with the benchmark entry where no velocity is clipped
    b = benchmarks.get("acc_force_ifac")
    mine = m.published_step(X, U[:, 0], A)
    entry = _f(b)(X, U, A[:, None])
    free = (mine[:, 0] < 0) & (mine[:, 0] > -m.V_MAX) & (mine[:, 2] > 0) & (X[:, 2] > 1e-6)
    assert free.sum() > 900
    np.testing.assert_allclose(mine[free], entry[free], rtol=0, atol=1e-12)


def test_vehicle_entries():
    b2, b3 = benchmarks.get("vehicle_ct_saoud"), benchmarks.get("vehicle3d_ct_saoud")
    M, F0, F2 = 1370.0, 51.0709, 0.4161
    f = b2.system.rhs(np.array([10.0, 5.0]), np.array([1000.0]), np.array([7.0]))
    np.testing.assert_allclose(f, [7.0 - 5.0, (1000.0 - F0 - F2 * 25.0) / M])
    assert b2.system.rhs(np.array([10.0, 0.0]), np.array([-500.0]), np.array([0.0]))[1] == 0.0
    # 3D: leader saturates at v_max = 15 when pushed further
    f = b3.system.rhs(np.array([10.0, 5.0, 15.0]), np.array([0.0]), np.array([2687.9]))
    assert f[0] == 10.0 and f[2] == 0.0
    f = b3.system.rhs(np.array([10.0, 5.0, 8.0]), np.array([0.0]), np.array([500.0]))
    np.testing.assert_allclose(f[2], (500.0 - F0 - F2 * 64.0) / M)


def test_dcdc_boost_matrices():
    """The rescaled matrices follow from the printed formulas (Girard et al., Section 5.1)."""
    b = benchmarks.get("dcdc_boost")
    xc, xl, rc, rl, r0, vs = 70.0, 3.0, 0.005, 0.05, 1.0, 1.0
    zero = np.zeros(2)
    for p, A in [
        (1, [[-rl / xl, 0.0], [0.0, -1 / xc / (r0 + rc)]]),
        (
            2,
            [
                [-(rl + r0 * rc / (r0 + rc)) / xl, -r0 / (r0 + rc) / xl / 5],
                [5 * r0 / (r0 + rc) / xc, -1 / xc / (r0 + rc)],
            ],
        ),
    ]:
        b0 = _f(b)(zero, np.array([float(p)]))
        np.testing.assert_allclose(b0, [vs / xl, 0.0])
        cols = [_f(b)(np.eye(2)[j], np.array([float(p)])) - b0 for j in range(2)]
        np.testing.assert_allclose(np.column_stack(cols), A, rtol=1e-12)
    assert b.sets["U"] == FiniteSet([[1.0], [2.0]])
    with pytest.raises(ValueError, match="mode"):
        _f(b)(zero, np.array([3.0]))


def test_unicycle_online_is_euler_of_safe_vector_field():
    s, o = benchmarks.get("unicycle_mpc_safe"), benchmarks.get("unicycle_mpc_online")
    rng = np.random.default_rng(7)
    X, U, W = o.sets["X"].sample(rng, 100), o.sets["U"].sample(rng, 100), o.noise.sample(rng, 100)
    np.testing.assert_allclose(o.system.step(X, U, W), X + 0.2 * s.system.rhs(X, U, W))
    f = s.system.rhs(np.array([0.0, 0.0, 0.0]), np.array([0.5, np.pi / 4]))
    np.testing.assert_allclose(f, [0.5, 0.0, 0.5 / 0.1])


def test_lotka_volterra_reproduction(repro):
    """Embeddings paper, Sec. 7.1 (REPRODUCTION.md note 7): the model the code ran
    (Euler dt = 0.1) certifies boxes that hold on the true dynamics; the printed one none."""
    m = repro("ifac_embeddings_lv")
    # the Jacobian bounds are the exact ranges on X (checked on a grid)
    for dt in (m.DT, 1.0):
        Jlo, Jhi, Ju = m.jacobian_bounds(dt)
        g = np.linspace(0.5, 1.5, 51)
        x1, x2 = (a.ravel() for a in np.meshgrid(g, g))
        d11 = 1 + dt * (1 - 2 * m.A_II * x1 - m.A_IJ * x2)
        d12 = -dt * m.A_IJ * x1
        np.testing.assert_allclose([d11.min(), d11.max()], [Jlo[0, 0], Jhi[0, 0]])
        np.testing.assert_allclose([d12.min(), d12.max()], [Jlo[0, 1], Jhi[0, 1]])
        np.testing.assert_allclose(Ju, dt * np.eye(2))
    # dt = 1 gives the paper's printed derivative bounds
    Jlo, Jhi, _ = m.jacobian_bounds(1.0)
    np.testing.assert_allclose(
        [Jlo[0, 0], Jhi[0, 0], Jlo[0, 1], Jhi[0, 1]], [-1.9, 0.7, -0.3, -0.1]
    )
    pub = m.envelope(*m.published_data())
    assert pub.n_boxes == 279  # the published count, with the author's seed
    assert m.violations(pub, np.random.default_rng(1)) == 0 and m.exact_margin(pub) >= 0
    env = m.envelope(*m.data(0))
    assert env.n_boxes == 202
    assert m.violations(env, np.random.default_rng(1)) == 0
    assert m.exact_margin(env) >= 0
    assert m.envelope(*m.data(0, dt=1.0), dt=1.0).n_boxes == 0


def test_chain_reproduction(repro):
    """Embeddings paper, Sec. 7.2: the open chain the code ran, seed 42, 1000 points,
    certifies exactly the two boxes of Fig. 2, and both hold on the true dynamics."""
    m = repro("ifac_embeddings_chain")
    rng = np.random.default_rng(3)
    X, U = m.OPEN.sets["X"].sample(rng, 4000), m.OPEN.sets["U"].sample(rng, 4000)
    # the script's open chain is the benchmark entry's model
    z = np.zeros((len(X), 1))
    f = 0.5 * X + 0.1 * np.sin(np.hstack([z, X[:, :-1]])) + 0.1 * np.cos(np.hstack([X[:, 1:], z]))
    np.testing.assert_allclose(m.OPEN.system.step(X, U), f + U, atol=1e-14)
    # printed bounds contain the exact derivative ranges on X, which are attained
    for ring in (False, True):
        lo_p, hi_p = m.jacobian_bounds(ring)
        lo_e, hi_e = m.jacobian_bounds(ring, exact=True)
        assert np.all(lo_p <= lo_e) and np.all(hi_e <= hi_p)
    lo_e, hi_e = m.jacobian_bounds(False, exact=True)
    g = np.linspace(-2, 2, 4001)
    for d, k in ((0.1 * np.cos(g), (1, 0)), (-0.1 * np.sin(g), (0, 1))):
        np.testing.assert_allclose([d.min(), d.max()], [lo_e[k], hi_e[k]], atol=1e-6)
    # the interval image is exact: samples stay inside and reach its faces
    lo = np.array([np.linspace(-1.9, 0.2, 10)])
    hi = lo + np.linspace(0.3, 1.7, 10)
    ulo, uhi = -0.05 * np.ones((1, 10)), 0.08 * np.ones((1, 10))
    for ring, sys_ in ((False, m.OPEN.system), (True, m.RING.system)):
        ilo, ihi = m.exact_image(lo, hi, ulo, uhi, ring)
        P = rng.uniform(lo, hi, (200_000, 10))
        Q = sys_.step(P, rng.uniform(ulo, uhi, (200_000, 10)))
        assert np.all(Q >= ilo - 1e-12) and np.all(Q <= ihi + 1e-12)
        assert np.abs(Q.min(0) - ilo).max() < 0.03 and np.abs(Q.max(0) - ihi).max() < 0.03
    # the published run: two boxes, corners as read off Fig. 2, with a positive exact margin
    env = m.envelope(*m.published_data())
    assert env.n_boxes == 2
    assert m.match_figure(env) <= m.FIG2_TOL
    assert m.exact_margin(env) > 0.05
    assert m.violations(env, np.random.default_rng(0), n=5000) == 0
    assert np.all(env.ulo >= m.U_LO) and np.all(env.uhi <= m.U_HI)
    assert m.same_boxes(env, m.envelope(*m.published_data(system=m.RING.system), ring=True))


def test_sample_data_refuses_measurement_noise():
    import dataclasses

    b = benchmarks.get("acc3d_tac")
    noisy = dataclasses.replace(
        b, system=dataclasses.replace(b.system, measurement_noise=Box([-0.1] * 3, [0.1] * 3))
    )
    assert noisy.noise.measurement == Box([-0.1] * 3, [0.1] * 3)
    assert noisy.noise.kind == "bounded"
    with pytest.raises(NotImplementedError, match="measurement noise"):
        noisy.sample_data(np.random.default_rng(0), 5)


def test_factory_system_keeps_given_initial_set():
    """A benchmark on the deprecated factory takes sets["X0"] as the system's initial set."""
    with pytest.warns(DeprecationWarning):
        s = System(lambda x, u, w: x + u, "discrete", 1, 1, 0)
    X0 = Box([0.0], [0.5])
    b = Benchmark(
        id="t",
        catalogue_id="T",
        title="t",
        system=s,
        sets={"X": Box([0.0], [1.0]), "U": Box([0.0], [1.0]), "X0": X0},
        spec=Specification("none"),
        tags=(),
        source=benchmarks.get("lorenz_tac").source,
    )
    assert b.system.initial == X0 and b.sets["X0"] == X0


MAZE = ("vehicle_patrol_reissig", "vehicle_reach_ajeleye", "vehicle_reach_kazemi")


def test_union_set():
    """UnionSet: membership is "in some member", hull of the hulls, equality by members."""
    a, b = Box([0.0, 0.0], [1.0, 1.0]), Box([2.0, 0.0], [3.0, 1.0])
    s = core.UnionSet([a, b])
    assert s.dim == 2 and len(s) == 2
    assert s.contains([2.5, 0.5]) is True and s.contains([1.5, 0.5]) is False
    assert s.contains(np.array([[0.0, 0.0], [1.0, 1.0], [1.01, 0.5]])).tolist() == [
        True,
        True,
        False,
    ]
    assert s.box_hull() == Box([0.0, 0.0], [3.0, 1.0])
    assert s == core.UnionSet([b, a]) and s == core.UnionSet([a, b, a])
    assert s != core.UnionSet([a]) and s != core.UnionSet([a, Box([2.0, 0.0], [3.0, 2.0])])
    assert s.to_dict()["members"][1] == b.to_dict()
    assert isinstance(s, core.BoxBounded) and isinstance(s, core.Euclidean)
    with pytest.raises(ValueError):
        core.UnionSet([])
    with pytest.raises(ValueError):
        core.UnionSet([a, Box([0.0], [1.0])])
    with pytest.raises(TypeError):
        core.UnionSet([core.FiniteSet([[0.0]]), _NoHull()]).box_hull()
    one = core.UnionSet([Box([0.0], [1.0]), Box([2.0], [3.0])])
    assert one.contains(np.array([0.5, 1.5, 2.5])).tolist() == [True, False, True]


class _NoHull:
    dim = 1

    def contains(self, x):
        return np.zeros(np.atleast_2d(x).shape[0], dtype=bool)


def test_maze_obstacles_and_targets():
    """The maze of the SCOTS vehicle example (Reissig et al. 2017, Fig. 6): 15 boxes, the
    start points outside them, the targets reachable (outside the obstacles), and the
    vehicle's vector field of Sec. IX-A."""
    from ddma.benchmarks import vehicle_maze as m

    for bid in MAZE:
        b = benchmarks.get(bid)
        avoid = b.spec.sets["avoid"]
        assert isinstance(avoid, core.UnionSet) and len(avoid) == 15
        assert not avoid.contains(b.sets["X0"].points).any(), bid
        targets = [v for k, v in b.spec.sets.items() if k.startswith("target")]
        for t in targets:
            centre = np.r_[(t.lo[:2] + t.hi[:2]) / 2, 0.0]
            assert not avoid.contains(centre), bid
        # obstacles block the straight line from start to target: x1 = 1.1 is a wall up to 9
        assert avoid.contains([1.1, 4.0, 2.0]) and not avoid.contains([1.1, 9.5, 2.0])
    p = benchmarks.get("vehicle_patrol_reissig")
    assert p.spec.kind == "ltl" and p.reported["transitions"] == 37266181
    assert p.system.disturbance.support == Box(np.zeros(3), np.zeros(3))
    a, k = benchmarks.get("vehicle_reach_ajeleye"), benchmarks.get("vehicle_reach_kazemi")
    assert a.spec.kind == k.spec.kind == "reach_avoid"
    assert a.setup["tau"] == 0.25 and k.setup["tau"] == 0.3
    np.testing.assert_array_equal(a.system.disturbance.support.hi, [0.15, 0.15, 0.015])
    np.testing.assert_array_equal(k.system.disturbance.support.hi, [0.01, 0.0, 0.0])
    # vector field: straight ahead along the heading for u2 = 0, turn rate u1 tan u2
    x = np.array([[1.0, 2.0, np.pi / 2], [0.0, 0.0, 0.0]])
    u = np.array([[0.5, 0.0], [1.0, 0.6]])
    f = p.system.rhs(x, u, np.zeros((2, 3)))
    np.testing.assert_allclose(f[0], [0.0, 0.5, 0.0], atol=1e-15)
    alpha = np.arctan(np.tan(0.6) / 2)
    np.testing.assert_allclose(f[1], [1.0, np.tan(alpha), np.tan(0.6)], rtol=1e-14)
    # the closed-form flow agrees with a fine Runge-Kutta solution
    rng = np.random.default_rng(0)
    xs, us = rng.uniform([0, 0, -3], [10, 10, 3], (20, 3)), rng.uniform(-1, 1, (20, 2))
    us[:3, 1] = 0.0
    ref = xs.copy()
    h = 0.3 / 400
    for _ in range(400):
        ref = core.rk4_step(lambda z, v, _w: m.vector_field(z, v), ref, us, None, h, 1)
    np.testing.assert_allclose(m.flow(xs, us, 0.3), ref, atol=1e-10)


def test_reissig_transition_counts(repro):
    """reproductions/tac2017_reissig.py recounts the abstraction of Reissig et al. 2017,
    Sec. IX-A, with the source's convention (closed cells: touching cells meet): within 5 %
    of the printed 37 266 181 (growth bound L(u)) and 43 288 873 (sup_u L(u)). The gaps,
    +4.3 % and -3.7 %, are not explained (see the script and the entry's notes)."""
    m = repro("tac2017_reissig")
    b = benchmarks.get("vehicle_patrol_reissig")
    n, cells = m.count(m.TOUCH, m.TOUCH)
    assert cells == 65345  # free cells when touching an obstacle counts
    assert abs(n / b.reported["transitions"] - 1) < 0.05
    n_sup, _ = m.count(m.TOUCH, m.TOUCH, sup_l=True)
    assert abs(n_sup / b.reported["transitions_sup_L"] - 1) < 0.05
    # a successor box wholly outside the grid meets no compact cell
    assert m.cells_met_12(np.array([10.2]), np.array([10.5]), m.TOUCH)[0][0] == 0
    assert m.cells_met_12(np.array([-0.5]), np.array([-0.2]), m.TOUCH)[0][0] == 0
