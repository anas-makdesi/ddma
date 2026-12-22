"""The benchmark records on the core classes (roadmap M1.5, part 2): systems, set views,
the noise view, the deprecated System factory and SetValuedMap."""

import dataclasses

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma.benchmarks import Benchmark, Box, FiniteSet, Source, Specification, System

ALL = benchmarks.ids()
CORE_TYPES = (
    core.DiscreteTimeSystem,
    core.ContinuousTimeSystem,
    core.LinearSystem,
    core.SetValuedMap,
    core.StochasticSystem,
    core.JumpDiffusionSystem,
)


def test_sets_are_the_core_sets():
    assert Box is core.Box and FiniteSet is core.FiniteSet


@pytest.mark.parametrize("bid", ALL)
def test_entry_system_is_a_core_record_and_sets_are_views(bid):
    b = benchmarks.get(bid)
    s = b.system
    assert isinstance(s, CORE_TYPES)
    if isinstance(s, core.SetValuedMap):
        assert b.sets["Z"] is s.domain and core.is_static_map(b)
        assert "X" not in b.sets and "U" not in b.sets
    else:
        assert b.sets["X"] is s.state_space and b.sets["U"] is s.input_space
        assert (s.n_x, s.n_u) == (s.state_space.dim, s.input_space.dim)
        assert len(s.state_names) in (0, s.n_x) and len(s.input_names) in (0, s.n_u)
    # the noise is a view of the system's disturbance; data_law comes from the setup
    W = s.disturbance
    assert b.noise.process is (None if W is None else W.support)
    assert b.noise.distribution is None and b.noise.measurement is None
    in_time = isinstance(s, core.JumpDiffusionSystem)
    random = isinstance(s, core.StochasticSystem) or in_time
    if in_time:
        assert b.noise.random == "continuous_time"
    else:
        assert b.noise.random is (s.law if random else None)
    assert (b.noise.kind == "stochastic") == random == ("stochastic" in b.tags)
    assert b.noise.data_law == b.setup.get("data_law")
    assert s.n_w == (0 if W is None else W.support.dim)
    if core.is_continuous_time(s) and "tau" in b.setup:
        assert b.setup["tau"] > 0  # the period the source sampled with (when it says)


def test_sampling_periods_moved_to_time_domain_or_setup():
    assert benchmarks.get("lorenz_tac").system.time == core.DiscreteTime(period=0.01)
    assert benchmarks.get("unicycle_mpc_online").system.time.period == 0.2
    assert benchmarks.get("acc3d_tac").system.time == core.DiscreteTime()
    assert benchmarks.get("dcdc_boost").setup["tau"] == 0.5
    assert benchmarks.get("vehicle_ct_saoud").setup["tau"] == 0.5


@pytest.mark.parametrize(
    "bid", ["acc3d_tac", "lorenz_tac", "unicycle_mpc_online", "scalar_map_tac", "acc2d_l4dc"]
)
def test_sample_data_is_the_system_draw(bid):
    """Benchmark.sample_data delegates to the core record (same draw order and values)."""
    b = benchmarks.get(bid)
    X, U, Xn = b.sample_data(np.random.default_rng(11), 40)
    s = b.system
    if isinstance(s, core.SetValuedMap):
        d = s.sample_pairs(np.random.default_rng(11), 40)
    else:
        d = s.sample_transitions(
            np.random.default_rng(11),
            40,
            states=b.sets.get("X_data", b.sets["X"]),
            inputs=b.sets.get("U_data", b.sets["U"]),
        )
    for a, c in zip((X, U, Xn), d.arrays()):
        np.testing.assert_array_equal(a, c)


def test_thermal_two_zone_is_a_linear_system():
    from ddma.benchmarks import thermal_two_zone as m

    b = benchmarks.get("thermal_two_zone")
    s = b.system
    assert isinstance(s, core.LinearSystem)
    rng = np.random.default_rng(0)
    X, U = b.sets["X"].sample(rng, 200), b.sets["U"].sample(rng, 200)
    W = b.noise.sample(rng, 200)
    np.testing.assert_array_equal(s.step(X, U, W), m.dynamics(X, U, W))
    # the model contract gives a box containing every successor of a cell
    lo, hi = s.successor_box([-0.5, -0.5], [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0])
    x = Box([-0.5, -0.5], [0.0, 0.0]).sample(rng, 500)
    nxt = s.step(x, U[:1].repeat(500, 0), W[:1].repeat(500, 0))
    assert np.all((nxt >= lo - 1e-12) & (nxt <= hi + 1e-12))


def test_benchmark_validates_system_and_views():
    b = benchmarks.get("acc3d_tac")
    with pytest.raises(ValueError, match="differs"):
        dataclasses.replace(b, sets={**b.sets, "X": Box([0, 0, 0], [1, 1, 1])})
    with pytest.raises(TypeError, match="system must be"):
        dataclasses.replace(b, system=lambda x, u, w: x)
    # an equal (not identical) set is accepted and replaced by the system's own
    same = Box(b.sets["X"].lo, b.sets["X"].hi)
    c = dataclasses.replace(b, sets={**b.sets, "X": same})
    assert c.sets["X"] is c.system.state_space


def test_benchmark_from_core_records_without_view_keys():
    X, U = Box([0, 0], [1, 1]), Box([0], [1])
    s = core.DiscreteTimeSystem(
        lambda x, u, w: 0.5 * x + 0.2 * u + w,
        X,
        U,
        disturbance=core.Uncertainty(support=Box([-0.1] * 2, [0.1] * 2)),
        state_names=("a", "b"),
    )
    b = Benchmark(
        id="t",
        catalogue_id="T",
        title="t",
        system=s,
        sets={},
        spec=Specification("none"),
        tags=(),
        source=Source("makdesi2026synthesis", "test"),
        setup={"data_law": "uniform"},
    )
    assert b.sets["X"] is X and b.sets["U"] is U
    assert b.noise.kind == "bounded" and b.noise.data_law == "uniform"
    Xs, Us, Xn = b.sample_data(np.random.default_rng(0), 5)
    assert Xs.shape == (5, 2) and Us.shape == (5, 1) and Xn.shape == (5, 2)


def test_deprecated_system_factory_returns_core_classes():
    def f(x, u, w):
        return 0.5 * x + u

    with pytest.warns(DeprecationWarning, match="deprecated"):
        d = System(f, "discrete", 1, 1, 0, tau=0.1, state_names=("x",))
    assert isinstance(d, core.DiscreteTimeSystem)
    assert d.time == core.DiscreteTime(period=0.1) and d.state_names == ("x",)
    assert np.all(np.isinf(d.state_space.lo)) and d.n_x == 1 and d.n_w == 0
    np.testing.assert_array_equal(d.step([2.0], [1.0]), [2.0])
    with pytest.warns(DeprecationWarning):
        c = System(f, "continuous", 1, 1, 0)
    assert isinstance(c, core.ContinuousTimeSystem)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="known_part"):
        System(f, "continuous", 1, 1, 0, known_part=lambda x, u: x)
    with pytest.warns(DeprecationWarning):
        m = System(
            lambda x, z, w: z[:, :1] + w,
            "map",
            0,
            2,
            1,
            n_r=1,
            input_space=Box([0, 0], [1, 1]),
            disturbance=Box([-1], [1]),
        )
    assert isinstance(m, core.SetValuedMap) and m.n_r == 1 and m.n_z == 2
    np.testing.assert_array_equal(m.evaluate([0.3, 0.9], [0.5]), [0.8])
    with pytest.warns(DeprecationWarning):
        X = Box([0], [1])
        g = System(f, "discrete", 1, 1, 1, state_space=X, input_space=X, disturbance=X)
    assert g.state_space is X and g.disturbance.support is X


def test_set_valued_map():
    def f(z, w):
        return np.sin(z[:, :1]) + z[:, 1:] + w

    Z = Box([-1, -1], [1, 1])
    m = core.SetValuedMap(f, Z, n_r=1, disturbance=Box([-0.1], [0.1]), name="F")
    assert core.is_static_map(m) and not core.is_discrete_time(m)
    assert (m.n_z, m.n_w, m.n_r, m.n_x, m.n_u) == (2, 1, 1, 0, 2)
    np.testing.assert_allclose(m.evaluate([0.0, 0.5]), [0.5])
    np.testing.assert_allclose(m.evaluate(np.zeros((3, 2)), [0.1]), np.full((3, 1), 0.1))
    d = m.sample_pairs(np.random.default_rng(0), 50)
    X, Zs, R = d.arrays()
    assert X.shape == (50, 0) and Z.contains(Zs).all() and R.shape == (50, 1)
    assert np.all(np.abs(R - f(Zs, np.zeros((50, 1)))) <= 0.1 + 1e-12)
    Zr, Y = d.regression()
    np.testing.assert_array_equal(Zr, Zs) and np.testing.assert_array_equal(Y, R)
    assert m.to_dict() == {
        "type": "set_valued_map",
        "name": "F",
        "domain": Z.to_dict(),
        "disturbance": m.disturbance.to_dict(),
        "n_z": 2,
        "n_w": 1,
        "n_r": 1,
    }
    with pytest.raises(ValueError, match="expected"):
        core.SetValuedMap(lambda z, w: np.zeros((len(z), 2)), Z).evaluate(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="n_w"):
        core.SetValuedMap(f, Z, disturbance=Box([0, 0], [1, 1]), n_w=1)
    with pytest.raises(TypeError, match="callable"):
        core.SetValuedMap(None, Z)
    with pytest.raises(ValueError, match="dimension"):
        core.SetValuedMap(f, object())


def test_names_are_kept_through_sampling():
    c = core.ContinuousTimeSystem(
        lambda x, u, w: -x + u,
        Box([0], [1]),
        Box([0], [1]),
        state_names=("x",),
        input_names=("u",),
    )
    d = c.discretize(0.1)
    assert d.state_names == ("x",) and d.input_names == ("u",)
    lin = core.LinearSystem([[0.5]], [[1.0]], Box([0], [1]), Box([0], [1]), state_names=["x"])
    assert lin.state_names == ("x",) and lin.as_discrete_time_system().state_names == ("x",)
    assert "state_names" not in lin.to_dict()


def test_deprecated_factory_keeps_m03_style_records_working():
    """An M0.3-style call (no spaces) plus the entry's sets gives a record on those sets."""
    X, U = Box([0.0], [1.0]), Box([-1.0], [1.0])
    with pytest.warns(DeprecationWarning):
        s = System(lambda x, u, w: 0.5 * x + 0.1 * u + w, "discrete", 1, 1, 1, disturbance=X)
    b = Benchmark(
        id="t",
        catalogue_id="T",
        title="t",
        system=s,
        sets={"X": X, "U": U},
        spec=Specification("none"),
        tags=(),
        source=Source("makdesi2026synthesis", "test"),
    )
    assert b.system.state_space is X and b.system.input_space is U
    assert b.system.initial is X and b.system.output_space is X
    assert b.noise.kind == "bounded"
    assert b.sample_data(np.random.default_rng(0), 4)[2].shape == (4, 1)
    with pytest.warns(DeprecationWarning):
        m = System(lambda x, z, w: z[:, :1] + w, "map", 0, 2, 1, n_r=1, disturbance=X)
    Z = Box([0, 0], [1, 1])
    bm = dataclasses.replace(b, system=m, sets={"Z": Z})
    assert bm.system.domain is Z and bm.sets["Z"] is Z
    with pytest.warns(DeprecationWarning), pytest.warns(UserWarning, match="setup"):
        System(lambda x, u, w: x, "continuous", 1, 1, 0, tau=0.5)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="known_part"):
        System(lambda x, z, w: z, "map", 0, 1, 0, known_part=lambda x, u: x)


def test_a_single_label_string_is_one_label():
    s = core.DiscreteTimeSystem(
        lambda x, u, w: x, Box([0], [1]), Box([0], [1]), state_names="theta"
    )
    assert s.state_names == ("theta",)
    m = core.SetValuedMap(lambda z, w: z, Box([0], [1]), input_names="z")
    assert m.input_names == ("z",)
