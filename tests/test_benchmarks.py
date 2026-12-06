"""The benchmark entries (ddma.benchmarks) agree with the paper reproduction scripts and
cite entries of docs/references.bib."""

import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks
from ddma.benchmarks import Benchmark, Box, Noise, Specification, System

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


def test_registry():
    assert ALL == [
        "acc2d_l4dc",
        "acc3d_adhs",
        "acc3d_tac",
        "lorenz_tac",
        "scalar_map_tac",
        "scalar_map_thesis",
    ]
    assert benchmarks.ids(tag="bounded_derivatives") == ["lorenz_tac", "scalar_map_thesis"]
    with pytest.raises(KeyError, match="unknown benchmark"):
        benchmarks.get("nope")


@pytest.mark.parametrize("bid", ALL)
def test_entry_is_consistent(bid):
    b = benchmarks.get(bid)
    assert isinstance(b, Benchmark) and b.id == bid
    assert b.source.key in BIB_KEYS
    assert re.search(r"eq\. \(\d", b.source.location), "cite the equation"
    for key in re.findall(r"\[(\w+)\]", b.source.notes + " ".join(b.notes)):
        assert key in BIB_KEYS
    s = b.system
    if s.time == "map":
        assert b.sets["Z"].dim == s.n_u
    else:
        assert b.sets["X"].dim == s.n_x and b.sets["U"].dim == s.n_u
    assert (b.noise.process.dim if b.noise.process else 0) == s.n_w
    for box in b.spec.sets.values():
        assert box.dim == s.n_x
    X, U, Xn = b.sample_data(np.random.default_rng(0), 7)
    assert Xn.shape == (7, s.n_r) and np.all(np.isfinite(Xn))


@pytest.mark.parametrize("bid", [b for b in ALL if benchmarks.get(b).system.time != "map"])
def test_entry_simulates(bid):
    b = benchmarks.get(bid)
    rng = np.random.default_rng(1)
    x0 = b.sets["X"].sample(rng, 1)[0]
    us = b.sets["U"].sample(rng, 5)
    ws = b.noise.sample(rng, 5)
    xs = b.system.simulate(x0, us, ws)
    assert xs.shape == (6, b.system.n_x)
    np.testing.assert_array_equal(xs[1], b.system(x0, us[0], ws[0]))
    np.testing.assert_array_equal(
        xs[1:], np.vstack([b.system(xs[k], us[k], ws[k]) for k in range(5)])
    )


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
    np.testing.assert_array_equal(b.system(X, U, W), m.plant(X, U))
    assert b.sets["X_data"] == Box(m.X_LO, m.X_HI) and b.sets["U_data"] == Box(m.U_LO, m.U_HI)


def test_acc3d_adhs_matches_reproduction(repro):
    m, b = repro("adhs_acc"), benchmarks.get("acc3d_adhs")
    X, U, W = _points(b)
    np.testing.assert_array_equal(b.system(X, U, W), m.plant(X, U, W))
    assert b.sets["X_data"] == Box(m.XD_LO, m.XD_HI) and b.sets["U_data"] == Box(m.UD_LO, m.UD_HI)
    assert b.noise.process == Box(-m.WB * np.ones(3), m.WB * np.ones(3))
    g = b.spec.sets["guarantee"]
    np.testing.assert_array_equal(g.lo[:2], m.A_LO[:2])
    np.testing.assert_array_equal(b.spec.sets["assumption"].hi[2], m.A_HI[2])


def test_acc3d_tac_matches_reproduction(repro):
    m, b = repro("tac_acc"), benchmarks.get("acc3d_tac")
    X, U, W = _points(b)
    np.testing.assert_array_equal(b.system(X, U, W), m.plant(X, U, W[:, 0]))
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
    np.testing.assert_array_equal(b.system(X, U, W), m.lorenz(X, U, W))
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
    x = b.system(np.array([0.0, 1.0, 0.0]), np.zeros(1))
    assert x[0] == pytest.approx(10 * 1 * 0.01)
    assert any("Erratum" in n for n in b.notes)


@pytest.mark.parametrize(
    "bid, script",
    [("scalar_map_tac", "tac_overapproximation"), ("scalar_map_thesis", "thesis_ch3")],
)
def test_scalar_maps_match_reproductions(repro, bid, script):
    m, b = repro(script), benchmarks.get(bid)
    X, Z, W = _points(b)
    np.testing.assert_array_equal(b.system(X, Z, W), m.F(Z)[:, None] + W)
    np.testing.assert_array_equal(b.system(None, Z[0], W[0]), m.F(Z[:1]) + W[0])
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
    with pytest.raises(ValueError, match="empty box"):
        Box([1.0], [0.0])
    with pytest.raises(ValueError, match="time"):
        System(lambda x, u, w: x, "hybrid", 1, 1, 0)
    with pytest.raises(ValueError, match="no state"):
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
