"""Unknown constants versus disturbances (CR-4): ddma.core.system.constants."""

import numpy as np
import pytest

from ddma.core import (
    Box,
    ConstantScope,
    Guarantee,
    ParametricSystem,
    Scope,
    SpecificationSatisfied,
    UnknownConstants,
    consistent_constants,
    constant_scopes,
    for_each_piece,
    register_constant_scope,
    split_box,
)
from ddma.core.system.timedomain import ContinuousTime

T0, F0, F1, F2 = 0.7, 51.0, 1.2567, 0.4342
X = Box([-50.0, 0.0], [-5.0, 30.0])
U = Box([-3.0], [3.0])
VL = Box([5.0], [25.0])
M_RANGE = Box([1000.0], [1400.0])


def drag(v):
    return F0 + F1 * v + F2 * v**2


def cruise(x, u, w, m):
    """Two-state cruise control of TAC 2024 eq. (38), leader speed as the disturbance,
    unknown mass m (ddma's own variant, as in the CR-4 example)."""
    d, v = x[:, 0], x[:, 1]
    return np.stack([d + (v - w[:, 0]) * T0, v + (u[:, 0] - drag(v) / m[:, 0]) * T0], 1)


def family(**kw):
    return ParametricSystem(
        cruise,
        X,
        U,
        constants=UnknownConstants(M_RANGE, names=("m",)),
        disturbance=VL,
        state_names=("d", "v_f"),
        input_names=("u",),
        disturbance_names=("v_l",),
        name="cruise",
        **kw,
    )


def test_member_matches_dynamics():
    fam = family()
    sys = fam.at([1370.0])
    x, u, w = np.array([-20.0, 10.0]), np.array([1.0]), np.array([12.0])
    expect = cruise(x[None], u[None], w[None], np.array([[1370.0]]))[0]
    assert np.allclose(sys.step(x, u, w), expect)
    with pytest.raises(ValueError):
        fam.at([900.0])
    with pytest.raises(ValueError):
        fam.at([1000.0, 1.0])


def test_as_disturbance_contains_every_member():
    fam = family()
    joint = fam.as_disturbance()
    assert joint.n_w == 2
    assert joint.disturbance.support == Box([5.0, 1000.0], [25.0, 1400.0])
    assert joint.disturbance_names == ("v_l", "m")
    rng = np.random.default_rng(0)
    for m in (1000.0, 1234.5, 1400.0):
        x = rng.uniform(X.lo, X.hi, (20, 2))
        u = rng.uniform(U.lo, U.hi, (20, 1))
        w = rng.uniform(VL.lo, VL.hi, (20, 1))
        a = fam.at([m]).step(x, u, w)
        b = joint.step(x, u, np.hstack([w, np.full((20, 1), m)]))
        assert np.allclose(a, b)
    piece = Box([1100.0], [1200.0])
    assert fam.as_disturbance(piece).disturbance.support == Box([5.0, 1100.0], [25.0, 1200.0])


def test_as_disturbance_without_disturbance():
    fam = ParametricSystem(
        lambda x, u, w, lam: x * lam,
        Box([0.0], [1.0]),
        Box([0.0], [1.0]),
        constants=Box([0.5], [0.9]),
    )
    sys = fam.as_disturbance()
    assert sys.n_w == 1
    assert np.allclose(sys.step([1.0], [0.0], [0.7]), [0.7])


def test_augmented_keeps_constant_and_hides_it():
    fam = family()
    aug = fam.augmented()
    assert aug.n_x == 3
    assert aug.state_names == ("d", "v_f", "m")
    z = np.array([-20.0, 10.0, 1250.0])
    nxt = aug.step(z, [0.5], [15.0])
    assert nxt[2] == 1250.0
    assert np.allclose(nxt[:2], fam.at([1250.0]).step(z[:2], [0.5], [15.0]))
    assert np.allclose(aug.output(z), z[:2])
    assert aug.initial == Box([-50.0, 0.0, 1000.0], [-5.0, 30.0, 1400.0])
    # a method whose guarantee is about the state refuses it (the constant is not measured)
    assert Scope(outputs="state").check(aug) is not None


def test_augmented_continuous_time_has_zero_rate():
    fam = ParametricSystem(
        lambda x, u, w, lam: -lam * x,
        Box([-1.0], [1.0]),
        Box([0.0], [0.0]),
        constants=Box([1.0], [2.0]),
        time=ContinuousTime(),
    )
    aug = fam.augmented()
    assert np.allclose(aug.rhs([0.5, 1.5], [0.0]), [-0.75, 0.0])
    assert np.allclose(fam.at([2.0]).rhs([0.5], [0.0]), [-1.0])
    with pytest.raises(TypeError):
        fam.sample_transitions(np.random.default_rng(0), 3, [1.5])


def test_scope_refuses_family():
    fam = family()
    reason = Scope().check(fam)
    assert reason is not None and "unknown constants" in reason
    assert Scope(constants="any").check(fam) is None
    assert Scope().check(fam.as_disturbance()) is None
    assert "unknown constants" in Scope(constants="any").describe()
    with pytest.raises(ValueError):
        Scope(constants="some")


def test_split_box():
    parts = split_box(Box([0.0, 0.0], [2.0, 1.0]), (2, 1))
    assert parts == (Box([0.0, 0.0], [1.0, 1.0]), Box([1.0, 0.0], [2.0, 1.0]))
    assert len(family().split(4)) == 4
    with pytest.raises(ValueError):
        split_box(Box([0.0], [1.0]), 0)


def test_constant_scope_registry_and_describe():
    assert {"varying", "every_value", "data_value"} <= set(constant_scopes())
    sc = ConstantScope("every_value", Box([1000.0], [1100.0]), names=("m",))
    assert sc.describe() == "for every constant m in [1000, 1100]"
    assert sc.to_dict()["kind"] == "every_value"
    with pytest.raises(ValueError):
        ConstantScope("posterior")
    register_constant_scope("test_only_scope", "for tests")
    with pytest.raises(ValueError):
        register_constant_scope("test_only_scope", "again")
    assert ConstantScope("test_only_scope").kind == "test_only_scope"


class _Result:
    def __init__(self, support):
        self.support = support

    @property
    def guarantee(self):
        return Guarantee(SpecificationSatisfied("safety"), sources=())


def test_for_each_piece_records_scope_and_lookup():
    fam = family()
    seen = []

    def solve(sys):
        seen.append(sys.disturbance.support)
        return _Result(sys.disturbance.support)

    out = for_each_piece(fam, 4, solve)
    assert len(out) == 4
    assert seen[0] == Box([5.0, 1000.0], [25.0, 1100.0])
    g = out.guarantees[2]
    assert g.constant_scope.kind == "every_value"
    assert g.constant_scope.support == Box([1200.0], [1300.0])
    assert "for every constant m in [1200, 1300]" in g.describe()
    assert g.to_dict()["constant_scope"]["kind"] == "every_value"
    res, g2 = out.for_value([1370.0])
    assert g2 is out.guarantees[3]
    assert out.index_of([1100.0]) == 0  # a shared face goes to the first piece
    with pytest.raises(ValueError):
        out.for_value([1500.0])
    # a pair (result, guarantee), and a result with no guarantee
    out2 = for_each_piece(fam, [M_RANGE], lambda s: ("r", None))
    assert out2.guarantees == (None,) and out2.results == ("r",)


def _data(m, n=400, seed=1):
    return family().sample_transitions(np.random.default_rng(seed), n, [m])


def _offset(x, u):
    d, v = x[:, 0], x[:, 1]
    return np.stack([d + v * T0, v + u[:, 0] * T0], 1)


def _gain(x, u):
    # lambda = 1/m enters v_f+ as -T0 drag(v) lambda; d+ gets -T0 v_l, a residual
    g = np.zeros((len(x), 2, 1))
    g[:, 1, 0] = -T0 * drag(x[:, 1])
    return g


def test_sample_transitions_records_constants_not_value():
    data = _data(1250.0, n=10)
    assert data.sampling.constants is not None
    assert data.sampling.constants.support == M_RANGE
    assert "1250" not in str(data.sampling.to_dict()["constants"])


def test_consistent_constants_shrinks_and_keeps_truth():
    m_true = 1250.0
    data = _data(m_true)
    inv = Box([1 / 1400.0], [1 / 1000.0])  # lambda = 1/m
    # residual: d+ - offset = -T0 v_l in [-17.5, -3.5]; v_f+ exact up to a tolerance
    tol = 1e-3
    E = Box([-25.0 * T0, -tol], [-5.0 * T0, tol])
    out = consistent_constants(data, _offset, _gain, E, UnknownConstants(inv, names=("1/m",)))
    assert not out.empty
    assert out.contains([1 / m_true])
    assert out.box.hi[0] - out.box.lo[0] < 0.2 * (inv.hi[0] - inv.lo[0])
    lo_m, hi_m = 1 / out.box.hi[0], 1 / out.box.lo[0]
    assert lo_m <= m_true <= hi_m
    g = out.guarantee
    assert g.claim.kind == "constants_contained"
    assert g.status == "published" and g.confidence == 1.0
    uc = out.as_unknown_constants()
    assert uc.support == out.box and uc.names == ("1/m",)
    assert out.as_unknown_constants(hull=False).support is out.polytope


def test_consistent_constants_detects_wrong_model():
    data = _data(1250.0, n=50)
    inv = Box([1 / 1400.0], [1 / 1000.0])
    E = Box([-25.0 * T0, -1e-6], [-5.0 * T0, 1e-6])

    def wrong_offset(x, u):
        return _offset(x, u) + np.array([0.0, 1.0])

    out = consistent_constants(data, wrong_offset, _gain, E, inv)
    assert out.empty and out.box is None and not out.contains([1 / 1250.0])
    with pytest.raises(ValueError):
        out.as_unknown_constants()


def test_consistent_constants_tuple_data_and_shapes():
    rng = np.random.default_rng(3)
    Xd = rng.uniform(-1, 1, (30, 1))
    Ud = np.zeros((30, 0))
    lam = 0.4
    Xn = lam * Xd + rng.uniform(-0.01, 0.01, (30, 1))
    out = consistent_constants(
        (Xd, Ud, Xn),
        lambda x, u: np.zeros_like(x),
        lambda x, u: x,  # (k, n) accepted for one constant
        Box([-0.01], [0.01]),
        Box([0.0], [1.0]),
    )
    assert out.contains([lam]) and out.box.hi[0] - out.box.lo[0] < 0.1
    with pytest.raises(ValueError):
        consistent_constants(
            (Xd, Ud, Xn),
            lambda x, u: np.zeros_like(x),
            lambda x, u: np.zeros((30, 2, 2)),
            Box([-0.01], [0.01]),
            Box([0.0], [1.0]),
        )


def test_shrunk_range_feeds_pieces_with_basis():
    data = _data(1250.0)
    inv = Box([1 / 1400.0], [1 / 1000.0])
    E = Box([-25.0 * T0, -1e-3], [-5.0 * T0, 1e-3])
    cc = consistent_constants(data, _offset, _gain, E, inv)
    lo_m, hi_m = 1 / cc.box.hi[0], 1 / cc.box.lo[0]
    fam = family(constant_names=("m",))
    fam2 = ParametricSystem(
        fam.dynamics,
        X,
        U,
        constants=Box([lo_m], [hi_m]),
        disturbance=VL,
        constant_names=("m",),
    )
    out = for_each_piece(fam2, 2, _Result, basis=cc.guarantee)
    g = out.guarantees[0]
    assert g.constant_scope.basis is cc.guarantee
    assert cc.guarantee in g.depends_on
    assert "(range from data)" in g.describe()


def test_to_dict():
    d = family().to_dict()
    assert d["type"] == "parametric_system" and d["n_lambda"] == 1 and d["n_w"] == 1
    assert d["constant_names"] == ["m"]


def test_unknown_mass_cruise_example():
    """examples/unknown_mass_cruise.py on a coarser grid: every mass range does at least as
    well as the mass taken as a disturbance, the range from data contains the true mass, and
    a result on the shrunk range is never better than knowing the mass."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "unknown_mass_cruise.py"
    spec = importlib.util.spec_from_file_location("unknown_mass_cruise", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    r = ex.run((60, 60, 20))
    assert r["cells"] == 72000
    assert all(b >= r["a"] for b in r["b"])
    assert r["b"] == sorted(r["b"], reverse=True)  # heavier cars brake and speed up less
    lo, hi = r["c_range"]
    assert lo <= ex.M_TRUE <= hi and hi - lo < 20.0
    assert r["b"][2] <= r["c"] <= r["known"]


def test_review_fixes():
    fam = family()
    # the value does not leak through the data record
    data = _data(1250.0, n=5)
    assert "1250" not in str(data.sampling.to_dict())
    # ranges outside Lambda are refused
    with pytest.raises(ValueError):
        fam.as_disturbance(Box([1300.0], [1500.0]))
    with pytest.raises(ValueError):
        fam.augmented(Box([900.0], [1000.0]))
    # default names when the family gives none
    bare = ParametricSystem(
        lambda x, u, w, lam: x * lam,
        Box([0.0], [1.0]),
        Box([0.0], [1.0]),
        constants=Box([0.5], [0.9]),
    )
    assert bare.as_disturbance().disturbance_names == ("lambda_1",)
    assert bare.augmented().state_names == ("x_1", "lambda_1")
    # pieces as numpy counts, as one set; a pair that is not (result, guarantee)
    assert len(for_each_piece(fam, np.array([3]), _Result)) == 3
    one = for_each_piece(fam, Box([1000.0], [1200.0]), _Result, note="n")
    assert len(one) == 1 and one.guarantees[0].constant_scope.note == "n"
    pair = for_each_piece(fam, 2, lambda s: ("controller", "abstraction"))
    assert pair.results[0] == ("controller", "abstraction") and pair.guarantees == (None, None)


def test_consistent_constants_refuses_noisy_states_and_empty_guarantee():
    from ddma.core import Sampling

    data = _data(1250.0, n=20)
    noisy = data.with_sampling(Sampling("iid", measured=("states", "successors")))
    inv = Box([1 / 1400.0], [1 / 1000.0])
    E = Box([-25.0 * T0, -1e-3], [-5.0 * T0, 1e-3])
    with pytest.raises(ValueError, match="measured through noise"):
        consistent_constants(noisy, _offset, _gain, E, inv)
    z = np.zeros((3, 1))
    empty = consistent_constants(
        (z, z, z + 1.0), lambda x, u: x, lambda x, u: x, Box([0.0], [0.5]), Box([0.0], [1.0])
    )
    assert empty.empty
    with pytest.raises(ValueError, match="no value"):
        _ = empty.guarantee
