"""General distance in the core: distance objects, error ranges, per-step precision, step
counters, and the relation side conditions and composition that use them."""

import json

import numpy as np
import pytest

from ddma import core
from ddma.core import (
    AtStep,
    Box,
    Deviation,
    DiscreteMetric,
    Distance,
    ErrorRange,
    FunctionMetric,
    LinearSystem,
    NormMetric,
    PerStep,
    Precision,
    ProductMetric,
    PullbackMetric,
    QuadraticNorm,
    Relation,
    RelationError,
    SameInput,
    WeightedNorm,
    metric,
    metric_from_dict,
    with_step_counter,
)
from ddma.core.relation.relations import _composed_precision, _generic_check


def test_p_norms_and_rows():
    a, b = [0.0, 0.0], [3.0, 4.0]
    assert NormMetric("inf").distance(a, b) == 4.0
    assert NormMetric(2).distance(a, b) == 5.0
    assert NormMetric(1).distance(a, b) == 7.0
    assert NormMetric(3).distance(a, b) == pytest.approx((27 + 64) ** (1 / 3))
    rows = NormMetric(2).distance([[0, 0], [1, 1]], [[3, 4], [1, 1]])
    assert np.allclose(rows, [5.0, 0.0])
    with pytest.raises(ValueError):
        NormMetric(0.5)
    m = NormMetric(2)
    assert m.is_metric and m.norm_induced and m == NormMetric("2")


def test_weighted_norm_is_the_per_output_bound():
    eps = np.array([0.1, 0.5])
    w = WeightedNorm(1 / eps)
    rng = np.random.default_rng(0)
    for _ in range(200):
        y, z = rng.normal(size=2) * 0.3, rng.normal(size=2) * 0.3
        per_output = Distance().matches(y, z, Precision(eps))
        assert per_output == (w.distance(y, z) <= 1.0 + 1e-12)
    with pytest.raises(ValueError):
        WeightedNorm([1.0, 0.0])


def test_quadratic_norm_metric_or_pseudometric():
    M = np.array([[2.0, 0.5], [0.5, 1.0]])
    q = QuadraticNorm(M)
    d = np.array([0.3, -0.2])
    assert q.distance(d, [0, 0]) == pytest.approx(np.sqrt(d @ M @ d))
    assert q.is_metric
    p = QuadraticNorm([[1.0, 0.0], [0.0, 0.0]])
    assert not p.separating and p.distance([0, 1], [0, 2]) == 0.0
    with pytest.raises(ValueError):
        QuadraticNorm([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        QuadraticNorm([[-1.0, 0.0], [0.0, 1.0]])


def test_pullback_reads_a_distance_through_a_map():
    G = np.array([[2.0, 0.0], [0.0, 1.0]])
    m = PullbackMetric(NormMetric("inf"), G)
    assert m.distance([1, 0], [0, 0]) == 2.0
    assert m.separating and m.norm_induced
    proj = PullbackMetric(NormMetric(2), [[1.0, 0.0]])  # forgets the second coordinate
    assert not proj.separating and proj.distance([1, 5], [1, -5]) == 0.0
    f = PullbackMetric(NormMetric(1), np.tanh)
    assert not f.separating and not f.norm_induced
    assert f.distance([0.0], [100.0]) == pytest.approx(1.0)
    assert PullbackMetric(NormMetric(1), np.tanh, injective=True).separating


def test_discrete_product_and_function_metrics():
    assert DiscreteMetric().distance("a", "a") == 0.0
    assert DiscreteMetric().distance([1, 2], [1, 3]) == 1.0
    mixed = ProductMetric((DiscreteMetric(), NormMetric(2)))
    assert mixed.distance(("on", [0.0, 0.0]), ("on", [3.0, 4.0])) == 5.0
    assert mixed.distance(("on", [0.0, 0.0]), ("off", [0.0, 0.0])) == 1.0
    flat = ProductMetric((NormMetric("inf"), NormMetric(1)), "sum", slices=((0, 1), (1, 3)), dim=3)
    assert flat.distance([0, 0, 0], [1, 1, 1]) == 3.0
    assert flat.norm_induced and flat.separating and not mixed.norm_induced
    part = ProductMetric((NormMetric(2),), slices=((0, 2),), dim=3)  # leaves coordinate 2 out
    assert part.distance([0, 0, 0], [0, 0, 5]) == 0.0
    assert not part.separating and not part.norm_induced
    nodim = ProductMetric((NormMetric(2),), slices=((0, 2),))
    assert not nodim.separating and not nodim.norm_induced
    assert np.array_equal(DiscreteMetric().distance([[0, 1], [2, 3]], [[0, 1], [2, 4]]), [0, 1])
    with pytest.raises(ValueError):
        ProductMetric((NormMetric(),), "min")
    f = FunctionMetric(lambda a, b: abs(a - b) ** 0.5, "sqrt", triangle=True)
    assert f.distance(0.0, 4.0) == 2.0
    with pytest.raises(ValueError):
        FunctionMetric(lambda a, b: -1.0).distance(0, 0)


def test_short_forms_and_plain_data():
    assert metric("inf") == NormMetric() and metric("discrete") == DiscreteMetric()
    assert metric(1) == NormMetric(1)
    for m in (
        NormMetric(2),
        WeightedNorm([1.0, 2.0], 1),
        QuadraticNorm(np.eye(2)),
        PullbackMetric(NormMetric(), [[1.0, 1.0]]),
        ProductMetric((DiscreteMetric(), NormMetric()), "sum"),
        ProductMetric((NormMetric(), NormMetric(1)), slices=((0, 1), (1, 2)), dim=2),
        DiscreteMetric(),
    ):
        d = m.to_dict()
        assert json.loads(json.dumps(d)) == d
        assert metric_from_dict(d).to_dict() == d
    with pytest.raises(ValueError):
        metric_from_dict(FunctionMetric(lambda a, b: 0.0).to_dict())


def test_error_range_one_sided_and_not_centred():
    r = ErrorRange([0.1, -np.inf], [0.4, 0.2])
    assert r.contains([0.2, -100.0]) and not r.contains([0.0, 0.0])
    assert not r.exact and np.allclose(r.radius, [0.4, np.inf])
    d = r.to_dict()
    assert json.loads(json.dumps(d)) == d and d["lo"][1] == "-inf"
    with pytest.raises(ValueError):
        ErrorRange([0.5], [0.4])
    with pytest.raises(ValueError):
        ErrorRange([np.inf], [np.inf])


def test_per_step_values():
    p = PerStep((0.0, 0.1, 0.3))
    assert p.horizon == 2 and p.at(1) == 0.1 and not p.exact
    with pytest.raises(ValueError):
        p.at(3)
    with pytest.raises(ValueError):
        PerStep((0.1, ErrorRange([0], [1])))
    with pytest.raises(ValueError):
        PerStep(())
    assert PerStep(([0.0, 0.0], [0.0, 0.0])).exact


def test_precision_values():
    r = ErrorRange([-0.1], [0.3])
    assert not Precision(r).exact and Precision(ErrorRange([0], [0])).exact
    steps = Precision(PerStep((ErrorRange([0], [0]), r)))
    assert steps.per_step and steps.at(1).epsilon == r and steps.at(0).exact
    assert Precision(0.2).at(5).epsilon == 0.2
    d = steps.to_dict()
    assert d["epsilon"]["type"] == "per_step" and json.loads(json.dumps(d)) == d
    with pytest.raises(ValueError):
        Precision([[0.1]])


def test_distance_with_any_metric():
    q = Distance(metric=QuadraticNorm(np.diag([4.0, 1.0])))
    assert q.matches([0, 0], [0.5, 0], Precision(1.0))
    assert not q.matches([0, 0], [0.6, 0], Precision(1.0))
    assert Distance(norm="2").metric == NormMetric(2) and Distance(norm="2").norm == "2"
    assert Distance().norm == "inf" and q.norm is None
    assert q.to_dict()["metric"]["name"] == "quadratic_norm" and "norm" not in q.to_dict()
    with pytest.raises(ValueError):
        Distance(norm="2", metric=NormMetric())
    with pytest.raises(ValueError):
        q.matches([0, 0], [0, 0], Precision([0.1, 0.1]))
    with pytest.raises(ValueError):
        Distance().matches([0], [0], Precision(ErrorRange([0], [1])))
    assert Distance("2") == Distance(metric=NormMetric(2)) != Distance()


def test_deviation_and_at_step():
    dev = Deviation()
    p = Precision(ErrorRange([0.0], [0.3]))
    assert dev.matches([1.2], [1.0], p) and not dev.matches([1.0], [1.2], p)  # concrete first
    with pytest.raises(ValueError):
        dev.matches([1.0], [1.0], Precision(0.1))
    at = AtStep(dev)
    steps = Precision(PerStep((ErrorRange([0], [0]), ErrorRange([0], [0.3]))))
    assert at.matches((1, [1.2]), (1, [1.0]), steps)
    assert not at.matches((0, [1.2]), (0, [1.0]), steps)
    assert not at.matches((1, [1.0]), (0, [1.0]), steps)  # different steps
    with pytest.raises(ValueError):
        AtStep(at)


def _plant(N=3):
    X, U = Box([-1.0, -1.0], [1.0, 1.0]), Box([-1.0], [1.0])
    s = LinearSystem([[0.5, 0.1], [0.0, 0.5]], [[1.0], [0.0]], X, U)
    return s, with_step_counter(s, N)


def test_step_counter_system():
    s, sN = _plant(2)
    assert sN.horizon == 2 and sN.input_space is s.input_space
    z = (0, np.array([0.2, 0.1]))
    assert sN.state_space.contains(z) and sN.initial.contains(z)
    assert not sN.initial.contains((1, np.array([0.2, 0.1])))
    k, y = sN.output(z)
    assert k == 0 and np.allclose(y, [0.2, 0.1])
    k1, x1 = sN.step(z, [0.1])
    assert k1 == 1 and np.allclose(x1, s.step(z[1], [0.1]))
    with pytest.raises(ValueError):
        sN.step((2, z[1]), [0.0])
    with pytest.raises(ValueError):
        with_step_counter(s, -1)
    assert sN.to_dict()["horizon"] == 2


def _rel(match, eps):
    return Relation("alternating_simulation", "abstract", match, Precision(eps), None, SameInput())


def test_side_conditions_of_precision_values():
    s, sN = _plant(2)
    rng = PerStep(tuple(ErrorRange([-0.1, -0.1], [0.2, 0.2]) for _ in range(3)))
    _generic_check(sN, sN, _rel(AtStep(Deviation()), rng))  # fits
    _generic_check(sN, sN, _rel(AtStep(Distance()), PerStep((0.0, 0.1, 0.2))))
    with pytest.raises(RelationError, match="AtStep"):
        _generic_check(s, s, _rel(Distance(), PerStep((0.0, 0.1, 0.2))))
    with pytest.raises(RelationError, match="step counter"):
        _generic_check(s, s, _rel(AtStep(Distance()), 0.1))
    with pytest.raises(RelationError, match="up to step"):
        _generic_check(sN, sN, _rel(AtStep(Distance()), PerStep((0.0, 0.1))))
    with pytest.raises(RelationError, match="error range"):
        _generic_check(s, s, _rel(Deviation(), 0.1))
    with pytest.raises(RelationError, match="not an error range"):
        _generic_check(s, s, _rel(Distance(), ErrorRange([0, 0], [1, 1])))
    with pytest.raises(RelationError, match="default norm"):
        _generic_check(s, s, _rel(Distance(metric=WeightedNorm([1, 2])), [0.1, 0.1]))
    _generic_check(s, s, _rel(Distance(metric=QuadraticNorm(np.eye(2))), 0.3))
    _, s3 = _plant(3)
    with pytest.raises(RelationError, match="horizons"):
        _generic_check(sN, s3, _rel(AtStep(Distance()), 0.1))


def test_composition_adds_precisions_in_one_metric():
    a = _rel(Distance("2"), 0.1)
    b = _rel(Distance("2"), 0.25)
    m, p = _composed_precision(a, b)
    assert m == Distance("2") and p.epsilon == pytest.approx(0.35)
    assert _composed_precision(a, _rel(Distance("inf"), 0.1)) is None
    assert _composed_precision(_rel(Distance("2"), [0.1, 0.1]), b) is None
    one_way = Distance(metric=FunctionMetric(lambda x, y: 0.0, symmetric=False))
    assert _composed_precision(_rel(one_way, 0.1), _rel(one_way, 0.1)) is not None  # triangle
    no_tri = Distance(metric=FunctionMetric(lambda x, y: 0.0, triangle=False))
    assert _composed_precision(_rel(no_tri, 0.1), _rel(no_tri, 0.1)) is None
    m, p = _composed_precision(_rel(core.Equal(), 0.0), _rel(core.Equal(), 0.0))
    assert isinstance(m, core.Equal) and p.exact


def test_registry_states_the_approximate_transfer():
    AS = core.relation_kind("alternating_simulation")
    assert "Def. 9.6" in AS.transfer_conditions and "R-0036" in AS.transfer_conditions
    assert any("Def. 9.6" in c.location for c in AS.sources)
    S = core.relation_kind("simulation")
    assert "Prop. 9.4" in S.transfer_conditions


def test_review_fixes():
    import dataclasses

    col_c, col_a = np.array([[0.0], [0.0]]), np.array([[0.03], [0.04]])
    assert Distance("2").matches(col_c, col_a, Precision(0.05))  # column outputs flatten
    assert dataclasses.replace(Distance(norm="2")) == Distance("2")
    with pytest.raises(ValueError):
        Distance(norm="2", metric=NormMetric())
    with pytest.raises(ValueError):
        PerStep((np.array([0.1, 0.2]), np.array([0.1])))
    with pytest.raises(ValueError):
        ProductMetric((NormMetric(), NormMetric()), slices=(slice(0, 2), slice(2, None)))
    _, sN = _plant(1)
    with pytest.raises(RelationError, match="every step"):
        _generic_check(sN, sN, _rel(AtStep(core.Equal()), PerStep((0.0, 0.5))))
    _generic_check(sN, sN, _rel(AtStep(core.Equal()), PerStep((0.0, 0.0))))
