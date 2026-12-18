"""CR-11 follow-up: the other learnt models record the data they rest on.

Minimal and partitioned simulating maps and growth maps (response "tightens": more data
only shrink them), and the sampled growth-bound abstractions of Ajeleye et al. 2023 and
Kazemi et al. 2024 (response "changes": fitted matrices, recomputed after new data).
"""

import numpy as np
import pytest

from ddma import (
    GrowthMap,
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
)
from ddma.core import DataBasis, TransitionData, after_update, row_fingerprints
from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction
from ddma.methods.scenario_growth import FlowLipschitz, build_scenario_abstraction


def _f(X, U):  # monotone in (x, u)
    return np.column_stack(
        [0.5 * X[:, 0] + 0.2 * X[:, 1] + 0.1 * U[:, 0], 0.3 * X[:, 0] + 0.6 * X[:, 1]]
    )


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    U = rng.uniform(-1, 1, (n, 1))
    return TransitionData(X, U, _f(X, U) + rng.uniform(-0.01, 0.01, (n, 2)))


P = RectangularPartition.uniform([-1, -1, -1], [1, 1, 1], [6, 6, 4])


def _zr(d):
    return np.hstack([d.states, d.inputs]), d.successors


def test_partitioned_map_records_its_rows_as_transitions():
    old, new = _data(200, 0), _data(100, 1)
    m = PartitionedSimulatingMap.from_data(*_zr(old), P, -0.01, 0.01)
    b = m.data_basis
    assert isinstance(b, DataBasis) and b.response == "tightens" and b.n == 200
    assert b.same_as(old) and m.guarantee.data is not None
    assert after_update(m.guarantee, old).state == "unchanged"
    whole = old.extend(new)
    v = after_update(m.guarantee, whole)
    assert v.state == "holds" and v.added == 100
    # the update records the new rows too, and the map only shrinks
    lo0, hi0 = m.lower.copy(), m.upper.copy()
    m2 = m.update(*_zr(new))
    assert m2.data_basis.same_as(whole)
    assert np.all(m2.lower >= lo0) and np.all(m2.upper <= hi0)
    # in place, compact and numpy backend record the same set
    m3 = PartitionedSimulatingMap.from_data(*_zr(old), P, -0.01, 0.01, backend="numpy",
                                            compact=True)  # fmt: skip
    m3.intersect_(PartitionedSimulatingMap.from_data(*_zr(new), P, -0.01, 0.01))
    assert np.array_equal(m3.data_basis.fingerprints, m2.data_basis.fingerprints)
    # a removed transition: recompute
    assert after_update(m2.guarantee, old).state == "to_recompute"


def test_map_built_from_bounds_only_records_nothing():
    m = PartitionedSimulatingMap.from_data(*_zr(_data(20, 0)), P, -0.01, 0.01)
    bare = PartitionedSimulatingMap(m.partition, m.lower, m.upper, m.w_lo, m.w_hi, m.signs)
    assert bare.data_basis is None and bare.guarantee.data is None
    # merging with a map that records nothing loses the record (unknown data)
    assert m.intersect(bare).data_basis is None


def test_minimal_simulating_map_records_its_data_and_merge_unions():
    a, b = _data(50, 2), _data(30, 3)
    m = MinimalSimulatingMap(*_zr(a), -0.01, 0.01)
    assert m.data_basis.same_as(a) and m.guarantee.data.response == "tightens"
    mm = m.merge(MinimalSimulatingMap(*_zr(b), -0.01, 0.01))
    assert mm.data_basis.same_as(a.extend(b))
    assert after_update(m.guarantee, a.extend(b)).state == "holds"
    # same set as the partitioned map of the same data
    pm = PartitionedSimulatingMap.from_data(*_zr(a), P, -0.01, 0.01)
    assert np.array_equal(pm.data_basis.fingerprints, m.data_basis.fingerprints)


def test_growth_map_records_part_of_each_transition_with_columns():
    old, new = _data(80, 4), _data(40, 5)
    Pz = RectangularPartition.uniform([-1, -1, -1], [1, 1, 1], [5, 5, 3])

    def fit(d):  # second successor coordinate as a function of (x, u)
        Z, R = _zr(d)
        return Z, R[:, 1]

    g = GrowthMap.from_data(*fit(old), Pz, [0, 0, 0], [1, 1, 0.2], -0.01, 0.01)
    # without columns its rows (z, r) are not whole transitions: ddma cannot match them
    assert after_update(g.guarantee, old.extend(new)).state == "to_recompute"
    g.data_columns = (0, 1, 2, 4)  # x1, x2, u, x2'
    assert g.data_basis.columns == (0, 1, 2, 4)
    assert after_update(g.guarantee, old).state == "unchanged"
    assert after_update(g.guarantee, old.extend(new)).state == "holds"
    g2 = g.copy().update_local(*fit(new), window=1)
    assert g2.data_basis.same_as(old.extend(new)) and g.data_basis.same_as(old)
    # a change in a column the map does not read is not a change for it
    moved = TransitionData(old.states, old.inputs, old.successors + np.array([0.5, 0.0]))
    assert g.data_basis.same_as(moved) and not g.data_basis.same_as(
        TransitionData(old.states, old.inputs, old.successors + np.array([0.0, 0.5]))
    )


def test_columns_fingerprints_and_union():
    d = _data(10, 6)
    full = row_fingerprints(d)
    assert np.array_equal(row_fingerprints(d, (0, 1, 2, 3, 4)), full)
    assert not np.array_equal(row_fingerprints(d, (0, 1, 2, 4)), full)
    with pytest.raises(ValueError):
        row_fingerprints(d, (0, 9))
    with pytest.raises(ValueError):
        DataBasis(full, "tightens", columns=())
    a, b = DataBasis(full[:5], "tightens"), DataBasis(full[3:], "tightens")
    u = a.union(b)
    assert u.n == 10 and u.same_as(d)
    with pytest.raises(ValueError):
        a.union(DataBasis(full, "changes"))
    assert DataBasis(full, "tightens", columns=[0, 4]).to_dict()["columns"] == [0, 4]


TAU = 0.1
A = np.array([[0.9, 0.05], [0.0, 0.8]])


def test_sampled_abstractions_record_their_draws_as_changes():
    X = RectangularPartition.uniform([0, 0], [1, 1], [3, 3])
    inputs = np.array([[0.0, 0.0], [0.05, 0.0]])

    def sim2(x, u):
        return x @ A.T + u

    def sim3(x, u, w):
        return x @ A.T + u + 0.1 * w

    gb = build_growth_bound_abstraction(sim2, X, inputs, [0.01, 0.01], TAU,
                                        LipschitzBounds(1.0, 1.0), k=2,
                                        rng=np.random.default_rng(3), keep_draws=True)  # fmt: skip
    sc = build_scenario_abstraction(sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0),
                                    0.1, 0.1, rng=np.random.default_rng(0), n_samples=7,
                                    keep_draws=True)  # fmt: skip
    for a in (gb, sc):
        b = a.data_basis
        assert b.response == "changes" and b.same_as(a.draws)
        assert a.guarantee.data is b or a.guarantee.data.same_as(a.draws)
        assert after_update(a.guarantee, a.draws).state == "unchanged"
        more = a.draws.extend(_one(a.draws))
        assert after_update(a.guarantee, more).state == "to_recompute"
    # recorded without keeping the draws too
    gb0 = build_growth_bound_abstraction(sim2, X, inputs, [0.01, 0.01], TAU,
                                         LipschitzBounds(1.0, 1.0), k=2)  # fmt: skip
    assert gb0.draws is None and gb0.data_basis.n == X.n_cells * len(inputs) * 4


def _one(d):
    return TransitionData(d.states[:1] + 1e-3, d.inputs[:1], d.successors[:1])


def test_review_fixes_empty_data_columns_and_opt_out():
    # empty data: maps build (all unbounded) and record an empty set
    Pz = RectangularPartition.uniform([-1, -1], [1, 1], [3, 3])
    for backend in ("numpy", "auto"):
        m = PartitionedSimulatingMap.from_data(np.zeros((0, 2)), np.zeros((0, 1)), Pz,
                                               backend=backend)  # fmt: skip
        assert m.data_basis.n == 0 and np.all(np.isinf(m.upper))
    g = GrowthMap(Pz, [0, 0], [1, 1], -0.1, 0.1).update(np.zeros((0, 2)), np.zeros(0))
    assert g.data_basis.n == 0
    # merging maps of different parts of a transition drops (or refuses) the record
    d = _data(20, 7)
    a = PartitionedSimulatingMap.from_data(*_zr(d), P, -0.01, 0.01)
    b = PartitionedSimulatingMap.from_data(*_zr(d), P, -0.01, 0.01)
    b.data_columns = (0, 1, 2, 3, 4)
    assert a.intersect(b).data_basis is None
    ma, mb = MinimalSimulatingMap(*_zr(d), -0.01, 0.01), MinimalSimulatingMap(*_zr(d), -0.01, 0.01)
    mb.data_columns = (0, 1, 2, 3, 4)
    with pytest.raises(ValueError):
        ma.merge(mb)
    # internal maps of other models do not record; opting out of recording
    assert PartitionedSimulatingMap.from_data(*_zr(d), P, record=False).data_basis is None
    X = RectangularPartition.uniform([0, 0], [1, 1], [2, 2])
    gb = build_growth_bound_abstraction(lambda x, u: x @ A.T + u, X, np.zeros((1, 2)),
                                        [0.01, 0.01], TAU, LipschitzBounds(1.0, 1.0), k=2,
                                        record_data=False)  # fmt: skip
    assert gb.data_basis is None and gb.guarantee.data is None
