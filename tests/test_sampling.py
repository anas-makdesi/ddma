"""The data and sampling contract (core change 9): ddma.core.bound.sampling and the new fields of
TransitionData (trajectories, update batches, frames)."""

import pickle

import numpy as np
import pytest

from ddma import transitions_to_data
from ddma.core import (
    ANY_TRUE_TRANSITIONS,
    INDEPENDENT_DRAWS,
    Box,
    DataNeeds,
    DiscreteTimeSystem,
    ImageLaw,
    ProductLaw,
    Sampling,
    SetLaw,
    TransitionData,
    Uncertainty,
    UnknownConstants,
    register_sampling_scheme,
    require,
    sampling_schemes,
)
from ddma.core.bound.sampling import _SCHEMES


def _system(n_w=1):
    def f(x, u, w):
        return 0.5 * x + u + (w if n_w else 0.0)

    return DiscreteTimeSystem(
        f,
        Box([-1.0], [1.0]),
        Box([-0.1], [0.1]),
        disturbance=Box([-0.01], [0.01]) if n_w else None,
        name="half",
    )


# ------------------------------------------------------------------ schemes and records
def test_registry_holds_the_built_in_schemes():
    s = sampling_schemes()
    assert {"unknown", "iid", "per_cell", "trajectory", "exchangeable", "designed"} <= set(s)
    assert s["iid"].independent and s["iid"].exchangeable and s["iid"].random
    assert not s["trajectory"].independent and not s["trajectory"].exchangeable
    assert s["exchangeable"].exchangeable and not s["exchangeable"].independent
    assert not s["designed"].random
    with pytest.raises(TypeError):
        s["new"] = None  # read-only view


def test_register_a_scheme_and_refuse_unknown_names():
    try:
        register_sampling_scheme("mixing", independent=False, description="beta-mixing runs")
        assert Sampling("mixing").scheme == "mixing"
    finally:
        _SCHEMES.pop("mixing", None)
    with pytest.raises(ValueError, match="unknown sampling scheme"):
        Sampling("mixing")
    with pytest.raises(ValueError, match="exchangeable"):
        register_sampling_scheme("bad", independent=True, exchangeable=False, description="")
    with pytest.raises(ValueError):
        register_sampling_scheme("", independent=False, description="")


def test_sampling_record_fields():
    s = Sampling()
    assert s.scheme == "unknown" and not s.independent and s.exact_states and s.law is None
    with pytest.raises(ValueError, match="measured"):
        Sampling(measured=("speed",))
    with pytest.raises(ValueError, match="period"):
        Sampling(period=0.0)
    s = Sampling(
        "iid",
        laws={"z": SetLaw(Box([0.0], [1.0]))},
        constants=UnknownConstants(Box([1.0], [2.0]), names=("mass",)),
        period=0.1,
    )
    assert s.independent and s.period == 0.1 and isinstance(s.law, SetLaw)
    assert "unknown constants" in repr(s) and "period=0.1" in repr(s)
    with pytest.raises(TypeError):
        s.laws["u"] = None  # read-only mapping
    d = s.to_dict()
    assert d["scheme"] == "iid" and d["constants"]["names"] == ["mass"]
    back = Sampling.from_dict(d)
    assert back.scheme == "iid" and back.period == 0.1 and back.laws == {}
    assert "restored from a plain record" in back.note
    assert not Sampling(measured=("states",)).exact_states


def test_laws_sample_and_describe():
    rng = np.random.default_rng(0)
    law = ProductLaw((SetLaw(Box([0.0], [1.0])), SetLaw(Box([5.0, 5.0], [6.0, 6.0]))))
    z = law.sample(rng, 100)
    assert z.shape == (100, 3)
    assert np.all((z[:, 0] >= 0) & (z[:, 0] <= 1))
    assert np.all((z[:, 1:] >= 5) & (z[:, 1:] <= 6))
    img = ImageLaw(law, lambda Z: 2.0 * Z, "double")
    assert np.all(img.sample(rng, 10)[:, 1:] >= 10)
    assert img.to_dict()["map"] == "double"
    assert law.to_dict()["parts"][0]["set"]["type"] == "box"
    with pytest.raises(ValueError):
        ProductLaw(())


# ------------------------------------------------------------------ needs
def test_needs_follow_the_sources():
    iid = TransitionData([[0.0]], [[0.0]], [[0.0]], sampling=Sampling("iid"))
    traj = TransitionData([[0.0]], [[0.0]], [[0.0]], sampling=Sampling("trajectory"))
    plain = TransitionData([[0.0]], [[0.0]], [[0.0]])
    # worst-case models accept any true transitions (ADHS 2024, Sec. 2)
    for d in (iid, traj, plain):
        assert ANY_TRUE_TRANSITIONS.check(d) == []
    # a confidence level needs i.i.d. points (TAC 2024, Prop. 9)
    assert INDEPENDENT_DRAWS.check(iid) == []
    for d in (traj, plain):
        with pytest.raises(ValueError, match="independent identically distributed.*Prop. 9"):
            require(d, INDEPENDENT_DRAWS)
    conformal = DataNeeds(exchangeable=True)
    assert conformal.check(iid) == []
    assert conformal.check(traj)
    assert DataNeeds(schemes=("trajectory",)).check(traj) == []
    assert DataNeeds(schemes=("trajectory",)).check(iid)
    noisy = plain.with_sampling(Sampling("iid", measured=("states", "successors")))
    assert "exact states" in INDEPENDENT_DRAWS.check(noisy)[0]


def test_record_arrays_are_checked_where_methods_take_them():
    only = TransitionData(None, [[0.0]], None, outputs=[[1.0]], successor_outputs=[[1.0]])
    with pytest.raises(ValueError, match="output-only"):
        transitions_to_data(only)
    noisy = TransitionData([[0.0]], [[0.0]], [[0.0]], sampling=Sampling(measured=("states",)))
    with pytest.raises(ValueError, match="exact states"):
        transitions_to_data(noisy)


# ------------------------------------------------------------------ producers
def test_sample_transitions_records_an_iid_draw_and_keeps_the_arrays():
    sys_ = _system()
    a = sys_.sample_transitions(np.random.default_rng(3), 50)
    s = a.sampling
    assert s.scheme == "iid" and s.source == "half.sample_transitions"
    assert isinstance(s.law, ProductLaw) and isinstance(s.disturbance, Uncertainty)
    assert isinstance(s.disturbance.distribution, SetLaw)
    # the record does not change the draw: same arrays as drawing by hand in the same order
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (50, 1))
    U = rng.uniform(-0.1, 0.1, (50, 1))
    W = rng.uniform(-0.01, 0.01, (50, 1))
    assert np.array_equal(a.states, X) and np.array_equal(a.successors, 0.5 * X + U + W)
    require(a, INDEPENDENT_DRAWS)
    # the recorded law draws from the same sets
    z = s.law.sample(np.random.default_rng(0), 200)
    assert z.shape == (200, 2) and np.all(np.abs(z[:, 1]) <= 0.1)


def test_sample_trajectories_chain_and_are_not_iid():
    sys_ = _system()
    d = sys_.sample_trajectories(np.random.default_rng(1), runs=3, length=5)
    assert len(d) == 15 and d.is_trajectory_data and d.sampling.scheme == "trajectory"
    assert set(d.sampling.laws) == {"x0", "u"}
    runs = d.runs()
    assert sorted(runs) == [0, 1, 2]
    for r in runs.values():
        assert np.array_equal(r.successors[:-1], r.states[1:])  # x_k^+ = x_{k+1}
        assert np.array_equal(r.step, np.arange(5))
    assert INDEPENDENT_DRAWS.check(d) and not ANY_TRUE_TRANSITIONS.check(d)
    with pytest.raises(ValueError):
        sys_.sample_trajectories(np.random.default_rng(1), runs=0, length=5)


def test_benchmark_and_map_records():
    from ddma.benchmarks import get as get_benchmark

    b = get_benchmark("acc3d_tac")
    d = b.sample_transitions(np.random.default_rng(0), 20)
    assert d.sampling.scheme == "iid" and d.sampling.source == "benchmark acc3d_tac"
    for x, y in zip(d.arrays(), b.sample_data(np.random.default_rng(0), 20)):
        assert np.array_equal(x, y)
    m = get_benchmark("scalar_map_tac")
    assert m.data_sampling().scheme == "iid" and "sample_pairs" not in m.data_sampling().source
    pairs = m.system.sample_pairs(np.random.default_rng(0), 5)
    assert pairs.sampling.scheme == "iid" and pairs.sampling.source.endswith("sample_pairs")


def test_harness_context_records_its_draw_and_checks_needs():
    from ddma.benchmarks import get as get_benchmark
    from ddma.comparison import Budget, MethodContext, methods
    from ddma.comparison._core import Context

    ctx = Context(get_benchmark("acc3d_tac"), Budget(n_data=30, seed=0))
    assert ctx.sampling.scheme == "iid"
    d = MethodContext(ctx).transitions()
    for x, y in zip(d.arrays(), ctx.data()):
        assert np.array_equal(x, y)
    assert MethodContext(ctx).sampling is ctx.sampling
    ms = methods()
    ms = ms if isinstance(ms, dict) else {m.name: m for m in ms}
    # every method on the data track states what it needs of the shared data
    data_track = [m for m in ms.values() if m.access == "data"]
    assert data_track and all(m.data_needs is not None for m in data_track)
    assert ms["ddma.symbolic.bounded_derivatives.estimated"].data_needs is INDEPENDENT_DRAWS
    assert ms["ddma.minimal_simulating_map"].data_needs is ANY_TRUE_TRANSITIONS


def test_harness_refuses_a_method_whose_needs_the_data_do_not_meet():
    from ddma.benchmarks import get as get_benchmark
    from ddma.comparison import Budget, Outcome, register, run_method, unregister

    @register("test.needs_trajectories", task="model", data_needs=DataNeeds(("trajectory",)))
    def _(view, ctx):  # pragma: no cover - never runs
        return Outcome(None)

    try:
        b = get_benchmark("scalar_map_tac")
        run = run_method("test.needs_trajectories", b, Budget(n_data=10))
        assert run.status == "not_applicable" and "trajectory" in run.message
    finally:
        unregister("test.needs_trajectories")


# ------------------------------------------------------------------ TransitionData fields
def test_trajectory_rows_must_chain():
    X = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="chain"):
        TransitionData(X, [[0.0], [0.0]], [[0.5], [2.0]], run=[0, 0], step=[0, 1])
    with pytest.raises(ValueError, match="twice"):
        TransitionData(X, [[0.0], [0.0]], [[1.0], [2.0]], run=[0, 0], step=[0, 0])
    with pytest.raises(ValueError, match="together"):
        TransitionData(X, [[0.0], [0.0]], [[1.0], [2.0]], run=[0, 0])
    with pytest.raises(ValueError, match="integers"):
        TransitionData(X, [[0.0], [0.0]], [[1.0], [2.0]], run=[0, 0.5], step=[0, 1])
    ok = TransitionData(X, [[0.0], [0.0]], [[1.0], [2.0]], run=[0, 0], step=[0, 1])
    # a subset keeps its indices; rows that no longer meet are not checked
    assert ok.select([1]).step.tolist() == [1]
    with pytest.raises(ValueError, match="per transition"):
        TransitionData(X, [[0.0], [0.0]], [[1.0], [2.0]], times=[0.0])


def test_from_trajectories_with_times():
    xs = np.array([[0.0], [1.0], [3.0]])
    d = TransitionData.from_trajectories(
        [(xs, [[1.0], [2.0]]), (xs[:2], [[1.0]])], times=[[0.0, 0.1, 0.2], [0.0, 0.1]]
    )
    assert d.run.tolist() == [0, 0, 1] and d.step.tolist() == [0, 1, 0]
    assert d.times.tolist() == [0.0, 0.1, 0.0]
    with pytest.raises(ValueError):
        TransitionData.from_trajectories([])
    with pytest.raises(ValueError, match="time stamps"):
        TransitionData.from_trajectories([(xs, [[1.0], [2.0]])], times=[[0.0]])
    with pytest.raises(ValueError, match="run indices"):
        TransitionData([[0.0]], [[0.0]], [[0.0]]).runs()


def test_extend_since_and_sampling_rule():
    sys_ = _system()
    rng = np.random.default_rng(0)
    a = sys_.sample_transitions(rng, 10)
    b = sys_.sample_transitions(rng, 5)
    ab = a.extend(b)
    assert len(ab) == 15 and ab.batch.tolist() == [0] * 10 + [1] * 5
    assert len(ab.since(1)) == 5 and np.array_equal(ab.since(1).states, b.states)
    # ddma cannot tell that two parts are independent draws of one law: unknown by default
    assert ab.sampling.scheme == "unknown"
    assert a.extend(a).sampling.scheme == "unknown"  # repeated rows are not i.i.d.
    assert a.extend(b, sampling=a.sampling).sampling is a.sampling
    abc = ab.extend(b)
    assert abc.batch.max() == 2
    with pytest.raises(ValueError, match="batch"):
        a.since(0)
    with pytest.raises(TypeError):
        a.extend((1, 2, 3))
    t1 = sys_.sample_trajectories(rng, 2, 3)
    t2 = sys_.sample_trajectories(rng, 2, 3)
    t12 = t1.extend(t2)
    assert sorted(t12.runs()) == [0, 1, 2, 3] and t12.sampling.scheme == "trajectory"
    mixed = t1.extend(a)  # plain rows become runs of one step each
    assert len(mixed.runs()) == 2 + 10 and mixed.sampling.scheme == "unknown"


def test_review_findings_pickle_round_trip_concatenate_and_empty():
    import copy

    sys_ = _system()
    rng = np.random.default_rng(0)
    plain = TransitionData(np.zeros((3, 2)), np.zeros((3, 1)), np.zeros((3, 2)))
    for d in (plain, sys_.sample_transitions(rng, 4)):
        assert pickle.loads(pickle.dumps(d)) == d and copy.deepcopy(d) == d
    t = sys_.sample_transitions(rng, 4).transform(np.exp, name="exp")
    assert pickle.loads(pickle.dumps(t)).sampling.frame == ("exp",)
    # every non-default field of the record survives a plain round trip
    noisy = plain.with_sampling(Sampling(measured=("states", "successors"), period=0.5))
    back = TransitionData.from_dict(noisy.to_dict()).sampling
    assert not back.exact_states and back.period == 0.5
    # two trajectory sets numbered from 0 concatenate (runs renumbered)
    t1, t2 = sys_.sample_trajectories(rng, 2, 3), sys_.sample_trajectories(rng, 2, 3)
    assert sorted(TransitionData.concatenate(t1, t2).runs()) == [0, 1, 2, 3]
    # a listed scheme is accepted even when independence is also asked for
    assert DataNeeds(("per_cell",), independent=True).check_sampling(Sampling("per_cell")) == []
    # empty pieces
    empty = plain.select(np.array([], int))
    assert len(empty.transform(lambda X: 2 * X, lambda U: U)) == 0
    one = TransitionData.from_trajectories([(np.zeros((1, 2)), np.zeros((0, 1)))])
    assert len(one) == 0 and one.n_u == 1


def test_concatenate_defaults_to_unknown_sampling():
    d = _system().sample_transitions(np.random.default_rng(0), 4)
    assert TransitionData.concatenate(d, d).sampling.scheme == "unknown"
    assert TransitionData.concatenate(d, sampling=d.sampling).sampling is d.sampling


def test_transform_uses_the_forward_map_and_records_the_frame():
    sys_ = _system()
    d = sys_.sample_transitions(np.random.default_rng(0), 20)
    t = d.transform(lambda X: 3.0 * X + 1.0, name="affine")
    assert np.allclose(t.states, 3 * d.states + 1) and np.allclose(
        t.successors, 3 * d.successors + 1
    )
    assert np.array_equal(t.inputs, d.inputs)
    assert t.sampling.frame == ("affine",) and isinstance(t.sampling.law, ImageLaw)
    z = t.sampling.law.sample(np.random.default_rng(1), 100)
    assert np.all((z[:, 0] >= -2) & (z[:, 0] <= 4))  # image of [-1, 1] under 3x + 1
    t2 = d.transform(lambda X: X, lambda U: -U, name="flip")
    assert np.array_equal(t2.inputs, -d.inputs)
    traj = sys_.sample_trajectories(np.random.default_rng(0), 2, 3).transform(np.exp, name="exp")
    for r in traj.runs().values():
        assert np.array_equal(r.successors[:-1], r.states[1:])
    assert isinstance(traj.sampling.laws["x0"], ImageLaw)
    with pytest.raises(ValueError, match="noise"):
        d.with_sampling(Sampling(measured=("states",))).transform(np.exp)
    only = TransitionData(None, [[0.0]], None, outputs=[[1.0]], successor_outputs=[[1.0]])
    with pytest.raises(ValueError, match="output-only"):
        only.transform(np.exp)
    s = Sampling("iid", laws={"z": SetLaw(Box([0.0], [1.0])), "cells": None})
    assert "not carried" in s.transformed(np.exp, None, "exp", 1).note


def test_records_round_trip_and_pickle():
    d = _system().sample_trajectories(np.random.default_rng(0), 2, 3)
    d = d.extend(d.select([0]), sampling=d.sampling)
    back = TransitionData.from_dict(d.to_dict())
    assert back == d and back.sampling.scheme == "trajectory"
    p = pickle.loads(pickle.dumps(d))
    assert p == d and p.sampling.scheme == "trajectory"
    # plain data keep the old dictionary (MATLAB parity reference unchanged)
    plain = TransitionData([[0.0]], [[0.0]], [[0.0]])
    assert set(plain.to_dict()) == {
        "type", "n", "n_x", "n_u", "n_y", "states", "inputs", "successors", "outputs",
        "successor_outputs",
    }  # fmt: skip
    assert "trajectory" in repr(d) and "batches" in repr(d)
    with pytest.raises(TypeError):
        TransitionData([[0.0]], [[0.0]], [[0.0]], sampling="iid")
