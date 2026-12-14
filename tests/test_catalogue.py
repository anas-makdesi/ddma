"""The method catalogue (core change 7): entries live outside the comparison harness."""

import pytest

from ddma import catalogue
from ddma import comparison as cmp


def test_catalogue_is_what_the_harness_reads():
    names = [m.name for m in catalogue.methods()]
    assert names == sorted(names) and len(names) == len(set(names))
    assert [m.name for m in cmp.methods()] == names
    assert cmp.get_method(names[0]) is catalogue.get_method(names[0])
    assert all(isinstance(m, catalogue.MethodEntry) for m in catalogue.methods())


def test_every_entry_has_a_task_the_harness_knows():
    assert {m.task for m in catalogue.methods()} <= set(cmp.tasks())


def test_one_record_named_method():
    import ddma.core

    assert not hasattr(cmp, "Method")
    assert ddma.core.Method is not catalogue.MethodEntry


def test_register_into_catalogue_and_refuse_unknown_task_in_harness():
    name = "test.catalogue_entry"

    @catalogue.register(name, task="no_such_task", description="test")
    def _(view, ctx):
        return catalogue.Outcome(catalogue.GuaranteeSummary("none"))

    try:
        assert catalogue.get_method(name).task == "no_such_task"
        with pytest.raises(ValueError, match="which the harness does not know"):
            cmp.compare(["scalar_map_thesis"], methods=[name])
        with pytest.raises(ValueError, match="which the harness does not know"):
            cmp.run_method(name, "scalar_map_thesis")
        # the whole catalogue: the foreign entry is skipped, not fatal
        res = cmp.compare(["scalar_map_thesis"])
        assert name not in {r.method for r in res.runs} and res.runs
    finally:
        catalogue.unregister(name)
    with pytest.raises(ValueError, match="unknown task"):
        cmp.register(name, task="no_such_task")
    with pytest.raises(ValueError, match="non-empty"):
        catalogue.register(name, task="")


def test_unknown_method_lists_known_ones():
    with pytest.raises(KeyError, match="unknown method"):
        catalogue.get_method("no.such.method")


def test_unregister_unknown_name():
    with pytest.raises(KeyError, match="unknown method"):
        catalogue.unregister("no.such.method")


def test_harness_register_shows_catalogue_signature():
    import inspect

    assert "sources" in inspect.signature(cmp.register).parameters


def test_failed_builtin_load_is_retried(monkeypatch):
    from ddma.catalogue import _registry

    monkeypatch.setattr(_registry, "_state", "unloaded")
    monkeypatch.setattr(_registry, "BUILTIN_RECIPES", ("ddma.no_such_recipe_module",))
    with pytest.raises(ModuleNotFoundError):
        catalogue.methods()
    assert _registry._state == "unloaded"


def test_every_builtin_entry_declares_its_scope():
    """Final pass FP-8 (F-89): every built-in method states which systems it covers."""
    from ddma.core import Scope

    missing = [m.name for m in catalogue.methods() if not isinstance(m.scope, Scope)]
    assert missing == []


def test_harness_refuses_a_system_outside_the_declared_scope():
    from ddma.core import Scope

    name = "test.fp8.scope"
    calls = []

    def run(view, ctx):
        calls.append(view.id)
        return catalogue.Outcome(catalogue.GuaranteeSummary("none"))

    # lorenz_tac has a bounded disturbance; thermal_two_zone too; acc2d_l4dc has none
    entries = ["lorenz_tac", "acc2d_l4dc"]
    for scope, expect in (
        (Scope(disturbance="none"), {"lorenz_tac": "not_applicable", "acc2d_l4dc": "ok"}),
        (Scope(), {"lorenz_tac": "ok", "acc2d_l4dc": "ok"}),
        (Scope(time=("static",)), {"lorenz_tac": "not_applicable", "acc2d_l4dc": "not_applicable"}),
        (None, {"lorenz_tac": "ok", "acc2d_l4dc": "ok"}),
    ):
        catalogue.register(name, task="invariant_set", scope=scope, access="model")(run)
        try:
            res = cmp.compare(entries, methods=[name])
        finally:
            catalogue.unregister(name)
        got = {r.benchmark: r.status for r in res.runs}
        assert got == expect, (scope, got)
        for r in res.runs:
            if r.status == "not_applicable":
                assert r.message.startswith("scope: ")
    with pytest.raises(TypeError, match="scope"):
        catalogue.register(name, task="invariant_set", scope="discrete")


def test_scope_sampled_time_and_description():
    from ddma.benchmarks import get
    from ddma.comparison import sampled_entry
    from ddma.core import Scope

    ct = get("vehicle_reach_course")
    sampled = sampled_entry(ct).system
    s = Scope(time=("sampled",))
    assert s.check(sampled) is None
    assert "sampled continuous-time" in s.check(get("acc2d_l4dc").system)
    assert "continuous-time system" in Scope().check(ct.system)
    assert Scope().check(sampled) is None  # a sampled system is discrete-time
    euler = sampled_entry(get("lorenz_tac")).system  # an Euler step: not a sample of the flow
    assert "sampled continuous-time" in s.check(euler) and Scope().check(euler) is None
    d = Scope(time=("sampled", "static"), disturbance="none").describe()
    assert d.startswith("sampled continuous-time systems or static maps; no disturbance")


def test_methods_using_disturbance_bounds_refuse_an_entry_without_them():
    """FP-8 review: the map, envelope and symbolic recipes read the knowledge's [w_lo, w_hi]."""
    from ddma.benchmarks import get
    from ddma.catalogue._helpers import _needs
    from ddma.catalogue._reach import _needs_reach
    from ddma.comparison import sampled_entry
    from ddma.comparison._core import MethodView

    no_w = MethodView(sampled_entry(get("acc3d_tac")))  # disturbed, no declared bounds
    assert "disturbance bounds" in _needs("w")(no_w)
    assert _needs("w")(MethodView(sampled_entry(get("acc2d_l4dc")))) is None  # w = 0
    assert _needs_reach("w")(MethodView(sampled_entry(get("vehicle_reach_course")))) is None


def test_output_verification_refuses_an_affine_term():
    from dataclasses import replace

    import numpy as np

    from ddma.benchmarks import get
    from ddma.comparison import sampled_entry
    from ddma.comparison._verification import _verification_applies

    b = sampled_entry(get("building_bds01"))
    assert _verification_applies(b) is None
    shifted = replace(b, system=replace(b.system, c=np.ones(b.system.n_x)))
    assert "affine" in _verification_applies(shifted)
