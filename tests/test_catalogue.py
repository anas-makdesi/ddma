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
        with pytest.raises(ValueError, match="tasks the harness does not know"):
            cmp.compare(["scalar_map_thesis"], methods=[name])
    finally:
        catalogue.unregister(name)
    with pytest.raises(ValueError, match="unknown task"):
        cmp.register(name, task="no_such_task")
    with pytest.raises(ValueError, match="non-empty"):
        catalogue.register(name, task="")


def test_unknown_method_lists_known_ones():
    with pytest.raises(KeyError, match="unknown method"):
        catalogue.get_method("no.such.method")
