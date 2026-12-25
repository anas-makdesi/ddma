"""The method profiler in benchmarks/profile_methods.py: stage rules and one real run."""

import importlib.util
import pathlib
import sys

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "profile_methods.py"
_spec = importlib.util.spec_from_file_location("profile_methods", _PATH)
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


@pytest.mark.parametrize(
    "stack, stage",
    [
        # harness phases win over the method's frames
        ([("comparison._core", "run_method"), ("comparison._core", "data")], "data"),
        ([("comparison._tasks", "_evaluate"), ("synthesis", "safety")], "evaluation"),
        # innermost matching ddma frame
        (
            [("comparison._x", "run"), ("synthesis", "safety"), ("abstraction", "_fill_rows")],
            "transitions",
        ),
        (
            [
                ("comparison._x", "run"),
                ("growth_bound", "build_growth_bound_abstraction"),
                ("growth_bound", "fit_growth_matrix"),
                (None, "lstsq"),
            ],
            "estimation",
        ),
        (
            [("comparison._x", "run"), ("multilayer", "multilayer_safety"), ("multilayer", "cpre")],
            "synthesis",
        ),
        ([("comparison._x", "run"), ("reach_tools.cora", "reach")], "transitions"),
        ([("comparison._x", "run"), ("reduction", "balanced_truncation")], "certificates"),
        ([("comparison._x", "run"), (None, "helper")], "other"),
    ],
)
def test_classify(stack, stage):
    assert pm.classify(stack) == stage


def test_memory_without_the_unix_module(monkeypatch):
    """Windows has neither /proc nor ``resource``: the memory is 0, not an error."""

    def no_file(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(pm, "open", no_file, raising=False)
    monkeypatch.setitem(sys.modules, "resource", None)
    assert pm._rss() == 0


@pytest.mark.parametrize("interval", [0.001, 60.0])  # 60 s: no sample at all
def test_profile_one_run(interval):
    r = pm.profile_one("ddma.symbolic.monotone", "acc2d_l4dc", "quick", interval=interval)
    assert r["status"] == "ok"
    assert set(r["stages_s"]) == set(pm.STAGES)
    assert sum(r["stages_s"].values()) == pytest.approx(r["wall_s"], rel=1e-6)
    assert r["peak_rss_delta_mb"] >= 0
    md = pm.to_markdown([r])
    assert "ddma.symbolic.monotone" in md
