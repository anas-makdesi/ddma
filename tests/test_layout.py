"""The package layout (core change 7): where modules live, and that moved paths still load."""

import importlib
import io
import pickle
import pkgutil

import ddma
from ddma._moved import MOVED, new_module, old_paths

#: the only top-level modules and packages (private ones start with "_")
TOP_LEVEL = {
    "benchmarks",
    "catalogue",
    "comparison",
    "core",
    "methods",
    "monitor",
    "numerics",
    "plotting",
    "synthesis",
    "threads",
    "tools",
}


def test_top_level_shows_the_structure():
    public = {m.name for m in pkgutil.iter_modules(ddma.__path__) if not m.name.startswith("_")}
    assert public == TOP_LEVEL


def test_every_moved_module_exists_at_its_new_place():
    for old, new in MOVED.items():
        importlib.import_module(new)
        assert new_module(old) == new
        assert old_paths(new) == old
        assert old.count(".") == 1  # only top-level modules moved


def test_stored_pickles_with_old_paths_load():
    from ddma.comparison._store import _load_pickle
    from ddma.methods.symbolic import LipschitzGrowthBound

    data = pickle.dumps(LipschitzGrowthBound, protocol=0)  # text form: paths editable
    data = data.replace(b"ddma.methods.symbolic", b"ddma.symbolic")
    assert b"ddma.symbolic" in data
    assert _load_pickle(io.BytesIO(data)) is LipschitzGrowthBound


def test_run_keys_write_old_paths():
    from ddma.comparison._store import _stable_repr
    from ddma.methods.symbolic import LipschitzGrowthBound

    assert "ddma.symbolic.LipschitzGrowthBound" in _stable_repr(LipschitzGrowthBound)
    assert "ddma.methods" not in _stable_repr(LipschitzGrowthBound)


def test_stored_pickles_with_new_paths_load():
    from ddma.comparison._store import _load_pickle
    from ddma.synthesis.controllers import Controller
    from ddma.synthesis.games import Arena
    from ddma.tools.reach.cora import CORAOracle

    for cls in (Controller, Arena, CORAOracle):
        assert _load_pickle(io.BytesIO(pickle.dumps(cls))) is cls
    assert new_module("ddma.reach_tools.cora") == "ddma.tools.reach.cora"
