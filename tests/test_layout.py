"""The package layout (core change 7): where modules live, and that moved paths still load."""

import importlib
import io
import pickle
import pkgutil
import subprocess
import sys

import ddma
from ddma._moved import (
    MOVED,
    MOVED_CORE,
    MOVED_NAMES,
    MOVED_RECIPES,
    new_location,
    new_module,
    old_paths,
)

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


#: the folders of ddma.core, one per part, and the only modules beside them
CORE_FOLDERS = {
    "bound",
    "certificate",
    "controller",
    "finite_model",
    "geometry",
    "goal",
    "guarantee",
    "network",
    "relation",
    "system",
}


def test_the_files_of_the_core_lie_in_folders():
    found = list(pkgutil.iter_modules(ddma.core.__path__))
    assert {m.name for m in found if m.ispkg} == CORE_FOLDERS
    assert {m.name for m in found if not m.ispkg} == {"capability"}


def test_core_modules_exist_at_their_new_place():
    twice = {"ddma.core.rectangular": "ddma.partition", "ddma.core.oracles": "ddma.oracles"}
    for old, new in MOVED_CORE.items():
        importlib.import_module(new)
        assert new_module(old) == new
        # keys of stored runs: the path before the first move
        assert old_paths(new) == twice.get(old, old)


def test_stored_pickles_of_the_flat_core_load():
    from ddma import RectangularPartition
    from ddma.comparison._store import _load_pickle, _stable_repr
    from ddma.core import Box

    for cls, old in ((Box, b"ddma.core.sets"), (RectangularPartition, b"ddma.core.rectangular")):
        data = pickle.dumps(cls, protocol=0)
        assert cls.__module__.encode() in data
        assert _load_pickle(io.BytesIO(data.replace(cls.__module__.encode(), old))) is cls
    assert "ddma.core.sets.Box" in _stable_repr(Box)
    assert "ddma.partition.RectangularPartition" in _stable_repr(RectangularPartition)


def test_every_moved_module_exists_at_its_new_place():
    for old, new in MOVED.items():
        importlib.import_module(new)
        assert new_module(old) == new
        assert old_paths(new) == old
        if old not in MOVED_RECIPES:
            assert old.count(".") == 1  # part 2 moved only top-level modules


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


def test_every_moved_name_exists_at_its_new_place():
    # part 3: names of the split modules of the comparison harness
    for old, new in MOVED_NAMES.items():
        old_mod, _, name = old.rpartition(".")
        new_mod, _, new_name = new.rpartition(".")
        assert hasattr(importlib.import_module(new_mod), new_name), new
        assert new_location(old_mod, name) == (new_mod, new_name)
        assert old_paths(new) == old


def test_stored_pickles_of_split_modules_load():
    from ddma.catalogue._helpers import CellSet
    from ddma.comparison._store import _load_pickle, _stable_repr
    from ddma.methods.grid_reach import ModelGridAbstraction

    for cls, old in (
        (CellSet, b"ddma.comparison._builtin"),
        (ModelGridAbstraction, b"ddma.comparison._reach_growth"),
    ):
        data = pickle.dumps(cls, protocol=0)
        data = data.replace(cls.__module__.encode(), old)
        assert _load_pickle(io.BytesIO(data)) is cls
        assert old.decode() + "." + cls.__name__ in _stable_repr(cls)


def test_recipes_live_next_to_their_methods():
    from ddma import catalogue

    assert all(m.startswith(("ddma.methods.", "ddma.tools.")) for m in catalogue.BUILTIN_RECIPES)
    assert all(m.endswith("_recipe") for m in catalogue.BUILTIN_RECIPES)
    modules = {e.run.__module__ for e in catalogue.methods()}
    assert modules == set(catalogue.BUILTIN_RECIPES)


_IMPORT_FIRST = """
import importlib, sys
module, n = sys.argv[1], int(sys.argv[2])
importlib.import_module(module)  # first, before the catalogue is read
from ddma import catalogue
assert len(catalogue.methods()) == n, len(catalogue.methods())
"""


def test_each_recipe_module_imports_on_its_own():
    # a recipe may be imported first (e.g. when a stored run is unpickled): no import cycle,
    # and the catalogue still loads every entry once
    import subprocess
    import sys

    from ddma import catalogue

    n = len(catalogue.methods())
    for module in catalogue.BUILTIN_RECIPES + (
        "ddma.methods.grid_reach",
        "ddma.catalogue._helpers",
    ):
        out = subprocess.run(
            [sys.executable, "-c", _IMPORT_FIRST, module, str(n)], capture_output=True, text=True
        )
        assert out.returncode == 0, (module, out.stderr[-800:])


def test_ddma_loads_without_scipy():
    """NumPy is the only required package; SciPy is optional and imported where it is used."""
    code = (
        "import sys\n"
        "class NoSciPy:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'scipy':\n"
        "            raise ModuleNotFoundError('SciPy is hidden', name='scipy')\n"
        "sys.meta_path.insert(0, NoSciPy())\n"
        "import ddma, ddma.benchmarks, ddma.catalogue, ddma.comparison\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
