"""Decision diagrams against plain Boolean arrays."""

import copy
import itertools
import pickle

import numpy as np
import pytest

from ddma.numerics import decision_diagrams as dd
from ddma.numerics.decision_diagrams import DecisionDiagrams

SIZES = {"a": 3, "b": 4, "c": 5, "d": 1, "e": 3}
NAMES = list(SIZES)
BACKENDS = ["python"] + (["cpp"] if dd._core is not None else [])


def random_predicate(store, rng, names=None):
    """A random table over some variables, and the same as an array over all of them."""
    if names is None:
        names = [k for k in rng.permutation(NAMES) if rng.random() < 0.6] or ["a"]
    names = [str(k) for k in names]
    t = rng.random([SIZES[k] for k in names]) < rng.choice([0.1, 0.5, 0.9])
    full = np.zeros([SIZES[k] for k in NAMES], bool)
    for idx in np.ndindex(full.shape):
        full[idx] = t[tuple(idx[NAMES.index(k)] for k in names)]
    return store.table(names, t), full


@pytest.fixture(params=itertools.product(BACKENDS, (None, [["c", "a"], ["e"]])))
def store(request):
    backend, order = request.param
    return DecisionDiagrams(SIZES, order, backend=backend)


def test_operations_agree_with_arrays(store):
    rng = np.random.default_rng(0)
    for _ in range(25):
        f, F = random_predicate(store, rng)
        g, G = random_predicate(store, rng)
        axes = [k for k in range(len(NAMES)) if rng.random() < 0.5]
        names = [NAMES[k] for k in axes]
        cases = [
            (f, F),
            (f & g, F & G),
            (f | g, F | G),
            (~f, ~F),
            (f.implies(g), ~F | G),
            (f.exists(names), np.broadcast_to(F.any(axis=tuple(axes), keepdims=True), F.shape)),
            (f.forall(names), np.broadcast_to(F.all(axis=tuple(axes), keepdims=True), F.shape)),
            (
                f.exists(names, also=g),
                np.broadcast_to((F & G).any(axis=tuple(axes), keepdims=True), F.shape),
            ),
        ]
        for h, H in cases:
            assert np.array_equal(h.to_table(NAMES), H)
            assert h.count(NAMES) == H.sum()
            assert h.is_false() == (not H.any())
            assert h.is_true() == H.all()
        assert (f <= g) == bool(np.all(~F | G))
        assert (f == g) == np.array_equal(F, G)


def test_equal_functions_from_different_formulas(store):
    rng = np.random.default_rng(1)
    f, _ = random_predicate(store, rng)
    g, _ = random_predicate(store, rng)
    assert ~(f & g) == (~f | ~g)
    assert f != ~f
    # patterns that stand for no value do not matter
    assert store.between("a", 0, 2) == store.true
    assert store.between("a", 0, 2).is_true()
    assert not store.value("a", 1).is_true()


def test_rename_exchanges_variables(store):
    rng = np.random.default_rng(2)
    f, F = random_predicate(store, rng, ["a", "b", "e"])
    swapped = f.rename({"a": "e", "e": "a"})
    assert np.array_equal(swapped.to_table(NAMES), F.swapaxes(0, 4))
    with pytest.raises(ValueError, match="same name"):
        store.value("a", 1).__and__(store.value("e", 0)).rename({"a": "e"})
    with pytest.raises(ValueError, match="different numbers"):
        f.rename({"a": "b", "b": "a"})


@pytest.mark.parametrize("backend", BACKENDS)
def test_freeing_nodes_keeps_what_is_in_use(backend):
    store = DecisionDiagrams(SIZES, backend=backend)
    store._next_collect = 0
    rng = np.random.default_rng(3)
    kept = []
    for _ in range(40):
        f, F = random_predicate(store, rng)
        if rng.random() < 0.3:
            kept.append((f, F))
        store._next_collect = 0  # free before every operation
        for g, G in kept[-3:]:
            assert np.array_equal((f & g).to_table(NAMES), F & G)
    for f, F in kept:
        assert np.array_equal(f.to_table(NAMES), F)
    before = store._kernel.size()
    del f, g, kept
    store._kernel.collect()
    assert store._kernel.size() < before


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_limit_on_nodes(backend):
    store = DecisionDiagrams({"x": 256, "y": 256}, [["x"], ["y"]], max_nodes=600, backend=backend)
    t = np.random.default_rng(4).random((256, 256)) < 0.5
    with pytest.raises(MemoryError, match="max_nodes"):
        store.table(["x", "y"], t)
    # the store still works
    assert store.between("x", 3, 9).count() == 7


def test_large_relation_is_small_and_counted_exactly():
    n = 1 << 16
    names = [f"x{i}" for i in range(3)]
    store = DecisionDiagrams(dict.fromkeys(names, n), [[k] for k in names])
    # x_i in [1, n - 2] for all i: (n - 2)^3 elements
    f = store.true
    for k in names:
        f = f & store.between(k, 1, n - 2)
    assert f.count() == (n - 2) ** 3
    assert f.n_nodes < 200


def test_wrong_use_is_refused(store):
    with pytest.raises(ValueError, match="unknown"):
        store.table(["z"], [True])
    with pytest.raises(ValueError, match="shape"):
        store.table(["a"], [True])
    with pytest.raises(ValueError, match="between 0 and"):
        store.value("a", 0)(a=[3])
    with pytest.raises(ValueError, match="missing"):
        store.value("a", 0)(b=[1])
    with pytest.raises(TypeError, match="same store"):
        store.true & DecisionDiagrams(SIZES).true
    with pytest.raises(ValueError, match="at least one value"):
        DecisionDiagrams({"a": 0})
    with pytest.raises(ValueError, match="at most once"):
        DecisionDiagrams(SIZES, [["a"], ["a"]])


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_pickled_predicates_share_one_store(backend):
    if backend == "cpp" and dd._core is None:
        pytest.skip("no compiled kernel")
    rng = np.random.default_rng(0)
    store = DecisionDiagrams({"a": 5, "b": 3, "c": 6}, [["c", "a"]], backend=backend)
    F = rng.random((5, 3)) < 0.5
    G = rng.random((3, 6)) < 0.5
    f, g = store.table(("a", "b"), F), store.table(("b", "c"), G)
    f2, g2, again = pickle.loads(pickle.dumps((f, g, f)))
    assert f2.store is g2.store is not store and f2 == again
    assert np.array_equal((f2 & g2).to_table(("a", "b", "c")), F[:, :, None] & G[None])
    assert copy.copy(f2) == f2 and copy.copy(g2) == g2 and copy.copy(f) == f
    assert (f2 | ~f2).is_true() and pickle.loads(pickle.dumps(store.false)).is_false()
    assert np.array_equal(f.to_table(("a", "b")), F)  # the original still works
