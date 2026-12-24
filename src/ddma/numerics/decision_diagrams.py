"""Decision diagrams: large sets and relations over finite domains, stored without listing them.

A reduced ordered binary decision diagram stores a Boolean function of bits as a graph in which
equal parts are kept once [bryant1986graph]. Two functions are equal exactly when they have the
same node, and "and", "or", "not" and the quantifiers work on the graph, not on the
assignments. A relation with :math:`10^{15}` elements can take a few thousand nodes.

- :class:`DecisionDiagrams` holds the nodes for a list of *variables with a finite domain*
  (sizes of any kind, not only powers of two), each written in binary, most significant bit
  first. The order of the bits decides how large the graphs become: variables listed in the
  same group of ``order`` have their bits interleaved, and the groups follow each other.
- :class:`Diagram` is one predicate over some of these variables, with ``&``, ``|``, ``~``,
  :meth:`~Diagram.exists`, :meth:`~Diagram.forall`, :meth:`~Diagram.count` and so on.

When the size of a domain is no power of two, some bit patterns stand for no value. Quantifiers,
counts and comparisons ignore them, so they never change a result.

Stores and predicates can be pickled; predicates pickled together, in one
call of ``pickle.dump``, share one store afterwards.

The graphs are built by the compiled kernel (``cpp/ddma_diagrams.hpp``) or, without it, by a
plain Python version with the same results (about a hundred times slower).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = ["DecisionDiagrams", "Diagram"]

_LEAF = 2**31 - 1  # level of the two leaves


class _PythonDiagrams:
    """The operations of ``cpp/ddma_diagrams.hpp`` in plain Python (see there)."""

    def __init__(self, max_nodes: int):
        self.max_nodes = int(max_nodes)
        self.nodes = {0: (_LEAF, 0, 0), 1: (_LEAF, 1, 1)}
        self.unique, self.cache, self.refs, self.last = {}, {}, {}, 1

    def size(self):
        return len(self.nodes)

    def ref(self, f):
        self.refs[f] = self.refs.get(f, 0) + 1

    def unref(self, f):
        self.refs[f] -= 1

    def variable(self, v):
        return self._make(v, 0, 1)

    def _make(self, v, a, b):
        if a == b:
            return a
        n = self.unique.get((v, a, b))
        if n is None:
            if len(self.nodes) >= self.max_nodes:
                raise OverflowError("the decision diagrams need more than max_nodes nodes")
            self.last = n = self.last + 1
            self.nodes[n] = (v, a, b)
            self.unique[v, a, b] = n
        return n

    def _split(self, f, v):
        w, a, b = self.nodes[f]
        return (a, b) if w == v else (f, f)

    def ite(self, f, g, h):
        if f < 2:
            return g if f else h
        g, h = 1 if f == g else g, 0 if f == h else h
        if g == h:
            return g
        if g == 1 and h == 0:
            return f
        key = (f, g, h)
        r = self.cache.get(key)
        if r is None:
            v = min(self.nodes[k][0] for k in key)
            (f0, f1), (g0, g1), (h0, h1) = (self._split(k, v) for k in key)
            r = self._make(v, self.ite(f0, g0, h0), self.ite(f1, g1, h1))
            self.cache[key] = r
        return r

    def and_exists(self, f, g, cube):
        if f == 0 or g == 0:
            return 0
        if f == 1 and g == 1:
            return 1
        v = min(self.nodes[f][0], self.nodes[g][0])
        while cube != 1 and self.nodes[cube][0] < v:
            cube = self.nodes[cube][2]
        if cube == 1:
            return self.ite(f, g, 0)
        key = ("exists", min(f, g), max(f, g), cube)
        r = self.cache.get(key)
        if r is None:
            (f0, f1), (g0, g1) = self._split(f, v), self._split(g, v)
            w, _, rest = self.nodes[cube]
            if w == v:
                r = self.and_exists(f0, g0, rest)
                if r != 1:
                    r = self.ite(r, 1, self.and_exists(f1, g1, rest))
            else:
                r = self._make(v, self.and_exists(f0, g0, cube), self.and_exists(f1, g1, cube))
            self.cache[key] = r
        return r

    def rename(self, f, to):
        done = {0: 0, 1: 1}

        def step(k):
            if k not in done:
                v, a, b = self.nodes[k]
                done[k] = self.ite(self.variable(to[v]), step(b), step(a))
            return done[k]

        return step(f)

    def from_table(self, variables, table):
        row = [int(bool(t)) for t in table]
        for v in reversed(variables):
            row = [self._make(v, row[i], row[i + 1]) for i in range(0, len(row), 2)]
        return row[0]

    def count(self, f, variables):
        place = {v: k for k, v in enumerate(variables)}
        place[_LEAF] = len(variables)
        done = {0: 0, 1: 1}

        def rank(k):
            v = self.nodes[k][0]
            if v not in place:
                raise ValueError("vars misses a variable of the function")
            return place[v]

        def step(k):
            if k not in done:
                _, a, b = self.nodes[k]
                r = rank(k) + 1
                done[k] = step(a) * 2 ** (rank(a) - r) + step(b) * 2 ** (rank(b) - r)
            return done[k]

        return float(step(f) * 2 ** rank(f))

    def evaluate(self, f, x):
        out = np.empty(len(x), np.uint8)
        for i, row in enumerate(x):
            k = f
            while k > 1:
                v, a, b = self.nodes[k]
                k = b if row[v] else a
            out[i] = k
        return out

    def _reachable(self, roots):
        seen, stack = set(), list(roots)
        while stack:
            k = stack.pop()
            if k > 1 and k not in seen:
                seen.add(k)
                stack.extend(self.nodes[k][1:])
        return seen

    def support(self, f):
        seen = self._reachable([f])
        return sorted({self.nodes[k][0] for k in seen}), len(seen)

    def dump(self):
        rows = [(k, *t, self.refs.get(k, 0)) for k, t in self.nodes.items() if k > 1]
        rows.sort(key=lambda r: -r[1])
        return np.array(rows, np.int64).reshape(-1, 5)

    def node(self, v, a, b):
        return self._make(v, a, b)

    def collect(self):
        keep = self._reachable([f for f, n in self.refs.items() if n > 0])
        self.refs = {f: n for f, n in self.refs.items() if n > 0}
        self.nodes = {k: t for k, t in self.nodes.items() if k < 2 or k in keep}
        self.unique = {t: k for k, t in self.nodes.items() if k > 1}
        self.cache = {}


class DecisionDiagrams:
    """The store of the predicates over a fixed list of variables with finite domains.

    - ``sizes``: ``{name: number of values}``; the values of a variable are ``0..size-1``.
    - ``order``: groups of names, from the root of the graphs down. The bits of the names of one
      group are interleaved (first the leading bits of all of them), which keeps relations such
      as :math:`y \\approx x` small. Names in no group come last, in one group. Default: one
      group with all names.
    - ``max_nodes``: ``MemoryError`` when the store would need more nodes (24 bytes each, and up
      to 100 MB for tables of earlier results).
    - ``backend``: ``"auto"``, ``"cpp"`` or ``"python"``.
    """

    def __init__(
        self,
        sizes: Mapping[str, int],
        order: Sequence[Sequence[str]] | None = None,
        *,
        max_nodes: int = 50_000_000,
        backend: str = "auto",
    ):
        if backend not in ("auto", "cpp", "python"):
            raise ValueError("backend must be 'auto', 'cpp' or 'python'")
        if backend == "cpp" and _core is None:
            raise RuntimeError("compiled kernel ddma._core is not installed")
        self.sizes = {str(k): int(n) for k, n in sizes.items()}
        if any(n < 1 for n in self.sizes.values()):
            raise ValueError("every variable needs at least one value")
        groups = [list(g) for g in (order or [])]
        named = [name for g in groups for name in g]
        if len(set(named)) != len(named) or not set(named) <= set(self.sizes):
            raise ValueError("order must list names of variables, each at most once")
        groups.append([name for name in self.sizes if name not in named])
        self.order = tuple(tuple(g) for g in groups if g)
        width = {k: math.ceil(math.log2(n)) for k, n in self.sizes.items()}
        self.bits: dict[str, list[int]] = {k: [] for k in self.sizes}
        level = 0
        for g in self.order:
            # align the last bits: neighbours in value differ in the same, deepest levels
            top = max(width[k] for k in g)
            for b in range(top):
                for k in g:
                    if b >= top - width[k]:
                        self.bits[k].append(level)
                        level += 1
        self.n_bits = level
        self.backend = "python" if backend == "python" or _core is None else "cpp"
        self.max_nodes = int(max_nodes)
        self._start()

    def _start(self):
        kernel = _PythonDiagrams if self.backend == "python" else _core.Diagrams
        self._kernel = kernel(self.max_nodes)
        self._next_collect = 1 << 20
        self._cubes: dict = {}
        self._loaded: dict = {}
        self.true = Diagram(self, 1)
        self.false = Diagram(self, 0)
        self._valid = {
            k: self.table([k], np.arange(2 ** len(self.bits[k])) < n, _raw=True)
            for k, n in self.sizes.items()
        }

    def __getstate__(self) -> dict:
        self._cubes = {}
        self._kernel.collect()
        keep = ("sizes", "order", "bits", "n_bits", "backend", "max_nodes")
        return {k: getattr(self, k) for k in keep} | {"nodes": np.asarray(self._kernel.dump())}

    def __setstate__(self, state: dict) -> None:
        rows = state["nodes"]
        self.__dict__.update({k: v for k, v in state.items() if k != "nodes"})
        if _core is None:
            self.backend = "python"
        self._start()
        new = {0: 0, 1: 1}
        for old, v, lo, hi, _ in rows.tolist():  # children come before their parents
            new[old] = self._kernel.node(v, new[lo], new[hi])
        # the predicates that were held when the store was written, by their old numbers
        held = [0, 1, *rows[rows[:, 4] > 0, 0].tolist()]
        self._loaded = {old: Diagram(self, new[old]) for old in held}

    # ------------------------------------------------------------------ building predicates
    def _run(self, op, *args) -> Diagram:
        k = self._kernel
        if k.size() > self._next_collect:
            k.collect()
            self._next_collect = max(1 << 20, 2 * k.size())
        try:
            try:
                return Diagram(self, getattr(k, op)(*args))
            except OverflowError:  # full: free what is no longer needed and try once more
                k.collect()
                return Diagram(self, getattr(k, op)(*args))
        except OverflowError as e:
            raise MemoryError(str(e)) from None

    def _names(self, names) -> tuple:
        names = (names,) if isinstance(names, str) else tuple(names)
        missing = [k for k in names if k not in self.sizes]
        if missing:
            raise ValueError(f"unknown variables {missing}")
        return names

    def _levels(self, names) -> list[int]:
        return sorted(b for k in set(self._names(names)) for b in self.bits[k])

    def _cube(self, names) -> Diagram:
        levels = tuple(self._levels(names))
        c = self._cubes.get(levels)
        if c is None:
            c = self.true
            for v in reversed(levels):
                bit = self._run("variable", v)  # held here, so that its node is not freed
                c = self._run("ite", bit.node, c.node, 0)
            self._cubes[levels] = c
        return c

    def valid(self, names) -> Diagram:
        """The bit patterns that stand for a value of every variable in ``names``."""
        out = self.true
        for k in self._names(names):
            out = out & self._valid[k]
        return out

    def table(self, names: Sequence[str], values, *, _raw: bool = False) -> Diagram:
        """The predicate with the Boolean array ``values`` (one axis per name, in this order,
        of length ``sizes[name]``)."""
        names = self._names(names)
        if len(set(names)) != len(names):
            raise ValueError("a name is listed twice")
        t = np.asarray(values, bool)
        if not names and t.shape == ():
            return self.true if t else self.false
        full = tuple(2 ** len(self.bits[k]) for k in names)
        if not _raw:
            shape = tuple(self.sizes[k] for k in names)
            if t.shape != shape:
                raise ValueError(f"values must have shape {shape}, got {t.shape}")
            t = np.pad(t, [(0, f - s) for f, s in zip(full, shape)])
        levels = [b for k in names for b in self.bits[k]]
        t = t.reshape((2,) * len(levels)).transpose(np.argsort(levels))
        return self._run("from_table", sorted(levels), t.astype(np.uint8).ravel())

    def value(self, name: str, value: int) -> Diagram:
        """The predicate "``name`` has this value"."""
        return self.between(name, value, value)

    def between(self, name: str, first: int, last: int) -> Diagram:
        """The predicate ``first <= name <= last`` (value numbers)."""
        k = np.arange(self.sizes[self._names(name)[0]])
        return self.table([name], (first <= k) & (k <= last))

    def _bit_rows(self, values: Mapping[str, np.ndarray]) -> np.ndarray:
        cols = [np.asarray(v, np.int64).ravel() for v in values.values()]
        x = np.zeros((max((c.size for c in cols), default=1), self.n_bits), np.uint8)
        for k, c in zip(self._names(values), cols):
            if np.any((c < 0) | (c >= self.sizes[k])):
                raise ValueError(f"values of {k!r} must lie between 0 and {self.sizes[k] - 1}")
            for i, b in enumerate(reversed(self.bits[k])):
                x[:, b] = (c >> i) & 1
        return x


class Diagram:
    """One predicate of a :class:`DecisionDiagrams` store (made by the store, not by hand).

    ``f & g``, ``f | g``, ``~f`` and ``f <= g`` ("f implies g" for all values) combine
    predicates of the same store; ``f == g`` asks whether they agree for all values."""

    __slots__ = ("store", "node", "__weakref__")

    def __init__(self, store: DecisionDiagrams, node: int):
        self.store, self.node = store, int(node)
        store._kernel.ref(self.node)

    def __copy__(self) -> Diagram:
        return Diagram(self.store, self.node)

    def __reduce__(self):
        return _held, (self.store, self.node)

    def __del__(self):
        try:
            self.store._kernel.unref(self.node)
        except AttributeError:  # pragma: no cover - interpreter shutdown, failed __init__
            pass

    def _other(self, g) -> int:
        if not isinstance(g, Diagram) or g.store is not self.store:
            raise TypeError("both predicates must belong to the same store")
        return g.node

    def __and__(self, g) -> Diagram:
        return self.store._run("ite", self.node, self._other(g), 0)

    def __or__(self, g) -> Diagram:
        return self.store._run("ite", self.node, 1, self._other(g))

    def __invert__(self) -> Diagram:
        return self.store._run("ite", self.node, 0, 1)

    def implies(self, g) -> Diagram:
        """The predicate "f implies g"."""
        return self.store._run("ite", self.node, self._other(g), 1)

    def __le__(self, g) -> bool:
        return (self & ~g).is_false()

    def __eq__(self, g) -> bool:
        if not isinstance(g, Diagram) or g.store is not self.store:
            return NotImplemented
        return self.node == g.node or (self <= g and g <= self)

    __hash__ = None

    def is_false(self) -> bool:
        """True when no values satisfy the predicate."""
        if self.node == 0:
            return True
        return (self & self.store.valid(self.variables)).node == 0

    def is_true(self) -> bool:
        """True when all values satisfy the predicate."""
        return (~self).is_false()

    @property
    def variables(self) -> tuple:
        """The variables the predicate depends on."""
        used = set(self.store._kernel.support(self.node)[0])
        return tuple(k for k, b in self.store.bits.items() if used.intersection(b))

    @property
    def n_nodes(self) -> int:
        """Number of nodes of the graph (the two leaves not counted)."""
        return self.store._kernel.support(self.node)[1]

    def exists(self, names, also: Diagram | None = None) -> Diagram:
        """The predicate "for some values of ``names``: f (and ``also``)"; the conjunction is
        not built first."""
        s = self.store
        valid = s.valid(names)
        g = valid if also is None else valid & also
        return s._run("and_exists", self.node, g.node, s._cube(names).node)

    def forall(self, names) -> Diagram:
        """The predicate "for all values of ``names``: f"."""
        return ~((~self).exists(names))

    def count(self, names=None) -> float:
        """Number of values of the variables ``names`` (default: those f depends on) that
        satisfy f, as a float; exact up to :math:`2^{53}`."""
        names = self.variables if names is None else self.store._names(names)
        f = self & self.store.valid(names)
        return self.store._kernel.count(f.node, self.store._levels(names))

    def rename(self, names: Mapping[str, str]) -> Diagram:
        """The predicate with variables exchanged for others of the same size, all at once.
        A new name must not be a variable of f that keeps its own name."""
        s = self.store
        old, new = s._names(names), s._names(names.values())
        kept = set(self.variables) - set(old)
        if len(set(new)) != len(new) or kept & set(new):
            raise ValueError("two variables would get the same name")
        to = list(range(s.n_bits))
        for a, b in zip(old, new):
            if s.sizes[a] != s.sizes[b]:
                raise ValueError(f"{a!r} and {b!r} have different numbers of values")
            for i, j in zip(s.bits[a], s.bits[b]):
                to[i] = j
        return s._run("rename", self.node, to)

    def __call__(self, **values) -> np.ndarray:
        """Truth values for rows of value numbers, one array per variable (arrays of length 1 or
        plain numbers are repeated): ``f(x=[0, 1], y=3)``."""
        missing = set(self.variables) - set(values)
        if missing:
            raise ValueError(f"values are missing for {sorted(missing)}")
        arrays = np.broadcast_arrays(*(np.atleast_1d(v) for v in values.values()))
        rows = self.store._bit_rows(dict(zip(values, arrays)))
        return np.asarray(self.store._kernel.evaluate(self.node, rows)).astype(bool)

    def to_table(self, names: Sequence[str]) -> np.ndarray:
        """The Boolean array of the predicate, one axis per name (small domains only)."""
        names = self.store._names(names)
        shape = tuple(self.store.sizes[k] for k in names)
        idx = np.indices(shape).reshape(len(names), -1)
        return self(**dict(zip(names, idx))).reshape(shape)

    def __repr__(self) -> str:
        return f"Diagram({', '.join(self.variables)}; {self.n_nodes} nodes)"


def _held(store: DecisionDiagrams, node: int) -> Diagram:
    """The predicate with the number ``node`` in a store that was just loaded (pickle)."""
    return Diagram(store, store._loaded[node].node)
