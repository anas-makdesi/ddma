"""Product sets :math:`X_1 \\times \\dots \\times X_N` (core change "modes, products and
interconnection", design page *Modes, products and interconnection*).

Products appear wherever systems are combined: the state set :math:`X_a \\times X_b` and the
input set :math:`U_a \\times U_b` of a composition (Tabuada 2009, Def. 1.6; the state and
internal-variable sets :math:`X_1 \\times X_2`, :math:`V_1 \\times V_2` of Reissig et al.
2017, Def. III.2, III.3), the input set :math:`U = C \\times D` of a system with control and
disturbance inputs (Tabuada 2009, Sec. 6.1), and the input set "mode and control input" of a
switched system whose modes are labels (Girard, Pola and Tabuada 2010, Def. 2.1 and the
system :math:`T_{\\tau}(\\Sigma)` of Sec. 4). A product is a set like any other: it promises
a membership test, and offers the capabilities its factors all offer.

**Element layout** (a ddma convention). When every factor is Euclidean (has a dimension), an
element is one vector, the factors' coordinates one after the other in factor order, and a
batch is an array of rows: the layout every kernel of ddma already reads, so a product of
boxes can be the state set of a :class:`~ddma.core.DiscreteTimeSystem`. Otherwise (a factor
of modes or cell indices, say) an element is a tuple with one entry per factor, and a batch
is a tuple of per-factor batches of equal length. :meth:`ProductSet.split` and
:meth:`ProductSet.join` convert between an element and its parts in both layouts.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from ..capability import has
from .sets import Box, BoxBounded, Enumerable, Euclidean, Sampleable, SupportFunction, same_set

__all__ = ["ProductSet", "product"]


class ProductSet:
    """The Cartesian product of ``factors`` (any sets), with optional factor ``names``.

    Capabilities (declared by :meth:`capabilities`, so :func:`ddma.core.has` answers them):
    :class:`~ddma.core.Euclidean` when every factor is Euclidean (``dim`` is the sum),
    :class:`~ddma.core.BoxBounded` and :class:`~ddma.core.SupportFunction` when, in addition,
    every factor offers them, :class:`~ddma.core.Sampleable` and
    :class:`~ddma.core.Enumerable` when every factor does.
    """

    def __init__(self, factors, names=None):
        fs = tuple(factors)
        if not fs:
            raise ValueError("a product needs at least one factor")
        for f in fs:
            if not callable(getattr(f, "contains", None)):
                raise TypeError(f"factor {f!r} is not a set (it has no contains)")
        self.factors = fs
        if names is None:
            names = ()
        names = tuple(str(n) for n in names)
        if names and len(names) != len(fs):
            raise ValueError(f"{len(names)} names for {len(fs)} factors")
        if len(set(names)) != len(names):
            raise ValueError("factor names must be distinct")
        self.names = names
        self.flat = all(has(f, Euclidean) for f in fs)
        if self.flat:
            dims = [int(f.dim) for f in fs]
            ends = np.cumsum([0] + dims)
            self.slices = tuple(slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:]))
        else:
            self.slices = None

    # -- capabilities -------------------------------------------------------------------
    def capabilities(self) -> tuple:
        """The capabilities every factor offers (see the class docstring)."""
        fs = self.factors
        out = []
        if self.flat:
            out.append(Euclidean)
            if all(has(f, BoxBounded) for f in fs):
                out.append(BoxBounded)
            if all(has(f, SupportFunction) for f in fs):
                out.append(SupportFunction)
        if all(has(f, Sampleable) for f in fs):
            out.append(Sampleable)
        if all(has(f, Enumerable) for f in fs):
            out.append(Enumerable)
        return tuple(out)

    def _need(self, cap, what: str, error=TypeError):
        if not has(self, cap):
            raise error(f"{what}: not every factor of this product offers it")

    @property
    def dim(self) -> int:
        """Dimension: the sum of the factors' dimensions (Euclidean products only)."""
        # AttributeError, so getattr(space, "dim", None) reads "no dimension"
        self._need(Euclidean, "dim", AttributeError)
        return self.slices[-1].stop

    def factor(self, key):
        """The factor at position ``key`` or with name ``key``."""
        return self.factors[self._pos(key)]

    def _pos(self, key) -> int:
        if isinstance(key, str):
            if key not in self.names:
                raise KeyError(f"no factor named {key!r}")
            return self.names.index(key)
        return int(key)

    # -- layout -------------------------------------------------------------------------
    def split(self, z) -> tuple:
        """The parts of an element (or batch) ``z``, one per factor.

        Flat layout: column blocks of a vector (one point) or of rows (a batch). Tuple
        layout: ``z`` itself, checked to have one entry per factor.
        """
        if self.flat:
            a = np.asarray(z, dtype=float)
            if a.shape[-1] != self.dim:
                raise ValueError(f"points must have {self.dim} coordinates, got shape {a.shape}")
            return tuple(a[..., s] for s in self.slices)
        z = tuple(z)
        if len(z) != len(self.factors):
            raise ValueError(f"an element has {len(self.factors)} parts, got {len(z)}")
        return z

    def join(self, parts) -> Any:
        """The element (or batch) with the given ``parts``, one per factor (inverse of
        :meth:`split`)."""
        parts = tuple(parts)
        if len(parts) != len(self.factors):
            raise ValueError(f"{len(self.factors)} parts needed, got {len(parts)}")
        if not self.flat:
            return parts
        arrs = [np.asarray(p, dtype=float) for p in parts]
        if all(a.ndim <= 1 for a in arrs):
            return np.concatenate([a.reshape(-1) for a in arrs])
        k = max(a.shape[0] for a in arrs if a.ndim == 2)
        rows = [
            a.reshape(k, -1) if a.ndim == 2 else np.tile(a.reshape(1, -1), (k, 1)) for a in arrs
        ]
        return np.hstack(rows)

    # -- the set ------------------------------------------------------------------------
    def contains(self, z):
        """Membership: every part lies in its factor (a boolean, or one per row/entry)."""
        if self.flat:
            parts = self.split(z)
        else:
            try:
                parts = self.split(z)
            except (TypeError, ValueError):
                return False
        out = None
        for f, p in zip(self.factors, parts):
            if self.flat:
                p = np.asarray(p)
                # one point of a 1-D factor is a length-1 vector; a batch keeps its rows
                c = f.contains(p if p.ndim <= 1 else p.reshape(p.shape[0], -1))
            else:
                c = f.contains(p)
            out = c if out is None else np.logical_and(out, c)
        return bool(out) if np.ndim(out) == 0 else np.asarray(out)

    def sample(self, rng, n: int):
        """``n`` elements, each factor sampled independently (flat: (n, dim) rows; tuple:
        one batch per factor)."""
        self._need(Sampleable, "sample")
        n = int(n)
        parts = [f.sample(rng, n) for f in self.factors]
        if self.flat:
            dims = [s.stop - s.start for s in self.slices]
            return np.hstack(
                [np.asarray(p, dtype=float).reshape(n, d) for p, d in zip(parts, dims)]
            )
        return tuple(parts)

    def __len__(self) -> int:
        self._need(Enumerable, "len")
        return int(np.prod([len(f) for f in self.factors]))

    def elements(self):
        """All elements, the last factor varying fastest (C order). Flat layout: an array of
        rows; tuple layout: a list of tuples."""
        self._need(Enumerable, "elements")
        lists = [list(f.elements()) for f in self.factors]
        combos = itertools.product(*lists)
        if self.flat:
            rows = [
                np.concatenate([np.ravel(np.asarray(e, dtype=float)) for e in c]) for c in combos
            ]
            return np.asarray(rows, dtype=float).reshape(-1, self.dim)
        return list(combos)

    def box_hull(self) -> Box:
        """The product of the factors' box hulls (exact for a product of boxes)."""
        self._need(BoxBounded, "box_hull")
        hulls = [f.box_hull() for f in self.factors]
        return Box(np.concatenate([h.lo for h in hulls]), np.concatenate([h.hi for h in hulls]))

    def support(self, D) -> np.ndarray:
        """:math:`h(d) = \\sum_i h_{X_i}(d_i)` with :math:`d = (d_1, \\dots, d_N)` split as
        the factors [elementary: the supremum of a sum of functions of independent
        variables is the sum of the suprema]."""
        self._need(SupportFunction, "support")
        D = np.atleast_2d(np.asarray(D, dtype=float))
        parts = self.split(D)
        out = np.zeros(D.shape[0])
        for f, p in zip(self.factors, parts):
            out = out + np.asarray(f.support(p), dtype=float)
        return out

    # -- records ------------------------------------------------------------------------
    def __eq__(self, other) -> bool:
        if not isinstance(other, ProductSet) or len(other.factors) != len(self.factors):
            return False
        return other.names == self.names and all(
            same_set(a, b) for a, b in zip(self.factors, other.factors)
        )

    __hash__ = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "product",
            "factors": [f.to_dict() if hasattr(f, "to_dict") else None for f in self.factors],
            "names": list(self.names),
            "layout": "flat" if self.flat else "tuple",
        }

    def __repr__(self) -> str:
        inner = ", ".join(repr(f) for f in self.factors)
        nm = f", names={self.names!r}" if self.names else ""
        return f"ProductSet([{inner}]{nm})"


def product(*sets, names=None) -> ProductSet:
    """:math:`X_1 \\times \\dots \\times X_N` as a :class:`ProductSet`.

    Factors that are themselves products stay single factors (no flattening), so the
    structure of a composed system is kept.
    """
    return ProductSet(sets, names=names)
