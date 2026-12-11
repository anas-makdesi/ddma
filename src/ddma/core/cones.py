"""Order cones: partial orders :math:`x \\preceq_{\\mathcal K} y \\iff y - x \\in \\mathcal
K` for any closed convex pointed cone (core change "frames and order cones", requirement 3 of
the cones study of 10 Dec 2026).

Definitions (`hirsch2005monotone`, Sec. 2; `angeli2003monotone`, Sec. 2): a cone
:math:`\\mathcal K \\subseteq \\mathbb R^n` is a non-empty closed set with :math:`\\mathcal K +
\\mathcal K \\subseteq \\mathcal K`, :math:`\\alpha \\mathcal K \\subseteq \\mathcal K` for
:math:`\\alpha \\ge 0` and :math:`\\mathcal K \\cap (-\\mathcal K) = \\{0\\}`; it orders
:math:`\\mathbb R^n` by :math:`x \\preceq_{\\mathcal K} y \\iff y - x \\in \\mathcal K`. The
order interval is :math:`[a, b]_{\\mathcal K} = (a + \\mathcal K) \\cap (b - \\mathcal K)`.

Classes (the cones study, theory register R-0051, new, reviewed):

- ``orthant``: :math:`\\{x : s_j x_j \\ge 0\\}` (the standard order for :math:`s = 1`);
- ``simplicial``: :math:`\\{x : Mx \\ge 0\\}`, :math:`M` invertible; the order is the
  componentwise order in the frame :math:`\\xi = Mx` (a lattice; order intervals are
  parallelotopes);
- ``polyhedral``: :math:`\\{x : \\mathsf H x \\ge 0\\}`, :math:`\\mathsf H` of rank
  :math:`n` with more rows than columns; the order embeds into the componentwise order of
  :math:`\\mathbb R^k` by the lifting :math:`\\xi = \\mathsf H x` (in general not a
  lattice, R-0051, Fact 1);
- ``general``: a membership test only (e.g. the Lorentz cone).

The cone of a system's assumption names its frame through :meth:`OrderCone.frame`. The design
of this module is new (no source).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .frames import Frame, FrameCell
from .polytope import Polytope
from .sets import Box

__all__ = ["CONE_KINDS", "OrderCone", "maps_cone"]

CONE_KINDS = ("orthant", "simplicial", "polyhedral", "general")


class OrderCone:
    """A closed convex pointed cone :math:`\\mathcal K` and its order.

    Constructors: :meth:`standard`, :meth:`orthant` (signs), :meth:`simplicial` (``M`` with
    :math:`\\mathcal K = \\{x : Mx \\ge 0\\}`), :meth:`from_generators` (``V`` with
    :math:`\\mathcal K = \\{Va : a \\ge 0\\}`), :meth:`polyhedral` (facet matrix
    :math:`\\mathsf H`), :meth:`general` (a membership test).

    Members: ``kind``, ``dim``, ``facets`` (:math:`\\mathsf H` or None), ``generators``
    (:math:`\\mathsf V` or None), :meth:`contains`, :meth:`leq`, :meth:`interval`,
    :meth:`frame`, and for simplicial cones the lattice operations :meth:`inf`, :meth:`sup`.
    """

    def __init__(
        self,
        kind: str,
        dim: int,
        *,
        facets=None,
        generators=None,
        test: Callable | None = None,
        name: str = "",
    ):
        if kind not in CONE_KINDS:
            raise ValueError(f"kind must be one of {CONE_KINDS}")
        self.kind = kind
        self.dim = int(dim)
        self.facets = facets
        self.generators = generators
        self._test = test
        self.name = name or kind

    # ------------------------------------------------------------------ constructors
    @classmethod
    def standard(cls, n: int) -> OrderCone:
        """The non-negative orthant: the componentwise order."""
        return cls.orthant(np.ones(int(n)))

    @classmethod
    def orthant(cls, signs) -> OrderCone:
        """:math:`\\{x : s_j x_j \\ge 0\\}` for signs :math:`s_j \\in \\{-1, +1\\}`."""
        s = np.asarray(signs, dtype=float).reshape(-1)
        if s.size == 0 or not np.all(np.isin(s, (-1.0, 1.0))):
            raise ValueError("orthant signs must be -1 or +1")
        H = np.diag(s)
        H.setflags(write=False)
        return cls("orthant", s.size, facets=H, generators=H.copy(), name="orthant")

    @classmethod
    def simplicial(cls, M) -> OrderCone:
        """:math:`\\{x : Mx \\ge 0\\} = M^{-1}\\mathbb R^n_{\\ge 0}` for an invertible ``M``
        (generators: the columns of :math:`M^{-1}`). A diagonal sign matrix gives an
        orthant."""
        M = np.array(M, dtype=float)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.all(np.isfinite(M)):
            raise ValueError("M must be a finite square matrix")
        if np.linalg.matrix_rank(M) < M.shape[0]:
            raise ValueError("M must be invertible (a simplicial cone)")
        if np.array_equal(M, np.diag(np.diag(M))) and np.all(np.isin(np.diag(M), (-1.0, 1.0))):
            return cls.orthant(np.diag(M))
        V = np.linalg.inv(M)
        M.setflags(write=False)
        V.setflags(write=False)
        return cls("simplicial", M.shape[0], facets=M, generators=V)

    @classmethod
    def from_generators(cls, V) -> OrderCone:
        """:math:`\\{Va : a \\ge 0\\}`. A square invertible ``V`` gives the simplicial cone
        with :math:`M = V^{-1}`; other generator sets are kept as a polyhedral cone whose
        membership is a non-negative least-squares test (no facet matrix)."""
        V = np.array(V, dtype=float)
        if V.ndim != 2:
            raise ValueError("V must be a matrix with one generator per column")
        n, k = V.shape
        if k == n and np.linalg.matrix_rank(V) == n:
            return cls.simplicial(np.linalg.inv(V))
        if np.linalg.matrix_rank(V) < n:
            raise ValueError("the generators must span the space (a solid cone)")
        # pointed: no non-zero a >= 0 with Va = 0 (LP: max sum a, Va = 0, 0 <= a <= 1);
        # zero columns generate nothing and are dropped first
        from scipy.optimize import linprog

        V = V[:, np.any(V != 0, axis=0)]
        k = V.shape[1]

        res = linprog(-np.ones(k), A_eq=V, b_eq=np.zeros(n), bounds=[(0, 1)] * k, method="highs")
        if res.status != 0:
            raise RuntimeError(f"pointedness test failed: {res.message}")
        if -res.fun > 1e-9:
            raise ValueError("the generated cone is not pointed")
        V.setflags(write=False)
        return cls("polyhedral", n, generators=V)

    @classmethod
    def polyhedral(cls, H) -> OrderCone:
        """:math:`\\{x : \\mathsf H x \\ge 0\\}` for :math:`\\mathsf H` (k, n) of rank n
        (rank n is pointedness). k = n gives a simplicial cone."""
        H = np.array(H, dtype=float)
        if H.ndim != 2 or not np.all(np.isfinite(H)):
            raise ValueError("H must be a finite matrix")
        k, n = H.shape
        if np.linalg.matrix_rank(H) < n:
            raise ValueError("H must have rank n (a pointed cone)")
        if k == n:
            return cls.simplicial(H)
        H.setflags(write=False)
        return cls("polyhedral", n, facets=H)

    @classmethod
    def general(cls, test: Callable, dim: int, name: str = "general") -> OrderCone:
        """A cone given by a membership test ``test(v)`` on rows (the caller vouches that it
        is a closed convex pointed cone)."""
        return cls("general", dim, test=test, name=name)

    # ------------------------------------------------------------------ order
    @property
    def is_lattice(self) -> bool:
        """Whether ddma offers infimum and supremum: orthant and simplicial cones (R-0051,
        Prop. 3(a)). A polyhedral cone with more facet rows than dimensions is in general
        not a lattice (R-0051, Fact 1); one given with redundant rows may be, but ddma does
        not detect it."""
        return self.kind in ("orthant", "simplicial")

    def contains(self, v, tol: float = 0.0):
        """Whether :math:`v \\in \\mathcal K` (per row), with slack ``tol``."""
        a = np.asarray(v, dtype=float)
        single = a.ndim <= 1
        a = np.atleast_2d(a)
        if a.shape[1] != self.dim:
            raise ValueError(f"vectors must have {self.dim} coordinates")
        if self.facets is not None:
            out = np.all(a @ self.facets.T >= -tol, axis=1)
        elif self.generators is not None:
            from scipy.optimize import nnls

            V = self.generators
            out = np.array(
                [nnls(V, row)[1] <= max(tol, 1e-12) * (1 + np.linalg.norm(row)) for row in a]
            )
        else:
            out = np.asarray(self._test(a), dtype=bool).reshape(-1)
        return bool(out[0]) if single else out

    def leq(self, x, y, tol: float = 0.0):
        """:math:`x \\preceq_{\\mathcal K} y`, i.e. :math:`y - x \\in \\mathcal K`."""
        return self.contains(np.asarray(y, float) - np.asarray(x, float), tol)

    def _need_lattice(self, what: str):
        if not self.is_lattice:
            raise ValueError(f"{what} needs a lattice order (orthant or simplicial cone)")

    def inf(self, x, y) -> np.ndarray:
        """:math:`\\inf(x, y) = M^{-1}\\min(Mx, My)` (simplicial cones, R-0051, Prop. 3(a))."""
        self._need_lattice("inf")
        M = self.facets
        return np.minimum(np.asarray(x) @ M.T, np.asarray(y) @ M.T) @ self.generators.T

    def sup(self, x, y) -> np.ndarray:
        """:math:`\\sup(x, y) = M^{-1}\\max(Mx, My)` (simplicial cones)."""
        self._need_lattice("sup")
        M = self.facets
        return np.maximum(np.asarray(x) @ M.T, np.asarray(y) @ M.T) @ self.generators.T

    def interval(self, a, b):
        """The order interval :math:`[a, b]_{\\mathcal K}` as a set: a
        :class:`~ddma.core.FrameCell` (the parallelotope :math:`M^{-1}[Ma, Mb]`) for orthant
        and simplicial cones, a :class:`~ddma.core.Polytope` for polyhedral cones with
        facets. Raises when :math:`a \\not\\preceq b` (the interval would be empty)."""
        a = np.asarray(a, float).reshape(-1)
        b = np.asarray(b, float).reshape(-1)
        if not self.leq(a, b):
            raise ValueError("the interval [a, b] needs a <= b in this order")
        if self.is_lattice:
            M = self.facets
            return FrameCell(self.frame(), Box(M @ a, M @ b))
        if self.facets is not None:
            H = self.facets
            # (a + K) and (b - K): H(x - a) >= 0 and H(b - x) >= 0
            return Polytope(np.vstack([-H, H]), np.concatenate([-H @ a, H @ b]))
        raise NotImplementedError("order intervals need a facet matrix")

    def frame(self, name: str | None = None) -> Frame:
        """The frame in which the order is componentwise: :math:`\\xi = Mx` for simplicial
        and orthant cones (a bijection, R-0051, Prop. 3), the lifting :math:`\\xi =
        \\mathsf H x` for polyhedral cones with facets (an order embedding, R-0051,
        Sec. 5)."""
        if self.facets is None:
            raise NotImplementedError("only cones with a facet matrix have a frame")
        return Frame.linear(self.facets, name=name or f"K_{self.name}")

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); a general cone by its name only."""
        out = {"type": "order_cone", "kind": self.kind, "dim": self.dim, "name": self.name}
        if self.facets is not None:
            out["facets"] = self.facets.tolist()
        if self.generators is not None:
            out["generators"] = self.generators.tolist()
        return out

    def __eq__(self, other) -> bool:
        if not isinstance(other, OrderCone):
            return NotImplemented
        if self.kind == "general" or other.kind == "general":
            return self is other

        def same(a, b):
            return (a is None and b is None) or (
                a is not None and b is not None and np.array_equal(a, b)
            )

        return (
            self.kind == other.kind
            and same(self.facets, other.facets)
            and same(self.generators, other.generators)
        )

    __hash__ = object.__hash__

    def __repr__(self) -> str:
        return f"OrderCone({self.kind}, dim={self.dim})"


def maps_cone(J_lo, J_hi, domain: OrderCone, codomain: OrderCone) -> bool:
    """Whether every matrix :math:`J \\in [J_{lo}, J_{hi}]` maps the cone ``domain`` into
    ``codomain``: :math:`\\mathsf H J_c \\mathsf V - |\\mathsf H|\\, J_r\\, |\\mathsf V| \\ge
    0` entrywise, with :math:`\\mathsf V` the generators of the domain and :math:`\\mathsf H`
    the facets of the codomain (R-0051, Lemma 2, new, reviewed).

    A sufficient condition for monotonicity: if :math:`f` is :math:`C^1` on an open set that
    contains the segment between any two ordered points and its Jacobian lies in the bounds
    there, a True answer makes :math:`f` monotone for the two cones (`hirsch2005monotone`,
    Lemma 2.2, one cone; the two-cone case is R-0051, Lemma 1). A False answer says only
    that some matrix in the bounds fails, not that :math:`f` is not monotone. For orthants
    :math:`\\mathcal K_s` (domain) and :math:`\\mathcal K_t` (codomain) it is the sign test
    :math:`t_i s_j \\partial f_i/\\partial z_j \\ge 0` on the whole interval."""
    if domain.generators is None or codomain.facets is None:
        raise ValueError("needs generators of the domain cone and facets of the codomain cone")
    J_lo = np.atleast_2d(np.asarray(J_lo, float))
    J_hi = np.atleast_2d(np.asarray(J_hi, float))
    if J_lo.shape != (codomain.dim, domain.dim) or J_hi.shape != J_lo.shape:
        raise ValueError(f"Jacobian bounds must have shape ({codomain.dim}, {domain.dim})")
    if np.any(J_lo > J_hi):
        raise ValueError("J_lo must be <= J_hi")
    H, V = codomain.facets, domain.generators
    Jc, Jr = (J_lo + J_hi) / 2, (J_hi - J_lo) / 2
    return bool(np.all(H @ Jc @ V - np.abs(H) @ Jr @ np.abs(V) >= 0))
