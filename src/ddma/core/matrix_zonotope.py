"""Matrix zonotopes and constrained matrix zonotopes: sets of matrices in generator form
(needed by Alanwar et al. 2023, roadmap M3.3, to hold every model consistent with noisy data).

A matrix zonotope is

.. math:: \\mathcal{M} = \\{C + \\textstyle\\sum_{i=1}^{q} \\beta_i G_i : -1 \\le \\beta_i \\le 1\\}
          \\subseteq \\mathbb{R}^{n \\times m}

with centre :math:`C` and generator matrices :math:`G_1, \\dots, G_q`
([alanwar2023datadriven], Def. 2, citing Althoff 2010, p. 52, which ddma has not read;
also [alanwar2021matrix], Def. 2). A constrained matrix zonotope adds linear equality
constraints on the factors ([alanwar2023datadriven], Def. 5):
:math:`\\sum_i \\beta_i A_i = B` with :math:`A_i \\in \\mathbb{R}^{n_c \\times n_a}`.
ddma stores the constraints vectorised, :math:`\\mathsf{A} \\beta = \\mathsf{b}` with column
:math:`i` of :math:`\\mathsf{A}` equal to :math:`\\mathrm{vec}(A_i)` and
:math:`\\mathsf{b} = \\mathrm{vec}(B)` (the same equations; ddma's :math:`\\mathrm{vec}`
stacks columns, the source fixes no order and any one order used for both sides gives the
same equations), which also allows constraints that are not
written as one matrix equation.

Operations: left and right multiplication by a matrix, Minkowski sums (exact,
[alanwar2023datadriven], Prop. 1), and the product with a vector set
:math:`\\mathcal{M} Z = \\{X z : X \\in \\mathcal{M}, z \\in Z\\}`, over-approximated by a
zonotope or constrained zonotope ([alanwar2023datadriven], Prop. 2). Membership, the interval
matrix and the polytope go through the vectorised set
:math:`\\{\\mathrm{vec}(X)\\} \\subseteq \\mathbb{R}^{nm}`, a (constrained) zonotope.
"""

from __future__ import annotations

import copy

import numpy as np

from .constrained_zonotope import FACTOR_MARGIN, ConstrainedZonotope, _blkdiag, factor_bounds
from .sets import Box
from .zonotope import Zonotope

__all__ = ["ConstrainedMatrixZonotope", "MatrixZonotope"]


def _vec(X: np.ndarray) -> np.ndarray:
    """Column-stacking vectorisation (Fortran order)."""
    return np.asarray(X, float).reshape(-1, order="F")


class ConstrainedMatrixZonotope:
    """The constrained matrix zonotope :math:`\\{C + \\sum_i \\beta_i G_i : |\\beta_i| \\le 1,
    \\mathsf{A} \\beta = \\mathsf{b}\\}` ([alanwar2023datadriven], Def. 5, constraints
    vectorised as in the module docstring).

    - ``center``: :math:`C` (n, m);
    - ``generators``: the :math:`G_i`, an array (q, n, m) (or a list of (n, m) matrices);
    - ``A`` (k, q), ``b`` (k,): constraints on the factors (none by default).

    :meth:`from_matrix_constraints` builds one from the source's matrices :math:`A_i`, B.
    A :class:`MatrixZonotope` is the case without constraints.

    ``annotations`` is a plain-data dictionary for whoever builds the set (for example the
    assumptions it rests on, :mod:`ddma.methods.matrix_zonotope_reachability`). Copies,
    pickles and :meth:`to_dict` keep it; the set operations do not (their result is another
    set), and equality ignores it.
    """

    def __init__(self, center, generators=None, A=None, b=None):
        C = np.atleast_2d(np.asarray(center, float))
        if C.ndim != 2:
            raise ValueError("the centre must be a matrix")
        n, m = C.shape
        if generators is None or (hasattr(generators, "__len__") and len(generators) == 0):
            G = np.zeros((0, n, m))
        else:
            G = np.asarray(generators, float)
            if G.ndim == 2 and G.shape == (n, m):
                G = G[None]
        if G.ndim != 3 or G.shape[1:] != (n, m):
            raise ValueError(f"generators must have shape (q, {n}, {m}), got {G.shape}")
        q = G.shape[0]
        A = np.zeros((0, q)) if A is None else np.atleast_2d(np.asarray(A, float))
        if A.size == 0:
            A = np.zeros((0, q))
        if A.shape[1] != q:
            raise ValueError(f"A must have {q} columns (one per generator), got shape {A.shape}")
        b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, float)).reshape(-1)
        if b.size != A.shape[0]:
            raise ValueError(f"b must have {A.shape[0]} entries (one per row of A)")
        if not all(np.all(np.isfinite(v)) for v in (C, G, A, b)):
            raise ValueError("a matrix zonotope needs finite data")
        self.center, self.generators, self.A, self.b = C.copy(), G.copy(), A.copy(), b.copy()
        for v in (self.center, self.generators, self.A, self.b):
            v.setflags(write=False)
        self._factor_bounds = None
        self.annotations: dict = {}

    @classmethod
    def from_matrix_constraints(cls, center, generators, A_list, B) -> ConstrainedMatrixZonotope:
        """Build from the source's form :math:`\\sum_i \\beta_i A_i = B`
        ([alanwar2023datadriven], Def. 5): ``A_list`` holds one (n_c, n_a) matrix per
        generator, ``B`` is (n_c, n_a)."""
        A = np.stack([_vec(Ai) for Ai in A_list], axis=1)
        return cls(center, generators, A, _vec(B))

    @staticmethod
    def _make(center, generators, A, b):
        if np.asarray(A).shape[0] == 0:
            return MatrixZonotope(center, generators)
        return ConstrainedMatrixZonotope(center, generators, A, b)

    # ------------------------------------------------------------------ basic members
    @property
    def shape(self) -> tuple[int, int]:
        """Shape (n, m) of the matrices."""
        return tuple(self.center.shape)

    @property
    def n_generators(self) -> int:
        """Number q of generator matrices (factors)."""
        return int(self.generators.shape[0])

    @property
    def n_constraints(self) -> int:
        """Number of (vectorised) equality constraints on the factors."""
        return int(self.A.shape[0])

    def factor_bounds(self):
        """``(lo, hi)``: interval of each factor :math:`\\beta_i` on the constraints
        ([alanwar2023datadriven], eqs. (18)-(19); ``2q`` linear programs, none without
        constraints), widened outward by ``FACTOR_MARGIN`` (1e-6)
        against the solvers' rounding so that it encloses the true interval; ``None`` for the
        empty set. Cached."""
        if self._factor_bounds is None:
            largest = max(np.abs(v).max(initial=0.0) for v in (self.center, self.generators))
            self._factor_bounds = factor_bounds(
                self.A, self.b, self.n_generators, margin=FACTOR_MARGIN, largest=largest
            )
        return self._factor_bounds

    def is_empty(self) -> bool:
        """Whether no factor satisfies the constraints: one linear program, True only with a
        proof (:meth:`ConstrainedZonotope.is_empty
        <ddma.core.ConstrainedZonotope.is_empty>` of the vectorised set)."""
        return self.n_constraints > 0 and self.as_constrained_zonotope().is_empty()

    def as_constrained_zonotope(self) -> ConstrainedZonotope:
        """The vectorised set :math:`\\{\\mathrm{vec}(X)\\} \\subseteq \\mathbb{R}^{nm}`:
        centre :math:`\\mathrm{vec}(C)`, generators :math:`\\mathrm{vec}(G_i)`, the same
        constraints (exact) [elementary: vec is linear and one-to-one]."""
        G = np.stack([_vec(Gi) for Gi in self.generators], axis=1) if self.n_generators else None
        return ConstrainedZonotope(_vec(self.center), G, self.A, self.b)

    def contains(self, X, tol: float = 1e-9) -> bool:
        """Whether the matrix ``X`` (n, m) is in the set: a linear program on the vectorised
        set (:meth:`ConstrainedZonotope.contains
        <ddma.core.ConstrainedZonotope.contains>`; errs only towards True, by ``tol`` and
        a tolerance of about 1e-7 in the equations). A stack (k, n, m) gives one boolean per
        matrix."""
        X = np.asarray(X, float)
        Z = self.as_constrained_zonotope()
        if X.ndim == 2:
            return Z.contains(_vec(X), tol)
        return Z.contains(np.stack([_vec(Xi) for Xi in X]), tol)

    def interval_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Entrywise bounds ``(lo, hi)`` of the matrices in the set: with the factor
        bounds :math:`[\\beta^L, \\beta^U]`, :math:`C + \\sum_i \\min(\\beta^L_i G_i,
        \\beta^U_i G_i)` and the same with max (without constraints
        :math:`C \\pm \\sum_i |G_i|`; [alanwar2021matrix], Def. 3 defines interval matrices
        and names this conversion without a formula). An enclosure, tight without
        constraints [elementary: each entry is affine in :math:`\\beta` and the factors lie in
        the box of their bounds]. Raises for the empty set."""
        fb = self.factor_bounds()
        if fb is None:
            raise ValueError("the empty set has no interval matrix")
        lo_b, hi_b = fb
        G = self.generators
        a = lo_b[:, None, None] * G
        c = hi_b[:, None, None] * G
        return (
            self.center + np.minimum(a, c).sum(axis=0),
            self.center + np.maximum(a, c).sum(axis=0),
        )

    def to_polytope(self):
        """The vectorised set as a :class:`~ddma.core.Polytope` in
        :math:`\\mathbb{R}^{nm}` (exact; :meth:`ConstrainedZonotope.to_polytope
        <ddma.core.ConstrainedZonotope.to_polytope>` and its limits)."""
        return self.as_constrained_zonotope().to_polytope()

    # ------------------------------------------------------------------ operations
    def left_multiply(self, L):
        """:math:`L \\mathcal{M} = \\{L C, (L G_i), \\mathsf{A}, \\mathsf{b}\\}` for a matrix
        ``L`` (k, n) or a scalar ([alanwar2023datadriven], Prop. 1, eq. (13); exact)."""
        if np.ndim(L) == 0:
            L = float(L)
            return self._make(L * self.center, L * self.generators, self.A, self.b)
        L = np.atleast_2d(np.asarray(L, float))
        if L.shape[1] != self.shape[0]:
            raise ValueError(f"the left factor must have {self.shape[0]} columns")
        G = np.einsum("kn,qnm->qkm", L, self.generators)
        return self._make(L @ self.center, G, self.A, self.b)

    def right_multiply(self, R):
        """:math:`\\mathcal{M} R = \\{C R, (G_i R), \\mathsf{A}, \\mathsf{b}\\}` for a matrix
        ``R`` (m, k) (exact; [elementary: the same argument as the left product,
        [alanwar2023datadriven], App. A, proof of (13)]). Alanwar et al. use it for
        :math:`(X_+ - \\mathcal{M}_w) [X_-; U_-]^\\dagger` (Lemma 1, eq. (23))."""
        R = np.atleast_2d(np.asarray(R, float))
        if R.shape[0] != self.shape[1]:
            raise ValueError(f"the right factor must have {self.shape[1]} rows")
        G = np.einsum("qnm,mk->qnk", self.generators, R)
        return self._make(self.center @ R, G, self.A, self.b)

    def minkowski_sum(self, other):
        """:math:`\\mathcal{N}_1 + \\mathcal{N}_2`: centres added, generators listed one after
        the other, constraints block-diagonal ([alanwar2023datadriven], Prop. 1, eq. (14);
        exact). ``other``: a (constrained) matrix zonotope or a fixed matrix (then the
        centre moves)."""
        if not isinstance(other, ConstrainedMatrixZonotope):
            M = np.asarray(other, float)
            if M.shape != self.shape:
                raise ValueError(f"matrix must have shape {self.shape}")
            return self._make(self.center + M, self.generators, self.A, self.b)
        if other.shape != self.shape:
            raise ValueError(f"shapes differ ({self.shape} and {other.shape})")
        return self._make(
            self.center + other.center,
            np.concatenate([self.generators, other.generators], axis=0),
            _blkdiag(self.A, other.A),
            np.concatenate([self.b, other.b]),
        )

    def reflect(self):
        """:math:`-\\mathcal{M}` (exact); :math:`X_+ - \\mathcal{M}_w` is
        ``Mw.reflect().minkowski_sum(X_plus)``."""
        return self.left_multiply(-1.0)

    def times(self, S):
        """An over-approximation of :math:`\\mathcal{N} S = \\{X s : X \\in \\mathcal{N},
        s \\in S\\}` ([alanwar2023datadriven], Prop. 2, eqs. (15)-(21)).

        With :math:`S = \\{c + G \\xi : \\|\\xi\\|_\\infty \\le 1, A_S \\xi = b_S\\}`
        (``S`` a constrained zonotope, a zonotope, a bounded box, or a vector), the result
        has centre :math:`C c`, generators :math:`[G_1 c, \\dots, G_q c,\\ C G,\\
        \\bar d_{ij} G_i g_j]`, and the constraints of both sets on their own factors; the
        product factors :math:`\\beta_i \\xi_j` become free factors scaled by
        :math:`\\bar d_{ij} = \\max |\\beta_i| \\cdot \\max |\\xi_j|` over the factor bounds
        (eq. (17): the largest corner product). Generators with :math:`\\bar d_{ij} G_i g_j =
        0` are dropped (exact). Contains every product (soundness is Prop. 2); not exact in
        general, because :math:`\\beta_i \\xi_j` is not independent of
        :math:`\\beta_i, \\xi_j`.

        Factor bounds of constrained sets come from linear programs and are widened outward
        by ``FACTOR_MARGIN`` (1e-6), and further when the rounding that ``S`` keeps for its
        constraints changes them by more, so :math:`\\bar d_{ij}` is not below its true value
        by rounding.

        When neither set has constraints the factor bounds are :math:`\\pm 1`,
        :math:`\\bar d_{ij} = 1`, and the result is the :class:`~ddma.core.Zonotope`
        :math:`\\langle C c, [G_i c,\\ C G,\\ G_i g_j] \\rangle`. The source prints no formula
        for the product in Alg. 1, line 4; ddma reads it as Prop. 2 without constraints [our
        reading]. Remark 4 there calls this multiplication exact; read literally it is not
        (the set of products is bilinear and in general not convex, so no zonotope equals
        it), and the formula is an enclosure: for :math:`\\mathcal{M} = \\{1 + \\beta\\}` and
        :math:`Z = \\{1 + \\xi\\}` in one dimension the products fill :math:`[0, 4]` and the
        zonotope is :math:`\\langle 1, [1\\ 1\\ 1] \\rangle = [-2, 4]` (ddma's test
        ``test_product_is_an_enclosure_not_exact``). An empty factor set gives an empty
        constrained zonotope."""
        n, m = self.shape
        if isinstance(S, Box):
            S = Zonotope.from_box(S)
        if not isinstance(S, (Zonotope, ConstrainedZonotope)):
            v = np.asarray(S, float).reshape(-1)
            if v.size != m:
                raise ValueError(f"the vector must have {m} entries")
            S = Zonotope(v)
        if S.dim != m:
            raise ValueError(f"the set must live in R^{m}")
        unconstrained = self.n_constraints == 0 and (
            isinstance(S, Zonotope) or S.n_constraints == 0
        )
        c, G = S.center, S.generators
        q, p = self.n_generators, G.shape[1]
        G1 = (self.generators @ c).T if q else np.zeros((n, 0))  # (n, q): G_i c
        G2 = self.center @ G  # (n, p)
        prod = np.einsum("qnm,mp->qpn", self.generators, G)  # [i, j] = G_i g_j
        if unconstrained:
            G3 = prod.reshape(q * p, n).T
            G3 = G3[:, np.any(G3 != 0, axis=0)]
            return Zonotope(self.center @ c, np.hstack([G1, G2, G3]))
        S = S if isinstance(S, ConstrainedZonotope) else S.to_constrained()
        fbN = self.factor_bounds()
        fbS = factor_bounds(
            S.A, S.b, p, margin=FACTOR_MARGIN, largest=S._largest(), rounding=S._rounding
        )
        if fbN is None or fbS is None:
            return ConstrainedZonotope.empty(n)
        aN = np.maximum(np.abs(fbN[0]), np.abs(fbN[1]))
        aS = np.maximum(np.abs(fbS[0]), np.abs(fbS[1]))
        dbar = aN[:, None] * aS[None, :]  # (q, p)
        G3 = (prod * dbar[:, :, None]).reshape(q * p, n).T
        G3 = G3[:, np.any(G3 != 0, axis=0)]
        k3 = G3.shape[1]
        A = np.hstack([_blkdiag(self.A, S.A), np.zeros((self.n_constraints + S.n_constraints, k3))])
        b = np.concatenate([self.b, S.b])
        rounding = np.concatenate([np.zeros(self.n_constraints), S._rounding])
        return ConstrainedZonotope._with_rounding(
            self.center @ c, np.hstack([G1, G2, G3]), A, b, rounding
        )

    # ------------------------------------------------------------------ plain data
    def __eq__(self, other) -> bool:
        return (
            type(self) is type(other)
            and np.array_equal(self.center, other.center)
            and np.array_equal(self.generators, other.generators)
            and np.array_equal(self.A, other.A)
            and np.array_equal(self.b, other.b)
        )

    __hash__ = None

    def __reduce__(self):
        return (
            ConstrainedMatrixZonotope,
            (np.array(self.center), np.array(self.generators), np.array(self.A), np.array(self.b)),
            {"annotations": self.annotations},
        )

    def to_dict(self) -> dict:
        """Plain-data form; ``generators`` is a list of q matrices (MATLAB parity: CORA's
        ``matZonotope(C, G)`` with G an n x m x q array)."""
        d = {
            "type": "constrained_matrix_zonotope",
            "center": self.center.tolist(),
            "generators": self.generators.tolist(),
            "A": self.A.tolist(),
            "b": self.b.tolist(),
        }
        return self._with_annotations(d)

    def _with_annotations(self, d: dict) -> dict:
        if self.annotations:
            d["annotations"] = copy.deepcopy(self.annotations)
        return d

    @classmethod
    def from_dict(cls, d):
        """Inverse of :meth:`to_dict` (of either class)."""
        C = np.atleast_2d(np.asarray(d["center"], float))
        G = np.asarray(d.get("generators") or np.zeros((0,) + C.shape), float)
        if d.get("type") == "matrix_zonotope":
            out = MatrixZonotope(C, G)
        else:
            q = G.shape[0]
            A = np.asarray(d.get("A") or np.zeros((0, q)), float).reshape(-1, q)
            out = ConstrainedMatrixZonotope(C, G, A, d.get("b") or None)
        out.annotations = copy.deepcopy(d.get("annotations") or {})
        return out

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(shape={self.shape}, n_generators={self.n_generators}, "
            f"n_constraints={self.n_constraints})"
        )


class MatrixZonotope(ConstrainedMatrixZonotope):
    """The matrix zonotope :math:`\\{C + \\sum_i \\beta_i G_i : |\\beta_i| \\le 1\\}`
    ([alanwar2023datadriven], Def. 2): a :class:`ConstrainedMatrixZonotope` without
    constraints.

    - ``center``: :math:`C` (n, m);
    - ``generators``: the :math:`G_i`, an array (q, n, m) (or a list of (n, m) matrices).
    """

    def __init__(self, center, generators=None):
        super().__init__(center, generators)

    @classmethod
    def from_zonotope_columns(cls, Z, T: int) -> MatrixZonotope:
        """The matrix zonotope of :math:`n \\times T` matrices whose every column lies in
        the zonotope :math:`Z = \\langle c, [g_1 \\dots g_\\gamma] \\rangle`, each column with
        its own factors: centre :math:`[c \\dots c]` and, for each generator :math:`g_i` and
        column :math:`j`, the generator with :math:`g_i` in column :math:`j` and zeros
        elsewhere ([alanwar2023datadriven], eqs. (8)-(10), the noise matrix
        :math:`\\mathcal{M}_w` built from :math:`\\mathcal{Z}_w`; exact: it is the
        Cartesian product of T copies of Z [elementary])."""
        c, G = np.asarray(Z.center, float), np.asarray(Z.generators, float)
        n, g = G.shape
        T = int(T)
        gens = np.zeros((g * T, n, T))
        for i in range(g):
            for j in range(T):
                gens[j + i * T, :, j] = G[:, i]
        return cls(np.repeat(c[:, None], T, axis=1), gens)

    def as_zonotope(self) -> Zonotope:
        """The vectorised set as a :class:`~ddma.core.Zonotope` in
        :math:`\\mathbb{R}^{nm}` (exact)."""
        Z = self.as_constrained_zonotope()
        return Zonotope(Z.center, Z.generators)

    def __reduce__(self):
        return (
            MatrixZonotope,
            (np.array(self.center), np.array(self.generators)),
            {"annotations": self.annotations},
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity: CORA's ``matZonotope(C, G)``)."""
        d = {
            "type": "matrix_zonotope",
            "center": self.center.tolist(),
            "generators": self.generators.tolist(),
        }
        return self._with_annotations(d)
