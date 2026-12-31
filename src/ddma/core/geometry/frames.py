"""Coordinate frames: a state space read in other coordinates (core change "frames and order
cones", requirements 1, 2, 5, 7 and 8 of the cones study of 10 Dec 2026).

A :class:`Frame` is a map :math:`\\Phi : X \\to X'` with new coordinates
:math:`\\xi = \\Phi(x)`. Only the forward map is required: cells, controllers and data need
nothing else (theory register R-0050, new). The inverse and derivative enclosures are optional
extras that some steps use (labelling a cell with a set, converting a precision, moving
Jacobian bounds). The **kind** of the map decides which statements carry over, as in the
table of R-0050, Sec. 9:

========================  ===================================================================
kind                      what carries over (all: R-0050, new, reviewed)
========================  ===================================================================
``identity``              everything, unchanged
``scaled_permutation``    exact relations in both directions; precision per axis; Jacobian
                          bounds without loss
``linear``, ``affine``    exact relations in both directions; cells are parallelotopes;
                          precision by the induced norm of :math:`M^{-1}`
``diffeomorphism``        exact relations in both directions; curved cells
``homeomorphism``,        exact relations in both directions; in general no conversion of a
``bijection``             precision
``lifting``               (injective, into more coordinates) feedback refinement from the
                          original system only, one direction
``projection``            (onto, fewer coordinates) feedback refinement from the original
                          system to its image system only, one direction
========================  ===================================================================

The elementary facts used in code are marked **[elementary]** where they are used: the
membership of a point in a cell :math:`\\Phi^{-1}(B)` is the membership of :math:`\\Phi(x)` in
the box :math:`B`; for an affine bijection :math:`\\Phi(x) = Mx + b` the cell is the
parallelotope :math:`\\{M^{-1}(\\xi - b) : \\xi \\in B\\}`, whose support function is
:math:`h(d) = h_B(M^{-\\top} d) - d^\\top M^{-1} b`. The design of this module is new (no
source).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..relation.metrics import Metric, NormMetric, PullbackMetric, QuadraticNorm, WeightedNorm
from .polytope import Polytope
from .sets import Box, EmptySet

__all__ = [
    "FRAME_KINDS",
    "BIJECTIVE_KINDS",
    "Frame",
    "FrameCell",
    "FramePartition",
    "cell_set_tests",
    "induced_norm",
]

#: the kinds of coordinate maps (rows of the table in R-0050, Sec. 9)
FRAME_KINDS = (
    "identity",
    "scaled_permutation",
    "linear",
    "affine",
    "diffeomorphism",
    "homeomorphism",
    "bijection",
    "lifting",
    "projection",
)
#: kinds whose map is a bijection of the state space onto the new coordinates
BIJECTIVE_KINDS = FRAME_KINDS[:7]

#: which relations carry over along a map of each kind, and in which direction.
#: ``"both"``: a relation between :math:`T^{\\Phi}` and :math:`T_a` gives one of the same
#: kind between :math:`T` and :math:`T_a`, and conversely; ``"from_original"``: only a
#: relation *from* the original system *to* an abstraction built in the new coordinates.
_EXACT = (
    "simulation",
    "bisimulation",
    "alternating_simulation",
    "alternating_bisimulation",
    "feedback_refinement",
)
_TRANSFER = {
    **{k: {r: "both" for r in _EXACT} for k in BIJECTIVE_KINDS},
    # R-0050 Prop. 3: lifted dynamics that over-approximate on the image
    "lifting": {"feedback_refinement": "from_original"},
    # R-0050 Prop. 4(a): to the image system; alternating simulation needs outputs that are
    # constant on fibres
    "projection": {"feedback_refinement": "from_original"},
}
_TRANSFER_RESULTS = ("R-0050",)


def _as_rows(x, n: int | None) -> tuple[np.ndarray, bool]:
    a = np.asarray(x, dtype=float)
    single = a.ndim <= 1
    a = np.atleast_2d(a)
    if n is not None and a.shape[1] != n:
        raise ValueError(f"points must have {n} coordinates, got shape {np.shape(x)}")
    return a, single


def _is_scaled_permutation(M: np.ndarray) -> bool:
    if M.shape[0] != M.shape[1]:
        return False
    nz = M != 0
    return bool(np.all(nz.sum(axis=0) == 1) and np.all(nz.sum(axis=1) == 1))


class Frame:
    """A change of coordinates :math:`\\xi = \\Phi(x)` (requirement 1).

    Use the constructors: :meth:`identity`, :meth:`linear` (``M`` and an optional offset
    ``b``; the kind is read off the matrix), :meth:`signs` (orthant flips) and
    :meth:`from_maps` (any vectorized map, with the kind stated by the caller).

    Members:

    - ``forward(x)``: :math:`\\Phi` on rows (also ``frame(x)``);
    - ``inverse(xi)``: :math:`\\Phi^{-1}` on rows, when known;
    - ``jacobian(x)``: :math:`D\\Phi(x)` (one matrix per row), when known;
    - ``inverse_enclosure(lo, hi)``: corners of a box that contains
      :math:`\\Phi^{-1}([lo, hi])`, when known (exact for linear frames); used by sound
      labelling of curved cells;
    - ``kind`` (one of :data:`FRAME_KINDS`), ``n_in``, ``n_out``, ``name``;
    - ``matrix``, ``offset``: :math:`M` and :math:`b` of an affine frame (else None).
    """

    def __init__(
        self,
        forward: Callable,
        *,
        kind: str,
        n_in: int,
        n_out: int,
        inverse: Callable | None = None,
        jacobian: Callable | None = None,
        inverse_enclosure: Callable | None = None,
        name: str = "Phi",
        matrix=None,
        offset=None,
    ):
        if kind not in FRAME_KINDS:
            raise ValueError(f"kind must be one of {FRAME_KINDS}, got {kind!r}")
        n_in, n_out = int(n_in), int(n_out)
        if kind in BIJECTIVE_KINDS and n_in != n_out:
            raise ValueError(f"a {kind} frame keeps the dimension ({n_in} != {n_out})")
        if kind == "lifting" and n_out < n_in:
            raise ValueError("a lifting maps into at least as many coordinates")
        if kind == "projection" and n_out > n_in:
            raise ValueError("a projection maps onto at most as many coordinates")
        self._forward = forward
        self._inverse = inverse
        self._jacobian = jacobian
        self._enclosure = inverse_enclosure
        self.kind = kind
        self.n_in = n_in
        self.n_out = n_out
        self.name = str(name)
        self.matrix = matrix
        self.offset = offset

    # ------------------------------------------------------------------ constructors
    @classmethod
    def identity(cls, n: int, name: str = "id") -> Frame:
        """The identity of :math:`\\mathbb{R}^n` (the system's own coordinates)."""
        return cls.linear(np.eye(int(n)), name=name)

    @classmethod
    def linear(cls, M, b=None, *, name: str = "Phi") -> Frame:
        """:math:`\\Phi(x) = Mx + b` for a matrix ``M`` (k, n) and an offset ``b`` (k,).

        The kind is read off ``M``: square and invertible gives ``identity``,
        ``scaled_permutation``, ``linear`` or (with a non-zero offset) ``affine``; rank n with
        k > n gives ``lifting`` (injective); rank k with k < n gives ``projection`` (onto). A
        matrix of lower rank is refused (neither injective nor onto). Inverse, Jacobian and
        inverse enclosure are filled in for invertible ``M``."""
        M = np.array(M, dtype=float)
        if M.ndim != 2 or not np.all(np.isfinite(M)):
            raise ValueError("M must be a finite matrix")
        k, n = M.shape
        b = np.zeros(k) if b is None else np.array(b, dtype=float).reshape(-1)
        if b.shape != (k,) or not np.all(np.isfinite(b)):
            raise ValueError(f"offset must be a finite vector of length {k}")
        M.setflags(write=False)
        b.setflags(write=False)
        rank = int(np.linalg.matrix_rank(M))
        affine = bool(np.any(b != 0))

        def fwd(x):
            return x @ M.T + b

        def jac(x):
            a, _ = _as_rows(x, n)
            return np.broadcast_to(M, (a.shape[0], k, n))

        inv = encl = None
        if k == n and rank == n:
            Minv = np.linalg.inv(M)
            Minv.setflags(write=False)
            absMinv = np.abs(Minv)

            def inv(xi):
                return (xi - b) @ Minv.T

            def encl(lo, hi):
                # [elementary] the image of a box under an affine map lies in the box
                # centre +- |A| radius, and that box is the smallest containing it
                lo = np.atleast_2d(np.asarray(lo, float))
                hi = np.atleast_2d(np.asarray(hi, float))
                c = ((lo + hi) / 2 - b) @ Minv.T
                r = ((hi - lo) / 2) @ absMinv.T
                return c - r, c + r

            if np.array_equal(M, np.eye(n)) and not affine:
                kind = "identity"
            elif _is_scaled_permutation(M) and not affine:
                kind = "scaled_permutation"
            else:
                kind = "affine" if affine else "linear"
        elif k > n and rank == n:
            kind = "lifting"
        elif k < n and rank == k:
            kind = "projection"
        else:
            raise ValueError(f"M of shape {M.shape} and rank {rank} is neither injective nor onto")
        return cls(
            fwd,
            kind=kind,
            n_in=n,
            n_out=k,
            inverse=inv,
            jacobian=jac,
            inverse_enclosure=encl,
            name=name,
            matrix=M,
            offset=b,
        )

    @classmethod
    def signs(cls, s, *, name: str = "flip") -> Frame:
        """:math:`\\xi_j = s_j x_j`, :math:`s_j \\in \\{-1, +1\\}`: the frame in which the
        orthant :math:`\\{x : s_j x_j \\ge 0\\}` becomes the standard orthant (a scaled
        permutation)."""
        s = np.asarray(s, dtype=float).reshape(-1)
        if not np.all(np.isin(s, (-1.0, 1.0))):
            raise ValueError("signs must be -1 or +1")
        return cls.linear(np.diag(s), name=name)

    @classmethod
    def from_maps(
        cls,
        forward: Callable,
        *,
        kind: str,
        n_in: int,
        n_out: int | None = None,
        inverse: Callable | None = None,
        jacobian: Callable | None = None,
        inverse_enclosure: Callable | None = None,
        name: str = "Phi",
    ) -> Frame:
        """A frame from vectorized maps on rows. The caller states the ``kind``; ddma does
        not check that the map is of that kind (a wrong kind makes the transfer statements
        of :meth:`transfers` false). ``inverse_enclosure(lo, hi)`` must return corners of a
        box containing :math:`\\Phi^{-1}([lo, hi])` for each row (an interval extension of
        the inverse, for example)."""
        return cls(
            forward,
            kind=kind,
            n_in=n_in,
            n_out=n_in if n_out is None else n_out,
            inverse=inverse,
            jacobian=jacobian,
            inverse_enclosure=inverse_enclosure,
            name=name,
        )

    # ------------------------------------------------------------------ evaluation
    @property
    def is_affine(self) -> bool:
        """Whether :math:`\\Phi(x) = Mx + b` with ``matrix`` and ``offset`` known."""
        return self.matrix is not None

    @property
    def bijective(self) -> bool:
        """Whether the kind is a bijection (every exact relation carries over both ways)."""
        return self.kind in BIJECTIVE_KINDS

    @property
    def has_inverse(self) -> bool:
        """Whether :meth:`inverse` is available."""
        return self._inverse is not None

    def forward(self, x) -> np.ndarray:
        """:math:`\\Phi(x)` for a point or each row of ``x``."""
        a, single = _as_rows(x, self.n_in)
        out = np.asarray(self._forward(a), dtype=float).reshape(a.shape[0], self.n_out)
        return out[0] if single else out

    __call__ = forward

    def inverse(self, xi) -> np.ndarray:
        """:math:`\\Phi^{-1}(\\xi)` for a point or each row (raises if not available)."""
        if self._inverse is None:
            raise NotImplementedError(f"frame {self.name!r} has no inverse")
        a, single = _as_rows(xi, self.n_out)
        out = np.asarray(self._inverse(a), dtype=float).reshape(a.shape[0], self.n_in)
        return out[0] if single else out

    def jacobian(self, x) -> np.ndarray:
        """:math:`D\\Phi(x)`, shape (n_out, n_in) for a point, (N, n_out, n_in) for rows."""
        if self._jacobian is None:
            raise NotImplementedError(f"frame {self.name!r} has no derivative")
        a, single = _as_rows(x, self.n_in)
        J = np.asarray(self._jacobian(a), dtype=float).reshape(a.shape[0], self.n_out, self.n_in)
        return J[0] if single else J

    def inverse_enclosure(self, lo, hi) -> tuple[np.ndarray, np.ndarray] | None:
        """Corners (K, n_in) of boxes containing :math:`\\Phi^{-1}([lo_k, hi_k])`, or None
        when the frame offers none."""
        if self._enclosure is None:
            return None
        lo2, hi2 = self._enclosure(np.atleast_2d(lo), np.atleast_2d(hi))
        return np.atleast_2d(lo2), np.atleast_2d(hi2)

    def compose(self, inner: Frame) -> Frame:
        """:math:`\\Phi \\circ \\Phi_{inner}` (first ``inner``, then this frame). Two affine
        frames give an affine frame; otherwise the kind is the weaker of the two (a bijection
        after a lifting is a lifting, ...) and only the forward map is kept for certain."""
        if inner.n_out != self.n_in:
            raise ValueError("dimensions do not chain")
        name = f"{self.name}∘{inner.name}"
        if self.is_affine and inner.is_affine:
            return Frame.linear(
                self.matrix @ inner.matrix, self.matrix @ inner.offset + self.offset, name=name
            )
        kinds = {self.kind, inner.kind}
        if "projection" in kinds and "lifting" in kinds:
            raise ValueError("a lifting composed with a projection has no known kind")
        for k in ("projection", "lifting", "bijection", "homeomorphism", "diffeomorphism"):
            if k in kinds:
                kind = k
                break
        else:
            kind = "diffeomorphism"
        both_inv = self.has_inverse and inner.has_inverse

        def fwd(x):
            return self.forward(inner.forward(x))

        def inv(xi):
            return inner.inverse(self.inverse(xi))

        return Frame(
            fwd,
            kind=kind,
            n_in=inner.n_in,
            n_out=self.n_out,
            inverse=inv if both_inv else None,
            name=name,
        )

    # ------------------------------------------------------------------ what carries over
    def transfers(self) -> dict:
        """Relation kind -> direction in which it carries over along this frame
        (``"both"`` or ``"from_original"``; a kind not listed does not carry over).
        Statements of R-0050 (new, reviewed): Prop. 1, 2 for bijections, Prop. 3 for
        liftings, Prop. 4(a) for projections. Conditions not visible in the table:

        - feedback refinement (and the ordered relation) with an input frame needs the
          inputs renamed first (R-0050, Lemma 1); approximate relations keep their precision
          only in the pulled-back distance (:meth:`pullback`);
        - lifting: the abstraction built on the larger space must over-approximate the
          lifted dynamics on the image :math:`\\Phi(X)` (conditions (E1), (E2) of R-0050,
          Prop. 3), with the inputs unchanged; cells with no point are related to no state;
        - projection: the abstraction must over-approximate the image system (an input
          enabled only where the whole fibre enables it, successors over the fibre; R-0050,
          Def. 2, Prop. 4(b)), with the inputs unchanged; when the outputs are constant on
          fibres the image system is also alternatingly simulated by the original one
          (Prop. 4(a)); plain simulation fails in general.
        """
        return dict(_TRANSFER[self.kind])

    @property
    def results(self) -> tuple:
        """Theory-register IDs the transfer statements rest on."""
        return () if self.kind == "identity" else _TRANSFER_RESULTS

    # ------------------------------------------------------------------ boxes and bounds
    def box_image(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """Corners of the smallest box containing :math:`\\Phi([lo, hi])`, for an affine
        frame: centre :math:`Mc + b`, radius :math:`|M| r` [elementary]. This is how a
        disturbance box moves into a linear frame (R-0050, Sec. 6: exact only for a scaled
        permutation; otherwise the hull is larger than the parallelotope)."""
        self._need_affine("box_image")
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        M = self.matrix
        if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
            c = ((lo + hi) / 2) @ M.T + self.offset
            r = ((hi - lo) / 2) @ np.abs(M).T
            return c - r, c + r
        # infinite bounds: sum the extreme value of each term, a zero entry adds nothing
        with np.errstate(invalid="ignore"):
            t1 = M[None, :, :] * lo[:, None, :]
            t2 = M[None, :, :] * hi[:, None, :]
        zero = (M == 0)[None, :, :]
        tmin = np.where(zero, 0.0, np.fmin(t1, t2))
        tmax = np.where(zero, 0.0, np.fmax(t1, t2))
        with np.errstate(invalid="ignore"):
            out_lo = tmin.sum(axis=2) + self.offset
            out_hi = tmax.sum(axis=2) + self.offset
        if np.any(np.isnan(out_lo)) or np.any(np.isnan(out_hi)):
            raise ValueError("box image undefined: bounds of both infinite signs in one row")
        return out_lo, out_hi

    def jacobian_bounds(
        self, A_lo, A_hi, *, codomain: Frame | None = None, domain: Frame | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Entrywise bounds of :math:`M_{out} A M_{in}^{-1}` over all :math:`A \\in [A_{lo},
        A_{hi}]`: centre :math:`M_{out} A_c M_{in}^{-1}`, radius
        :math:`|M_{out}|\\, A_r\\, |M_{in}^{-1}|` (R-0050, Lemma 3, new, reviewed; each
        entry bound is attained).

        By default both frames are this one (state Jacobian, :math:`\\partial f/\\partial
        x`). For an input Jacobian pass the input frame as ``domain``. Both must be linear
        bijections (scaled permutations lose nothing; other frames lose information at each
        change, R-0050, Lemma 3). The bounds hold where the original bounds hold, which in
        the old coordinates is a parallelotope for each box of the new frame."""
        out = self if codomain is None else codomain
        inn = self if domain is None else domain
        for f in (out, inn):
            if not (f.is_affine and f.bijective):
                raise ValueError("Jacobian bounds move only through linear bijections")
        A_lo = np.asarray(A_lo, float)
        A_hi = np.asarray(A_hi, float)
        if np.any(A_lo > A_hi):
            raise ValueError("A_lo must be <= A_hi")
        Minv = np.linalg.inv(inn.matrix)
        c = out.matrix @ ((A_lo + A_hi) / 2) @ Minv
        r = np.abs(out.matrix) @ ((A_hi - A_lo) / 2) @ np.abs(Minv)
        return c - r, c + r

    # ------------------------------------------------------------------ precision
    def pullback(self, metric: Metric) -> PullbackMetric:
        """The distance of the new coordinates read in the old ones,
        :math:`\\rho_\\Phi(x, \\hat x) = \\rho'(\\Phi(x), \\Phi(\\hat x))`. A precision
        :math:`\\varepsilon'` in ``metric`` for the new coordinates is the same precision
        :math:`\\varepsilon'` in this distance for the original system: nothing is lost
        (R-0050, Prop. 5 with :math:`G = \\mathrm{id}`, new, reviewed), for frames that are
        bijections or liftings. For a projection the pulled-back distance is only a
        pseudometric, and a precision is meaningful only for outputs that factor through
        :math:`\\Phi` (R-0050, Sec. 4 and 9). For an affine frame the offset cancels in
        differences of a norm metric, so then the matrix alone is pulled back; any other
        metric reads the whole map."""
        if self.is_affine and (getattr(metric, "norm_induced", False) or not self.offset.any()):
            return PullbackMetric(metric, self.matrix)
        return PullbackMetric(metric, self.forward, injective=self.kind != "projection")

    def precision_factor(self, new: Metric, old: Metric) -> tuple[float, bool]:
        """``(factor, exact)`` such that :math:`\\rho_{new}(\\Phi(x), \\Phi(\\hat x)) \\le
        \\varepsilon'` implies :math:`\\rho_{old}(x, \\hat x) \\le factor \\cdot
        \\varepsilon'` (R-0050, Prop. 5, linear case: the induced norm
        :math:`\\|M^{-1}\\|_{new \\to old}`, new, reviewed).

        Only for linear bijections and the norm metrics :class:`NormMetric`,
        :class:`WeightedNorm` and positive definite :class:`QuadraticNorm`. ``exact`` is True
        when the factor is the induced norm itself (no smaller constant works); otherwise it
        is an upper bound (see :func:`induced_norm`). Other frames have no general conversion
        (for a homeomorphism on an unbounded set there may be none); use :meth:`pullback`."""
        if not (self.is_affine and self.bijective):
            raise ValueError(
                "a precision converts by a factor only through a linear bijection; "
                "use pullback() for an exact statement in the new coordinates"
            )
        Wn, pn = _norm_matrix(new, self.n_out)
        Wo, po = _norm_matrix(old, self.n_in)
        A = Wo @ np.linalg.inv(self.matrix) @ np.linalg.inv(Wn)
        return induced_norm(A, pn, po)

    def _need_affine(self, what: str):
        if not self.is_affine:
            raise ValueError(f"{what} needs an affine frame")

    # ------------------------------------------------------------------ data
    def transform_data(self, data, input_frame: Frame | None = None):
        """The transitions in the new coordinates,
        :math:`(\\Phi(x_i), \\Psi(u_i), \\Phi(x_i^+))` (requirement 7): only the forward
        maps are evaluated, and both frames must be bijections (as
        :meth:`ddma.core.TransitionData.transform` requires); the sampling record names this frame
        (:meth:`ddma.core.TransitionData.transform`)."""
        for f in (self, input_frame):
            if f is not None and not f.bijective:
                raise ValueError(
                    f"data move only through bijections ({f.name!r} is a {f.kind}): "
                    "projected data are not transitions of a system without further assumptions"
                )
        psi = None if input_frame is None else input_frame.forward
        return data.transform(self.forward, psi, name=self.name)

    # ------------------------------------------------------------------ records
    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); a non-affine map by its kind and name only."""
        out = {
            "type": "frame",
            "kind": self.kind,
            "name": self.name,
            "n_in": self.n_in,
            "n_out": self.n_out,
        }
        if self.is_affine:
            out["matrix"] = self.matrix.tolist()
            out["offset"] = self.offset.tolist()
        return out

    def __reduce__(self):
        # affine frames rebuild from their matrix (their maps are local closures)
        if self.is_affine:
            return (_linear_frame, (np.array(self.matrix), np.array(self.offset), self.name))
        return super().__reduce__()

    def __eq__(self, other) -> bool:
        if not isinstance(other, Frame):
            return NotImplemented
        if self.is_affine and other.is_affine:
            return (
                self.kind == other.kind
                and np.array_equal(self.matrix, other.matrix)
                and np.array_equal(self.offset, other.offset)
            )
        return self is other

    __hash__ = object.__hash__

    def __repr__(self) -> str:
        return f"Frame({self.name!r}, kind={self.kind!r}, {self.n_in}->{self.n_out})"


def _linear_frame(M, b, name):
    return Frame.linear(M, b, name=name)


def _norm_matrix(m: Metric, n: int) -> tuple[np.ndarray, float]:
    """(W, p) with :math:`\\rho(y, y') = \\|W(y - y')\\|_p`."""
    if isinstance(m, NormMetric):
        return np.eye(n), m.p
    if isinstance(m, WeightedNorm):
        if m.weights.size != n:
            raise ValueError(f"{m.weights.size} weights for {n} coordinates")
        return np.diag(m.weights), m.p
    if isinstance(m, QuadraticNorm):
        if m.M.shape != (n, n):
            raise ValueError(f"matrix of shape {m.M.shape} for {n} coordinates")
        # sqrt(d' Q d) = ||L' d||_2 with Q = L L' (Cholesky; needs Q positive definite)
        try:
            L = np.linalg.cholesky(m.M)
        except np.linalg.LinAlgError:
            raise ValueError("a quadratic norm must be positive definite here") from None
        return L.T, 2.0
    raise TypeError(f"no induced norm for a {type(m).__name__}; use pullback()")


def _dual(p: float) -> float:
    if p == 1:
        return np.inf
    if np.isinf(p):
        return 1.0
    return p / (p - 1)


def induced_norm(A, p, q) -> tuple[float, bool]:
    """``(value, exact)``: :math:`\\|A\\|_{p \\to q} = \\max_{\\|v\\|_p \\le 1} \\|Av\\|_q`.

    Exact for :math:`p = q \\in \\{1, 2, \\infty\\}`, for :math:`p = 1` (largest
    :math:`q`-norm of a column) and for :math:`q = \\infty` (largest dual-:math:`p` norm of a
    row) [elementary: the maximum of a convex function over the unit ball is taken at an
    extreme point; for :math:`q = \\infty` it is a maximum of linear functions]. Otherwise the
    upper bound :math:`\\|A\\|_{1 \\to q} \\, n^{1 - 1/p}` [elementary:
    :math:`\\|v\\|_1 \\le n^{1 - 1/p} \\|v\\|_p`], with ``exact`` False."""
    A = np.atleast_2d(np.asarray(A, float))
    p = float(p)
    q = float(q)
    if p == 1:
        return float(np.max(np.linalg.norm(A, ord=q, axis=0))), True
    if np.isinf(q):
        return float(np.max(np.linalg.norm(A, ord=_dual(p), axis=1))), True
    if p == q == 2:
        return float(np.linalg.norm(A, 2)), True
    n = A.shape[1]
    bound = float(np.max(np.linalg.norm(A, ord=q, axis=0))) * n ** (1 - 1 / p)
    return bound, False


# ---------------------------------------------------------------------- cells
class FrameCell:
    """The cell :math:`\\Phi^{-1}(B) \\cap X` of a box :math:`B` of the new coordinates
    (requirement 2: cells are not boxes of the state space; R-0050, Cor. 1).

    Membership needs only the forward map: :math:`x \\in \\Phi^{-1}(B)` iff
    :math:`\\Phi(x) \\in B` [elementary]. For an affine frame the cell is the polyhedron
    :math:`\\{x : lo \\le Mx + b \\le hi\\}` (:meth:`as_polytope`, exact), a parallelotope for
    an invertible :math:`M`, and the support function and box hull are exact. ``domain``
    (optional): the state set :math:`X` the cell is cut from; only membership asks it (the
    support function, box hull, polytope and samples are those of :math:`\\Phi^{-1}(B)`, so
    they over-approximate a cell with a domain, and samples may lie outside it)."""

    def __init__(self, frame: Frame, box: Box, domain=None):
        if box.dim != frame.n_out:
            raise ValueError(f"the box must live in the frame's {frame.n_out} coordinates")
        self.frame = frame
        self.box = box
        self.domain = domain

    @property
    def dim(self) -> int:
        """Dimension of the original state space."""
        return self.frame.n_in

    def contains(self, x):
        """Whether :math:`\\Phi(x) \\in B` (and :math:`x \\in X` when a domain is given)."""
        a, single = _as_rows(x, self.dim)
        out = np.asarray(self.box.contains(self.frame.forward(a)), dtype=bool).reshape(-1)
        if self.domain is not None:
            out &= np.asarray(self.domain.contains(a), dtype=bool).reshape(-1)
        return bool(out[0]) if single else out

    def as_polytope(self) -> Polytope:
        """:math:`\\{x : Mx + b \\in B\\}` as a :class:`~ddma.core.Polytope` (affine frames;
        exact, Polytope.affine_preimage; the domain is not intersected)."""
        self.frame._need_affine("as_polytope")
        return Polytope.from_box(self.box).affine_preimage(self.frame.matrix, self.frame.offset)

    def support(self, D) -> np.ndarray:
        """Support function :math:`h(d) = h_B(M^{-\\top} d) - d^\\top M^{-1} b` for an
        invertible affine frame [elementary]; one LP per direction for a lifting."""
        D = np.atleast_2d(np.asarray(D, float))
        f = self.frame
        if f.is_affine and f.bijective:
            Minv = np.linalg.inv(f.matrix)
            return self.box.support(D @ Minv) - D @ (Minv @ f.offset)
        return self.as_polytope().support(D)

    def box_hull(self) -> Box:
        """The smallest box containing the cell (affine bijection: exact; otherwise the
        frame's inverse enclosure, or the polytope's hull for a lifting; an
        :class:`~ddma.core.EmptySet` for a lifted cell with no point)."""
        f = self.frame
        enc = f.inverse_enclosure(self.box.lo, self.box.hi)
        if enc is not None:
            return Box(enc[0][0], enc[1][0])
        if f.is_affine:
            P = self.as_polytope()
            return EmptySet(self.dim) if P.is_empty() else P.box_hull()
        raise NotImplementedError(f"frame {f.name!r} gives no enclosure of its cells")

    def sample(self, rng, n: int):
        """``n`` points drawn uniformly in the cell (invertible affine frames: a uniform
        point of the box mapped back is uniform in the parallelotope [elementary])."""
        f = self.frame
        if not (f.is_affine and f.bijective):
            raise NotImplementedError("uniform sampling needs an invertible affine frame")
        return f.inverse(self.box.sample(rng, n))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "frame_cell", "frame": self.frame.to_dict(), "box": self.box.to_dict()}

    def __repr__(self) -> str:
        return f"FrameCell({self.frame.name!r}, {self.box!r})"


def _add_up(a, b) -> np.ndarray:
    """``a + b``, one float up where the sum was rounded down (exact sums stay)."""
    with np.errstate(invalid="ignore", over="ignore"):
        s = a + b
        t = s - a
        lost = (a - (s - t)) + (b - t)  # the rounding error of s, exactly (Knuth's two-sum)
    # no number where the sum or the correction left the range of floats: up as well
    return np.where(~(lost <= 0), np.nextafter(s, np.inf), s)


class FramePartition:
    """A partition of the new coordinates read as a partition of the state space: cell
    :math:`q` is :math:`\\Phi^{-1}(X'_q)` (R-0050, Cor. 1, new, reviewed). With a grid of
    boxes in a linear frame the cells are parallelotopes; in a lifting frame they are the
    polytopes :math:`\\{x : lo_q \\le Hx \\le hi_q\\}`, many of them empty (R-0051,
    Sec. 5).

    ``partition``: any partition of the new coordinates whose cells are boxes (e.g. a
    :class:`ddma.RectangularPartition`). The cell numbering is that partition's, so the
    finite contract (:mod:`ddma.core.finite_model.finite`) works on it unchanged.

    Protocol :class:`~ddma.core.Partition`. It deliberately offers no ``cell_boxes``
    (capability :class:`~ddma.core.BoxCells`): the cells are boxes only in the frame
    (:meth:`frame_boxes`), and their hulls in the original space (:meth:`hull_boxes`) overlap.
    Labels come from :meth:`cell_tests` (requirement 8)."""

    def __init__(self, frame: Frame, partition):
        if getattr(partition, "ndim", frame.n_out) != frame.n_out:
            raise ValueError("the partition must live in the frame's coordinates")
        if not hasattr(partition, "cell_boxes"):
            raise TypeError("the partition of the frame needs box cells (BoxCells)")
        self.frame = frame
        self.partition = partition

    @property
    def n_cells(self) -> int:
        """Number of cells (those of the partition in the frame, empty ones included)."""
        return self.partition.n_cells

    @property
    def ndim(self) -> int:
        """Dimension of the original state space."""
        return self.frame.n_in

    def covers(self, x) -> np.ndarray:
        """Per row: whether :math:`\\Phi(x)` lies in a cell of the frame's partition."""
        a, _ = _as_rows(x, self.ndim)
        xi = self.frame.forward(a).reshape(a.shape[0], -1)
        if hasattr(self.partition, "covers"):
            return np.asarray(self.partition.covers(xi), dtype=bool).reshape(-1)
        out = np.ones(a.shape[0], dtype=bool)
        for i, row in enumerate(xi):
            try:
                self.partition.index_of(row[None, :])
            except ValueError:
                out[i] = False
        return out

    def index_of(self, x) -> np.ndarray:
        """:math:`q(x)`: the cell of :math:`\\Phi(x)` in the frame's partition (raises
        ``ValueError`` for a point outside)."""
        a, _ = _as_rows(x, self.ndim)
        return self.partition.index_of(self.frame.forward(a).reshape(a.shape[0], -1))

    def frame_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Corners (k, n_out) of the cells ``q`` in the frame's coordinates."""
        return self.partition.cell_boxes(q)

    def cell(self, q) -> FrameCell:
        """Cell ``q`` as a :class:`FrameCell` (closed, as the frame partition's boxes)."""
        lo, hi = self.frame_boxes([int(q)])
        return FrameCell(self.frame, Box(lo[0], hi[0]))

    def hull_boxes(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Corners (k, n_in) of boxes of the original space containing the cells ``q``
        (exact hulls for invertible affine frames; rows of NaN for cells with no point)."""
        lo, hi = self.frame_boxes(q)
        enc = self.frame.inverse_enclosure(lo, hi)
        if enc is not None:
            return enc
        out = [self.cell(int(i)).box_hull() for i in np.asarray(q).reshape(-1)]
        nan = np.full(self.ndim, np.nan)
        lo = [nan if isinstance(b, EmptySet) else b.lo for b in out]
        hi = [nan if isinstance(b, EmptySet) else b.hi for b in out]
        return np.array(lo).reshape(-1, self.ndim), np.array(hi).reshape(-1, self.ndim)

    def cells_meeting(self, S) -> np.ndarray:
        """Flat indices of cells that may meet ``S`` (a superset; sound). For an affine
        frame: the cells of the frame's partition meeting the box hull of :math:`\\Phi(S)`,
        computed from the support function of ``S`` when it has one, else from its box hull.
        For a polytope ``S`` the hull is proven to hold :math:`\\Phi(S)`."""
        f = self.frame
        if f.is_affine:
            M, b = f.matrix, f.offset
            if isinstance(S, Polytope):
                if S.is_empty():
                    return np.array([], dtype=np.intp)
                # bounds proven for the rows of S as given, in the directions of the frame
                hi, lo = _add_up(S._upper_bounds(M), b), -_add_up(S._upper_bounds(-M), -b)
                if not np.all(np.isfinite(hi - lo)) and hasattr(self.partition, "lo"):
                    # unbounded: only the part near the grid matters
                    a, c = np.asarray(self.partition.lo), np.asarray(self.partition.hi)
                    pad = 1e-6 * (1.0 + np.abs(a) + np.abs(c) + np.abs(b))
                    near = Polytope.from_box(Box(a - pad, c + pad)).affine_preimage(M, b)
                    part = S.intersection(near)
                    hi = np.minimum(hi, _add_up(part._upper_bounds(M), b))
                    lo = np.maximum(lo, -_add_up(part._upper_bounds(-M), -b))
                lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            elif hasattr(S, "support"):
                hi = S.support(M) + b
                lo = -S.support(-M) + b
            elif hasattr(S, "box_hull"):
                h = S.box_hull()
                lo, hi = f.box_image(h.lo, h.hi)
                lo, hi = lo[0], hi[0]
            else:
                raise TypeError("cells_meeting needs a set with a support function or box hull")
            if np.any(lo > hi):
                return np.array([], dtype=np.intp)
            return self.partition.cells_meeting(Box(lo, hi))
        raise NotImplementedError("cells_meeting needs an affine frame")

    def nonempty(self) -> np.ndarray:
        """Per cell: whether :math:`\\Phi^{-1}(X'_q)` has a point (all cells of a bijection;
        one LP per cell for a lifting). Empty cells are related to no state."""
        if self.frame.bijective:
            return np.ones(self.n_cells, dtype=bool)
        self.frame._need_affine("nonempty")
        return np.array([not self.cell(q).as_polytope().is_empty() for q in range(self.n_cells)])

    def cell_tests(self, A) -> tuple[np.ndarray, np.ndarray]:
        """``(inside, meeting)`` per cell for the set ``A`` (requirement 8, used by
        :func:`ddma.core.label_cells`): ``inside[q]`` True only if the cell lies in ``A``,
        ``meeting[q]`` False only if it is disjoint from ``A``. See :func:`cell_set_tests`."""
        lo, hi = self.frame_boxes(np.arange(self.n_cells))
        return cell_set_tests(self.frame, lo, hi, A)

    def to_dict(self) -> dict:
        """Plain-data form."""
        inner = self.partition.to_dict() if hasattr(self.partition, "to_dict") else None
        return {"type": "frame_partition", "frame": self.frame.to_dict(), "partition": inner}

    def __repr__(self) -> str:
        return f"FramePartition({self.frame!r}, n_cells={self.n_cells})"


# ---------------------------------------------------------------------- labelling
#: margin of the linear-frame tests: an inequality is trusted only with this much room
#: (relative to the size of the numbers), so rounding cannot turn a false answer true
_MARGIN = 1e-9
#: margin for values computed by a linear program (the solver's tolerance is about 1e-7)
_LP_MARGIN = 1e-6


def _as_polytope(A) -> Polytope | None:
    if isinstance(A, Polytope):
        return A
    if isinstance(A, Box):
        return Polytope.from_box(A)
    return None


def cell_set_tests(frame: Frame, lo, hi, A) -> tuple[np.ndarray, np.ndarray]:
    """``(inside, meeting)`` for the cells :math:`\\Phi^{-1}([lo_k, hi_k])` and a set ``A``
    of the original space: ``inside[k]`` True only if the cell lies in ``A``; ``meeting[k]``
    False only if the cell and ``A`` are disjoint (both conservative, as
    :func:`ddma.core.box_tests`).

    - Identity and scaled-permutation frames: the cells are boxes; the box tests of
      :func:`ddma.core.box_tests` on them (exact for a box ``A``).
    - Invertible affine frames and a :class:`~ddma.core.Box` or
      :class:`~ddma.core.Polytope` ``A``: *inside* compares the support function of the
      parallelotope with each inequality of ``A`` [elementary; exact up to a relative margin
      of 1e-9]; *disjoint* is decided by a separating face of ``A`` or of the cell, else by
      one linear program per remaining cell, with ``A`` enlarged by a relative margin of
      1e-6 (above the solver's tolerance), so that a "disjoint" answer is not wrong
      [elementary]. Identity and scaled-permutation frames with a polytope take this route.
    - Liftings with a box or polytope ``A``: the same with the cell polytopes, one LP per
      inequality (slow; margin 1e-6). An empty cell is reported as disjoint and not inside.
    - Any other case with an inverse enclosure: the box tests on the enclosing boxes (sound,
      not exact). Otherwise ``TypeError``: no sound test is known.
    """
    from ..goal.labels import box_tests

    lo = np.atleast_2d(np.asarray(lo, float))
    hi = np.atleast_2d(np.asarray(hi, float))
    K = lo.shape[0]
    f = frame
    P = _as_polytope(A)
    box_frame = f.kind in ("identity", "scaled_permutation") and not isinstance(A, Polytope)
    if box_frame or P is None or not f.is_affine:
        enc = f.inverse_enclosure(lo, hi)
        if enc is None:
            raise TypeError(
                f"no sound cell test for frame {f.name!r} ({f.kind}) and a "
                f"{type(A).__name__}: give the frame an inverse enclosure"
            )
        # exact for scaled permutations: the cell is the enclosing box itself
        return box_tests(A, enc[0], enc[1])
    if P.dim != f.n_in:
        raise ValueError(f"the set has dimension {P.dim}, the state space {f.n_in}")
    H = np.vstack([P.H, P.H_eq, -P.H_eq]) if len(P.H_eq) else P.H
    k = np.concatenate([P.k, P.k_eq, -P.k_eq]) if len(P.H_eq) else P.k
    inside = np.zeros(K, dtype=bool)
    meeting = np.ones(K, dtype=bool)
    if f.bijective:
        Minv = np.linalg.inv(f.matrix)
        c = ((lo + hi) / 2 - f.offset) @ Minv.T  # centres in the original space (K, n)
        r = (hi - lo) / 2  # radii in the frame (K, n)
        G = H @ Minv  # (m, n): rows h' M^-1
        mid = c @ H.T  # (K, m)
        spread = r @ np.abs(G).T  # (K, m)
        scale = _MARGIN * (1.0 + np.abs(k)[None, :] + np.abs(mid) + spread)
        hmax = mid + spread
        hmin = mid - spread
        inside = np.all(hmax <= k[None, :] - scale, axis=1) if len(k) else np.ones(K, bool)
        # separated by a face of A: the cell lies beyond some inequality
        sep = np.any(hmin > k[None, :] + scale, axis=1) if len(k) else np.zeros(K, bool)
        # separated by a face of the cell: Phi(A) misses the box in some coordinate
        if not sep.all():
            sup_hi = P.support(f.matrix) + f.offset  # max of xi_i over A (LP values)
            sup_lo = -P.support(-f.matrix) + f.offset
            tol = _LP_MARGIN * (1.0 + np.abs(sup_hi) + np.abs(sup_lo))[None, :]
            sep |= np.any((sup_hi[None, :] < lo - tol) | (sup_lo[None, :] > hi + tol), axis=1)
        meeting = ~sep
    todo = np.flatnonzero(meeting & ~inside) if f.bijective else np.arange(K)
    Ab = Polytope(H, k + _LP_MARGIN * (1.0 + np.abs(k)))
    for i in todo:
        cell = FrameCell(f, Box(lo[i], hi[i])).as_polytope()
        if not f.bijective and cell.is_empty():
            # a cell with no point is related to no state: not inside, disjoint
            inside[i], meeting[i] = False, False
            continue
        if not f.bijective and len(k):
            s = cell.support(H)
            inside[i] = bool(np.all(s <= k - _LP_MARGIN * (1.0 + np.abs(k) + np.abs(s))))
        meeting[i] = not cell.intersection(Ab).is_empty()
    return inside, meeting
