"""Embedding systems: a continuous abstraction of a nonlinear system on boxes.

The concrete system is :math:`x^+ = f(x, u, w)` (discrete time) or :math:`\\dot x = f(x, u, w)`
(continuous time), with :math:`x \\in \\mathbb R^{n_x}`, inputs :math:`u` and disturbances
:math:`w \\in W = [\\underline w, \\overline w]`. An *inclusion function* :math:`[f]` of
:math:`f` maps boxes of :math:`\\xi = (x, u, w)` to boxes that contain the values of
:math:`f` over them ([harapanahalli2024immrax], Def. 1; ddma writes :math:`[f]` for the
source's :math:`\\mathsf F`, which the Concepts page keeps for learned maps). It induces an
*embedding system* on :math:`\\mathcal T^{2n} = \\{(\\underline x, \\overline x) :
\\underline x \\le \\overline x\\}`, whose single trajectory bounds every trajectory from
the initial box:

- discrete time ([makdesi2026embeddings], Sec. 4.1, eqs. (3)-(4) with Def. 3, the inclusion
  property; the embedding function :math:`G_f` there is any function with that property):
  :math:`(\\underline x^+, \\overline x^+) = [f]([\\underline x, \\overline x],
  [\\underline u, \\overline u], W)`;
- continuous time ([harapanahalli2024immrax], eq. (2); [jafarpour2024interaction], eq.
  (13)): :math:`\\dot{\\underline x}_i = \\underline{[f]}_i(\\underline x,
  \\overline x_{[i:\\underline x]}, \\ldots)`, :math:`\\dot{\\overline x}_i =
  \\overline{[f]}_i(\\underline x_{[i:\\overline x]}, \\overline x, \\ldots)`, where
  :math:`\\overline x_{[i:\\underline x]}` is :math:`\\overline x` with its :math:`i`-th
  entry replaced by :math:`\\underline x_i` (the face of the box on which :math:`x_i` is
  smallest).

Containment: for every initial state in the box and every disturbance in :math:`W`, the
concrete state stays in the embedding box ([jafarpour2024interaction], Prop. 5, cited as
[harapanahalli2024immrax], Prop. 9, continuous time; in discrete time it is the inclusion
property, one step at a time). As a relation ([makdesi2026embeddings], Def. 1, Prop. 1):
the embedding system, with set outputs (its box) and input boxes, is *alternatingly
simulated* by the concrete system through :math:`R = \\{(x, (\\underline x, \\overline x)) :
x \\in [\\underline x, \\overline x]\\}`, :math:`T_{emb} \\preceq_{AS} T_c` with output
inclusion; controlled invariant sets of the embedding give controlled invariant sets of the
concrete system (Prop. 2). The source proves this without disturbances and in discrete time;
with a disturbance set, and for the continuous-time embedding sampled with period
:math:`\\tau`, the relation is ddma's own result R-0034 (new, reviewed).

Inclusion functions (:class:`InclusionFunction`):

- :func:`natural_inclusion`: :math:`f` evaluated in interval arithmetic
  ([harapanahalli2024immrax], Prop. 4; :mod:`ddma.numerics.interval`);
- :func:`jacobian_inclusion`: :math:`f(\\mathring\\xi) + [J](\\xi - \\mathring\\xi)` with an
  interval Jacobian :math:`[J]` (Prop. 5);
- :func:`mixed_jacobian_inclusion`: the same with the Jacobian columns evaluated on boxes
  that open one coordinate at a time (Prop. 7); :func:`mixed_jacobian_matrices` returns the
  matrices, and :class:`LinearFeedbackInclusion` uses them for a closed loop
  :math:`u = K(x - x_{nom}) + u_{ff}` (the source's eq. (6), proven in its App. B);
- :func:`decomposition_inclusion`: from a decomposition function (Coogan and Arcak 2015,
  Thm. 1; in continuous time the embedding of such a thin monotone inclusion function is
  their decomposition approach, [harapanahalli2024immrax], Rem. 10; in discrete time the
  next box is Thm. 1's box);
- :func:`jacobian_bound_inclusion`: Anas Makdesi's bounded-derivative box image of a known
  map (thesis Ch. 3, :class:`ddma.methods.jacobian_image.JacobianBoundImage`).

:class:`EmbeddingSystem` is the abstract system (``step`` / ``vector_field`` on
:math:`\\mathcal T^{2n}`, ``trajectory``), :meth:`EmbeddingSystem.box_dynamics` gives the
concrete-level box form (:class:`ddma.core.BoxDynamics`) that grid abstractions accept, and
:meth:`EmbeddingSystem.as_abstraction` the :class:`ddma.core.Abstraction` with the relation.
See docs/methods/harapanahalli2024immrax.md.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Citation,
    Guarantee,
    Method,
    ModelContainment,
    RelationHolds,
)
from ..core.geometry.sets import Box, BoxSubsets, IntervalPairs, boxes_inside, widen
from ..core.relation.relations import BoxMembership, InputBox, OutputInclusion, Precision, Relation
from ..core.system.systems import identity_output
from ..core.system.timedomain import ContinuousTime, DiscreteTime, is_continuous_time
from ..numerics.interval import Interval, as_interval

__all__ = [
    "MARGIN",
    "EmbeddingSystem",
    "InclusionFunction",
    "LinearFeedbackInclusion",
    "decomposition_inclusion",
    "jacobian_bound_inclusion",
    "jacobian_inclusion",
    "mixed_jacobian_inclusion",
    "mixed_jacobian_matrices",
    "natural_inclusion",
    "build_embedding_abstraction",
    "safety_controller",
]

IMMRAX = "harapanahalli2024immrax"
JAFARPOUR = "jafarpour2024interaction"
EMBEDDINGS = "makdesi2026embeddings"
DEF1_SOURCE = Citation(IMMRAX, "Def. 1 (inclusion function)")
NATURAL_SOURCE = Citation(IMMRAX, "Prop. 4 (natural inclusion function)")
JACOBIAN_SOURCE = Citation(IMMRAX, "Prop. 5 (Jacobian-based inclusion function)")
MIXED_SOURCE = Citation(IMMRAX, "Def. 6, Prop. 7 (mixed Jacobian-based inclusion function)")
FEEDBACK_SOURCE = Citation(IMMRAX, "eq. (6), App. B (closed-loop inclusion function)")
DECOMP_SOURCE = Citation("coogan2015efficient", "Thm. 1, eq. (27)")
CT_SOURCE = Citation(JAFARPOUR, "eq. (13), Prop. 5 (reachability via embedding systems)")
CT_SOURCE_IMMRAX = Citation(IMMRAX, "eq. (2), Prop. 9")
REL_SOURCE = Citation(EMBEDDINGS, "Def. 1, Def. 3, Prop. 1 (alternating simulation)")

#: relative outward margin on every box an embedding returns (floating-point rounding of
#: the inclusion function; the bounds are not interval-verified)
MARGIN = 1e-12


def _widen(lo, hi):
    return widen(lo, hi, MARGIN)


def _rows(a, k: int, n: int, name: str) -> np.ndarray:
    if n == 0:
        return np.zeros((k, 0))
    a = np.atleast_2d(np.asarray(a, dtype=float))
    if a.shape[1] != n:
        raise ValueError(f"{name} must have {n} columns, got shape {a.shape}")
    if a.shape[0] == 1 and k > 1:
        a = np.broadcast_to(a, (k, n))
    if a.shape[0] != k:
        raise ValueError(f"{name} must have {k} rows, got {a.shape[0]}")
    return np.array(a)


# ---------------------------------------------------------------- inclusion functions


class InclusionFunction:
    """An inclusion function :math:`[f]` of :math:`f(x, u, w)` ([harapanahalli2024immrax],
    Def. 1): for boxes of :math:`(x, u, w)`, a box that contains every value of :math:`f`.

    - ``fn(z_lo, z_hi) -> (lo, hi)``: rows of boxes of :math:`z = (x, u, w)` (k, n_x + n_u +
      n_w) to rows of boxes (k, n_out).
    - ``n_x``, ``n_u``, ``n_w``: the split of :math:`z`; ``n_out`` defaults to ``n_x``.
    - ``name``, ``source`` (the citation of the construction), ``origin`` (where ``f`` and
      any bounds come from), ``certified`` (False when an ingredient, such as Jacobian
      bounds, is assumed but not known to hold), ``results`` (theory-register IDs the
      construction rests on; a new one makes every guarantee built on it new, unproven),
      ``additive_disturbance`` (``(w_lo, w_hi)`` when the image already contains an additive
      disturbance box, so that ``n_w`` is 0).

    Call it as ``F(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)``; omitted input or disturbance
    boxes are empty (``n_u`` or ``n_w`` 0) or, for ``u_hi`` / ``w_hi``, equal to the lower
    bound (a point). The returned bounds are not widened (see :data:`MARGIN`).
    """

    def __init__(
        self,
        fn: Callable,
        n_x: int,
        n_u: int = 0,
        n_w: int = 0,
        *,
        n_out: int | None = None,
        name: str = "",
        source: Citation = DEF1_SOURCE,
        origin: str = "",
        certified: bool = True,
        n_evaluations: Callable | None = None,
        results: tuple = (),
        additive_disturbance=None,
    ):
        self.fn = fn
        self.results = tuple(results)
        #: ``(w_lo, w_hi)`` of an additive disturbance box already inside the image (n_w = 0)
        self.additive_disturbance = additive_disturbance
        self.n_x, self.n_u, self.n_w = int(n_x), int(n_u), int(n_w)
        self.n_out = self.n_x if n_out is None else int(n_out)
        self.name = name
        self.source = source
        self.origin = origin
        self.certified = bool(certified)
        self._n_eval = n_evaluations

    @property
    def n_z(self) -> int:
        """Length of :math:`z = (x, u, w)`."""
        return self.n_x + self.n_u + self.n_w

    def z_bounds(self, x_lo, x_hi, u_lo=None, u_hi=None, w_lo=None, w_hi=None):
        """``(z_lo, z_hi)``: the argument boxes stacked into rows of :math:`z`."""
        x_lo = np.atleast_2d(np.asarray(x_lo, dtype=float))
        k = x_lo.shape[0]
        x_lo = _rows(x_lo, k, self.n_x, "x_lo")
        x_hi = _rows(x_hi, k, self.n_x, "x_hi")
        u_lo = _rows(0.0 if u_lo is None else u_lo, k, self.n_u, "u_lo")
        u_hi = u_lo if u_hi is None else _rows(u_hi, k, self.n_u, "u_hi")
        w_lo = _rows(0.0 if w_lo is None else w_lo, k, self.n_w, "w_lo")
        w_hi = w_lo if w_hi is None else _rows(w_hi, k, self.n_w, "w_hi")
        z_lo = np.hstack([x_lo, u_lo, w_lo])
        z_hi = np.hstack([x_hi, u_hi, w_hi])
        if np.any(z_lo > z_hi) or np.any(np.isnan(z_lo)) or np.any(np.isnan(z_hi)):
            raise ValueError("every box needs lo <= hi")
        return z_lo, z_hi

    def __call__(self, x_lo, x_hi, u_lo=None, u_hi=None, w_lo=None, w_hi=None):
        """``(lo, hi)`` (k, n_out): boxes containing :math:`f` over the argument boxes."""
        return self.of_z(*self.z_bounds(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi))

    def of_z(self, z_lo, z_hi):
        """``(lo, hi)`` for rows of boxes of :math:`z = (x, u, w)`."""
        z_lo = np.atleast_2d(np.asarray(z_lo, dtype=float))
        z_hi = np.atleast_2d(np.asarray(z_hi, dtype=float))
        lo, hi = self.fn(z_lo, z_hi)
        lo = np.atleast_2d(np.asarray(lo, dtype=float))
        hi = np.atleast_2d(np.asarray(hi, dtype=float))
        k = z_lo.shape[0]
        if lo.shape != (k, self.n_out) or hi.shape != (k, self.n_out):
            raise ValueError(
                f"inclusion function must return two arrays of shape {(k, self.n_out)}, "
                f"got {lo.shape} and {hi.shape}"
            )
        if np.any(lo > hi + 1e-9 * (1 + np.abs(hi))):
            raise ValueError("inclusion function returned lo > hi")
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def assumption(self, domain: str = "the boxes used") -> Assumption:
        """That this is an inclusion function of :math:`f` on ``domain``, as an
        :class:`ddma.core.Assumption`."""
        return Assumption(
            name="inclusion_function",
            statement=f"[f] ({self.name or 'given'}) contains f(x, u, w) for every (x, u, w) in "
            f"the argument boxes, on {domain} (Def. 1)"
            + (f"; from: {self.origin}" if self.origin else ""),
            origin="given",
            parameters={"n_x": self.n_x, "n_u": self.n_u, "n_w": self.n_w},
            certified=self.certified,
            source=self.source,
            results=self.results,
        )

    @property
    def guarantee(self) -> Guarantee:
        """What a call is worth: :class:`ddma.core.ModelContainment` (every value of
        :math:`f` over the boxes lies in the returned box, up to rounding; the embedding
        widens by :data:`MARGIN`) under :meth:`assumption`."""
        return Guarantee(
            ModelContainment(),
            assumptions=(self.assumption(),),
            sources=(self.source,),
            note="floating-point bounds, not outward-rounded",
        )

    @property
    def n_evaluations(self) -> int:
        """Evaluations of the underlying map so far, when the construction counts them."""
        return 0 if self._n_eval is None else int(self._n_eval())


def _split(z, n_x: int, n_u: int):
    return z[..., :n_x], z[..., n_x : n_x + n_u], z[..., n_x + n_u :]


def natural_inclusion(
    f: Callable, n_x: int, n_u: int = 0, n_w: int = 0, *, origin: str = ""
) -> InclusionFunction:
    """Natural inclusion function of ``f(x, u, w)`` ([harapanahalli2024immrax], Prop. 4).

    ``f`` takes rows ``x`` (k, n_x), ``u`` (k, n_u), ``w`` (k, n_w) and returns (k, n_x),
    written with NumPy operations that :mod:`ddma.numerics.interval` supports (``np.stack`` or
    ``np.array`` of columns, ``x[:, 0]`` or ``x1, x2 = x.T``, ufuncs); it is called once per
    batch with :class:`ddma.numerics.interval.Interval` arguments. An unsupported operation raises
    ``TypeError``.
    """

    def fn(z_lo, z_hi):
        x, u, w = _split(Interval(z_lo, z_hi), n_x, n_u)
        out = as_interval(f(x, u, w))
        if out.ndim == 1:  # one row
            out = out.reshape(1, -1)
        return out.lo, out.hi

    return InclusionFunction(
        fn, n_x, n_u, n_w, name="natural", source=NATURAL_SOURCE, origin=origin
    )


def _center(z_lo, z_hi, center):
    if center is None:
        return 0.5 * (z_lo + z_hi)
    c = np.broadcast_to(np.asarray(center, dtype=float), z_lo.shape)
    if np.any(c < z_lo) or np.any(c > z_hi):
        raise ValueError("the centre must lie in the box (Prop. 5, 7)")
    return np.array(c)


def _jacobian_box(jacobian, z_lo, z_hi, n_x, n_u, n_out):
    """Interval Jacobian (k, n_out, n_z) over the boxes: constant bounds or the natural
    inclusion of a Jacobian function."""
    k, d = z_lo.shape
    if isinstance(jacobian, tuple):
        J_lo = np.broadcast_to(np.asarray(jacobian[0], float), (n_out, d))
        J_hi = np.broadcast_to(np.asarray(jacobian[1], float), (n_out, d))
        return np.broadcast_to(J_lo, (k, n_out, d)), np.broadcast_to(J_hi, (k, n_out, d))
    x, u, w = _split(Interval(z_lo, z_hi), n_x, n_u)
    J = as_interval(jacobian(x, u, w))
    if J.shape != (k, n_out, d):
        raise ValueError(f"the Jacobian must have shape {(k, n_out, d)}, got {J.shape}")
    return J.lo, J.hi


def _eval_point(f, c, n_x, n_u):
    x, u, w = _split(c, n_x, n_u)
    return np.atleast_2d(np.asarray(f(x, u, w), dtype=float))


def _affine_image(f_c, J_lo, J_hi, z_lo, z_hi, c):
    """f(c) + [J]([z] - c) for rows: interval matrix times interval vector."""
    J = Interval(J_lo, J_hi)
    dz = Interval(z_lo - c, z_hi - c)
    P = J * Interval(dz.lo[:, None, :], dz.hi[:, None, :])
    s = P.sum(axis=2)
    return f_c + s.lo, f_c + s.hi


def _check_jacobian(jacobian):
    if isinstance(jacobian, (tuple, list)):
        if len(jacobian) != 2:
            raise ValueError("constant Jacobian bounds are a pair (J_lo, J_hi)")
        lo, hi = (np.asarray(j, float) for j in jacobian)
        if np.any(lo > hi):
            raise ValueError("Jacobian bounds need J_lo <= J_hi")
        return (lo, hi)
    if not callable(jacobian):
        raise TypeError("jacobian must be a callable or a pair (J_lo, J_hi)")
    return jacobian


def jacobian_inclusion(
    f: Callable,
    jacobian,
    n_x: int,
    n_u: int = 0,
    n_w: int = 0,
    *,
    center=None,
    origin: str = "",
    certified: bool = True,
) -> InclusionFunction:
    """Jacobian-based inclusion function ([harapanahalli2024immrax], Prop. 5):
    :math:`[f](\\xi) = f(\\mathring \\xi) + [J]([\\xi] - \\mathring \\xi)`.

    - ``jacobian``: a function ``J(x, u, w) -> (k, n_x, n_z)`` of :math:`\\partial f/
      \\partial (x, u, w)` written with NumPy operations (its natural inclusion is the
      interval Jacobian over the box), or a pair ``(J_lo, J_hi)`` (n_x, n_z) of constant
      Jacobian bounds valid on every box used (then ``certified`` says whether they are
      known to hold).
    - ``center``: the point :math:`\\mathring\\xi` (default: the box midpoint); it must lie
      in the box.
    """
    jacobian = _check_jacobian(jacobian)

    def fn(z_lo, z_hi):
        c = _center(z_lo, z_hi, center)
        J_lo, J_hi = _jacobian_box(jacobian, z_lo, z_hi, n_x, n_u, n_x)
        return _affine_image(_eval_point(f, c, n_x, n_u), J_lo, J_hi, z_lo, z_hi, c)

    return InclusionFunction(
        fn, n_x, n_u, n_w, name="jacobian", source=JACOBIAN_SOURCE, origin=origin,
        certified=certified,
    )  # fmt: skip


def _permutation(permutation, d):
    if permutation is None:
        return np.arange(d)
    p = np.asarray(permutation, dtype=int).reshape(-1)
    if sorted(p.tolist()) != list(range(d)):
        raise ValueError(f"the permutation must order 0..{d - 1}, got {p.tolist()}")
    return p


def mixed_jacobian_matrices(
    jacobian, z_lo, z_hi, n_x: int, n_u: int = 0, *, center=None, permutation=None
):
    """``(M_lo, M_hi)`` (k, n_out, n_z): the matrix :math:`\\mathsf M^{\\mathring\\xi}_\\sigma`
    of [harapanahalli2024immrax], Prop. 7: column :math:`\\sigma(i)` is that column of the
    interval Jacobian over the box whose coordinates :math:`\\sigma(1), \\ldots, \\sigma(i)`
    span their intervals and the others sit at the centre. ``permutation`` is
    :math:`\\sigma` as 0-based indices (default the identity order). Prop. 7(i): for every
    :math:`\\xi` in the box, :math:`f(\\xi) \\in [\\mathsf M](\\xi - \\mathring\\xi) +
    f(\\mathring\\xi)`."""
    jacobian = _check_jacobian(jacobian)
    z_lo = np.atleast_2d(np.asarray(z_lo, float))
    z_hi = np.atleast_2d(np.asarray(z_hi, float))
    k, d = z_lo.shape
    c = _center(z_lo, z_hi, center)
    sigma = _permutation(permutation, d)
    if isinstance(jacobian, tuple):
        J_lo, J_hi = _jacobian_box(jacobian, z_lo, z_hi, n_x, n_u, jacobian[0].shape[0])
        return np.array(J_lo), np.array(J_hi)
    M_lo = M_hi = None
    lo_i, hi_i = c.copy(), c.copy()
    for col in sigma:  # open coordinate sigma(i), then read column sigma(i)
        lo_i[:, col], hi_i[:, col] = z_lo[:, col], z_hi[:, col]
        x, u, w = _split(Interval(lo_i, hi_i), n_x, n_u)
        J = as_interval(jacobian(x, u, w))
        if J.ndim != 3 or J.shape[0] != k or J.shape[2] != d:
            raise ValueError(f"the Jacobian must have shape (k, n_out, {d}), got {J.shape}")
        if M_lo is None:
            M_lo = np.empty(J.shape)
            M_hi = np.empty(J.shape)
        M_lo[:, :, col] = J.lo[:, :, col]
        M_hi[:, :, col] = J.hi[:, :, col]
    return M_lo, M_hi


def mixed_jacobian_inclusion(
    f: Callable,
    jacobian,
    n_x: int,
    n_u: int = 0,
    n_w: int = 0,
    *,
    center=None,
    permutation=None,
    origin: str = "",
    certified: bool = True,
) -> InclusionFunction:
    """Mixed Jacobian-based inclusion function ([harapanahalli2024immrax], Prop. 7(ii)):
    :math:`f(\\mathring\\xi) + [\\mathsf M^{\\mathring\\xi}_\\sigma]([\\xi] - \\mathring\\xi)`
    (:func:`mixed_jacobian_matrices`). Never looser than :func:`jacobian_inclusion` with
    the same centre when ``jacobian`` is a function whose natural inclusion is monotone
    (each column comes from a sub-box); with constant bounds the two coincide."""
    jacobian = _check_jacobian(jacobian)

    def fn(z_lo, z_hi):
        c = _center(z_lo, z_hi, center)
        M_lo, M_hi = mixed_jacobian_matrices(
            jacobian, z_lo, z_hi, n_x, n_u, center=c, permutation=permutation
        )
        return _affine_image(_eval_point(f, c, n_x, n_u), M_lo, M_hi, z_lo, z_hi, c)

    return InclusionFunction(
        fn, n_x, n_u, n_w, name="mixed_jacobian", source=MIXED_SOURCE, origin=origin,
        certified=certified,
    )  # fmt: skip


class LinearFeedbackInclusion:
    """Closed-loop inclusion function for :math:`u = K(x - x_{nom}) + u_{ff}`, after
    [harapanahalli2024immrax], eq. (6) and App. B:

    .. math:: [f_\\pi] = ([\\mathsf M_x] + [\\mathsf M_u] K)([x] - x_{nom}) +
              [\\mathsf M_w]([w] - w_{nom}) + f(x_{nom}, u_{ff}, w_{nom}),

    with :math:`[\\mathsf M_x\\ \\mathsf M_u\\ \\mathsf M_w]` mixed Jacobian matrices
    (:func:`mixed_jacobian_matrices`) at the centre :math:`(x_{nom}, u_{ff}, w_{nom})`.

    ``variant``:

    - ``"corrected"`` (default; new, reviewed, R-0035): the matrices are taken over the box
      :math:`[\\hat x] \\times (K([\\hat x] - x_{nom}) + u_{ff}) \\times [\\hat w]`, where
      :math:`[\\hat x]`, :math:`[\\hat w]` are the smallest boxes containing the argument
      boxes and the nominal point. Then every :math:`(x, \\pi(x), w)` with :math:`x`,
      :math:`w` in the argument boxes lies in that box with the centre, so Prop. 7(i)
      applies, and the formula holds on any argument box, also on the faces the
      continuous-time embedding (2) evaluates.
    - ``"published"``: the source's construction, the matrices over
      :math:`[x] \\times \\{u_{ff}\\} \\times [w]` (the input interval degenerate, as in
      App. B and the source's code). App. B then applies Prop. 7(i) at
      :math:`u = \\pi(x) \\ne u_{ff}`, outside that box, and the embedding (2) evaluates it
      on faces that need not contain :math:`x_{nom}`; the result is not an inclusion function
      in general (counterexample in tests/test_embedding.py; literature errata). Kept to
      reproduce the source's numbers; its assumption is marked uncertified.

    :meth:`at` returns the :class:`InclusionFunction` (of :math:`(x, w)`, no input) for one
    nominal point.
    """

    VARIANTS = ("corrected", "published")

    def __init__(
        self,
        f: Callable,
        jacobian,
        n_x: int,
        n_u: int,
        n_w: int,
        K,
        permutation=None,
        variant: str = "corrected",
    ):
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}")
        self.f = f
        self.jacobian = _check_jacobian(jacobian)
        self.n_x, self.n_u, self.n_w = int(n_x), int(n_u), int(n_w)
        self.K = np.asarray(K, dtype=float).reshape(self.n_u, self.n_x)
        self.permutation = permutation
        self.variant = variant

    def at(self, x_nom, u_ff, w_nom=None) -> InclusionFunction:
        """The closed-loop inclusion function for the nominal point (one row each)."""
        n_x, n_u, n_w = self.n_x, self.n_u, self.n_w
        x_nom = np.asarray(x_nom, float).reshape(1, n_x)
        u_ff = np.asarray(u_ff, float).reshape(1, n_u)
        w_nom = np.zeros((1, n_w)) if w_nom is None else np.asarray(w_nom, float).reshape(1, n_w)
        f_nom = _eval_point(self.f, np.hstack([x_nom, u_ff, w_nom]), n_x, n_u)
        Kt = self.K
        corrected = self.variant == "corrected"

        def fn(z_lo, z_hi):
            k = z_lo.shape[0]
            x_lo, x_hi = z_lo[:, :n_x], z_hi[:, :n_x]
            w_lo, w_hi = z_lo[:, n_x:], z_hi[:, n_x:]
            uk = np.broadcast_to(u_ff, (k, n_u))
            if corrected:
                hx_lo, hx_hi = np.minimum(x_lo, x_nom), np.maximum(x_hi, x_nom)
                hw_lo, hw_hi = np.minimum(w_lo, w_nom), np.maximum(w_hi, w_nom)
                du = Interval(hx_lo - x_nom, hx_hi - x_nom) @ Interval(Kt.T)  # (k, n_u)
                u_lo_, u_hi_ = uk + du.lo, uk + du.hi
            else:
                hx_lo, hx_hi, hw_lo, hw_hi = x_lo, x_hi, w_lo, w_hi
                u_lo_ = u_hi_ = uk
            xi_lo = np.hstack([hx_lo, u_lo_, hw_lo])
            xi_hi = np.hstack([hx_hi, u_hi_, hw_hi])
            c = np.hstack([np.broadcast_to(x_nom, (k, n_x)), uk, np.broadcast_to(w_nom, (k, n_w))])
            M_lo, M_hi = _mixed_matrices_unchecked(
                self.jacobian, xi_lo, xi_hi, c, n_x, n_u, self.permutation
            )
            M = Interval(M_lo, M_hi)
            Mx, Mu, Mw = M[:, :, :n_x], M[:, :, n_x : n_x + n_u], M[:, :, n_x + n_u :]
            A = Mx + Mu @ Kt  # (k, n_x, n_x)
            dx = Interval(x_lo - x_nom, x_hi - x_nom)
            out = (A * Interval(dx.lo[:, None, :], dx.hi[:, None, :])).sum(axis=2)
            if n_w:
                dw = Interval(w_lo - w_nom, w_hi - w_nom)
                out = out + (Mw * Interval(dw.lo[:, None, :], dw.hi[:, None, :])).sum(axis=2)
            return f_nom + out.lo, f_nom + out.hi

        return InclusionFunction(
            fn, n_x, 0, n_w, name=f"linear_feedback_{self.variant}", source=FEEDBACK_SOURCE,
            certified=corrected, results=("R-0035",) if corrected else (),
            origin="corrected closed-loop inclusion (new, reviewed, R-0035)" if corrected
            else "source's eq. (6) as published (not an inclusion function in general)",
        )  # fmt: skip


def _mixed_matrices_unchecked(jacobian, xi_lo, xi_hi, c, n_x, n_u, permutation):
    """:func:`mixed_jacobian_matrices` without the centre-in-box check (the "published"
    variant evaluates the source's formula where the centre may lie outside the box)."""
    k, d = xi_lo.shape
    sigma = _permutation(permutation, d)
    if isinstance(jacobian, tuple):
        J_lo, J_hi = _jacobian_box(jacobian, xi_lo, xi_hi, n_x, n_u, jacobian[0].shape[0])
        return np.array(J_lo), np.array(J_hi)
    M_lo = M_hi = None
    lo_i, hi_i = c.copy(), c.copy()
    for col in sigma:
        lo_i[:, col], hi_i[:, col] = xi_lo[:, col], xi_hi[:, col]
        x, u, w = _split(Interval(np.minimum(lo_i, hi_i), np.maximum(lo_i, hi_i)), n_x, n_u)
        J = as_interval(jacobian(x, u, w))
        if M_lo is None:
            M_lo, M_hi = np.empty(J.shape), np.empty(J.shape)
        M_lo[:, :, col] = J.lo[:, :, col]
        M_hi[:, :, col] = J.hi[:, :, col]
    return M_lo, M_hi


def decomposition_inclusion(D, n_x: int, n_u: int = 0) -> InclusionFunction:
    """Inclusion function from a decomposition function ``D``
    (:class:`ddma.methods.mixed_monotone.DecompositionFunction`; Coogan and Arcak 2015, Thm. 1):
    :math:`[d(\\underline x, \\underline w, \\overline x, \\overline w, u),
    d(\\overline x, \\overline w, \\underline x, \\underline w, u)]` for a single input
    point (``u_lo == u_hi``). Disturbance boxes come from the call (the embedding's ``W``),
    not from ``D.W``. Monotone and thin; the discrete-time embedding step is Thm. 1's box, and
    the continuous-time embedding is the decomposition approach ([harapanahalli2024immrax],
    Rem. 10)."""

    def fn(z_lo, z_hi):
        x_lo, u_lo, w_lo = _split(z_lo, n_x, n_u)
        x_hi, u_hi, w_hi = _split(z_hi, n_x, n_u)
        if np.any(u_lo != u_hi):
            raise ValueError("a decomposition function takes one input point (u_lo == u_hi)")
        a = D(x_lo, w_lo, x_hi, w_hi, u_lo)
        b = D(x_hi, w_hi, x_lo, w_lo, u_lo)
        if np.any(a > b + 1e-9 * (1 + np.abs(b))):
            raise ValueError("d is not a decomposition function on this box (C2/C3 fail)")
        return a, b

    return InclusionFunction(
        fn, n_x, n_u, D.n_w, name="decomposition", source=DECOMP_SOURCE, origin=D.origin,
        certified=D.certified,
    )  # fmt: skip


def jacobian_bound_inclusion(image, n_u: int = 0) -> InclusionFunction:
    """Inclusion function from Anas Makdesi's bounded-derivative box image of a known map
    (``image``: a :class:`ddma.methods.jacobian_image.JacobianBoundImage`; thesis Ch. 3, Prop. 7,
    Prop. 10). Its additive disturbance box is part of ``image`` (so ``n_w`` = 0); input
    boxes need ``image.B_lo``, ``B_hi``. As for the other
    inclusion functions, the boxes are not widened against rounding: their user does that."""
    n_x = image.n_x

    def fn(z_lo, z_hi):
        x_lo, x_hi = z_lo[:, :n_x], z_hi[:, :n_x]
        u_lo, u_hi = z_lo[:, n_x:], z_hi[:, n_x:]
        if n_u == 0 or np.array_equal(u_lo, u_hi):
            return image.computed_box(x_lo, x_hi, u_lo)
        return image.computed_box(x_lo, x_hi, u_lo, u_hi)

    return InclusionFunction(
        fn, n_x, n_u, 0, name="jacobian_bounds", source=Citation(
            "makdesi2023thesis", "Sec. 3.1.2, Prop. 7, Prop. 10"), origin=image.origin,
        certified=image.certified, n_evaluations=lambda: image.n_evaluations,
        additive_disturbance=(image.w_lo, image.w_hi),
    )  # fmt: skip


# ------------------------------------------------------------------- embedding system


def _box_pair(B, n: int, name: str):
    if B is None:
        return None
    lo, hi = (B.lo, B.hi) if hasattr(B, "lo") else B
    lo = np.broadcast_to(np.asarray(lo, float), (n,)).copy()
    hi = np.broadcast_to(np.asarray(hi, float), (n,)).copy()
    if np.any(lo > hi):
        raise ValueError(f"{name} needs lo <= hi")
    return Box(lo, hi)


class _EmbeddingBoxDynamics:
    """Concrete-level box form of an embedding system (:class:`ddma.core.BoxDynamics`):
    ``successor_box(x_lo, x_hi, u_lo, u_hi)`` is one step of the embedding, widened by
    :data:`MARGIN`."""

    #: relative margin against rounding on every box (:func:`ddma.core.geometry.sets.widen`)
    margin = MARGIN

    def __init__(self, emb):
        self.emb = emb

    def successor_box(self, x_lo, x_hi, u_lo=None, u_hi=None):
        """Rows ``(lo, hi)`` containing every successor of the box pairs (one embedding
        step; continuous time: the flow over ``tau``, numerically integrated)."""
        return self.emb.successor(x_lo, x_hi, u_lo, u_hi)

    def box_image(self, lo, hi, u):
        """``(ylo, yhi)`` for cells and input points, the signature of
        :func:`ddma.methods.symbolic.build_box_abstraction` (no check against ``X``: the builder
        disables pairs whose box leaves it). In continuous time a row whose integration left
        ``X`` at an intermediate node or stage (or whose integration inverted a box) is
        returned as a box sticking out of ``X`` on every side, so the builder disables it
        too (the inclusion function is assumed on ``X`` only)."""
        emb = self.emb
        if not emb.continuous:
            return emb.successor(lo, hi, u, u, check_X=False)
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        u_lo, u_hi = emb._inputs(lo.shape[0], u, u)
        ylo, yhi, ok = emb._flow(lo, hi, u_lo, u_hi)
        ylo, yhi = _widen(ylo, yhi)
        if emb.X is not None:  # a finite box around X with a margin: the builder disables it
            pad = 1.0 + (emb.X.hi - emb.X.lo)
            ylo[~ok], yhi[~ok] = emb.X.lo - pad, emb.X.hi + pad
        else:
            ylo[~ok], yhi[~ok] = -np.inf, np.inf
        return ylo, yhi

    @property
    def guarantee(self) -> Guarantee:
        """What the boxes are worth (the embedding's containment guarantee)."""
        return self.emb.containment_guarantee()


class EmbeddingSystem:
    """The embedding system of an inclusion function: a deterministic system on boxes.

    - ``inclusion``: an :class:`InclusionFunction` of the concrete :math:`f(x, u, w)`.
    - ``time``: ``"discrete"`` (the next box is :math:`[f]` of the current boxes,
      [makdesi2026embeddings] eqs. (3)-(4)) or ``"continuous"`` (the vector field (2) of
      [harapanahalli2024immrax], integrated with ``method`` ``"euler"`` or ``"rk4"`` and
      ``substeps`` steps per period ``tau``).
    - ``W``: the disturbance box (a :class:`ddma.core.Box` or ``(lo, hi)``), required when
      the inclusion function has disturbance coordinates.
    - ``X``: the state box on which the inclusion function is assumed (None: everywhere). An
      abstract input whose next box leaves ``X`` is not enabled (the successor is then
      reported as empty, ``lo > hi``).
    - ``U``: the input box (None: unrestricted).

    As a system record (``ddma.core.System``): state space :class:`ddma.core.IntervalPairs`
    (the points ``concatenate([lo, hi])``), inputs the input boxes the same way, outputs
    :class:`ddma.core.BoxSubsets` of ``X`` with :meth:`output` the box. ``step(z, v)`` and,
    in continuous time, ``vector_field(z, v)`` act on rows of such points.
    """

    def __init__(
        self,
        inclusion: InclusionFunction,
        *,
        time: str = "discrete",
        tau: float | None = None,
        W=None,
        X=None,
        U=None,
        method: str = "rk4",
        substeps: int = 10,
        name: str = "",
    ):
        if not isinstance(inclusion, InclusionFunction):
            raise TypeError("inclusion must be an InclusionFunction")
        self.inclusion = inclusion
        self.n_x, self.n_u, self.n_w = inclusion.n_x, inclusion.n_u, inclusion.n_w
        if inclusion.n_out != self.n_x:
            raise ValueError("an embedding needs an inclusion function with n_out == n_x")
        if time not in ("discrete", "continuous"):
            raise ValueError("time must be 'discrete' or 'continuous'")
        self.continuous = time == "continuous"
        if self.continuous and (tau is None or not tau > 0):
            raise ValueError("a continuous-time embedding needs a sampling period tau > 0")
        self.tau = None if tau is None else float(tau)
        if method not in ("euler", "rk4"):
            raise ValueError("method must be 'euler' or 'rk4'")
        self.method = method
        self.substeps = int(substeps)
        if self.substeps < 1:
            raise ValueError("substeps must be >= 1")
        if self.n_w and W is None:
            raise ValueError("W is required when the inclusion function has disturbances")
        self.W = _box_pair(W, self.n_w, "W") if self.n_w else None
        self.X = _box_pair(X, self.n_x, "X")
        self.U = _box_pair(U, self.n_u, "U") if self.n_u else None
        self.name = name
        # system signature (ddma.core.System)
        self.state_space = IntervalPairs(self.n_x, self.X)
        self.input_space = IntervalPairs(self.n_u, self.U)
        self.output_space = BoxSubsets(self.X)
        self.initial = self.state_space
        self.time = ContinuousTime() if self.continuous else DiscreteTime(self.tau)
        self.disturbance = None
        self.measurement_noise = None

    # ----------------------------------------------------------------- signature
    def output(self, z) -> Box:
        """:math:`H(\\underline x, \\overline x) = [\\underline x, \\overline x]` (one point)."""
        lo, hi = self.state_space.split(np.asarray(z, float).reshape(-1))
        return Box(lo, hi)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics on the boxes."""
        from ..core import PointDynamics, VectorField

        return (PointDynamics, VectorField) if self.continuous else (PointDynamics,)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "system",
            "class": type(self).__name__,
            "name": self.name,
            "state_space": self.state_space.to_dict(),
            "input_space": self.input_space.to_dict(),
            "output_space": self.output_space.to_dict(),
            "time": self.time.to_dict(),
            "inclusion": self.inclusion.name,
            "tau": self.tau,
            "method": self.method if self.continuous else None,
            "substeps": self.substeps if self.continuous else None,
        }

    # ----------------------------------------------------------------- dynamics
    def _w(self, k):
        if not self.n_w:
            return None, None
        return np.broadcast_to(self.W.lo, (k, self.n_w)), np.broadcast_to(self.W.hi, (k, self.n_w))

    def _inputs(self, k, u_lo, u_hi):
        if not self.n_u:
            return None, None
        u_lo = _rows(u_lo, k, self.n_u, "u_lo")
        u_hi = u_lo if u_hi is None else _rows(u_hi, k, self.n_u, "u_hi")
        if np.any(u_lo > u_hi):
            raise ValueError("input boxes need u_lo <= u_hi")
        if self.U is not None and (np.any(u_lo < self.U.lo) or np.any(u_hi > self.U.hi)):
            raise ValueError("input boxes must lie in U")
        return u_lo, u_hi

    def _image(self, x_lo, x_hi, u_lo, u_hi):
        k = x_lo.shape[0]
        w_lo, w_hi = self._w(k)
        return self.inclusion(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)

    def field(self, x_lo, x_hi, u_lo=None, u_hi=None):
        """Continuous time: :math:`(\\dot{\\underline x}, \\dot{\\overline x})` of the
        embedding vector field ([harapanahalli2024immrax], eq. (2)): coordinate :math:`i` of
        the lower (upper) bound from the inclusion function on the face of the box where
        :math:`x_i = \\underline x_i` (:math:`\\overline x_i`). Two calls of the inclusion
        function with ``k n_x`` rows."""
        x_lo = np.atleast_2d(np.asarray(x_lo, float))
        x_hi = np.atleast_2d(np.asarray(x_hi, float))
        k, n = x_lo.shape
        u_lo, u_hi = self._inputs(k, u_lo, u_hi)
        eye = np.eye(n, dtype=bool)
        # lower faces: hi_i := lo_i; upper faces: lo_i := hi_i (rows (k*n, n))
        lo_rep = np.repeat(x_lo, n, axis=0)
        hi_rep = np.repeat(x_hi, n, axis=0)
        mask = np.tile(eye, (k, 1))
        hi_face = np.where(mask, lo_rep, hi_rep)
        lo_face = np.where(mask, hi_rep, lo_rep)

        def rep(a):
            return None if a is None else np.repeat(a, n, axis=0)

        f_lo, _ = self._image(lo_rep, hi_face, rep(u_lo), rep(u_hi))
        _, f_hi = self._image(lo_face, hi_rep, rep(u_lo), rep(u_hi))
        d_lo = f_lo[mask].reshape(k, n)
        d_hi = f_hi[mask].reshape(k, n)
        return d_lo, d_hi

    def vector_field(self, z, v=None):
        """Continuous time: the embedding vector field at rows ``z = [lo, hi]`` (k, 2 n_x),
        with input boxes ``v = [u_lo, u_hi]`` (k, 2 n_u)."""
        if not self.continuous:
            raise TypeError("a discrete-time embedding has no vector field")
        z = np.atleast_2d(np.asarray(z, float))
        u_lo, u_hi = self._split_v(z.shape[0], v)
        d_lo, d_hi = self.field(z[:, : self.n_x], z[:, self.n_x :], u_lo, u_hi)
        return np.hstack([d_lo, d_hi])

    rhs = vector_field

    def _split_v(self, k, v):
        if not self.n_u:
            return None, None
        v = _rows(v, k, 2 * self.n_u, "v")
        return v[:, : self.n_u], v[:, self.n_u :]

    def _flow(self, x_lo, x_hi, u_lo, u_hi):
        """Integrate the embedding over tau; returns (lo, hi, ok) with ok False where an
        intermediate box left X."""
        h = self.tau / self.substeps
        lo, hi = x_lo.copy(), x_hi.copy()
        ok = self._inside(lo, hi)

        def F(a, b):
            nonlocal ok
            # a stage whose box inverted (lower > upper) is an integration failure: the row
            # is not enabled (use more substeps); evaluate it on the sorted box meanwhile
            ok = ok & np.all(a <= b, axis=1)
            a, b = np.minimum(a, b), np.maximum(a, b)
            ok = ok & self._inside(a, b)  # every stage box must stay in X too
            if self.X is not None:  # evaluate the field only on boxes inside X
                a = np.clip(a, self.X.lo, self.X.hi)
                b = np.clip(b, self.X.lo, self.X.hi)
            return self.field(a, b, u_lo, u_hi)

        for _ in range(self.substeps):
            k1 = F(lo, hi)
            if self.method == "euler":
                lo, hi = lo + h * k1[0], hi + h * k1[1]
            else:
                k2 = F(lo + 0.5 * h * k1[0], hi + 0.5 * h * k1[1])
                k3 = F(lo + 0.5 * h * k2[0], hi + 0.5 * h * k2[1])
                k4 = F(lo + h * k3[0], hi + h * k3[1])
                lo = lo + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                hi = hi + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            inverted = np.any(lo > hi, axis=1)
            ok &= ~inverted
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            ok &= self._inside(lo, hi)
        return lo, hi, ok

    def _inside(self, lo, hi, margin: float = 0.0):
        """Rows whose box lies in X (``margin``: by how much it was widened), as in the grid
        builders (:func:`ddma.core.geometry.sets.boxes_inside`)."""
        if self.X is None:
            return np.ones(lo.shape[0], dtype=bool)
        return boxes_inside(lo, hi, self.X.lo, self.X.hi, margin)

    def successor(self, x_lo, x_hi, u_lo=None, u_hi=None, check_X: bool = True):
        """``(lo, hi)`` (k, n_x): the next box of each row (one step, or the flow over
        ``tau``), widened by :data:`MARGIN`. With ``check_X``, a row whose box (or, in
        continuous time, any integration node) leaves ``X`` is returned empty
        (``lo = +inf``, ``hi = -inf``): the input is not enabled there."""
        x_lo = np.atleast_2d(np.asarray(x_lo, float))
        x_hi = np.atleast_2d(np.asarray(x_hi, float))
        k = x_lo.shape[0]
        if x_hi.shape != x_lo.shape or x_lo.shape[1] != self.n_x or np.any(x_lo > x_hi):
            raise ValueError(f"boxes must have shape (k, {self.n_x}) with lo <= hi")
        u_lo, u_hi = self._inputs(k, u_lo, u_hi)
        if self.continuous:
            lo, hi, ok = self._flow(x_lo, x_hi, u_lo, u_hi)
        else:
            lo, hi = self._image(x_lo, x_hi, u_lo, u_hi)
            ok = np.ones(k, dtype=bool)
        lo, hi = _widen(lo, hi)
        if not check_X:
            return lo, hi
        ok &= self._inside(lo, hi, MARGIN)
        lo[~ok], hi[~ok] = np.inf, -np.inf
        return lo, hi

    def step(self, z, v=None):
        """Rows of next embedding states ``[lo, hi]`` (k, 2 n_x) from ``z`` (k, 2 n_x) and
        input boxes ``v`` (k, 2 n_u); empty rows (``lo > hi``) where the input is not
        enabled."""
        z = np.atleast_2d(np.asarray(z, float))
        u_lo, u_hi = self._split_v(z.shape[0], v)
        lo, hi = self.successor(z[:, : self.n_x], z[:, self.n_x :], u_lo, u_hi)
        return np.hstack([lo, hi])

    def trajectory(self, x_lo, x_hi, u_lo=None, u_hi=None, steps: int = 1):
        """``(lo, hi)`` of shape (steps + 1, n_x): the embedding trajectory from one box
        with constant input box (or per-step inputs, shape (steps, n_u)). Stops filling (the
        rest is empty) once a box leaves ``X``."""
        lo = np.atleast_2d(np.asarray(x_lo, float)).reshape(1, self.n_x)
        hi = np.atleast_2d(np.asarray(x_hi, float)).reshape(1, self.n_x)
        out_lo = np.full((steps + 1, self.n_x), np.inf)
        out_hi = np.full((steps + 1, self.n_x), -np.inf)
        out_lo[0], out_hi[0] = lo, hi

        def at(a, t):
            if a is None or not self.n_u:
                return a
            a = np.atleast_2d(np.asarray(a, float))
            return a[t : t + 1] if a.shape[0] > 1 else a

        for t in range(steps):
            u_hi_t = at(u_lo, t) if u_hi is None else at(u_hi, t)
            lo, hi = self.successor(lo, hi, at(u_lo, t), u_hi_t)
            if np.any(lo > hi):
                break
            out_lo[t + 1], out_hi[t + 1] = lo, hi
        return out_lo, out_hi

    def box_dynamics(self) -> _EmbeddingBoxDynamics:
        """The concrete-level box form (:class:`ddma.core.BoxDynamics`, and the
        ``box_image(lo, hi, u)`` of :func:`ddma.methods.symbolic.build_box_abstraction`)."""
        return _EmbeddingBoxDynamics(self)

    # --------------------------------------------------------------- guarantees
    def _assumptions(self) -> tuple:
        X = "X" if self.X is not None else "R^n"
        out = [self.inclusion.assumption(domain=f"{X} x U x W")]
        if self.continuous:
            out.append(
                Assumption(
                    name="embedding_integration",
                    statement=f"the {self.method} integration of the embedding ODE with "
                    f"{self.substeps} steps per tau = {self.tau} gives its exact flow (or an "
                    "outer bound of it); not interval-verified, and intermediate times "
                    "between integration nodes are not checked against X; f is assumed locally "
                    "Lipschitz (unique solutions; needed for the containment, R-0034)",
                    origin="given",
                    parameters={"method": self.method, "substeps": self.substeps},
                    certified=False,
                )
            )
        return tuple(out)

    def _new(self) -> bool:
        d = self.inclusion.additive_disturbance
        disturbed = d is not None and np.any(np.asarray(d[1]) > np.asarray(d[0]))
        return bool(self.n_w) or disturbed or self.continuous

    def containment_guarantee(self) -> Guarantee:
        """The containment of one step: every successor of every state of a box under every
        input of the input box and every disturbance lies in :meth:`successor`
        (:class:`ddma.core.ModelContainment`)."""
        srcs = (self.inclusion.source,) + ((CT_SOURCE,) if self.continuous else ())
        return Guarantee(
            ModelContainment(),
            assumptions=self._assumptions(),
            sources=srcs,
            note=(
                "continuous time: Prop. 5 of the cited source for the exact flow"
                if self.continuous
                else "discrete time: the inclusion property (Def. 3 of makdesi2026embeddings)"
            )
            + "; floating point, widened by a relative 1e-12",
        )

    def _check_covers(self, concrete) -> None:
        """Refuse an abstraction whose disturbance box misses part of the concrete
        disturbance set, whose input box leaves the concrete inputs, or whose period differs
        from the concrete system's (discrete time with a period)."""
        sup = _support_box(getattr(concrete, "disturbance", None))
        built_in = self.inclusion.additive_disturbance
        if sup is not None and np.size(sup.lo) and built_in is not None and not self.n_w:
            # the image adds the box [w_lo, w_hi] to f(x, u): the concrete system must be
            # x+ = f(x, u) + w with w in a subset of it
            w_lo, w_hi = (np.asarray(b, float) for b in built_in)
            if sup.lo.shape != w_lo.shape or np.any(w_lo > sup.lo) or np.any(w_hi < sup.hi):
                raise ValueError("the image's disturbance box must contain the concrete one")
        elif sup is not None and np.size(sup.lo):
            if self.W is None or np.any(self.W.lo > sup.lo) or np.any(self.W.hi < sup.hi):
                raise ValueError("the embedding's W must contain the concrete disturbance set")
        elif self.n_w and (np.any(self.W.lo > 0) or np.any(self.W.hi < 0)):
            raise ValueError("the concrete system has no disturbance: W must contain 0")
        if self.n_u:
            cin = concrete.input_space
            lo_c, hi_c = getattr(cin, "lo", None), getattr(cin, "hi", None)
            U = self.U
            if U is None and lo_c is not None and np.all(np.isfinite(lo_c)):
                raise ValueError("give the embedding U (within the concrete input space)")
            if U is not None and lo_c is not None and (np.any(U.lo < lo_c) or np.any(U.hi > hi_c)):
                raise ValueError("the embedding's U must lie in the concrete input space")
        if not self.continuous:
            p = getattr(concrete.time, "period", None)
            if p is not None and self.tau is not None and not np.isclose(p, self.tau):
                raise ValueError("the embedding's tau differs from the concrete period")

    def as_abstraction(self, concrete) -> Abstraction:
        """The :class:`ddma.core.Abstraction` from ``concrete`` (a system record with the
        identity output map, state space ``X``, and the same time domain) to this
        embedding: :math:`T_{emb} \\preceq_{AS} T_c` with output inclusion, the relation
        :class:`ddma.core.BoxMembership` and the interface :class:`ddma.core.InputBox`
        ([makdesi2026embeddings], Def. 1, Prop. 1). With a disturbance set or in continuous
        time (sampled at ``tau`` with inputs held constant) the relation is new, unproven
        (R-0034, reviewed; in continuous time it assumes f locally Lipschitz)."""
        out_map = getattr(concrete, "output_map", identity_output)
        if out_map is not identity_output:
            raise ValueError(
                "the embedding bounds states: the concrete output map must be H(x) = x"
            )
        if self.X is None or not _same_box(self.X, concrete.output_space):
            raise ValueError(
                "the embedding's X must equal the concrete output (= state) space; build the "
                "EmbeddingSystem with X=concrete.state_space"
            )
        if is_continuous_time(concrete.time) != self.continuous:
            raise ValueError("concrete system and embedding must both be continuous or discrete")
        self._check_covers(concrete)
        relation = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=OutputInclusion(),
            precision=Precision(),
            witness=BoxMembership(self.n_x),
            interface=InputBox(self.n_u),
        )
        new = self._new()
        sources = (REL_SOURCE, self.inclusion.source)
        if self.continuous:
            sources += (CT_SOURCE, CT_SOURCE_IMMRAX)
        g = Guarantee(
            RelationHolds(relation),
            assumptions=self._assumptions(),
            sources=sources,
            results=("R-0034",) if new else (),
            note=(
                "IFAC 2026 Prop. 1 is stated in discrete time without disturbance; with a "
                "disturbance set or for the sampled continuous-time embedding the relation is "
                "new, reviewed (R-0034)"
                if new
                else "IFAC 2026 Def. 1, Def. 3, Prop. 1: inclusion property gives the relation"
            ),
        )
        method = Method(
            "ddma.embedding",
            sources=(REL_SOURCE, self.inclusion.source),
            parameters={
                "inclusion": self.inclusion.name,
                "time": "continuous" if self.continuous else "discrete",
                "tau": self.tau,
            },
        )
        return Abstraction(concrete, self, relation, (g,), method)


def _support_box(dist):
    """The support of a disturbance record as a :class:`Box`, or None (no disturbance)."""
    if dist is None:
        return None
    sup = getattr(dist, "support", dist)
    if sup is None or not hasattr(sup, "lo"):
        raise ValueError("the concrete disturbance needs a box support to compare with W")
    return sup


def _same_box(a, b) -> bool:
    return hasattr(b, "lo") and np.array_equal(a.lo, b.lo) and np.array_equal(a.hi, b.hi)


def build_embedding_abstraction(
    embedding: EmbeddingSystem, X, inputs, cells, *, assume_invariant: bool = False, system=None
):
    """Grid abstraction from one step of an embedding system: for each cell of a uniform
    grid of ``cells`` per axis of the box ``X`` (or a :class:`ddma.RectangularPartition` of
    exactly ``X``) and each input point of ``inputs`` (p, n_u), the next box of the cell
    (:meth:`EmbeddingSystem.successor`, the inclusion property of [makdesi2026embeddings]
    Def. 3); the successors are the closed cells meeting it, and a pair whose box leaves
    ``X`` is disabled. "x lies in the cell" is then a feedback refinement relation from the
    concrete system to the result ([reissig2017feedback] Def. V.2, as for
    :func:`ddma.methods.mixed_monotone.build_mixed_monotone_abstraction` [elementary]): the route
    from the continuous embedding to a finite abstraction. Returns a
    :class:`ddma.methods.symbolic.GridAbstraction`.
    ``system``: the concrete (discrete-time) system record, the concrete side of
    :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`. The box ``X`` must lie in the
    embedding's ``X`` (where its inclusion function is assumed); the result's time domain
    has the embedding's period ``tau`` when it has one."""
    from .symbolic import build_box_abstraction

    if embedding.X is not None:  # the inclusion function is assumed on the embedding's X only
        if np.any(np.asarray(X.lo) < embedding.X.lo) or np.any(np.asarray(X.hi) > embedding.X.hi):
            raise ValueError("the grid's box must lie in the embedding's X")
    if inputs is None:  # one placeholder input point (ignored by an embedding with n_u = 0)
        inputs = np.zeros((1, max(embedding.n_u, 1)))
    dyn = embedding.box_dynamics()
    g = embedding.containment_guarantee()
    a = embedding.inclusion.assumption("X x U x W")
    if embedding.continuous:  # the integration assumption joins the inclusion assumption
        a = Assumption(
            name=a.name,
            statement=a.statement + "; " + embedding._assumptions()[1].statement,
            origin=a.origin,
            parameters=dict(a.parameters),
            certified=False,
            source=a.source,
            results=a.results,
        )
    ab = build_box_abstraction(
        dyn.box_image,
        X,
        inputs,
        cells,
        assume_invariant=assume_invariant,
        margin=MARGIN,
        assumption=a,
        how=f"box images from one step of the embedding system ({embedding.inclusion.name} "
        "inclusion function)",
        sources=tuple(g.sources) + (Citation(EMBEDDINGS, "Def. 3 (inclusion property)"),
                                   Citation("reissig2017feedback", "Def. V.2")),
        note=(
            "the next box of a cell contains every successor of its states (inclusion "
            "property); each state related to the cell that locates it gives the feedback "
            "refinement condition of Def. V.2 of reissig2017feedback for the shared input "
            "points [elementary]; pairs whose image leaves X are disabled (Def. V.2, Prop. "
            "VII.1 of reissig2017feedback) [elementary]"
        ),
        system=system,
        method_name="ddma.embedding.grid",
    )  # fmt: skip
    if embedding.tau is not None:  # one box image is one step of length tau
        ab.time = DiscreteTime(embedding.tau)
    return ab


def safety_controller(abstraction, safe_lo, safe_hi):
    """Maximal safety controller for the box ``[safe_lo, safe_hi]`` on a
    :func:`build_embedding_abstraction` result (Tabuada 2009, Thm. 6.6; refinement by
    [reissig2017feedback] Thm. VI.3), the construction of
    :func:`ddma.methods.mixed_monotone.safety_controller`."""
    from .mixed_monotone import safety_controller as _sc

    return _sc(abstraction, safe_lo, safe_hi)
