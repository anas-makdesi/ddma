"""Symmetries of a system and grid abstractions that use them (core requirement 11, CR-10).

A **symmetry** of a system :math:`x^+ \\in F(x, u, w)` (or :math:`\\dot x = f(x, u, w)`,
sampled with period :math:`\\tau`) is a family of maps
:math:`g_\\alpha = (\\phi_\\alpha, \\chi_\\alpha, \\psi_\\alpha)` on states, inputs and
disturbances, indexed by parameters :math:`\\alpha \\in \\mathcal{A}`, with each
:math:`\\phi_\\alpha` invertible, such that

.. math:: F(\\phi_\\alpha(x), \\chi_\\alpha(u), \\psi_\\alpha(w)) = \\phi_\\alpha(F(x, u, w))

(in continuous time: :math:`D\\phi_\\alpha(x) f(x, u, w) = f(\\phi_\\alpha(x),
\\chi_\\alpha(u), \\psi_\\alpha(w))`, the *equivariance* of [sibai2024symmetry], Sec. 2.2;
it maps solutions to solutions, Thm. 1, so the sampled map commutes as above). It is the
same kind of object as the coordinate changes of :mod:`ddma.core.geometry.frames`: a coordinate
change of the state space onto itself that leaves the dynamics unchanged.

What a symmetry buys (theory register R-0071): the successors of a set are transported,
:math:`\\mathrm{Post}(\\phi_\\alpha(S), u) \\subseteq \\phi_\\alpha(\\mathrm{Post}(S, u))`,
when :math:`\\chi_\\alpha(u) = u` and the disturbance set :math:`W` satisfies
:math:`W \\subseteq \\psi_\\alpha(W)` (equality when :math:`\\psi_\\alpha(W) = W`)
(the transport of solutions is Thm. 1 and Thm. 2 as quoted in [sibai2024symmetry],
with a one-line proof in R-0071; the decomposition is its Cor. 1; the condition on
:math:`W` is [elementary]). So if a cell :math:`C` is covered
by :math:`\\bigcup_{\\alpha \\in A} \\phi_\\alpha(R)` for a *representative* cell
:math:`R`, every successor of :math:`C` lies in
:math:`\\bigcup_{\\alpha \\in A} \\phi_\\alpha(B)` for any box :math:`B` containing the
successors of :math:`R`. :class:`SymmetricOracle` uses this: it asks a successor oracle
(:mod:`ddma.core.bound.oracles`) only about representative cells, caches the answers, and
transports them, so a grid abstraction needs one reachability computation per orbit
instead of one per cell. The relation of the result is unchanged ("x lies in the cell" is a
feedback refinement relation, as for any oracle).

Two cases (Anas, CR-10, Q2):

- **aligned**: :math:`A` is one map that sends the representative cell onto the cell
  (shifts by whole cells, rotations of a heading by whole heading cells). Nothing is
  enlarged: the abstraction is the one the oracle gives directly, if the oracle itself
  commutes with the symmetry (up to rounding).
- **enlarged**: :math:`A` is a box of parameters (a turn by any angle of a heading cell, a
  shift by any amount within a cell). The transported box encloses a union of images and
  is in general larger than the oracle's direct answer: the abstraction is sound but can
  be coarser than direct computation. The record says so.

**Who vouches for the symmetry** (Anas, CR-10, Q1): a declared symmetry is an assumption
of the result. :meth:`Symmetry.check_on_samples` tests it on samples and
:meth:`LinearSymmetry.check_linear` decides it exactly for linear systems; ddma never
claims to have proven it for a general nonlinear system, so the assumption is uncertified
unless an exact check passed.

Room left: discrete groups acting by permutations of identical parts (Nilsson and Ozay,
counting abstractions) are :class:`LinearSymmetry` elements; quotient abstractions that
merge whole orbits into one abstract state (the abstract states of [sibai2024symmetry],
Alg. 4) are a later method, not built here. The design of this module is new (no source).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..geometry.sets import unwiden, widen
from ..guarantee.guarantees import Assumption, Citation

__all__ = [
    "Symmetry",
    "TranslationSymmetry",
    "PlanarRigidSymmetry",
    "LinearSymmetry",
    "SymmetricOracle",
    "SYMMETRY_SOURCE",
]

#: equivariance, transport of trajectories and reachable sets
SYMMETRY_SOURCE = Citation(
    "sibai2024symmetry", "Sec. 2.2, Thm. 1, Thm. 2 (quoted from earlier work), Cor. 1"
)


def _rows(a, n: int) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[-1] != n:
        raise ValueError(f"expected rows of length {n}, got shape {a.shape}")
    return a


class Symmetry:
    """A family of maps :math:`g_\\alpha = (\\phi_\\alpha, \\chi_\\alpha, \\psi_\\alpha)`
    under which the dynamics commute (see the module text). Subclasses give the concrete
    families; this base class holds what every symmetry offers:

    - ``n_x``, ``n_alpha``: state and parameter dimensions; ``name``; ``kind``
      (``"translation"``, ``"planar_rigid"``, ``"linear"``);
    - :meth:`act_state`, :meth:`act_input`, :meth:`act_disturbance`: the maps, for rows of
      parameters and rows of points;
    - :meth:`state_jacobian`: :math:`D\\phi_\\alpha` (for the continuous-time check);
    - :meth:`image_box`: a box containing :math:`\\bigcup_{\\alpha \\in A} \\phi_\\alpha(B)`
      for parameter boxes :math:`A` and boxes :math:`B` (row by row);
    - :meth:`representative`: for cells, a representative cell and a parameter box that
      covers the cell (see :class:`SymmetricOracle`);
    - :meth:`check_on_samples`: largest commutation error on random samples;
    - :meth:`assumption`: the assumption a result built with it rests on.
    """

    kind = "general"
    #: True when the maps act on the disturbance (then :class:`SymmetricOracle` needs the
    #: disturbance sets, to check :math:`W \\subseteq \\psi_\\alpha(W)` or a larger base set)
    acts_on_disturbance = False

    def __init__(self, n_x: int, n_alpha: int, name: str = "g"):
        self.n_x = int(n_x)
        self.n_alpha = int(n_alpha)
        self.name = name
        #: set by an exact check (:meth:`LinearSymmetry.check_linear`)
        self.verified = False
        #: the largest error of the last :meth:`check_on_samples`, with its sample count
        self.sample_check: tuple[float, int] | None = None

    # -- the maps -----------------------------------------------------------------------
    def act_state(self, alpha, x) -> np.ndarray:
        """:math:`\\phi_\\alpha(x)` for rows ``alpha`` (k, n_alpha) and ``x`` (k, n_x)."""
        raise NotImplementedError

    def act_input(self, alpha, u) -> np.ndarray:
        """:math:`\\chi_\\alpha(u)`; the identity unless a subclass says otherwise."""
        return np.asarray(u, dtype=float)

    def act_disturbance(self, alpha, w) -> np.ndarray:
        """:math:`\\psi_\\alpha(w)`; the identity unless a subclass says otherwise."""
        return np.asarray(w, dtype=float)

    def state_jacobian(self, alpha, x) -> np.ndarray:
        """:math:`D\\phi_\\alpha(x)`, (k, n_x, n_x)."""
        raise NotImplementedError

    def image_box(self, alpha_lo, alpha_hi, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """A box containing :math:`\\phi_\\alpha(x)` for every :math:`\\alpha` in
        ``[alpha_lo, alpha_hi]`` and every :math:`x` in ``[lo, hi]``, row by row."""
        raise NotImplementedError

    def representative(self, lo, hi):
        """``(rep_lo, rep_hi, alpha_lo, alpha_hi)``: for each cell ``[lo, hi]`` (k, n_x), a
        representative box and a parameter box :math:`A` with
        :math:`[lo, hi] \\subseteq \\bigcup_{\\alpha \\in A} \\phi_\\alpha([rep])`."""
        raise NotImplementedError

    @property
    def aligned(self) -> bool:
        """True when :meth:`representative` always returns a single parameter per cell
        whose map sends the representative onto the cell (no enlargement)."""
        return False

    def input_fixed(self, alpha_lo, alpha_hi, u) -> bool:
        """True when :math:`\\chi_\\alpha(u) = u` for every parameter of the boxes."""
        return True

    def disturbance_cover(self, alpha_lo, alpha_hi, w_lo, w_hi):
        """A box containing :math:`\\psi_\\alpha^{-1}(W)` for every :math:`\\alpha` in the
        parameter box, for the disturbance box :math:`W = [w_lo, w_hi]`. A successor oracle
        for the representative cells must hold for a disturbance set containing it
        (R-0071); the identity on disturbances returns ``W``."""
        return np.asarray(w_lo, float), np.asarray(w_hi, float)

    # -- checks -------------------------------------------------------------------------
    def check_on_samples(
        self,
        F: Callable,
        X,
        U,
        W=None,
        *,
        alphas=None,
        continuous: bool = False,
        n: int = 1000,
        rng=None,
    ) -> float:
        """Largest commutation error on ``n`` random samples, a test, not a proof.

        ``F(x, u, w)``: the step map (``continuous=False``) or vector field
        (``continuous=True``) for rows; ``X``, ``U``, ``W``: boxes ``(lo, hi)`` (or
        :class:`ddma.core.Box`) to sample from (``W`` None: no disturbance, ``F(x, u,
        None)``); ``alphas``: a box of parameters to sample from (default
        :meth:`sample_box`). Returns :math:`\\max \\|F(\\phi x, \\chi u, \\psi w) -
        \\phi F(x, u, w)\\|_\\infty` (or :math:`\\|f(\\phi x, \\dots) - D\\phi\\, f(x,
        \\dots)\\|_\\infty`) and stores it with ``n`` in :attr:`sample_check`."""
        rng = np.random.default_rng(rng)

        def draw(B, k):
            lo, hi = _bounds(B)
            return lo + (hi - lo) * rng.random((k, lo.size))

        x = draw(X, n)
        u = draw(U, n)
        w = None if W is None else draw(W, n)
        a = draw(alphas if alphas is not None else self.sample_box(), n)
        gx = self.act_state(a, x)
        gu = self.act_input(a, u)
        gw = None if w is None else self.act_disturbance(a, w)
        lhs = np.asarray(F(gx, gu, gw), float)
        fx = np.asarray(F(x, u, w), float)
        if continuous:
            rhs = np.einsum("kij,kj->ki", self.state_jacobian(a, x), fx)
        else:
            rhs = self.act_state(a, fx)
        err = float(np.max(np.abs(lhs - rhs))) if n else 0.0
        self.sample_check = (err, int(n))
        return err

    def sample_box(self):
        """Default parameter box for :meth:`check_on_samples`."""
        return (-np.ones(self.n_alpha), np.ones(self.n_alpha))

    def statement(self) -> str:
        """The symmetry in words, for assumptions and notes."""
        return f"{self.name} is a symmetry of the system"

    def assumption(self) -> Assumption:
        """The assumption a result transported with this symmetry rests on: certified only
        after an exact check (:attr:`verified`); a passed sample test is recorded in the
        parameters but does not certify it (Anas, CR-10, Q1)."""
        params = {"symmetry": self.to_dict()}
        if self.verified and getattr(self, "checked", None) is not None:
            params["checked_system"] = self.checked
        if self.sample_check is not None:
            params["sample_check_error"], params["sample_check_n"] = self.sample_check
        return Assumption(
            name="symmetry",
            statement=self.statement()
            + ": F(phi_a(x), chi_a(u), psi_a(w)) = phi_a(F(x, u, w)) for every parameter a",
            origin="given",
            parameters=params,
            certified=bool(self.verified),
            source=SYMMETRY_SOURCE,
            results=("R-0071",),
        )

    def to_dict(self) -> dict:
        """A plain description (kind, name, dimensions)."""
        return {"kind": self.kind, "name": self.name, "n_x": self.n_x, "n_alpha": self.n_alpha}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, n_x={self.n_x})"


def _bounds(B):
    if hasattr(B, "lo") and hasattr(B, "hi"):
        return np.asarray(B.lo, float), np.asarray(B.hi, float)
    lo, hi = B
    return np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))


class TranslationSymmetry(Symmetry):
    """Shifts along some state axes: :math:`\\phi_a(x) = x + E a` (``E`` selects
    ``axes``), inputs and disturbances unchanged. A system whose dynamics do not depend on
    the coordinates ``axes`` has this symmetry (the maze car in position, x1 and x2).

    ``step``: the cell width along each axis of ``axes`` (aligned case): a cell is moved by
    a whole number of steps onto the representative cell whose lower corner along
    ``axes`` is ``anchor`` (default 0), so nothing is enlarged. ``step=None``
    (enlarged case): the representative has zero width along ``axes`` (at ``anchor``) and
    the parameter box is the cell's own range; for a translation the union of shifts of a
    box is again a box, so this enlarges the oracle's box by the cell width and nothing
    more [elementary].
    """

    kind = "translation"

    def __init__(self, n_x: int, axes, *, step=None, anchor=None, name: str = "shift"):
        self.axes = np.atleast_1d(np.asarray(axes, dtype=int))
        super().__init__(n_x, self.axes.size, name)
        self.step = (
            None
            if step is None
            else np.broadcast_to(np.asarray(step, float), self.axes.shape).copy()
        )
        if self.step is not None and np.any(self.step <= 0):
            raise ValueError("step must be positive")
        self.anchor = (
            np.zeros(self.axes.size)
            if anchor is None
            else np.broadcast_to(np.asarray(anchor, float), self.axes.shape).copy()
        )

    @property
    def aligned(self) -> bool:
        """True when the map of a single parameter sends the representative onto the cell."""
        return self.step is not None

    def act_state(self, alpha, x):
        """:math:`\\phi_\\alpha(x)` for rows of parameters and states."""
        x = _rows(x, self.n_x).copy()
        a = _rows(alpha, self.n_alpha)
        x[:, self.axes] += a
        return x

    def state_jacobian(self, alpha, x):
        """:math:`D\\phi_\\alpha(x)`, (k, n_x, n_x)."""
        k = _rows(x, self.n_x).shape[0]
        return np.broadcast_to(np.eye(self.n_x), (k, self.n_x, self.n_x)).copy()

    def image_box(self, alpha_lo, alpha_hi, lo, hi):
        """Box containing the images of the boxes under every parameter (R-0071, item 6)."""
        lo = _rows(lo, self.n_x).copy()
        hi = _rows(hi, self.n_x).copy()
        lo[..., self.axes] += _rows(alpha_lo, self.n_alpha)
        hi[..., self.axes] += _rows(alpha_hi, self.n_alpha)
        return lo, hi

    def representative(self, lo, hi):
        """Representative boxes and covering parameter boxes for the cells (see the class text)."""
        lo = _rows(lo, self.n_x)
        hi = _rows(hi, self.n_x)
        rlo, rhi = lo.copy(), hi.copy()
        if self.step is not None:
            k = np.floor((lo[:, self.axes] - self.anchor) / self.step + 1e-6)
            a = k * self.step
            rlo[:, self.axes] -= a
            rhi[:, self.axes] -= a
            return rlo, rhi, a, a.copy()
        a_lo = lo[:, self.axes] - self.anchor
        a_hi = hi[:, self.axes] - self.anchor
        rlo[:, self.axes] = self.anchor
        rhi[:, self.axes] = self.anchor
        return rlo, rhi, a_lo, a_hi

    def sample_box(self):
        """Default parameter box for :meth:`check_on_samples`."""
        return (-10.0 * np.ones(self.n_alpha), 10.0 * np.ones(self.n_alpha))

    def statement(self):
        """The symmetry in words."""
        return (
            f"shifting the state coordinates {tuple(int(i) for i in self.axes)} is a symmetry "
            f"({self.name})"
        )

    def to_dict(self):
        """A plain description of the symmetry."""
        d = super().to_dict()
        d.update(
            axes=self.axes.tolist(),
            step=None if self.step is None else self.step.tolist(),
            anchor=self.anchor.tolist(),
        )
        return d


class PlanarRigidSymmetry(Symmetry):
    """Rigid motions of the plane for a vehicle with position :math:`(p_1, p_2)` and
    heading :math:`\\theta`: with parameters :math:`\\alpha = (a_1, a_2, \\varphi)`,

    .. math:: \\phi_\\alpha(x) = (R_\\varphi (p_1, p_2) + (a_1, a_2),\\;
              \\theta + \\varphi,\\; \\text{other coordinates})

    (:math:`R_\\varphi` the rotation by :math:`\\varphi`); inputs are given in the body
    frame and stay unchanged. With ``rotate_disturbance`` the disturbance components
    ``disturbance_axes`` are a vector in the plane and are rotated too (a current or wind
    given in the plane's coordinates, [sibai2024symmetry], Sec. 5); then a disturbance box
    is not rotation-invariant, and the oracle for the representative cells must hold for
    :meth:`disturbance_cover` of it.

    Representatives: the position is moved to ``anchor`` (zero width, the parameter box
    is the cell's position range, which is exact for the translation part [elementary]),
    and the heading is turned by a whole number of ``heading_step`` onto the heading cell
    starting at ``heading_anchor`` (aligned along the heading) or, with
    ``heading_step=None``, to zero width at ``heading_anchor`` with the cell's heading
    range as the parameter range. A turned position box is not a grid cell, so the
    transported boxes are enlarged in position in every case: the abstraction is sound but
    can be coarser than direct computation (:attr:`aligned` is False).
    """

    kind = "planar_rigid"

    def __init__(
        self,
        n_x: int,
        position_axes=(0, 1),
        heading_axis: int = 2,
        *,
        heading_step: float | None = None,
        heading_anchor: float = 0.0,
        anchor=(0.0, 0.0),
        rotate_disturbance: bool = False,
        disturbance_axes=(0, 1),
        name: str = "rigid",
    ):
        super().__init__(n_x, 3, name)
        self.pos = np.asarray(position_axes, dtype=int)
        self.head = int(heading_axis)
        if self.pos.shape != (2,) or self.head in self.pos:
            raise ValueError("need two position axes and a different heading axis")
        self.heading_step = None if heading_step is None else float(heading_step)
        self.heading_anchor = float(heading_anchor)
        self.anchor = np.asarray(anchor, float)
        self.acts_on_disturbance = bool(rotate_disturbance)
        self.w_axes = np.asarray(disturbance_axes, dtype=int)

    @staticmethod
    def _rotate(phi, p):
        c, s = np.cos(phi), np.sin(phi)
        return np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], axis=1)

    def act_state(self, alpha, x):
        """:math:`\\phi_\\alpha(x)` for rows of parameters and states."""
        x = _rows(x, self.n_x).copy()
        a = _rows(alpha, 3)
        x[:, self.pos] = self._rotate(a[:, 2], x[:, self.pos]) + a[:, :2]
        x[:, self.head] += a[:, 2]
        return x

    def act_disturbance(self, alpha, w):
        """:math:`\\psi_\\alpha(w)` (``w`` None stays None)."""
        if not self.acts_on_disturbance or w is None:
            return w
        w = np.atleast_2d(np.asarray(w, float)).copy()
        a = _rows(alpha, 3)
        w[:, self.w_axes] = self._rotate(a[:, 2], w[:, self.w_axes])
        return w

    def state_jacobian(self, alpha, x):
        """:math:`D\\phi_\\alpha(x)`, (k, n_x, n_x)."""
        k = _rows(x, self.n_x).shape[0]
        a = _rows(alpha, 3)
        J = np.broadcast_to(np.eye(self.n_x), (k, self.n_x, self.n_x)).copy()
        c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
        i, j = self.pos
        J[:, i, i], J[:, i, j], J[:, j, i], J[:, j, j] = c, -s, s, c
        return J

    def _rotated_hull(self, phi_lo, phi_hi, plo, phi_):
        """Box containing :math:`R_\\varphi p` for :math:`\\varphi` in the interval and
        :math:`p` in the box (natural interval extension; exact hull of the turned box for
        a single angle, since each output coordinate is linear in p1 and p2 separately
        [elementary])."""
        from ...numerics.interval import Interval

        ph = Interval(phi_lo, phi_hi)
        C, S = np.cos(ph), np.sin(ph)
        p1 = Interval(plo[:, 0], phi_[:, 0])
        p2 = Interval(plo[:, 1], phi_[:, 1])
        q1 = C * p1 - S * p2
        q2 = S * p1 + C * p2
        # a turn keeps the length, so each coordinate is within the largest corner length
        # (sound, and tighter than the interval extension over wide angle ranges)
        # [elementary]
        rho = np.sqrt(
            np.maximum(plo[:, 0] ** 2, phi_[:, 0] ** 2)
            + np.maximum(plo[:, 1] ** 2, phi_[:, 1] ** 2)
        )
        return (
            np.stack([np.maximum(q1.lo, -rho), np.maximum(q2.lo, -rho)], axis=1),
            np.stack([np.minimum(q1.hi, rho), np.minimum(q2.hi, rho)], axis=1),
        )

    def image_box(self, alpha_lo, alpha_hi, lo, hi):
        """Box containing the images of the boxes under every parameter (R-0071, item 6)."""
        lo = _rows(lo, self.n_x)
        hi = _rows(hi, self.n_x)
        a_lo = _rows(alpha_lo, 3)
        a_hi = _rows(alpha_hi, 3)
        olo, ohi = lo.copy(), hi.copy()
        rlo, rhi = self._rotated_hull(a_lo[:, 2], a_hi[:, 2], lo[:, self.pos], hi[:, self.pos])
        olo[:, self.pos] = rlo + a_lo[:, :2]
        ohi[:, self.pos] = rhi + a_hi[:, :2]
        olo[:, self.head] = lo[:, self.head] + a_lo[:, 2]
        ohi[:, self.head] = hi[:, self.head] + a_hi[:, 2]
        return olo, ohi

    def representative(self, lo, hi):
        """Representative boxes and covering parameter boxes for the cells (see the class text)."""
        lo = _rows(lo, self.n_x)
        hi = _rows(hi, self.n_x)
        k = lo.shape[0]
        rlo, rhi = lo.copy(), hi.copy()
        a_lo, a_hi = np.zeros((k, 3)), np.zeros((k, 3))
        if self.heading_step is not None:
            m = np.floor((lo[:, self.head] - self.heading_anchor) / self.heading_step + 1e-6)
            phi = m * self.heading_step
            a_lo[:, 2] = a_hi[:, 2] = phi
            rlo[:, self.head] -= phi
            rhi[:, self.head] -= phi
        else:
            a_lo[:, 2] = lo[:, self.head] - self.heading_anchor
            a_hi[:, 2] = hi[:, self.head] - self.heading_anchor
            rlo[:, self.head] = rhi[:, self.head] = self.heading_anchor
        # a cell P x Theta x V is the union over p in P of phi_(p - R anchor, phi)(R): the
        # representative's position is the anchor, turned by phi, then shifted [elementary]
        ra = self._rotate(a_lo[:, 2], np.broadcast_to(self.anchor, (k, 2)))
        if self.heading_step is None:
            # the anchor turned by any angle of the range: enclose by interval arithmetic
            qlo, qhi = self._rotated_hull(
                a_lo[:, 2],
                a_hi[:, 2],
                np.broadcast_to(self.anchor, (k, 2)),
                np.broadcast_to(self.anchor, (k, 2)),
            )
        else:
            qlo = qhi = ra
        a_lo[:, :2] = lo[:, self.pos] - qhi
        a_hi[:, :2] = hi[:, self.pos] - qlo
        rlo[:, self.pos] = self.anchor
        rhi[:, self.pos] = self.anchor
        return rlo, rhi, a_lo, a_hi

    def disturbance_cover(self, alpha_lo, alpha_hi, w_lo, w_hi):
        """Box containing every turn back of the disturbance box (R-0071, item 2)."""
        w_lo = np.asarray(w_lo, float).copy()
        w_hi = np.asarray(w_hi, float).copy()
        if not self.acts_on_disturbance:
            return w_lo, w_hi
        a_lo = np.atleast_1d(np.asarray(alpha_lo, float))
        a_hi = np.atleast_1d(np.asarray(alpha_hi, float))
        # psi_a^{-1} turns by -phi
        rlo, rhi = self._rotated_hull(
            np.atleast_1d(-a_hi[..., 2]).ravel(),
            np.atleast_1d(-a_lo[..., 2]).ravel(),
            np.atleast_2d(w_lo[self.w_axes]),
            np.atleast_2d(w_hi[self.w_axes]),
        )
        w_lo[self.w_axes] = rlo.min(axis=0)
        w_hi[self.w_axes] = rhi.max(axis=0)
        return w_lo, w_hi

    def sample_box(self):
        """Default parameter box for :meth:`check_on_samples`."""
        return (np.array([-10.0, -10.0, -np.pi]), np.array([10.0, 10.0, np.pi]))

    def statement(self):
        """The symmetry in words."""
        return (
            f"rigid motions of the plane of the coordinates {tuple(int(i) for i in self.pos)} "
            f"with heading coordinate {self.head} are a symmetry ({self.name})"
        )

    def to_dict(self):
        """A plain description of the symmetry."""
        d = super().to_dict()
        d.update(
            position_axes=self.pos.tolist(),
            heading_axis=self.head,
            heading_step=self.heading_step,
            heading_anchor=self.heading_anchor,
            anchor=self.anchor.tolist(),
            rotate_disturbance=self.acts_on_disturbance,
        )
        return d


class LinearSymmetry(Symmetry):
    """One linear map :math:`(\\phi, \\chi, \\psi) = (M, N, P)` (no parameters; when
    :math:`N` and :math:`P` are invertible too, the group it generates is a symmetry when
    this one is). Permutations of identical parts
    (exchanging two identical rooms of a building) are of this kind. For a linear system
    :math:`x^+ = A x + B u + G w` (or :math:`\\dot x = \\dots`) the condition is exactly
    :math:`M A = A M`, :math:`M B = B N`, :math:`M G = G P` [elementary], decided by
    :meth:`check_linear`, which then certifies the assumption.

    As a representative map it is used in neither aligned nor enlarged form by
    :class:`SymmetricOracle` (a single map sends one cell to one other cell, which is not a
    covering of the grid); it serves to declare and check the symmetry, and as an element
    for later quotient constructions."""

    kind = "linear"

    def __init__(self, M, N=None, P=None, *, name: str = "M"):
        M = np.atleast_2d(np.asarray(M, float))
        if M.shape[0] != M.shape[1] or np.linalg.matrix_rank(M) < M.shape[0]:
            raise ValueError("M must be square and invertible")
        super().__init__(M.shape[0], 0, name)
        self.M = M
        self.N = None if N is None else np.atleast_2d(np.asarray(N, float))
        self.P = None if P is None else np.atleast_2d(np.asarray(P, float))

    def act_state(self, alpha, x):
        """:math:`\\phi_\\alpha(x)` for rows of parameters and states."""
        return _rows(x, self.n_x) @ self.M.T

    def act_input(self, alpha, u):
        """:math:`\\chi_\\alpha(u)`."""
        u = np.asarray(u, float)
        return u if self.N is None else u @ self.N.T

    def act_disturbance(self, alpha, w):
        """:math:`\\psi_\\alpha(w)` (``w`` None stays None)."""
        if w is None or self.P is None:
            return w
        return np.asarray(w, float) @ self.P.T

    def state_jacobian(self, alpha, x):
        """:math:`D\\phi_\\alpha(x)`, (k, n_x, n_x)."""
        k = _rows(x, self.n_x).shape[0]
        return np.broadcast_to(self.M, (k, self.n_x, self.n_x)).copy()

    def image_box(self, alpha_lo, alpha_hi, lo, hi):
        """Box containing the images of the boxes under every parameter (R-0071, item 6)."""
        lo = _rows(lo, self.n_x)
        hi = _rows(hi, self.n_x)
        c, r = (lo + hi) / 2, (hi - lo) / 2
        cc, rr = c @ self.M.T, r @ np.abs(self.M).T
        return cc - rr, cc + rr

    def sample_box(self):
        """Default parameter box for :meth:`check_on_samples`."""
        return (np.zeros(0), np.zeros(0))

    def check_linear(self, A, B=None, G=None, *, atol: float = 1e-10) -> bool:
        """Check for a linear system :math:`x^+ = Ax + Bu + Gw` (or :math:`\\dot x =
        \\dots`): :math:`MA = AM`, :math:`MB = BN` and :math:`MG = GP` (``N``, ``P`` default
        to the identity) [elementary], each entry to within the absolute tolerance ``atol``
        (no relative tolerance; floating point, so "exact" up to ``atol``). A system with
        inputs (disturbances) must pass ``B`` (``G``): a declared ``N`` (``P``) without its
        matrix raises, since the condition could not be checked. Sets :attr:`verified`,
        records the checked matrices (:attr:`checked`, shown in :meth:`assumption`) and
        returns the result."""
        A = np.atleast_2d(np.asarray(A, float))
        if self.N is not None and B is None:
            raise ValueError("an input map N is declared: pass B to check MB = BN")
        if self.P is not None and G is None:
            raise ValueError("a disturbance map P is declared: pass G to check MG = GP")
        ok = np.allclose(self.M @ A, A @ self.M, rtol=0.0, atol=atol)
        checked = {"A": A.tolist()}
        for key, X, Y in (("B", B, self.N), ("G", G, self.P)):
            if X is None:
                continue
            X = np.atleast_2d(np.asarray(X, float))
            Y = np.eye(X.shape[1]) if Y is None else Y
            ok = ok and np.allclose(self.M @ X, X @ Y, rtol=0.0, atol=atol)
            checked[key] = X.tolist()
        self.verified = bool(ok)
        self.checked = checked if ok else None
        return self.verified

    def statement(self):
        """The symmetry in words."""
        return f"the linear map {self.name} (with its input and disturbance maps) is a symmetry"

    def to_dict(self):
        """A plain description of the symmetry."""
        d = super().to_dict()
        d.update(
            M=self.M.tolist(),
            N=None if self.N is None else self.N.tolist(),
            P=None if self.P is None else self.P.tolist(),
        )
        return d


class SymmetricOracle:
    """A successor oracle (:mod:`ddma.core.bound.oracles`) that asks ``base`` only about
    representative cells and transports the answers with ``symmetry`` (R-0071).

    For each queried cell :math:`C` and input :math:`u`, :meth:`Symmetry.representative`
    gives a representative :math:`R` and parameters :math:`A` with
    :math:`C \\subseteq \\bigcup_{\\alpha \\in A} \\phi_\\alpha(R)`; ``base`` gives a box
    :math:`B \\supseteq \\mathrm{Post}(R, u)` (computed once per distinct :math:`(R, u)`,
    then cached), and the answer is :meth:`Symmetry.image_box` of :math:`B` over
    :math:`A`, which contains :math:`\\mathrm{Post}(C, u)` if the symmetry holds, inputs are
    fixed by it, and ``base`` holds for a disturbance set containing
    :math:`\\psi_\\alpha^{-1}(W)` ([sibai2024symmetry], Thm. 2, Cor. 1; the disturbance
    condition and the covering step are [elementary]).

    - ``disturbance``: the system's disturbance box ``(w_lo, w_hi)``, and
      ``base_disturbance`` the box ``base`` was built for; needed when the symmetry acts on
      disturbances, and then every query checks that the cover lies in it (``ValueError``
      otherwise).
    - ``decimals``: representatives and inputs are matched after rounding to this many
      decimals (at least 6; aligned shifts differ from the anchor by rounding only).
      Merged representatives may differ by up to this rounding, which R-0071 does not
      cover, like the floating point (no outward rounding) of the oracles and enclosures.

    Counters: :attr:`n_queries` (rows asked), :attr:`n_computed` (rows ``base`` computed),
    and :attr:`n_cached` (distinct representatives held). It satisfies the
    :class:`ddma.core.bound.oracles.SuccessorOracle` protocol, so
    :func:`ddma.core.bound.oracles.build_oracle_abstraction` takes it unchanged.
    """

    def __init__(
        self,
        base,
        symmetry: Symmetry,
        *,
        disturbance=None,
        base_disturbance=None,
        decimals: int = 9,
    ):
        if isinstance(symmetry, LinearSymmetry):
            raise TypeError(
                "a single linear map does not cover a grid; use a family (translations, "
                "rigid motions) for SymmetricOracle"
            )
        self.base = base
        self.symmetry = symmetry
        self.decimals = int(decimals)
        if self.decimals < 6:
            raise ValueError(
                "decimals below 6 could merge representatives that are not the same set"
            )
        if symmetry.acts_on_disturbance and (disturbance is None or base_disturbance is None):
            raise ValueError(
                "this symmetry acts on disturbances: give disturbance=(w_lo, w_hi) and the "
                "box base_disturbance=(lo, hi) the base oracle holds for"
            )
        self.disturbance = None if disturbance is None else _bounds(disturbance)
        self.base_disturbance = None if base_disturbance is None else _bounds(base_disturbance)
        self._cache: dict = {}
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None
        self.n_queries = 0
        self.n_computed = 0
        self.name = f"{getattr(base, 'name', 'oracle')} transported by {symmetry.name}"
        self.sources = tuple(getattr(base, "sources", ())) + (SYMMETRY_SOURCE,)
        #: the base oracle's margin against rounding (0: none)
        self.margin = float(getattr(base, "margin", 0.0))

    @property
    def n_cached(self) -> int:
        """Number of distinct representatives computed so far."""
        return len(self._cache)

    @property
    def enlarged(self) -> bool:
        """True when transported boxes may be larger than the base oracle's direct answer
        (the abstraction can be coarser than direct computation)."""
        return not self.symmetry.aligned

    def _check_disturbance(self, a_lo, a_hi):
        if not self.symmetry.acts_on_disturbance:
            if self.disturbance is not None and self.base_disturbance is not None:
                (wlo, whi), (blo, bhi) = self.disturbance, self.base_disturbance
                if np.any(wlo < blo - 1e-12) or np.any(whi > bhi + 1e-12):
                    raise ValueError(
                        "the base oracle's disturbance box does not contain the system's"
                    )
            return
        wlo, whi = self.disturbance
        blo, bhi = self.base_disturbance
        clo, chi = self.symmetry.disturbance_cover(a_lo, a_hi, wlo, whi)
        if np.any(clo < blo - 1e-12) or np.any(chi > bhi + 1e-12):
            raise ValueError(
                "the base oracle's disturbance box does not contain the turned disturbance "
                f"box: need [{clo}, {chi}], have [{blo}, {bhi}]"
            )

    def _transport(self, a_lo, a_hi, blo, bhi):
        """The base boxes moved back. The margin against rounding is taken off before the move
        and put on again after it, so that it fits the numbers of the moved box. Where the base
        box has numbers more than 100 times larger, its own rounding error is no longer covered
        by that, so a relative 1 % of its margin is added."""
        if self.margin:
            blo, bhi = unwiden(blo, bhi, self.margin)
        lo, hi = self.symmetry.image_box(a_lo, a_hi, blo, bhi)
        if not self.margin:
            return lo, hi
        size = 0.01 * np.maximum(np.abs(blo), np.abs(bhi))
        if isinstance(self.symmetry, PlanarRigidSymmetry):  # a turn mixes the positions
            pos = self.symmetry.pos
            size[..., pos] = size[..., pos].max(axis=-1, keepdims=True)
        elif not isinstance(self.symmetry, TranslationSymmetry):
            size = size.max(axis=-1, keepdims=True) * np.ones_like(size)
        size = np.where(np.isfinite(size), size, 0.0)  # an infinite bound needs no margin
        lo = lo - self.margin * np.maximum(size - 1 - np.abs(lo), 0.0)
        hi = hi + self.margin * np.maximum(size - 1 - np.abs(hi), 0.0)
        return widen(lo, hi, self.margin)

    def box_image(self, lo, hi, u):
        """``(ylo, yhi)`` for cells ``[lo, hi]`` (k, n) and inputs ``u`` (k, m), as for
        any successor oracle; a union of boxes (L, k, n) from ``base`` is transported part
        by part."""
        n = self.symmetry.n_x
        lo = _rows(lo, n)
        hi = _rows(hi, n)
        u = np.atleast_2d(np.asarray(u, float))
        if u.shape[0] == 1 and lo.shape[0] > 1:
            u = np.broadcast_to(u, (lo.shape[0], u.shape[1]))
        k = lo.shape[0]
        self.n_queries += k
        rlo, rhi, a_lo, a_hi = self.symmetry.representative(lo, hi)
        if not self.symmetry.input_fixed(a_lo, a_hi, u):
            raise ValueError("the symmetry does not fix these inputs")
        self._check_disturbance(a_lo, a_hi)
        keys = np.round(np.concatenate([rlo, rhi, u], axis=1), self.decimals)
        uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        tkeys = [tuple(r) for r in uniq]
        slots = np.array([self._cache.get(t, -1) for t in tkeys], dtype=np.intp)
        todo = np.flatnonzero(slots < 0)
        if todo.size:
            idx = first[todo]
            ylo, yhi = self.base.box_image(rlo[idx], rhi[idx], u[idx])
            ylo, yhi = np.asarray(ylo, float), np.asarray(yhi, float)
            self.n_computed += int(todo.size)
            start = self._lo.shape[-2] if self._lo is not None else 0
            if self._lo is None:
                self._lo, self._hi = ylo.copy(), yhi.copy()
            else:
                if self._lo.shape[:-2] != ylo.shape[:-2]:
                    raise ValueError("the base oracle changed the number of boxes per answer")
                self._lo = np.concatenate([self._lo, ylo], axis=-2)
                self._hi = np.concatenate([self._hi, yhi], axis=-2)
            for j, i in enumerate(todo):
                self._cache[tkeys[i]] = start + j
                slots[i] = start + j
        rows = slots[inv]
        blo = self._lo[..., rows, :]
        bhi = self._hi[..., rows, :]
        if blo.ndim == 2:
            return self._transport(a_lo, a_hi, blo, bhi)
        parts = [self._transport(a_lo, a_hi, blo[i], bhi[i]) for i in range(blo.shape[0])]
        return np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])

    def assumption(self) -> Assumption:
        """The base oracle's assumption and the symmetry's, in one (certified only if both
        are)."""
        b = self.base.assumption()
        s = self.symmetry.assumption()
        params = dict(b.parameters)
        params["symmetry_assumption"] = dict(s.parameters)
        params["symmetry_source"] = str(s.source)
        params["transport"] = "enlarged" if self.enlarged else "aligned"
        return Assumption(
            name=f"{b.name}+symmetry",
            statement=f"{b.statement}; and {s.statement}",
            origin=b.origin,
            parameters=params,
            certified=bool(b.certified and s.certified),
            confidence=b.confidence,
            violation=b.violation,
            source=b.source,
            results=tuple(b.results) + tuple(s.results),
            frame=b.frame,
            order=b.order,
        )
