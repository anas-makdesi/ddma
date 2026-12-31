"""Nonlinear systems that settle at a point: the rule ``"slopes"`` of
:func:`~ddma.core.check_certificate` (theory register R-0328).

Boxes of successors cannot prove :math:`V(x^+) \\le \\kappa V(x)` at the point where a run ends:
both sides are 0 there, and every box around it leaves a little room for a violation. Slopes
can. Let :math:`f(0) = 0`. The mean value theorem along the line from 0 to :math:`x` gives
:math:`f(x) = A x` with a matrix :math:`A` whose entries are means of the partial derivatives on
that line, so they lie between the limits of the derivatives on a box that contains 0 and :math:`x`.
For :math:`V = x^\\top P x` the inequality holds if :math:`\\kappa P - A^\\top P A` has no negative
eigenvalue for all these matrices, and for that the corners of the box of matrices are enough.

*Example.* :math:`x^+ = 0.5 x + 0.125 x^3` on :math:`[-1, 1]`: the slope lies in
:math:`[0.5, 0.875]`, so :math:`(x^+)^2 \\le 0.875^2 x^2 = 0.765625\\, x^2`.

The region is cut into boxes. A box is proven by its box of successors or by the slopes between 0
and the box; the first works away from 0, the second near it.

Sources: `serry2025safe`, Prop. 12, proves a quadratic function near 0 from its linear part and a
bound of the second derivatives; bounds of the first derivatives on boxes are used here instead
[elementary: mean value theorem; :math:`A \\mapsto A^\\top P A` is convex; R-0328]. The exact
test of one matrix is that of R-0307."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..bound.dynamics import BoxDynamics, PointDynamics, SetDynamics, box_successors
from ..geometry._exact_matrices import Dyadic, combine, is_psd
from ..geometry.sets import Box
from ..guarantee.guarantees import Assumption, Citation, Guarantee, ModelContainment
from ..system.statespace import DiscreteTimeSystem
from ..system.stochastic_ct import Quadratic
from .certificates import (
    AffineFeedback,
    CertificateNotProven,
    CertificateProblem,
    RuleResult,
    _box_margins,
    _by_condition,
    _finite_box,
    _halve,
    register_certificate_rule,
)

__all__ = ["SystemWithSlopes"]

RESULT = "R-0328"
#: at most this many entries of the slopes may vary: 2 ** 10 corners per box
_VARYING = 10
#: so many matrices are looked at in one go, to need little memory
_AT_ONCE = 100_000


@dataclass(frozen=True, eq=False)
class SystemWithSlopes(DiscreteTimeSystem):
    """:math:`x^+ = f(x, u)` with a known function and known limits of its slopes, for example a
    pendulum. For polynomials use :class:`~ddma.core.PolynomialSystem`, which finds the limits.

    ``dynamics``: ``f(x, u, w)`` on rows, as in :class:`~ddma.core.DiscreteTimeSystem` (``w`` has no
    columns, a disturbance is not supported). ``slopes``: a function ``(lo, hi) -> (J_lo, J_hi)``
    from rows of boxes of :math:`(x, u)` to arrays of shape ``(rows, states, states + inputs)``
    with limits of the partial derivatives on each box. They are taken as given; the guarantee
    names them. Without inputs leave ``input_space`` out."""

    slopes: Callable | None = None

    def capabilities(self) -> tuple:
        """Point dynamics and boxes of successors."""
        return (PointDynamics, BoxDynamics, SetDynamics)

    def __post_init__(self):
        if self.input_space is None:
            object.__setattr__(self, "input_space", Box(np.zeros(0), np.zeros(0)))
        super().__post_init__()
        if self.slopes is None:
            raise ValueError("give the limits of the slopes")
        if self.n_w:
            raise ValueError("a system with a disturbance is not supported here")

    @property
    def guarantee(self) -> Guarantee:
        """What every statement about this system rests on."""
        return Guarantee(
            ModelContainment(),
            assumptions=(
                Assumption(
                    "jacobian_bounds",
                    "on every box the partial derivatives lie within the given limits",
                ),
            ),
            sources=(Citation("serry2025safe", "Prop. 12"),),
            results=(RESULT,),
        )

    def slope_box(self, lo, hi) -> tuple:
        """Limits of the partial derivatives on rows of boxes of :math:`(x, u)`."""
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (lo, hi))
        shape = (len(lo), self.n_x, self.n_x + self.n_u)
        a, b = (np.broadcast_to(np.asarray(s, float), shape) for s in self.slopes(lo, hi))
        if not np.all(a <= b):  # also refuses nan
            raise ValueError("the slopes need lower limits that are not above the upper ones")
        return a, b

    def rests_at_zero(self) -> bool:
        """Whether 0 with the input 0 is mapped to exactly 0."""
        return not np.any(self.step(np.zeros(self.n_x), np.zeros(self.n_u)))

    def successors(self, x_set, u_set) -> Box:
        """A box around all successors of a set of states under a set of inputs."""
        return box_successors(self, x_set, u_set)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)``: a box around all successors, from the step at the centre of the box
        and the slopes [elementary: mean value theorem]. A little room is left for rounding; the
        error of ``f`` itself is taken to be of the size of the last digits."""
        x_lo, x_hi = (np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi))
        k = len(x_lo)
        u_lo, u_hi = (
            np.broadcast_to(np.asarray(a, float).reshape(-1, self.n_u) if self.n_u
                            else np.zeros((1, 0)), (k, self.n_u))
            for a in (u_lo, u_hi)
        )  # fmt: skip
        lo, hi = np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi])
        mid = 0.5 * (lo + hi)
        rad = np.nextafter(np.maximum(hi - mid, mid - lo), np.inf)
        a, b = self.slope_box(lo, hi)
        most = np.maximum(np.abs(a), np.abs(b))
        at = self.step(mid[:, : self.n_x], mid[:, self.n_x :])
        far = np.einsum("kij,kj->ki", most, rad)
        size = np.abs(at) + np.einsum("kij,kj->ki", most, np.abs(mid) + rad)
        far = far + 1e-15 * (mid.shape[1] + 4) * size
        return at - far, at + far


def _applies(p: CertificateProblem) -> bool:
    if p.is_pair or not isinstance(p.V, Quadratic):
        return False
    s, d, F = p.system, p.decrease, p.controller
    if not callable(getattr(s, "slope_box", None)) or s.n_w:
        return False
    if d.c != 0 or callable(d.gain) or d.gain != 0 or not d.kappa > 0 or p.n_free:
        return False
    if F is not None and not (isinstance(F, AffineFeedback) and not np.any(F.k0)):
        return False
    return p.V.is_semidefinite and s.rests_at_zero()


def _start_box(p: CertificateProblem) -> tuple:
    """A box around the states of the region: the state set, cut by the box around the ellipsoid."""
    lo, hi = (np.array(a, float) for a in (p.domain_box.lo, p.domain_box.hi))
    level = p.decrease.level
    if math.isfinite(level):
        if level <= 0:
            raise CertificateNotProven("the level must be positive")
        # |x_i| <= r if r^2 P - level e_i e_i^T has no negative eigenvalue (Schur complement)
        P, n = Dyadic.of(p.V.M), p.n
        try:
            guess = np.sqrt(np.maximum(level * np.diag(np.linalg.inv(p.V.M)), 0.0))
        except np.linalg.LinAlgError:
            guess = np.full(n, np.inf)
        for i, r in enumerate(guess * (1 + 1e-12)):
            if not math.isfinite(r):
                continue
            unit = Dyadic.of(np.diag(np.eye(n)[i]))
            if is_psd(combine([(Fraction(float(r)) ** 2, P), (-Fraction(level), unit)])[0]):
                lo[i], hi[i] = max(lo[i], -r), min(hi[i], r)
    if np.any(lo > hi):
        raise CertificateNotProven("no state of the domain has V below the level")
    return _finite_box(Box(lo, hi), "region")


class _Slopes:
    """The test with the matrices between 0 and a box."""

    def __init__(self, p: CertificateProblem):
        self.p, self.s, self.P = p, p.system, Dyadic.of(p.V.M)
        F = p.controller
        self.K = np.zeros((self.s.n_u, p.n)) if F is None else F.K
        self.kappa = Fraction(p.decrease.kappa)
        self.many = False

    def _holds(self, J) -> bool:
        """The inequality for one matrix ``J`` (columns: states and inputs), in exact arithmetic."""
        n = self.p.n
        A = Dyadic.of(J[:, :n])
        if self.s.n_u:
            A = A + Dyadic.of(J[:, n:]) @ Dyadic.of(self.K)
        return is_psd(combine([(self.kappa, self.P), (Fraction(-1), A.T @ self.P @ A)])[0])

    def prove(self, lo, hi) -> np.ndarray:
        """Per box whether the inequality holds on it."""
        lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)
        z_lo, z_hi = lo, hi
        if self.s.n_u:
            none = np.zeros((len(lo), 0))
            u_lo, u_hi = (
                (np.zeros((len(lo), self.s.n_u)),) * 2
                if self.p.controller is None
                else self.p.controller.bounds(lo, hi, none, none)
            )
            size = 1e-15 * (self.p.n + 4) * np.maximum(-lo, hi) @ np.abs(self.K).T
            z_lo = np.hstack([lo, np.minimum(u_lo - size, 0.0)])
            z_hi = np.hstack([hi, np.maximum(u_hi + size, 0.0)])
        a, b = self.s.slope_box(z_lo, z_hi)
        out = np.zeros(len(lo), bool)
        usual = np.all(np.isfinite(a) & np.isfinite(b), axis=(1, 2))
        vary = (a < b).reshape(len(lo), -1)
        limit = -1e-9 * float(np.max(np.abs(self.p.V.M), initial=0.0))
        for mask in np.unique(vary[usual], axis=0):
            at = np.flatnonzero(mask)
            if len(at) > _VARYING:
                self.many = True
                continue
            rows = np.flatnonzero(usual & np.all(vary == mask, axis=1))
            up = np.zeros((2 ** len(at), mask.size), bool)
            up[:, at] = list(itertools.product((False, True), repeat=len(at)))
            up = up.reshape(-1, *a.shape[1:])
            n, some = self.p.n, max(1, _AT_ONCE // len(up))
            for start in range(0, len(rows), some):
                part = rows[start : start + some]
                J = np.where(up, b[part][:, None], a[part][:, None])  # box, corner, row, column
                A = J[..., :n] + J[..., n:] @ self.K
                M = float(self.kappa) * self.p.V.M - np.swapaxes(A, -1, -2) @ self.p.V.M @ A
                # rounded numbers only sort out the hopeless boxes
                hope = np.min(np.linalg.eigvalsh(M), axis=(1, 2)) >= limit
                for i in np.flatnonzero(hope):
                    out[part[i]] = all(self._holds(j) for j in J[i])
        return out


def _slope_rule(p: CertificateProblem, max_boxes: int = 50_000) -> RuleResult:
    """Cuts the region until every box is proven, or ``max_boxes`` boxes were looked at."""
    lo, hi = (a[None] for a in _start_box(p))
    width = hi[0] - lo[0]
    slopes, best, names, seen, near = _Slopes(p), None, [], 0, 0
    while len(lo):
        seen += len(lo)
        names, M, size = _box_margins(p, lo, hi)
        open_ = np.flatnonzero(M[:, 0] < 0)  # no allowance for the inequality itself
        if len(open_):
            held = open_[slopes.prove(lo[open_], hi[open_])]
            M[held, 0] = 0.0
            near += len(held)
        done = (M[:, 0] >= 0) & np.all(M[:, 1:] >= -p.tol * size[1:], axis=1)
        if seen >= max_boxes or np.all(hi - lo <= 1e-9 * width):
            done[:] = True  # out of budget: what is left counts as it stands
        if done.any():
            least = M[done].min(axis=0)
            best = least if best is None else np.minimum(best, least)
        lo, hi = lo[~done], hi[~done]
        if len(lo):
            lo, hi = _halve(lo, hi, width)
    if np.all(np.isinf(best) & (best > 0)):
        raise CertificateNotProven("no state of the domain has V below the level")
    slacks, failed = _by_condition(names, best, size, p.tol)
    if not slacks["decrease"] >= 0 and "decrease" not in failed:
        failed = ["decrease", *failed]
    if failed and slopes.many:
        raise CertificateNotProven(
            f"not proven: more than {_VARYING} entries of the slopes vary, so the corners were "
            "not all tried",
            slacks,
        )
    note = (
        f"{seen} boxes, {near} of them by the slopes between 0 and the box (exact arithmetic at "
        "the corners), the others by their boxes of successors"
    )
    return RuleResult(slacks, False, note, failed)


register_certificate_rule("slopes", _applies, _slope_rule, before="boxes")
