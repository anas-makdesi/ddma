"""Certificates that are a union of boxes, and the rule that checks them box by box (R-0309).

A set that is a union of boxes, :math:`K = \\bigcup_j [\\ell_j, h_j]`, is the level set
:math:`\\{V \\le 0\\}` of the function

.. math:: V(x) = \\min_j \\max_i \\max\\{\\ell_{ji} - x_i,\\; x_i - h_{ji}\\} / s_i ,

a :class:`BoxUnion`. Sides may be infinite: with every :math:`\\ell_j = -\\infty` it is the lower
closure of the corners :math:`h_j`, the form that invariant sets of monotone systems have.

The rule ``"pieces"`` of :func:`~ddma.core.check_certificate` looks at each box once: if for box
:math:`j` some input takes all of it into *one* box of the union, for every disturbance, then no
run has to leave :math:`K`. For a system that is monotone in the order of the lower sets the box
of successors is known from one step at the corner, so the rule is the *corner test* of
`saoud2023characterization`, Prop. 6, and it is exact: a corner that fails refutes :math:`K`. For
any other system with ``successor_box`` it is sufficient only.

Boxes are not cut, so the work grows with the number of boxes and not with the dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..bound.dynamics import BoxDynamics
from ..capability import has
from ..geometry.sets import Box, FiniteSet
from .certificates import (
    CertificateNotProven,
    CertificateProblem,
    RuleResult,
    SomeInput,
    register_certificate_rule,
)

__all__ = ["BoxUnion", "PieceInputs"]

_BLOCK = 4_000_000  # numbers in one block of a comparison of all pairs


def _frozen(a, shape=None) -> np.ndarray:
    a = np.array(a, float)
    if shape is not None:
        a = np.array(np.broadcast_to(a, shape))
    a.setflags(write=False)
    return a


def _boxes(lo, hi) -> tuple:
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    lo, hi = np.broadcast_arrays(lo, hi)
    if lo.ndim != 2 or not lo.size:
        raise ValueError("give at least one box, one row per box")
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("every box needs lo <= hi")
    if np.any(np.isposinf(lo)) or np.any(np.isneginf(hi)):
        raise ValueError("a box may be unbounded, but must contain a point")
    return _frozen(lo), _frozen(hi)


def _violation(lo, hi, a, b, scale) -> np.ndarray:
    """(rows of a, boxes): by how much the box [a, b] sticks out of each box [lo, hi], in units of
    ``scale``; negative inside. An infinite side is never crossed."""
    out = np.empty((len(a), len(lo)))
    step = max(1, _BLOCK // max(1, lo.size))
    with np.errstate(invalid="ignore"):
        for s in range(0, len(a), step):
            x, y = a[s : s + step, None, :], b[s : s + step, None, :]
            under = np.where(np.isneginf(lo), -np.inf, (lo - x) / scale)
            over = np.where(np.isposinf(hi), -np.inf, (y - hi) / scale)
            out[s : s + step] = np.maximum(under, over).max(axis=2)
    return out


def _covered(a_lo, a_hi, lo, hi, most: int = 100_000) -> bool:
    """Whether the box ``[a_lo, a_hi]`` lies in the union of the closed boxes ``[lo, hi]`` (rows):
    each of them is taken away, which leaves at most two parts per coordinate, and nothing may be
    left [elementary]. Only comparisons, so nothing is rounded. After ``most`` parts the answer is
    "not shown", False."""
    if np.any(np.all((lo <= a_lo) & (a_hi <= hi), axis=1)):
        return True  # one of them is enough
    left = [(np.array(a_lo, float), np.array(a_hi, float), 0)]
    for _ in range(most):
        if not left:
            return True
        x, y, j = left.pop()
        # the next box that meets this part in more than a face; a flat side counts when touched
        more = np.where(x < y, (lo[j:] < y) & (x < hi[j:]), (lo[j:] <= y) & (x <= hi[j:]))
        meets = np.flatnonzero(np.all(more, axis=1))
        if not len(meets):
            return False
        j += int(meets[0])
        a, b = lo[j], hi[j]
        for i in np.flatnonzero((x < a) | (b < y)):
            if x[i] < a[i]:  # the part below, with its upper face, which is harmless
                cut = y.copy()
                cut[i] = a[i]
                left.append((x.copy(), cut, j + 1))
                x[i] = a[i]
            if b[i] < y[i]:
                cut = x.copy()
                cut[i] = b[i]
                left.append((cut, y.copy(), j + 1))
                y[i] = b[i]
    return False


@dataclass(frozen=True, eq=False)
class BoxUnion:
    """:math:`V(x) = \\min_j \\max_i \\max\\{\\ell_{ji} - x_i, x_i - h_{ji}\\} / s_i`: at most 0
    exactly on the union of the boxes :math:`[\\ell_j, h_j]` (rows of ``lo`` and ``hi``; infinite
    sides allowed), and at most :math:`v` on the boxes made larger by :math:`v\\,s` on each
    side."""

    lo: Any
    hi: Any
    scale: Any = 1.0

    def __post_init__(self):
        lo, hi = _boxes(self.lo, self.hi)
        scale = _frozen(self.scale, (lo.shape[1],))
        if not (np.all(scale > 0) and np.all(np.isfinite(scale))):
            raise ValueError("scale must be positive and finite")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def lower_set(cls, corners, signs=None, scale=1.0) -> BoxUnion:
        """The states at or below one of the ``corners`` (rows), in the order :math:`x \\preceq y
        \\iff \\sigma_i x_i \\le \\sigma_i y_i` with ``signs`` :math:`\\sigma` (+1 or -1, default
        all +1): :math:`\\bigcup_j {\\downarrow} a_j` in the notation of
        `saoud2023characterization`."""
        a = np.atleast_2d(np.asarray(corners, float))
        s = np.ones(a.shape[1]) if signs is None else np.asarray(signs, float).reshape(-1)
        if s.shape != (a.shape[1],) or not np.all(np.isin(s, (-1.0, 1.0))):
            raise ValueError("signs must hold one +1 or -1 per coordinate")
        if not np.all(np.isfinite(a)):
            raise ValueError("corners must be finite")
        return cls(np.where(s > 0, -np.inf, a), np.where(s > 0, a, np.inf), scale)

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self.lo.shape[1]

    @property
    def n_pieces(self) -> int:
        """Number of boxes."""
        return self.lo.shape[0]

    def __call__(self, z) -> np.ndarray:
        """:math:`V` on rows (a number for one point)."""
        z = np.asarray(z, float)
        Z = np.atleast_2d(z)
        out = _violation(self.lo, self.hi, Z, Z, self.scale).min(axis=1)
        return float(out[0]) if z.ndim == 1 else out

    def bounds(self, lo, hi) -> tuple:
        """Per row ``(low, high)`` with ``low`` :math:`\\le V \\le` ``high`` on the box
        :math:`[lo, hi]`, which may be unbounded. ``low`` is the least value; ``high`` can be too
        large, because the box may lie in the union without lying in one of its boxes
        [elementary]."""
        a, b = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        high = _violation(self.lo, self.hi, a, b, self.scale).min(axis=1)
        # the nearest point of [a, b] to each piece, coordinate by coordinate
        low = np.empty(len(a))
        step = max(1, _BLOCK // max(1, self.lo.size))
        for s in range(0, len(a), step):
            x, y = a[s : s + step, None, :], b[s : s + step, None, :]
            with np.errstate(invalid="ignore"):
                mid = np.clip(0.5 * (self.lo + self.hi), x, y)  # where both sides are finite
                p = np.where(np.isfinite(self.lo), np.where(np.isfinite(self.hi), mid, y), x)
                under = np.where(np.isneginf(self.lo), -np.inf, (self.lo - p) / self.scale)
                over = np.where(np.isposinf(self.hi), -np.inf, (p - self.hi) / self.scale)
            low[s : s + step] = np.maximum(under, over).max(axis=2).min(axis=1)
        return low, high

    #: :meth:`bounds` takes boxes with infinite sides
    unbounded_boxes = True

    def pieces(self, level: float = 0.0) -> tuple:
        """``(lo, hi)``: the boxes whose union is :math:`\\{V \\le` ``level`` :math:`\\}`; for a
        negative level a box can vanish and is left out."""
        lo, hi = self.lo - level * self.scale, self.hi + level * self.scale
        keep = np.all(lo <= hi, axis=1)
        return lo[keep], hi[keep]

    def largest_on(self, rows, level: float, domain: Box) -> np.ndarray:
        """Per row ``h`` the largest :math:`h^\\top x` over the states of the box ``domain`` with
        :math:`V \\le` ``level`` (``-inf`` when there are none) [elementary: box by box]."""
        lo, hi = self.pieces(level)
        lo, hi = np.maximum(lo, domain.lo), np.minimum(hi, domain.hi)
        keep = np.all(lo <= hi, axis=1)
        rows = np.atleast_2d(np.asarray(rows, float))
        if not keep.any():
            return np.full(len(rows), -np.inf)
        lo, hi = lo[keep], hi[keep]
        out = np.empty(len(rows))
        for r, h in enumerate(rows):
            j = np.flatnonzero(h)  # 0 times an infinite side is 0
            out[r] = np.max(np.where(h[j] > 0, hi[:, j], lo[:, j]) @ h[j]) if len(j) else 0.0
        return out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "box_union",
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "scale": self.scale.tolist(),
        }


@dataclass(frozen=True, eq=False)
class PieceInputs:
    """A controller given box by box: in the state box :math:`[\\ell_j, h_j]` every input of
    :math:`[u^\\ell_j, u^h_j]` may be used. Give it as the controller of a :class:`BoxUnion`; the
    check proves it for *every* one of these inputs. Its boxes need not be those of :math:`V`, but
    together they must cover it, and each of them is checked in full, so boxes
    that reach far out of the set can fail."""

    lo: Any
    hi: Any
    u_lo: Any
    u_hi: Any

    def __post_init__(self):
        lo, hi = _boxes(self.lo, self.hi)
        u_lo, u_hi = (np.atleast_2d(np.asarray(u, float)) for u in (self.u_lo, self.u_hi))
        if u_lo.shape != u_hi.shape or len(u_lo) != len(lo):
            raise ValueError("give one box of inputs per state box")
        if not (np.all(np.isfinite(u_lo)) and np.all(np.isfinite(u_hi)) and np.all(u_lo <= u_hi)):
            raise ValueError("the boxes of inputs must be finite, with u_lo <= u_hi")
        for name, a in (("lo", lo), ("hi", hi), ("u_lo", _frozen(u_lo)), ("u_hi", _frozen(u_hi))):
            object.__setattr__(self, name, a)

    def pieces_at(self, x) -> np.ndarray:
        """The numbers of the state boxes that contain ``x``."""
        x = np.asarray(x, float).reshape(-1)
        return np.flatnonzero(np.all((self.lo <= x) & (x <= self.hi), axis=1))

    def answer(self, z, v=None) -> np.ndarray:
        """For one state or rows: the middle of the input box of the first state box that contains
        it. Outside all of them, where nothing is proven, that of the nearest box."""
        z = np.asarray(z, float)
        Z = np.atleast_2d(z)
        gap = _violation(self.lo, self.hi, Z, Z, 1.0)
        j = np.argmin(np.maximum(gap, 0.0), axis=1)
        u = 0.5 * (self.u_lo[j] + self.u_hi[j])
        return u[0] if z.ndim == 1 else u

    def nearest(self, x, u) -> np.ndarray | None:
        """The allowed input at ``x`` nearest to the request ``u`` in the Euclidean norm; None when
        no state box contains ``x``."""
        j = self.pieces_at(x)
        if not len(j):
            return None
        u = np.asarray(u, float).reshape(-1)
        cand = np.clip(u, self.u_lo[j], self.u_hi[j])
        return cand[np.argmin(np.sum((cand - u) ** 2, axis=1))]

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "piece_inputs",
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "u_lo": self.u_lo.tolist(),
            "u_hi": self.u_hi.tolist(),
        }


# ------------------------------------------------------------------------------------- the rule


def _model(system):
    """Where a system keeps what is known about its order."""
    model = getattr(system, "model", None)
    return system if model is None else model


def _least_input(system) -> np.ndarray | None:
    """The least input of a box in the order in which the system increases, or None."""
    signs, U = getattr(_model(system), "input_signs", None), system.input_space
    if signs is None or not isinstance(U, Box):
        return None
    u = np.where(np.asarray(signs, float) > 0, U.lo, U.hi)
    return u if np.all(np.isfinite(u)) else None


def _pieces_apply(p: CertificateProblem) -> bool:
    d, s = p.decrease, p.system
    if p.is_pair or not isinstance(p.V, BoxUnion):
        return False
    if d.kappa != 0 or callable(d.gain) or d.gain != 0:
        return False
    if not math.isfinite(d.level) or not has(s, BoxDynamics):
        return False
    if not isinstance(s.state_space, Box) or not isinstance(s.input_space, (Box, FiniteSet)):
        return False
    if isinstance(p.controller, SomeInput):
        return isinstance(s.input_space, FiniteSet) or _least_input(s) is not None
    return p.controller is None or isinstance(p.controller, PieceInputs)


def _candidates(p: CertificateProblem) -> tuple:
    """The input boxes ``(u_lo, u_hi)`` tried at each piece."""
    U = p.system.input_space
    if isinstance(U, FiniteSet):
        return U.points, U.points
    if p.controller is None:
        return np.atleast_2d(U.lo), np.atleast_2d(U.hi)
    u = np.atleast_2d(_least_input(p.system))
    return u, u


def _is_corner_test(p: CertificateProblem) -> bool:
    """Whether the box of successors ends in a successor that a corner really has: the system
    attains its upper ends, and all pieces are lower sets in its order."""
    m = _model(p.system)
    signs = getattr(m, "state_signs", None)
    if signs is None or not getattr(m, "attains_corners", False):
        return False
    s = np.asarray(signs, float)
    return bool(
        np.all(np.where(s > 0, np.isneginf(p.V.lo), np.isposinf(p.V.hi)))
        and np.all(np.isfinite(np.where(s > 0, p.V.hi, p.V.lo)))
    )


def _best_piece(p: CertificateProblem, n_lo, n_hi, t_lo, t_hi) -> tuple:
    """Per successor box: ``(slack, proven)`` in the best of the pieces ``[t_lo, t_hi]``, where
    ``proven`` allows each side a miss of ``tol`` times the size of its own numbers."""
    scale, tol = p.V.scale, p.tol
    slack, good = np.full(len(n_lo), -np.inf), np.zeros(len(n_lo), bool)
    bad = np.any(np.isnan(n_lo) | np.isnan(n_hi) | (n_lo > n_hi), axis=1)
    room_lo = tol * np.where(np.isfinite(t_lo), np.abs(t_lo), 0.0)
    room_hi = tol * np.where(np.isfinite(t_hi), np.abs(t_hi), 0.0)
    step = max(1, _BLOCK // max(1, t_lo.size))
    for s in range(0, len(n_lo), step):
        a, b = n_lo[s : s + step], n_hi[s : s + step]
        x, y = a[:, None, :], b[:, None, :]
        ok = np.all((x >= t_lo - room_lo) & (y <= t_hi + room_hi), axis=2)
        room = -_violation(t_lo, t_hi, a, b, scale)
        some = ok.any(axis=1)
        good[s : s + step] = some
        slack[s : s + step] = np.where(ok | ~some[:, None], room, -np.inf).max(axis=1)
    slack[bad], good[bad] = -np.inf, False
    return slack, good


def _pieces_rule(p: CertificateProblem) -> RuleResult:
    """One successor box per piece and candidate input."""
    c, D = p.controller, p.system.state_space
    given = isinstance(c, PieceInputs)
    lo, hi = p.V.pieces(p.decrease.level)
    lo, hi = np.maximum(lo, D.lo), np.minimum(hi, D.hi)
    keep = np.all(lo <= hi, axis=1)
    lo, hi = lo[keep], hi[keep]
    if not len(lo):
        raise CertificateNotProven("no state of the domain has V below the level")
    t_lo, t_hi = p.V.pieces(p.decrease.c)
    slacks: dict = {}
    if given:
        if c.lo.shape[1] != p.n or c.u_lo.shape[1] != p.answer_set.dim:
            raise ValueError("the boxes of the controller do not fit the system")
        c_lo, c_hi = np.maximum(c.lo, D.lo), np.minimum(c.hi, D.hi)
        use = np.all(c_lo <= c_hi, axis=1)
        if not use.any():
            raise CertificateNotProven("no state box of the controller meets the state set")
        alone = _violation(c_lo[use], c_hi[use], lo, hi, 1.0).min(axis=1) <= 0
        more = [_covered(lo[j], hi[j], c_lo[use], c_hi[use]) for j in np.flatnonzero(~alone)]
        if not all(more):
            raise CertificateNotProven(
                "the state boxes of the controller are not shown to cover the set"
            )
        x_lo, x_hi, u_lo, u_hi = c_lo[use], c_hi[use], c.u_lo[use], c.u_hi[use]
        U = p.answer_set
        if isinstance(U, FiniteSet):
            fits = np.all(u_lo == u_hi, axis=1) & np.asarray(U.contains(u_lo), bool).reshape(-1)
            slacks["input"] = 0.0 if fits.all() else -math.inf
        elif U.dim:
            slacks["input"] = float(np.min(np.minimum(u_lo - U.lo, U.hi - u_hi)))
        each = 1
    else:
        u_lo, u_hi = _candidates(p)
        each = len(u_lo)
        x_lo, x_hi = np.repeat(lo, each, axis=0), np.repeat(hi, each, axis=0)
        u_lo, u_hi = np.tile(u_lo, (len(lo), 1)), np.tile(u_hi, (len(lo), 1))
    outer = p._outer_systems[0]
    n_lo, n_hi = (np.asarray(a, float) for a in outer.successor_box(x_lo, x_hi, u_lo, u_hi))

    # inside one piece, and inside the state set
    slack, good = _best_piece(p, n_lo, n_hi, t_lo, t_hi)
    with np.errstate(invalid="ignore"):
        ends = np.stack([np.where(np.isfinite(D.lo), n_lo - D.lo, np.inf),
                         np.where(np.isfinite(D.hi), D.hi - n_hi, np.inf)])  # fmt: skip
    ends = np.where(np.isnan(ends), -np.inf, ends)
    size = np.stack([np.where(np.isfinite(e), np.abs(e), 0.0) for e in (D.lo, D.hi)])[:, None, :]
    inside = np.all(ends >= -p.tol * size, axis=(0, 2))
    stays = ends.min(axis=(0, 2))
    fine = (good & inside).reshape(-1, each)
    value = np.where(fine, slack.reshape(-1, each), -np.inf)
    corner = _is_corner_test(p)
    if isinstance(c, SomeInput):
        pick = np.argmax(np.where(fine.any(axis=1)[:, None], value, slack.reshape(-1, each)), 1)
        rows = np.arange(len(pick)) * each + pick
        ok = fine.any(axis=1)
    else:  # every row counts
        rows = np.arange(len(x_lo))
        ok = fine.reshape(-1)
    slacks = {"decrease": float(slack[rows].min()), "stays": float(stays[rows].min()), **slacks}
    failed = []
    if not good[rows].all():
        failed.append("decrease")
    if not inside[rows].all():
        failed.append("stays")
    if slacks.get("input", 0.0) < 0:
        failed.append("input")
    if not ok.all():
        # for "some input" the conditions must hold for one input together
        failed = failed or ["decrease"]
        if corner:
            j = np.argmin(ok)
            tried = np.arange(j * each, (j + 1) * each) if isinstance(c, SomeInput) else rows[[j]]
            _refute(p, x_lo, x_hi, u_lo, u_hi, n_lo, n_hi, tried, slacks)
    found = None
    if isinstance(c, SomeInput) and not failed:
        found = PieceInputs(lo, hi, u_lo[rows], u_hi[rows])
    what = "corners" if corner else "boxes"
    note = f"one step from each of {len(x_lo) // each} {what}" + (
        f" with {each} inputs" if each > 1 else ""
    )
    return RuleResult(
        slacks, corner, f"{note}; rounding is not directed", tuple(failed), found
    )  # fmt: skip


def _refute(p, x_lo, x_hi, u_lo, u_hi, n_lo, n_hi, rows, slacks: dict) -> None:
    """Raise with a corner of the set from which every one of the inputs in ``rows`` leads out, by
    more than rounding. (A corner of the controller's own boxes may lie outside the set, and a miss
    at the lowest successor is another matter.)"""
    m, r = _model(p.system), rows[0]
    s = np.asarray(m.state_signs, float)
    corner = np.where(s > 0, x_hi[r], x_lo[r])
    if not np.all(np.isfinite(corner)) or p.V(corner) > p.decrease.level:
        return
    ends = np.where(s > 0, n_hi[rows], n_lo[rows])
    used = np.hstack([u_lo[rows], u_hi[rows]])
    if not np.all(np.isfinite(ends)) or not np.all(np.isfinite(used)):
        return
    size = np.maximum(np.abs(ends), np.abs(corner)) / p.V.scale
    room = p.tol * (1 + size.max(axis=1))
    D = p.system.state_space
    over = np.maximum(_violation(D.lo, D.hi, ends, ends, p.V.scale)[:, 0], p.V(ends) - p.decrease.c)
    if np.any(over <= room):
        return
    r = rows[np.argmin(over)]  # the input that comes closest
    nxt = ends[np.argmin(over)]
    if isinstance(p.controller, SomeInput):
        who, u = "no input keeps every run in the set", u_lo[r]
    else:
        t = getattr(m, "input_signs", None)
        t = np.ones(u_lo.shape[1]) if t is None else np.asarray(t, float)
        who, u = "a run can leave the set", np.where(t > 0, u_hi[r], u_lo[r])
    raise CertificateNotProven(
        f"at the corner {np.array2string(corner, precision=6, threshold=8)} {who}: "
        f"the next state can be {np.array2string(nxt, precision=6, threshold=8)}", slacks,
        {"condition": "decrease", "state": corner, "input": u, "successor": nxt},
    )  # fmt: skip


register_certificate_rule("pieces", _pieces_apply, _pieces_rule, before="boxes")
