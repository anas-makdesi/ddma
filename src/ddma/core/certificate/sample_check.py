"""Certificates proven from single steps of an unknown system (R-0319), rule ``"samples"``.

The map :math:`f` of :math:`x^+ = f(x, u) + w` is not known. Known are some of its steps
:math:`(x_s, u_s, x_s^+)` and limits of its slopes. One step then says something about every state
near :math:`x_s`: the inequality has a margin there, and over a distance it can lose at most the
slope of the *whole* inequality times that distance. :class:`SystemFromSamples` holds the steps and
the limits, and the rule ``"samples"`` of :func:`~ddma.core.check_certificate` cuts the state set
into boxes until a step proves each of them: large boxes where the margin is large, small ones where
it is small. If the system can be asked for more steps (``ask``), it is asked only where it is
needed.

The result holds at every state, without a probability. It rests on the slope limits: a limit that
was only estimated from data is not proven, and the guarantee says so.

Sources: `bobiti2016sampling`, Thm. III.4 (one bound per sample, boxes that get finer) and Prop.
III.9; `samari2026datadriven`, Thms. 2 and 7 (steps of an unknown system, one slope for all). The
bound with one interval per coordinate, for inputs, disturbances and controllers, is R-0319.

Every calculation is rounded outwards, and there is no allowance: a condition that holds with
equality is not proven by this rule."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...numerics.polynomials import Polynomial, polynomial_variables
from ..bound.data import TransitionData
from ..geometry._outward import outward
from ..geometry.polytope import as_polytope
from ..geometry.sets import Box
from ..guarantee.guarantees import Assumption, Citation, Guarantee, ModelContainment
from ..system.polynomial_system import PolynomialFeedback, PolynomialFunction
from ..system.statespace import _PointSystem
from ..system.timedomain import DiscreteTime
from .certificates import (
    AffineFeedback,
    CertificateNotProven,
    CertificateProblem,
    MaxAffine,
    RuleResult,
    _below,
    _finite_box,
    _hull,
    _rows_hold,
    _rows_of,
    register_certificate_rule,
)
from .polynomial_check import as_polynomial_function

__all__ = ["SystemFromSamples"]

RESULT = "R-0319"


def _limits(S) -> tuple:
    """The rows ``(H, k)`` of a box or a polytope, none for the set without coordinates."""
    if not S.dim:
        return np.zeros((0, 0)), np.zeros(0)
    return _rows_of(as_polytope(S))


@dataclass(frozen=True, eq=False)
class SystemFromSamples(_PointSystem):
    """:math:`x^+ = f(x, u) + w` with an unknown :math:`f`, known from single steps and from limits
    of its slopes.

    ``slope_lo``, ``slope_hi``: one row per state, one column per state and input. They say that for
    any two points :math:`z, z'` of the state set times the input set
    :math:`f_i(z') - f_i(z) = \\sum_j s_{ij} (z'_j - z_j)` with numbers :math:`s_{ij}` in
    ``[slope_lo[i, j], slope_hi[i, j]]``. Limits of the partial derivatives have this property
    when both sets are convex, which is required.
    ``data``: steps as a :class:`~ddma.core.TransitionData`, or None. Steps that start outside the
    two sets are left out, because the limits need not hold on the way to them.
    ``ask``: a function ``(x, u) -> next states`` on rows, a simulator or an experiment. None: only
    ``data`` is used.
    ``disturbance``: a set that contains :math:`w` in every step, those of the data included. None:
    there is none, and the data are exact. Stored numbers are rounded: with slopes that are known
    exactly (``slope_lo = slope_hi``) no system fits rounded steps to the last digit. Then give a
    tiny set, for example a box of size 1e-9.
    ``slope_assumption``: an :class:`~ddma.core.Assumption` that replaces "the limits are given",
    for example for limits that were estimated."""

    state_space: Any = None
    slope_lo: Any = None
    slope_hi: Any = None
    data: TransitionData | None = None
    ask: Callable | None = None
    input_space: Any = None
    disturbance: Any = None
    slope_assumption: Assumption | None = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: no dynamics, they are not known."""
        return ()

    def __post_init__(self):
        if self.input_space is None:
            object.__setattr__(self, "input_space", Box(np.zeros(0), np.zeros(0)))
        if not isinstance(self.time, DiscreteTime):
            raise TypeError("single steps belong to a system in discrete time")
        super().__post_init__()
        for what, S in (("state", self.state_space), ("input", self.input_space)):
            try:
                _limits(S)
            except TypeError:
                raise TypeError(
                    f"the {what} set must be a box or a polytope: the slope limits are used on the "
                    "straight line between two of its points"
                ) from None
        shape = (self.n_x, self.n_x + self.n_u)
        for k in ("slope_lo", "slope_hi"):
            a = np.array(np.atleast_2d(np.asarray(getattr(self, k), float)))
            if a.shape != shape or not np.all(np.isfinite(a)):
                raise ValueError(f"{k} needs finite numbers in the shape {shape}")
            a.setflags(write=False)
            object.__setattr__(self, k, a)
        if np.any(self.slope_lo > self.slope_hi):
            raise ValueError("slope_lo must not be larger than slope_hi")
        if self.measurement_noise is not None:
            raise ValueError("steps read with a sensor error are not supported")
        if self.disturbance is not None:
            if self.disturbance.support is None:
                raise ValueError("the disturbance needs a bounded set")
            if self.n_w != self.n_x:
                raise ValueError("the disturbance is added to the state: one entry per state")
            _finite_box(_hull(outward(self.disturbance.support)), "set of disturbances")
        if self.data is None and self.ask is None:
            raise ValueError("give data, or a function to ask for steps")
        if self.data is not None:
            X, U, Y = self.data.arrays()  # refuses readings with an error
            if X.shape[1] != self.n_x or Y.shape[1] != self.n_x or U.shape[1] != self.n_u:
                raise ValueError("the data have other dimensions than the system")

    @property
    def disturbance_box(self) -> tuple:
        """The ends ``(lo, hi)`` of a box around the disturbances (zeros without one)."""
        if self.disturbance is None:
            return np.zeros(self.n_x), np.zeros(self.n_x)
        box = _hull(outward(self.disturbance.support))
        return np.asarray(box.lo, float), np.asarray(box.hi, float)

    @property
    def guarantee(self) -> Guarantee:
        """What every statement about this system rests on."""
        slope = self.slope_assumption
        if slope is None:
            slope = Assumption(
                "jacobian_bounds",
                "between any two points of the state set times the input set the unknown map "
                "changes by a slope within these limits, entry by entry",
                parameters={"lo": self.slope_lo.tolist(), "hi": self.slope_hi.tolist()},
            )
        lo, hi = self.disturbance_box
        noise = Assumption(
            "disturbance_bounds",
            "w lies in this box at every step of the data and of the analysis"
            if self.disturbance is not None
            else "the system has no disturbance and the steps are exact",
            parameters={"lo": lo.tolist(), "hi": hi.tolist()},
        )
        return Guarantee(
            ModelContainment(),
            assumptions=(slope, noise),
            sources=(
                Citation("bobiti2016sampling", "Thm. III.4"),
                Citation("samari2026datadriven", "Thms. 2 and 7"),
            ),
            results=(RESULT,),
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = super().to_dict()
        out.update(
            slope_lo=self.slope_lo.tolist(),
            slope_hi=self.slope_hi.tolist(),
            data=None if self.data is None else self.data.to_dict(),
            ask=self.ask is not None,
        )
        return out


# ------------------------------------------------------------------ intervals, rounded outwards


def _dn(a):
    return np.nextafter(a, -np.inf)


def _up(a):
    return np.nextafter(a, np.inf)


def _add(a, b):
    return _dn(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a, b):
    return _dn(a[0] - b[1]), _up(a[1] - b[0])


def _mul(a, b):
    """The product; a ``nan`` (0 times infinity) stays, and nothing is proven with a ``nan``."""
    ends = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    lo = np.minimum(np.minimum(ends[0], ends[1]), np.minimum(ends[2], ends[3]))
    hi = np.maximum(np.maximum(ends[0], ends[1]), np.maximum(ends[2], ends[3]))
    return _dn(lo), _up(hi)


def _dot(a, b):
    """The sum of products along the last axis."""
    lo, hi = _mul(a, b)
    if not lo.shape[-1]:
        return np.zeros(lo.shape[:-1]), np.zeros(lo.shape[:-1])
    out = lo[..., 0], hi[..., 0]
    for k in range(1, lo.shape[-1]):
        out = _add(out, (lo[..., k], hi[..., k]))
    return out


def _span(a, b):
    """The smallest interval around both."""
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def _known(a):
    """A lower bound, ``-inf`` in place of ``nan``."""
    return np.where(np.isnan(a), -np.inf, a)


class _Piece:
    """A polynomial with outward bounds of its values and of its gradient on boxes."""

    def __init__(self, p: Polynomial):
        self.value = PolynomialFunction(p)
        self.slopes = [PolynomialFunction(p.derivative(i)) for i in range(p.n)]

    def bounds(self, box):
        return self.value.bounds(*box)

    def gradient(self, box):
        ends = [g.bounds(*box) for g in self.slopes]
        return np.stack([e[0] for e in ends], axis=1), np.stack([e[1] for e in ends], axis=1)


def _affine(h, k: float) -> Polynomial:
    out = Polynomial(len(h), {(0,) * len(h): float(k)})
    for a, v in zip(h, polynomial_variables(len(h))):
        out = out + v * float(a)
    return out


def _polynomials(V) -> list | None:
    """Polynomials whose largest is ``V``."""
    if isinstance(V, MaxAffine):
        return [_affine(h, k) for h, k in zip(V.A, V.b)]
    p = as_polynomial_function(V)
    return None if p is None else [p]


def _answers(controller) -> list | None:
    """The controller, one polynomial per input."""
    if isinstance(controller, AffineFeedback):
        return [_affine(h, k) for h, k in zip(controller.K, controller.k0)]
    if isinstance(controller, PolynomialFeedback):
        return list(controller.maps)
    return None


# ------------------------------------------------------------------------------------- the rule


def _applies(p: CertificateProblem) -> bool:
    if p.is_pair or not isinstance(p.system, SystemFromSamples):
        return False
    if p.controller is not None and _answers(p.controller) is None:
        return False
    return _polynomials(p.V) is not None


class _Check:
    """The conditions of one problem, bounded on boxes of (x, free input) from given steps."""

    def __init__(self, p: CertificateProblem):
        s = p.system
        self.p, self.n, self.n_free = p, p.n, p.n_free
        self.V = [_Piece(q) for q in _polynomials(p.V)]
        self.J = s.slope_lo, s.slope_hi
        self.noise = np.zeros(self.n), np.zeros(self.n)
        if s.disturbance is not None:  # the disturbance now minus the one in the data
            w_lo, w_hi = s.disturbance_box
            self.noise = _dn(w_lo - w_hi), _up(w_hi - w_lo)
        self.H, self.h = _rows_of(p.domain)
        self.stay = [_Piece(_affine(h, 0.0)) for h in self.H]
        self.Hu, self.hu = _limits(s.input_space)
        # which free inputs exist is read from a set that contains all of them: the rows of a
        # zonotope or of corners are rounded
        self.Hv, self.hv = _limits(outward(s.input_space)) if self.n_free else (self.Hu, self.hu)
        self.free = [_Piece(_affine(h, 0.0)) for h in self.Hv] if self.n_free else []
        maps = None if p.controller is None else _answers(p.controller)
        if maps is not None and (len(maps) != s.n_u or any(q.n != self.n for q in maps)):
            raise ValueError(
                f"the controller needs one answer per input ({s.n_u}) in {self.n} state variables"
            )
        self.k = [_Piece(q) for q in maps] if maps else None
        self.allowed = []
        if maps is not None:
            for h, top in zip(self.Hu, self.hu):
                q = Polynomial(self.n, {})
                for a, one in zip(h, maps):
                    q = q + one * float(a)
                self.allowed.append((_Piece(q), float(top)))

    # -- what is asked where

    def outside(self, box) -> np.ndarray:
        """Per box whether no state of the region, or no free input, lies in it."""
        n, level = self.n, self.p.decrease.level
        x, v = (box[0][:, :n], box[1][:, :n]), (box[0][:, n:], box[1][:, n:])
        out = np.zeros(len(box[0]), bool)
        for q in self.V if math.isfinite(level) else ():
            out |= q.bounds(x)[0] > level
        for q, top in zip(self.stay, self.h):
            out |= q.bounds(x)[0] > top
        for q, top in zip(self.free, self.hv):
            out |= q.bounds(v)[0] > top
        return out

    def usable(self, Z, U) -> np.ndarray:
        """Per point whether the slope limits hold there."""
        return _rows_hold(self.H, self.h, Z[:, : self.n]) & _rows_hold(self.Hu, self.hu, U)

    def in_region(self, Z) -> np.ndarray:
        """Per point whether the inequality is asked there."""
        X = Z[:, : self.n]
        ok = _rows_hold(self.H, self.h, X) & _below(self.p.V, X, self.p.decrease.level)
        return ok & _rows_hold(self.Hu, self.hu, Z[:, self.n :]) if self.n_free else ok

    def input_at(self, Z) -> np.ndarray:
        """The input that belongs to a point (x, free input)."""
        if self.k is None:
            return Z[:, self.n :]
        return np.asarray(self.p.controller.answer(Z[:, : self.n]), float).reshape(len(Z), -1)

    def right_sides(self, v, count: int) -> list:
        """The right side of the inequality on boxes of free inputs, as pairs ``(piece, number)``:
        it is at least ``kappa * piece + number`` for each pair."""
        d, zero = self.p.decrease, np.zeros(count)
        nu = zero
        if self.n_free:
            nu = np.max(np.maximum(np.maximum(v[0], -v[1]), 0.0), axis=1)
        if callable(d.gain):
            g = _dn(np.array([float(d.gain(float(a))) for a in nu]))
        else:
            g = np.maximum(_dn(d.gain * nu), 0.0)
        moving = self.V if d.kappa else []
        if d.form == "sum":
            number = np.where(g == 0, d.c, _dn(d.c + g))
            return [(q, number) for q in moving or [None]]
        sides = [*((q, zero) for q in moving), (None, d.c + zero)]
        if not d.kappa:  # 0 times V
            sides.append((None, zero))
        if callable(d.gain) or d.gain:  # without a gain there is no such term, not the term 0
            sides.append((None, g))
        return sides

    # -- one step carried over to a box

    def slacks(self, box, step) -> tuple:
        """For one step per box: the names of the conditions, a lower bound of the slack of each
        one on the box, and per coordinate how much of the margin the size of the box costs."""
        n, d = self.n, self.p.decrease
        x, v = (box[0][:, :n], box[1][:, :n]), (box[0][:, n:], box[1][:, n:])
        xs, us, ys = step
        N, at_x, at_y = len(xs), (xs, xs), (ys, ys)
        near = _span(x, at_x)
        move = _sub(x, at_x)
        J = tuple(np.broadcast_to(a, (N, *a.shape)) for a in self.J)
        rest = tuple(np.broadcast_to(a, (N, n)) for a in self.noise)
        S = J[0][:, :, :n], J[1][:, :, :n]
        if self.k is not None:  # u - u_s = (k(x_s) - u_s) + slope of k times (x - x_s)
            off = [_sub(q.bounds(at_x), (u, u)) for q, u in zip(self.k, us.T)]
            off = tuple(np.stack([o[e] for o in off], axis=1)[:, None, :] for e in (0, 1))
            Ju = J[0][:, :, n:], J[1][:, :, n:]
            rest = _add(rest, _dot(Ju, off))
            G = [q.gradient(near) for q in self.k]
            G = tuple(np.stack([g[e] for g in G], axis=1) for e in (0, 1))  # (N, m, n)
            through = [_dot(Ju, (G[0][:, None, :, j], G[1][:, None, :, j])) for j in range(n)]
            S = _add(S, tuple(np.stack([t[e] for t in through], axis=2) for e in (0, 1)))
        elif self.n_free:
            S, more = J, _sub(v, (us, us))
            move = tuple(np.hstack([a, b]) for a, b in zip(move, more))
        nxt = _add(at_y, _add(_dot(S, (move[0][:, None, :], move[1][:, None, :])), rest))
        around = _span(nxt, at_y)
        q_dim = S[0].shape[2]
        width = box[1] - box[0]
        kappa = np.full(N, d.kappa), np.full(N, d.kappa)
        # the parts of V at x, once for all conditions
        parts = {}
        for r in self.V if d.kappa else ():
            grad = _mul((kappa[0][:, None], kappa[1][:, None]), r.gradient(near))
            grad = tuple(np.hstack([a, np.zeros((N, q_dim - n))]) for a in grad)
            parts[id(r)] = _mul(kappa, r.bounds(x)), _mul(kappa, r.bounds(at_x)), grad

        def one(q, sides) -> tuple:
            """The slack of ``q(next) <= side``, for the best of the sides."""
            high, start = q.bounds(nxt)[1], q.bounds(at_y)
            g = q.gradient(around)
            G = g[0][:, None, :], g[1][:, None, :]
            back = [_dot(G, (S[0][:, None, :, j], S[1][:, None, :, j])) for j in range(q_dim)]
            down = tuple(-np.concatenate([b[e] for b in back], axis=1) for e in (1, 0))
            lost = _dot(g, rest)
            best, cost = np.full(N, -np.inf), np.zeros((N, q_dim))
            for r, number in sides:
                side = here = (number, number)
                slope = down
                if r is not None:
                    on_box, at_step, grad = parts[id(r)]
                    side, here, slope = _add(side, on_box), _add(here, at_step), _add(grad, down)
                plain = _dn(side[0] - high)
                carried = _sub(_add(_sub(here, start), _dot(slope, move)), lost)[0]
                value = np.maximum(_known(plain), _known(carried))
                better = value > best
                best = np.where(better, value, best)
                size = np.maximum(np.abs(slope[0]), np.abs(slope[1])) * width
                cost = np.where(better[:, None], size, cost)
            return best, cost

        names, M = ["decrease"], []
        sides = self.right_sides(v, N)
        found = [one(q, sides) for q in self.V]
        M.append(np.min([a for a, _ in found], axis=0))
        if self.stay:
            more = [one(q, [(None, np.full(N, top))]) for q, top in zip(self.stay, self.h)]
            names.append("stays")
            M.append(np.min([a for a, _ in more], axis=0))
            found += more
        first = np.argmin([a for a, _ in found], axis=0)
        blame = np.stack([c for _, c in found])[first, np.arange(N)]
        if self.allowed:
            names.append("input")
            M.append(np.min([_known(_dn(t - q.bounds(x)[1])) for q, t in self.allowed], axis=0))
        return names, np.stack(M, axis=1), np.nan_to_num(blame, nan=0.0, posinf=1e300)

    def broken(self, Z, step):
        """The step that breaks a condition by most and for certain, for steps taken at the points
        ``Z`` with the inputs that belong to them: ``(condition, slack, where)``, or None."""
        n, d = self.n, self.p.decrease
        at, y = (Z[:, :n], Z[:, :n]), (step[2], step[2])
        side = np.max([q.bounds(at)[1] for q in self.V], axis=0)
        nu = np.max(np.abs(Z[:, n:]), axis=1, initial=0.0)
        bound = np.array([d.next(float(a), float(b)) for a, b in zip(side, nu)])
        bound = bound + 1e-12 * (np.abs(bound) + abs(d.c) + np.abs(d.kappa * side))
        over = {"decrease": np.max([q.bounds(y)[0] for q in self.V], axis=0) - bound}
        if self.stay:
            out = [_dn(q.bounds(y)[0] - top) for q, top in zip(self.stay, self.h)]
            over["stays"] = np.max(out, axis=0)
        for name, by in over.items():
            if np.any(by > 0):
                r = int(np.nanargmax(by))
                where = {
                    "condition": name,
                    "state": Z[r, :n],
                    "free_input": Z[r, n:],
                    "disturbance": None,
                    "successor": step[2][r],
                }
                return name, -float(by[r]), where
        return None

    def refute(self, Z, step) -> None:
        """Raise when a step that was seen breaks a condition."""
        found = self.broken(Z, step) if len(Z) else None
        if found is not None:
            name, slack, where = found
            text = f"not proven: {name} (slack {slack:.3g}); it fails in a step that was seen"
            raise CertificateNotProven(text, {name: slack}, where)


class _Steps:
    """The steps known so far, and which of them are near a point."""

    def __init__(self, s: SystemFromSamples, check: _Check, scale):
        self.s, self.scale = s, scale
        X, U, Y = (np.zeros((0, k)) for k in (s.n_x, s.n_u, s.n_x))
        if s.data is not None:
            X, U, Y = (np.asarray(a, float) for a in s.data.arrays())
        keep = np.all(np.isfinite(np.hstack([X, U, Y])), axis=1) & check.usable(X, U)
        self.X, self.U, self.Y = X[keep], U[keep], Y[keep]
        self.asked, self.tree = 0, None

    def __len__(self):
        return len(self.X)

    def take(self, i) -> tuple:
        return self.X[i], self.U[i], self.Y[i]

    def ask(self, X, U) -> np.ndarray:
        """Steps from the rows; the positions of the new steps."""
        Y = np.array(self.s.ask(X.copy(), U.copy()), float)
        if Y.shape != X.shape or not np.all(np.isfinite(Y)):
            raise ValueError(f"ask must return finite next states in the shape {X.shape}")
        first = len(self.X)
        self.X, self.U = np.vstack([self.X, X]), np.vstack([self.U, U])
        self.Y = np.vstack([self.Y, Y])
        self.asked, self.tree = self.asked + len(X), None
        return np.arange(first, len(self.X))

    def near(self, X, U, k: int) -> np.ndarray:
        """Per row the positions of the ``k`` nearest steps."""
        from scipy.spatial import cKDTree

        if self.tree is None:
            self.tree = cKDTree(np.hstack([self.X, self.U]) / self.scale)
        k = min(k, len(self.X))
        return self.tree.query(np.hstack([X, U]) / self.scale, k)[1].reshape(len(X), k)


def _best(check: _Check, box, steps: _Steps, index) -> tuple:
    """The best slack of each condition over several steps per box."""
    N, k = index.shape
    rows = np.repeat(np.arange(N), k)
    names, M, blame = check.slacks((box[0][rows], box[1][rows]), steps.take(index.reshape(-1)))
    M, blame = M.reshape(N, k, -1), blame.reshape(N, k, -1)
    pick = np.argmax(np.min(M, axis=2), axis=1)
    return names, np.max(M, axis=1), blame[np.arange(N), pick]


def _not_covered(names, slack, z, n: int, count: int) -> CertificateNotProven:
    slacks = dict(zip(names, (float(v) for v in slack)))
    what = ", ".join(f"{k} (slack {v:.3g})" for k, v in slacks.items() if v < 0)
    what = f"{what} at the state {z[:n].tolist()}"
    if len(z) > n:
        what += f" with the input {z[n:].tolist()}"
    return CertificateNotProven(
        f"not proven: {what}: none of the {count} steps is near enough. A step from there, tighter "
        "slope limits or a function with more margin can help",
        slacks,
    )


def _split(box, blame, whole) -> tuple:
    """Each box cut in two across the side that costs most of the margin."""
    a, b = box
    share = (b - a) / whole
    cost = blame + (0.1 * np.max(blame, axis=1, keepdims=True) + 1e-300) * share
    j = np.argmax(np.where(b > a, cost, -1.0), axis=1)
    r = np.arange(len(a))
    cut = 0.5 * (a[r, j] + b[r, j])
    b_1, a_2 = b.copy(), a.copy()
    b_1[r, j] = a_2[r, j] = cut
    return np.vstack([a, a_2]), np.vstack([b_1, b])


def _sample_rule(
    p: CertificateProblem, max_boxes: int = 500_000, max_samples: int = 100_000, near: int = 4
) -> RuleResult:
    """Cuts the region into boxes until one of the ``near`` nearest steps proves each condition on
    each box. ``max_samples``: how many steps may be asked for. ``max_boxes`` limits the work; where
    recorded steps far away have to be tried, ``near`` of them count as one box."""
    s = p.system
    lo, hi = _finite_box(p.domain_box, "state set")
    check = _Check(p)
    scale = hi - lo
    if p.n_free:
        v_lo, v_hi = _finite_box(_hull(outward(s.input_space)), "input set")
        lo, hi = np.r_[lo, v_lo], np.r_[hi, v_hi]
        scale = hi - lo
    elif s.n_u:  # only for the distance between steps
        box = _hull(outward(s.input_space))
        wide = np.asarray(box.hi, float) - np.asarray(box.lo, float)
        if s.data is not None and not np.all(np.isfinite(wide)):
            wide = np.where(np.isfinite(wide), wide, np.ptp(s.data.arrays()[1], axis=0))
        scale = np.r_[scale, np.where(np.isfinite(wide), wide, 1.0)]
    steps = _Steps(s, check, np.where(scale > 1e-300, scale, 1.0))
    whole = np.where(hi > lo, hi - lo, 1.0)

    if len(steps):  # recorded steps from the region with the input that is asked about
        Z = np.hstack([steps.X, steps.U]) if p.n_free else steps.X
        mine = check.in_region(Z) & np.all(check.input_at(Z) == steps.U, axis=1)
        check.refute(Z[mine], steps.take(mine))

    lo, hi = lo[None], hi[None]
    best, names, seen = None, [], 0
    while len(lo):
        first = max(len(lo) - 4096, 0)  # the newest boxes first, so that few are waiting
        box = lo[first:], hi[first:]
        lo, hi = lo[:first], hi[:first]
        seen += len(box[0])
        keep = ~check.outside(box)
        box = box[0][keep], box[1][keep]
        if not len(box[0]):
            continue
        mid = np.clip(0.5 * (box[0] + box[1]), box[0], box[1])
        U = check.input_at(mid)
        M, blame = np.full((len(mid), 1), -np.inf), np.zeros_like(mid)
        known = np.zeros(len(mid), bool)  # whether a step from the centre is there already
        if len(steps):
            index = steps.near(mid[:, : p.n], U, near)
            names, M, blame = _best(check, box, steps, index)
            x, u, _ = steps.take(index[:, 0])
            known = np.all(np.hstack([x == mid[:, : p.n], u == U]), axis=1)
        todo = ~np.all(M >= 0, axis=1)
        room = max_samples - steps.asked
        if s.ask is not None and room > 0:
            fresh = np.flatnonzero(todo & ~known & check.usable(mid, U))[:room]
            if len(fresh):
                new = steps.ask(mid[fresh, : p.n], U[fresh])
                asked = check.in_region(mid[fresh])
                check.refute(mid[fresh][asked], steps.take(new[asked]))
                part = box[0][fresh], box[1][fresh]
                names, F, blame[fresh] = _best(check, part, steps, new[:, None])
                M = np.broadcast_to(M, (len(mid), F.shape[1])).copy()
                M[fresh] = np.maximum(M[fresh], F)
                todo = ~np.all(M >= 0, axis=1)
        elif todo.any():  # a state that no step reaches: smaller boxes do not help
            t = np.flatnonzero(todo & check.in_region(mid))
            if len(t) and not len(steps):
                raise CertificateNotProven("not proven: no step starts in the state set")
            if len(t):
                index = steps.near(mid[t, : p.n], U[t], 4 * near)
                names, F, _ = _best(check, (mid[t], mid[t]), steps, index)
                for r in np.argsort(np.min(F, axis=1)):
                    if np.all(F[r] >= 0) or seen > max_boxes:
                        break
                    # a farther step can be better when the disturbances in the data differ
                    one, part = mid[t[r]][None], (box[0][t[r]][None], box[1][t[r]][None])
                    k = 4 * near
                    while np.any(F[r] < 0):
                        if k >= len(steps):
                            raise _not_covered(names, F[r], one[0], p.n, len(steps))
                        k *= 8
                        index = steps.near(one[:, : p.n], U[t[r]][None], k)
                        seen += index.size // near  # as much work as so many boxes
                        F[r] = _best(check, (one, one), steps, index)[1][0]
                    names, G, blame[t[r]] = _best(check, part, steps, index)
                    M[t[r]] = np.maximum(M[t[r]], G[0])
                todo = ~np.all(M >= 0, axis=1)
        tiny = np.all(box[1] - box[0] <= 1e-12 * whole, axis=1)
        if todo.any() and (seen + len(lo) > max_boxes or np.any(tiny & todo)):
            r = int(np.flatnonzero(todo)[0])
            raise CertificateNotProven(
                f"not proven: after {seen} boxes and {len(steps)} steps it is open near "
                f"{mid[r].tolist()}",
                dict(zip(names, (float(v) for v in M[r]))),
            )
        if (~todo).any():
            least = M[~todo].min(axis=0)
            best = least if best is None else np.minimum(best, least)
        if todo.any():
            a, b = _split((box[0][todo], box[1][todo]), blame[todo], whole)
            lo, hi = np.vstack([lo, a]), np.vstack([hi, b])
    if best is None:
        raise CertificateNotProven("no state of the domain has V below the level")
    used = f"{len(steps)} steps" + (f", {steps.asked} of them asked for" if steps.asked else "")
    note = f"{used}, {seen} boxes, slope limits of the map; every calculation is rounded outwards"
    return RuleResult(dict(zip(names, (float(v) for v in best))), False, note, ())


register_certificate_rule("samples", _applies, _sample_rule, before="boxes")
