"""Certificate functions given by a formula, for example neural networks: the rule
``"expressions"`` of :func:`~ddma.core.check_certificate` (theory register R-0337).

The function :math:`V`, the system and the controller are ordinary NumPy functions. ddma puts them
into each other, :math:`V(f(x, k(x), w)) - \\kappa V(x) - c`, and shows that the result is never
positive where :math:`V(x) \\le \\ell` (:func:`ddma.numerics.inequalities.prove_nonpositive`). How
:math:`V` was found, by training or by hand, plays no part.

*Example.* :math:`x^+ = 0.5 x + 0.4 \\sin x` on :math:`[-3, 3]` and the network
:math:`V(x) = 2 + \\tanh(x - 1) - \\tanh(x + 1)`, one hidden layer with two neurons. It grows with
:math:`|x|`, and :math:`|x^+| \\le 0.9 |x|`, so no set :math:`V \\le \\ell` is ever left.

The rule ``"boxes"`` encloses the next state in a box first and forgets how its coordinates and
:math:`V(x)` belong together. Here affine functions of :math:`x` are carried through, so fewer
boxes are needed.

Source of the scheme (search by training, then a proof of the finished function by cutting the
state set): `edwards2024fossil`, Sec. 2.4, with the solvers dReal and Z3 in place of the enclosures
used here; `mathiesen2025certified`, Prop. 1, for the enclosures."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...numerics.inequalities import largest_value, prove_nonpositive
from ...numerics.taylor import EnclosureError, TaylorModel, taylor_variables
from ..geometry._outward import outward
from ..geometry.polytope import as_polytope
from ..geometry.sets import Box
from ..system.polynomial_system import PolynomialSystem
from ..system.statespace import LinearSystem
from .certificates import (
    AffineFeedback,
    CertificateNotProven,
    CertificateProblem,
    RuleResult,
    _finite_box,
    _hull,
    _rows_of,
    register_certificate_rule,
)

__all__ = ["ExpressionFeedback", "ExpressionFunction", "runs_on_models"]


def _flat(y):
    return y.reshape(len(y)) if y.ndim == 2 else y


@dataclass(frozen=True, eq=False)
class ExpressionFunction:
    """A function :math:`V` from ``dim`` coordinates to one number, given by ``formula``: rows
    ``(k, dim)`` to ``(k,)`` or ``(k, 1)``, written with the NumPy operations that
    :mod:`ddma.numerics.taylor` knows. A :class:`~ddma.methods.neural_network.NeuralNetwork` with
    one output is such a formula."""

    formula: Callable
    dim: int

    def __call__(self, z):
        """:math:`V(z)`: a number for one point, an array for rows."""
        if isinstance(z, TaylorModel):
            return _flat(self.formula(z))
        z = np.asarray(z, float)
        v = np.asarray(self.formula(np.atleast_2d(z)), float).reshape(-1)
        return float(v[0]) if z.ndim == 1 else v

    def bounds(self, lo, hi) -> tuple:
        """Per box numbers ``(low, high)`` that enclose :math:`V` on it."""
        try:
            with np.errstate(all="ignore"):
                low, high = self(taylor_variables(lo, hi)).range()
        except EnclosureError:
            k = len(np.atleast_2d(lo))
            low, high = np.full(k, -np.inf), np.full(k, np.inf)
        return np.where(np.isnan(low), -np.inf, low), np.where(np.isnan(high), np.inf, high)

    def largest_in(self, box: Box) -> float:
        """A proven upper bound of :math:`V` on ``box``, close to the largest value."""
        return largest_value(self, box.lo, box.hi)

    def compared(self, box: Box, level: float, above: bool) -> bool:
        """Whether :math:`V` is proven to be above (or else at most) ``level`` on ``box``."""
        more = level + 1e-12 * max(1.0, abs(level))
        g = (lambda z: more - self(z)) if above else (lambda z: self(z) - level)
        return prove_nonpositive(g, box.lo, box.hi, max_pieces=50_000).proven

    def to_dict(self) -> dict:
        """Plain-data form (the formula by its own ``to_dict`` or its name)."""
        f = self.formula
        inner = f.to_dict() if hasattr(f, "to_dict") else getattr(f, "__qualname__", repr(f))
        return {"type": "expression_function", "formula": inner, "dim": self.dim}


@dataclass(frozen=True, eq=False)
class ExpressionFeedback:
    """A controller :math:`u = k(x)` given by a formula from rows ``(k, n)`` to rows ``(k, m)``, for
    example a neural network. The answer must lie in the input set at every state of the region;
    the check proves this too."""

    formula: Callable

    def answer(self, z, v=None):
        """The input at ``z`` (one point or rows)."""
        if isinstance(z, TaylorModel):
            return self.formula(z)
        z = np.asarray(z, float)
        u = np.asarray(self.formula(np.atleast_2d(z)), float)
        return u[0] if z.ndim == 1 else u

    def bounds(self, z_lo, z_hi, v_lo=None, v_hi=None) -> tuple:
        """Per box of states a box around the inputs."""
        return self.formula(taylor_variables(z_lo, z_hi)).range()

    def to_dict(self) -> dict:
        """Plain-data form (the formula by its own ``to_dict`` or its name)."""
        f = self.formula
        inner = f.to_dict() if hasattr(f, "to_dict") else getattr(f, "__qualname__", repr(f))
        return {"type": "expression_feedback", "formula": inner}


def _step(s, x, u, w):
    """The next state, for rows of numbers or of Taylor models."""
    if isinstance(s, LinearSystem):
        y = x @ s.A.T + s.c
        if s.n_u:
            y = y + u @ s.B.T
        return y + w @ s.E.T if s.n_w else y
    if isinstance(s, PolynomialSystem) and any(isinstance(a, TaylorModel) for a in (x, u, w)):
        return _polynomial_step(s, np.hstack([a for a in (x, u, w) if a.shape[1]]))
    y = s.dynamics(x, u, w)
    return y.reshape(len(y), 1) if y.ndim == 1 else y


def _polynomial_step(s, z):
    """The maps of a polynomial system at Taylor models."""
    rows = []
    for q in s.maps:
        out = 0.0 * z[:, 0]
        for e, c in q.terms.items():
            term = float(c)
            for i, k in enumerate(e):
                if k:
                    term = term * z[:, i] ** k
            out = out + term
        rows.append(out.reshape(len(z), 1))
    return np.hstack(rows)


def runs_on_models(s) -> bool:
    """Whether the dynamics of ``s`` can be called with Taylor models (tried at one small box)."""
    if isinstance(s, LinearSystem | PolynomialSystem):
        return True
    if not callable(getattr(s, "dynamics", None)):
        return False
    X = _hull(s.state_space)
    n, m, k = X.dim, int(getattr(s, "n_u", 0) or 0), int(getattr(s, "n_w", 0) or 0)
    a = np.where(np.isfinite(X.lo), X.lo, np.minimum(X.hi, 0.0) - 1.0)
    b = np.where(np.isfinite(X.hi), X.hi, np.maximum(X.lo, 0.0) + 1.0)
    c, d = np.r_[0.5 * (a + b), np.zeros(m + k)], np.r_[1e-3 * (b - a), np.zeros(m + k)]
    try:
        with np.errstate(all="ignore"):
            q = taylor_variables((c - d)[None], (c + d)[None])
            y = _step(s, q[:, :n], q[:, n : n + m], q[:, n + m :])
        return isinstance(y, TaylorModel) and y.shape == (1, n)
    except EnclosureError:
        return True
    except (TypeError, ValueError, AttributeError, IndexError):
        return False


def _possible(p: CertificateProblem, z, v, w) -> bool:
    """Whether the free input and the disturbances found are in their sets, not only in the boxes
    around them."""
    if p.n_free and not np.all(p.free_set.contains(v[None])):
        return False
    at, i = 0, p._answering()
    u = None if i is None else p.controller.answer(z[None], v[None])
    for j, (s, x) in enumerate(zip(p.systems, p._split(z[None]))):
        mine = w[None, at : at + int(getattr(s, "n_w", 0) or 0)]
        if mine.shape[1] and not np.all(s.disturbance.support.contains(mine)):
            return False
        if getattr(s, "limits", ()) and not np.all(s.possible(x, u if j == i else v[None], mine)):
            return False
        at += mine.shape[1]
    return True


def _applies(p: CertificateProblem) -> bool:
    if not isinstance(p.V, ExpressionFunction) or callable(p.decrease.gain):
        return False
    if not (p.controller is None or isinstance(p.controller, AffineFeedback | ExpressionFeedback)):
        return False
    return all(runs_on_models(s) for s in p.systems)


def _rule(p: CertificateProblem, max_boxes: int = 200_000) -> RuleResult:
    """Cuts the states, free inputs and disturbances until every piece is proven."""
    d, n, m = p.decrease, p.n, p.n_free
    boxes = [_finite_box(p.domain_box, "state set")]
    if m:
        boxes.append(_finite_box(p._free_hull, "set of free inputs"))
    for s in p.systems:
        if getattr(s, "n_w", 0):
            support = None if s.disturbance is None else s.disturbance.support
            if support is None:
                raise ValueError("the system has a disturbance without a set")
            boxes.append(_finite_box(_hull(outward(support)), "disturbance set"))
    lo, hi = (np.concatenate([b[i] for b in boxes]) for i in (0, 1))
    H, k = _rows_of(p.domain)
    answers = p._answering()
    U = None
    if answers is not None and p.answer_set.dim:
        U = _rows_of(as_polytope(p.answer_set))
    names = ["decrease"] + ["stays"] * len(k) + ["input"] * (0 if U is None else len(U[1]))

    def goals(q):
        z, v, at = q[:, :n], q[:, n : n + m], n + m
        u = None
        if answers is not None:
            F = p.controller
            if isinstance(F, AffineFeedback):
                u = z @ F.K.T + F.k0
                u = u + v @ F.L.T if F.L.shape[1] else u
            else:
                u = F.answer(z)
        parts, x_at = [], 0
        for j, s in enumerate(p.systems):
            n_w = int(getattr(s, "n_w", 0) or 0)
            x = z[:, x_at : x_at + s.state_space.dim]
            parts.append(_step(s, x, u if j == answers else v, q[:, at : at + n_w]))
            x_at, at = x_at + s.state_space.dim, at + n_w
        y = parts[0] if len(parts) == 1 else np.hstack(parts)
        bound = d.c
        if d.kappa:
            bound = d.kappa * p.V(z)
            bound = bound + d.c if d.form == "sum" else np.maximum(bound, d.c)
        if m and d.gain:
            size = np.abs(v[:, 0])
            for i in range(1, m):
                size = np.maximum(size, np.abs(v[:, i]))
            bound = bound + d.gain * size if d.form == "sum" else np.maximum(bound, d.gain * size)
        rows = [(p.V(y) - bound).reshape(len(q), 1)]
        if len(k):
            rows.append(y @ H.T - k)
        if U is not None:
            rows.append(u @ U[0].T - U[1])
        return np.hstack(rows)

    whole = all(isinstance(s.state_space, Box) for s in p.systems)

    def outside(q):  # positive outside the region
        z = q[:, :n]
        parts = [p.V(z) - d.level] if math.isfinite(d.level) else []
        if not whole:
            rows = z @ H.T - k
            parts += [rows[:, i] for i in range(len(k))]
        out = parts[0]
        for more in parts[1:]:
            out = np.maximum(out, more)
        return out

    when = None if whole and not math.isfinite(d.level) else outside

    try:
        proof = prove_nonpositive(goals, lo, hi, when=when, max_pieces=max_boxes)
    except TypeError as e:
        raise TypeError(
            "V, the system and the controller must be written with NumPy operations that "
            f"ddma.numerics.taylor knows: {e}"
        ) from e
    if proof.point is not None:
        q, name = proof.point, names[proof.failed]
        v, w = q[n : n + m], q[n + m :]
        if not (whole or np.all(p.domain.contains(q[None, :n]))) or not _possible(p, q[:n], v, w):
            raise CertificateNotProven(
                f"not proven: {name}; it fails for an input or a disturbance in the box around "
                "their sets, which says nothing about the sets"
            )
        found = {
            "condition": name,
            "state": q[:n],
            "free_input": v,
            "disturbance": w,
            "successor": p.successor(q[None, :n], v[None], w[None])[0],
        }
        raise CertificateNotProven(
            f"not proven: {name}; it fails at a state that was found", None, found
        )
    if np.all(np.isinf(proof.slacks) & (proof.slacks > 0)):
        raise CertificateNotProven("no state of the domain has V below the level")
    least: dict = {}
    for name, s in zip(names, proof.slacks):
        least[name] = min(least.get(name, math.inf), float(s))
    note = (
        f"{proof.pieces} boxes, V after one step enclosed by affine functions of the state; "
        "rounding is not directed, a little room is left for it"
    )
    return RuleResult(least, False, note)


register_certificate_rule("expressions", _applies, _rule, before="boxes")
