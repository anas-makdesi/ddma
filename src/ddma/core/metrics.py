"""Distances on output sets and the values a precision can take (core change "general
distance", requirement 13 of the core requirement list: the distance is part of the space).

An approximate relation compares the outputs of related states with a distance
:math:`\\rho(H_c(x_c), H_a(x_a)) \\le \\varepsilon` (Tabuada 2009, Def. 9.1, 9.2, 9.6: a
*metric system* is a system whose output set carries a metric). Before this module the core
knew two distances, the infinity norm and the Euclidean norm. Here any distance is an object:

- :class:`NormMetric` :math:`\\|y - y'\\|_p` for any :math:`p \\in [1, \\infty]`;
- :class:`WeightedNorm` :math:`\\|\\mathrm{diag}(w)(y - y')\\|_p` (per-output scales);
- :class:`QuadraticNorm` :math:`\\sqrt{(y - y')^\\top M (y - y')}` (as the incremental
  Lyapunov functions of :mod:`ddma.methods.incremental_stability`; quadratic bisimulation functions,
  `girard2007constrained`, Sec. 4.1, eq. (4.1), are forms of the stacked pair, of which this
  is the case :math:`\\begin{bmatrix} M & -M \\\\ -M & M \\end{bmatrix}`);
- :class:`PullbackMetric` :math:`\\rho(G(y), G(y'))`: a distance read through a map
  :math:`G` (an output map applied to both outputs, or a change of coordinates; R-0050,
  Prop. 5 uses exactly this form);
- :class:`DiscreteMetric` (0 for equal outputs, 1 otherwise) for finite output sets;
- :class:`ProductMetric` for outputs with several parts (a mode and a vector, say);
- :class:`FunctionMetric` for any other function given by the caller.

**Metric, pseudometric, quasimetric.** Every distance declares two properties:
``symmetric`` (:math:`\\rho(a, b) = \\rho(b, a)`) and ``separating``
(:math:`\\rho(a, b) = 0` only for :math:`a = b`). A metric has both and satisfies the triangle
inequality. The definitions of approximate (alternating) (bi)simulation use only the
inequality :math:`\\rho \\le \\varepsilon` of condition 2, so they read unchanged for any
non-negative function; the results built on them may need more (composition adds precisions
through the triangle inequality, cf. Tabuada 2009, Sec. 9.1; approximate feedback
composition assumes a norm-induced metric, Tabuada 2009, Sec. 11.3) **[elementary]**. ddma
reads condition 2 concrete first, :math:`\\rho(H_c(x_c), H_a(x_a))`, while Tabuada 2009,
Def. 9.6 writes the abstraction first; for a distance that is not symmetric the order is
ddma's convention, and a bisimulation (Def. 9.5, 9.8) uses both orders. The core
therefore keeps the flags with the distance and lets each rule ask for what it needs
(:attr:`Metric.is_metric`, :attr:`Metric.norm_induced`).

**Values of a precision.** Besides a scalar (with a distance) and a vector (one bound per
output, Tran et al. 2017, Def. 3), a precision can be

- an :class:`ErrorRange` :math:`[e^-, e^+]`: the deviation :math:`H_c(x_c) - H_a(x_a)` lies
  in a box that need not be centred at 0 and may be one-sided (an infinite bound). It covers
  the ordered output condition :math:`H_c(x_c) \\le H_a(x_a) + \\varepsilon` of Saoud et al.
  2026, Def. 3 (:math:`e^- = -\\infty`, :math:`e^+ = \\varepsilon`) and the per-step error
  range of a reduced model (R-0036, hypothesis (EB_N); R-0038);
- a :class:`PerStep` sequence of values for steps :math:`k = 0, \\dots, N`: the precision of a
  relation between systems that carry a step counter (:func:`ddma.core.with_step_counter`),
  which holds only up to the horizon :math:`N` (R-0036, R-0038).

Both keep exactly what a method computes: an error range is never widened to a symmetric
radius, and a step-indexed bound is never replaced by its largest value (both would be valid
but cruder). The class names are ddma's; the design is new (2026-12-11).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "Metric",
    "NormMetric",
    "WeightedNorm",
    "QuadraticNorm",
    "PullbackMetric",
    "DiscreteMetric",
    "ProductMetric",
    "FunctionMetric",
    "metric",
    "metric_from_dict",
    "ErrorRange",
    "PerStep",
]


@runtime_checkable
class Metric(Protocol):
    """A distance on an output set: ``distance(a, b)`` is :math:`\\rho(a, b) \\ge 0`.

    ``symmetric`` and ``separating`` say whether :math:`\\rho(a, b) = \\rho(b, a)` and whether
    :math:`\\rho(a, b) = 0` implies :math:`a = b`; ``triangle`` whether the triangle inequality
    holds; ``norm_induced`` whether :math:`\\rho(a, b) = \\|a - b\\|` for a norm (then
    :math:`Y` is a vector space and :math:`\\rho` is translation invariant)."""

    name: str
    symmetric: bool
    separating: bool
    triangle: bool
    norm_induced: bool

    def distance(self, a, b):
        """:math:`\\rho(a, b)`; for arrays of rows, one value per row."""
        ...


def _rows(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    single = a.ndim <= 1 and b.ndim <= 1
    d = np.atleast_2d(a) - np.atleast_2d(b)
    return d, single


def _out(v, single):
    v = np.asarray(v, dtype=float)
    return float(v.reshape(-1)[0]) if single else v


class _Flags:
    """The flags of :class:`Metric` as properties, and the derived :attr:`is_metric`."""

    @property
    def is_metric(self) -> bool:
        """True for a metric: symmetric, separating, with the triangle inequality."""
        return bool(self.symmetric and self.separating and self.triangle)

    def _flags(self) -> dict:
        return {
            "symmetric": bool(self.symmetric),
            "separating": bool(self.separating),
            "triangle": bool(self.triangle),
            "norm_induced": bool(self.norm_induced),
        }


def _p(p) -> float:
    if isinstance(p, str):
        if p.lower() in ("inf", "infinity", "max"):
            return float("inf")
        p = float(p)
    p = float(p)
    if not p >= 1:
        raise ValueError(f"a p-norm needs p >= 1 (got {p}); for p < 1 it is not a norm")
    return p


def _p_dict(p: float):
    return "inf" if np.isinf(p) else (int(p) if float(p).is_integer() else float(p))


def _pnorm(d: np.ndarray, p: float) -> np.ndarray:
    if np.isinf(p):
        return np.max(np.abs(d), axis=1, initial=0.0)
    return np.linalg.norm(d, ord=p, axis=1)


@dataclass(frozen=True)
class NormMetric(_Flags):
    """:math:`\\rho(y, y') = \\|y - y'\\|_p`, the metric of the :math:`p`-norm, :math:`p \\in
    [1, \\infty]` (``p="inf"``: the infinity (max) norm; ``p=2``: the Euclidean norm, the
    norm of Tabuada 2009, Ch. 10-11)."""

    p: Any = float("inf")
    name: str = field(default="norm", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=True, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=True, init=False)

    def __post_init__(self):
        object.__setattr__(self, "p", _p(self.p))

    def distance(self, a, b):
        """:math:`\\|a - b\\|_p` (one value per row for arrays of rows)."""
        d, single = _rows(a, b)
        return _out(_pnorm(d, self.p), single)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "metric", "name": self.name, "p": _p_dict(self.p), **self._flags()}


@dataclass(frozen=True, eq=False)
class WeightedNorm(_Flags):
    """:math:`\\rho(y, y') = \\|\\mathrm{diag}(w)(y - y')\\|_p` with weights :math:`w_i > 0`.

    With :math:`p = \\infty` and :math:`w_i = 1/\\varepsilon_i` (every
    :math:`\\varepsilon_i > 0`), :math:`\\rho \\le 1` is the per-output bound
    :math:`|y_i - y'_i| \\le \\varepsilon_i` of a vector precision **[elementary]**."""

    weights: Any
    p: Any = float("inf")
    name: str = field(default="weighted_norm", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=True, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=True, init=False)

    def __post_init__(self):
        w = np.array(self.weights, dtype=float).reshape(-1)
        if w.size == 0 or np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be finite and positive")
        w.setflags(write=False)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "p", _p(self.p))

    def distance(self, a, b):
        """:math:`\\|\\mathrm{diag}(w)(a - b)\\|_p`."""
        d, single = _rows(a, b)
        if d.shape[1] != self.weights.size:
            raise ValueError(f"{self.weights.size} weights for outputs of size {d.shape[1]}")
        return _out(_pnorm(d * self.weights, self.p), single)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, WeightedNorm)
            and other.p == self.p
            and np.array_equal(other.weights, self.weights)
        )

    def __hash__(self) -> int:
        return hash(("WeightedNorm", self.p, self.weights.tobytes()))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "metric",
            "name": self.name,
            "weights": self.weights.tolist(),
            "p": _p_dict(self.p),
            **self._flags(),
        }


@dataclass(frozen=True, eq=False)
class QuadraticNorm(_Flags):
    """:math:`\\rho(y, y') = \\|y - y'\\|_M = \\sqrt{(y - y')^\\top M (y - y')}` for a symmetric
    positive semidefinite :math:`M` (the incremental Lyapunov function :math:`\\|x - x'\\|_P`
    of :mod:`ddma.methods.incremental_stability`; `girard2007constrained`, Sec. 4.1, eq. (4.1) uses
    :math:`\\sqrt{x^\\top M x}` on the stacked pair, of which this is a special case). A
    metric when :math:`M` is positive definite; a pseudometric (``separating`` False) when it
    is only semidefinite."""

    M: Any
    name: str = field(default="quadratic_norm", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=True, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=True, init=False)

    def __post_init__(self):
        M = np.array(self.M, dtype=float)
        if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.all(np.isfinite(M)):
            raise ValueError("M must be a finite square matrix")
        if not np.allclose(M, M.T, rtol=1e-10, atol=1e-12):
            raise ValueError("M must be symmetric")
        M = (M + M.T) / 2
        lam = np.linalg.eigvalsh(M)
        tol = 1e-12 * max(1.0, float(np.max(np.abs(lam))))
        if lam[0] < -tol:
            raise ValueError("M must be positive semidefinite")
        M.setflags(write=False)
        object.__setattr__(self, "M", M)
        object.__setattr__(self, "separating", bool(lam[0] > tol))
        object.__setattr__(self, "norm_induced", bool(lam[0] > tol))

    def distance(self, a, b):
        """:math:`\\sqrt{(a - b)^\\top M (a - b)}`."""
        d, single = _rows(a, b)
        if d.shape[1] != self.M.shape[0]:
            raise ValueError(f"M is {self.M.shape[0]}x{self.M.shape[0]}, outputs {d.shape[1]}")
        q = np.einsum("ki,ij,kj->k", d, self.M, d)
        return _out(np.sqrt(np.maximum(q, 0.0)), single)

    def __eq__(self, other) -> bool:
        return isinstance(other, QuadraticNorm) and np.array_equal(other.M, self.M)

    def __hash__(self) -> int:
        return hash(("QuadraticNorm", self.M.tobytes()))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "metric", "name": self.name, "M": self.M.tolist(), **self._flags()}


@dataclass(frozen=True, eq=False)
class PullbackMetric(_Flags):
    """:math:`\\rho_G(y, y') = \\rho(G(y), G(y'))`: the distance ``base`` read through the map
    :math:`G` (``map``: a matrix, applied as :math:`G y`, or a callable on rows).

    This is how a precision names its output map: comparing :math:`G \\circ H_c` and
    :math:`G \\circ H_a` in :math:`\\rho` is comparing :math:`H_c` and :math:`H_a` in
    :math:`\\rho_G` **[elementary]**; R-0050, Prop. 5 (new, reviewed) reads a relation in new
    coordinates this way. :math:`\\rho_G` keeps symmetry and the triangle inequality of
    :math:`\\rho`; it separates points only when :math:`G` is injective, so for a matrix with
    fewer independent rows than columns it is a pseudometric **[elementary]**. For a callable,
    say whether it is injective (``injective``, default False: pseudometric)."""

    base: Any
    map: Any
    injective: bool | None = None
    name: str = field(default="pullback", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=False, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=False, init=False)

    def __post_init__(self):
        if not isinstance(self.base, Metric):
            raise TypeError("base must be a distance (ddma.core.Metric)")
        linear = not callable(self.map)
        if linear:
            G = np.array(self.map, dtype=float)
            if G.ndim != 2 or not np.all(np.isfinite(G)):
                raise ValueError("a linear map must be a finite matrix")
            G.setflags(write=False)
            object.__setattr__(self, "map", G)
            inj = bool(np.linalg.matrix_rank(G) == G.shape[1])
        else:
            inj = bool(self.injective)
        object.__setattr__(self, "injective", inj)
        object.__setattr__(self, "symmetric", bool(self.base.symmetric))
        object.__setattr__(self, "triangle", bool(self.base.triangle))
        object.__setattr__(self, "separating", bool(inj and self.base.separating))
        # a norm read through an injective linear map is again a norm [elementary]
        object.__setattr__(self, "norm_induced", bool(linear and inj and self.base.norm_induced))

    def _apply(self, y):
        y = np.asarray(y, dtype=float)
        if callable(self.map):
            return self.map(y)
        return y @ self.map.T

    def distance(self, a, b):
        """:math:`\\rho(G(a), G(b))`."""
        return self.base.distance(self._apply(a), self._apply(b))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); a callable map by its name."""
        m = (
            getattr(self.map, "__name__", type(self.map).__name__)
            if callable(self.map)
            else self.map.tolist()
        )
        return {
            "type": "metric",
            "name": self.name,
            "base": self.base.to_dict(),
            "map": m,
            **self._flags(),
        }


@dataclass(frozen=True)
class DiscreteMetric(_Flags):
    """:math:`\\rho(y, y') = 0` if :math:`y = y'`, else 1: the distance of a finite output set
    (labels, modes, cells). :math:`\\rho \\le \\varepsilon` with :math:`\\varepsilon < 1` is
    equality of outputs **[elementary]**."""

    name: str = field(default="discrete", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=True, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=False, init=False)

    def distance(self, a, b):
        """0 for equal outputs, 1 otherwise; for 2-D arrays, one value per row."""
        A, B = np.asarray(a), np.asarray(b)
        if A.ndim == 2 and B.ndim == 2 and A.shape == B.shape and A.dtype != object:
            return np.any(A != B, axis=1).astype(float)
        return 0.0 if np.array_equal(A, B) else 1.0

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "metric", "name": self.name, **self._flags()}


@dataclass(frozen=True, eq=False)
class ProductMetric(_Flags):
    """A distance on outputs with several parts :math:`y = (y_1, \\dots, y_m)`:
    :math:`\\max_i \\rho_i(y_i, y'_i)` (``combine="max"``) or :math:`\\sum_i \\rho_i(y_i,
    y'_i)` (``"sum"``). Parts are the entries of a tuple, or for a flat vector of size ``dim``
    the slices ``slices`` (one per part). Both combinations of metrics are metrics
    **[elementary]** when the parts are and, for slices, the slices cover every coordinate;
    slices that leave a coordinate out (or no ``dim`` given) give a pseudometric."""

    parts: tuple
    combine: str = "max"
    slices: tuple | None = None
    dim: int | None = None
    name: str = field(default="product", init=False)
    symmetric: bool = field(default=True, init=False)
    separating: bool = field(default=True, init=False)
    triangle: bool = field(default=True, init=False)
    norm_induced: bool = field(default=False, init=False)

    def __post_init__(self):
        parts = tuple(self.parts)
        if not parts or not all(isinstance(m, Metric) for m in parts):
            raise TypeError("parts must be a non-empty sequence of distances")
        if self.combine not in ("max", "sum"):
            raise ValueError("combine must be 'max' or 'sum'")
        object.__setattr__(self, "parts", parts)
        if self.slices is not None:
            sl = tuple(
                s if isinstance(s, slice) else slice(int(s[0]), int(s[1])) for s in self.slices
            )
            if any(
                not isinstance(s.start, (int, np.integer))
                or not isinstance(s.stop, (int, np.integer))
                or s.step not in (None, 1)
                for s in sl
            ):
                raise ValueError("each slice needs an integer start and stop (step 1)")
            if len(sl) != len(parts):
                raise ValueError(f"{len(sl)} slices for {len(parts)} parts")
            object.__setattr__(self, "slices", sl)
        for f in ("symmetric", "separating", "triangle"):
            object.__setattr__(self, f, all(getattr(m, f) for m in parts))
        covers = True
        if self.slices is not None:
            n = None if self.dim is None else int(self.dim)
            used = set()
            for sl in self.slices:
                used.update(range(int(sl.start), int(sl.stop)))
            covers = n is not None and used == set(range(n))
            if not covers:
                object.__setattr__(self, "separating", False)
        object.__setattr__(
            self,
            "norm_induced",
            bool(self.slices is not None and covers and all(m.norm_induced for m in parts)),
        )

    def _split(self, y):
        if self.slices is None:
            if len(y) != len(self.parts):
                raise ValueError(
                    f"an output with {len(y)} parts, the distance has {len(self.parts)}"
                )
            return tuple(y)
        y = np.asarray(y, dtype=float)
        return tuple(y[..., s] for s in self.slices)

    def distance(self, a, b):
        """The parts' distances combined by max or sum."""
        vals = [m.distance(x, z) for m, x, z in zip(self.parts, self._split(a), self._split(b))]
        v = np.asarray(vals, dtype=float)
        r = np.max(v, axis=0) if self.combine == "max" else np.sum(v, axis=0)
        return float(r) if np.ndim(r) == 0 else r

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "metric",
            "name": self.name,
            "combine": self.combine,
            "parts": [m.to_dict() for m in self.parts],
            "slices": None
            if self.slices is None
            else [[int(s.start), int(s.stop)] for s in self.slices],
            "dim": self.dim,
            **self._flags(),
        }


@dataclass(frozen=True, eq=False)
class FunctionMetric(_Flags):
    """Any distance given as a function ``fn(a, b) -> float`` with its properties stated by the
    caller (``symmetric``, ``separating``, ``triangle``; default: a metric). ddma does not
    check the properties: a rule that needs one trusts the declaration."""

    fn: Callable
    label: str = "function"
    symmetric: bool = True
    separating: bool = True
    triangle: bool = True
    norm_induced: bool = False
    name: str = field(default="function", init=False)

    def __post_init__(self):
        if not callable(self.fn):
            raise TypeError("fn must be callable(a, b)")

    def distance(self, a, b):
        """``fn(a, b)``, checked to be non-negative."""
        v = self.fn(a, b)
        if np.any(np.asarray(v, dtype=float) < 0):
            raise ValueError(f"distance {self.label!r} returned a negative value")
        return v

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the function by its label."""
        return {"type": "metric", "name": self.name, "label": self.label, **self._flags()}


def metric(spec) -> Metric:
    """A distance from a short form: a :class:`Metric` is returned as it is; ``"inf"``,
    ``"max"``, ``"2"``, ``"1"`` or a number :math:`p \\ge 1` give the :math:`p`-norm metric;
    ``"discrete"`` the discrete metric."""
    if isinstance(spec, Metric):
        return spec
    if isinstance(spec, str) and spec == "discrete":
        return DiscreteMetric()
    if isinstance(spec, (str, int, float)):
        return NormMetric(spec)
    raise TypeError(f"cannot make a distance from {spec!r}")


def metric_from_dict(d: dict) -> Metric:
    """The distance of a plain-data form (:meth:`to_dict`); a function or a callable map
    cannot be rebuilt from its name and raises ValueError."""
    if d.get("type") != "metric":
        raise ValueError("not a distance")
    name = d["name"]
    if name == "norm":
        return NormMetric(d["p"])
    if name == "weighted_norm":
        return WeightedNorm(d["weights"], d["p"])
    if name == "quadratic_norm":
        return QuadraticNorm(d["M"])
    if name == "discrete":
        return DiscreteMetric()
    if name == "pullback":
        if isinstance(d["map"], str):
            raise ValueError("a pullback through a function cannot be rebuilt from its name")
        return PullbackMetric(metric_from_dict(d["base"]), d["map"])
    if name == "product":
        return ProductMetric(
            tuple(metric_from_dict(p) for p in d["parts"]),
            d["combine"],
            d.get("slices"),
            d.get("dim"),
        )
    raise ValueError(f"cannot rebuild distance {name!r} from plain data")


# ----------------------------------------------------------------------------- values


@dataclass(frozen=True, eq=False)
class ErrorRange:
    """The deviation :math:`H_c(x_c) - H_a(x_a)` (concrete minus abstract, per output) lies in
    :math:`[e^-, e^+]` (``lo``, ``hi``; vectors, or scalars for one output).

    A bound may be infinite (one-sided: :math:`e^- = -\\infty` gives the ordered condition
    :math:`H_c(x_c) \\le H_a(x_a) + e^+` of Saoud et al. 2026, Def. 3), but each interval must
    be non-empty with :math:`e^- < +\\infty` and :math:`e^+ > -\\infty`. The range need not
    contain 0 (a reduced model whose output is always below the plant's)."""

    lo: Any
    hi: Any

    def __post_init__(self):
        lo = np.array(self.lo, dtype=float).reshape(-1)
        hi = np.array(self.hi, dtype=float).reshape(-1)
        if lo.shape != hi.shape or lo.size == 0:
            raise ValueError("lo and hi must have one non-empty shape")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("an error range has no NaN bounds")
        if np.any(lo > hi) or np.any(lo == np.inf) or np.any(hi == -np.inf):
            raise ValueError("each interval [lo_i, hi_i] must be non-empty with finite inner ends")
        lo.setflags(write=False)
        hi.setflags(write=False)
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def size(self) -> int:
        """Number of outputs."""
        return int(self.lo.size)

    @property
    def radius(self) -> np.ndarray:
        """:math:`\\max(|e^-_i|, |e^+_i|)`: the smallest symmetric bound that contains the range
        (cruder; for summaries)."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    @property
    def exact(self) -> bool:
        """True when the range is :math:`\\{0\\}`."""
        return bool(np.all(self.lo == 0) and np.all(self.hi == 0))

    def contains(self, deviation) -> bool:
        """True when ``deviation`` (concrete minus abstract output) lies in the range."""
        d = np.asarray(deviation, dtype=float).reshape(-1)
        if d.shape != self.lo.shape:
            raise ValueError(f"the range has {self.lo.size} outputs, the deviation {d.size}")
        return bool(np.all(self.lo <= d) and np.all(d <= self.hi))

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, ErrorRange)
            and np.array_equal(other.lo, self.lo)
            and np.array_equal(other.hi, self.hi)
        )

    def __hash__(self) -> int:
        return hash(("ErrorRange", self.lo.tobytes(), self.hi.tobytes()))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); infinite bounds as the strings ``"inf"`` /
        ``"-inf"`` so that the form is valid JSON."""

        def enc(v):
            return [("inf" if x > 0 else "-inf") if np.isinf(x) else float(x) for x in v]

        return {"type": "error_range", "lo": enc(self.lo), "hi": enc(self.hi)}


def _value(v):
    """A checked precision value: a float, a read-only vector or an :class:`ErrorRange`."""
    if isinstance(v, ErrorRange):
        return v
    if isinstance(v, PerStep):
        raise ValueError("a per-step value cannot contain per-step values")
    e = np.array(v, dtype=float)
    if np.any(e < 0) or not np.all(np.isfinite(e)):
        raise ValueError("epsilon must be finite and non-negative")
    if e.ndim == 0:
        return float(e)
    if e.ndim != 1:
        raise ValueError("a vector precision is one-dimensional")
    e.setflags(write=False)
    return e


def value_to_dict(v):
    """Plain-data form of one precision value."""
    if isinstance(v, ErrorRange):
        return v.to_dict()
    e = np.asarray(v, dtype=float)
    return float(e) if e.ndim == 0 else e.tolist()


def value_exact(v) -> bool:
    """True when a precision value means equal outputs."""
    if isinstance(v, ErrorRange):
        return v.exact
    return bool(np.all(np.asarray(v) == 0))


@dataclass(frozen=True, eq=False)
class PerStep:
    """One precision value per step :math:`k = 0, 1, \\dots, N` (``values``; each a scalar, a
    vector or an :class:`ErrorRange`), for a relation between systems that carry a step
    counter and stop at the horizon :math:`N` = ``horizon`` (:func:`ddma.core.with_step_counter`).

    Stored as computed, one entry per step; a rule (a formula in :math:`k`) can be added as
    another class with the same :meth:`at` later."""

    values: tuple

    def __post_init__(self):
        vals = tuple(_value(v) for v in self.values)
        if not vals:
            raise ValueError("a per-step precision needs at least the value at step 0")
        kinds = {type(v) for v in vals}
        if len(kinds) != 1:
            raise ValueError("all steps must have the same kind of value")
        sizes = {v.size if isinstance(v, ErrorRange) else np.size(v) for v in vals}
        if len(sizes) != 1:
            raise ValueError("all steps must have one output size")
        object.__setattr__(self, "values", vals)

    @property
    def horizon(self) -> int:
        """The last step :math:`N` with a value."""
        return len(self.values) - 1

    def at(self, k: int):
        """The value at step ``k`` (``0 <= k <= horizon``)."""
        k = int(k)
        if not 0 <= k <= self.horizon:
            raise ValueError(f"step {k} is outside 0..{self.horizon}")
        return self.values[k]

    @property
    def exact(self) -> bool:
        """True when every step's value means equal outputs."""
        return all(value_exact(v) for v in self.values)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "per_step", "values": [value_to_dict(v) for v in self.values]}


def value_from_dict(d):
    """The precision value of a plain-data form (inverse of the ``to_dict`` forms)."""
    if isinstance(d, dict):
        if d.get("type") == "error_range":

            def dec(v):
                return [float(x) for x in v]

            return ErrorRange(dec(d["lo"]), dec(d["hi"]))
        if d.get("type") == "per_step":
            return PerStep(tuple(value_from_dict(v) for v in d["values"]))
        if d.get("type") == "timed_error":
            from .delays import TimedError, TimeTolerance

            t = d["time"]
            return TimedError(value_from_dict(d["value"]), TimeTolerance(t["early"], t["late"]))
        raise ValueError(f"unknown precision value {d.get('type')!r}")
    return d
