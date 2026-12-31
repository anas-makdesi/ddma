"""Symbolic models of incrementally stable time-delay systems (Pola, Pepe, Di Benedetto and
Tabuada 2010).

Catalogue #60 of ddma's abstraction plan (wave 10). The state of

.. math:: \\dot x(t) = f\\big(x(t), x(t - d_1), \\dots, x(t - d_p), u(t - r)\\big)

is not the point :math:`x(t)` but the piece of trajectory :math:`x_t : [-\\Delta, 0] \\to
\\mathbb R^n`, :math:`x_t(s) = x(t + s)`, :math:`\\Delta = \\max_i d_i` (a **history**). The
symbolic states are splines: a history is read at :math:`N + 2` equally spaced times, each
value is rounded to a lattice, and the points are joined by straight lines
(:class:`Splines`). When the system forgets its initial history, the error made by this
rounding is forgotten too, and the finite model is approximately bisimilar to the sampled
system (theory register R-0151).

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`\\|\\xi\\| = \\max_s \\max_i |\\xi_i(s)| / s_i`: the distance on histories, the
  maximum norm for the scale :math:`s = 1` (source: :math:`\\|\\cdot\\|_\\infty`);
- :math:`\\tau`: sampling period; :math:`\\varepsilon`: precision; :math:`\\theta`: half the
  lattice step of the spline values, :math:`N` the number of inner nodes,
  :math:`h = \\Delta / (N + 1)`; :math:`\\omega`: input quantisation (source:
  :math:`\\lambda_{\\mathcal U}`);
- :math:`\\beta(\\rho, t)`, :math:`\\gamma(\\rho)`: the incremental stability bounds
  :math:`\\|x_t(\\xi, u) - x_t(\\xi', u')\\| \\le \\beta(\\|\\xi - \\xi'\\|, t) +
  \\gamma(\\|u - u'\\|)` (source: :math:`\\delta`-ISS);
- :math:`M`: a bound on :math:`|\\ddot x|` over the last :math:`\\Delta` of a period.

The result (`pola2010symbolic`, read as arXiv:0903.0361v3)
----------------------------------------------------------

The spline nearest to a history with :math:`|\\ddot x| \\le M` is within :math:`\\Lambda(N,
\\theta, M) = h^2 M / 8 + (N + 2)\\theta` of it, and if

.. math:: \\beta(\\varepsilon, \\tau) + \\gamma(\\omega) + \\Lambda(N, \\theta, M) \\le
   \\varepsilon, \\qquad \\tau > 2 \\Delta,

the sampled system and the symbolic model are :math:`\\varepsilon`-bisimilar with the relation
:math:`\\{(x, q) : \\|x - q\\| \\le \\varepsilon\\}`. ddma builds the model of the source's
algorithm: only the splines reached from the initial history, one successor per input.

What differs from the source (proofs on the R-0151 page)
--------------------------------------------------------

- **Explicit stability bounds** (:func:`halanay_certificate`). The source assumes
  :math:`\\beta, \\gamma` or a Lyapunov-Krasovskii functional and constructs neither. Here they
  come from interval bounds on the Jacobians, the knowledge of Anas Makdesi's
  bounded-derivative methods: with :math:`a_i` the row-wise decay of the undelayed part,
  :math:`b_i` the size of the delayed part and :math:`c_i` that of the input,
  :math:`a_i > b_i` gives :math:`\\beta(\\rho, t) = \\rho\\, e^{-\\lambda \\max(t - \\Delta, 0)}`,
  :math:`\\lambda = a_i - b_i e^{\\lambda \\Delta}` (smallest over :math:`i`), and
  :math:`\\gamma(\\rho) = \\max_i \\frac{c_i}{a_i - b_i}\\rho` (Halanay's inequality with an
  input, `xie2021scalability` Lemma 2, applied row by row).
- **Rounding costs** :math:`\\theta`, not :math:`(N + 2)\\theta`: the splines sum to one
  (``spline_bound="partition"``, the default; ``"source"`` keeps the printed bound).
- **States.** The source takes splines of *reachable* histories as states; its proof then uses
  that the successor of a spline is reachable, which is false in general (Theorem 5.2 has a
  counterexample, R-0151 item 6). The model here
  contains every successor by construction, as in the source's algorithm.
- **Unknown, time-varying delays** in ``delay_ranges``: the model uses the middle of each range,
  and the difference is paid in the precision. The system with unknown delays is treated with
  delay labels in `pola2015symbolic`; the version without labels is ddma's.

An input delay :math:`r` only shifts the labels: the input applied on :math:`[k\\tau,
(k+1)\\tau]` is the one issued :math:`r` earlier. With :math:`r > 0` a controller must run
ahead on the symbolic model (which is deterministic); feedback from the state at
:math:`k\\tau` comes too late.

Histories are stored by their values on a mesh that refines the spline nodes, flattened to one
row, so that ddma's core (relations, controllers with memory, finite games) works on them as on
any other state. Status of every guarantee: ``new_unproven`` (it rests on the steps above).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import Box, Citation, DiscreteTime, DiscreteTimeSystem, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds
from ..core.relation.metrics import WeightedNorm
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from ..core.system.timedomain import SampledFrom

__all__ = [
    "DelaySystem",
    "HalanayCertificate",
    "halanay_certificate",
    "halanay_rate",
    "Splines",
    "spline_error",
    "cover_inputs",
    "source_input_lattice",
    "DelaySymbolicModel",
    "build_delay_symbolic_model",
]

SOURCE = "pola2010symbolic"


# ------------------------------------------------------------------------------ system


@dataclass(frozen=True, eq=False)
class DelaySystem:
    """:math:`\\dot x(t) = f(x(t), x(t - d_1), \\dots, x(t - d_p), u(t - r))`.

    - ``rhs(x, xd, u)``: rows ``x`` (k, n), ``xd`` (k, p, n) with ``xd[:, i]`` the state
      :math:`d_i` earlier, ``u`` (k, m); returns (k, n);
    - ``delays`` (p,): the positive delays; ``input_set``: the box of input values;
    - ``delay_ranges`` (p, 2), optional: the delays are unknown and may change with time inside
      these ranges; ``delays`` then defaults to the middles;
    - ``input_delay``: :math:`r \\ge 0`.

    Distributed delays (allowed by the source) are not covered."""

    rhs: Callable
    n_x: int
    input_set: Box
    delays: Any = None
    delay_ranges: Any = None
    input_delay: float = 0.0
    name: str = "delay system"

    def __post_init__(self):
        rg = self.delay_ranges
        if rg is not None:
            rg = np.asarray(rg, float).reshape(-1, 2)
            if np.any(rg[:, 0] <= 0) or np.any(rg[:, 1] < rg[:, 0]):
                raise ValueError("delay_ranges needs rows 0 < lowest <= highest")
        d = self.delays if self.delays is not None else (None if rg is None else rg.mean(axis=1))
        if d is None:
            raise ValueError("give delays or delay_ranges")
        d = np.asarray(d, float).reshape(-1)
        if d.size == 0 or np.any(~(d > 0)) or not np.all(np.isfinite(d)):
            raise ValueError("delays must be positive (a system without delay: use "
                             "ddma.methods.incremental_stability)")  # fmt: skip
        if rg is not None and (len(rg) != len(d) or np.any(d < rg[:, 0]) or np.any(d > rg[:, 1])):
            raise ValueError("each delay must lie in its range")
        if self.input_delay < 0:
            raise ValueError("input_delay must be nonnegative")
        object.__setattr__(self, "delays", d)
        object.__setattr__(self, "delay_ranges", rg)

    @property
    def horizon(self) -> float:
        """:math:`\\Delta`: the length of a history (the largest possible delay)."""
        return float(self.delays.max() if self.delay_ranges is None else self.delay_ranges.max())

    @property
    def delay_error(self) -> np.ndarray:
        """(p,) largest distance between the nominal and the true delay."""
        if self.delay_ranges is None:
            return np.zeros(len(self.delays))
        return np.max(np.abs(self.delay_ranges - self.delays[:, None]), axis=1)

    def flow(self, histories, u, tau: float, *, dt: float | None = None, delays=None,
             t0: float = 0.0) -> np.ndarray:  # fmt: skip
        """Histories after one period: ``histories`` (k, K+1, n) are values on the uniform mesh
        of :math:`[-\\Delta, 0]`, joined by straight lines; ``u`` (k, m) or (m,) is held.
        Classical Runge-Kutta by the method of steps with cubic Hermite interpolation; step at
        most ``dt`` (default :math:`\\tau / 200`) and at most the smallest delay. ``delays``:
        None (nominal), (p,) values, or a function of time for time-varying delays (then ``t0``
        is the time at the start of the period and ``delay_ranges`` must hold its values).
        Numerical: the error is not certified."""
        H = np.asarray(histories, float)
        k, K, n = H.shape[0], H.shape[1] - 1, H.shape[2]
        U = np.broadcast_to(np.asarray(u, float), (k, len(self.input_set.lo)))
        D, tau = self.horizon, float(tau)
        if tau < D * (1 - 1e-12):
            raise ValueError("the period must be at least the largest delay")
        if callable(delays):
            if self.delay_ranges is None:
                raise ValueError("time-varying delays need delay_ranges")
            lo, hi = self.delay_ranges.T

            def lag(t):
                d = np.asarray(delays(t0 + t), float).reshape(-1)
                if np.any(d < lo - 1e-12) or np.any(d > hi + 1e-12):
                    raise ValueError(f"delay {d} at time {t0 + t:g} is outside delay_ranges")
                return d

            smallest = float(lo.min())
        else:
            fixed = self.delays if delays is None else np.asarray(delays, float).reshape(-1)
            if fixed.shape != self.delays.shape or np.any(fixed <= 0) or fixed.max() > D + 1e-12:
                raise ValueError("delays must be positive and at most the history length")
            smallest = float(fixed.min())

            def lag(t):
                return fixed

        step = min(tau / 200 if dt is None else float(dt), smallest)
        head = max(tau - D, 0.0)
        n1 = int(np.ceil(head / step - 1e-9)) if head > 1e-12 * tau else 0
        sub = int(np.ceil(D / K / step - 1e-9))
        t = np.concatenate(
            [np.linspace(0, head, n1 + 1)[:-1], head + np.linspace(0, D, K * sub + 1)]
        )
        Y, F = np.empty((len(t), k, n)), np.empty((len(t), k, n))
        Y[0] = H[:, -1]

        def past(s, j):
            """x(s) for s <= t[j], where the solution is known up to node j."""
            if s <= 0:
                q = np.clip((s + D) / D * K, 0, K)
                i = min(int(q), K - 1)
                return H[:, i] + (q - i) * (H[:, i + 1] - H[:, i])
            i = min(int(np.searchsorted(t, s, side="right")) - 1, j - 1)
            w = t[i + 1] - t[i]
            z = min((s - t[i]) / w, 1.0)
            return (
                (1 + 2 * z) * (1 - z) ** 2 * Y[i] + z * (1 - z) ** 2 * w * F[i]
                + z * z * (3 - 2 * z) * Y[i + 1] + z * z * (z - 1) * w * F[i + 1]
            )  # fmt: skip

        def f(s, x, j):
            xd = np.stack([past(s - d, j) for d in lag(s)], axis=1)
            return np.asarray(self.rhs(x, xd, U), float).reshape(k, n)

        for j in range(len(t) - 1):
            w, y = t[j + 1] - t[j], Y[j]
            k1 = F[j] = f(t[j], y, j)
            k2 = f(t[j] + w / 2, y + w / 2 * k1, j)
            k3 = f(t[j] + w / 2, y + w / 2 * k2, j)
            k4 = f(t[j + 1], y + w * k3, j)
            Y[j + 1] = y + w / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            F[j + 1] = 0.0  # set at the next step; `past` never reads it before
        return np.swapaxes(Y[len(t) - 1 - K * sub :: sub], 0, 1)


# ------------------------------------------------------------------------- stability


def halanay_rate(a: float, b: float, delay: float) -> float:
    """The :math:`\\lambda > 0` with :math:`\\lambda = a - b\\, e^{\\lambda\\, delay}` for
    :math:`a > b \\ge 0`, rounded down (bisection; the returned value satisfies
    :math:`\\lambda \\le a - b e^{\\lambda\\, delay}` in floating point)."""
    if not (a > b >= 0):
        raise ValueError("Halanay's inequality needs a > b >= 0")
    lo, hi = 0.0, float(a)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= a - b * np.exp(min(mid * delay, 700.0)):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass(frozen=True, eq=False)
class HalanayCertificate:
    """Explicit incremental stability bounds of a :class:`DelaySystem`
    (:func:`halanay_certificate`), in the norm with ``scale`` :math:`s`.

    ``a``, ``b``, ``c`` (n,): row-wise decay, delayed and input coefficients;
    ``b_each`` (p, n): the share of each delay; ``size`` (n,): row sums of all state
    Jacobians in absolute value; ``rate`` :math:`\\lambda`; ``horizon`` :math:`\\Delta`;
    ``offset`` (n,): :math:`|f(0, 0, \\bar u)| / s` with :math:`\\bar u` the centre of the
    input set; ``region``: the Jacobian bounds hold for all states with norm at most this
    number (``inf``: everywhere)."""

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    b_each: np.ndarray
    size: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    input_scale: np.ndarray
    rate: float
    horizon: float
    region: float = np.inf

    def beta(self, r, t):
        """:math:`\\beta(r, t) = r\\, e^{-\\lambda \\max(t - \\Delta, 0)}`."""
        return np.asarray(r, float) * np.exp(
            -self.rate * np.maximum(np.asarray(t) - self.horizon, 0)
        )

    def gain(self, forcing) -> float:
        """:math:`\\max_i g_i / (a_i - b_i)`: what a disturbance of row sizes ``forcing``
        :math:`g` adds to the distance at any time."""
        return float(np.max(np.broadcast_to(forcing, self.a.shape) / (self.a - self.b)))

    def gamma(self, r: float) -> float:
        """:math:`\\gamma(r) = \\max_i c_i r / (a_i - b_i)`."""
        return self.gain(self.c * float(r))


def halanay_certificate(
    system: DelaySystem, jx, jd, ju, *, scale=None, input_scale=None, region: float = np.inf
) -> HalanayCertificate:
    """Incremental stability of ``system`` from interval bounds on its Jacobians.

    ``jx = (lo, hi)`` (n, n): :math:`\\partial f / \\partial x(t)`; ``jd = (lo, hi)`` (p, n, n):
    :math:`\\partial f / \\partial x(t - d_i)`; ``ju = (lo, hi)`` (n, m). The caller states the
    bounds, for states of norm at most ``region`` and inputs in the input set.
    With :math:`|J|` the entrywise largest absolute value, :math:`s` the ``scale``,
    :math:`a_i = -\\overline J_{x,ii} - \\sum_{j \\ne i} |J_{x,ij}| s_j / s_i`,
    :math:`b_i = \\sum_{k, j} |J_{d_k,ij}| s_j / s_i`. Raises ValueError unless every
    :math:`a_i > b_i`. The bounds hold for any delays up to :math:`\\Delta`, also varying
    ones. Proof: R-0151, item 1."""
    n, m, p = system.n_x, len(system.input_set.lo), len(system.delays)

    def pair(J, shape, name):
        lo, hi = (np.asarray(v, float).reshape(shape) for v in J)
        if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError(f"{name} needs finite bounds lo <= hi")
        return hi, np.maximum(np.abs(lo), np.abs(hi))

    hi, Ax = pair(jx, (n, n), "jx")
    _, Ad = pair(jd, (p, n, n), "jd")
    _, Au = pair(ju, (n, m), "ju")
    s = np.ones(n) if scale is None else np.asarray(scale, float).reshape(n)
    v = np.ones(m) if input_scale is None else np.asarray(input_scale, float).reshape(m)
    if np.any(s <= 0) or np.any(v <= 0):
        raise ValueError("scales must be positive")
    off = Ax * s / s[:, None]
    a = -np.diag(hi) - (off.sum(axis=1) - np.diag(off))
    b_each = (Ad * s / s[:, None]).sum(axis=2)
    b = b_each.sum(axis=0)
    if np.any(a <= b):
        raise ValueError(f"no decay: a = {a} must exceed b = {b} in every row (try a scale)")
    f0 = np.asarray(
        system.rhs(
            np.zeros((1, n)),
            np.zeros((1, p, n)),
            (system.input_set.lo + system.input_set.hi)[None] / 2,
        ),
        float,
    ).reshape(n)
    D = system.horizon
    return HalanayCertificate(
        a, b, (Au * v).sum(axis=1) / s, b_each, off.sum(axis=1) + b, np.abs(f0) / s, s, v,
        min(halanay_rate(x, y, D) for x, y in zip(a, b)), D, float(region),
    )  # fmt: skip


# --------------------------------------------------------------------------- splines


def spline_error(h: float, N: int, theta: float, M: float, bound: str = "partition") -> float:
    """Distance between a history with :math:`|\\ddot x| \\le M` and its rounded spline:
    :math:`h^2 M / 8 + \\theta` (``"partition"``: the hat functions are nonnegative and sum to
    one) or the source's :math:`\\Lambda = h^2 M / 8 + (N + 2)\\theta` (``"source"``)."""
    if bound not in ("partition", "source"):
        raise ValueError("bound must be 'partition' or 'source'")
    return h * h * M / 8 + (theta if bound == "partition" else (N + 2) * theta)


@dataclass(frozen=True, eq=False)
class Splines:
    """Piecewise linear histories on :math:`[-\\Delta, 0]` with ``N`` inner nodes and node
    values on the lattice :math:`2\\theta s\\,\\mathbb Z^n` (`pola2010symbolic`, Sec. 5), stored on
    a mesh with ``refine`` intervals per piece."""

    horizon: float
    N: int
    theta: float
    scale: np.ndarray
    refine: int = 1
    _weights: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.N < 0 or not self.theta > 0 or self.refine < 1:
            raise ValueError("need N >= 0, theta > 0 and refine >= 1")
        object.__setattr__(self, "scale", np.asarray(self.scale, float).reshape(-1))
        z = np.arange(self.mesh_size) / self.refine
        W = np.maximum(1 - np.abs(z[:, None] - np.arange(self.N + 2)), 0)
        object.__setattr__(self, "_weights", W)

    @property
    def h(self) -> float:
        """Node spacing :math:`\\Delta / (N + 1)`."""
        return self.horizon / (self.N + 1)

    @property
    def mesh_size(self) -> int:
        """Number of mesh points of a stored history."""
        return (self.N + 1) * self.refine + 1

    @property
    def times(self) -> np.ndarray:
        """The mesh in :math:`[-\\Delta, 0]`."""
        return np.linspace(-self.horizon, 0, self.mesh_size)

    def round(self, histories) -> np.ndarray:
        """Lattice indices ``(k, (N+2) n)`` of the spline nearest to each history (k, K+1, n)."""
        v = np.asarray(histories, float)[:, :: self.refine] / (2 * self.theta * self.scale)
        if not np.all(np.abs(v) < 2.0**53):
            raise ValueError("a value is too large for the lattice (unstable solution? reduce dt)")
        return np.rint(v).astype(np.int64).reshape(len(v), -1)

    def values(self, idx) -> np.ndarray:
        """The histories (k, K+1, n) of the splines with lattice indices ``idx``."""
        idx = np.asarray(idx)
        nodes = idx.reshape(len(idx), self.N + 2, -1) * (2 * self.theta * self.scale)
        return np.einsum("ts,ksn->ktn", self._weights, nodes)


# ---------------------------------------------------------------------------- inputs


def _input_scale(U, omega, input_scale):
    if not (0 < omega < np.inf):
        raise ValueError("omega must be positive and finite")
    m = len(U.lo)
    s = np.ones(m) if input_scale is None else np.asarray(input_scale, float).reshape(-1)
    if len(s) != m or not np.all(s > 0):
        raise ValueError(f"input_scale needs {m} positive entries")
    return s


def cover_inputs(U: Box, omega: float, input_scale=None) -> tuple[np.ndarray, float]:
    """``(points, radius)``: a grid in the box ``U`` with every input within ``radius`` <=
    ``omega`` of a point (scaled maximum norm)."""
    s = _input_scale(U, omega, input_scale)
    axes, radius = [], 0.0
    for lo, hi, v in zip(U.lo, U.hi, s):
        k = max(int(np.ceil((hi - lo) / (2 * omega * v) - 1e-9)), 1)
        half = (hi - lo) / (2 * k)
        axes.append(lo + half * (2 * np.arange(k) + 1))
        radius = max(radius, half / v)
    G = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in G], axis=1), float(radius)


def source_input_lattice(U: Box, omega: float, input_scale=None) -> tuple[np.ndarray, float]:
    """``(points, radius)``: the source's :math:`[U]_{2\\omega}`, the multiples of
    :math:`2\\omega` inside ``U``, with the distance from which they really cover ``U``. The
    source states ``omega``; it is larger when an end of ``U`` is more than ``omega`` from the
    last multiple (:math:`U = [0, 1]`, :math:`\\omega = 0.3`: points 0, 0.6, radius 0.4). With
    ``input_scale`` the multiples and the radius are in units of the scale, as in
    :func:`cover_inputs`."""
    s = _input_scale(U, omega, input_scale)
    axes, radius = [], 0.0
    for lo, hi, v in zip(U.lo, U.hi, 2 * omega * s):
        ks = np.arange(np.ceil(lo / v - 1e-9), np.floor(hi / v + 1e-9) + 1)
        if not len(ks):
            raise ValueError("no multiple of 2 omega in the input set")
        x = np.clip(ks * v, lo, hi)
        axes.append(x)
        gap = max(x[0] - lo, hi - x[-1]) * 2 * omega / v
        radius = max(radius, gap, omega if len(x) > 1 else 0.0)
    G = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in G], axis=1), float(radius)


# ----------------------------------------------------------------------------- model


@dataclass(eq=False)
class DelaySymbolicModel:
    """The finite symbolic model (:func:`build_delay_symbolic_model`).

    ``index`` (S, (N+2) n): lattice indices of the reached splines, state 0 the one of the
    initial history; ``inputs`` (k, m); ``successor`` (S, k). ``eps`` and the terms of the
    precision condition: ``contraction`` (:math:`\\beta(1, \\tau)`), ``input_error``
    (:math:`\\gamma(\\omega)`), ``delay_error``, ``rounding`` (:math:`\\Lambda`), ``flow_error``;
    ``state_bound`` :math:`B_0` (norm of every symbolic state), ``speed_bound`` and
    ``curvature_bound`` (:math:`M`)."""

    system: DelaySystem
    certificate: HalanayCertificate
    splines: Splines
    tau: float
    index: np.ndarray
    inputs: np.ndarray
    successor: np.ndarray
    omega: float | None
    eps: float
    contraction: float
    input_error: float
    delay_error: float
    rounding: float
    flow_error: float
    flow_error_estimated: bool
    state_bound: float
    speed_bound: float
    curvature_bound: float
    spline_bound: str = "partition"
    dt: float | None = None
    initial_given: bool = False

    @property
    def n_states(self) -> int:
        """Number of symbolic states (reached splines)."""
        return len(self.index)

    @property
    def n_inputs(self) -> int:
        """Number of symbolic inputs."""
        return len(self.inputs)

    @property
    def points(self) -> np.ndarray:
        """``(S, (K+1) n)``: the splines on the mesh, one flat row per state."""
        return self.splines.values(self.index).reshape(self.n_states, -1)

    def least_eps(self) -> float:
        """The smallest precision the parameters allow."""
        t = self.input_error + self.delay_error + self.rounding + self.flow_error
        return t / (1 - self.contraction)

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model as the shared finite contract (``successor_sets`` has no effect: one
        successor per pair)."""
        return DeterministicTransitions(self.successor)

    def history(self, fn: Callable) -> np.ndarray:
        """The flat mesh row of a history given as a function of :math:`s \\in [-\\Delta, 0]`."""
        return _history(fn, self.splines.times, self.system.n_x).reshape(-1)

    def history_box(self, box: Box) -> Box:
        """The histories that stay in the state box ``box`` at every mesh time, as a box of
        flat rows (for :func:`ddma.core.label_balls`)."""
        K = self.splines.mesh_size
        return Box(np.tile(box.lo, K), np.tile(box.hi, K))

    def step(self, x, u, w=None) -> np.ndarray:
        """One period of the concrete system from flat rows ``x`` with inputs ``u``; ``w``:
        rows of deviations from the nominal delays, held over the period (None: zero)."""
        x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
        K, n = self.splines.mesh_size, self.system.n_x
        u = np.broadcast_to(u, (len(x), u.shape[1]))
        if self.system.delay_ranges is None or w is None or np.size(w) == 0:
            W = np.broadcast_to(self.system.delays, (len(x), len(self.system.delays)))
        else:
            W = self.system.delays + np.atleast_2d(np.asarray(w, float))
            W = np.broadcast_to(W, (len(x), len(self.system.delays)))
        out = np.empty_like(x)
        rows, inv = np.unique(W, axis=0, return_inverse=True)
        for i, d in enumerate(rows):
            m = np.asarray(inv).reshape(-1) == i
            y = self.system.flow(x[m].reshape(-1, K, n), u[m], self.tau, dt=self.dt, delays=d)
            out[m] = y.reshape(len(y), -1)
        return out

    def sampled_system(self) -> DiscreteTimeSystem:
        """The sampled concrete system as a core record (the input of a step is the one that
        *arrives* in that period, issued ``input_delay`` earlier): states are the piecewise linear
        histories on the mesh with norm at most :math:`B_0 + \\varepsilon`. The deviations of
        unknown delays are its disturbance, held over a period (the guarantee also covers
        delays that vary within a period)."""
        r = np.tile(self.certificate.scale, self.splines.mesh_size)
        r = r * (self.state_bound + self.eps)
        rg = self.system.delay_ranges
        if rg is not None:
            rg = rg - self.system.delays[:, None]
        return DiscreteTimeSystem(
            lambda x, u, w: self.step(x, u, w),
            Box(-r, r),
            self.system.input_set,
            disturbance=None if rg is None else Box(rg[:, 0], rg[:, 1]),
            time=DiscreteTime(
                period=self.tau,
                sampled_from=SampledFrom(
                    "numerical",
                    "method of steps, classical Runge-Kutta",
                    disturbance="none" if rg is None else "constant",
                ),
            ),
            name=self.system.name,
        )

    def relation(self) -> Relation:
        """:math:`\\{(x, q) : \\|x - q\\| \\le \\varepsilon\\}` as an approximate alternating
        simulation, symbolic model on the left, same input on both sides; two-sided (the
        source's bisimulation) when the inputs cover the input set (``omega``) and the delays
        are known."""
        s = np.tile(self.certificate.scale, self.splines.mesh_size)
        match = Distance("inf") if np.all(s == 1) else Distance(metric=WeightedNorm(1 / s))
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=match,
            precision=Precision(float(self.eps)),
            witness=BallWitness(self.points, self.eps, norm="inf", scale=s),
            interface=InputPoints(self.inputs),
            two_sided=self.omega is not None and self.system.delay_ranges is None,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0151)."""
        c = self.certificate
        where = "everywhere" if np.isinf(c.region) else f"for norms up to {c.region:g}"
        a = [
            Assumption(
                "jacobian_bounds",
                f"the Jacobians of f lie in the given interval matrices {where}",
                certified=False,
            ),
            Assumption(
                "halanay",
                f"a_i > b_i in every row; rate {c.rate:.6g}, history length {c.horizon:g}",
            ),
            Assumption(
                "precision",
                f"eps = {self.eps:.6g} >= {self.least_eps():.6g} (contraction "
                f"{self.contraction:.3g}, input {self.input_error:.3g}, delay "
                f"{self.delay_error:.3g}, rounding {self.rounding:.3g}, flow "
                f"{self.flow_error:.3g})",
            ),
            Assumption(
                "flow_error",
                f"the numerical solution is within {self.flow_error:.3g} of the true one"
                + (" (estimated by halving the step)" if self.flow_error_estimated else ""),
                certified=False,
            ),
            Assumption(
                "mesh",
                "a concrete history is compared with a spline at the mesh times only, and "
                "the checks are done in floating point",
                certified=False,
            ),
        ]
        if self.system.input_delay > 0:
            a.append(
                Assumption(
                    "input_delay",
                    f"the input of a period is issued {self.system.input_delay:g} before the "
                    "period starts; a controller that picks it from the state at the start of "
                    "the period comes too late",
                    certified=False,
                )
            )
        if self.initial_given:
            a.append(
                Assumption(
                    "initial_history",
                    "the initial history was compared with its spline at 2001 times",
                    certified=False,
                )
            )
        if self.omega is not None:
            a.append(Assumption("input_lattice", f"the inputs cover the input set within "
                                f"{self.omega:g}", certified=False))  # fmt: skip
        if self.system.delay_ranges is not None:
            a.append(Assumption("delay_ranges", "every delay stays in its range at all times",
                                certified=False))  # fmt: skip
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(a),
            sources=(
                Citation(SOURCE, "Thm. 5.2, 5.6, Prop. 5.3, Alg. 1 (arXiv v3)"),
                Citation("xie2021scalability", "Lemma 2 (arXiv v3)"),
            ),
            results=("R-0151",),
            status="new_unproven",
            note="symbolic model of an incrementally stable time-delay system; explicit "
            "stability bounds, the rounding bound, the state set and unknown delays are ddma's "
            "[elementary] steps (R-0151)",
        )

    def as_abstraction(self, system=None):
        """The record view (:func:`ddma.core.guarantee._views.lattice_as_abstraction`) from
        ``system`` (default :meth:`sampled_system`) to this model. Nothing is recomputed."""
        from ..core.guarantee._views import lattice_as_abstraction

        return lattice_as_abstraction(
            self, self.sampled_system() if system is None else system,
            points=self.points, inputs=self.inputs, name="ddma.time_delay",
            parameters={"eps": float(self.eps), "tau": float(self.tau),
                        "N": int(self.splines.N), "theta": float(self.splines.theta),
                        "n_points": int(self.n_states), "n_inputs": int(self.n_inputs)},
        )  # fmt: skip


def _history(fn, times, n):
    v = np.array([np.asarray(fn(s), float).reshape(-1) for s in times])
    if v.shape != (len(times), n):
        raise ValueError(f"a history must return {n} values")
    if not np.all(np.isfinite(v)):
        raise ValueError("a history must have finite values")
    return v


def _estimate_flow_error(system, splines, index, inputs, tau, dt, rng, n=64):
    """Ten times the largest change when the step is halved, on random (state, input) pairs. An
    estimate: the factor 10 is a habit, not a bound."""
    q = index[rng.integers(len(index), size=n)]
    u = inputs[rng.integers(len(inputs), size=n)]
    H = splines.values(q)
    # the step that `flow` takes; halving a longer one would compare a run with itself
    dt = min(tau / 200 if dt is None else float(dt), float(system.delays.min()))
    d = system.flow(H, u, tau, dt=dt) - system.flow(H, u, tau, dt=dt / 2)
    return 10 * float(np.max(np.abs(d) / splines.scale))


def build_delay_symbolic_model(
    system: DelaySystem,
    certificate: HalanayCertificate,
    tau: float,
    inputs,
    *,
    N: int,
    theta: float,
    omega: float | None = None,
    eps: float | None = None,
    initial: Callable | None = None,
    spline_bound: str = "partition",
    refine: int = 1,
    dt: float | None = None,
    flow_error: float | None = None,
    max_states: int = 200_000,
    batch: int = 4096,
) -> DelaySymbolicModel:
    """The symbolic model of `pola2010symbolic`, Algorithm 1: starting from the spline of the
    initial history, apply every input for one period, round the result to a spline, and repeat
    until no new spline appears.

    ``inputs`` (k, m): the symbolic inputs, with ``omega`` their distance from covering the
    input set, in units of the certificate's
    ``input_scale`` (:func:`cover_inputs`; None: the inputs are all there is, and the relation is
    one-sided). ``initial``: :math:`\\xi_0(s)`, default 0. ``N``, ``theta``: the splines.
    ``eps``: the precision, default the smallest the parameters allow; ValueError when it is
    too small. ``flow_error``: bound on the numerical error of one period (default: estimated
    by halving the step, uncertified). ``refine``: mesh intervals per spline piece at which
    concrete histories are stored. The period must exceed :math:`2 \\Delta`
    (assumption (A.5) of the source)."""
    c, tau, n = certificate, float(tau), system.n_x
    D = system.horizon
    if not np.isclose(c.horizon, D, rtol=1e-12):
        raise ValueError("the certificate was made for another history length")
    if not tau > 2 * D:
        raise ValueError(f"the period must exceed twice the largest delay ({2 * D:g})")
    inputs = np.atleast_2d(np.asarray(inputs, float))
    U = system.input_set
    if inputs.shape[1] != len(U.lo) or not np.all(U.contains(inputs)):
        raise ValueError("the inputs must be rows inside the input set")
    if omega is not None and not (0 <= omega < np.inf):
        raise ValueError("omega must be nonnegative and finite")
    if dt is not None and not (0 < dt < np.inf):
        raise ValueError("dt must be positive and finite")
    sp = Splines(D, int(N), float(theta), c.scale, int(refine))
    fn0 = initial or (lambda s: np.zeros(n))
    xi0 = _history(fn0, sp.times, n)

    # Algorithm 1 (breadth first)
    first = sp.round(xi0[None])
    seen = {first[0].tobytes(): 0}
    states, succ, todo = [first[0]], [], 0
    k = len(inputs)
    while todo < len(states):
        q = np.array(states[todo : todo + max(batch // k, 1)])
        H, V = np.repeat(sp.values(q), k, axis=0), np.tile(inputs, (len(q), 1))
        z = []
        for i in range(0, len(H), batch):
            y = system.flow(H[i : i + batch], V[i : i + batch], tau, dt=dt)
            if not np.all(np.isfinite(y)):
                raise ValueError("the numerical solution is not finite: reduce dt")
            z.append(sp.round(y))
        z = np.concatenate(z)
        row = np.empty(len(z), np.int64)
        for i, r in enumerate(z):
            key = r.tobytes()
            j = seen.get(key)
            if j is None:
                j = seen[key] = len(states)
                states.append(r)
                if len(states) > max_states:
                    raise ValueError(f"more than {max_states} states; raise theta or lower N")
            row[i] = j
        succ.append(row.reshape(len(q), k))
        todo += len(q)
    index, successor = np.array(states), np.concatenate(succ)

    estimated = flow_error is None
    if estimated:
        flow_error = _estimate_flow_error(system, sp, index, inputs, tau, dt,
                                          np.random.default_rng(0))  # fmt: skip
    rho = float(flow_error)
    if not (0 <= rho < np.inf):
        raise ValueError("flow_error must be nonnegative and finite")

    # bounds on size, speed and curvature of the nominal trajectories from symbolic states
    s = c.scale
    beta1 = float(c.beta(1.0, tau))
    bu = np.max((U.hi - U.lo) / 2 / c.input_scale)  # inputs measured from their centre
    g = c.gain(c.c * bu + c.offset)
    B0 = max(float(np.max(np.abs(sp.values(first)) / s)), (g + theta + rho) / (1 - beta1))
    if float(np.max(np.abs(index))) * 2 * theta > B0 * (1 + 1e-9):
        raise ValueError(
            "the computed states are larger than the stability bounds allow: the numerical "
            "error is larger than flow_error (reduce dt) or a Jacobian bound is wrong"
        )
    B = B0 + g
    speed = float(np.max(c.size * B + c.c * bu + c.offset))
    M = float(np.max(c.size)) * speed
    Lam = spline_error(sp.h, sp.N, theta, M, spline_bound)

    delta = system.delay_error
    e_d = 0.0
    if np.any(delta > 0):
        # speed of a symbolic trajectory, its rounded initial history included
        nodes = index.reshape(len(index), sp.N + 2, n) * (2 * theta)
        L = max(speed, float(np.max(np.abs(np.diff(nodes, axis=1)))) / sp.h)
        e_d = c.gain(L * (delta @ c.b_each))
    e_u = 0.0 if omega is None else c.gamma(omega)
    least = (e_u + e_d + Lam + rho) / (1 - beta1)
    # xi_0 against its spline, also between the mesh times
    fine = np.unique(np.concatenate([sp.times, np.linspace(-D, 0, 2001)]))
    q0 = sp.values(first)[0]
    q0 = np.stack([np.interp(fine, sp.times, q0[:, i]) for i in range(n)], axis=1)
    start = float(np.max(np.abs(_history(fn0, fine, n) - q0) / s))
    if eps is None:
        eps = max(least, start)
    if not (eps >= least * (1 - 1e-12) and eps >= start):
        raise ValueError(
            f"eps = {eps:g} is below the smallest precision {max(least, start):g} (contraction "
            f"{beta1:.3g}, input {e_u:.3g}, delay {e_d:.3g}, rounding {Lam:.3g}, flow {rho:.3g})"
        )
    if not B0 + eps + g <= c.region:
        raise ValueError(
            f"the Jacobian bounds hold for norms up to {c.region:g}, but trajectories may reach "
            f"{B0 + eps + g:g}"
        )
    return DelaySymbolicModel(
        system, c, sp, tau, index, inputs, successor, None if omega is None else float(omega),
        float(eps), beta1, e_u, e_d, Lam, rho, estimated, B0, speed, M, spline_bound, dt,
        initial is not None,
    )  # fmt: skip
