"""Guarantees for random systems in continuous time from one inequality (wave 6, R-0107).

Let :math:`V \\ge 0` be a function of the state of a random system
(:mod:`ddma.core.system.stochastic_ct`) with

.. math:: \\mathcal L V(x, u, w) \\le -\\kappa V(x) + c \\qquad (\\kappa, c \\ge 0),

:math:`\\mathcal L` the generator, for the inputs that are applied and every disturbance. Then,
from a start with :math:`V(x_0) = v_0` and at every time :math:`t`,

- on average :math:`E[V(x_t)] \\le e^{-\\kappa t} v_0 + (1 - e^{-\\kappa t})\\, c / \\kappa`
  (:func:`mean_bound`);
- over a whole run :math:`\\Pr[\\sup_{t \\le T} V(x_t) \\ge \\ell]` is bounded by
  :func:`exceedance_bound` (Kushner 1967, `kushner1967stochastic`, Ch. III, Thm. 1, as stated in
  Zamani et al. 2017, `zamani2017approximations`, Prop. 3.7, for :math:`\\kappa > 0`).
  For :math:`c = 0` the bound is :math:`v_0 / \\ell` for all times together
  (`julius2009approximations`, Thm. 3).

When :math:`V` also bounds an output, :math:`\\|y\\|^q \\le \\gamma V`, both say how large
:math:`y` gets. With :math:`y` the gap between two systems (:func:`~ddma.core.joint_system`)
they are the two kinds of guarantee of the continuous-time papers: the largest gap over all
times, with a probability (`julius2009approximations`, Thm. 3), and the average gap at each
single time (the metric of `zamani2014symbolic`, Sec. V, there at sampling instants). The second
does **not** bound the largest gap over a time interval.

:class:`DriftCondition` holds the numbers and builds the guarantees.
:func:`quadratic_condition` computes it for :math:`V = x^\\top M x` and a linear system;
:func:`check_drift` looks for counterexamples to a condition found in any other way.

A correction: Zamani et al. 2014 use :math:`c / (e \\kappa)` where the average bound has
:math:`c / \\kappa` (their eq. (IX.1), then Thm. 5.1). The smaller number is false, see R-0107,
item 4; ddma uses :math:`c / \\kappa`, as later work by the first author does
(`jagtap2018backstepping`, eq. (2.3)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..capability import has
from ..geometry.sets import fixed_coordinates
from ..guarantee.guarantees import Assumption, Citation, Guarantee, _claim_dict
from ..system.statespace import _rows, _sample_set, _sample_uncertainty
from ..system.stochastic_ct import Generator, LinearJumpDiffusion, Quadratic
from ..system.timedomain import TimeScope

__all__ = [
    "DriftCheck",
    "DriftCondition",
    "LargestOutput",
    "OutputMoment",
    "check_drift",
    "exceedance_bound",
    "mean_bound",
    "output_gain",
    "quadratic_condition",
]


def _nonnegative(name, v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if np.any(np.isnan(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be >= 0")
    return a


def _rates(kappa, c) -> tuple:
    kappa, c = float(kappa), float(c)
    if not (np.isfinite(kappa) and np.isfinite(c) and kappa >= 0 and c >= 0):
        raise ValueError("kappa and c must be finite and >= 0")
    return kappa, c


def mean_bound(v0, kappa: float, c: float, t=None):
    """A bound on :math:`E[V(x_t)]` when :math:`\\mathcal L V \\le -\\kappa V + c`:
    :math:`e^{-\\kappa t} v_0 + (1 - e^{-\\kappa t}) c / \\kappa`, which is
    :math:`v_0 + c t` for :math:`\\kappa = 0` (R-0107, item 2).

    ``v0``: :math:`V(x_0)`, or its mean for a random start. ``t = None``: the largest value over
    all times, :math:`\\max(v_0, c / \\kappa)` (infinite for :math:`\\kappa = 0 < c`). It is a
    bound at each time, not on the largest value of :math:`V` along a run. Arrays broadcast.
    """
    kappa, c = _rates(kappa, c)
    v0 = _nonnegative("v0", v0)
    if t is None or np.all(np.isinf(t)):
        limit = 0.0 if c == 0 else (c / kappa if kappa else np.inf)
        out = np.maximum(v0, limit)
    else:
        t = _nonnegative("t", t)
        grown = c * t if kappa == 0 else -np.expm1(-kappa * t) * (c / kappa)
        out = np.exp(-kappa * t) * v0 + grown
    return out if np.ndim(out) else float(out)


def exceedance_bound(v0, level, kappa: float, c: float, horizon: float | None = None):
    """A bound on :math:`\\Pr[\\sup_{0 \\le t \\le T} V(x_t) \\ge \\ell]` when
    :math:`V \\ge 0` and :math:`\\mathcal L V \\le -\\kappa V + c` (R-0107, item 3; Kushner 1967,
    Ch. III, Thm. 1, as stated in `zamani2017approximations`, Prop. 3.7, for
    :math:`\\kappa > 0`, and in `santoyo2021barrier`, Thm. 1):

    - :math:`1 - (1 - v_0 / \\ell)\\, e^{-c T / \\ell}` for :math:`\\ell \\ge c / \\kappa`;
    - :math:`\\bigl(e^{-\\kappa T} v_0 + (1 - e^{-\\kappa T}) c / \\kappa\\bigr) / \\ell` for
      :math:`\\ell \\le c / \\kappa`, and :math:`(v_0 + c T) / \\ell` for :math:`\\kappa = 0`.

    ``horizon = None`` is all times: :math:`v_0 / \\ell` for :math:`c = 0`, and 1 (no
    information) for :math:`c > 0`: noise that never dies out may exceed every level at some
    time. ``v0`` is :math:`V(x_0)`, or its mean for a random start. The result is at most 1.
    Arrays broadcast.
    """
    kappa, c = _rates(kappa, c)
    v0, level = _nonnegative("v0", v0), np.asarray(level, dtype=float)
    if not np.all(level > 0):
        raise ValueError("the level must be > 0")
    if c == 0:
        out = v0 / level
    elif horizon is None or np.isinf(horizon):
        out = np.ones(np.broadcast_shapes(v0.shape, level.shape))
    else:
        T = float(_nonnegative("horizon", horizon))
        low = mean_bound(v0, kappa, c, T) / level
        # 1 - (1 - v0/level) exp(-cT/level), written so that small values keep their digits
        high = -np.expm1(-c * T / level) + (v0 / level) * np.exp(-c * T / level)
        out = np.where(kappa * level >= c, high, low)
    out = np.minimum(out, 1.0)
    return out if np.ndim(out) else float(out)


@dataclass(frozen=True, eq=False)
class LargestOutput:
    """The largest value of :math:`\\|y(t)\\|` over :math:`0 \\le t \\le` ``horizon`` (None: all
    times) reaches ``level`` with probability at most ``probability``. One statement about whole
    runs. For the gap between two systems see :func:`~ddma.core.joint_system`."""

    level: float
    probability: float
    horizon: float | None = None
    metric: str = "2-norm of the output"
    kind: str = field(default="largest_output", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return _claim_dict(self)


@dataclass(frozen=True, eq=False)
class OutputMoment:
    """:math:`(E \\|y(t)\\|^q)^{1/q} \\le` ``value`` at the time ``time``, or at every single time
    (None). A statement about averages at one time, not about the largest value along a run."""

    order: float
    value: float
    time: float | None = None
    metric: str = "2-norm of the output"
    kind: str = field(default="output_moment", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return _claim_dict(self)


_KUSHNER = (
    Citation("zamani2017approximations", "Prop. 3.7"),
    Citation("kushner1967stochastic", "Ch. III, Thm. 1"),
)


@dataclass(frozen=True, eq=False)
class DriftCondition:
    """:math:`\\mathcal L V \\le -\\kappa V + c` with :math:`V \\ge 0`, and, when ``gain`` is
    given, :math:`\\|y\\|^q \\le \\gamma V` for the output :math:`y` (``gain``
    :math:`= \\gamma`, ``order`` :math:`= q`).

    ``V`` is the function (optional, then :math:`v_0` has to be given as a number).
    ``assumptions`` say what the condition rests on, for example that it was given and not
    proven; they go into every guarantee. The condition has to hold at every state the system can
    reach, not only inside a set of interest.
    """

    kappa: float
    c: float = 0.0
    V: object = None
    gain: float | None = None
    order: float = 2.0
    assumptions: tuple | None = None

    def __post_init__(self):
        kappa, c = _rates(self.kappa, self.c)
        object.__setattr__(self, "kappa", kappa)
        object.__setattr__(self, "c", c)
        if self.gain is not None and not (np.isfinite(self.gain) and self.gain >= 0):
            raise ValueError("the gain must be finite and >= 0")
        if not self.order > 0:
            raise ValueError("the order q must be > 0")
        if self.assumptions is None:
            a = Assumption(
                "drift_condition",
                "V >= 0 and LV <= -kappa V + c at every state, for the applied inputs and every "
                "disturbance" + ("" if self.gain is None else "; |y|^q <= gain V"),
                parameters={"kappa": kappa, "c": c, "gain": self.gain, "q": self.order},
            )
            object.__setattr__(self, "assumptions", (a,))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))

    def start(self, x0) -> float:
        """:math:`V(x_0)`."""
        if self.V is None:
            raise TypeError("the condition has no function V: give the number v0")
        return float(np.asarray(self.V(np.atleast_2d(np.asarray(x0, dtype=float)))).reshape(()))

    def decrease(self):
        """The inequality as the record shared by all certificate functions
        (:class:`~ddma.core.Decrease`, R-0295), without the function and the assumptions."""
        from .decrease import Decrease

        return Decrease(self.kappa, self.c, time="continuous", average=True)

    def mean(self, v0, t=None):
        """:func:`mean_bound` with these constants."""
        return mean_bound(v0, self.kappa, self.c, t)

    def exceedance(self, v0, level, horizon=None):
        """:func:`exceedance_bound` with these constants (``level`` is one of :math:`V`)."""
        return exceedance_bound(v0, level, self.kappa, self.c, horizon)

    def _need_gain(self) -> float:
        if self.gain is None:
            raise TypeError("the condition does not bound an output: give the gain")
        return float(self.gain)

    def output_moment(self, v0, t=None):
        """A bound on :math:`(E \\|y(t)\\|^q)^{1/q}` at the time ``t``, or at every single
        time (None)."""
        return (self._need_gain() * np.asarray(self.mean(v0, t))) ** (1.0 / self.order)

    def output_exceedance(self, v0, level, horizon=None):
        """A bound on :math:`\\Pr[\\sup_{t \\le T} \\|y(t)\\| \\ge` ``level`` :math:`]`."""
        g, level = self._need_gain(), np.asarray(level, dtype=float)
        if not np.all(level > 0):
            raise ValueError("the level must be > 0")
        with np.errstate(divide="ignore", invalid="ignore"):  # gain 0: the output is zero
            return self.exceedance(v0, level**self.order / g, horizon)

    def _guarantee(self, claim, sources) -> Guarantee:
        solution = Assumption(
            "solution_exists",
            "from every start the equation has one solution for all times, V is twice "
            "continuously differentiable, and inputs and disturbances use the past only",
        )
        return Guarantee(
            claim,
            assumptions=(solution, *self.assumptions),
            sources=sources,
            results=("R-0107",),
            time_scope=TimeScope("all_times"),
        )

    def largest_output(self, v0, level: float, horizon: float | None = None) -> Guarantee:
        """The guarantee :class:`LargestOutput` for one level."""
        p = float(self.output_exceedance(float(v0), float(level), horizon))
        T = None if horizon is None else float(horizon)
        sources = _KUSHNER
        if self.c == 0:
            sources = (Citation("julius2009approximations", "Thm. 3"), *_KUSHNER)
        return self._guarantee(LargestOutput(float(level), p, T), sources)

    def average_output(self, v0, t: float | None = None) -> Guarantee:
        """The guarantee :class:`OutputMoment`, at the time ``t`` or at every single time."""
        value = float(self.output_moment(float(v0), t))
        claim = OutputMoment(float(self.order), value, None if t is None else float(t))
        return self._guarantee(claim, (Citation("jagtap2018backstepping", "eq. (2.3)"),))


def output_gain(M, C) -> float:
    """The smallest :math:`\\gamma` with :math:`\\|C x\\|^2 \\le \\gamma\\, x^\\top M x` for all
    :math:`x`, M positive definite: the largest eigenvalue of :math:`C M^{-1} C^\\top`
    [elementary]. It is at most 1 exactly when :math:`M - C^\\top C \\succeq 0`
    (`julius2009approximations`, eq. (39))."""
    M, C = _definite(M), np.atleast_2d(np.asarray(C, dtype=float))
    if C.shape[1] != M.shape[0]:
        raise ValueError(f"C must have {M.shape[0]} columns, got shape {C.shape}")
    S = np.linalg.solve(np.linalg.cholesky(M), C.T)
    return float(np.linalg.norm(S, 2) ** 2)


def _definite(M) -> np.ndarray:
    M = np.array(Quadratic(M).M)
    w = np.linalg.eigvalsh(M)
    if not w[0] > 1e-12 * max(w[-1], 0.0) or not w[-1] > 0:
        raise ValueError("M must be positive definite (smallest eigenvalue above 1e-12 of the "
                         "largest)")  # fmt: skip
    return M


def quadratic_condition(system, M, *, u=None, w=None, kappa: float | None = None) -> DriftCondition:
    """The :class:`DriftCondition` of :math:`V = x^\\top M x` for a
    :class:`~ddma.core.LinearJumpDiffusion`.

    ``u`` and ``w`` are one value, or a bounded set: the condition then holds for every signal
    with values in it (for its box hull; the largest c over the corners, R-0107, item 5). ``u`` is
    required when the system has an input; ``w`` defaults to the disturbance set of the system.

    Here :math:`\\mathcal L V = x^\\top Q x + 2 q^\\top x + s` with (`julius2009approximations`,
    Sec. III-B, for Q)

    .. math::

        Q &= M \\bar A + \\bar A^\\top M + \\sum_i F_i^\\top M F_i
        + \\sum_j \\lambda_j R_j^\\top M R_j, \\quad \\bar A = A + \\sum_j \\lambda_j R_j, \\\\
        q &= M \\bar b + \\sum_i F_i^\\top M G_i + \\sum_j \\lambda_j R_j^\\top M r_j, \\qquad
        s = \\sum_i G_i^\\top M G_i + \\sum_j \\lambda_j r_j^\\top M r_j,

    and :math:`\\bar b = B u + E w + c + \\sum_j \\lambda_j r_j`. The best possible decay is
    :math:`\\kappa^* = -\\lambda_{\\max}(M^{-1} Q)`; ValueError when it is negative. ``kappa``
    defaults to :math:`\\kappa^*` when :math:`q = 0` and to :math:`\\kappa^* / 2` otherwise (then
    :math:`c = \\max\\, s + q^\\top (-Q - \\kappa M)^{-1} q` is the smallest one that fits, R-0107,
    item 5). A smaller ``kappa`` may be given. ``gain`` is the best one for the output
    :math:`C x`, and None when the system has an output map of its own.

    For the gap between two systems take ``joint_system(a, b)`` as ``system``; an M that is
    only semidefinite there needs a small multiple of the identity added. The computed
    :math:`\\kappa^*` is lowered by 1e-12 of the size of its terms against rounding; the check
    is in floating-point arithmetic, not a computer-assisted proof.
    """
    if not isinstance(system, LinearJumpDiffusion):
        raise TypeError("quadratic_condition needs a LinearJumpDiffusion; for other systems find a "
                        "condition by hand and test it with check_drift")  # fmt: skip
    M = _definite(M)
    if M.shape[0] != system.n_x:
        raise ValueError(f"M must have dimension {system.n_x}, got {M.shape[0]}")
    us = _corners(u, system.n_u, "u")
    if w is None and system.disturbance is not None:
        w = system.disturbance.support
    ws = _corners(w, system.n_w, "w")
    A, Q, s = np.array(system.A), np.zeros_like(M), 0.0
    b = np.array([system.B @ ui + system.E @ wi + system.c for ui in us for wi in ws])
    size_b = np.array([np.abs(system.B) @ np.abs(ui) + np.abs(system.E) @ np.abs(wi)
                       + np.abs(system.c) for ui in us for wi in ws])  # fmt: skip
    q, size_q = np.zeros(system.n_x), np.zeros(system.n_x)
    for i in range(system.n_brownian):
        F, g = system.F[i], system.G[:, i]
        Q += F.T @ M @ F
        q += F.T @ M @ g
        size_q += np.abs(F.T) @ np.abs(M) @ np.abs(g)
        s += float(g @ M @ g)
    for j in system.jumps:
        A += j.rate * j.R
        b = b + j.rate * j.r
        size_b = size_b + j.rate * np.abs(j.r)
        Q += j.rate * j.R.T @ M @ j.R
        q += j.rate * j.R.T @ M @ j.r
        size_q += j.rate * np.abs(j.R.T) @ np.abs(M) @ np.abs(j.r)
        s += float(j.rate * j.r @ M @ j.r)
    Q += M @ A + A.T @ M
    q = q + b @ M  # one row per corner
    q[np.abs(q) <= 1e-14 * (size_q + size_b @ np.abs(M))] = 0.0  # rounding
    Li = np.linalg.inv(np.linalg.cholesky(M))
    N = Li @ Q @ Li.T
    size = np.linalg.norm(Li, 2) ** 2 * (np.linalg.norm(Q, 2) + np.linalg.norm(M, 2))
    best = -float(np.linalg.eigvalsh(0.5 * (N + N.T))[-1]) - 1e-12 * size
    if -2e-12 * size <= best < 0:
        best = 0.0
    if best < 0:
        raise ValueError(
            f"V = x'Mx does not decrease on average: the largest growth rate is {-best:.4g}"
        )
    affine = bool(np.any(q))
    if kappa is None:
        kappa = 0.5 * best if affine else best
    kappa = float(kappa)
    if not 0 <= kappa <= best or (affine and not kappa < best):
        raise ValueError(
            f"kappa must lie in [0, {best:.6g}{')' if affine else ']'} for this M, got {kappa:g}"
        )
    c = s
    if affine:
        c += float(np.max(np.sum(q.T * np.linalg.solve(-0.5 * (Q + Q.T) - kappa * M, q.T), axis=0)))
    a = Assumption(
        "system_matrices",
        "the matrices of the linear system and its jump rates are the true ones, and input and "
        "disturbance stay in the boxes given here; LV <= -kappa V + c was checked for V = x'Mx "
        "by eigenvalues in floating-point arithmetic",
        parameters={
            "M": M,
            "kappa": kappa,
            "c": c,
            "u_lo": us.min(axis=0),
            "u_hi": us.max(axis=0),
            "w_lo": ws.min(axis=0),
            "w_hi": ws.max(axis=0),
        },
    )
    gain = output_gain(M, system.C) if system.has_linear_output else None
    return DriftCondition(kappa, c, Quadratic(M), gain, 2.0, (a,))


def _corners(v, n: int, name: str) -> np.ndarray:
    """The rows whose convex hull holds every value of an input: one row for a point, the
    corners of the box hull for a set."""
    if n == 0:
        return np.zeros((1, 0))
    if v is None:
        raise ValueError(f"the system has an input {name}: give its value or its set")
    if not hasattr(v, "box_hull"):
        return _rows(v, 1, n, name)
    hull = v.box_hull()
    if hull.dim != n or not (np.all(np.isfinite(hull.lo)) and np.all(np.isfinite(hull.hi))):
        raise ValueError(f"the set of {name} must be bounded and of dimension {n}")
    free = np.flatnonzero(~fixed_coordinates(v, hull))
    if free.size > 16:
        raise ValueError(f"the set of {name} has too many corners (2^{free.size})")
    out = np.repeat(hull.lo[None], 2**free.size, axis=0)
    for i, k in enumerate(free):
        out[(np.arange(out.shape[0]) >> i) & 1 == 1, k] = hull.hi[k]
    return out


@dataclass(frozen=True, eq=False)
class DriftCheck:
    """What :func:`check_drift` found: ``worst``, the largest
    :math:`\\mathcal L V + \\kappa V - c` over the points tried (positive: the condition is
    false), and the point ``x``, ``u``, ``w`` where it was. ``smallest_V`` and ``output_excess``
    (the largest :math:`\\|y\\|^q - \\gamma V`, None without a gain) test the other two parts."""

    worst: float
    x: np.ndarray
    u: np.ndarray
    w: np.ndarray
    smallest_V: float
    output_excess: float | None
    tolerance: float

    @property
    def refuted(self) -> bool:
        """True when a point violates the condition by more than the tolerance. False is not a
        proof."""
        excess = -np.inf if self.output_excess is None else self.output_excess
        return max(self.worst, -self.smallest_V, excess) > self.tolerance


def check_drift(system, condition: DriftCondition, rng, n: int = 10000, *, states=None,
                inputs=None, tolerance: float = 1e-6) -> DriftCheck:  # fmt: skip
    """Look for a counterexample to a :class:`DriftCondition` at ``n`` random points: states from
    ``states`` (default the state space), inputs from the input space, a constant or a feedback
    ``k(X)`` on rows given as ``inputs``, disturbances from their set.

    No counterexample is no proof. ``tolerance`` allows for the numerical derivatives of a
    ``V`` without ``gradient`` and ``hessian``.
    """
    if not has(system, Generator):
        raise TypeError("check_drift needs a random system in continuous time")
    if condition.V is None:
        raise TypeError("the condition has no function V to check")
    n = int(n)
    X = _sample_set(system.state_space if states is None else states, rng, n, "the states")
    if inputs is None:
        U = _sample_set(system.input_space, rng, n, "the inputs") if system.n_u else None
    else:
        U = inputs(X) if callable(inputs) else inputs
    U = _rows(U, n, system.n_u, "inputs")
    W = _sample_uncertainty(system.disturbance, rng, n, system.n_w)
    v = np.asarray(condition.V(X), dtype=float).reshape(n)
    gap = system.generator(condition.V, X, U, W) + condition.kappa * v - condition.c
    excess = None
    if condition.gain is not None:
        y = np.asarray(system.output_map(X), dtype=float).reshape(n, -1)
        excess = float(np.max(np.linalg.norm(y, axis=1) ** condition.order - condition.gain * v))
    i = int(np.argmax(np.where(np.isnan(gap), np.inf, gap)))
    if np.isnan(gap[i]):
        raise ValueError(f"the generator is not a number at x = {X[i]}")
    return DriftCheck(float(gap[i]), X[i], U[i], W[i], float(v.min()), excess, float(tolerance))
