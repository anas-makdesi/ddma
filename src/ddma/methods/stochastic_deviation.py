"""How far a random differential equation strays from its noise-free copy (Jafarpour, Liu and Chen
2025, `jafarpour2025probabilistic`).

Catalogue #267 (wave 9). For :math:`dX = f(X, u, w)\\,dt + g\\,dB` and the copy
:math:`\\dot x = f(x, u, w)` with the same start and the same signals, the gap
:math:`\\|X_t - x_t\\|_M` is bounded with a probability :math:`1 - \\delta`. The bound grows with
:math:`\\sqrt{\\log(1/\\delta)}` only; Markov's inequality for the average squared gap gives
:math:`\\sqrt{1/\\delta}`. Any reachable set of the copy, enlarged by the bound, then holds the
random state.

Notation (ddma notation table; source symbols in brackets)
----------------------------------------------------------

- :math:`\\|e\\|_M^2 = e^\\top M e` (:math:`P` in the source).
- :math:`c(t)`: contraction rate, :math:`J^\\top M + M J \\preceq 2 c M` for every Jacobian
  :math:`J = \\partial f / \\partial x`; negative when runs of the copy approach each other.
- :math:`\\sigma(t)`: noise size, :math:`M^{1/2} g g^\\top M^{1/2} \\preceq \\sigma^2 I`.
- :math:`\\psi(t) = \\int_0^t c(s)\\,ds`;
  :math:`\\Psi(t) = \\int_0^t \\sigma^2(s) e^{2(\\psi(t) - \\psi(s))} ds`.
- :math:`q_n(\\delta)`: :func:`deviation_factor`, the radius for :math:`\\Psi = 1`.

One time, or the whole run
--------------------------

- **One time** :math:`t` (:meth:`DeviationBound.radius`, source Thm. 1):
  :math:`\\|X_t - x_t\\|_M \\le \\sqrt{\\Psi(t)}\\, q_n(\\delta)` with probability
  :math:`1 - \\delta`. This says nothing about several times together.
- **Whole run** :math:`[0, T]` (:meth:`DeviationBound.tube`): later work by the authors
  (`liu2026safety`, Thm. 2; `liu2026timevarying`, Thm. 2, for a rate that changes in time) gives
  :math:`e^{\\psi(t) - \\psi(T)} \\sqrt{\\Psi(T)}\\, q_n(\\delta)` for all times together.
  ddma applies it to the horizons :math:`t_1 < \\dots < t_N = T` with
  :math:`\\delta / N` each and uses, on :math:`[t_{k-1}, t_k]`, the bound for the horizon
  :math:`t_k` [elementary, R-0141]. That is never larger than `liu2026safety`, Thm. 3.

The source concludes in its Sec. VIII-C from the bound at each single time that a vehicle is safe
for all times. That step is not valid; use the tube.

The factor :math:`q_n(\\delta)` is smaller than the printed one: ddma uses the source's Lemma V.2
without the covering argument (R-0141, item 1). The printed factors are kept as
``rule="jafarpour2025"`` and ``rule="liu2026"``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..core import Box, Citation, Guarantee, LinearJumpDiffusion
from ..core.builders import Scope
from ..core.guarantees import Assumption, _claim_dict
from ..core.stochastic_ct import Generator
from ..core.supermartingale import LargestOutput
from ..core.timedomain import TimeScope, register_time_scope
from .incremental_stability import _sym, interval_vertices
from .moment_symbolic import _affine_noise, _linear_step, _rounding, _top_above

__all__ = [
    "DeviationBound",
    "DeviationTube",
    "EnlargedBox",
    "OutputAtTime",
    "bound_along",
    "contraction_bound",
    "deviation_factor",
    "deviation_tail",
    "plan_probability",
]

JAFARPOUR = "jafarpour2025probabilistic"
LIU = "liu2026safety"
VARYING = "liu2026timevarying"
register_time_scope(
    "one_time",
    "one single time of the continuous-time system, fixed in advance",
    replace_existing=True,
)
SCOPE = Scope(
    time=("continuous",),
    disturbance="any",
    outputs="state",
    random_noise="any",
    needs=(Generator,),
)
_SLACK = 1e-9
_MAX_PARTS = 4096


# ------------------------------------------------------------------ the factor q_n
def _dimension(n) -> int:
    if int(n) != n or n < 1:
        raise ValueError("the dimension n is a whole number >= 1")
    return int(n)


def _bessel_tail(q, n: int) -> np.ndarray:
    """min over lambda of exp(lambda^2/2) / Phi(lambda q), for q^2 > n; any lambda gives a valid
    bound, so the search for the best one needs no error analysis."""
    from scipy.special import gammaln, ive

    v = n / 2 - 1
    lo, hi = np.zeros_like(q), q.copy()
    with np.errstate(all="ignore"):
        for _ in range(40):  # the best lambda solves lambda = q I_{v+1}(lambda q) / I_v(lambda q)
            lam = (lo + hi) / 2
            left = lam < q * ive(v + 1, lam * q) / ive(v, lam * q)
            lo, hi = np.where(left, lam, lo), np.where(left, hi, lam)
        s = hi * q
        log_phi = gammaln(v + 1) + v * np.log(2 / s) + np.log(ive(v, s)) + s
        out = np.exp(hi**2 / 2 - log_phi)
    return np.where(np.isfinite(out), out, 1.0)


def deviation_tail(q, n: int):
    """A bound on :math:`\\Pr[\\|Z\\| \\ge q]` for every random vector :math:`Z` of dimension
    ``n`` with :math:`E\\,\\Phi_\\lambda(Z) \\le e^{\\lambda^2/2}` for all :math:`\\lambda`, where
    :math:`\\Phi_\\lambda(z)` is the average of :math:`e^{\\lambda \\ell^\\top z}` over the unit
    vectors :math:`\\ell` (`jafarpour2025probabilistic`, Def. V.2).

    The smaller of :math:`\\min_\\lambda e^{\\lambda^2/2} / \\Phi_\\lambda(q)` (Markov's inequality
    and the source's Lemma V.2) and :math:`(q^2/n)^{n/2} e^{(n - q^2)/2}`, the best case over
    :math:`\\varepsilon` of `liu2026safety`, eq. (9). 1 for :math:`q^2 \\le n`. Arrays broadcast.
    """
    n = _dimension(n)
    q = np.asarray(q, dtype=float)
    if np.any(np.isnan(q)) or np.any(q < 0):
        raise ValueError("q must be >= 0")
    flat = np.atleast_1d(q).ravel()
    out = np.ones(flat.shape)
    out[np.isinf(flat)] = 0.0
    big = np.isfinite(flat) & (flat > np.sqrt(n))
    if np.any(big):
        x = flat[big]
        with np.errstate(over="ignore"):
            chernoff = np.exp(n * np.log(x / np.sqrt(n)) + (n - x**2) / 2)
        out[big] = np.minimum(1.0, np.minimum(chernoff, _bessel_tail(x, n)) * (1 + _SLACK))
    out = out.reshape(q.shape)
    return out if q.ndim else float(out)


def deviation_factor(n: int, delta: float, *, rule: str = "best", eps: float | None = None):
    """:math:`q_n(\\delta)`: the gap is at most :math:`\\sqrt{\\Psi}\\, q_n(\\delta)` with
    probability :math:`1 - \\delta`.

    ``rule``:

    - ``"best"``: the inverse of :func:`deviation_tail`.
    - ``"jafarpour2025"``: :math:`\\sqrt{\\varepsilon_1 n + \\varepsilon_2 \\log(1/\\delta)}` with
      :math:`\\varepsilon_1 = 2 \\log(1 + 2/\\varepsilon) / (1 - \\varepsilon)^2`,
      :math:`\\varepsilon_2 = 2 / (1 - \\varepsilon)^2` (the source's eq. (21); its examples have
      ``eps = 1/16``, the default here).
    - ``"liu2026"``: the same with :math:`\\varepsilon_1 = \\log(1/(1 - \\varepsilon^2)) /
      \\varepsilon^2`, :math:`\\varepsilon_2 = 2 / \\varepsilon^2` (`liu2026safety`, eq. (9));
      ``eps`` must be given.
    """
    n, delta = _dimension(n), float(delta)
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between 0 and 1")
    log = -np.log(delta)
    if rule == "best":
        if eps is not None:
            raise ValueError("eps belongs to the printed rules")
        lo, hi = np.sqrt(n), (np.sqrt(n) + np.sqrt(2 * log)) * (1 + _SLACK)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if deviation_tail(mid, n) <= delta else (mid, hi)
        return float(hi)
    if rule == "jafarpour2025":
        eps = 1 / 16 if eps is None else float(eps)
    if eps is None or not 0 < eps < 1:
        raise ValueError("eps must lie strictly between 0 and 1")
    if rule == "jafarpour2025":
        one, two = 2 * np.log(1 + 2 / eps) / (1 - eps) ** 2, 2 / (1 - eps) ** 2
    elif rule == "liu2026":
        one, two = -np.log1p(-(eps**2)) / eps**2, 2 / eps**2
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return float(np.sqrt(one * n + two * log))


# ------------------------------------------------------------------ records
@dataclass(frozen=True, eq=False)
class OutputAtTime:
    """:math:`\\|y(t)\\| \\le` ``level`` at the single time ``time``, except with probability at
    most ``probability``. Nothing is said about other times, nor about two times together."""

    level: float
    probability: float
    time: float
    metric: str = "2-norm of the output"
    kind: str = field(default="output_at_time", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return _claim_dict(self)


def _positive_time(t, name: str = "the time") -> float:
    t = float(t)
    if not (np.isfinite(t) and t > 0):
        raise ValueError(f"{name} must be positive and finite")
    return t


@dataclass(frozen=True, eq=False)
class DeviationBound:
    """The contraction rate and the noise size of a random system in the norm of ``M``, and the
    bounds on the gap to the noise-free copy that follow (:func:`contraction_bound` computes one).

    ``rate`` and ``noise`` are :math:`c` and :math:`\\sigma`: numbers, or one value per piece of
    time for the pieces that start at ``breaks`` (``breaks[0] = 0``; the last piece never ends).
    ``region`` is the box where both hold, None for the whole state space. With a region only the
    bounds for whole runs are available, and only while the enlarged run fits in the region
    (:meth:`room`; R-0141, item 5).

    ``level``: the constants hold only while the gap is below this level (in the M norm), None
    without such a limit; then larger levels and bounds at one time are refused. ``until``: the
    constants are known up to this time.
    """

    M: np.ndarray
    rate: np.ndarray
    noise: np.ndarray
    breaks: np.ndarray = (0.0,)
    region: Box | None = None
    assumptions: tuple = ()
    level: float = np.inf
    until: float = np.inf

    def __post_init__(self):
        M = np.atleast_2d(np.asarray(self.M, dtype=float))
        if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.allclose(M, M.T, rtol=1e-10):
            raise ValueError("M must be a symmetric matrix")
        w = np.linalg.eigvalsh(_sym(M))
        if not w[0] > 1e-12 * w[-1]:
            raise ValueError("M must be positive definite")
        breaks = np.atleast_1d(np.asarray(self.breaks, dtype=float))
        if breaks.ndim != 1 or breaks[0] != 0 or np.any(np.diff(breaks) <= 0):
            raise ValueError("breaks must start at 0 and increase")
        try:
            rate = np.array(np.broadcast_to(np.asarray(self.rate, float), breaks.shape))
            noise = np.array(np.broadcast_to(np.asarray(self.noise, float), breaks.shape))
        except ValueError as e:
            raise ValueError("give one rate and one noise size per piece of time") from e
        if not np.all(np.isfinite(breaks)) or not np.all(np.isfinite(rate)):
            raise ValueError("breaks and rate must be finite")
        if not np.all(np.isfinite(noise)) or np.any(noise < 0):
            raise ValueError("the noise size must be finite and >= 0")
        if self.region is not None and self.region.dim != len(M):
            raise ValueError(f"the region must have dimension {len(M)}")
        for name in ("level", "until"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.inf)
        if not (self.level > 0 and self.until > breaks[-1]):
            raise ValueError("level must be > 0, and until later than the last break")
        for name, v in (("M", _sym(M)), ("breaks", breaks), ("rate", rate), ("noise", noise)):
            object.__setattr__(self, name, v)
        object.__setattr__(self, "assumptions", tuple(self.assumptions))

    @property
    def n(self) -> int:
        """The number of states."""
        return len(self.M)

    @cached_property
    def half_widths(self) -> np.ndarray:
        """Half the widths of the box around :math:`\\|e\\|_M \\le 1`:
        :math:`\\sqrt{(M^{-1})_{ii}}`."""
        return np.sqrt(np.diag(np.linalg.inv(self.M))) * (1 + _rounding(self.M))

    def norm(self, e) -> np.ndarray:
        """:math:`\\|e\\|_M` for one vector or rows."""
        e = np.asarray(e, dtype=float)
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", e, self.M, e), 0.0))

    # -------------------------------------------------------------- growth
    def _piece(self, t) -> tuple:
        t = np.asarray(t, dtype=float)
        if np.any(np.isnan(t)) or np.any(t < 0) or np.any(np.isinf(t)):
            raise ValueError("times must be finite and >= 0")
        if np.any(t > self.until * (1 + 1e-12)):
            raise ValueError(f"the constants are known up to time {self.until:g} only")
        k = np.searchsorted(self.breaks, t, side="right") - 1
        return k, t - self.breaks[k]

    def _rounding(self, t):
        """More than the rounding error of psi up to time t, which grows with the integral of
        |c|. It is added in the exponents, so that no radius comes out too small."""
        k, dt = self._piece(t)
        total = np.append(0.0, np.cumsum(np.abs(self.rate[:-1]) * np.diff(self.breaks)))
        return 8 * np.finfo(float).eps * (len(total) + 2) * (total[k] + np.abs(self.rate[k]) * dt)

    def _log_integral(self, t, log_source, power):
        """log of the integral of source * exp(-power * psi) from 0 to each t, for a source that
        is constant on each piece. Logarithms, because psi can be far from 0 in long runs."""
        with np.errstate(divide="ignore", invalid="ignore"):

            def part(j, dt):  # over the first dt of piece j
                z = -power * self.rate[j] * dt
                size = np.abs(z)
                # log((e^z - 1) / z), also for large and for tiny z
                ratio = np.where(
                    size > 1e-12,
                    np.maximum(z, 0) + np.log(-np.expm1(-size)) - np.log(size),
                    0.0,
                )
                return log_source[j] - power * psi[j] + np.log(dt) + ratio

            steps = np.diff(self.breaks)
            psi = np.append(0.0, np.cumsum(self.rate[:-1] * steps))
            parts = part(np.arange(len(steps)), steps)
            before = np.append(-np.inf, np.logaddexp.accumulate(parts))
            k, dt = self._piece(t)
            return np.logaddexp(before[k], part(k, dt)) + power * self._rounding(t)

    def log_growth(self, t):
        """:math:`\\psi(t) = \\int_0^t c(s)\\,ds`."""
        k, dt = self._piece(t)
        at_breaks = np.append(0.0, np.cumsum(self.rate[:-1] * np.diff(self.breaks)))
        out = at_breaks[k] + self.rate[k] * dt
        return out if np.ndim(out) else float(out)

    def _log_root(self, t):
        """log of sqrt(Psi(t)) exp(-psi(t))."""
        with np.errstate(divide="ignore"):
            return self._log_integral(t, 2 * np.log(self.noise), 2.0) / 2

    @staticmethod
    def _exp(v):
        with np.errstate(over="ignore"):
            out = np.exp(v)
        return out if np.ndim(out) else float(out)

    def _size(self, t):
        """sqrt(Psi(t))."""
        return self._exp(self.log_growth(t) + self._log_root(t))

    def spread(self, t):
        """:math:`\\Psi(t) = \\int_0^t \\sigma^2(s)\\, e^{2 (\\psi(t) - \\psi(s))}\\,ds` (eq.
        (10) of the source). :math:`n \\Psi(t)` bounds the average of
        :math:`\\|X_t - x_t\\|_M^2` (its eq. (9)) if the constants hold everywhere."""
        return self._size(t) ** 2

    def flow_gap(self, t, start: float, input_gain: float = 0.0, input_radius: float = 0.0):
        """How far two runs of the **noise-free** system can be apart at time ``t`` in the M norm:
        they start within ``start`` and their inputs differ by at most ``input_radius``, with
        ``input_gain`` a bound on :math:`\\|M^{1/2} \\partial f / \\partial u\\|`. The source's
        eq. (44), here also for a rate that changes in time (Gronwall's inequality).
        With a ``region`` both runs must stay in it; that is not checked."""
        if np.isfinite(self.level):
            raise ValueError("the constants hold near one noise-free run only")
        if not (start >= 0 and input_gain >= 0 and input_radius >= 0):
            raise ValueError("start, input_gain and input_radius must be >= 0")
        push = np.full(self.breaks.shape, float(input_gain) * float(input_radius))
        with np.errstate(divide="ignore"):
            first = np.log(float(start)) + self._rounding(t)
            log = np.logaddexp(first, self._log_integral(t, np.log(push), 1.0))
        return self._exp(self.log_growth(t) + log)

    # -------------------------------------------------------------- one time
    def _everywhere(self):
        if self.region is not None or np.isfinite(self.level):
            raise ValueError(
                "the constants hold on a region or near the noise-free run only: a bound "
                "at one time needs them everywhere. "
                "Use the bounds for a whole run (tube, run_probability) with room()"
            )

    def radius(self, t, delta: float, *, rule: str = "best", eps: float | None = None):
        """The gap :math:`\\|X_t - x_t\\|_M` is at most this with probability
        :math:`1 - \\delta`, at each single time ``t`` (`jafarpour2025probabilistic`, Thm. 1).
        For several times together use :meth:`tube`. ``rule``: see :func:`deviation_factor`."""
        self._everywhere()
        return self._size(t) * deviation_factor(self.n, delta, rule=rule, eps=eps)

    def moment_radius(self, t, delta: float):
        """:math:`\\sqrt{n \\Psi(t) / \\delta}`: the same from the average squared gap and Markov's
        inequality (the source's eq. (11), after `pham2009contraction`). For comparison."""
        self._everywhere()
        if not 0 < delta < 1:
            raise ValueError("delta must lie strictly between 0 and 1")
        return np.sqrt(self.n * self.spread(t) / delta)

    def probability_at(self, level, t):
        """A lower bound on :math:`\\Pr[\\|X_t - x_t\\|_M <` ``level`` :math:`]` at the single time
        ``t``."""
        self._everywhere()
        return 1.0 - self._tail(level, self._size(t))

    def _tail(self, level, size):
        level, size = np.asarray(level, dtype=float), np.asarray(size, dtype=float)
        if not np.all(level > 0):
            raise ValueError("the level must be > 0")
        with np.errstate(divide="ignore", over="ignore"):
            return deviation_tail(level / size, self.n)

    # -------------------------------------------------------------- whole runs
    def _highest(self, a, b) -> np.ndarray:
        """The largest psi(t) over a <= t <= b, per row; psi is linear between breaks."""
        top = np.maximum(self.log_growth(a), self.log_growth(b))
        turns = self.breaks[1:][(self.rate[:-1] > 0) & (self.rate[1:] <= 0)]
        for s in turns:  # where psi stops growing: a peak inside a piece has the value of one
            top = np.where((a < s) & (s < b), np.maximum(top, self.log_growth(s)), top)
        return top

    def _cut(self, horizon: float, parts: int) -> tuple:
        t = np.linspace(0.0, horizon, parts + 1)
        return t, self._exp(self._highest(t[:-1], t[1:]) + self._log_root(t[1:]))

    def _choices(self, parts):
        if parts is not None:
            if int(parts) != parts or parts < 1:
                raise ValueError("parts is a whole number >= 1")
            return [int(parts)]
        return [2**k for k in range(int(np.log2(_MAX_PARTS)) + 1)]

    def tube(self, horizon: float, delta: float, *, parts: int | None = None) -> DeviationTube:
        """With probability :math:`1 - \\delta` the gap stays below :meth:`DeviationTube.radius` at
        **all** times in :math:`[0, T]` together (R-0141, item 4).

        ``parts``: the number :math:`N` of pieces of the horizon; None picks the one with the
        smallest largest radius. ``parts=1`` is `liu2026safety`, Thm. 2.
        """
        horizon = _positive_time(horizon, "the horizon")
        best = None
        for k in self._choices(parts):
            t, size = self._cut(horizon, k)
            q = deviation_factor(self.n, float(delta) / k)
            top = float(np.max(size)) * q
            if best is None or top < best[0]:
                best = (top, t, q)
        if best[0] > self.level:
            raise ValueError(
                f"the tube needs the level {best[0]:.4g}, but the constants hold up to "
                f"{self.level:.4g} only"
            )
        return DeviationTube(self, float(delta), best[1], best[2], best[0])

    def run_probability(self, level: float, horizon: float, *, parts: int | None = None) -> float:
        """A lower bound on the probability that :math:`\\|X_t - x_t\\|_M <` ``level`` at **all**
        times in :math:`[0, T]` together: the best over the numbers of pieces of
        :math:`1 - \\sum_k` of the bounds for each piece."""
        return 1.0 - self._run_failure(level, horizon, parts)

    def _run_failure(self, level, horizon, parts=None) -> float:
        horizon = _positive_time(horizon, "the horizon")
        if not level <= self.level:
            raise ValueError(f"the constants hold up to the level {self.level:.4g} only")
        fail = min(
            float(np.sum(self._tail(level, self._cut(horizon, k)[1]))) for k in self._choices(parts)
        )
        return min(1.0, fail)

    def room(self, points) -> float:
        """The largest level for which the M-ball around every row of ``points`` lies in the
        region (infinite without one, negative when a point lies outside)."""
        if self.region is None:
            return np.inf
        X = np.atleast_2d(np.asarray(points, dtype=float))
        if X.shape[1] != self.n or not np.all(np.isfinite(X)):
            raise ValueError(f"the points must be finite rows of {self.n} numbers")
        gap = np.minimum(X - self.region.lo, self.region.hi - X) / self.half_widths
        return float(np.min(gap))

    # -------------------------------------------------------------- guarantees
    def _guarantee(self, claim, sources, scope, *more) -> Guarantee:
        same = Assumption(
            "same_start_and_signals",
            "the noise-free copy has the start of the random run and gets the same input and "
            "disturbance signals, which use the past only; both equations have one solution",
        )
        given = self.assumptions or (
            Assumption(
                "contraction_and_noise",
                "J'M + MJ <= 2cM for every Jacobian of the drift and g g' <= sigma^2 M^-1"
                + ("" if self.region is None else ", on the region"),
                parameters={"M": self.M, "rate": self.rate, "noise": self.noise},
                certified=False,
            ),
        )
        return Guarantee(
            claim,
            assumptions=(same, *given, *more),
            sources=sources,
            results=("R-0141",),
            time_scope=TimeScope(scope),
            note="the output is the gap between the random state and its noise-free copy",
        )

    def at_time(self, t: float, delta: float) -> Guarantee:
        """The guarantee :class:`OutputAtTime` of :meth:`radius`."""
        t = _positive_time(t)
        claim = OutputAtTime(float(self.radius(t, delta)), float(delta), t, "M-norm of the gap")
        return self._guarantee(claim, (Citation(JAFARPOUR, "Thm. 1"),), "one_time")

    def whole_run(self, level: float, horizon: float, copy=None) -> Guarantee:
        """The guarantee :class:`~ddma.core.LargestOutput` of :meth:`run_probability`.

        With a ``region``, ``copy`` gives points of the noise-free run (rows, dense in time), and
        ``level`` must be at most :meth:`room` of them.
        """
        more = ()
        if self.region is not None:
            if copy is None:
                raise ValueError("the constants hold on a region only: give the noise-free run")
            if not level <= self.room(copy):
                raise ValueError(
                    f"the run enlarged by {level:g} leaves the region; room {self.room(copy):.4g}"
                )
            more = (
                Assumption(
                    "copy_in_region",
                    "the noise-free run stays between the points given, at which the enlarged run "
                    "was checked to lie in the region",
                    certified=False,
                ),
            )
        p = self._run_failure(level, horizon)
        claim = LargestOutput(float(level), p, float(horizon), "M-norm of the gap")
        return self._guarantee(
            claim, (Citation(LIU, "Thm. 2"), Citation(VARYING, "Thm. 2")), "all_times", *more
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "deviation_bound",
            "M": self.M.tolist(),
            "breaks": self.breaks.tolist(),
            "rate": self.rate.tolist(),
            "noise": self.noise.tolist(),
            "region": None if self.region is None else self.region.to_dict(),
            "level": None if np.isinf(self.level) else float(self.level),
            "until": None if np.isinf(self.until) else float(self.until),
        }


@dataclass(frozen=True, eq=False)
class DeviationTube:
    """The gap stays below :meth:`radius` at all times in the horizon together, with probability
    :math:`1 - \\delta` (:meth:`DeviationBound.tube`). ``times``: the ends of the pieces;
    ``factor``: :math:`q_n(\\delta / N)`; ``largest``: the largest radius. When the bound holds on
    a region only, the tube counts only if ``largest`` is at most :meth:`DeviationBound.room` of
    the noise-free run."""

    bound: DeviationBound
    delta: float
    times: np.ndarray
    factor: float
    largest: float

    def radius(self, t):
        """The radius in the M norm at the times ``t``, which must lie in the horizon."""
        t = np.asarray(t, dtype=float)
        if not np.all((t >= 0) & (t <= self.times[-1])):
            raise ValueError("the tube covers its horizon only")
        end = self.times[np.maximum(np.searchsorted(self.times, t, side="left"), 1)]
        b = self.bound
        out = b._exp(b.log_growth(t) + b._log_root(end)) * self.factor
        return out if np.ndim(out) else float(out)


# ------------------------------------------------------------------ sets
@dataclass(frozen=True, eq=False)
class EnlargedBox:
    """All :math:`x` with :math:`\\|x - y\\|_M \\le` ``radius`` for some :math:`y` such that
    :math:`T y` lies in ``box`` (``T`` = None: the box is one of states).

    With the box a set that holds the noise-free copy and ``radius`` from
    :meth:`DeviationBound.radius` it holds the random state at that time with probability
    :math:`1 - \\delta` (`jafarpour2025probabilistic`, Prop. 1, Thm. 2).
    """

    box: Box
    radius: float
    M: np.ndarray
    T: np.ndarray | None = None

    def __post_init__(self):
        M = np.atleast_2d(np.asarray(self.M, dtype=float))
        T = np.eye(len(M)) if self.T is None else np.atleast_2d(np.asarray(self.T, dtype=float))
        if M.shape != (self.box.dim, self.box.dim) or T.shape != M.shape:
            raise ValueError("the box, M and T must have the same dimension")
        if not self.radius >= 0:
            raise ValueError("the radius must be >= 0")
        object.__setattr__(self, "M", _sym(M))
        object.__setattr__(self, "T", T)

    def distance(self, x) -> np.ndarray:
        """The distance in the M norm of one point or rows to the box."""
        from scipy.optimize import lsq_linear

        X = np.asarray(x, dtype=float)
        rows = np.atleast_2d(X)
        R = np.linalg.cholesky(self.M).T  # ||e||_M = ||R e||
        A = R @ np.linalg.inv(self.T)
        out = np.zeros(len(rows))
        Y = rows @ self.T.T
        lo, hi = self.box.lo, self.box.hi
        for i in np.flatnonzero(~np.all((Y >= lo) & (Y <= hi), axis=1)):
            wide = hi > lo  # lsq_linear needs lo < hi
            y = np.where(wide, 0.0, lo)
            target = R @ rows[i] - A @ y
            if np.any(wide):
                sol = lsq_linear(A[:, wide], target, (lo[wide], hi[wide]), tol=1e-13)
                y[wide] = sol.x
            out[i] = np.linalg.norm(R @ rows[i] - A @ y)
        return out if X.ndim == 2 else float(out[0])

    def contains(self, x):
        """Whether one point, or each row, lies in the set."""
        return self.distance(x) <= self.radius

    def box_hull(self) -> Box:
        """The smallest box around the set."""
        Ti = np.linalg.inv(self.T)
        mid = Ti @ ((self.box.lo + self.box.hi) / 2)
        half = np.abs(Ti) @ ((self.box.hi - self.box.lo) / 2)
        wide = np.sqrt(np.diag(np.linalg.inv(self.M))) * (1 + _rounding(self.M))
        half = half + self.radius * wide
        return Box(mid - half, mid + half)


# ------------------------------------------------------------------ constants from a system
def _noise_matrices(system, region, noise_bound) -> list:
    """Matrices H with g g' <= H H' for one of them at every state (more precisely: the largest
    M-size of g over the region is reached at one of them)."""
    n = system.n_x
    if noise_bound is not None:
        S = np.atleast_2d(np.asarray(noise_bound, dtype=float))
        if S.shape != (n, n):
            raise ValueError(f"noise_bound is a {n} x {n} matrix S with g g' <= S")
        w, V = np.linalg.eigh(_sym(S))
        if w[0] < -1e-12 * max(w[-1], 0.0):
            raise ValueError("noise_bound must be positive semidefinite")
        return [V * np.sqrt(np.maximum(w, 0.0))]
    if system.n_w:
        rng = np.random.default_rng(0)
        X, W = rng.normal(size=(2, 64, max(n, system.n_w))) * 10.0
        U = np.zeros((64, system.n_u))
        with_w = system.diffusion_at(X[:, :n], U, W[:, : system.n_w])
        if not np.allclose(with_w, system.diffusion_at(X[:, :n], U), rtol=1e-8, atol=1e-10):
            raise ValueError("the noise depends on the disturbance: give noise_bound")
    F, G = _affine_noise(system)
    if not np.any(F):
        return [G]
    if region is None:
        raise ValueError(
            "the noise grows with the state, so no noise size holds everywhere: give a region"
        )
    # the largest singular value of M^(1/2) g(x) is convex in x: corners suffice
    if not (np.all(np.isfinite(region.lo)) and np.all(np.isfinite(region.hi))):
        raise ValueError("the noise grows with the state: the region must be bounded")
    if region.dim > 12:
        raise ValueError("too many corners of the region; give noise_bound")
    C = np.array(np.meshgrid(*zip(region.lo, region.hi), indexing="ij")).reshape(n, -1).T
    return [np.einsum("iab,b->ai", F, x) + G for x in C]


def _size(M, H) -> float:
    """The largest singular value of M^(1/2) H, with the rounding added."""
    top = max(float(np.linalg.eigvalsh(_sym(H.T @ M @ H))[-1]), 0.0)
    slack = 10 * sum(H.shape) * np.finfo(float).eps
    return float(np.sqrt(top + slack * np.linalg.norm(M, 2) * np.linalg.norm(H, 2) ** 2))


def contraction_bound(
    system,
    *,
    jacobian=None,
    region: Box | None = None,
    M=None,
    noise_bound=None,
    horizon: float | None = None,
    solver: str | None = None,
) -> DeviationBound:
    """The :class:`DeviationBound` of a random system in continuous time without jumps.

    ``jacobian``: the Jacobians of the drift with respect to the state lie in the convex hull of
    these matrices (a list), or between two bounds entry by entry (a tuple ``(lo, hi)``); at every
    state, input and disturbance, or for the states in ``region``. A
    :class:`~ddma.core.LinearJumpDiffusion` brings its own. The condition is linear in the
    Jacobian, so the corners suffice (the source's eq. (50)).

    ``noise_bound``: a matrix :math:`S` with :math:`g g^\\top \\preceq S`; not needed when g is
    affine in the state and depends on neither the input nor the disturbance. Noise that
    grows with the state needs a bounded ``region``.

    ``M`` given: it is checked. Otherwise semidefinite programs (cvxpy) look for the M with the
    smallest radius in the 2-norm at time ``horizon``, or in the limit when ``horizon`` is None,
    which needs a contracting system. The rate is then computed again from M by eigenvalues, in
    floating point.
    """
    SCOPE.require(system)
    if getattr(system, "jumps", ()):
        raise ValueError("random jumps are not covered by this method")
    n = system.n_x
    if region is not None and region.dim != n:
        raise ValueError(f"the region must have dimension {n}")
    if isinstance(system, LinearJumpDiffusion):
        if jacobian is not None:
            raise ValueError("a linear system brings its own Jacobian")
        Js = system.A[None]
    elif jacobian is None:
        raise ValueError("give the Jacobians of the drift: jacobian=[A1, ...] or (lo, hi)")
    elif isinstance(jacobian, tuple):
        Js = interval_vertices(*jacobian)
    else:
        Js = np.array([np.atleast_2d(np.asarray(J, dtype=float)) for J in jacobian])
    if Js.shape[1:] != (n, n) or not np.all(np.isfinite(Js)):
        raise ValueError(f"the Jacobian of the drift is a finite {n} x {n} matrix")
    Hs = _noise_matrices(system, region, noise_bound)
    if horizon is not None:
        horizon = _positive_time(horizon, "the horizon")
    if M is None:
        M = _find_matrix(Js, Hs, horizon, solver)
    M = _sym(np.atleast_2d(np.asarray(M, dtype=float)))
    if M.shape != (n, n):
        raise ValueError(f"M must be a {n} x {n} matrix")
    DeviationBound(M, 0.0, 0.0)  # checks M
    rate = _rate(M, Js)
    noise = max(_size(M, H) for H in Hs) * (1 + _SLACK)
    where = "at every state" if region is None else "at every state of the region"
    linear = isinstance(system, LinearJumpDiffusion)
    a = Assumption(
        "contraction_and_noise",
        (
            "the matrices of the linear system are the true ones; "
            if linear
            else f"the Jacobians of the drift lie in the hull of the given matrices {where}; "
        )
        + f"g g' is at most the bound used {where}",
        parameters={"M": M, "rate": rate, "noise": noise, "n_vertices": len(Js)},
        # else the matrices or the noise are given, or the noise is read at sample points
        certified=linear and noise_bound is None,
    )
    return DeviationBound(M, rate, noise, region=region, assumptions=(a,))


def _rate(M, Js) -> float:
    """The smallest rate c with J' M + M J <= 2 c M for every J, with the rounding added."""
    return max(_top_above(M, J.T @ M + M @ J, 2 * float(np.linalg.norm(J, 2))) for J in Js) / 2


def _find_matrix(Js, Hs, horizon, solver) -> np.ndarray:
    """M with noise size 1 and the smallest 2-norm radius: for each rate c, maximise s with
    M >= s I, then compare Psi / s over a list of rates."""
    try:
        import cvxpy as cp
    except ImportError as e:
        raise ImportError("finding M needs cvxpy (pip install 'ddma[sdp]'), or give M") from e
    if solver is None and "CLARABEL" in cp.installed_solvers():
        solver = "CLARABEL"
    n = Js.shape[1]
    scale = max(max(float(np.linalg.norm(H, 2)) for H in Hs), 1e-300)

    def solve(c, best):
        P, s = cp.Variable((n, n), symmetric=True), cp.Variable()
        cons = [P >> np.eye(n)] if not best else [P >> s * np.eye(n), P << 1e8 * np.eye(n)]
        for J in Js:
            Q = J.T @ P + P @ J - 2 * c * P
            cons.append((Q + Q.T) / 2 << 0)
        if best:
            for H in Hs:
                Q = (H.T / scale) @ P @ (H / scale)
                cons.append((Q + Q.T) / 2 << np.eye(H.shape[1]))
        prob = cp.Problem(cp.Maximize(s) if best else cp.Minimize(0), cons)
        try:
            with warnings.catch_warnings():  # the matrix is checked by eigenvalues afterwards
                warnings.simplefilter("ignore")
                prob.solve(solver=solver)
        except cp.SolverError:
            return None
        ok = prob.status in ("optimal", "optimal_inaccurate") and P.value is not None
        if not ok:
            return None
        w = np.linalg.eigvalsh(_sym(P.value))
        return _sym(P.value) if w[0] > 1e-10 * w[-1] else None

    # the rate is at least the largest real part of an eigenvalue, at most that of (J + J') / 2
    lo = max(float(np.max(np.linalg.eigvals(J).real)) for J in Js)
    hi = max(float(np.linalg.eigvalsh(_sym(J))[-1]) for J in Js)
    if hi - lo > 1e-9 * max(1.0, abs(hi)):
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if solve(mid, False) is not None else (mid, hi)
    if horizon is None and not hi < 0:
        raise ValueError(
            "the system is not found to be contracting, so the gap has no limit: give a horizon"
        )

    def badness(M):
        b = DeviationBound(M, _rate(M, Js), max(_size(M, H) for H in Hs))
        if horizon is not None:
            top = b.spread(horizon)
        elif b.rate[0] < 0:
            top = b.noise[0] ** 2 / (-2 * b.rate[0])
        else:
            return np.inf
        return top / float(np.linalg.eigvalsh(M)[0])

    eye = np.eye(n)
    far = 1.0 if horizon is None else hi + max(1.0 / horizon, abs(hi))
    rates = [hi * (1 - v) if horizon is None else hi + v * (far - hi) for v in
             (1e-6, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8)]  # fmt: skip
    found = [eye] + [P for P in (solve(c, True) for c in rates) if P is not None]
    best = min(found, key=badness)
    if not np.isfinite(badness(best)):
        raise ValueError("the semidefinite programs failed; give M")
    return best


# ------------------------------------------------------------------ plans of the grid method
def bound_along(certificate, times, states, level: float) -> DeviationBound:
    """The constants near one noise-free run, for noise that grows with the state: they hold while
    the random state is within ``level`` (M norm) of the run, which is enough for a statement
    about the whole run at that level (R-0141, item 5).

    ``certificate``: a :class:`~ddma.methods.moment_symbolic.MomentCertificate`, for its M, its
    decay without noise and its noise matrix :math:`g(x) = (F_i x + G_i)_i`. ``times`` (from 0,
    increasing) and ``states`` describe the run; between two of them the larger noise at the ends
    is used, so they must be dense. The noise size is
    :math:`\\|M^{1/2} g(x_t)\\| + \\sqrt a` ``level`` with
    :math:`\\sum_i F_i^\\top M F_i \\preceq a M`. The result refuses larger levels, times after the
    end of the run, and bounds at one time. The run must not react to the noise (inputs fixed in
    advance).
    """
    c = certificate
    t, X = np.asarray(times, dtype=float), np.atleast_2d(np.asarray(states, dtype=float))
    if t.ndim != 1 or len(t) != len(X) or len(t) < 2 or t[0] != 0:
        raise ValueError("give at least two times, from 0 on, and one state per time")
    if not level > 0:
        raise ValueError("the level must be > 0")
    root = np.linalg.cholesky(c.M).T
    g = np.einsum("iab,kb->kai", c.F, X) + c.G
    size = np.linalg.norm(root @ g, 2, axis=(1, 2)) if g.shape[2] else np.zeros(len(X))
    if g.shape[2]:  # rounding when M is close to singular
        slack = 10 * sum(g.shape[1:]) * np.finfo(float).eps
        size = size + slack * np.linalg.norm(root, 2) * np.linalg.norm(g, 2, axis=(1, 2))
    noise = (np.maximum(size[:-1], size[1:]) + np.sqrt(c.noise_share) * level) * (1 + _SLACK)
    near = Assumption(
        "constants_near_the_run",
        f"rate and noise size hold while the state is within {level:g} (M norm) of the "
        "noise-free run; the noise along it is read at the times given",
        certified=False,
    )
    rate = -c.kappa_flow / 2
    return DeviationBound(
        c.M, rate, noise, t[:-1], c.region, (near,), level=float(level), until=float(t[-1])
    )


def plan_probability(plan, level: float, *, substeps: int = 50) -> float:
    """A lower bound on the probability that the random state stays within ``level`` of a
    :class:`~ddma.methods.moment_symbolic.MomentPlan` at all its instants together. It bounds the
    gap to the noise-free run with :func:`bound_along` instead of an average; compare
    :meth:`~ddma.methods.moment_symbolic.MomentPlan.probability_all`. Neither is always better:
    this one wins when the wanted probability is high.

    The noise-free run is computed at ``substeps`` or more times per period, exactly for a linear
    system, else with Runge-Kutta steps; ValueError when twice as many steps give another run.
    That is a test, not a bound on the integration error. When the certificate holds on a region,
    the level is cut to the room that this run leaves.
    """
    cert = plan.model.certificate
    if not level > 0:
        raise ValueError("the level must be > 0")
    flow = float(np.max(plan.flow_gap))
    if len(plan.choices) == 0:
        return float(flow < level)
    room = cert.alpha_lo * (float(level) - flow)
    if not room > 0:
        return 0.0
    X = _noise_free(plan, int(substeps), 0.01 * room)
    t = np.linspace(0.0, plan.times[-1], len(X))
    if cert.region is not None:
        room = min(room, DeviationBound(cert.M, 0.0, 0.0, region=cert.region).room(X))
    return bound_along(cert, t, X, room).run_probability(room, t[-1]) if room > 0 else 0.0


def _noise_free(plan, substeps: int, allowed: float) -> np.ndarray:
    """The run without noise under a plan, at the same number of times in each period."""
    from ..core.statespace import rk4_step

    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    system, tau = plan.model.system, plan.model.tau
    linear = isinstance(system, LinearJumpDiffusion)
    start = np.atleast_2d(np.asarray(plan.x0, dtype=float))
    if linear:  # enough times to see the fastest part of the motion
        steps = max(substeps, int(np.ceil(10 * np.linalg.norm(system.A, 2) * tau)))
    else:
        steps = max(substeps, int(plan.model.substeps))

    def rhs(x, u, w):
        return system.drift_at(x, u if system.n_u else None)

    def run(N):
        x, out = start, [start]
        for u in plan.inputs:
            if linear:
                E, shift = _linear_step(system, u if system.n_u else None, tau / N)
            for _ in range(N):
                x = x @ E.T + shift if linear else rk4_step(rhs, x, u[None], None, tau / N, 1)
                out.append(x)
        return np.vstack(out)

    if linear:
        return run(steps)
    with np.errstate(over="ignore", invalid="ignore"):
        coarse, fine = run(steps), run(2 * steps)
        gap = plan.model.certificate.norm(fine[::2] - coarse)
    if not np.all(gap <= allowed):
        raise ValueError(f"{steps} Runge-Kutta steps per period are too few: increase substeps")
    return fine
