"""Random systems: noise with a law beside a worst-case disturbance (wave 6).

:class:`StochasticSystem` is the discrete-time system

.. math:: x^+ = f(x, u, w, \\varsigma),

where the noise :math:`\\varsigma` is drawn independently at every step from one law
(:mod:`ddma.core.system.noise`) and the disturbance :math:`w \\in W` is only known to lie in a set,
as everywhere else in ddma. For a fixed :math:`w` the next state has the stochastic kernel
:math:`\\kappa(A \\mid x, u, w) = \\Pr[f(x, u, w, \\varsigma) \\in A]`; with a disturbance the
system is the robust Markov decision process of Badings and Abate 2025
(`badings2025probabilistic`, Def. 5: kernel :math:`T_R(\\cdot \\mid x, u, v)` with
:math:`v` the disturbance), without one the Markov decision process of Haesaert
et al. 2017 (`haesaert2017verification`, Def. 1).

Two ways to give the dynamics:

- any function :math:`f(x, u, w, \\varsigma)`: the system can be simulated, produces data, and
  landing probabilities can be *estimated* (:meth:`StochasticSystem.estimate_landing`);
- the form :math:`x^+ = f_0(x, u, w) + s(x, u, w) \\odot \\varsigma`
  (:meth:`StochasticSystem.from_nominal`, :class:`AffineNoise`): a system without noise plus
  noise whose size may depend on the state (as in the gene model of Soudjani and Abate 2013,
  `soudjani2013adaptive`, eq. (6.2)). Landing probabilities are then
  *computed*, and so is their range over a cell:
  :meth:`StochasticSystem.landing_probability` and :meth:`StochasticSystem.landing_range`.
  The range is what an interval Markov model needs (Lahijanian et al. 2015,
  `lahijanian2015formal`, eqs. (9)-(10)).

The range reads the noise-free part only through a box that contains its successors, so any
box model of ddma serves: a linear system, a mixed-monotone or interval reachability oracle,
or a model learnt from data. The box covers every disturbance, so the range does too.

Modes that switch at random are one more kernel, offered by :class:`~ddma.core.JumpSystem`, a record
with one system of this kind per mode. Continuous-time random systems are another record, since this
one has a discrete time domain.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..bound.dynamics import BoxDynamics, PointDynamics
from ..capability import has, register_capability
from ..geometry.sets import Box
from .noise import BoxProbability, BoxProbabilityRange, GaussianNoise, clopper_pearson
from .statespace import (
    _checked,
    _iid_record,
    _observed_transitions,
    _PointSystem,
    _rows,
    _sample_set,
    _sample_uncertainty,
)
from .timedomain import DiscreteTime, Uncertainty

__all__ = [
    "AffineNoise",
    "LandingEstimate",
    "LandingProbability",
    "LandingRange",
    "LandingRanges",
    "LandingRangesPerInput",
    "StochasticDynamics",
    "StochasticSystem",
]


@register_capability
@runtime_checkable
class StochasticDynamics(Protocol):
    """Capability: random successors :math:`x^+ \\sim \\kappa(\\cdot \\mid x, u, w)`."""

    def sample_step(self, rng, x, u, w=None):
        """One random successor per row."""
        ...


@register_capability
@runtime_checkable
class LandingProbability(Protocol):
    """Capability: the probability of landing in a box from a point, computed."""

    def landing_probability(self, x, u, targets, w=None):
        """:math:`\\kappa(A \\mid x, u, w)` for box targets A."""
        ...


@register_capability
@runtime_checkable
class LandingRanges(Protocol):
    """Capability: bounds on the landing probability over cells of states and inputs and
    every disturbance."""

    def landing_range(self, x_lo, x_hi, u_lo, u_hi, targets, beta=None):
        """A :class:`LandingRange`."""
        ...


@register_capability
@runtime_checkable
class LandingRangesPerInput(Protocol):
    """Capability: over a box of inputs, how large the lower and how small the upper bound of
    :meth:`LandingRanges.landing_range` can be for a single input of the box."""

    def landing_range_per_input(self, x_lo, x_hi, u_lo, u_hi, targets):
        """A :class:`LandingRange` ``r`` with ``landing_range(x_lo, x_hi, u, u, targets)`` having
        ``lo <= r.lo`` and ``hi >= r.hi`` for every single input u of the box."""
        ...


@dataclass(frozen=True, eq=False)
class LandingRange:
    """Bounds ``lo <= kappa(A | x, u, w) <= hi`` for all x and u of a cell and all w in W.

    ``lo`` and ``hi`` have shape (K, J): K pairs of cells, J targets. ``beta`` is None when
    the law of the noise is known: the bounds then hold. For a law known only from samples
    each entry holds with probability at least :math:`1 - \\beta` over the samples, on its own
    (all :math:`M` entries together: :math:`1 - M \\beta`, union bound). This confidence is
    about the data and is never multiplied with the landing probabilities, which are about
    the system.
    """

    lo: np.ndarray
    hi: np.ndarray
    beta: float | None = None


@dataclass(frozen=True)
class LandingEstimate:
    """A landing probability estimated by simulation: ``frequency`` of ``n`` independent
    successors, and the Clopper-Pearson interval ``[lo, hi]``, which contains the true value
    with probability at least :math:`1 - \\beta`."""

    frequency: float
    lo: float
    hi: float
    beta: float
    n: int


def _few_corners(n: int) -> np.ndarray:
    """Corners of a box as masks (True: the upper end): all of them up to 6 dimensions, else the
    first and last one and those that differ from them in one coordinate."""
    if n <= 6:
        return np.array(list(np.ndindex(*(2,) * n)), bool).reshape(-1, n)
    one = np.eye(n, dtype=bool)
    return np.vstack([np.zeros((1, n), bool), one, ~one, np.ones((1, n), bool)])


@dataclass(frozen=True, eq=False)
class AffineNoise:
    """:math:`x^+ = f_0(x, u, w) + s(x, u, w) \\odot \\varsigma`, one noise coordinate per
    state (``s = 0`` for a state without noise).

    - ``nominal``: :math:`f_0` on rows.
    - ``scale``: None (:math:`s = 1`), a constant vector, or a function :math:`s(x, u, w) \\ge 0`
      on rows.
    - ``nominal_box``: ``(x_lo, x_hi, u_lo, u_hi) -> (lo, hi)`` on rows, a box that contains
      :math:`f_0(x, u, w)` for all x, u of the boxes and all :math:`w \\in W` (the model
      contract, :class:`~ddma.core.BoxDynamics`), or None: then no range over a cell.
    - ``scale_box``: the same for a scale function.
    - ``box_for``: ``W -> nominal_box`` for another disturbance box ``W``, or None
      (:meth:`StochasticSystem.with_disturbance`).
    - ``clip_to``: a box; a state that would leave it stays on its boundary
      (`dutreix2021specification`, Sec. VII), or None. ddma cuts each coordinate on its own;
      the source does not say how.
    """

    nominal: Callable
    scale: Any = None
    nominal_box: Callable | None = None
    scale_box: Callable | None = None
    clip_to: Box | None = None
    box_for: Callable | None = None

    def __post_init__(self):
        if self.scale is not None and not callable(self.scale):
            s = np.atleast_1d(np.array(self.scale, dtype=float))
            if s.ndim != 1 or not np.all(np.isfinite(s)) or np.any(s < 0):
                raise ValueError("a constant noise scale is a finite vector with entries >= 0")
            s.setflags(write=False)
            object.__setattr__(self, "scale", s)
        if self.scale_box is not None and not callable(self.scale):
            raise ValueError("scale_box goes with a scale function")

    @property
    def has_range(self) -> bool:
        """True when shift and scale can be bounded over a cell."""
        return self.nominal_box is not None and (not callable(self.scale) or
                                                 self.scale_box is not None)  # fmt: skip

    def scale_at(self, X, U, W) -> np.ndarray:
        """:math:`s(x, u, w)` on rows; ValueError when it is negative."""
        k, n = X.shape
        if self.scale is None:
            return np.ones((k, n))
        if not callable(self.scale):
            return np.broadcast_to(self.scale, (k, n))
        s = _checked(self.scale(X, U, W), k, n)
        if not np.all(s >= 0):
            raise ValueError("the noise scale must be >= 0 (it was negative or NaN)")
        return s

    def scale_bounds(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Bounds of the scale over boxes of states and inputs and every disturbance."""
        k, n = x_lo.shape
        if callable(self.scale):
            lo, hi = self.scale_box(x_lo, x_hi, u_lo, u_hi)
            return _checked(lo, k, n), _checked(hi, k, n)
        s = np.ones((k, n)) if self.scale is None else np.broadcast_to(self.scale, (k, n))
        return s, s

    def __call__(self, X, U, W, S) -> np.ndarray:
        """The successors on rows."""
        k, n = X.shape
        out = _checked(self.nominal(X, U, W), k, n) + self.scale_at(X, U, W) * S
        return out if self.clip_to is None else np.clip(out, self.clip_to.lo, self.clip_to.hi)

    def pull_back(self, lo, hi) -> tuple:
        """The targets before clipping: ``(lo, hi, reachable)`` with
        :math:`\\operatorname{clip}(y) \\in [lo, hi]` iff :math:`y` lies in the returned box
        (for a reachable target; one outside ``clip_to`` is never reached) [elementary]."""
        if self.clip_to is None:
            return lo, hi, np.ones(lo.shape[0], dtype=bool)
        D = self.clip_to
        reachable = np.all((lo <= D.hi) & (hi >= D.lo), axis=1)
        return np.where(lo <= D.lo, -np.inf, lo), np.where(hi >= D.hi, np.inf, hi), reachable


def _boxes(targets, n: int) -> tuple:
    """``(lo, hi, single)`` of a Box, a list of boxes or a pair of corner arrays."""
    single = isinstance(targets, Box)
    if single:
        lo, hi = targets.lo[None], targets.hi[None]
    elif isinstance(targets, (list, tuple)) and targets and all(
        isinstance(t, Box) for t in targets
    ):  # fmt: skip
        lo, hi = np.array([t.lo for t in targets]), np.array([t.hi for t in targets])
    elif isinstance(targets, (list, tuple)) and len(targets) == 2:
        lo, hi = (np.atleast_2d(np.asarray(t, dtype=float)) for t in targets)
    else:
        raise TypeError("targets must be a Box, a list of boxes, or a pair (lo, hi) of rows")
    if lo.shape != hi.shape or lo.shape[1] != n:
        raise ValueError(f"the targets must be boxes of dimension {n}")
    return lo, hi, single


def _as_noise(noise) -> Uncertainty:
    if isinstance(noise, Uncertainty):
        if noise.distribution is None:
            raise ValueError(
                "random noise needs a law (Uncertainty.distribution); a set without a law is "
                "a worst-case disturbance: give it as disturbance="
            )
        return noise
    if not callable(getattr(noise, "sample", None)) or not hasattr(noise, "dim"):
        raise TypeError("noise must be a law with dim and sample(rng, n) (ddma.core.system.noise)")
    if hasattr(noise, "contains"):
        raise TypeError(
            "noise is a set, not a law: use UniformNoise(box) for uniform noise, or give the "
            "set as disturbance= for the worst case"
        )
    return Uncertainty(getattr(noise, "support", None), noise)


class _BoxFor:
    """``W -> successor_box`` of a noise-free system with the disturbance box ``W`` (a class, so
    that the record pickles)."""

    def __init__(self, nominal):
        self.nominal = nominal

    def __call__(self, W):
        return replace(self.nominal, disturbance=W).successor_box


@dataclass(frozen=True, eq=False)
class StochasticSystem(_PointSystem):
    """:math:`x^+ = f(x, u, w, \\varsigma)` with random noise :math:`\\varsigma` and an optional
    worst-case disturbance :math:`w` (see the module).

    Parameters
    ----------
    dynamics : ``f(x, u, w, s)`` on rows, or an :class:`AffineNoise`.
    noise : the law of :math:`\\varsigma` (:mod:`ddma.core.system.noise`), or an
        :class:`~ddma.core.Uncertainty` with a distribution. Draws are independent over time
        and of the state, the input and the disturbance; the disturbance is chosen before
        the noise of the step is drawn (`badings2025probabilistic`, Defs. 5, 6).
    disturbance : the set :math:`W` (worst case), as in :class:`~ddma.core.DiscreteTimeSystem`;
        a law given here is not used by the landing probabilities.
    state_space, input_space, n_w, output_space, initial, time, measurement_noise, output_map,
    name and the labels : as in :class:`~ddma.core.DiscreteTimeSystem`.

    It does not offer :class:`~ddma.core.PointDynamics`: its successor is random, so methods
    for worst-case systems refuse it (:class:`~ddma.core.Scope`), and :meth:`step` asks for
    the noise value.
    """

    dynamics: Callable = None
    state_space: Any = None
    input_space: Any = None
    noise: Any = None
    disturbance: Any = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()

    def __post_init__(self):
        if not callable(self.dynamics):
            raise TypeError("dynamics must be callable f(x, u, w, s) or an AffineNoise")
        if self.noise is None:
            raise ValueError("a StochasticSystem needs noise; without it use DiscreteTimeSystem")
        if not isinstance(self.time, DiscreteTime):
            raise TypeError("a StochasticSystem has a DiscreteTime time domain")
        object.__setattr__(self, "noise", _as_noise(self.noise))
        super().__post_init__()
        form = self.noise_form
        if form is not None:
            if self.n_noise != self.n_x:
                raise ValueError(
                    f"AffineNoise has one noise coordinate per state ({self.n_x}), the law has "
                    f"{self.n_noise} (use noise_matrix in from_nominal)"
                )
            if isinstance(form.scale, np.ndarray) and form.scale.size not in (1, self.n_x):
                raise ValueError(f"the noise scale must have {self.n_x} entries")
            if form.clip_to is not None and not (
                isinstance(form.clip_to, Box) and form.clip_to.dim == self.n_x
            ):
                raise ValueError(f"clip_to must be a Box of dimension {self.n_x}")

    @classmethod
    def from_nominal(cls, nominal, noise, *, scale=None, noise_matrix=None, nominal_box=None,
                     scale_box=None, clip_to=None, name=None):  # fmt: skip
        """:math:`x^+ = f_0(x, u, w) + s(x, u, w) \\odot \\varsigma` (or :math:`+ G \\varsigma`)
        from a system without noise.

        - ``nominal``: a discrete-time system with :class:`~ddma.core.PointDynamics`; its
          spaces, disturbance, time, outputs and labels are kept.
        - ``scale``: see :class:`AffineNoise`; ``scale_box`` its bounds over a cell.
        - ``noise_matrix``: a constant matrix G (n_x, n_noise) instead of a scale; for
          Gaussian noise without a cut-off (:meth:`~ddma.core.GaussianNoise.image`).
        - ``nominal_box``: a :class:`~ddma.core.BoxDynamics` or a function with the
          signature of its ``successor_box`` that bounds :math:`f_0` over a cell and every
          disturbance; default: the nominal system's own, when it offers one.
        - ``clip_to``: see :class:`AffineNoise`.
        """
        if getattr(nominal, "noise", None) is not None:
            raise TypeError("the nominal system already has random noise")
        if not has(nominal, PointDynamics) or not isinstance(nominal.time, DiscreteTime):
            raise TypeError("the nominal system must be a discrete-time system with step")
        if noise_matrix is not None:
            if scale is not None:
                raise ValueError("give scale or noise_matrix, not both")
            law = getattr(noise, "distribution", None) or noise
            if not isinstance(law, GaussianNoise):
                raise TypeError("noise_matrix needs GaussianNoise")
            noise = law.image(noise_matrix)
        box_for = None
        if nominal_box is None and has(nominal, BoxDynamics):
            nominal_box = nominal
            box_for = _BoxFor(nominal) if is_dataclass(nominal) else None
        if nominal_box is not None and has(nominal_box, BoxDynamics):
            nominal_box = nominal_box.successor_box
        return cls(
            AffineNoise(nominal.step, scale, nominal_box, scale_box, clip_to, box_for),
            nominal.state_space,
            nominal.input_space,
            noise=noise,
            disturbance=nominal.disturbance,
            n_w=nominal.n_w,
            output_space=nominal.output_space,
            initial=nominal.initial,
            time=nominal.time,
            measurement_noise=nominal.measurement_noise,
            output_map=nominal.output_map,
            name=nominal.name if name is None else name,
            state_names=getattr(nominal, "state_names", ()),
            input_names=getattr(nominal, "input_names", ()),
            disturbance_names=getattr(nominal, "disturbance_names", ()),
        )

    def with_disturbance(self, W: Box) -> StochasticSystem:
        """The same system with the disturbance box ``W`` instead of its own: the ranges of
        :meth:`landing_range` then hold for every :math:`w \\in W`. ``W`` may be larger than the own
        set only when the noise-free part came with box successors of its own
        (:meth:`from_nominal` without ``nominal_box``) and the noise scale is constant;
        ValueError otherwise."""
        if not isinstance(W, Box) or W.dim != self.n_w:
            raise ValueError(f"W must be a box of dimension {self.n_w}")
        form = self.noise_form
        own = None if self.disturbance is None else self.disturbance.support
        smaller = isinstance(own, Box) and bool(np.all(W.lo >= own.lo) and np.all(W.hi <= own.hi))
        new = form
        if form is None:
            if not smaller:
                raise ValueError("ddma cannot say what this system does outside its own set")
        else:
            if form.scale_box is not None and not smaller:
                raise ValueError("scale_box is only known for the system's own disturbance set")
            if form.box_for is not None:
                new = replace(form, nominal_box=form.box_for(W))
            elif form.nominal_box is not None and not smaller:
                raise ValueError("nominal_box is only known for the system's own disturbance set")
        return replace(self, dynamics=self.dynamics if form is None else new, disturbance=W)

    # ------------------------------------------------------------------ structure
    @property
    def law(self):
        """The law of the noise."""
        return self.noise.distribution

    @property
    def n_noise(self) -> int:
        """Number of noise coordinates."""
        return int(self.law.dim)

    @property
    def noise_form(self) -> AffineNoise | None:
        """The :class:`AffineNoise` the system was built from, or None."""
        return self.dynamics if isinstance(self.dynamics, AffineNoise) else None

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: random successors; landing probabilities when
        the noise enters as :class:`AffineNoise` and its law gives box probabilities; their
        range when shift and scale are bounded over a cell."""
        out = [StochasticDynamics]
        form = self.noise_form
        if form is not None and has(self.law, BoxProbability):
            out.append(LandingProbability)
        if form is not None and form.has_range and has(self.law, BoxProbabilityRange):
            out.append(LandingRanges)
            # the statement is about this landing_range, not about one of a subclass
            own = type(self).landing_range is StochasticSystem.landing_range
            if own and has(self.law, BoxProbability):
                out.append(LandingRangesPerInput)
        return tuple(out)

    # ------------------------------------------------------------------ simulation
    def _point_rows(self, x, u, w):
        single = np.ndim(x) <= 1
        X = np.asarray(x, dtype=float)
        k = 1 if single else X.shape[0]
        return (
            _rows(X, k, self.n_x, "x"),
            _rows(u, k, self.n_u, "u"),
            _rows(w, k, self.n_w, "w"),
            single,
        )

    def step(self, x, u, w=None, noise=None) -> np.ndarray:
        """:math:`f(x, u, w, \\varsigma)` for a given noise value, one point or rows. ``w``
        defaults to zero as in :meth:`~ddma.core.DiscreteTimeSystem.step`; the noise has no
        default (TypeError), so that no caller takes the system for a noise-free one."""
        if noise is None:
            raise TypeError(
                "a random system needs a noise value: step(x, u, w, noise), or draw one with "
                "sample_step(rng, x, u, w)"
            )
        X, U, W, single = self._point_rows(x, u, w)
        S = _rows(noise, X.shape[0], self.n_noise, "noise")
        out = _checked(self.dynamics(X, U, W, S), X.shape[0], self.n_x)
        return out[0] if single else out

    def sample_step(self, rng, x, u, w=None) -> np.ndarray:
        """A random successor of one point, or one per row (independent draws)."""
        k = 1 if np.ndim(x) <= 1 else np.shape(x)[0]
        return self.step(x, u, w, self.law.sample(rng, k))

    def simulate(self, x0, inputs, disturbances=None, noise=None, *, rng=None) -> np.ndarray:
        """Trajectory :math:`x_0, \\dots, x_N`, shape (N + 1, n_x), for ``inputs`` (N, n_u),
        ``disturbances`` (N, n_w; zero if omitted) and the ``noise`` values (N, n_noise), or
        noise drawn with ``rng``."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2:
            inputs = inputs.reshape(-1, self.n_u)
        N = inputs.shape[0]
        if (noise is None) == (rng is None):
            raise TypeError("give the noise values or a random generator rng, not both")
        W = _rows(disturbances, N, self.n_w, "disturbances") if N else np.zeros((0, self.n_w))
        S = self.law.sample(rng, N) if noise is None else noise
        S = _rows(S, N, self.n_noise, "noise") if N else np.zeros((0, self.n_noise))
        xs = np.empty((N + 1, self.n_x))
        xs[0] = np.asarray(x0, dtype=float).reshape(self.n_x)
        for k in range(N):
            xs[k + 1] = self.step(xs[k], inputs[k], W[k], S[k])
        return xs

    def sample_transitions(self, rng, n: int, *, states=None, inputs=None):
        """``n`` random transitions as a :class:`~ddma.core.TransitionData`, drawn as in
        :meth:`ddma.core.DiscreteTimeSystem.sample_transitions` (states, inputs, disturbance),
        then the noise from its law, which the record keeps as ``laws["noise"]``, then the
        measurement errors, if any."""
        n = int(n)
        Xs = self.state_space if states is None else states
        Us = self.input_space if inputs is None else inputs
        X = _sample_set(Xs, rng, n, "the states")
        U = _sample_set(Us, rng, n, "the inputs")
        W = _sample_uncertainty(self.disturbance, rng, n, self.n_w)
        S = self.law.sample(rng, n)
        return _observed_transitions(
            self, rng, X, U, self.step(X, U, W, S), _iid_record(self, Xs, Us)
        )

    # ------------------------------------------------------------------ landing
    def _form(self, what: str) -> AffineNoise:
        form = self.noise_form
        if form is None:
            raise TypeError(
                f"{what} needs the form f0(x, u, w) + s(x, u, w) * noise "
                "(StochasticSystem.from_nominal); for other dynamics use estimate_landing"
            )
        return form

    def landing_probability(self, x, u, targets, w=None) -> np.ndarray:
        """:math:`\\kappa(A \\mid x, u, w)`, the probability that the successor lies in the
        box :math:`A`.

        ``x`` one state or K rows, ``u`` and ``w`` alike; ``targets`` a
        :class:`~ddma.core.Box`, a list of boxes, or a pair of corner arrays (J, n_x).
        Returns shape (K, J), without the first axis for a single state and without the last
        for a single :class:`~ddma.core.Box`. A system with a disturbance needs its value ``w``
        (the probability depends on it); :meth:`landing_range` covers all of them.
        """
        form = self._form("landing_probability")
        if not has(self.law, BoxProbability):
            self._refuse_law()
        if self.n_w and w is None:
            raise TypeError(
                "the landing probability depends on the disturbance: give w, or bound it over "
                "every disturbance with landing_range"
            )
        X, U, W, one_x = self._point_rows(x, u, w)
        lo, hi, one_a = _boxes(targets, self.n_x)
        lo, hi, reachable = form.pull_back(lo, hi)
        m = _checked(form.nominal(X, U, W), X.shape[0], self.n_x)
        p = self.law.box_probability(lo, hi, m, form.scale_at(X, U, W)) * reachable
        p = p[0] if one_x else p
        return p[..., 0] if one_a else p

    def _refuse_law(self):
        if isinstance(self.law, GaussianNoise):
            self.law._need_independent()
        raise TypeError(
            f"the law {type(self.law).__name__} gives no probabilities; if it stands for a set of "
            "laws, build the system with one of them, and if the noise is known from samples, use "
            "landing_range with a confidence parameter beta or estimate_landing"
        )

    def landing_range(self, x_lo, x_hi, u_lo, u_hi, targets, beta=None) -> LandingRange:
        """Bounds on :math:`\\kappa(A \\mid x, u, w)` over all :math:`x \\in [x_{lo}, x_{hi}]`,
        :math:`u \\in [u_{lo}, u_{hi}]` and :math:`w \\in W`, for K rows of cells and J targets
        (as in :meth:`landing_probability`); a :class:`LandingRange` with arrays (K, J).

        The successor without noise and the noise scale are enclosed in boxes, and the
        probability is minimised and maximised exactly over those boxes
        (:meth:`~ddma.core.IndependentNoise.box_range`, ``R-0090``). The result is sound when
        the boxes are; it is exact when shift and scale take every value of their boxes, and
        otherwise wider than the true range (a linear system that couples its states maps a
        cell to a parallelogram, not a box). ``beta``: required for a law known only from
        samples, see :class:`LandingRange`.
        """
        form = self._form("landing_range")
        if not has(self.law, BoxProbabilityRange):
            self._refuse_law()
        if not form.has_range:
            raise TypeError(
                "landing_range needs bounds of the noise-free successor (nominal_box) and of a "
                "noise scale function (scale_box) over a cell"
            )
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (x_lo, x_hi))
        k = x_lo.shape[0]
        if x_hi.shape != x_lo.shape or x_lo.shape[1] != self.n_x:
            raise ValueError(f"the state cells need {self.n_x} columns and equal shapes")
        u_lo, u_hi = _rows(u_lo, k, self.n_u, "u_lo"), _rows(u_hi, k, self.n_u, "u_hi")
        if not (np.all(x_lo <= x_hi) and np.all(u_lo <= u_hi)):
            raise ValueError("landing_range needs lo <= hi")
        lo, hi, _ = _boxes(targets, self.n_x)
        lo, hi, reachable = form.pull_back(lo, hi)
        m = form.nominal_box(x_lo, x_hi, u_lo, u_hi)
        s = form.scale_bounds(x_lo, x_hi, u_lo, u_hi)
        p_lo, p_hi = self.law.box_range(lo, hi, m[0], m[1], s[0], s[1], beta=beta)
        exact = has(self.law, BoxProbability)
        return LandingRange(p_lo * reachable, p_hi * reachable, None if exact else float(beta))

    def landing_range_per_input(self, x_lo, x_hi, u_lo, u_hi, targets) -> LandingRange:
        """What :meth:`landing_range` can at most say for *one* input of a box of inputs. For every
        single input :math:`u \\in [u_{lo}, u_{hi}]` the numbers ``lo`` and ``hi`` that
        ``landing_range(x_lo, x_hi, u, u, targets)`` returns satisfy ``lo <= r.lo`` and
        ``hi >= r.hi``. So ``r`` bounds what choosing the input well can gain (``R-0269``, item 2);
        it is *not* a range of the landing probability, and ``r.lo > r.hi`` is possible.

        Shift and noise scale of the cell under :math:`u` fill a box, which contains their values at
        a few states of the cell (its corners). From the ranges of these values over the inputs
        follows, for each :math:`u`, a point of that box, or a box inside it. The numbers come
        closer to those of a single input when the box of inputs shrinks, if the extreme shifts and
        scales are attained at the corners, as for a linear system. With a disturbance, or when an
        extreme shift lies inside the cell, a gap remains. The law must be known. The inequalities
        hold up to rounding, which matters only where a shift without noise lies exactly on the side
        of a target."""
        form = self._form("landing_range_per_input")
        if not has(self, LandingRangesPerInput):
            raise TypeError(
                "landing_range_per_input needs a known law, bounds of the noise-free successor "
                "over a cell, and the landing_range of StochasticSystem"
            )
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (x_lo, x_hi))
        k, n = x_lo.shape
        u_lo, u_hi = _rows(u_lo, k, self.n_u, "u_lo"), _rows(u_hi, k, self.n_u, "u_hi")
        first, last = np.full((k, 2 * n), np.inf), np.full((k, 2 * n), -np.inf)
        for corner in _few_corners(n):
            x = np.where(corner, x_hi, x_lo)
            m, s = form.nominal_box(x, x, u_lo, u_hi), form.scale_bounds(x, x, u_lo, u_hi)
            # the box of u starts below every value in it, and ends above it
            first = np.minimum(first, np.hstack([m[1], s[1]]))
            last = np.maximum(last, np.hstack([m[0], s[0]]))
        inside = first <= last  # then [first, last] lies in the box of every u
        middle = 0.5 * (first + last)
        whole = inside.all(axis=1)[:, None]
        # otherwise the box of u has a point with these coordinates
        a = np.where(whole, first, np.where(inside, middle, last))
        b = np.where(whole, last, np.where(inside, middle, first))
        lo, hi, _ = _boxes(targets, n)
        lo, hi, reachable = form.pull_back(lo, hi)
        least, most = self.law.box_range(
            lo, hi, a[:, :n], b[:, :n], np.maximum(a[:, n:], 0.0), b[:, n:]
        )
        least, most = least * reachable, most * reachable
        # box_range moves its ends outwards by rounding; that of the single input does so too
        return LandingRange(np.where(whole, least, most), np.where(whole, most, least))

    def estimate_landing(self, rng, x, u, target, n: int, beta: float, w=None) -> LandingEstimate:
        """The probability of landing in ``target`` (any set with ``contains``) from one point,
        estimated from ``n`` simulated successors, with its Clopper-Pearson interval. Works
        for every law and every :math:`f`; it is an estimate at one point, not a bound over a
        cell. Not for a law known from samples (:class:`~ddma.core.SampledNoise`): simulating
        it draws from the samples, not from the true law."""
        if not has(self.law, BoxProbability) and has(self.law, BoxProbabilityRange):
            raise TypeError(
                "the law is known only from samples: simulation would treat them as the true "
                "law; use landing_range with beta"
            )
        if self.n_w and w is None:
            raise TypeError("the landing probability depends on the disturbance: give w")
        x = np.asarray(x, dtype=float).reshape(1, self.n_x)
        n = int(n)
        got = self.sample_step(rng, np.repeat(x, n, axis=0), u, w)
        k = int(np.sum(np.asarray(target.contains(got))))
        lo, hi = clopper_pearson(k, n, beta)
        return LandingEstimate(k / n, float(lo), float(hi), float(beta), n)

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = super().to_dict()
        out["n_noise"] = self.n_noise
        out["noise"] = self.law.to_dict() if hasattr(self.law, "to_dict") else None
        return out
