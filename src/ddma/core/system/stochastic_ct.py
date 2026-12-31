"""Random systems in continuous time: Brownian noise and random jumps (wave 6, R-0107).

:class:`JumpDiffusionSystem` is

.. math::

    dx = f(x, u, w)\\,dt + g(x, u, w)\\,dB + \\sum_j r_j(x)\\,dp_j,

where :math:`B` is a vector of independent standard Brownian motions and :math:`p_j` counts
the jumps of kind :math:`j`, which arrive at rate :math:`\\lambda_j(x)`: at a jump the state
moves from :math:`x` to :math:`x + r_j(x)` (Julius and Pappas 2009,
`julius2009approximations`, Sec. II-A; without jumps and disturbance the stochastic control
system of Zamani et al. 2014, `zamani2014symbolic`, Sec. II). The disturbance
:math:`w \\in W` is only known to lie in a set, as everywhere else in ddma. The input and the
disturbance may react to the past of the run, never to its future noise.

What everything else is built on is the *generator*, the average rate of change of
a function :math:`V` along the runs (`julius2009approximations`, eq. (23)):

.. math::

    \\mathcal L V = \\nabla V \\cdot f + \\tfrac12 \\operatorname{tr}(g^\\top \\nabla^2 V\\, g)
    + \\sum_j \\lambda_j(x) \\bigl(V(x + r_j(x)) - V(x)\\bigr).

:mod:`ddma.core.certificate.supermartingale` turns a bound on :math:`\\mathcal L V` into guarantees.

:class:`LinearJumpDiffusion` is the linear case, with exact means and covariances
(:meth:`LinearJumpDiffusion.moments`) and, for noise that does not depend on the state, an
exact sampled system in discrete time, a :class:`~ddma.core.StochasticSystem` that every
discrete-time method can take. :func:`joint_system` runs two systems side by side on the *same*
Brownian motions and jump times, which is how two random systems are compared
(`julius2009approximations`, eqs. (10)-(11)).

These records offer neither :class:`~ddma.core.VectorField` nor
:class:`~ddma.core.PointDynamics`, so methods for systems without noise refuse them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..capability import register_capability
from ..geometry.sets import same_set
from .exponential import ExponentialOutOfRange, linear_flow, matrix_exponential
from .noise import GaussianNoise
from .statespace import (
    LinearSystem,
    _batch,
    _checked,
    _keep_outputs,
    _LinearOutput,
    _matrix,
    _names,
    _PointSystem,
    _rows,
)
from .stochastic import StochasticSystem
from .systems import identity_output
from .timedomain import ContinuousTime, DiscreteTime, SampledFrom

__all__ = [
    "Generator",
    "Jump",
    "JumpDiffusionSystem",
    "LinearJump",
    "LinearJumpDiffusion",
    "Quadratic",
    "joint_system",
]


@register_capability
@runtime_checkable
class Generator(Protocol):
    """Capability: the generator :math:`\\mathcal L V` of a random system in continuous time."""

    def generator(self, V, x, u=None, w=None):
        """:math:`(\\mathcal L V)(x, u, w)` per row."""
        ...


@dataclass(frozen=True, eq=False)
class Quadratic:
    """:math:`V(x) = x^\\top M x` on rows, with its derivatives (``M`` is made symmetric)."""

    M: Any

    def __post_init__(self):
        M = np.atleast_2d(np.asarray(self.M, dtype=float))
        if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.all(np.isfinite(M)):
            raise ValueError("M must be a finite square matrix")
        M = 0.5 * (M + M.T)
        M.setflags(write=False)
        object.__setattr__(self, "M", M)

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.sum((x @ self.M) * x, axis=-1)

    @property
    def dim(self) -> int:
        """Number of coordinates of :math:`x`."""
        return self.M.shape[0]

    @cached_property
    def is_semidefinite(self) -> bool:
        """Whether :math:`V` has no negative value (exact for the stored numbers)."""
        from ..geometry._exact_matrices import Dyadic, is_psd

        return is_psd(Dyadic.of(self.M).ints)

    def gradient(self, x) -> np.ndarray:
        """:math:`2 M x` per row."""
        return 2.0 * np.asarray(x, dtype=float) @ self.M

    def hessian(self, x) -> np.ndarray:
        """:math:`2 M` per row."""
        return np.broadcast_to(2.0 * self.M, (np.shape(x)[0], *self.M.shape))

    def bounds(self, lo, hi) -> tuple:
        """Per row numbers ``(low, high)`` with ``low`` :math:`\\le V(x) \\le` ``high`` for
        :math:`x \\in [lo, hi]` (finite boxes; not directed against rounding). With the centre
        :math:`c` and the half-widths :math:`r`, :math:`V(c + d) = c^\\top M c + 2 (M c)^\\top d +
        d^\\top M d` with :math:`|(M c)^\\top d| \\le |M c|^\\top r` and :math:`|d^\\top M d| \\le
        r^\\top |M| r`; the last term is not negative for a positive semidefinite :math:`M`
        [elementary]."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        mid = self(c)
        slope = 2.0 * np.sum(np.abs(c @ self.M) * r, axis=1)
        square = np.sum((r @ np.abs(self.M)) * r, axis=1)
        low = mid - slope - (0.0 if self._semidefinite else square)
        return (np.maximum(low, 0.0) if self._semidefinite else low), mid + slope + square

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "quadratic", "M": self.M.tolist()}

    @cached_property
    def _semidefinite(self) -> bool:
        w = np.linalg.eigvalsh(self.M)
        return bool(w[0] > 1e-12 * max(abs(w[-1]), 1.0))


def _derivatives(V, X) -> tuple:
    """Gradient and Hessian of ``V`` on rows: its own when it has them, else central
    differences (a numerical value, about 6 digits; for checks, not for proofs)."""
    k, n = X.shape
    grad, hess = getattr(V, "gradient", None), getattr(V, "hessian", None)
    if grad is not None and hess is not None:
        return np.asarray(grad(X), dtype=float), np.asarray(hess(X), dtype=float)
    h = 1e-4 * np.maximum(1.0, np.abs(X))
    eye = np.eye(n)
    G, H = np.empty((k, n)), np.empty((k, n, n))
    v0 = _values(V, X)
    for i in range(n):
        ei = h[:, [i]] * eye[i]
        up, dn = _values(V, X + ei), _values(V, X - ei)
        G[:, i] = (up - dn) / (2 * h[:, i])
        H[:, i, i] = (up - 2 * v0 + dn) / h[:, i] ** 2
        for j in range(i):
            ej = h[:, [j]] * eye[j]
            mixed = (
                _values(V, X + ei + ej)
                - _values(V, X + ei - ej)
                - _values(V, X - ei + ej)
                + _values(V, X - ei - ej)
            )
            H[:, i, j] = H[:, j, i] = mixed / (4 * h[:, i] * h[:, j])
    return G, H


def _values(V, X) -> np.ndarray:
    v = np.asarray(V(X), dtype=float)
    if v.size != X.shape[0]:
        raise ValueError(f"V returned shape {v.shape}, expected one value for {X.shape[0]} rows")
    return v.reshape(X.shape[0])


@dataclass(frozen=True, eq=False)
class Jump:
    """Random jumps :math:`x \\to x + r(x)` at rate :math:`\\lambda(x)` (jumps per unit of time).

    ``rate``: a number :math:`\\ge 0`, or a function of rows of states. ``displacement``: a
    function of rows of states. It is how far the state moves, not where it lands.
    """

    rate: Any
    displacement: Callable

    def __post_init__(self):
        if not callable(self.rate):
            object.__setattr__(self, "rate", _rate(self.rate))
        if not callable(self.displacement):
            raise TypeError("displacement must be callable r(x) on rows (for r(x) = R x + r use "
                            "LinearJump)")  # fmt: skip

    def rate_at(self, X) -> np.ndarray:
        """:math:`\\lambda(x)` per row; ValueError when it is negative or not finite."""
        if not callable(self.rate):
            return np.full(X.shape[0], self.rate)
        lam = np.asarray(self.rate(X), dtype=float).reshape(-1)
        if lam.shape != (X.shape[0],) or not np.all(np.isfinite(lam)) or np.any(lam < 0):
            raise ValueError("a jump rate is one finite number >= 0 per row")
        return lam


@dataclass(frozen=True, eq=False)
class LinearJump:
    """Jumps :math:`x \\to x + R x + r` at a constant rate :math:`\\lambda`."""

    rate: float
    R: Any
    r: Any = None

    def __post_init__(self):
        R = _matrix(self.R, None, "R")
        n = R.shape[0]
        if R.shape != (n, n):
            raise ValueError(f"R must be square, got shape {R.shape}")
        r = np.zeros(n) if self.r is None else np.array(self.r, dtype=float).reshape(n)
        r.setflags(write=False)
        for k, v in (("rate", _rate(self.rate)), ("R", R), ("r", r)):
            object.__setattr__(self, k, v)

    def displacement(self, X) -> np.ndarray:
        """:math:`R x + r` per row."""
        return X @ self.R.T + self.r

    def rate_at(self, X) -> np.ndarray:
        """The rate, once per row."""
        return np.full(X.shape[0], self.rate)


def _rate(lam) -> float:
    lam = float(lam)
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError("a jump rate is a finite number >= 0")
    return lam


def _signal(s, k: int, n: int, name: str) -> Callable:
    """A signal ``(t, X) -> rows``: a function of time and state, or a constant."""
    if callable(s):
        return lambda t, X: _rows(s(t, X), k, n, name)
    v = _rows(s, k, n, name)
    return lambda t, X: v


@dataclass(frozen=True, eq=False)
class JumpDiffusionSystem(_PointSystem):
    """:math:`dx = f(x, u, w) dt + g(x, u, w) dB + \\sum_j r_j(x) dp_j` (see the module).

    Parameters
    ----------
    drift : :math:`f(x, u, w)` on rows, returns (k, n_x).
    diffusion : :math:`g(x, u, w)` on rows, returns (k, n_x, n_brownian); None: no Brownian
        noise.
    n_brownian : number of Brownian motions (required with ``diffusion``).
    jumps : a sequence of :class:`Jump` or :class:`LinearJump`.
    state_space, input_space, disturbance, n_w, output_space, initial, measurement_noise,
    output_map, name and the labels : as in :class:`~ddma.core.ContinuousTimeSystem`.

    That the equation has one solution for all times is an assumption on the functions
    (Lipschitz and of linear growth, for example); ddma does not check it.
    """

    drift: Callable = None
    state_space: Any = None
    input_space: Any = None
    diffusion: Callable | None = None
    n_brownian: int = 0
    jumps: tuple = ()
    disturbance: Any = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=ContinuousTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()

    def __post_init__(self):
        if not callable(self.drift):
            raise TypeError("drift must be callable f(x, u, w)")
        self._check_noise()
        super().__post_init__()

    def _check_noise(self):
        if not isinstance(self.time, ContinuousTime):
            raise TypeError("a random system with a drift has a ContinuousTime time domain")
        jumps = (self.jumps,) if isinstance(self.jumps, (Jump, LinearJump)) else tuple(self.jumps)
        if not all(isinstance(j, (Jump, LinearJump)) for j in jumps):
            raise TypeError("jumps must be Jump or LinearJump records")
        object.__setattr__(self, "jumps", jumps)
        if (self.diffusion is None) != (int(self.n_brownian) == 0):
            raise ValueError("give diffusion and n_brownian >= 1 together, or neither")
        if self.diffusion is None and not jumps:
            raise ValueError("a random system needs noise; without it use ContinuousTimeSystem")

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: the generator."""
        return (Generator,)

    # ------------------------------------------------------------------ pieces
    def drift_at(self, x, u=None, w=None) -> np.ndarray:
        """:math:`f(x, u, w)` for one point or rows; ``u`` and ``w`` default to zero."""
        X, U, W, single = _batch(self, x, u, w)
        out = _checked(self.drift(X, U, W), X.shape[0], self.n_x)
        return out[0] if single else out

    def diffusion_at(self, x, u=None, w=None) -> np.ndarray:
        """:math:`g(x, u, w)`, shape (n_x, n_brownian), or one such matrix per row."""
        X, U, W, single = _batch(self, x, u, w)
        want = (X.shape[0], self.n_x, int(self.n_brownian))
        if self.diffusion is None:
            out = np.zeros(want)
        else:
            out = np.asarray(self.diffusion(X, U, W), dtype=float)
            if out.shape != want:
                raise ValueError(f"diffusion returned shape {out.shape}, expected {want}")
        return out[0] if single else out

    def generator(self, V, x, u=None, w=None):
        """:math:`\\mathcal L V` at one point (a number) or per row (see the module).

        ``V`` is a function of rows of states. When it has methods ``gradient`` and
        ``hessian`` (:class:`Quadratic`) the value is exact up to rounding; otherwise the
        derivatives are central differences, good enough to look for counterexamples.
        """
        X, U, W, single = _batch(self, x, u, w)
        grad, hess = _derivatives(V, X)
        f, g = self.drift_at(X, U, W), self.diffusion_at(X, U, W)
        out = np.sum(grad * f, axis=1) + 0.5 * np.einsum("kim,kij,kjm->k", g, hess, g)
        if self.jumps:
            v = _values(V, X)
            for j in self.jumps:
                moved = X + _checked(j.displacement(X), *X.shape)
                out = out + j.rate_at(X) * (_values(V, moved) - v)
        return float(out[0]) if single else out

    # ------------------------------------------------------------------ simulation
    def simulate(self, rng, x0, horizon: float, steps: int, *, inputs=None, disturbances=None,
                 runs: int | None = None) -> tuple:  # fmt: skip
        """Random runs on :math:`[0, T]`: ``(times, states)`` with ``steps + 1`` times.

        ``x0`` is one state, repeated for ``runs`` independent runs, or one state per run. The
        states have shape (steps + 1, runs, n_x), without the middle axis for a single ``x0``
        and no ``runs``. ``inputs`` and ``disturbances`` are a constant value or a function
        ``(t, X)`` of the time and the current states of all runs, so a feedback law fits.

        Euler-Maruyama: over a step :math:`h` the state moves by :math:`f h + g \\sqrt h\\,\\xi`,
        :math:`\\xi` standard normal, and each kind of jump happens with probability
        :math:`1 - e^{-\\lambda_j h}`. This is an approximation with no error bound here; a
        guarantee never rests on it.
        """
        T, N = float(horizon), int(steps)
        if not (T > 0 and np.isfinite(T)) or N < 1:
            raise ValueError("simulate needs a positive, finite horizon and at least one step")
        x0 = np.asarray(x0, dtype=float)
        single = x0.ndim <= 1 and runs is None
        k = x0.shape[0] if x0.ndim == 2 else int(runs or 1)
        if x0.ndim == 2 and runs is not None and int(runs) != k:
            raise ValueError("x0 has one row per run: runs must be left out or equal to them")
        X = _rows(x0, k, self.n_x, "x0").copy()
        u_of = _signal(inputs, k, self.n_u, "inputs")
        w_of = _signal(disturbances, k, self.n_w, "disturbances")
        times = np.linspace(0.0, T, N + 1)
        h = T / N
        out = np.empty((N + 1, k, self.n_x))
        out[0] = X
        for i in range(N):
            X = self._em_step(X, u_of(times[i], X), w_of(times[i], X), h,
                              rng.standard_normal((k, int(self.n_brownian))),
                              rng.random((k, len(self.jumps))))  # fmt: skip
            out[i + 1] = X
        return times, out[:, 0] if single else out

    def _em_step(self, X, U, W, h, xi, uniform):
        new = X + h * self.drift_at(X, U, W)
        if self.n_brownian:
            new = new + np.sqrt(h) * np.einsum("kim,km->ki", self.diffusion_at(X, U, W), xi)
        for j, jump in enumerate(self.jumps):
            hit = uniform[:, j] < -np.expm1(-jump.rate_at(X) * h)
            if np.any(hit):
                new[hit] += _checked(jump.displacement(X[hit]), int(hit.sum()), self.n_x)
        return new

    def discretize(self, tau: float, substeps: int = 1, name: str | None = None):
        """A :class:`~ddma.core.StochasticSystem` with period :math:`\\tau`: ``substeps``
        Euler-Maruyama steps with the input and the disturbance held constant. Not for
        systems with jumps (TypeError).

        The time domain records the scheme ``"approximation"``: a guarantee about the result
        is one about this discrete-time model, not about the continuous-time system.
        :meth:`LinearJumpDiffusion.discretize` is exact.
        """
        tau, N = float(tau), int(substeps)
        if not tau > 0 or N < 1:
            raise ValueError("discretize needs tau > 0 and at least one step")
        if self.jumps:
            raise TypeError(
                "discretize does not cover random jumps: simulate the system, or bound it in "
                "continuous time (ddma.core.certificate.supermartingale)"
            )
        m = int(self.n_brownian)

        def step(X, U, W, S):
            for i in range(N):
                X = self._em_step(X, U, W, tau / N, S[:, i * m : (i + 1) * m], None)
            return X

        link = self._link("approximation", f"Euler-Maruyama, {N} steps per period")
        return _keep_outputs(
            self,
            StochasticSystem(
                step,
                self.state_space,
                self.input_space,
                noise=GaussianNoise(0.0, std=np.ones(N * m)),
                time=DiscreteTime(period=tau, sampled_from=link),
                **self._shared(name),
            ),
        )

    def _link(self, scheme, method):
        still = self.disturbance is None and not self.n_w
        return SampledFrom(scheme, method, disturbance="none" if still else "constant")

    def _shared(self, name):
        """The fields a sampled or converted system keeps."""
        return {
            "disturbance": self.disturbance,
            "n_w": self.n_w,
            "output_space": self.output_space,
            "initial": self.initial,
            "measurement_noise": self.measurement_noise,
            "output_map": self.output_map,
            "name": self.name if name is None else name,
            **_names(self),
        }

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = super().to_dict()
        out["n_brownian"] = int(self.n_brownian)
        out["n_jumps"] = len(self.jumps)
        return out


class _LinearPart:
    """Drift :math:`A x + B u + E w + c` or diffusion of a :class:`LinearJumpDiffusion` (module
    level, so that the record pickles)."""

    def __init__(self, *matrices):
        self.matrices = matrices


class _LinearDrift(_LinearPart):
    def __call__(self, X, U, W):
        A, B, E, c = self.matrices
        return X @ A.T + U @ B.T + W @ E.T + c


class _LinearDiffusion(_LinearPart):
    def __call__(self, X, U, W):
        F, G = self.matrices
        return np.einsum("mij,kj->kim", F, X) + G


@dataclass(frozen=True, eq=False)
class LinearJumpDiffusion(JumpDiffusionSystem):
    """The linear case

    .. math::

        dx = (A x + B u + E w + c)\\,dt + \\sum_i (F_i x + G_i)\\,dB_i
        + \\sum_j (R_j x + r_j)\\,dp_j, \\qquad y = C x,

    with constant jump rates (`julius2009approximations`, eqs. (25)-(31), have
    :math:`G = 0`). ``F`` is a sequence of n_brownian matrices (or None), ``G`` a matrix
    with n_brownian columns (or None), ``jumps`` a sequence of :class:`LinearJump`. ``drift``,
    ``diffusion`` and ``n_brownian`` are derived from them and cannot be given.
    """

    A: Any = None
    B: Any = None
    F: Any = None
    G: Any = None
    E: Any = None
    c: Any = None
    C: Any = None

    #: built from the matrices, so :func:`~ddma.core.compose` does not compare them
    derived_fields = ("drift", "diffusion", "n_brownian")

    def __post_init__(self):
        derived = (self.drift, self.diffusion)  # dataclasses.replace passes them back in
        if any(d is not None and not isinstance(d, _LinearPart) for d in derived):
            raise TypeError("a LinearJumpDiffusion is given by its matrices, not by functions")
        A = _matrix(self.A, None, "A")
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError(f"A must be square, got shape {A.shape}")
        B = _matrix(np.zeros((n, 0)) if self.B is None else self.B, n, "B")
        E = _matrix(np.zeros((n, 0)) if self.E is None else self.E, n, "E")
        c = np.zeros(n) if self.c is None else np.array(self.c, dtype=float).reshape(n)
        C = _matrix(np.eye(n) if self.C is None else self.C, None, "C")
        if C.shape[1] != n:
            raise ValueError(f"C must have {n} columns, got shape {C.shape}")
        F, G = self._noise_matrices(n)
        for a in (c, F):
            a.setflags(write=False)
        for k, v in zip("ABEcCFG", (A, B, E, c, C, F, G)):
            object.__setattr__(self, k, v)
        m = F.shape[0]
        object.__setattr__(self, "drift", _LinearDrift(A, B, E, c))
        object.__setattr__(self, "diffusion", _LinearDiffusion(F, G) if m else None)
        object.__setattr__(self, "n_brownian", m)
        if self.n_w is None:
            object.__setattr__(self, "n_w", E.shape[1])
        jumps = (self.jumps,) if isinstance(self.jumps, LinearJump) else tuple(self.jumps)
        if not all(isinstance(j, LinearJump) and j.R.shape == (n, n) for j in jumps):
            raise TypeError(f"the jumps must be LinearJump records of dimension {n}")
        identity_out = np.array_equal(C, np.eye(n))
        given_y = self.output_space
        if self.output_map is identity_output or isinstance(self.output_map, _LinearOutput):
            # built here before (dataclasses.replace passes it back in): follow the current C
            if self.output_space is self.state_space and not identity_out:
                given_y = None  # Y = X was the default of the copied record
            object.__setattr__(self, "output_map", None)
        if self.output_map is None and not identity_out:
            object.__setattr__(self, "output_map", _LinearOutput(C))
        super().__post_init__()
        if given_y is None and not identity_out:
            object.__setattr__(self, "output_space", None)  # not Y = X
        dims = {"n_x": (n, self.n_x), "n_u": (B.shape[1], self.n_u), "n_w": (E.shape[1], self.n_w)}
        for name, (want, got) in dims.items():
            if want != got:
                raise ValueError(f"{name}: the matrices give {want}, the sets give {got}")

    @property
    def has_linear_output(self) -> bool:
        """True when the output is :math:`C x`, not an ``output_map`` of the user's own."""
        return self.output_map is identity_output or isinstance(self.output_map, _LinearOutput)

    def _noise_matrices(self, n):
        G = None if self.G is None else _matrix(self.G, n, "G")
        F = np.zeros((0, n, n)) if self.F is None else np.array(self.F, dtype=float)
        F = F[None] if F.ndim == 2 else F
        if F.size == 0:
            F = np.zeros((F.shape[0], n, n))
        if F.ndim != 3 or F.shape[1:] != (n, n):
            raise ValueError(f"F must be a sequence of {n} x {n} matrices, got shape {F.shape}")
        if G is None:
            G = _matrix(np.zeros((n, F.shape[0])), n, "G")
        elif F.shape[0] == 0:
            F = np.zeros((G.shape[1], n, n))
        if G.shape[1] != F.shape[0]:
            raise ValueError(
                f"F has {F.shape[0]} matrices and G has {G.shape[1]} columns: one of each per "
                "Brownian motion"
            )
        return F, G

    def _affine_part(self, u, w) -> np.ndarray:
        """:math:`B u + E w + c` for one constant input and disturbance."""
        u = _rows(u, 1, self.n_u, "u")[0]
        w = _rows(w, 1, self.n_w, "w")[0]
        return self.B @ u + self.E @ w + self.c

    def moments(self, x0, times, *, u=None, w=None, cov0=None) -> tuple:
        """Mean and covariance of :math:`x(t)`: ``(means, covariances)`` with shapes (n_x,)
        and (n_x, n_x), with a leading axis when ``times`` is a sequence.

        ``x0`` is the start (its mean, with covariance ``cov0``, when it is random); ``u`` and
        ``w`` are constant and default to zero. The covariance and the products of the mean obey
        one linear equation, which one matrix exponential solves (R-0107, item 1; for Brownian
        noise Jimenez 2015, `jimenez2015simplified`): exact up to rounding. The exponential has
        :math:`n_x^2 + (n_x + 1)^2` rows, so this is for a few tens of states.
        """
        n = self.n_x
        t = np.atleast_1d(np.asarray(times, dtype=float))
        if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(t < 0):
            raise ValueError("times must be finite and >= 0")
        x0 = np.asarray(x0, dtype=float).reshape(n)
        S0 = np.zeros((n, n)) if cov0 is None else np.asarray(cov0, dtype=float).reshape(n, n)
        eye = np.eye(n + 1)

        def lift(M, v):
            L = np.zeros((n + 1, n + 1))
            L[:n, :n], L[:n, n] = M, v
            return L

        # state of the linear equation: the covariance P, then m m^T for the lifted mean
        # m = (E x, 1). P is not computed as a difference of second moments, which would lose
        # it to rounding when the mean is large
        drift = lift(self.A, self._affine_part(u, w))
        nn = n * n
        K = np.zeros((nn + (n + 1) ** 2,) * 2)
        noise = [(1.0, self.F[i], self.G[:, i]) for i in range(self.n_brownian)]
        noise += [(j.rate, j.R, j.r) for j in self.jumps]
        for rate, F, g in noise:
            top = np.hstack([F, g[:, None]])
            K[:nn, :nn] += rate * np.kron(F, F)
            K[:nn, nn:] += rate * np.kron(top, top)
        for j in self.jumps:
            drift = drift + j.rate * lift(j.R, j.r)
        Ad = drift[:n, :n]
        K[:nn, :nn] += np.kron(Ad, eye[:n, :n]) + np.kron(eye[:n, :n], Ad)
        K[nn:, nn:] = np.kron(drift, eye) + np.kron(eye, drift)
        z0 = np.append(x0, 1.0)
        start = np.concatenate([S0.ravel(), np.outer(z0, z0).ravel()])
        means, covs = np.empty((t.size, n)), np.empty((t.size, n, n))
        for i, s in enumerate(t):
            try:
                v = matrix_exponential(K * s) @ start
            except ExponentialOutOfRange as err:
                raise ExponentialOutOfRange(f"the moments at t = {s:g}: {err}") from err
            means[i] = v[nn:].reshape(n + 1, n + 1)[:n, n]
            P = v[:nn].reshape(n, n)
            covs[i] = 0.5 * (P + P.T)
        return (means[0], covs[0]) if np.ndim(times) == 0 else (means, covs)

    def discretize(self, tau: float, substeps: int = 1, name: str | None = None):
        """The system at the times :math:`k\\tau`, with the input and the disturbance held
        constant in between, as a :class:`~ddma.core.StochasticSystem`:
        :math:`x^+ = e^{A\\tau} x + \\int_0^\\tau e^{As} ds\\,(Bu + Ew + c) + \\varsigma` with
        :math:`\\varsigma \\sim N(0, \\int_0^\\tau e^{As} G G^\\top e^{A^\\top s} ds)`.

        Exact in law, up to rounding, when the noise does not depend on the state
        (:math:`F = 0`) and there are no jumps; the integrals come from one power series
        with doublings (:func:`~ddma.core.system.exponential.linear_flow`; the integrals of Van
        Loan 1978, `vanloan1978computing`). The scheme is then ``"exact"``. With
        :math:`F \\neq 0` the next state is not Gaussian, and ``substeps`` Euler-Maruyama steps
        are taken instead (:meth:`JumpDiffusionSystem.discretize`).
        """
        if self.jumps or np.any(self.F):
            return super().discretize(tau, substeps, name)
        tau = float(tau)
        if not tau > 0:
            raise ValueError("discretize needs tau > 0")
        Phi, cov, J = linear_flow(self.A, tau, Q=self.G @ self.G.T, c=np.eye(self.n_x))
        link = self._link("exact", "matrix exponential")
        linear_out = self.has_linear_output
        shared = self._shared(name)
        if linear_out:
            shared["output_map"] = None
        nominal = LinearSystem(
            Phi,
            J @ self.B,
            self.state_space,
            self.input_space,
            E=J @ self.E,
            c=J @ self.c,
            C=self.C if linear_out else None,
            time=DiscreteTime(period=tau, sampled_from=link),
            **shared,
        )
        noise = GaussianNoise(0.0, cov=cov)
        return _keep_outputs(self, StochasticSystem.from_nominal(nominal, noise))

    def to_dict(self) -> dict:
        """Plain-data form: the signature and the matrices."""
        out = super().to_dict()
        for k in ("A", "B", "E", "c", "C", "F", "G"):
            out[k] = np.asarray(getattr(self, k)).tolist()
        out["jumps"] = [{"rate": j.rate, "R": j.R.tolist(), "r": j.r.tolist()} for j in self.jumps]
        return out


# ------------------------------------------------------------------ two systems side by side


class _OutputGap:
    """:math:`(x_1, x_2) \\mapsto H_1(x_1) - H_2(x_2)`."""

    def __init__(self, a, b):
        self.a, self.b, self.n = a.output_map, b.output_map, a.n_x

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        k = x.shape[:-1]
        y1 = np.asarray(self.a(x[..., : self.n]), dtype=float).reshape(*k, -1)
        y2 = np.asarray(self.b(x[..., self.n :]), dtype=float).reshape(*k, -1)
        if y1.shape != y2.shape:
            raise ValueError(
                f"the two outputs have dimensions {y1.shape[-1]} and {y2.shape[-1]}: a gap needs "
                "equal ones"
            )
        return y1 - y2


def _jump_pairs(a, b) -> list:
    """The jumps of both systems paired by position; a missing one is None. ValueError when
    two paired rates differ or depend on the state."""
    pairs = []
    for i in range(max(len(a.jumps), len(b.jumps))):
        ja = a.jumps[i] if i < len(a.jumps) else None
        jb = b.jumps[i] if i < len(b.jumps) else None
        if ja is not None and jb is not None:
            if callable(ja.rate) or callable(jb.rate):
                raise ValueError(
                    "shared jump times need constant rates: two systems in different states "
                    "would jump at different rates"
                )
            if ja.rate != jb.rate:
                raise ValueError(
                    f"jump {i} has rate {ja.rate:g} in one system and {jb.rate:g} in the other: "
                    "shared jump times need equal rates"
                )
        pairs.append((ja, jb))
    return pairs


def joint_system(a, b, *, inputs="separate"):
    """Two random systems side by side, :math:`x = (x_1, x_2)`, with output
    :math:`y = H_1(x_1) - H_2(x_2)`, the gap between them.

    Both are driven by the *same* Brownian motions and the same jump times, number by number
    (`julius2009approximations`, eqs. (10)-(11)): Brownian motion :math:`i` of ``a`` is
    Brownian motion :math:`i` of ``b``, and jump :math:`j` of ``a`` happens together with jump
    :math:`j` of ``b``. When one system has fewer, the other's extra ones move only that other.
    Sharing the noise is a way to compare: each system on its own behaves as before.

    ``inputs``:

    - ``"separate"``: the joint input is :math:`(u_1, u_2)`;
    - ``"same"``: one input for both, from the same set (`zamani2014symbolic`, Def. 3.1 with
      equal inputs);
    - a function ``k(x1, u1, x2)`` on rows: the joint input is :math:`u_1` and
      :math:`u_2 = k(x_1, u_1, x_2)`, an interface from the inputs of ``a`` to those of ``b``.

    Disturbances stay separate, :math:`(w_1, w_2)`. Two :class:`LinearJumpDiffusion` give a
    :class:`LinearJumpDiffusion`, except with an interface function or an output map of their
    own. Jumps that both systems have need equal, constant rates.
    """
    from ..geometry.products import product
    from .timedomain import Uncertainty

    for s in (a, b):
        if not isinstance(s, JumpDiffusionSystem):
            raise TypeError("joint_system takes two JumpDiffusionSystem records")
    interface = inputs if callable(inputs) else None
    if interface is None and inputs not in ("separate", "same"):
        raise ValueError("inputs must be 'separate', 'same' or a function k(x1, u1, x2)")
    if inputs == "same" and not same_set(a.input_space, b.input_space):
        raise ValueError("the same input needs equal input sets")
    n1, n2, nu1, nw1 = a.n_x, b.n_x, a.n_u, a.n_w
    X = product(a.state_space, b.state_space)
    U = product(a.input_space, b.input_space) if inputs == "separate" else a.input_space
    supports = []
    for s in (a, b):
        if s.n_w:
            if s.disturbance is None or s.disturbance.support is None:
                raise ValueError("a system with a disturbance input needs its set W")
            supports.append(s.disturbance.support)
    W = None
    if supports:
        W = Uncertainty(supports[0] if len(supports) == 1 else product(*supports))
    pairs = _jump_pairs(a, b)
    m = max(int(a.n_brownian), int(b.n_brownian))
    common = {"disturbance": W, "n_w": a.n_w + b.n_w, "name": f"{a.name or 'a'} | {b.name or 'b'}"}

    gap = _OutputGap(a, b)
    gap(np.zeros((2, n1 + n2)))  # ValueError when the outputs have different dimensions

    linear = all(isinstance(s, LinearJumpDiffusion) and s.has_linear_output for s in (a, b))
    if linear and interface is None:
        return _joint_linear(a, b, X, U, inputs, pairs, m, common)

    def split(x, u, w):
        x1, x2 = x[:, :n1], x[:, n1:]
        if inputs == "same":
            u1, u2 = u, u
        elif interface is None:
            u1, u2 = u[:, :nu1], u[:, nu1:]
        else:
            u1, u2 = u, _rows(interface(x1, u, x2), x.shape[0], b.n_u, "the interface's input")
        return (x1, u1, w[:, :nw1]), (x2, u2, w[:, nw1:])

    def drift(x, u, w):
        p, q = split(x, u, w)
        return np.hstack([a.drift_at(*p), b.drift_at(*q)])

    def diffusion(x, u, w):
        p, q = split(x, u, w)
        g = np.zeros((x.shape[0], n1 + n2, m))
        g[:, :n1, : int(a.n_brownian)] = a.diffusion_at(*p)
        g[:, n1:, : int(b.n_brownian)] = b.diffusion_at(*q)
        return g

    def joint_jump(ja, jb):
        def displacement(x):
            d = np.zeros((x.shape[0], n1 + n2))
            if ja is not None:
                d[:, :n1] = _checked(ja.displacement(x[:, :n1]), x.shape[0], n1)
            if jb is not None:
                d[:, n1:] = _checked(jb.displacement(x[:, n1:]), x.shape[0], n2)
            return d

        one = ja if ja is not None else jb
        rate = one.rate
        if callable(rate):
            part = slice(0, n1) if ja is not None else slice(n1, None)
            return Jump(lambda x: one.rate_at(x[:, part]), displacement)
        return Jump(rate, displacement)

    out = JumpDiffusionSystem(
        drift,
        X,
        U,
        diffusion=diffusion if m else None,
        n_brownian=m,
        jumps=tuple(joint_jump(*p) for p in pairs),
        output_map=gap,
        **common,
    )
    object.__setattr__(out, "output_space", None)
    return out


def _joint_linear(a, b, X, U, inputs, pairs, m, common):
    n1, n2 = a.n_x, b.n_x

    def diag(P, Q):
        out = np.zeros((P.shape[0] + Q.shape[0], P.shape[1] + Q.shape[1]))
        out[: P.shape[0], : P.shape[1]] = P
        out[P.shape[0] :, P.shape[1] :] = Q
        return out

    F, G = np.zeros((m, n1 + n2, n1 + n2)), np.zeros((n1 + n2, m))
    F[: a.n_brownian, :n1, :n1], F[: b.n_brownian, n1:, n1:] = a.F, b.F
    G[:n1, : a.n_brownian], G[n1:, : b.n_brownian] = a.G, b.G
    none_a, none_b = LinearJump(0.0, np.zeros((n1, n1))), LinearJump(0.0, np.zeros((n2, n2)))
    jumps = []
    for ja, jb in pairs:
        rate = (ja if ja is not None else jb).rate
        ja, jb = ja or none_a, jb or none_b
        jumps.append(LinearJump(rate, diag(ja.R, jb.R), np.append(ja.r, jb.r)))
    return LinearJumpDiffusion(
        state_space=X,
        input_space=U,
        jumps=tuple(jumps),
        A=diag(a.A, b.A),
        B=np.vstack([a.B, b.B]) if inputs == "same" else diag(a.B, b.B),
        F=F if m else None,
        G=G if m else None,
        E=diag(a.E, b.E),
        c=np.append(a.c, b.c),
        C=np.hstack([a.C, -b.C]),
        **common,
    )
