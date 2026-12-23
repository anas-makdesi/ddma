"""Learned simulation functions between two random systems (Nadali, Trivedi, Zamani 2025).

A source system :math:`\\hat x^+ = \\hat f(\\hat x, \\hat u, \\hat w)` has a controller; a target
:math:`x^+ = f(x, u, w)` should follow it. The source ([nadali2025stochastic]) trains two networks,
a function :math:`V(x, \\hat x) \\ge 0` that is large when the outputs are far apart and an
interface :math:`u = K(x, \\hat x, \\hat u)`, and claims that the outputs stay close for all times
with a probability (Thm. 10).

**The conditions of the source cannot be met** (R-0115, item 1): they ask that the average of
:math:`V` drops by a fixed amount at every point of a grid, also where :math:`V` is smallest.
:class:`PrintedConditions` evaluates them. ddma uses instead

.. math:: E[V(x^+, \\hat x^+)] \\le \\kappa V(x, \\hat x) + c,
    \\qquad 0 < \\kappa \\le 1, \\; c \\ge 0,

the condition of `lavaei2019compositional`, Def. 3.3, which gives a probability for a set number
of steps (:func:`run_bound`; their Thm. 3.6). What the check on a grid with sampled noise costs is
in :func:`grid_slack` and :func:`samples_needed` (R-0115, item 3).

Those costs add up over the steps and leave nothing for long runs. When the law of the noise is
known there is a cheaper way (R-0115, item 5): :class:`GapModel` holds the two systems in
coordinates in which the next value depends on the present one only (the output gap and the
states that matter for it), :class:`ExponentialSum` is a function :math:`V` whose average over
Gaussian noise is a formula, :func:`fit_transfer` trains it with the interface, and
:func:`certify_transfer` proves the inequality on cells that cover every state and source input.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.abstractions import Abstraction, Method
from ..core.capability import has
from ..core.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.noise import GaussianNoise
from ..core.relations import Distance, Precision, Relation
from ..core.stochastic import StochasticDynamics
from ..core.supermartingale import LargestOutput
from ..core.timedomain import TimeScope
from .approximate_bisimulation import LevelSetWitness
from .network_training import Adam, backward, forward, random_network
from .neural_network import NeuralNetwork
from .neural_simulation import InterfaceNetwork

__all__ = [
    "ExponentialSum",
    "GapModel",
    "PrintedConditions",
    "TransferCertificate",
    "certify_transfer",
    "check_model",
    "fit_transfer",
    "grid_slack",
    "run_bound",
    "samples_needed",
]


ROUNDING = 1e2 * np.finfo(float).eps  # relative error that counts as rounding


def run_bound(v0, level: float, kappa: float, c: float, steps: int | None = None):
    """A bound on :math:`\\Pr[\\max_{0 \\le t \\le T} V_t \\ge \\ell]` for a process
    :math:`V_t \\ge 0` with :math:`E[V_{t+1} \\mid \\text{past}] \\le \\kappa V_t + c`
    while :math:`V_t < \\ell` (R-0115, item 2;
    `lavaei2019compositional`, Lemma 3.5, after Kushner 1967):

    - :math:`1 - (1 - v_0 / \\ell)(1 - c / \\ell)^T` for :math:`\\ell (1 - \\kappa) \\ge c`;
    - :math:`\\bigl(\\kappa^T v_0 + c \\sum_{i < T} \\kappa^i\\bigr) / \\ell` otherwise.

    ``steps = None`` is all times: :math:`v_0 / \\ell` for :math:`c = 0`, else 1 (no information).
    At most 1. ``v0`` may be an array.
    """
    v0 = np.asarray(v0, dtype=float)
    if not (np.all(v0 >= 0) and np.isfinite(level) and level > 0):
        raise ValueError("v0 must be >= 0 and the level positive and finite")
    if not (0 < kappa <= 1 and np.isfinite(c) and c >= 0):
        raise ValueError("kappa must lie in (0, 1] and c must be finite and >= 0")
    if steps is None:
        out = v0 / level if c == 0 else np.ones_like(v0)
    else:
        if steps != int(steps) or steps < 0:
            raise ValueError("steps must be a whole number >= 0")
        T = int(steps)
        if T == 0:
            out = v0 / level
        elif level * (1 - kappa) >= c:
            # 1 - (1 - v0 / level) (1 - c / level)^T, exact also for a very small c / level
            with np.errstate(divide="ignore"):
                start = np.log1p(-np.minimum(v0 / level, 1.0))
                out = -np.expm1(start + T * np.log1p(-c / level))
        else:
            total = T if kappa == 1 else -np.expm1(T * np.log(kappa)) / (1 - kappa)
            out = (kappa**T * v0 + c * total) / level
    out = np.where(v0 >= level, 1.0, np.minimum(out, 1.0))
    return out if np.ndim(out) else float(out)


def grid_slack(
    lipschitz_v: float,
    target: tuple,
    source: tuple,
    lipschitz_k: float,
    e: float,
    e_input: float,
    *,
    kappa: float = 1.0,
) -> float:
    """How much :math:`E[V^+] - \\kappa V` can grow between a grid point and any point of its cell
    (R-0115, item 3):
    :math:`L_V \\bigl(\\max\\{L_x \\tfrac e2 + L_u L_K \\max(\\tfrac e2, \\tfrac{\\hat e}2),\\;
    L_{\\hat x} \\tfrac e2 + L_{\\hat u} \\tfrac{\\hat e}2\\} + \\kappa \\tfrac e2\\bigr)`.

    ``target = (L_x, L_u)``, ``source`` likewise, in the infinity norm; ``e`` and ``e_input`` are
    the side lengths of the cells in the states and in the source input. The source has
    :math:`e/2` instead of the larger half, which is too small when ``e_input > e``.
    """
    lx, lu = target
    sx, su = source
    h, k = 0.5 * e, 0.5 * e_input
    return lipschitz_v * (max(lx * h + lu * lipschitz_k * max(h, k), sx * h + su * k) + kappa * h)


def samples_needed(level: float, delta: float, beta: float, points: int) -> int:
    """Pairs of noise values so that, with confidence :math:`1 - \\beta`, the sample mean of
    :math:`\\min(V^+, \\ell)` is at most :math:`\\delta` below its expectation at all ``points``
    grid points together, when :math:`V`, the interface and the grid are fixed before the samples
    are drawn (training on the same samples breaks this):
    :math:`N \\ge \\ell^2 \\ln(\\text{points} / \\beta) / (2 \\delta^2)` (Hoeffding's
    inequality and a union bound, R-0115, item 3).

    The same pairs may serve every point, but each pair must be used once: averaging over all
    combinations of :math:`N` target and :math:`\\hat N` source values, as the source does, does not
    give :math:`N \\hat N` independent samples.
    """
    if not (level > 0 and delta > 0 and 0 < beta < 1 and points >= 1):
        raise ValueError("level, delta > 0, beta in (0, 1) and points >= 1 are needed")
    return int(np.ceil(level**2 * np.log(points / beta) / (2 * delta**2)))


def _log10_1p(r):
    return np.log10(1.0 + r)


@dataclass(frozen=True)
class PrintedConditions:
    """The validity conditions (10)-(12) of [nadali2025stochastic] for given numbers, and the test
    that shows they cannot hold together with (7) (R-0115, item 1).

    ``alpha`` is the source's :math:`\\log(1 + r)` to the base 10: the base is not printed, but only
    this one gives the printed probabilities (:meth:`printed_formula`).

    ``target`` and ``source`` are the Lipschitz constants ``(state, input, output)`` of the two
    systems; ``lv``, ``lk`` those of the networks; ``variance`` is the source's :math:`M`.
    """

    eta: float
    delta: float
    e: float
    e_input: float
    lv: float
    lk: float
    target: tuple
    source: tuple
    samples: tuple
    variance: float
    beta: float
    alpha: Callable = _log10_1p

    def slacks(self) -> dict:
        """Right minus left side of each condition, so it holds where the number is >= 0. ``"12"``
        is the condition as printed (with ``+ 1``), ``"12 (proof)"`` as the proof uses it (with
        :math:`+ e/2`). ``"grid minimum"`` is :math:`L_V e / 2 - \\eta - \\delta`: (7) at the grid
        point with the smallest :math:`V` needs it to be >= 0."""
        h, k = 0.5 * self.e, 0.5 * self.e_input
        move = max(
            (self.target[0] + self.target[1] * self.lk) * h,
            self.source[0] * h + self.source[1] * k,
        )
        n, m = self.samples
        return {
            "10": self.eta - self.lv * h - float(self.alpha((self.target[2] + self.source[2]) * h)),
            "11": n * m - self.variance / (self.delta**2 * self.beta),
            "12": self.eta - self.lv * (move + 1.0),
            "12 (proof)": self.eta - self.lv * (move + h),
            "grid minimum": self.lv * h - self.eta - self.delta,
        }

    def possible(self) -> bool:
        """Whether (7) and (10) can hold together: never if ``delta > 0``."""
        s = self.slacks()
        return s["10"] >= 0 and s["grid minimum"] >= 0

    def printed_formula(self, gap: float, level: float) -> float:
        """:math:`1 - (\\alpha(\\text{gap}) + \\eta) / \\ell`, which gives the printed
        probabilities. By (6) :math:`\\alpha(\\text{gap}) + \\eta` is a lower bound of
        :math:`V` at a start on the grid with this gap, so it is the best that Thm. 10 could give
        there, not what it gives for every such start."""
        return max(0.0, 1.0 - (float(self.alpha(gap)) + self.eta) / level)

    def best_probability(self, level: float) -> float:
        """The largest probability Thm. 10 can give for any start: (7) and :math:`V \\ge 0` need
        :math:`V \\ge \\eta + \\delta` at every grid point, so
        :math:`V \\ge \\eta + \\delta - L_V e / 2` everywhere (R-0115, item 4)."""
        least = self.eta + self.delta - 0.5 * self.lv * self.e
        return min(1.0, 1.0 - least / level)


@dataclass(frozen=True, eq=False)
class GapModel:
    """Two systems in joint coordinates :math:`q`, the output gap first:

    .. math:: q^+ = F q + G u + \\hat G \\hat u + r + \\varsigma, \\qquad |r| \\le R, \\;
        \\varsigma \\sim N(0, S).

    ``n_out`` is the number of gap coordinates. ``limits`` bounds the other ones (the run is
    followed while they stay inside), ``u_max`` and ``uh_max`` the inputs of target and source;
    all boxes are symmetric. ``R`` covers what is not linear, for states with a gap of at most the
    ``epsilon`` that is proved; :math:`r` may depend on the present state and inputs, not on the
    noise of the step. ``S`` is taken as given: when it is singular, remove rounding from it first
    (a variance of -1e-18 is refused).
    """

    F: np.ndarray
    G: np.ndarray
    G_hat: np.ndarray
    S: np.ndarray
    u_max: np.ndarray
    uh_max: np.ndarray
    limits: np.ndarray
    n_out: int = 1
    R: np.ndarray | None = None

    def __post_init__(self):
        n = np.shape(self.F)[0]
        for key in ("F", "G", "G_hat", "S"):
            object.__setattr__(self, key, np.asarray(getattr(self, key), float).reshape(n, -1))
        for key in ("u_max", "uh_max", "limits"):
            v = np.asarray(getattr(self, key), float).reshape(-1)
            if np.any(~np.isfinite(v)) or np.any(v <= 0):
                raise ValueError(f"{key} must be positive and finite")
            object.__setattr__(self, key, v)
        r = np.zeros(n) if self.R is None else np.asarray(self.R, float).reshape(-1)
        object.__setattr__(self, "R", r)
        sizes = (self.F.shape[1], self.S.shape[1], self.limits.size + self.n_out, r.size)
        if sizes != (n,) * 4 or self.n_out < 1:
            raise ValueError("F, S, R, limits and n_out do not fit together")
        if self.G.shape[1] != self.u_max.size or self.G_hat.shape[1] != self.uh_max.size:
            raise ValueError("one input limit per column of G and G_hat is needed")
        if not all(np.all(np.isfinite(M)) for M in (self.F, self.G, self.G_hat)):
            raise ValueError("F, G and G_hat must be finite")
        if not np.all((r >= 0) & np.isfinite(r)):
            raise ValueError("R must be >= 0 and finite")
        var = np.diag(self.S)
        if not (np.all(np.isfinite(self.S)) and np.all(var >= 0)):
            raise ValueError("S must be finite and positive semidefinite")
        # in units of the standard deviations, so that small units are judged like large ones
        std = np.sqrt(var)
        unit = np.where(std > 0, std, 1.0)
        corr = self.S / unit[:, None] / unit
        if np.any(np.abs(corr - corr.T) > 1e-12):
            raise ValueError("S must be symmetric")
        flat = std == 0
        if np.any(self.S[flat]) or np.linalg.eigvalsh(corr).min() < -1e-12:
            raise ValueError("S must be positive semidefinite")

    def mean(self, q, u, uh) -> np.ndarray:
        """The mean of :math:`q^+` without :math:`r` (rows)."""
        return q @ self.F.T + u @ self.G.T + uh @ self.G_hat.T

    def box(self, epsilon: float) -> np.ndarray:
        """Half-widths of the states with a gap of at most ``epsilon`` inside the limits."""
        return np.r_[np.full(self.n_out, float(epsilon)), self.limits]


@dataclass(frozen=True, eq=False)
class ExponentialSum:
    """:math:`V(q) = \\sum_i e^{a_i q + b_i}`: a network with one hidden layer of exponential units
    and output weights 1. It is positive and convex, and for :math:`\\varsigma \\sim N(0, S)`
    :math:`E[V(m + r + \\varsigma)] \\le \\sum_i e^{a_i m + b_i + a_i S a_i^\\top / 2 + |a_i| R}`,
    with equality for :math:`R = 0` (the mean of a lognormal variable)."""

    a: np.ndarray
    b: np.ndarray

    def __call__(self, q) -> np.ndarray:
        """Values at the rows ``q``."""
        return np.exp(np.asarray(q, float) @ self.a.T + self.b).sum(axis=1)

    def after(self, model: GapModel) -> ExponentialSum:
        """The bound on :math:`E[V(q^+)]` as a function of the mean of :math:`q^+`."""
        grow = 0.5 * np.einsum("ij,jk,ik->i", self.a, model.S, self.a) + np.abs(self.a) @ model.R
        return ExponentialSum(self.a, self.b + grow)


@dataclass(frozen=True, eq=False)
class TransferCertificate:
    """What :func:`certify_transfer` proved: :math:`V \\ge \\ell` where the gap is ``epsilon`` or
    more, and :math:`E[V^+] \\le \\kappa V + c` where :math:`V < \\ell`, for each pair in
    ``rates``."""

    V: ExponentialSum
    interface: InterfaceNetwork
    model: GapModel
    epsilon: float
    level: float
    rates: tuple
    cells: int

    def failure(self, q0, steps: int):
        """A bound on the probability that the gap reaches ``epsilon`` within ``steps`` steps from
        the rows ``q0``, before a system leaves its set (R-0115, item 2)."""
        v0 = self.V(np.atleast_2d(np.asarray(q0, float)))
        bounds = [run_bound(v0, self.level, k, c, steps) for k, c in self.rates if c < self.level]
        return np.min(bounds, axis=0) if bounds else np.ones_like(v0)

    def as_abstraction(self, target, source, joint, steps: int, v0: float) -> Abstraction:
        """The source as an :class:`~ddma.core.Abstraction` of the target, relation
        ``stochastic_simulation_function`` with precision ``(epsilon, delta)``, for the starts with
        :math:`V \\le` ``v0`` and runs of ``steps`` steps.

        ``joint`` is the matrix that maps :math:`(x, \\hat x)` to the coordinates of the model. Both
        systems need Gaussian noise that is added; whether the model describes them is checked at
        random points (:func:`check_model`), not proved, and is listed as an assumption."""
        gap, mean, cov = check_model(self.model, target, source, joint, epsilon=self.epsilon)
        U, K = target.input_space, self.interface
        if np.any(K.lo < U.lo) or np.any(K.hi > U.hi):
            raise ValueError("the interface may leave the input set of the target")
        if not 0 <= steps <= 2**53:
            raise ValueError("steps must be a whole number >= 0, at most 2^53")
        # what check_model cannot tell from rounding: the output gap may be larger than the first
        # coordinates say by ``gap``, once, and each step raises the exponents of V by at most
        # ``hidden`` (R-0115, item 2, last part)
        a = np.abs(self.V.a)
        hidden = float(np.max(a @ mean + 0.5 * np.einsum("ij,jk,ik->i", a, cov, a)))
        level = self.level * np.exp(-np.max(a[:, : gap.size] @ gap) - steps * hidden)
        if not level > 0:
            raise ValueError("the certificate says nothing for so many steps and such starts")
        delta = float(min(run_bound(v0, level, k, c, steps) for k, c in self.rates))
        if not delta < 1:
            raise ValueError("the certificate says nothing for so many steps and such starts")
        relation = Relation(
            "stochastic_simulation_function",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(self.epsilon, delta),
            witness=LevelSetWitness(_PairValue(self.V, np.asarray(joint, float)), float(v0)),
            interface=_PairInterface(self.interface, np.asarray(joint, float)),
        )
        source_of_bound = Citation("lavaei2019compositional", "Def. 3.3, Thm. 3.6")
        scope = TimeScope("steps", target.time.period)
        end = float(steps) * (target.time.period or 1.0)  # a time, in steps without a period
        gap = Guarantee(
            LargestOutput(self.epsilon, delta, end, "infinity norm of the output gap"),
            assumptions=(
                Assumption(
                    "inside_the_sets",
                    "counted until a system leaves its state set",
                    certified=False,
                ),
                Assumption(
                    "model",
                    "the joint model describes both systems (checked at samples)",
                    certified=False,
                ),
            ),
            sources=(source_of_bound,),
            results=("R-0115",),
            time_scope=scope,
            status="new_unproven",  # elementary steps of ddma, not reviewed by a person yet
        )
        holds = Guarantee(
            RelationHolds(relation),
            depends_on=(gap,),
            sources=(source_of_bound, Citation("nadali2025stochastic", "Def. 5")),
            results=("R-0115",),
            time_scope=scope,
            note=f"for runs of {int(steps)} steps",
        )
        method = Method(
            "ddma.stochastic_neural_simulation",
            sources=(Citation("nadali2025stochastic", "Sec. 3 (corrected, R-0115)"),),
            parameters={"epsilon": self.epsilon, "steps": int(steps), "v0": float(v0)},
        )
        return Abstraction(target, source, relation, (holds, gap), method)


@dataclass(frozen=True, eq=False)
class _PairValue:
    """V as a function of the two states."""

    V: ExponentialSum
    joint: np.ndarray

    def value(self, x_c, x_a) -> float:
        return float(self.V((self.joint @ np.r_[x_c, x_a])[None])[0])

    def to_dict(self) -> dict:
        return {
            "type": "exponential_sum",
            "a": self.V.a.tolist(),
            "b": self.V.b.tolist(),
            "joint": self.joint.tolist(),
        }


@dataclass(frozen=True, eq=False)
class _PairInterface:
    """The interface as a function of the two states and the source input."""

    interface: InterfaceNetwork
    joint: np.ndarray
    name: str = "interface_network"

    def concrete_inputs(self, x_c, x_a, u_a) -> np.ndarray:
        q = self.joint @ np.r_[np.ravel(x_c), np.ravel(x_a)]
        return self.interface(np.r_[q, np.ravel(u_a)][None])[0]

    def to_dict(self) -> dict:
        return {**self.interface.to_dict(), "joint": self.joint.tolist()}


def check_model(
    model: GapModel, target, source, joint, *, epsilon: float, points: int = 2000, seed: int = 0
):
    """Compare ``model`` with two :class:`~ddma.core.StochasticSystem` at random states, inputs and
    noise values, for states with a gap of at most ``epsilon``. ValueError when the first
    coordinates are not the gap of the outputs, the mean is off by more than ``R``, the noise is
    not Gaussian and added, its covariance is not ``S``, the source has inputs beyond
    ``uh_max``, the state sets go beyond ``limits``, the sampling periods differ, or a system
    also has a worst-case disturbance or measurement noise. The two noises are taken as
    independent. Only rounding is allowed for, since a small error adds up over a long run: put any
    other error of the mean into ``R``, also the rounding of large numbers inside the dynamics
    (such as 273.15 added and taken away again). Values that are not finite are refused, and noise
    too small beside the states to be measured.

    Returns the errors that would pass as rounding: of the output gap (a vector), and in one step
    of the next coordinates (a vector) and of the covariance (a matrix)."""
    if not (has(target, StochasticDynamics) and has(source, StochasticDynamics)):
        raise ValueError("both systems must be random systems in discrete time")
    for s in (target, source):
        if not isinstance(s.law, GaussianNoise) or s.law.cut_off is not None:
            raise ValueError("the proof needs Gaussian noise without a cut-off")
        if s.n_w or s.measurement_noise is not None:
            raise ValueError("a worst-case disturbance or measurement noise is not covered")
    if target.time != source.time:
        raise ValueError("the two systems must have the same sampling period")
    Uh = source.input_space
    if np.any(Uh.lo < -model.uh_max) or np.any(Uh.hi > model.uh_max):
        raise ValueError("the source has inputs beyond uh_max")
    if points < 100:
        raise ValueError("at least 100 points are needed")
    joint, n_out = np.asarray(joint, float), model.n_out
    rng = np.random.default_rng(seed)
    X, Xh = target.state_space, source.state_space
    lo, hi = np.r_[X.lo, Xh.lo], np.r_[X.hi, Xh.hi]
    if not np.all(np.isfinite(np.r_[lo, hi])):
        raise ValueError("the state sets must be bounded")
    rest = joint[n_out:]
    if rest.any():  # largest value of the coordinates that are not gaps
        far = np.abs(rest @ (0.5 * (lo + hi))) + np.abs(rest) @ (0.5 * (hi - lo))
        if not np.all(far <= model.limits * (1 + ROUNDING)):
            raise ValueError("the state sets go beyond the limits of the model")
    # random pairs, moved to a random gap in the band, and kept where they stay in the sets
    k, kept, found = int(points), [], 0
    back = np.linalg.pinv(joint[:n_out]).T
    for _ in range(1000):
        x = rng.uniform(lo, hi, (k, lo.size))
        x = x + (rng.uniform(-epsilon, epsilon, (k, n_out)) - x @ joint[:n_out].T) @ back
        kept.append(x[np.all((x >= lo) & (x <= hi), axis=1)])
        found += len(kept[-1])
        if found >= k:
            break
    else:
        raise ValueError("too few pairs of states with a gap of at most epsilon were found")
    pairs = np.concatenate(kept)[:k]
    x, xh, q = pairs[:, : X.dim], pairs[:, X.dim :], pairs @ joint.T
    size = np.abs(joint)
    y, yh = np.asarray(target.output_map(x)), np.asarray(source.output_map(xh))
    if y.shape != yh.shape:
        raise ValueError("the first coordinates of the model are not the gap of the outputs")
    apart = y - yh
    if not np.all(np.isfinite(apart)):
        raise ValueError("an output is not finite for a state in the sets")
    # rounding, per coordinate: the largest over the pairs
    tol = (np.abs(pairs) @ size.T).max(axis=0)[:n_out]
    tol = ROUNDING * (tol + (np.abs(y) + np.abs(yh)).max(axis=0))
    if apart.shape != (k, n_out) or not np.all(np.abs(apart - q[:, :n_out]) <= tol):
        raise ValueError("the first coordinates of the model are not the gap of the outputs")
    gap = tol
    u = rng.uniform(-model.u_max, model.u_max, (k, model.u_max.size))
    uh = rng.uniform(-model.uh_max, model.uh_max, (k, model.uh_max.size))
    m, n = np.r_[target.law.mean, source.law.mean], target.n_noise

    def after(s):
        s = np.broadcast_to(s, (k, m.size))
        z = np.c_[target.step(x, u, None, s[:, :n]), source.step(xh, uh, None, s[:, n:])]
        if not np.all(np.isfinite(z)):
            raise ValueError("a next state is not finite for a state in the sets")
        return z

    base = after(m)
    tol = np.abs(base) @ size.T + (np.abs(pairs) @ size.T) @ np.abs(model.F).T
    tol = tol + np.abs(u) @ np.abs(model.G).T + np.abs(uh) @ np.abs(model.G_hat).T
    tol = ROUNDING * tol.max(axis=0)
    if not np.all(np.abs(base @ joint.T - model.mean(q, u, uh)) <= model.R + tol):
        raise ValueError("the model does not give the mean of the two systems")
    cov = np.zeros((m.size, m.size))
    cov[:n, :n], cov[n:, n:] = target.law.cov, source.law.cov
    std = np.sqrt(np.diag(cov))
    # rows: effect of one standard deviation of each noise value at the first point
    J = np.array([((after(m + e) - base) @ joint.T)[0] for e in np.diag(std)])
    seen = np.abs(J).max(axis=0)
    if np.any((seen > 0.1 * tol) & (seen < 1e4 * tol)):  # below: noise that cancels
        raise ValueError("the noise is too small beside the states to be compared")
    for scale in (0.5, 1.0, 3.0):
        d = scale * rng.normal(size=(k, m.size))
        moved = after(m + d * std)
        near = tol + ROUNDING * (np.abs(moved) @ size.T).max(axis=0)
        # J carries the rounding of the first point, once per noise value
        near = near + np.abs(d).sum(axis=1)[:, None] * tol
        if scale == 1.0:
            hidden = tol + near.max(axis=0)
        if not np.all(np.abs((moved - base) @ joint.T - d @ J) <= near):
            raise ValueError("the noise must be added, with the same size at every state")
    J = J / np.where(std > 0, std, 1.0)[:, None]
    S = J.T @ cov @ J
    spread = np.sqrt(np.maximum(np.diag(S), np.diag(model.S)))
    slip = m.size * tol + ROUNDING * spread
    slip = np.outer(spread, slip) + np.outer(slip, spread + slip)
    slip = slip + ROUNDING * np.abs(J).T @ np.abs(cov) @ np.abs(J)  # terms that cancel
    if not np.all(np.abs(S - model.S) <= slip):
        raise ValueError("the model does not have the covariance of the two noises")
    return gap, hidden, 2 * slip  # twice: the noise may enter a little differently elsewhere


def _input_planes(interface, lo, hi):
    """Affine functions below and above the clipped interface on each box: ``(A, b, A', b')``."""
    B = interface.network.linear_bounds(lo, hi)
    c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
    out = []
    for A, b, inner, outer, up in (
        (B.A_lo, B.b_lo, interface.hi, interface.lo, False),
        (B.A_hi, B.b_hi, interface.lo, interface.hi, True),
    ):
        reach = np.abs(A).sum(axis=2)
        top, low = b + reach, b - reach
        # a plane above K is above clip(K) while it is above the lower limit, and the other way
        # round; where it is not, or where it is worse, a constant takes its place
        good = low >= inner if up else top <= inner
        flat = np.clip(top, inner, outer) if up else np.clip(low, outer, inner)
        good &= (b <= flat) if up else (b >= flat)
        out += [np.where(good[:, :, None], A, 0.0), np.where(good, b, flat)]
    return out, c, r


def _cell_bounds(V, W, kappa, model, interface, lo, hi):
    """Upper bounds of :math:`E[V^+] - \\kappa V` on boxes of (q, source input), R-0115 item 5."""
    n = model.F.shape[0]
    (Al, bl, Au, bu), c, r = _input_planes(interface, lo, hi)
    d = lo.shape[1]
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * d, indexing="ij")).reshape(d, -1).T
    M = np.c_[model.F, model.G_hat]
    aG = W.a @ model.G
    pos, neg = np.maximum(aG, 0.0), np.minimum(aG, 0.0)
    # exponent of each unit: affine in the normalised position s in [-1, 1]^d
    slope = (W.a @ M)[None] * r[:, None, :]
    slope = slope + np.einsum("ij,kjl->kil", pos, Au) + np.einsum("ij,kjl->kil", neg, Al)
    const = c @ (W.a @ M).T + W.b + bu @ pos.T + bl @ neg.T
    after = np.exp(const[:, :, None] + slope @ signs.T).sum(axis=1)
    e = np.exp(c[:, :n] @ V.a.T + V.b)
    tangent = e.sum(axis=1)[:, None] + ((e @ V.a) * r[:, :n]) @ signs[:, :n].T
    return (after - kappa * tangent).max(axis=1), tangent.min(axis=1), e.sum(axis=1)


def _split(lo, hi, scale):
    k = np.argmax((hi - lo) / scale, axis=1)
    rows = np.arange(len(lo))
    mid = 0.5 * (lo[rows, k] + hi[rows, k])
    left, right = hi.copy(), lo.copy()
    left[rows, k], right[rows, k] = mid, mid
    return np.r_[lo, right], np.r_[left, hi]


def _face_level(V, half, n_out, tolerance, max_cells):
    """A lower bound of V on the faces where one gap coordinate is at its limit."""
    level, used = np.inf, 0
    for i in range(n_out):
        for side in (-1.0, 1.0):
            lo, hi = -half[None].copy(), half[None].copy()
            lo[:, i] = hi[:, i] = side * half[i]
            seen = np.inf
            while len(lo):
                used += len(lo)
                if used > max_cells:
                    raise RuntimeError("cell budget used up on the faces")
                c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
                e = np.exp(c @ V.a.T + V.b)
                value = e.sum(axis=1)
                bound = value - (np.abs(e @ V.a) * r).sum(axis=1)
                seen = min(seen, value.min())
                done = bound >= seen * (1 - tolerance)
                if done.any():
                    level = min(level, bound[done].min())
                lo, hi = _split(lo[~done], hi[~done], half)
    return float(level), used


def certify_transfer(
    V: ExponentialSum,
    interface: InterfaceNetwork,
    model: GapModel,
    epsilon: float,
    *,
    kappas=(1.0, 0.995),
    level: float | None = 1.0,
    tolerance: float = 1e-4,
    max_cells: int = 2_000_000,
    batch: int = 8192,
) -> TransferCertificate:
    """Prove :math:`E[V(q^+)] \\le \\kappa V(q) + c` for every :math:`q` with :math:`V < \\ell` and
    every source input, and find :math:`\\ell` and the :math:`c` of each ``kappa`` (R-0115, item 5).

    ``level`` caps :math:`\\ell` (None: the smallest value on the edge of the band); any smaller
    level is valid too, and :func:`fit_transfer` trains for 1. The interface reads the rows
    :math:`(q, \\hat u)`. Cells are halved until the proved :math:`c` is within ``tolerance`` of
    a value that is attained; when ``max_cells`` is used up, the bounds of the cells that are
    left are taken as they are, so the result is valid but larger. Floating-point rounding is not
    accounted for, as everywhere in ddma."""
    half = model.box(epsilon)
    if interface.network.n_in != half.size + model.uh_max.size:
        raise ValueError("the interface must read (q, source input)")
    if np.any(interface.lo < -model.u_max) or np.any(interface.hi > model.u_max):
        raise ValueError("the interface may leave the inputs of the target")
    edge, used = _face_level(V, half, model.n_out, 1e-3, max_cells)
    level = edge if level is None else min(edge, float(level))
    if not V(np.zeros((1, half.size)))[0] < level:
        raise ValueError("V is not smaller at 0 than on the edge of the band: nothing to prove")
    W = V.after(model)
    scale = np.r_[half, model.uh_max]
    rates = []
    for kappa in kappas:
        lo, hi = -scale[None].copy(), scale[None].copy()
        proved, seen, count = 0.0, 0.0, 0
        while len(lo):
            count += len(lo)
            parts = [
                _cell_bounds(V, W, kappa, model, interface, lo[i : i + batch], hi[i : i + batch])
                for i in range(0, len(lo), batch)
            ]
            bound, least, value = (np.concatenate(p) for p in zip(*parts))
            outside = (least >= level) & np.isfinite(value)  # overflow counts as inside
            inside = ~outside
            bound = np.where(np.isnan(bound), np.inf, bound)
            c = 0.5 * (lo + hi)
            n = half.size
            now = W(model.mean(c[:, :n], interface(c), c[:, n:])) - kappa * value
            hit = (value < level) & np.isfinite(now)
            if hit.any():
                seen = max(seen, now[hit].max())
            done = inside & (bound <= seen + tolerance)
            left = inside & ~done
            if count + 2 * left.sum() > max_cells:
                done, left = inside, np.zeros_like(left)
            if done.any():
                proved = max(proved, bound[done].max())
            lo, hi = _split(lo[left], hi[left], scale)
        if not np.isfinite(proved):
            raise ValueError("the numbers overflow: V is too steep to be proved on these cells")
        rates.append((float(kappa), float(max(proved, 0.0))))
        used += count
    return TransferCertificate(V, interface, model, float(epsilon), level, tuple(rates), used)


def fit_transfer(
    model: GapModel,
    epsilon: float,
    *,
    rng,
    units: int = 16,
    hidden=(32, 32),
    steepness: float = 12.0,
    start: float = 0.004,
    drift: float = 5e-5,
    rounds: int = 7000,
    polish: int = 3000,
    batch: int = 1536,
    rate: float = 2e-3,
    corner_weight: float = 300.0,
) -> tuple:
    """Train :math:`V` and the interface together; returns ``(V, interface)``. No guarantee:
    :func:`certify_transfer` proves what the result is worth.

    The loss is the squared excess of :math:`\\ln E[V^+]` over :math:`\\ln(V + \\text{drift})` on
    random states and source inputs (many on the edges, and weighted up where :math:`V` is close
    to 1), of 0 over :math:`\\ln V` where the gap is ``epsilon``, and of :math:`V(0)` over
    ``start``. The source trains :math:`V` towards :math:`\\lambda \\alpha(\\text{gap})` only (its
    eq. (8)), a function of the gap alone, and the interface towards equal outputs after one step
    (eq. (9)); neither loss asks for the decrease. The exponents start at random slopes of about
    ``steepness / epsilon`` in the gap; V is even."""
    n, m = model.F.shape[0], model.uh_max.size
    half, k = model.box(epsilon), units // 2
    if k < 1:
        raise ValueError("units must be at least 2")
    slope = steepness / half
    A = rng.uniform(-1, 1, (k, n)) * slope
    A[:, : model.n_out] = 0.0
    j = np.arange(k) % model.n_out
    A[np.arange(k), j] = rng.uniform(0.8, 1.1, k) * slope[j]
    p = [A, np.full(k, -0.8 * steepness)]
    first, second = [0 * v for v in p], [0 * v for v in p]
    net = random_network((n + m, *hidden, model.u_max.size), rng)
    opt = Adam(net, rate=rate)
    scale = np.r_[1 / half, 1 / model.uh_max]
    for t in range(1, rounds + 1):
        fall = 0.01 ** (t / rounds)
        a, b = np.r_[p[0], -p[0]], np.r_[p[1], p[1]]
        V = ExponentialSum(a, b)
        z = np.clip(rng.uniform(-1.25, 1.25, (batch, n + m)), -1, 1)
        ends = rng.random(batch) < 0.6
        z[ends, n:] = np.where(z[ends, n:] < 0, -1.0, 1.0)
        q, uh = z[:, :n] * half, z[:, n:] * model.uh_max
        y, tape = forward(net, z)
        mu = model.mean(q, np.clip(y, -model.u_max, model.u_max), uh)
        e0 = np.exp(np.minimum(q @ a.T + b, 30))
        e1 = np.exp(np.minimum(mu @ a.T + V.after(model).b, 30))
        v, w = e0.sum(axis=1), e1.sum(axis=1)
        weight = np.where(v < 1.5, 1 + corner_weight * np.minimum(v, 1.5), 0.0)
        h = weight * np.maximum(np.log(w) - np.log(v + drift) + 0.002, 0) * 100 / batch
        up, down = e1 * (h / w)[:, None], e0 * (-h / (v + drift))[:, None]
        ga = up.T @ mu + up.sum(axis=0)[:, None] * (a @ model.S + np.sign(a) * model.R) + down.T @ q
        gb = up.sum(axis=0) + down.sum(axis=0)
        gu = up @ a @ model.G
        i = rng.integers(model.n_out, size=256)
        f = rng.uniform(-1, 1, (256, n)) * half
        f[np.arange(256), i] = epsilon
        ef = np.exp(f @ a.T + b)
        vf = ef.sum(axis=1)
        ef *= (-2 * np.maximum(0.02 - np.log(vf), 0) / vf / 256 * 200)[:, None]
        ga += ef.T @ f
        gb += ef.sum(axis=0)
        v0 = np.exp(b).sum()
        if v0 > start:
            gb += 0.6 * np.log(v0 / start) / v0 * np.exp(b)
        g = [ga[:k] - ga[k:], gb[:k] + gb[k:]]
        for i, size in enumerate((slope, 10.0)):
            first[i] = 0.9 * first[i] + 0.1 * g[i]
            second[i] = 0.999 * second[i] + 0.001 * g[i] ** 2
            step = first[i] / (1 - 0.9**t) / (np.sqrt(second[i] / (1 - 0.999**t)) + 1e-9)
            p[i] = p[i] - rate * fall * size * step
        stuck = ((y > model.u_max) & (gu < 0)) | ((y < -model.u_max) & (gu > 0))
        gradients, _ = backward(net, tape, np.where(stuck, 0.0, gu))
        opt.step(gradients, rate=rate * fall)
    V = ExponentialSum(np.r_[p[0], -p[0]], np.r_[p[1], p[1]])
    after = V.after(model)
    opt = Adam(net, rate=rate)
    for t in range(1, polish + 1):
        z = np.clip(rng.uniform(-1.25, 1.25, (batch, n + m)), -1, 1)
        q, uh = z[:, :n] * half, z[:, n:] * model.uh_max
        y, tape = forward(net, z)
        mu = model.mean(q, np.clip(y, -model.u_max, model.u_max), uh)
        e1 = np.exp(np.minimum(mu @ V.a.T + after.b, 30))
        gu = (e1 / e1.sum(axis=1)[:, None] * (V(q) < 1.5)[:, None] / batch) @ V.a @ model.G
        stuck = ((y > model.u_max) & (gu < 0)) | ((y < -model.u_max) & (gu > 0))
        gradients, _ = backward(net, tape, np.where(stuck, 0.0, gu))
        opt.step(gradients, rate=rate * 0.01 ** (t / polish))
    first_layer = net.weights[0] * scale
    net = NeuralNetwork([first_layer, *net.weights[1:]], net.biases)
    return V, InterfaceNetwork(net, -model.u_max, model.u_max)
