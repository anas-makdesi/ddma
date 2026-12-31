"""Smaller models of monotone systems from their steady states (Kawano, Besselink, Scherpen and
Cao 2020, `kawano2020datadriven`; R-0169).

The system is :math:`\\dot x = f(x, u)`, :math:`y = h(x)` (or :math:`x^+ = f(x, u)`) with
:math:`x \\ge 0`, :math:`u \\ge 0`, :math:`f(0, 0) = 0`, :math:`h(0) = 0`, and it is monotone:
larger initial states and inputs give larger states and outputs. Its *steady states*
:math:`w(a) = \\lim_t \\phi(t, 0, a \\mathbf 1)` for constant inputs of size :math:`a` say how
strongly the input reaches every state; :math:`h(w(a)) / a` is the nonlinear dc gain (Def. 3.1).

- :func:`nonlinear_dc_gain` measures :math:`w(a)` on runs from 0 (Sec. III-C). Runs of finite length
  stop below :math:`w(a)`; :func:`steady_upper_bounds` finds proven bounds from above.
- :func:`truncate` deletes states, :math:`\\dot x_r = f_1(x_r, 0, u)` (Sec. IV-A). The output of the
  small model never exceeds the output of the system (Thm. 4.1). For linear systems the error is
  known exactly.
- :func:`cluster_states` and :func:`cluster_model` join states with similar gains,
  :math:`\\dot x_c = \\Gamma f(\\Pi(x_c), u)` (Sec. IV-B). The source fits :math:`\\Pi` by a neural
  network. ddma uses :class:`SteadyStateInterpolation`, which needs no training and meets the
  conditions that the proof of Thm. 4.5 uses, at the measured inputs, if the points given are the
  exact steady states.

Only the choice of the states and :math:`\\Pi` come from data. Both small models evaluate :math:`f`,
so the equations of the system are needed. Monotonicity is checked for linear systems and assumed
for others.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    Deviation,
    ErrorBound,
    ErrorRange,
    Guarantee,
    LinearSystem,
    Method,
    Precision,
    Relation,
    RelationHolds,
    SameInput,
)
from ..core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem, rk4_step
from ..core.system.systems import identity_output
from ..core.system.timedomain import is_continuous_time

__all__ = [
    "SteadyStates",
    "SteadyStateInterpolation",
    "TruncatedModel",
    "ClusteredModel",
    "nonlinear_dc_gain",
    "steady_upper_bounds",
    "select_states",
    "output_weighted_gain",
    "truncate",
    "truncation_error",
    "cluster_states",
    "cluster_model",
]

SOURCE = "kawano2020datadriven"
RESULT = "R-0169"


# ----------------------------------------------------------------------------- the system


def _drift(system, x, u) -> np.ndarray:
    """What is 0 at a steady state: f(x, u), or f(x, u) - x in discrete time (rows)."""
    if is_continuous_time(system.time):
        return system.rhs(x, u)
    return system.step(x, u) - x


def _output(system, x) -> np.ndarray:
    """The outputs of rows of states."""
    if isinstance(system, LinearSystem):
        return x @ system.C.T
    h = system.output_map
    return x if h is None else np.asarray(h(x), float).reshape(x.shape[0], -1)


def _check(system) -> None:
    """The setting of the source; monotonicity itself only for linear systems."""
    if not isinstance(system, (ContinuousTimeSystem, DiscreteTimeSystem, LinearSystem)):
        raise TypeError("needs a system with known equations (continuous or discrete time)")
    if system.n_w:
        raise NotImplementedError("systems with a disturbance are not supported")
    if system.n_u == 0:
        raise ValueError("the system has no input")
    if isinstance(system, LinearSystem):
        if not (system._linear_out or system.output_map is identity_output):
            raise NotImplementedError("a LinearSystem with an output other than C x")
        A = system.A
        if is_continuous_time(system.time):
            A = A - np.diag(np.diag(A))
        if np.any(A < 0) or np.any(system.B < 0) or np.any(system.C < 0):
            raise ValueError(
                "the linear system is not monotone: B, C and A (in continuous time A off its "
                "diagonal) must have no negative entry"
            )
        if np.any(system.D):
            raise NotImplementedError("a feedthrough D is not supported")
    x, u = np.zeros((1, system.n_x)), np.zeros((1, system.n_u))
    if np.any(_drift(system, x, u)) or np.any(_output(system, x)):
        raise ValueError("needs f(0, 0) = 0 and h(0) = 0 (shift the coordinates first)")


def _run(system, x, u, horizon, step, extra=0.0) -> np.ndarray:
    """End states of runs with constant inputs (rows); ``extra`` is added to f."""
    if is_continuous_time(system.time):
        n = max(1, int(np.ceil(horizon / step - 1e-9)))
        return rk4_step(lambda a, b, c: system.rhs(a, b) + extra, x, u, None, horizon, n)
    for _ in range(int(horizon)):
        x = system.step(x, u) + extra
    return x


def _check_horizon(system, horizon, step) -> None:
    if not (np.isfinite(horizon) and horizon > 0):
        raise ValueError("the horizon must be positive and finite")
    if not is_continuous_time(system.time) and horizon != int(horizon):
        raise ValueError("in discrete time the horizon is a whole number of steps")
    if is_continuous_time(system.time) and not (np.isfinite(step) and step > 0):
        raise ValueError("the step must be positive and finite")


def _above(system, z, u) -> np.ndarray:
    """Which rows satisfy f(z, u) <= 0 (in discrete time f(z, u) <= z) by more than the rounding
    of sums over the states, or z + u = z for a large z would pass."""
    ok = np.isfinite(z) & (z >= 0)
    margin = 4 * (system.n_x + 1) * np.finfo(float).eps * np.abs(z)
    return np.all(ok & (_drift(system, z, u) <= -margin), axis=1)


def _inputs(system, amplitudes) -> np.ndarray:
    return np.repeat(np.asarray(amplitudes, float)[:, None], system.n_u, axis=1)


# ----------------------------------------------------------------------------- steady states


@dataclass(frozen=True, eq=False)
class SteadyStates:
    """Steady states of a monotone system for constant inputs :math:`a_k \\mathbf 1`.

    ``amplitudes`` (K,) increasing and positive; ``states`` (K, n), row k for :math:`w(a_k)`: end
    states of runs from 0 (at most :math:`w(a_k)`), or bounds from above
    (:func:`steady_upper_bounds`). Measured end states can be given directly.
    """

    amplitudes: np.ndarray
    states: np.ndarray

    def __post_init__(self):
        a = np.asarray(self.amplitudes, float).reshape(-1)
        W = np.atleast_2d(np.asarray(self.states, float))
        if a.size == 0 or W.shape[0] != a.size:
            raise ValueError("give one state per amplitude")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(W))):
            raise ValueError("amplitudes and states must be finite")
        if a[0] <= 0 or np.any(np.diff(a) <= 0):
            raise ValueError("the amplitudes must be positive and increasing")
        if np.any(W < 0):
            raise ValueError("the states must be nonnegative")
        object.__setattr__(self, "amplitudes", a)
        object.__setattr__(self, "states", W)

    @property
    def gains(self) -> np.ndarray:
        """:math:`w(a_k) / a_k`, the dc gain with the states as outputs (K, n)."""
        return self.states / self.amplitudes[:, None]

    @property
    def average(self) -> np.ndarray:
        """The mean gain of each state over the amplitudes (``DCA`` in Sec. V of the source)."""
        return self.gains.mean(axis=0)


def nonlinear_dc_gain(
    system, amplitudes, horizon: float, *, step: float = 0.05, next_horizon: float | None = None
) -> SteadyStates:
    """The states :math:`\\phi(T, 0, a_k \\mathbf 1)` at the time ``horizon``, an estimate of
    :math:`w(a_k)` from below ([kawano2020datadriven], Sec. III-C).

    With ``next_horizon`` only the first run starts at 0. Each following run starts at the end of
    the one before and is that long (Remark 3.7); the end states are still below :math:`w(a_k)`.
    Continuous time: classical Runge-Kutta with steps of at most ``step``, without a bound on the
    integration error. Discrete time: the horizons are numbers of steps.
    """
    _check(system)
    a = np.asarray(amplitudes, float).reshape(-1)
    if a.size == 0 or a[0] <= 0 or np.any(np.diff(a) <= 0):
        raise ValueError("the amplitudes must be positive and increasing")
    _check_horizon(system, horizon, step)
    U = _inputs(system, a)
    if next_horizon is not None:
        _check_horizon(system, next_horizon, step)
    if next_horizon is None:
        W = _run(system, np.zeros((a.size, system.n_x)), U, horizon, step)
    else:
        W = np.empty((a.size, system.n_x))
        x = np.zeros((1, system.n_x))
        for k in range(a.size):
            x = _run(system, x, U[k : k + 1], next_horizon if k else horizon, step)
            W[k] = x[0]
    return SteadyStates(a, W)


def steady_upper_bounds(
    system, steady: SteadyStates, horizon: float, *, step: float = 0.05, doublings: int = 27
) -> SteadyStates:
    """States :math:`z_k \\ge w(a_k)`: they satisfy :math:`f(z_k, a_k \\mathbf 1) \\le 0` (in
    discrete time :math:`f(z_k, a_k \\mathbf 1) \\le z_k`), and then no run from 0 with inputs
    :math:`0 \\le u \\le a_k \\mathbf 1` ever exceeds :math:`z_k` (R-0169, item 1).

    Search: the run from the estimate for ``horizon`` (up to 16 times as long when that fails) with
    a small positive number added to f,
    otherwise multiples of the estimate and of the vector of ones. The point found is then followed
    for ``horizon``, along which it falls. The inequality is checked at the points kept, so the
    bound does not depend on the integration error, only on rounding in f. The points for several
    amplitudes are combined by minima (R-0169, item 1 (c)).

    A system with several steady states can give a bound far above :math:`w(a_k)`: compare the two.
    Raises ``ValueError`` when no point is found, which does not prove that there is none.
    """
    _check(system)
    _check_horizon(system, horizon, step)
    U = _inputs(system, steady.amplitudes)
    linear = isinstance(system, LinearSystem)
    if linear:
        _minus_a(system)  # raises when the steady state does not exist
    start = np.full_like(steady.states, np.nan)
    push = np.abs(_drift(system, np.zeros_like(start), U)).max(axis=1, keepdims=True) + 1e-12
    # states that the input does not reach stay at 0: tried when a push on all states fails
    at_rest = (steady.states == 0) & (_drift(system, steady.states, U) <= 0)
    pushed = [np.ones_like(at_rest)] + ([~at_rest] if at_rest.any() else [])
    # a longer run helps when a slow state feeds others
    lengths = (1,) if linear else (1, 4, 16)
    for length, where, size in product(lengths, pushed, (1e-6, 1e-4, 1e-2, 1.0)):
        open_ = np.flatnonzero(np.isnan(start[:, 0]))
        if open_.size:
            extra = size * push[open_] * where[open_]
            with np.errstate(all="ignore"):
                if linear:
                    rhs = U[open_] @ system.B.T + extra
                    z = np.linalg.solve(_minus_a(system), rhs.T).T
                else:  # the steady state of f + extra, approached from below
                    z = _run(system, steady.states[open_], U[open_], length * horizon, step, extra)
                good = _above(system, z, U[open_])
            start[open_[good]] = z[good]
    for k in np.flatnonzero(np.isnan(start[:, 0])):
        w = steady.states[k]
        top = max(float(w.max()), 1e-12)
        for z in (
            2.0**j * top * shape[None]
            for shape in (np.ones(w.size), w / top + 1e-9)
            for j in range(1, doublings)
        ):
            if _above(system, z, U[k : k + 1])[0]:
                start[k] = z[0]
                break
        else:
            raise ValueError(
                f"no upper bound found for the amplitude {steady.amplitudes[k]:g} "
                "(a longer horizon can help)"
            )
    out = start.copy()
    # the run falls at all times, so every point of it is a bound; near the steady state rounding
    # decides the sign of f, therefore the last point that passes the check is kept
    parts = np.diff(horizon * np.arange(9) / 8)
    if not is_continuous_time(system.time):
        parts = np.diff(np.unique(np.round(horizon * np.arange(9) / 8)))
    z = start
    for part in parts:
        z = _run(system, z, U, part, step)
        good = _above(system, z, U)
        out[good] = z[good]
    # the smaller of two bounds for a larger input is a bound for the smaller input as well
    out = np.minimum.accumulate(out[::-1], axis=0)[::-1]
    return SteadyStates(steady.amplitudes, out)


# ----------------------------------------------------------------------------- truncation


def select_states(gain, order: int | None = None, *, always=()) -> np.ndarray:
    """Indices of the states to keep, in increasing order: the ``order`` states with the largest
    entries of ``gain`` (n,), or without ``order`` those that reach the mean entry (the rule of
    Sec. V of the source, with :attr:`SteadyStates.average`). ``always``: states that are kept in
    any case, for example those that the output reads."""
    g = np.asarray(gain, float).reshape(-1)
    always = np.unique(np.asarray(always, int))
    if order is None:
        level = g.mean() - 1e-12 * np.abs(g).max()  # equal gains: rounding of the mean
        return np.union1d(np.flatnonzero(g >= level), always)
    if not max(1, always.size) <= int(order) <= g.size:
        raise ValueError("order must lie between the number of states always kept and n")
    rest = [i for i in np.argsort(-g, kind="stable") if i not in always]
    return np.sort(np.concatenate([always, rest[: int(order) - always.size]]).astype(int))


def output_weighted_gain(system) -> np.ndarray:
    """:math:`v_i w_i` for a stable positive :class:`~ddma.core.LinearSystem`: the gain :math:`w`
    from the inputs to state i times the gain :math:`v` from state i to the outputs
    ([sarkar2024cooperative], Sec. 2). The dc gain of the source is :math:`w` alone, which does not
    see whether a state matters for the output."""
    if not isinstance(system, LinearSystem):
        raise TypeError("needs a LinearSystem")
    _check(system)
    M = _minus_a(system)
    return np.linalg.solve(M.T, system.C.sum(axis=0)) * np.linalg.solve(M, system.B.sum(axis=1))


def _stable(system) -> bool:
    try:
        _minus_a(system)
    except ValueError:
        return False
    return True


def _minus_a(system) -> np.ndarray:
    """-A, or I - A in discrete time, after a check of stability."""
    ev = np.linalg.eigvals(system.A)
    if is_continuous_time(system.time):
        if ev.real.max() >= 0:
            raise ValueError("the linear system is not stable")
        return -system.A
    if np.abs(ev).max() >= 1:
        raise ValueError("the linear system is not stable")
    return np.eye(system.n_x) - system.A


def _dc_matrix(system) -> np.ndarray:
    return system.C @ np.linalg.solve(_minus_a(system), system.B)


def _orthant(n: int) -> Box:
    return Box(np.zeros(n), np.full(n, np.inf))


def _reals(p: int) -> Box:
    return Box(np.full(p, -np.inf), np.full(p, np.inf))


def _projected(system, order, lift, project, name, linear=None):
    """The system x_r -> project(f(lift(x_r), u)) with output h(lift(x_r)); ``linear`` = (M, V) when
    both maps are matrices, project(x) = M x and lift(x_r) = V x_r."""
    ct = is_continuous_time(system.time)
    label = (system.name + " " if system.name else "") + name
    p = _output(system, np.zeros((1, system.n_x))).shape[1]
    common = dict(
        state_space=_orthant(order), input_space=system.input_space, time=system.time,
        input_names=system.input_names, name=label,
    )  # fmt: skip
    if linear is not None and isinstance(system, LinearSystem):
        M, V = linear
        return LinearSystem(
            A=M @ system.A @ V, B=M @ system.B, C=system.C @ V, output_space=_reals(p), **common
        )

    def out(x):
        x = np.asarray(x, float)
        y = _output(system, lift(np.atleast_2d(x)))
        return y[0] if x.ndim == 1 else y

    def move(x, u, w):
        z = lift(x)
        return project(system.rhs(z, u) if ct else system.step(z, u))

    common.update(output_space=_reals(p), output_map=out)
    if ct:
        return ContinuousTimeSystem(vector_field=move, **common)
    return DiscreteTimeSystem(dynamics=move, **common)


@dataclass(frozen=True, eq=False)
class TruncatedModel:
    """The result of :func:`truncate`: ``full``, ``reduced`` and the indices ``keep`` of the states
    that are kept, in the order of the reduced state."""

    full: Any
    reduced: Any
    keep: np.ndarray

    def pair(self, x) -> np.ndarray:
        """The reduced state :math:`x_1` of ``x`` (rows allowed)."""
        return np.asarray(x, float)[..., self.keep]

    def lift(self, x_r) -> np.ndarray:
        """The full state with 0 for the deleted states (rows allowed)."""
        x_r = np.asarray(x_r, float)
        x = np.zeros((*x_r.shape[:-1], self.full.n_x))
        x[..., self.keep] = x_r
        return x

    def as_abstraction(self, X0: Box, U: Box) -> Abstraction:
        """The two systems with the relation "same input, and :math:`0 \\le y - y_r \\le
        \\varepsilon`" for initial states in ``X0`` and inputs in ``U`` (boxes of nonnegative
        points).

        :math:`\\varepsilon` is :func:`truncation_error` for a linear system that starts at 0, and
        infinite otherwise. With an infinite :math:`\\varepsilon` the small model proves lower
        bounds on the output, and it shows that an upper limit is broken: if :math:`y_r` breaks
        it, so does :math:`y`. The relation is Thm. 4.1 of the source (R-0169, item 3).
        """
        for S, n, what in ((X0, self.full.n_x, "X0"), (U, self.full.n_u, "U")):
            if not isinstance(S, Box) or S.lo.size != n:
                raise ValueError(f"{what} must be a box of dimension {n}")
            if np.any(S.lo < 0):
                raise ValueError(f"{what} must contain nonnegative points only")
        linear = isinstance(self.full, LinearSystem)
        p = _output(self.full, np.zeros((1, self.full.n_x))).shape[1]
        eps = np.full(p, np.inf)
        exact = linear and not np.any(X0.hi) and np.all(np.isfinite(U.hi)) and _stable(self.full)
        if exact:
            eps = truncation_error(self, U.hi)
        Y = _reals(p)
        full = replace(
            self.full, state_space=_orthant(self.full.n_x), initial=X0, input_space=U,
            output_space=Y,
            output_map=self.full.output_map if linear else (lambda x: _any(self.full, x)),
        )  # fmt: skip
        reduced = replace(self.reduced, initial=Box(self.pair(X0.lo), self.pair(X0.hi)),
                          input_space=U)  # fmt: skip
        relation = Relation(
            "simulation",
            left="concrete",
            output_match=Deviation(),
            precision=Precision(ErrorRange(np.zeros(p), eps)),
            interface=SameInput(),
            two_sided=True,
        )
        assumptions = (
            Assumption(
                "monotone",
                "f(0, 0) = 0, h(0) = 0; larger states and inputs give larger states and outputs "
                + ("(checked: signs of A, B, C)" if linear else "(not checked)"),
                certified=linear,
            ),
            *(
                ()
                if linear or not is_continuous_time(self.full.time)
                else (
                    Assumption(
                        "complete",
                        "runs of the full system from X0 with inputs in U exist for all times",
                        certified=False,
                    ),
                )
            ),
            Assumption("shared_inputs", "both systems receive the same input, with values in U"),
            Assumption("initial_pairing", "x(0) in X0 and x_r(0) = its kept coordinates"),
            Assumption("floating_point", "rounding errors are not bounded", certified=False),
        )
        sources = (Citation(SOURCE, "Thm. 4.1"),)
        order = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=sources + ((Citation(SOURCE, "Prop. 4.3"),) if exact else ()),
            results=(RESULT,),
            note="deleting states of a monotone system lowers the output, at every time",
        )
        bound = Guarantee(
            ErrorBound(metric="y_i - y_r,i, which is never negative", value=eps),
            assumptions=assumptions,
            sources=sources,
            results=(RESULT,),
        )
        method = Method(
            "ddma.dc_gain_reduction.truncate", sources=sources, parameters={"keep": self.keep}
        )
        return Abstraction(full, reduced, relation, (order, bound), method)


def _any(system, x) -> np.ndarray:
    x = np.asarray(x, float)
    y = _output(system, np.atleast_2d(x))
    return y[0] if x.ndim == 1 else y


def truncate(system, keep) -> TruncatedModel:
    """Delete the states that are not in ``keep``: :math:`f_r(x_r, u) = f_1(x_r, 0, u)`,
    :math:`h_r(x_r) = h(x_r, 0)` ([kawano2020datadriven], eq. (30)). A
    :class:`~ddma.core.LinearSystem` stays one."""
    _check(system)
    keep = np.asarray(keep)
    if keep.ndim != 1 or keep.size == 0 or not np.issubdtype(keep.dtype, np.integer):
        raise ValueError("keep must be a list of state indices")
    if len(set(keep.tolist())) != keep.size or keep.min() < 0 or keep.max() >= system.n_x:
        raise ValueError("keep must hold different indices of states")
    V = np.eye(system.n_x)[:, keep]
    reduced = _projected(
        system, keep.size, lambda z: z @ V.T, lambda x: x[:, keep],
        f"({keep.size} states kept)", linear=(V.T, V),
    )  # fmt: skip
    return TruncatedModel(system, reduced, keep)


def truncation_error(model: TruncatedModel, u_max) -> np.ndarray:
    """For a stable positive linear system that starts at 0: the least :math:`\\varepsilon` with
    :math:`0 \\le y(t) - y_r(t) \\le \\varepsilon` for all times and all inputs
    :math:`0 \\le u \\le` ``u_max``, one entry per output: :math:`(G(0) - G_r(0)) u_{max}` with the
    dc gain matrices of the two systems ([kawano2020datadriven], Prop. 4.3; R-0169, item 4)."""
    if not isinstance(model.full, LinearSystem):
        raise TypeError("the exact error is known for linear systems only")
    u = np.broadcast_to(np.asarray(u_max, float), (model.full.n_u,))
    if np.any(u < 0):
        raise ValueError("inputs must be nonnegative")
    return np.maximum((_dc_matrix(model.full) - _dc_matrix(model.reduced)) @ u, 0.0)


# ----------------------------------------------------------------------------- clustering


def cluster_states(
    steady: SteadyStates, *, clusters: int | None = None, distance: float | None = None,
    linkage: str = "single",
) -> np.ndarray:  # fmt: skip
    """Cluster labels 0, 1, ... of the states, by hierarchical clustering with the distance
    :math:`\\frac1K \\sum_k |w_i(a_k) - w_j(a_k)| / a_k` ([kawano2020datadriven], Sec. V, which
    prints the sum; the axis of its Fig. 8 fits the mean).

    Give the number of ``clusters`` or the ``distance`` at which the tree is cut. ``linkage``: any
    of SciPy; ``"single"`` is the default of the MATLAB function the source used."""
    from scipy.cluster import hierarchy

    if (clusters is None) == (distance is None):
        raise ValueError("give either the number of clusters or the distance")
    G = steady.gains
    n = G.shape[1]
    if n == 1:
        return np.zeros(1, int)
    i, j = np.triu_indices(n, 1)
    tree = hierarchy.linkage(np.abs(G[:, i] - G[:, j]).mean(axis=0), linkage)
    if clusters is not None:
        if not 1 <= int(clusters) <= n:
            raise ValueError("the number of clusters must lie in 1..n")
        return hierarchy.cut_tree(tree, n_clusters=int(clusters))[:, 0]
    raw = hierarchy.fcluster(tree, float(distance), criterion="distance")
    return np.unique(raw, return_inverse=True)[1]


class SteadyStateInterpolation:
    """The map :math:`\\Pi` from cluster sums to states: linear between the points
    :math:`(\\Gamma w(a_k), w(a_k))` and (0, 0), and proportional to the last point beyond it.

    Every entry is nondecreasing and depends on its own cluster only, :math:`\\Pi(0) = 0`,
    :math:`\\Pi(\\Gamma w(a_k)) = w(a_k)`, and :math:`\\Gamma \\Pi(x_c) = x_c` (R-0169, item 5).
    With one amplitude it is the matrix :math:`\\Pi_v` of Remark 4.9 of the source, ``matrix``.
    """

    def __init__(self, steady: SteadyStates, labels):
        labels = np.asarray(labels, int).reshape(-1)
        if labels.size != steady.states.shape[1]:
            raise ValueError("give one label per state")
        if set(labels.tolist()) != set(range(labels.max() + 1)):
            raise ValueError("the labels must be 0, 1, ..., without a gap")
        W = np.maximum.accumulate(steady.states, axis=0)
        if np.max(W - steady.states) > 1e-6 * max(1.0, float(W.max())):
            raise ValueError("the steady states of a monotone system must not fall with the input")
        self.labels, self.order = labels, int(labels.max()) + 1
        self._pieces = []
        for c in range(self.order):
            idx = np.flatnonzero(labels == c)
            values = np.vstack([np.zeros(idx.size), W[:, idx]])
            sums = values.sum(axis=1)
            new = np.concatenate([[True], np.diff(sums) > 0])
            values, sums = values[new], sums[new]
            if sums.size == 1:  # never reached by the input: equal shares
                values, sums = np.vstack([values, np.ones(idx.size)]), np.array([0.0, idx.size])
            slopes = np.diff(values, axis=0) / np.diff(sums)[:, None]
            slopes = np.vstack([slopes, values[-1] / sums[-1]])
            self._pieces.append((idx, sums, values, slopes))

    @property
    def matrix(self) -> np.ndarray | None:
        """The matrix of the map when it is linear (one amplitude), else None."""
        if any(s.size > 2 for _, s, _, _ in self._pieces):
            return None
        V = np.zeros((self.labels.size, self.order))
        for c, (idx, _, _, slopes) in enumerate(self._pieces):
            V[idx, c] = slopes[-1]
        return V

    def __call__(self, x_c) -> np.ndarray:
        """The states for rows of cluster sums (at least 0)."""
        x_c = np.asarray(x_c, float)
        z = np.atleast_2d(x_c)
        out = np.empty((z.shape[0], self.labels.size))
        for c, (idx, sums, values, slopes) in enumerate(self._pieces):
            k = np.clip(np.searchsorted(sums, z[:, c], side="right") - 1, 0, sums.size - 1)
            out[:, idx] = values[k] + (z[:, c] - sums[k])[:, None] * slopes[k]
        return out[0] if x_c.ndim == 1 else out


@dataclass(frozen=True, eq=False)
class ClusteredModel:
    """The result of :func:`cluster_model`: the state of ``reduced`` holds the sums of the clusters,
    ``projection`` maps it back to the states of ``full``."""

    full: Any
    reduced: Any
    labels: np.ndarray
    projection: Callable

    def pair(self, x) -> np.ndarray:
        """The cluster sums :math:`\\Gamma x` (rows allowed)."""
        return np.asarray(x, float) @ _gamma(self.labels).T

    def lift(self, x_c) -> np.ndarray:
        """The states :math:`\\Pi(x_c)` (rows allowed)."""
        return self.projection(np.asarray(x_c, float))

    def bounded_by(self, amplitude: float, x) -> bool:
        """Whether the cluster sums :math:`s = \\Gamma x` of a state ``x`` satisfy
        :math:`\\Gamma f(\\Pi(s), a \\mathbf 1) \\le 0` (discrete time: :math:`\\le s`) for
        :math:`a` = ``amplitude``. If so, every run of the small model from 0 with inputs
        :math:`0 \\le u \\le a \\mathbf 1` stays below :math:`s` (R-0169, item 6; needs a
        nondecreasing projection). The test has no tolerance, so rounding can turn a point where
        equality holds into False."""
        x = np.asarray(x, float).reshape(1, -1)
        if amplitude < 0 or np.any(x < 0):
            raise ValueError("the amplitude and the state must be nonnegative")
        s = self.pair(x)
        return bool(np.all(_drift(self.reduced, s, _inputs(self.reduced, [amplitude])) <= 0))


def _gamma(labels) -> np.ndarray:
    labels = np.asarray(labels, int)
    return (labels[None, :] == np.arange(labels.max() + 1)[:, None]).astype(float)


def cluster_model(system, steady: SteadyStates, labels, projection=None) -> ClusteredModel:
    """Join the states of each cluster: :math:`\\dot x_c = \\Gamma f(\\Pi(x_c), u)`, :math:`y_c =
    h(\\Pi(x_c))` ([kawano2020datadriven], eq. (38), which has the states as outputs).

    ``projection`` is :math:`\\Pi` on rows, by default :class:`SteadyStateInterpolation`. To get a
    model whose runs are proven to stay bounded, pass the ``steady`` of :func:`steady_upper_bounds`:
    then :meth:`ClusteredModel.bounded_by` holds at its points, up to rounding. The steady states
    of a nonlinear small model can still be far below those of the system (R-0169, item 6). A
    :class:`~ddma.core.LinearSystem` with one amplitude stays linear (Remark 4.9)."""
    _check(system)
    labels = np.asarray(labels, int).reshape(-1)
    if steady.states.shape[1] != system.n_x or labels.size != system.n_x:
        raise ValueError("steady states, labels and system differ in the number of states")
    itp = SteadyStateInterpolation(steady, labels)
    linear = None
    G = _gamma(labels)
    if projection is None:
        projection = itp
        if itp.matrix is not None:
            linear = (G, itp.matrix)
    reduced = _projected(
        system, itp.order, projection, lambda x: x @ G.T, f"({itp.order} clusters)", linear=linear
    )
    return ClusteredModel(system, reduced, labels, projection)
