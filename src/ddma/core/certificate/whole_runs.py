"""What recorded runs say about **one new run** (R-0322).

:math:`N` runs of a system were recorded, each from a first state drawn independently from the same
law (a disturbance may be random too). Nothing else is known about the system. A
:class:`RunGoal` says what a good run is: it avoids some sets, reaches a target, stays in a
state set, all within ``steps`` steps. :func:`count_runs` counts the bad runs and bounds the chance
that a new run, drawn in the same way, is bad: with confidence :math:`1 - \\beta` over the recorded
runs it is at most :math:`\\bar\\varepsilon`, the upper limit of Clopper and Pearson (1934)
(:func:`count_bound`).

What such a statement is **not**:

- not about every first state: a small set of bad ones can always be missed;
- not about another law of the first state, another controller, or steps after ``steps``;
- not about many new runs at once: each of them has the chance :math:`\\bar\\varepsilon`.

:mod:`ddma.methods.run_certificates` looks for a certificate function on the runs. Its bound,
:func:`compression_bound`, is about the same new run. The function adds an explanation, not a
better number: the plain count is always shown beside it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..bound.data import TransitionData
from ..geometry.sets import EmptySet, UnionSet
from ..guarantee.guarantees import Assumption, Citation, Guarantee, SatisfiedOnNewRun
from ..system.timedomain import TimeScope

__all__ = ["RunCount", "RunGoal", "as_runs", "compression_bound", "count_bound", "count_runs"]

#: theory register: statements about one new run
RESULT = "R-0322"


def _beta(beta) -> float:
    beta = float(beta)
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between 0 and 1")
    return beta


def count_bound(bad: int, n_runs: int, beta: float) -> float:
    """With confidence :math:`1 - \\beta`, a new run is bad with probability at most this number,
    when ``bad`` of ``n_runs`` independent runs were bad: the one-sided upper limit of
    `clopper1934use`. For ``bad = 0`` it is :math:`1 - \\beta^{1/N}`. What "bad" means must not
    depend on the runs. Needs SciPy."""
    from ..system.noise import beta_quantile_above

    k, N, beta = int(bad), int(n_runs), _beta(beta)
    if N < 1 or not 0 <= k <= N:
        raise ValueError("needs n_runs >= 1 and 0 <= bad <= n_runs")
    if k == N:
        return 1.0
    return min(1.0, float(beta_quantile_above(k + 1, N - k, beta)) * (1.0 + 1e-9))


def compression_bound(size: int, n_runs: int, beta: float) -> float:
    """The bound :math:`\\varepsilon(k, \\beta, N)` of `campi2023compression`, Theorem 4, for a
    decision that is made from ``n_runs`` :math:`N` independent samples but rests on ``size``
    :math:`k` of them only.

    The solution of :math:`\\frac{\\beta}{N} \\sum_{m=k}^{N-1} \\binom{m}{k} \\binom{N}{k}^{-1}
    (1 - \\varepsilon)^{-(N-m)} = 1`, and 1 for :math:`k = N`. It grows with :math:`k`, so an upper
    bound on the size may be used instead [elementary: every term of the sum falls with :math:`k`].
    The value is rounded up (relative 1e-9)."""
    s, N, beta = int(size), int(n_runs), _beta(beta)
    if N < 1 or not 0 <= s <= N:
        raise ValueError("needs n_runs >= 1 and 0 <= size <= n_runs")
    if s == N:
        return 1.0
    # i = N - m = 1 .. N - s; log of binom(m, s) / binom(N, s) = sum of log(1 - s / j), j > m
    i = np.arange(1, N - s + 1, dtype=float)
    log_c = np.cumsum(np.log1p(-s / (N + 1.0 - i))) + math.log(beta / N)

    def excess(t):  # log of the left-hand side, t = -log(1 - eps)
        e = log_c + i * t
        top = float(e.max())
        return top + math.log(float(np.exp(e - top).sum()))

    lo, hi = 0.0, 1.0 / N
    while excess(hi) < 0.0:
        lo, hi = hi, 2.0 * hi
    while hi - lo > 1e-10 * hi:
        mid = 0.5 * (lo + hi)
        if excess(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return min(1.0, -math.expm1(-hi) * (1.0 + 1e-9))


def as_runs(runs, steps: int | None = None) -> np.ndarray:
    """The states of recorded runs as an array (N, steps + 1, n).

    ``runs``: such an array, a list of arrays (T + 1, n), or a
    :class:`~ddma.core.TransitionData` with run indices. Every run needs at least ``steps`` steps;
    later ones are cut off (``steps`` None: all runs must have the same length)."""
    if isinstance(runs, TransitionData):
        if not runs.sampling.exact_states:
            raise ValueError("the states were read with an error; the goal needs the true ones")
        parts = []
        for r, one in runs.runs().items():
            X, _, Y = one.arrays()
            whole = np.array_equal(one.step, np.arange(len(one)))
            if not whole or not np.array_equal(X[1:], Y[:-1]):
                raise ValueError(f"run {r} has a gap or does not begin at step 0")
            parts.append(np.vstack([X, Y[-1:]]))
        runs = parts
    parts = [np.asarray(r, float) for r in runs]
    if not parts:
        raise ValueError("give at least one run")
    if any(p.ndim != 2 or p.shape[1] != parts[0].shape[1] for p in parts):
        raise ValueError("each run is an array (steps + 1, n)")
    T = parts[0].shape[0] - 1 if steps is None else int(steps)
    for i, p in enumerate(parts):
        if len(p) < T + 1 or (steps is None and len(p) != T + 1):
            raise ValueError(f"run {i} has {len(p) - 1} steps, needed are {T}")
    return np.stack([p[: T + 1] for p in parts])


def flat_sets(S) -> tuple:
    """A set, a list of sets or a union as a tuple of its members."""
    if S is None:
        return ()
    parts = [S] if hasattr(S, "contains") else list(S)
    out = []
    for p in parts:
        if isinstance(p, UnionSet):
            out += flat_sets(p.members)
        elif not isinstance(p, EmptySet):
            out.append(p)
    return tuple(out)


def inside(sets, X) -> np.ndarray:
    """Whether each state of ``X`` (..., n) lies in one of ``sets``; False where it is not
    finite."""
    P = X.reshape(-1, X.shape[-1])
    finite = np.all(np.isfinite(P), axis=1)
    out = np.zeros(len(P), bool)
    for S in sets:
        out[finite] |= np.asarray(S.contains(P[finite]), bool).reshape(-1)
    return out.reshape(X.shape[:-1])


@dataclass(frozen=True, eq=False)
class RunGoal:
    """What a good run is, within ``steps`` steps (`rickard2026datadriven`, Properties 1 to 3).

    - ``avoid``: a set or a list of sets that no state :math:`x(0), \\dots, x(T)` lies in;
    - ``target``: a set or a list of sets that some state :math:`x(0), \\dots, x(T)` lies in (none:
      nothing has to be reached); a certificate needs convex ones;
    - ``state_set``: the set that all these states lie in (None: no such condition).

    A run with a state that is not a finite number is not good."""

    steps: int
    avoid: Any = ()
    target: Any = ()
    state_set: Any = None

    def __post_init__(self):
        if int(self.steps) < 1:
            raise ValueError("steps must be at least 1")
        object.__setattr__(self, "steps", int(self.steps))
        object.__setattr__(self, "avoid", flat_sets(self.avoid))
        target = flat_sets(self.target)
        if not target and not (self.target is None or np.size(self.target) == 0):
            raise ValueError("the target is empty: no run can reach it")
        object.__setattr__(self, "target", target)
        if not (self.avoid or self.target or self.state_set is not None):
            raise ValueError("give a set to avoid, a target or a state set")

    @property
    def name(self) -> str:
        """``"safety"`` without a target, else ``"reach_avoid"``."""
        return "reach_avoid" if self.target else "safety"

    def met(self, runs) -> np.ndarray:
        """Per run whether it is good."""
        X = as_runs(runs, self.steps)
        ok = np.all(np.isfinite(X), axis=(1, 2))
        ok &= ~np.any(inside(self.avoid, X), axis=1)
        if self.state_set is not None:
            ok &= np.all(inside((self.state_set,), X), axis=1)
        if self.target:
            ok &= np.any(inside(self.target, X), axis=1)
        return ok


def new_run_guarantee(goal: RunGoal, risk: float, beta: float, n_runs: int, sources, note: str,
                      results=(RESULT,)) -> Guarantee:  # fmt: skip
    """The guarantee "a new run meets ``goal`` with probability at least 1 - ``risk``"."""
    drawn = Assumption(
        "independent_runs",
        "the recorded runs and the new run are drawn independently from one law: the same law of "
        "the first state (and of the noise), the same system and controller",
        parameters={"runs": int(n_runs)},
    )
    return Guarantee(
        SatisfiedOnNewRun(goal.name, max(0.0, 1.0 - float(risk)), goal.steps),
        assumptions=(drawn,),
        confidence=1.0 - float(beta),
        sources=tuple(sources),
        results=results,
        time_scope=TimeScope("steps"),
        note=note,
    )


@dataclass(frozen=True, eq=False)
class RunCount:
    """The plain count (:func:`count_runs`): ``bad`` of ``n_runs`` runs missed the ``goal``.
    ``risk``: with confidence :math:`1 - \\beta` a new run misses it with at most this chance."""

    goal: RunGoal
    n_runs: int
    bad: int
    beta: float

    @property
    def risk(self) -> float:
        """:func:`count_bound` of these numbers."""
        return count_bound(self.bad, self.n_runs, self.beta)

    @property
    def guarantee(self) -> Guarantee:
        """The statement as a :class:`~ddma.core.Guarantee`."""
        note = f"{self.bad} of {self.n_runs} recorded runs missed the goal"
        source = Citation("clopper1934use", "the one-sided limit")
        return new_run_guarantee(self.goal, self.risk, self.beta, self.n_runs, [source], note)


def count_runs(runs, goal: RunGoal, beta: float = 1e-5) -> RunCount:
    """Count the recorded runs that miss ``goal``. The goal must be chosen before looking at the
    runs, and the runs must be independent draws of one law. ``runs``: as in :func:`as_runs`."""
    ok = goal.met(runs)
    return RunCount(goal, len(ok), int(np.sum(~ok)), _beta(beta))
