"""Interval Markov decision processes as plain arrays, for the outside solvers.

An interval MDP (bounded-parameter MDP, [givan2000bounded]) has finitely many states; in a
state :math:`s` one of its actions :math:`a` is chosen, and the next state is drawn from some
distribution :math:`p` with :math:`\\underline P(s, a, t) \\le p(t) \\le \\overline P(s, a, t)`
for all :math:`t`. The bounds must satisfy
:math:`\\sum_t \\underline P(s, a, t) \\le 1 \\le \\sum_t \\overline P(s, a, t)`
([mathiesen2024intervalmdp], Sec. 2), which holds exactly when such a distribution exists
[elementary]. An ordinary MDP has equal bounds.

:class:`IntervalMDPModel` belongs to the tool adapters. It is not a core record and carries
no guarantee about a concrete system.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

__all__ = ["IntervalMDPModel", "read_bmdp_tool", "write_bmdp_tool"]

#: how far the sums of a row may miss 1 and still count as rounding
SUM_TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class IntervalMDPModel:
    """An interval MDP in sparse form; all numbers start at 0.

    A *pair* is a state with one of its actions. The pairs of state ``s`` are
    ``pair_ptr[s]:pair_ptr[s + 1]`` (at least one), and pair ``k`` has the action label
    ``pair_action[k]`` (labels differ within a state; states may share them). Its possible
    successors are ``succ[succ_ptr[k]:succ_ptr[k + 1]]``, in increasing order, with
    probability bounds ``lower`` and ``upper`` at the same positions; every other state has
    probability 0. The order of pairs and successors is kept as given.

    The constructor checks all of this, ``0 <= lower <= upper <= 1``, and that each pair
    admits a distribution (up to a rounding error of 1e-9 in the sums).
    """

    pair_ptr: np.ndarray
    pair_action: np.ndarray
    succ_ptr: np.ndarray
    succ: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        for name in ("pair_ptr", "pair_action", "succ_ptr", "succ"):
            a = np.asarray(getattr(self, name))
            if a.ndim != 1 or (a.size and not np.issubdtype(a.dtype, np.integer)):
                raise ValueError(f"{name} must be a one-dimensional integer array")
            object.__setattr__(self, name, a.astype(np.int64))
        for name in ("lower", "upper"):
            a = np.array(getattr(self, name), dtype=float)
            if a.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            object.__setattr__(self, name, a)
        self._check()

    def _check(self):
        pp, sp = self.pair_ptr, self.succ_ptr
        if pp.size < 2 or pp[0] != 0 or np.any(np.diff(pp) < 1):
            raise ValueError(
                "pair_ptr must start at 0 and give every state at least one pair (a state "
                "without actions needs a self-loop)"
            )
        if self.pair_action.size != pp[-1] or sp.size != pp[-1] + 1:
            raise ValueError("pair_action and succ_ptr do not match the number of pairs")
        if sp[0] != 0 or np.any(np.diff(sp) < 1):
            raise ValueError("succ_ptr must start at 0 and give every pair a successor")
        if not self.succ.size == self.lower.size == self.upper.size == sp[-1]:
            raise ValueError("succ, lower and upper do not match the number of transitions")
        if self.succ.min() < 0 or self.succ.max() >= self.n_states:
            raise ValueError("a successor is not a state")
        inside = np.ones(self.succ.size, bool)
        inside[sp[:-1]] = False  # the first successor of each pair has none before it
        if np.any(np.diff(self.succ, prepend=-1)[inside] <= 0):
            raise ValueError("the successors of a pair must be increasing, without repeats")
        states = self.pair_states()
        order = np.lexsort((self.pair_action, states))
        s, a = states[order], self.pair_action[order]
        if np.any((s[1:] == s[:-1]) & (a[1:] == a[:-1])):
            raise ValueError("a state has the same action label twice")
        # written so that a NaN fails
        if not np.all((self.lower >= 0) & (self.lower <= self.upper) & (self.upper <= 1)):
            raise ValueError("the bounds must satisfy 0 <= lower <= upper <= 1")
        lo, hi = self.sums()
        if np.any(lo > 1 + SUM_TOLERANCE) or np.any(hi < 1 - SUM_TOLERANCE):
            k = int(np.argmax((lo > 1 + SUM_TOLERANCE) | (hi < 1 - SUM_TOLERANCE)))
            raise ValueError(
                f"state {states[k]}, action {self.pair_action[k]} admits no distribution: the "
                f"lower bounds sum to {lo[k]:.12g} and the upper bounds to {hi[k]:.12g}"
            )

    @property
    def n_states(self) -> int:
        """Number of states."""
        return self.pair_ptr.size - 1

    @property
    def n_pairs(self) -> int:
        """Number of state-action pairs."""
        return self.succ_ptr.size - 1

    @property
    def n_transitions(self) -> int:
        """Number of stored successors over all pairs."""
        return self.succ.size

    def pair_states(self) -> np.ndarray:
        """The state of each pair."""
        return np.repeat(np.arange(self.n_states), np.diff(self.pair_ptr))

    def sums(self):
        """Per pair, the sum of the lower and the sum of the upper bounds."""
        return (
            np.add.reduceat(self.lower, self.succ_ptr[:-1]),
            np.add.reduceat(self.upper, self.succ_ptr[:-1]),
        )

    @classmethod
    def from_dense(cls, lower, upper, enabled=None) -> IntervalMDPModel:
        """From arrays of shape ``(states, actions, states)``. ``enabled`` (states, actions)
        says which actions a state has (default all). Successors with upper bound 0 are not
        stored."""
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        if lower.ndim != 3 or lower.shape != upper.shape or lower.shape[0] != lower.shape[2]:
            raise ValueError("lower and upper must both have shape (states, actions, states)")
        n, m, _ = lower.shape
        on = np.ones((n, m), bool) if enabled is None else np.asarray(enabled, bool)
        if on.shape != (n, m):
            raise ValueError(f"enabled must have shape {(n, m)}")
        s, a = np.nonzero(on)
        low, up = lower[s, a], upper[s, a]
        # checked here too: a dropped entry would hide a wrong bound
        if not np.all((low >= 0) & (low <= up) & (up <= 1)):
            raise ValueError("the bounds must satisfy 0 <= lower <= upper <= 1")
        k, t = np.nonzero(up != 0)
        return cls(
            np.concatenate([[0], np.cumsum(on.sum(axis=1))]),
            a,
            np.concatenate([[0], np.cumsum(np.bincount(k, minlength=s.size))]),
            t,
            low[k, t],
            up[k, t],
        )


def _states(name, states, n) -> np.ndarray:
    """State numbers from a mask of length ``n`` or a list of numbers."""
    # a set or a generator would become a single object in asarray
    a = np.asarray(states if isinstance(states, np.ndarray) else list(states))
    if a.dtype == bool:
        if a.shape != (n,):
            raise ValueError(f"{name} as a mask needs one entry per state")
        return np.flatnonzero(a)
    if a.size == 0:
        return np.zeros(0, np.int64)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() >= n:
        raise ValueError(f"{name} must be a mask or a list of state numbers below {n}")
    return np.unique(a)


def write_bmdp_tool(path, model: IntervalMDPModel, terminal=()) -> None:
    """Write the text format of bmdp-tool ([mathiesen2024intervalmdp], Sec. 3.1; header as in
    IntervalMDP.jl's documentation, ``docs/src/data.md``): the numbers of states, actions and
    terminal states, the terminal states one per line, then lines
    ``state action successor lower upper``. The bounds are written as they are.

    IntervalMDP.jl itself reads such a file only when its name ends in ``.txt``, every lower
    bound is positive, and the sums of each row satisfy ``lower <= 1 <= upper`` without
    rounding error. :func:`solve_with_intervalmdp` has none of these limits.

    The format needs the same actions 0, 1, ..., m - 1 in every state; other models are
    refused. ``terminal``: the states to reach, as a mask or as numbers
    (written once each, in increasing order)."""
    m = int(model.pair_ptr[1])
    if np.any(np.diff(model.pair_ptr) != m) or np.any(
        model.pair_action != np.tile(np.arange(m), model.n_states)
    ):
        raise ValueError("the bmdp-tool format needs the actions 0, 1, ... in every state")
    terminal = _states("terminal", terminal, model.n_states).tolist()
    k = np.repeat(np.arange(model.n_pairs), np.diff(model.succ_ptr))
    lines = [str(model.n_states), str(m), str(len(terminal)), *map(str, terminal)]
    lines += [
        f"{s} {a} {t} {lo!r} {hi!r}"
        for s, a, t, lo, hi in zip(
            (k // m).tolist(),
            (k % m).tolist(),
            model.succ.tolist(),
            model.lower.tolist(),
            model.upper.tolist(),
        )
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def read_bmdp_tool(path):
    """Read a bmdp-tool text file: ``(model, terminal)`` with ``terminal`` an integer array.
    A state may have fewer actions than the file declares, but at least one."""
    tokens = Path(path).read_text().split()
    n, m, n_terminal = (int(v) for v in tokens[:3])
    terminal = np.array(tokens[3 : 3 + n_terminal], dtype=np.int64)
    body = tokens[3 + n_terminal :]
    if not body or len(body) % 5:
        raise ValueError("a transition line needs: state action successor lower upper")
    s, a, t = (np.array(body[i::5], dtype=np.int64) for i in range(3))
    lower, upper = (np.array(body[i::5], dtype=float) for i in (3, 4))
    if s.min() < 0 or s.max() >= n or a.min() < 0 or a.max() >= m:
        raise ValueError("a transition line names a state or action outside the declared range")
    if terminal.size != n_terminal or np.any((terminal < 0) | (terminal >= n)):
        raise ValueError("a terminal state is not a state")
    order = np.lexsort((t, a, s))
    s, a, t, lower, upper = s[order], a[order], t[order], lower[order], upper[order]
    first = np.flatnonzero(np.r_[True, (s[1:] != s[:-1]) | (a[1:] != a[:-1])])
    model = IntervalMDPModel(
        np.concatenate([[0], np.cumsum(np.bincount(s[first], minlength=n))]),
        a[first],
        np.r_[first, s.size],
        t,
        lower,
        upper,
    )
    return model, terminal
