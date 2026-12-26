"""Finite abstraction with memory from randomly explored runs, right for most start states up
to a horizon (Coppola, Peruffo and Mazo 2026, Automatica, "Data-driven abstractions for control
systems via random exploration", [coppola2026datadriven]).

The system :math:`x^+ = f(x, u)` is deterministic and unknown, its input set :math:`U` and its
output set :math:`Y` are finite. :math:`N` runs of :math:`H` moves are drawn: the first state
from a law :math:`\\mu`, the input sequence uniformly from :math:`U^H`. Only the outputs are
recorded. A **word** is a piece :math:`y_{k-\\ell-1} u_{k-\\ell-1} \\dots u_{k-1} y_k` of a run,
filled with the blank symbol :math:`\\diamond` before time 0. The states of the abstraction are
the last :math:`\\ell + 1` outputs with the :math:`\\ell` inputs between them, and the words that
were seen are its transitions (Def. 14 of the source, the data-driven version of the strongest
asynchronous :math:`\\ell`-complete approximation of Schmuck and Raisch).

What is known about words that were *not* seen, for a new run (R-0105):

1. With confidence :math:`1 - \\beta` over the data, a run with a drawn first state and a drawn
   input sequence shows an unseen word with probability at most :math:`\\epsilon`
   (:func:`unseen_run_bound`; Lemma 17 of the source, with Theorem 4 of
   [campi2023compression]).
2. The first states from which **some** input sequence of :math:`m \\le H` moves shows an unseen
   word have probability at most :math:`\\epsilon |U|^m`. The source proves :math:`m = H`
   (Prop. 19, Cor. 21); :math:`m < H` is the same proof [elementary]. From any other first state
   every controller stays inside the abstraction, also one that reacts to the outputs.
3. Beyond :math:`H` moves: :func:`longer_run_factor` and
   :meth:`ExplorationAbstraction.with_settled_output`. Props. 24 and 27 of the source (arXiv
   v2) are **false as printed** (counterexamples in R-0105); ddma uses corrected versions, new
   and unproven, which follow the authors' own argument for systems without inputs
   ([coppola2022datadriven], Prop. 3, Cor. 1).

So a controller found on the abstraction is right for most first states, and nothing is promised
for a given one.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from ..core import (
    Assumption,
    Citation,
    DiscreteTime,
    Equal,
    ExplicitTransitions,
    FiniteSet,
    Guarantee,
    InputPoints,
    MostStates,
    Relation,
    RelationHolds,
    Sampling,
    most_states_guarantee,
)
from ..core.relations import RelationError
from ..synthesis.controllers import reach_avoid
from .grid_reach import REACH_SOURCE, sampled_scope

__all__ = [
    "EXPLORATION",
    "BLANK",
    "EXIT",
    "ExplorationAbstraction",
    "ExplorationReachController",
    "build_exploration_abstraction",
    "explore_runs",
    "longer_run_factor",
    "minimum_unseen_run_bound",
    "settling_steps",
    "unseen_run_bound",
]

EXPLORATION = "coppola2026datadriven"
COMPRESSION = "campi2023compression"
EXPLORATION_SOURCE = Citation(EXPLORATION, "Def. 14, Prop. 19, Cor. 21")
#: the symbol :math:`\\diamond` (no output or input before time 0) in the tables of words
BLANK = -1
#: the output stored for a run that has left the state set
EXIT = -2


# ------------------------------------------------------------------- probability of the unseen


def unseen_run_bound(complexity: int, n_runs: int, beta: float) -> float:
    """:math:`\\epsilon(s, \\beta, N)`: with confidence :math:`1 - \\beta` over :math:`N` =
    ``n_runs`` independent runs, a new run shows something that none of them showed with
    probability at most :math:`\\epsilon`, where ``complexity`` :math:`s` is the size of a
    smallest set of runs that already shows everything seen.

    The solution of :math:`\\frac{\\beta}{N} \\sum_{m=s}^{N-1} \\binom{m}{s} \\binom{N}{s}^{-1}
    (1 - \\epsilon)^{-(N-m)} = 1` ([campi2023compression], Theorem 4; the source cites
    the bound without its equation; its printed 7.49e-4 for s = 633 is 7.483e-4 here), 1 for
    :math:`s = N`. It grows with :math:`s`, so an
    upper bound on the smallest size may be used instead [elementary: every term of the sum
    falls with :math:`s`]. The value is rounded up (relative 1e-9).
    """
    s, N = int(complexity), int(n_runs)
    if N < 1 or not 0 <= s <= N:
        raise ValueError("needs n_runs >= 1 and 0 <= complexity <= n_runs")
    beta = float(beta)
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between 0 and 1")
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


def minimum_unseen_run_bound(n_runs: int, beta: float) -> float:
    """A lower bound on what :func:`unseen_run_bound` can give for ``n_runs`` runs whatever
    they show, the bound for complexity 1. Use it to see before sampling whether
    :math:`\\epsilon |U|^m < 1` is possible at all."""
    return unseen_run_bound(min(1, int(n_runs)), n_runs, beta)


def longer_run_factor(extra: int, horizon: int, memory: int, growth: float) -> float:
    """:math:`\\nu \\ge 1` with :math:`\\mu(V_{H+T}) \\le \\nu\\, \\mu(V_H)`, where
    :math:`V_m` holds the first states from which some input sequence of :math:`m` moves shows
    an unseen word, :math:`T` = ``extra``, :math:`H` = ``horizon`` :math:`> \\ell` = ``memory``.

    ``growth`` :math:`\\lambda = |U| \\rho`, where :math:`\\mu(\\{x : f(x, u) \\in S\\}) \\le
    \\rho \\mu(S)` for every input and every measurable :math:`S`. For the uniform law and a map
    that is Lipschitz invertible with constant :math:`m_X` in the Euclidean norm,
    :math:`\\rho = m_X^{-n}` ([coppola2026datadriven], Lemma 22); for :math:`x^+ = A x + B u`,
    :math:`\\rho = 1 / |\\det A|`.

    With :math:`b = H - \\ell` and :math:`\\tau = \\lceil T / b \\rceil`, the smaller of
    :math:`1 + \\sum_{i=0}^{\\tau-1} \\lambda^{T - i b}` and
    :math:`\\lambda^T + \\sum_{i=0}^{\\tau-1} \\lambda^{i b}` (R-0105, new, unproven). Prop. 24
    of the source has :math:`b = H + 1`, which is too large (R-0105 has a counterexample); the
    two agree for :math:`T \\le H - \\ell`.
    """
    T, H, mem, lam = int(extra), int(horizon), int(memory), float(growth)
    if mem < 0 or H <= mem:
        raise ValueError("needs horizon > memory >= 0")
    if T < 0 or not 0.0 <= lam < math.inf:
        raise ValueError("extra must be at least 0 and growth at least 0 and finite")
    if T == 0:
        return 1.0
    b = H - mem
    tau = -(-T // b)
    try:
        down = 1.0 + math.fsum(lam ** (T - i * b) for i in range(tau))
        up = lam**T + math.fsum(lam ** (i * b) for i in range(tau))
    except OverflowError:
        return math.inf
    return min(down, up)


def settling_steps(rate: float, reach: float, radius: float, drift: float = 0.0) -> int:
    """:math:`k = \\lceil \\log_{l_X}(r - \\rho) - \\log_{l_X} \\psi \\rceil` (at least 0):
    after :math:`k` moves every run is, and stays, within ``radius`` :math:`r` of the fixed
    point ([coppola2026datadriven], Lemma 26, Prop. 27). ``rate`` :math:`l_X < 1`: contraction
    rate in the state; ``reach`` :math:`\\psi`: largest distance from the fixed point to a first
    state; ``drift`` :math:`\\rho = l_U \\sup_u d(u, u^*) / (1 - l_X)`."""
    rate, psi, r, rho = float(rate), float(reach), float(radius), float(drift)
    if not 0.0 < rate < 1.0 or psi <= 0.0 or rho < 0.0:
        raise ValueError("needs 0 < rate < 1, reach > 0 and drift >= 0")
    if r <= rho:
        raise ValueError("the radius must be larger than the drift: runs need not settle")
    k = max(0, math.ceil((math.log(r - rho) - math.log(psi)) / math.log(rate)))
    while rate**k * psi + rho > r:  # rounding of the logarithms
        k += 1
    return k


# --------------------------------------------------------------------------------- exploration


def explore_runs(
    simulate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    draw: Callable[[np.random.Generator, int], np.ndarray],
    output: Callable[[np.ndarray], np.ndarray],
    inputs,
    n_runs: int,
    horizon: int,
    rng: np.random.Generator | None = None,
    batch: int = 500_000,
):
    """Draw ``n_runs`` runs of ``horizon`` moves and return ``(outputs, inputs)``, integer
    arrays (N, H + 1) and (N, H): the data set :math:`D` of [coppola2026datadriven], eq. (15).

    ``simulate(x, u)``: successors (k, n) of the states ``x`` (k, n) under the inputs ``u``
    (k, m), row by row; the system must be deterministic. ``draw(rng, k)``: k independent first
    states. ``output(x)``: the output of each row as a number 0, 1, ..., or -1 for a state
    outside the state set. A run that leaves the state set stays outside: its outputs are -1
    from then on, and it is not simulated further. ``inputs`` (p, m): the input set; input
    sequences are uniform on its :math:`H`-fold product. ``batch``: most runs simulated at once
    (memory only).
    """
    N, H = int(n_runs), int(horizon)
    if N < 1 or H < 1:
        raise ValueError("n_runs and horizon must be at least 1")
    rng = np.random.default_rng() if rng is None else rng
    pts = np.atleast_2d(np.asarray(inputs, float))
    ys = np.full((N, H + 1), -1, np.int32)
    us = np.zeros((N, H), np.min_scalar_type(len(pts) - 1))
    for s in range(0, N, int(batch)):
        e = min(N, s + int(batch))
        x = np.array(draw(rng, e - s), float).reshape(e - s, -1)
        us[s:e] = rng.integers(len(pts), size=(e - s, H))
        ys[s:e, 0] = np.asarray(output(x)).reshape(-1)
        alive = np.flatnonzero(ys[s:e, 0] >= 0)
        for k in range(H):
            if alive.size == 0:
                break
            x[alive] = simulate(x[alive], pts[us[s + alive, k]])
            y = np.asarray(output(x[alive])).reshape(-1)
            ys[s + alive, k + 1] = y
            alive = alive[y >= 0]
    return ys, us


def _padded(ys, us, mem):
    """Outputs and inputs with ``mem + 1`` blanks before time 0."""
    pad = np.full((len(ys), mem + 1), BLANK, np.int64)
    return np.concatenate([pad, ys], axis=1), np.concatenate([pad, us], axis=1)


def _late(a, n):
    """``a`` moved ``n`` columns to the right, filled with 0 (nothing before time 0)."""
    out = np.zeros_like(a)
    if n < a.shape[1]:
        out[:, n:] = a[:, : a.shape[1] - n]
    return out


def _number(raw):
    """``(codes, first)``: equal entries get equal numbers 1, 2, ...; ``first``: flat index of
    the first entry with each number."""
    _, first, inv = np.unique(raw, return_index=True, return_inverse=True)
    return np.asarray(inv).reshape(raw.shape) + 1, first


def _word_codes(ys, us, mem, n_y, n_u):
    """``(codes, first)``: a number 0, 1, ... per run and time for the word that ends there,
    equal exactly for equal words, and where each number occurs first (flat index). The last
    ``mem + 1`` pairs (input, output) are numbered by doubling: a window is two shorter ones."""
    Y = ys.astype(np.int64) + 1
    U = np.concatenate([np.zeros((len(us), 1), np.int64), us.astype(np.int64) + 1], axis=1)
    codes, _ = _number(U * (n_y + 1) + Y)
    length = 1
    while length < mem + 1:
        step = min(length, mem + 1 - length)
        codes, _ = _number(_late(codes, step) * (int(codes.max()) + 1) + codes)
        length += step
    codes, first = _number(codes * (n_y + 1) + _late(Y, mem + 1))
    return codes - 1, first


def _greedy_cover(codes, n_words):
    """Size of a set of runs that shows every word, by the greedy rule (each time a run with the
    most words not yet shown): an upper bound on the complexity (Remark 15 of the source).
    ``codes`` (N, K): words of each run, -1 for none. The gain of a run only falls, so a run
    whose gain is up to date and at least the recorded gain of every other run is the best one
    (lazy greedy)."""
    rows = np.sort(codes, axis=1)
    rows[:, 1:][rows[:, 1:] == rows[:, :-1]] = -1
    rows = np.unique(np.sort(rows, axis=1), axis=0)
    unseen = np.ones(n_words + 1, bool)
    unseen[n_words] = False  # the entry -1 reads this one
    left = n_words
    heap = [(-int(g), i) for i, g in enumerate((rows >= 0).sum(axis=1))]
    heapq.heapify(heap)
    size = 0
    while left > 0:
        _, i = heap[0]
        gain = int(np.count_nonzero(unseen[rows[i]]))
        if -gain > heap[0][0]:  # out of date: put it back where it belongs
            heapq.heapreplace(heap, (-gain, i))
            continue
        heapq.heappop(heap)
        unseen[rows[i]] = False
        left -= gain
        size += 1
    return size


# --------------------------------------------------------------------------------- abstraction


def _rows_index(rows):
    return {r.tobytes(): i for i, r in enumerate(np.ascontiguousarray(rows, np.int64))}


@dataclass(eq=False)
class ExplorationAbstraction:
    """The data-driven abstraction :math:`\\hat S_\\ell` of [coppola2026datadriven], Def. 14
    (:func:`build_exploration_abstraction`).

    - ``words`` (k, 2l + 3): the seen words :math:`y u y \\dots u y`, oldest first,
      :data:`BLANK` before time 0; ``n_outputs``, ``inputs`` (p, m), ``memory`` :math:`\\ell`,
      ``horizon`` :math:`H`.
    - ``n_runs`` :math:`N`, ``beta``, ``complexity`` (size of a set of runs that shows every
      word), ``violation`` :math:`\\epsilon`.
    - ``states`` (n, 2l + 1): the last outputs and inputs of each state; ``initial_state[y]``:
      the state of a run that starts with output ``y`` (-1 if never seen).
    - ``measure``: probability of each output under the law of the first state, or None.
    - ``settled``: ``(output, steps)`` after :meth:`with_settled_output`, else None.

    A run that leaves the state set ends in a state without successors whose last output is
    :data:`EXIT` (:attr:`exits`); it must be avoided. It is a system of the finite contract
    (:meth:`finite_transitions`), so every solver of :mod:`ddma.synthesis` takes it.
    """

    words: np.ndarray
    n_outputs: int
    inputs: np.ndarray
    memory: int
    horizon: int
    n_runs: int
    beta: float
    complexity: int
    violation: float
    measure: np.ndarray | None = None
    law: Any = "the law the first states were drawn from"
    settled: tuple | None = None
    n_seen: int = 0
    time: Any = None
    sampling: Any = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        w = np.asarray(self.words, np.int64)
        moves = w[:, -2] != BLANK
        both = np.concatenate([w[:, 2:], w[moves, :-2]])
        self.states, inv = np.unique(both, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        dst = inv[: len(w)][moves]
        src = inv[len(w) :]
        p = w[moves, -2]
        n_p = len(self.inputs)
        order = np.lexsort((dst, src * n_p + p))
        pair = (src * n_p + p)[order]
        counts = np.bincount(pair, minlength=len(self.states) * n_p)
        ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        enabled = (counts > 0).reshape(len(self.states), n_p)
        self._finite = ExplicitTransitions(enabled, ptr, dst[order].astype(np.int64))
        # (pair, next output) determines the next state: a sorted table for fast tracking
        self._base = self.n_outputs + 2  # outputs, exit and blank as numbers 0 .. base - 1
        key = pair * self._base + w[moves, -1][order] % self._base
        by = np.argsort(key)
        self._keys, self._next = key[by], dst[order][by]
        self._index = _rows_index(self.states)
        # with memory 0 a state is one output, so an output seen only later also counts as a
        # start: the abstraction has more runs, which is on the safe side
        self.initial_state = np.full(self.n_outputs, -1, np.int64)
        for y in range(self.n_outputs):
            row = np.full(2 * self.memory + 1, BLANK, np.int64)
            row[-1] = y
            self.initial_state[y] = self._index.get(row.tobytes(), -1)

    # -- the finite system

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.states)

    @property
    def n_inputs(self) -> int:
        """:math:`|U|`."""
        return len(self.inputs)

    @property
    def n_transitions(self) -> int:
        """Number of transitions (words with an input at the end)."""
        return len(self._next)

    @property
    def outputs(self) -> np.ndarray:
        """The output :math:`y_k` of each state (its last symbol; -2 after an exit)."""
        return self.states[:, -1]

    @property
    def exits(self) -> np.ndarray:
        """The states reached by leaving the state set (no successors)."""
        return self.outputs == EXIT

    def finite_transitions(self):
        """The transitions as the shared finite contract
        (:class:`ddma.core.FiniteTransitions`)."""
        return self._finite

    def advance(self, q, p, y) -> np.ndarray:
        """The state after input ``p`` and output ``y`` (-1: the run left the state set) from
        the states ``q``; -1 where this was never seen (or ``q`` is -1). All arrays of one
        length."""
        q, p, y = (np.atleast_1d(np.asarray(a, np.int64)) for a in (q, p, y))
        y = np.where(y < 0, EXIT, y)
        key = (q * self.n_inputs + p) * self._base + y % self._base
        i = np.minimum(np.searchsorted(self._keys, key), max(0, len(self._keys) - 1))
        if not len(self._keys):
            return np.full(q.shape, -1, np.int64)
        return np.where((q >= 0) & (self._keys[i] == key), self._next[i], -1)

    def follows(self, outputs, inputs) -> np.ndarray:
        """Whether each run (rows of ``outputs`` (k, m + 1), ``inputs`` (k, m), numbered as in
        :func:`explore_runs`) is a run of the abstraction: it shows no unseen word."""
        ys, us = np.atleast_2d(outputs), np.atleast_2d(inputs)
        ok = ys[:, 0] >= 0
        q = np.where(ok, self.initial_state[np.where(ok, ys[:, 0], 0)], -1)
        done = ~ok  # a start outside the state set is no start of the system
        for k in range(us.shape[1]):
            q = np.where(done, q, self.advance(q, us[:, k], ys[:, k + 1]))
            done |= (ys[:, k + 1] < 0) & (q >= 0)
        return q >= 0

    # -- what it is worth

    def failure_bound(self, steps: int | None = None, growth: float | None = None) -> float:
        """Upper bound on the probability of the first states from which some input sequence of
        ``steps`` moves (default :math:`H`) leaves the abstraction, with confidence
        :math:`1 - \\beta` over the data; at most 1.

        - ``steps`` :math:`\\le H`: :math:`\\epsilon |U|^m` (module docstring, item 2).
        - after :meth:`with_settled_output`: the value at the settling step for every later step.
        - else ``growth`` :math:`\\lambda` is needed: :func:`longer_run_factor` times the value
          at :math:`H`.
        """
        m = self.horizon if steps is None else int(steps)
        if m < 0:
            raise ValueError("steps must be at least 0")
        if self.settled is not None:
            m = min(m, self.settled[1])
        nu = 1.0
        if m > self.horizon:
            if growth is None:
                raise ValueError(
                    f"the runs have {self.horizon} moves, so nothing follows for {m} moves "
                    "without more knowledge: give growth (longer_run_factor) or use "
                    "with_settled_output"
                )
            nu = longer_run_factor(m - self.horizon, self.horizon, self.memory, growth)
            m = self.horizon
        if self.violation == 0.0:
            return 0.0
        log = math.log(self.violation) + m * math.log(self.n_inputs)
        return 1.0 if log >= 0.0 else min(1.0, math.exp(log) * nu)

    def with_settled_output(self, output: int, steps: int) -> ExplorationAbstraction:
        """The abstraction for runs of **any** length, when it is known that every run has the
        output ``output`` from time ``steps`` :math:`k \\le H` on (:func:`settling_steps`).

        Adds, for every word that ends with this output, the word shifted by one move that ends
        with any input and this output again, until nothing new appears. From a first state
        outside :math:`V_k`, all words up to time :math:`k` were seen, the one at time :math:`k`
        ends with this output, and every later one is such a shift, so the run stays inside for
        ever: the bound at :math:`k` holds for every number of moves (R-0105, new, unproven).
        Without the added words this is false: Prop. 27 of the source claims it for
        :math:`\\hat S_\\ell` itself (counterexample in R-0105). The abstraction becomes coarser.
        """
        y, k = int(output), int(steps)
        if not 0 <= y < self.n_outputs:
            raise ValueError("output must be one of the outputs")
        if not 0 <= k <= self.horizon:
            raise ValueError("the settling step must not exceed the length of the sampled runs")
        n_p = self.n_inputs
        words = np.asarray(self.words, np.int64)
        new = np.unique(words[words[:, -1] == y], axis=0)
        for _ in range(self.memory + 2):  # then every output of the shifted words is y
            u = np.repeat(np.arange(n_p), len(new))
            shifted = np.tile(new[:, 2:], (n_p, 1))
            new = np.unique(np.column_stack([shifted, u, np.full(len(u), y)]), axis=0)
            words = np.vstack([words, new])
        return replace(self, words=np.unique(words, axis=0), settled=(y, k))

    def coverage(self, steps: int | None = None, growth: float | None = None) -> MostStates:
        """The :class:`ddma.core.MostStates` record for ``steps`` moves (default :math:`H`): one
        law for the first state over **all** first states, not one per abstract state. Raises
        ``ValueError`` when :meth:`failure_bound` gives nothing (1)."""
        m = self.horizon if steps is None else int(steps)
        z = self.failure_bound(m, growth)
        if z >= 1.0:
            raise ValueError(
                f"the bound for {m} move(s) is 1: too few runs for {self.n_inputs} inputs and "
                f"{m} moves (epsilon = {self.violation:.3g})"
            )
        return MostStates(z, self.law, m, start="all")

    def _reading(self, m):
        """``(new, sources)``: whether the bound for ``m`` moves goes beyond the source."""
        if m == self.horizon and self.settled is None:
            return False, (EXPLORATION_SOURCE, Citation(COMPRESSION, "Theorem 4"))
        return True, (
            Citation(EXPLORATION, "Def. 14, Prop. 19 (proof)"),
            Citation(COMPRESSION, "Theorem 4"),
        )

    def _assumptions(self, m, growth):
        out = [
            Assumption(
                "independent_random_runs",
                "the N runs are independent: first state from the law of the coverage, input "
                "sequence uniform on U^H; outputs observed exactly; f deterministic, measurable",
                parameters={"N": int(self.n_runs), "H": int(self.horizon)},
                source=Citation(EXPLORATION, "Sec. 4.1, Prop. 19"),
            )
        ]
        if self.settled is not None:
            out.append(
                Assumption(
                    "settled_output",
                    "every run has the listed output from the listed step on",
                    parameters={"output": self.settled[0], "steps": self.settled[1]},
                    certified=False,
                    source=Citation(EXPLORATION, "Assumption 25, Prop. 27"),
                )
            )
        elif m > self.horizon:
            out.append(
                Assumption(
                    "preimage_growth",
                    "for every input the set of states that move into S has at most growth / |U| "
                    "times the probability of S",
                    parameters={"growth": float(growth)},
                    certified=False,
                    source=Citation(EXPLORATION, "Assumption 23, Lemma 22"),
                )
            )
        return tuple(out)

    def as_abstraction(self, system=None, *, steps: int | None = None, growth=None):
        """The record view: an :class:`ddma.core.Abstraction` with the relation
        ``sampled_run_alternating_simulation`` (Def. 12 of the source) for ``steps`` moves
        (default :math:`H`) and its guarantee. ``system``: the concrete deterministic system
        with the finite output set :math:`\\{0, \\dots, |Y| - 1\\}` as outputs; default an
        :class:`ddma.core.UnknownSystem`. The relation relates a state to the pasts that lead to
        it, which cannot be computed from the state, so it has no witness: a controller keeps
        the past instead (:class:`ExplorationReachController`)."""
        from ..core import Method, UnknownSystem
        from ..core.abstractions import Abstraction
        from ..core.systems import FiniteTransitionSystem, PointOutput

        m = self.horizon if steps is None else int(steps)
        labels = FiniteSet(np.arange(self.n_outputs, dtype=float).reshape(-1, 1))
        time = DiscreteTime() if self.time is None else self.time
        if system is None:
            system = UnknownSystem(
                self.extra.get("state_space", labels), FiniteSet(self.inputs),
                output_space=labels, output_map=self.extra.get("output"), time=time, name="T_sys",
            )  # fmt: skip
        init = np.zeros(self.n_states, bool)
        init[self.initial_state[self.initial_state >= 0]] = True
        abstract = FiniteTransitionSystem(
            self._finite,
            output_space=labels,
            initial=init,
            output_map=PointOutput(self.outputs.astype(float).reshape(-1, 1)),
            time=time,
            name="S_l",
        )
        relation = Relation(
            "sampled_run_alternating_simulation", "abstract", Equal(),
            interface=InputPoints(self.inputs), coverage=self.coverage(m, growth),
        )  # fmt: skip
        new, sources = self._reading(m)
        g = Guarantee(
            RelationHolds(relation),
            self._assumptions(m, growth),
            confidence=1.0 - self.beta,
            sources=sources,
            status="new_unproven" if new else None,
            results=("R-0105",),
            note="probability over the first state, one law for all of them; the confidence over "
            "the runs is separate",
        )
        params = {
            "memory": int(self.memory), "horizon": int(self.horizon), "n_runs": int(self.n_runs),
            "beta": float(self.beta), "complexity": int(self.complexity),
            "epsilon": float(self.violation), "words": int(self.n_seen),
        }  # fmt: skip
        if self.sampling is not None:
            params["sampling"] = self.sampling.to_dict()
        method = Method("ddma.random_exploration", tuple(g.sources), params)
        return Abstraction(system, abstract, relation, (g,), method)


def build_exploration_abstraction(
    outputs,
    inputs,
    memory: int,
    beta: float,
    input_points,
    *,
    n_outputs: int | None = None,
    measure=None,
    n_runs: int | None = None,
    law: Any = None,
    time=None,
    source: str = "",
    state_space=None,
    output=None,
) -> ExplorationAbstraction:
    """The abstraction with memory :math:`\\ell` = ``memory`` from explored runs
    ([coppola2026datadriven], Def. 14), with its :math:`\\epsilon` for confidence
    ``1 - beta``.

    ``outputs`` (N, H + 1), ``inputs`` (N, H): as :func:`explore_runs` gives them, with
    :math:`H > \\ell`. The first states must be independent draws of one law and the input
    sequences uniform: this is not checked. ``input_points`` (p, m): the input set.
    ``n_outputs``: :math:`|Y|` (default: the largest output seen plus one). ``measure``: the
    probability of each output at time 0, when known; it turns the bound into one for the
    starts a controller wins. ``n_runs``: the number of runs drawn, when runs that repeat others
    were left out of the tables (default: the number of rows). ``law``: how the first state was
    drawn, for the records.
    ``time``, ``state_space``, ``output``: for the records only.

    The complexity is the size of a greedy set of runs that shows every word, an upper bound on
    the smallest one (Remark 15 of the source). Symbols after a run has left the state set are
    known without data, so only the word with the exit itself counts.
    """
    ys, us = np.atleast_2d(np.asarray(outputs)), np.atleast_2d(np.asarray(inputs))
    mem = int(memory)
    pts = np.atleast_2d(np.asarray(input_points, float))
    rows, H = us.shape
    N = rows if n_runs is None else int(n_runs)
    if N < rows:
        raise ValueError("n_runs must be at least the number of rows")
    if ys.shape != (rows, H + 1):
        raise ValueError("outputs must have one column more than inputs, and as many rows")
    if not 0 <= mem < H:
        raise ValueError("needs 0 <= memory < number of moves of the runs")
    if us.min() < 0 or us.max() >= len(pts):
        raise ValueError("inputs must be row numbers of input_points")
    if ys[:, 0].min() < 0:
        raise ValueError("every run must start in the state set")
    n_y = int(ys.max()) + 1 if n_outputs is None else int(n_outputs)
    if ys.max() >= n_y:
        raise ValueError("an output is not smaller than n_outputs")
    gone = ys < 0
    if np.any(gone[:, :-1] & ~gone[:, 1:]):
        raise ValueError("a run that has left the state set must stay outside (output -1)")
    sym = np.where(gone, n_y, ys)  # one more symbol for the exit
    codes, first = _word_codes(sym, us, mem, n_y + 1, len(pts))
    late = np.zeros_like(gone)
    late[:, 1:] = gone[:, :-1]
    codes = np.where(late, -1, codes)
    used, inv = np.unique(codes, return_inverse=True)
    inv = np.asarray(inv).reshape(codes.shape)
    if used[0] == -1:
        used, inv = used[1:], inv - 1
    Y, U = _padded(np.where(gone, EXIT, ys), us, mem)
    run, k = np.unravel_index(first[used], codes.shape)
    words = np.empty((len(used), 2 * mem + 3), np.int64)
    for j in range(mem + 2):
        words[:, 2 * j] = Y[run, k + j]
        if j <= mem:
            words[:, 2 * j + 1] = U[run, k + j]
    s = _greedy_cover(inv, len(used))
    if measure is not None:
        measure = np.asarray(measure, float).reshape(-1)
        if measure.size != n_y or measure.min() < 0 or measure.sum() > 1 + 1e-9:
            raise ValueError("measure must give one probability per output")
    return ExplorationAbstraction(
        words, n_y, pts, mem, H, N, float(beta), s, unseen_run_bound(s, N, beta), measure,
        "the law the first states were drawn from" if law is None else law,
        None, len(used), time,
        Sampling(
            "trajectory",
            period=getattr(time, "period", None),
            source=source or "ddma.methods.random_exploration.build_exploration_abstraction",
            note="independent runs; first state from one law, input sequence uniform",
        ),
        {"state_space": state_space, "output": output} if state_space is not None else {},
    )  # fmt: skip


# ---------------------------------------------------------------------------------- controller


class ExplorationReachController:
    """Reach-avoid controller found on an :class:`ExplorationAbstraction`: it remembers the
    last outputs and inputs (as the number of the abstract state) and applies an input that
    brings every seen successor closer to the target.

    ``target``, ``avoid``: outputs (numbers) to reach and to avoid; leaving the state set is
    always avoided. ``output(x)``: the output of each row of ``x``, -1 outside the state set.
    Only starts that need at most ``max_steps`` moves are kept: the default is the most moves,
    up to the sampled :math:`H`, for which :meth:`ExplorationAbstraction.failure_bound` lies
    below the probability of the starts it wins (all of :math:`H` when ``measure`` is
    unknown). More moves than :math:`H` need ``growth`` or a settled output. The bound is a
    probability over the first state: no given state is certified, so :attr:`proves_steps` is
    False. When a run shows an unseen word, :meth:`update` raises
    :class:`ddma.core.RelationError`.
    """

    #: marks the :class:`ddma.catalogue.MemoryController` capability
    memory_controller = True
    #: no given state is certified, so a comparison must not count the domain as proven
    certifies_points = False
    proves_steps = False

    def __init__(self, abstraction, target, avoid=(), *, output, max_steps=None, growth=None):
        A = self.abstraction = abstraction
        self.output, self.growth = output, growth
        tar, bad = (np.atleast_1d(np.asarray(a, np.int64)) for a in (target, avoid))
        self.target, self.avoid = tar, bad
        self.ctrl = reach_avoid(
            A, np.isin(A.outputs, tar), np.isin(A.outputs, bad) | A.exits, model_only=True
        )  # the class says what holds for the real system: most runs, not every one
        first = A.initial_state
        value = np.full(A.n_outputs, np.inf)
        seen = first >= 0
        value[seen] = np.where(
            self.ctrl.domain[first[seen]], np.asarray(self.ctrl.value, float)[first[seen]], np.inf
        )
        self._all_values = value
        if max_steps is None:
            max_steps = next(
                (m for m in range(A.horizon, 0, -1) if self._useful(m)), 0
            )  # fmt: skip
        self.max_steps = int(max_steps)
        #: moves needed from each first output (``inf``: not won within ``max_steps``)
        self.first_value = np.where(value <= self.max_steps, value, np.inf)
        won = self.first_value[np.isfinite(self.first_value)]
        #: moves after which every start that is won has reached the target on the abstraction
        self.steps = int(won.max()) if won.size else 0

    def _useful(self, m):
        z = self.abstraction.failure_bound(m, self.growth)
        mu = self.abstraction.measure
        return z < (1.0 if mu is None else float(mu[self._all_values <= m].sum()))

    @property
    def won(self) -> np.ndarray:
        """Per output, whether a run that starts with it is won."""
        return np.isfinite(self.first_value)

    @property
    def failure(self) -> float:
        """Bound on the probability that the first state is won **and** the run fails (0 when
        only starts in the target are won)."""
        return 0.0 if self.steps == 0 else self.abstraction.failure_bound(self.steps, self.growth)

    @property
    def won_probability(self) -> float | None:
        """Probability of the starts that are won (None without ``measure``)."""
        mu = self.abstraction.measure
        return None if mu is None else float(mu[self.won].sum())

    @property
    def success(self) -> float | None:
        """Lower bound on the probability of success of a first state drawn among the starts
        that are won: ``1 - failure / won_probability`` (Bayes; None when unknown, 0 when no
        start is won)."""
        p = self.won_probability
        return None if p is None else (max(0.0, 1.0 - self.failure / p) if p > 0 else 0.0)

    # -- closed loop (ddma.catalogue.MemoryController)

    def _outputs(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        return np.asarray(self.output(x), np.int64).reshape(-1)

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is a start that is won on the abstraction."""
        y = self._outputs(x)
        return (y >= 0) & self.won[np.maximum(y, 0)]

    def start(self, x):
        """First memory at the state ``x``: the number of the abstract state (None: not won)."""
        y = int(self._outputs(x)[0])
        return int(self.abstraction.initial_state[y]) if y >= 0 and self.won[y] else None

    def choose(self, x, memory):
        """``(u, p)``: the first allowed input and its number, ``(None, None)`` at the target."""
        if memory is None:
            return None, None
        ps = np.flatnonzero(self.ctrl.allowed[memory])
        if ps.size == 0 or self.ctrl.value[memory] == 0:
            return None, None
        return self.abstraction.inputs[ps[0]], int(ps[0])

    def update(self, memory, p, x, x_next):
        """Next memory once the output of ``x_next`` is measured."""
        q = int(self.abstraction.advance(memory, p, self._outputs(x_next))[0])
        if q < 0:
            raise RelationError("the run shows a word that no explored run has shown")
        return q

    def steps_bound(self, x):
        """``inf`` for every state: nothing is proved about a given state."""
        return np.full(len(np.atleast_2d(np.asarray(x, float))), np.inf)

    @property
    def guarantee(self) -> Guarantee:
        """Reach-avoid within :attr:`steps` moves with probability at least :attr:`success`
        for a first state drawn from its law among the starts that are won."""
        A, p = self.abstraction, self.won_probability
        if p is None:
            raise ValueError("needs the probability of the outputs at time 0 (measure)")
        if self.steps == 0:
            raise ValueError("no start outside the target is won with what the runs prove")
        m = self.steps
        record = A.as_abstraction(steps=m, growth=self.growth)
        g = most_states_guarantee(record, "reach_avoid", m, won=min(1.0, p))
        return replace(
            g,
            sources=g.sources + (REACH_SOURCE,),
            note=g.note + "; every output of the target lies in the target set, and every output "
            "that meets the avoid set is avoided [elementary]",
            time_scope=sampled_scope(A.time),
        )
