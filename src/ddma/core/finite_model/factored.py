"""Finite random models of networks, kept as one small table per part.

A network of :math:`N` parts has the states :math:`q = (q_1, \\dots, q_N)`, one number
:math:`q_i \\in \\{0, \\dots, n_i - 1\\}` per part, and the inputs :math:`p = (p_1, \\dots, p_N)`.
Given :math:`q` and :math:`p` the parts move independently of each other, and the next state of
part :math:`i` depends only on its own input and on the states of a few parts :math:`D_i`, its
*parents* (usually itself and those it listens to):

.. math:: \\gamma(q' \\mid q, p) = \\prod_{i=1}^N T_i(q'_i \\mid q_{D_i}, p_i).

This is a Markov decision process in factored form (`boutilier2000stochastic`; as a finite model of
a random system `soudjani2015dynamic`, Sec. 3). Its full table has
:math:`(\\prod n_i)^2 \\prod m_i` numbers. The small tables have
:math:`\\sum_i m_i n_i \\prod_{j \\in D_i} n_j`. For a ring of four parts with 40 cells and 3 inputs
each, where a part listens to one neighbour, these are :math:`5 \\cdot 10^{14}` against 768,000.

**One step of the solvers** needs :math:`\\sum_{q'} \\gamma(q' \\mid q, p) V(q')` for every
:math:`q` and :math:`p`. The sum is taken over one part at a time, and what several :math:`q`
have in common is computed once (the sum-product computation of `soudjani2015dynamic`, Sec. 4,
which also picks the order greedily; elimination of variables). The states of the parents are
fixed part by part, depth first, so the intermediate results stay small. ``R-0227`` has the
recursion and its cost.

**Limits.** :math:`V` still has one number per state, so the number of *states* grows as before:
this is for about four or five parts, not for large networks. All joint inputs are tried.
The class structure is a software design (new; no published source).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from math import prod

import numpy as np

from .finite import _gather_csr, _use_cpp
from .finite_stochastic import (
    FREE_MASS_TOLERANCE,
    SUM_TOLERANCE,
    BestInput,
    MarkovTransitions,
    StochasticTransitions,
)

__all__ = ["FactoredTransitions"]

#: numbers in one intermediate result; about what fits in the cache of a core
_BLOCK = 400_000
#: multiplications below which one thread does everything
_SMALL = 20_000_000
#: numbers of a table that :meth:`FactoredTransitions.to_markov` writes out without being asked
MAX_ENTRIES = 50_000_000


class FactoredTransitions(StochasticTransitions):
    """The finite random model of a network of parts (module docstring).

    - ``tables``: per part ``i`` an array :math:`T_i` with one axis for each part in ``parents[i]``
      (in that order), one for the inputs of part ``i`` and one for its next state;
    - ``parents``: per part the numbers of the parts whose states its next state depends on, each
      at most once. The tuple may be empty, and it need not contain ``i`` itself;
    - ``outside``: True (default): the model has one more state, the last one, without inputs. The
      rows of the tables may then sum to less than 1; the next state is that extra state unless
      every part has moved to one of its own states. False: every row must sum to 1;
    - ``rounding``: True (default): a row that misses 1 by at most 2e-15 never leads to the extra
      state, as such a rest cannot be told from rounding. Without a time limit it would decide
      between 0 and 1. False: the rest counts as computed, for noise that can always lead outside.

    States and inputs are numbered in C order (``numpy.ravel_multi_index`` with :attr:`shape` and
    :attr:`input_shape`). A row whose sum exceeds 1 by at most 1e-9 is divided by it, and so is,
    without ``outside``, one that misses 1 by at most 1e-9.

    The solvers of :class:`~ddma.core.StochasticModel` with a time limit never write the full table.
    What needs single transitions (:meth:`support`, :meth:`extreme`, :meth:`confined`,
    :meth:`embedded`, so goals without a time limit and products with automata) uses
    :meth:`to_markov`, which refuses large models."""

    one_law = True

    def __init__(
        self, tables: Sequence, parents: Sequence, outside: bool = True, *, rounding: bool = True
    ):
        tables = [np.array(T, float) for T in tables]
        parents = [tuple(int(j) for j in D) for D in parents]
        if not tables or len(tables) != len(parents):
            raise ValueError("give one table and one tuple of parents per part")
        for i, (T, D) in enumerate(zip(tables, parents)):
            if len(set(D)) != len(D) or any(not 0 <= j < len(tables) for j in D):
                raise ValueError(f"part {i}: parents must be different part numbers")
            if T.ndim != len(D) + 2 or 0 in T.shape:
                raise ValueError(f"part {i}: the table needs {len(D) + 2} axes, none empty")
        #: the number of states of every part
        self.shape = tuple(T.shape[-1] for T in tables)
        #: the number of inputs of every part
        self.input_shape = tuple(T.shape[-2] for T in tables)
        leaks = []
        for i, (T, D) in enumerate(zip(tables, parents)):
            if T.shape[:-2] != tuple(self.shape[j] for j in D):
                raise ValueError(f"part {i}: the first axes must have the sizes of its parents")
            if not np.all((T >= 0) & (T <= 1)):  # written so that a NaN fails
                raise ValueError(f"part {i}: probabilities must lie between 0 and 1")
            s = T.sum(axis=-1, keepdims=True)
            if np.any(s > 1 + SUM_TOLERANCE) or (not outside and np.any(s < 1 - SUM_TOLERANCE)):
                raise ValueError(
                    f"part {i}: a row sums to {s.max() if outside else s.min():.12g}, "
                    f"{'more than' if outside else 'not'} 1"
                )
            T /= np.maximum(s, 1.0) if outside else s
            leak = np.maximum(1.0 - s[..., 0], 0.0) if outside else np.zeros(s.shape[:-1])
            leaks.append(np.where(leak <= FREE_MASS_TOLERANCE, 0.0, leak) if rounding else leak)
            T.setflags(write=False)
        self.tables, self.parents = tuple(tables), tuple(parents)
        self._leaks, self._rounding = leaks, bool(rounding)
        #: the number of the extra state, or None
        self.outside = prod(self.shape) if outside else None
        self._n = prod(self.shape)
        self._m = prod(self.input_shape)
        self._order = self._elimination_order()
        self._full = None

    @property
    def n_states(self) -> int:
        """:math:`|Q|`: the product of the numbers of states of the parts, and one more with
        ``outside``."""
        return self._n + (self.outside is not None)

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`: the product of the numbers of inputs of the parts."""
        return self._m

    @property
    def n_parts(self) -> int:
        """:math:`N`."""
        return len(self.tables)

    @property
    def can_act(self) -> np.ndarray:
        """(|Q|,) bool: all states but the extra one."""
        return np.arange(self.n_states) < self._n

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool, a read-only view that takes no memory."""
        return np.broadcast_to(self.can_act[:, None], (self.n_states, self._m))

    def n_numbers(self) -> int:
        """How many probabilities the model stores."""
        return sum(T.size for T in self.tables)

    # -------------------------------------------------------------- one backup
    def _elimination_order(self) -> list:
        """The order in which the parts are summed over: next the one whose step multiplies the
        work least (parents not fixed yet, times its inputs), of equal ones the one with most
        states, then the last one."""
        left, fixed, order = set(range(self.n_parts)), set(), []
        while left:
            i = min(
                left,
                key=lambda i: (
                    prod(self.shape[j] for j in self.parents[i] if j not in fixed)
                    * self.input_shape[i],
                    -self.shape[i],
                    -i,
                ),
            )
            order.append(i)
            left.remove(i)
            fixed.update(self.parents[i])
        return order

    def _work(self) -> float:
        """The multiplications of one backup of all states."""
        fixed, known, inputs, left, total = set(), 1.0, 1.0, float(self._n), 0.0
        for i in self._order:
            known *= prod(self.shape[j] for j in self.parents[i] if j not in fixed)
            fixed.update(self.parents[i])
            inputs *= self.input_shape[i]
            total += known * inputs * left
            left /= self.shape[i]
        return total

    def _backup(self, V, states, use) -> None:
        """Calls ``use(states, means)`` for blocks of the ``states`` (a mask over the states of the
        parts) with the means of ``V`` under every joint input, shape (block, |P|). The blocks do
        not depend on the number of threads; ``use`` may be called from several of them."""
        last = V[self._n] if self.outside is not None else 0.0
        W = V[: self._n].reshape(self.shape)
        order, N = self._order, self.n_parts
        # only next states with a value other than 0 count
        used = W != 0
        cut = []
        for i in range(N):
            at = np.flatnonzero(used.any(axis=tuple(j for j in range(N) if j != i)))
            cut.append(slice(at[0], at[-1] + 1) if at.size else slice(0, 1))
        W = W[tuple(cut)]
        size = W.shape
        stride = [prod(self.shape[i + 1 :]) for i in range(N)]
        # per step: the parents fixed there, their values, and the states still needed
        steps, fixed, every = [], set(), bool(states.all())
        need = states.reshape(self.shape)
        for i in order:
            new = [j for j in self.parents[i] if j not in fixed]
            fixed.update(new)
            grid = np.unravel_index(np.arange(prod(self.shape[j] for j in new)), [
                self.shape[j] for j in new]) if new else ()  # fmt: skip
            shift = sum((stride[j] * v for j, v in zip(new, grid)), np.zeros(1, np.int64))
            some = None
            if not every:
                free = tuple(j for j in range(N) if j not in fixed)
                some = np.broadcast_to(need.any(axis=free, keepdims=True), self.shape).ravel()
            T = self.tables[i][..., cut[i]]
            steps.append((i, shift, some, T.reshape(-1, *T.shape[-2:])))
        # states of parts that nobody listens to do not matter: copy the result to all of them
        free = [j for j in range(N) if j not in fixed]
        copies = np.zeros(1, np.int64)
        for j in free:
            copies = (copies[:, None] + stride[j] * np.arange(self.shape[j])).ravel()
        joint = order == list(range(N))[::-1]
        inputs = [self.input_shape[i] for i in reversed(order)]
        back = [1 + list(reversed(order)).index(i) for i in range(N)]

        def rows(i, q):
            """The rows of table ``i`` for the partly known states ``q``."""
            at = np.zeros(q.shape, np.int64)
            for j in self.parents[i]:
                at = at * self.shape[j] + q // stride[j] % self.shape[j]
            return at

        def leaving(q):
            """The probability of the extra state, (len(q), |P|)."""
            out = np.zeros((len(q), 1))
            for i, leak in enumerate(self._leaks):
                with np.errstate(divide="ignore"):  # a row of zeros leaves for certain
                    part = np.log1p(-leak.reshape(-1, leak.shape[-1])[rows(i, q)])
                out = (out[:, :, None] + part[:, None, :]).reshape(len(q), -1)
            return -np.expm1(out)

        def go(k, X, q):
            """``X`` (b, next states of part ``order[k]``, those of later parts * inputs so far),
            for the partly known states ``q`` (b,)."""
            i, shift, some, T = steps[k]
            m = self.input_shape[i]
            if some is not None and shift.size > 1:
                shift = shift[some[q[:, None] + shift].any(axis=0)]
            per = m * X.shape[2]
            c_step = max(1, min(shift.size, _BLOCK // per))
            b_step = max(1, _BLOCK // (per * shift.size))
            jobs = [
                (slice(b, b + b_step), shift[c : c + c_step])
                for b in range(0, len(X), b_step)
                for c in range(0, shift.size, c_step)
            ]
            return [(k, X[b], q[b], c) for b, c in jobs]

        def step(job):
            """Sum over the next states of one part for one block, then go on."""
            k, X, q, shift = job
            i, _, some, T = steps[k]
            m, b, c = self.input_shape[i], len(X), shift.size
            q = q[:, None] + shift
            Y = np.matmul(T[rows(i, q)].reshape(b, c * m, -1), X)
            q, Y = q.ravel(), Y.reshape(b * c, m, -1)
            if some is not None and not (keep := some[q]).all():
                q, Y = q[keep], Y[keep]
                if not q.size:
                    return
            if k + 1 < N:
                after = size[order[k + 1]]
                before = prod(self.input_shape[j] for j in order[:k])
                Y = Y.reshape(len(q), m, after, -1, before).transpose(0, 2, 3, 1, 4)
                for new in go(k + 1, Y.reshape(len(q), after, -1), q):
                    step(new)
                return
            if not joint:
                Y = Y.reshape(len(q), *inputs).transpose(0, *back)
            Y = Y.reshape(len(q), -1)
            if last != 0:
                Y = Y + last * leaving(q)
            for shift in copies:
                at, Z = q + shift, Y
                if free and not every and not (keep := states[at]).all():
                    at, Z = at[keep], Y[keep]
                use(at, Z)

        if not states.any():
            return
        X = W.transpose(order).reshape(1, size[order[0]], -1)
        first = go(0, X, np.zeros(1, np.int64))
        workers = 1
        if self._work() > _SMALL and len(first) > 1:
            from ...threads import blas_threads, get_num_threads  # imports the methods

            workers = min(get_num_threads(), len(first))
        if workers == 1:
            for job in first:
                step(job)
            return
        with blas_threads(1), ThreadPoolExecutor(workers) as pool:
            list(pool.map(step, first))

    def _asked(self, states) -> tuple:
        """The states as an array and as a mask over those of the parts."""
        states = np.asarray(states, np.int64).ravel()
        if states.size and (states.min() < 0 or states.max() >= self._n):
            raise ValueError("a state is out of range or has no input")
        mask = np.zeros(self._n, bool)
        mask[states] = True
        return states, mask

    # -------------------------------------------------------------- the solvers' questions
    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """The joint input with the largest mean, the first one on ties. Exact."""
        V, _ = self._values(V), _use_cpp(backend)
        states, mask = self._asked(states)
        choice, value = np.zeros(self._n, np.int64), np.zeros(self._n)

        def use(q, Y):
            p = Y.argmax(axis=1)
            choice[q], value[q] = p, Y[np.arange(q.size), p]

        self._backup(V, mask, use)
        best = value[states]
        return BestInput(choice[states], best, best)

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """The largest mean over the joint inputs, the same number as :meth:`best_input`."""
        return self.best_input(V, states, near, backend).mean

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """The mean of ``V``, the same for both sides. ``backend`` changes nothing: there is one
        version. Without ``pairs`` the answer has :math:`|Q| |P|` numbers; the solvers ask
        :meth:`best_input` instead."""
        V, _ = self._values(V), _use_cpp(backend)
        if pairs is None:
            table = np.empty((self._n, self._m))
            self._backup(V, np.ones(self._n, bool), table.__setitem__)
            return table.ravel()
        pairs = np.asarray(pairs, np.int64).ravel()
        if pairs.size and (pairs.min() < 0 or pairs.max() >= self.n_states * self._m):
            raise ValueError("a pair number is out of range")
        if pairs.size and pairs.max() >= self._n * self._m:
            raise ValueError("a pair is not enabled")
        states, p = np.divmod(pairs, self._m)
        states, mask = self._asked(states)
        # the pairs of each state, one after the other
        by = np.argsort(states, kind="stable")
        ptr = np.append(0, np.cumsum(np.bincount(states, minlength=self._n)))
        out = np.empty(pairs.size)

        def use(q, Y):
            at = by[_gather_csr(ptr, np.arange(pairs.size), q)]
            out[at] = Y[np.repeat(np.arange(q.size), ptr[q + 1] - ptr[q]), p[at]]

        self._backup(V, mask, use)
        return out

    def _policy(self, policy, N: int, rows) -> np.ndarray:
        # every state asked has all inputs, so the check of the base class has nothing to add
        return super(StochasticTransitions, self)._policy(policy, N, rows)

    # -------------------------------------------------------------- single transitions
    def _factors(self, pair: int) -> tuple:
        """The laws of the parts for one enabled pair, and the probability of the extra state."""
        if not 0 <= pair < self._n * self._m:
            raise ValueError("the pair number is out of range or not enabled")
        q, p = divmod(int(pair), self._m)
        q, p = np.unravel_index(q, self.shape), np.unravel_index(p, self.input_shape)
        at = [(*(q[j] for j in D), p[i]) for i, D in enumerate(self.parents)]
        stay = prod(1.0 - float(leak[k]) for leak, k in zip(self._leaks, at))
        return [T[k] for T, k in zip(self.tables, at)], 1.0 - stay

    def row(self, pair: int) -> np.ndarray:
        """The distribution (|Q|,) of the pair number ``pair`` (all 0 for a disabled pair)."""
        if self._n * self._m <= pair < self.n_states * self._m:
            return np.zeros(self.n_states)
        out = np.ones(1)
        laws, leaving = self._factors(pair)
        for law in laws:
            out = (out[:, None] * law).ravel()
        return out if self.outside is None else np.append(out, leaving)

    def probability(self, pair: int, state: int) -> float:
        """The probability of one next state, without the rest of the distribution. For the extra
        state it is 1 minus the product of what the parts keep on their own states."""
        if not 0 <= state < self.n_states:
            raise ValueError("the state is out of range")
        laws, leaving = self._factors(pair)
        if state == self.outside:
            return leaving
        return prod(float(v[t]) for v, t in zip(laws, np.unravel_index(state, self.shape)))

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        return bool(np.all(np.abs(gamma - self.row(pair)) <= tol))

    def to_markov(self, drop: float = 0.0, max_entries: int = MAX_ENTRIES) -> MarkovTransitions:
        """The same model with its full table. ``drop``: probabilities of joint next states up to
        this are moved to the extra state. ValueError when :math:`|Q|^2 |P|` exceeds
        ``max_entries``."""
        if drop and self.outside is None:
            raise ValueError("drop needs the extra state")
        n, m = self._n, self._m
        if n * n * m > max_entries:
            raise ValueError(
                f"the full table of {n} states and {m} inputs could hold {n * n * m:.3g} numbers, "
                f"more than max_entries = {max_entries}. Goals with a time limit work without it"
            )
        cells = np.unravel_index(np.arange(n), self.shape)
        rows = [T[tuple(cells[j] for j in D)] for T, D in zip(self.tables, self.parents)]
        rows = [np.broadcast_to(r, (n, *r.shape[-2:])) for r in rows]
        joint = np.unravel_index(np.arange(m), self.input_shape)
        # where the rest of a row is more than rounding
        leaves = np.full((n, m), not self._rounding)
        for i, (leak, D) in enumerate(zip(self._leaks, self.parents)):
            leaves |= (
                leak[tuple(cells[j] for j in D)].reshape(-1, self.input_shape[i])[:, joint[i]] > 0
            )
        count, idx, prob = [], [], []
        for q in range(n):
            row = np.ones((m, 1))
            for r, p in zip(rows, joint):
                row = (row[:, :, None] * r[q, p][:, None, :]).reshape(m, -1)
            if self.outside is not None:
                some = leaves[q] | ((row > 0) & (row <= drop)).any(axis=1)
                row = np.where(row <= drop, 0.0, row)
                rest = np.where(some, np.maximum(1.0 - row.sum(axis=1), 0.0), 0.0)
                row = np.column_stack([row, rest])
            k, col = np.nonzero(row)
            count.append(np.bincount(k, minlength=m))
            idx.append(col)
            prob.append(row[k, col])
        if self.outside is not None:
            count.append(np.zeros(m, np.int64))
        ptr = np.append(0, np.cumsum(np.concatenate(count)))
        return MarkovTransitions(m, ptr, np.concatenate(idx), np.concatenate(prob))

    def _written(self) -> MarkovTransitions:
        if self._full is None:
            self._full = self.to_markov()
        return self._full

    def support(self):
        """The successors with a positive probability (:meth:`to_markov`)."""
        return self._written().support()

    def extreme(self, V, highest: bool = False, pairs=None):
        """The distribution itself (:meth:`to_markov`)."""
        return self._written().extreme(V, highest, pairs)

    def confined(self, label, pairs=None):
        """As :meth:`ddma.core.MarkovTransitions.confined` (:meth:`to_markov`)."""
        return self._written().confined(label, pairs)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> MarkovTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`; the result is written out
        (:meth:`to_markov`)."""
        return self._written().embedded(n_inputs, at, pairs, stride, shift)

    def to_intervals(self) -> tuple:
        """The same model with equal bounds, never looser (:meth:`to_markov`)."""
        return self._written().to_intervals()
