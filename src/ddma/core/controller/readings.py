"""Finite random models that the controller sees only through noisy readings, and plans for them.

The controllers of :mod:`ddma.core.finite_model.finite_stochastic` see the state :math:`q`. Here the
controller gets a **reading** :math:`y \\in Y = \\{0, \\dots, |Y| - 1\\}` instead. It is drawn after
every step from a distribution that depends on the state just entered and, if wanted, on the input
just used. This is a partially observable Markov decision process, or a robust one when the
probabilities are only known to lie in sets.

- :class:`Readings` is the contract for the sensor: per input :math:`p` and next state
  :math:`q'` a non-empty set :math:`O(p, q')` of distributions on :math:`Y`. As for
  :class:`~ddma.core.StochasticTransitions`, solvers ask only one question, the lowest or the
  highest mean of a value of the reading. :class:`IntervalReadings` holds a lower and an upper
  bound per reading; equal bounds are an exactly known sensor.
- :class:`ReadingModel` puts transitions, of any form, and readings together.
- :class:`Plan` is a controller with a finite memory. Its memory is a **line** :math:`s` of a
  table: the line says which input :math:`\\pi(s)` to apply and which line :math:`\\eta(s, y)`
  comes next after the reading :math:`y` (a deterministic finite-state controller). It needs
  neither the state nor a probability of being somewhere.
- :class:`PlanTransitions` is the model under a plan: a finite stochastic model whose states are
  the pairs :math:`(q, s)` and whose set of next distributions has the lowest mean

  .. math:: \\min_{\\gamma \\in \\Gamma(q, \\pi(s))} \\sum_{q'} \\gamma(q')
     \\min_{o \\in O(\\pi(s), q')} \\sum_y o(y)\\, V(q', \\eta(s, y)).

  It is a :class:`~ddma.core.StochasticTransitions`, so the solvers for N steps, those without a
  time limit (R-0282) and those for temporal goals check a plan without any change. Theory register
  R-0234; the product is that of `galesloot2025pessimistic`, Def. 4, which has exact readings, here
  with sets for the readings too.

**The adversary** picks the distributions anew at every step and may know the state, the line of
the plan and the whole past. A sensor with one fixed but unknown quality is therefore covered,
but the number can be lower than for a fixed quality (`bovy2024imprecise` compare such choices).

**Independence.** Given the state just entered, the input and the whole past, the law of the reading
must lie in its set. For an exactly known sensor this means that its errors are independent. A
constant unknown offset has to be part of the state.

Finding plans is in :mod:`ddma.synthesis.noisy_readings`. The class structure is a software design
(new; no published source).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..finite_model.finite import ExplicitTransitions
from ..finite_model.finite_stochastic import (
    SUM_TOLERANCE,
    MarkovTransitions,
    ShiftedTransitions,
    StochasticTransitions,
    _rows_of,
    _take,
    _weight_table,
)
from ..goal.unlimited import product_above

__all__ = ["IntervalReadings", "Plan", "PlanTransitions", "ReadingModel", "Readings"]


class Readings:
    """What a sensor may show: for each input :math:`p` and each state :math:`q'` that was just
    entered, a non-empty set :math:`O(p, q')` of distributions of the reading.

    A subclass implements :attr:`n_states`, :attr:`n_readings`, :attr:`n_inputs`, :meth:`mean`
    and :meth:`bounds`, and for goals without a time limit :meth:`extreme`, :meth:`excess` and
    :meth:`confined`."""

    #: whether every set holds exactly one distribution
    one_law = False

    @property
    def n_states(self) -> int:  # pragma: no cover - abstract
        """:math:`|Q|`."""
        raise NotImplementedError

    @property
    def n_readings(self) -> int:  # pragma: no cover - abstract
        """:math:`|Y|`."""
        raise NotImplementedError

    @property
    def n_inputs(self) -> int | None:  # pragma: no cover - abstract
        """The number of inputs, or None when the reading does not depend on the input."""
        raise NotImplementedError

    def mean(self, V, p: int, highest: bool = False) -> np.ndarray:
        """For each state :math:`q'` the lowest (``highest``: the highest) mean
        :math:`\\sum_y o(y) V(q', y)` over :math:`O(p, q')`; ``V`` (|Q|, |Y|)."""
        raise NotImplementedError  # pragma: no cover - abstract

    def bounds(self, p: int) -> tuple[np.ndarray, np.ndarray]:
        """The smallest and the largest probability of each reading, (|Q|, |Y|) each."""
        raise NotImplementedError  # pragma: no cover - abstract

    def extreme(self, V, p: int, highest: bool = False) -> np.ndarray:
        """Distributions that attain :meth:`mean`, in the shape of ``V`` (lines, |Q|, |Y|): one
        table of values per line."""
        raise NotImplementedError(f"{type(self).__name__} has no extreme(): give a time limit")

    def excess(self, V, p: int) -> np.ndarray:
        """(lines, |Q|): at least the highest mean of ``V`` (lines, |Q|, |Y|), also against the
        rounding of the sum, and exactly 0 where every reading that can come has the value 0 (as
        :meth:`ddma.core.StochasticTransitions.excess`)."""
        raise NotImplementedError(f"{type(self).__name__} has no excess(): give a time limit")

    def confined(self, wanted, p: int) -> tuple[np.ndarray, np.ndarray]:
        """``(can, seen)`` for a mask ``wanted`` (lines, |Q|, |Y|): whether some distribution of
        :math:`O(p, q')` gives only wanted readings (lines, |Q|), and which readings such
        distributions give (lines, |Q|, |Y|)."""
        raise NotImplementedError(f"{type(self).__name__} has no confined(): give a time limit")


class IntervalReadings(Readings):
    """A lower and an upper bound on the probability of each reading.

    ``lower``, ``upper``: (states, readings), or (inputs, states, readings) when what is read
    depends on the input too (a "look" shows more than a "move"). ``upper=None``: the
    probabilities are exactly ``lower``. Every row must admit a distribution, up to a rounding
    error of 1e-9."""

    def __init__(self, lower, upper=None):
        lower = np.array(lower, float)
        upper = lower.copy() if upper is None else np.array(upper, float)
        if lower.ndim not in (2, 3) or lower.shape != upper.shape or not lower.size:
            raise ValueError(
                "lower and upper must have the same shape, (states, readings) or "
                "(inputs, states, readings)"
            )
        if not np.all((lower >= 0) & (lower <= upper) & (upper <= 1)):  # a NaN fails
            raise ValueError("the bounds must satisfy 0 <= lower <= upper <= 1")
        lo, hi = lower.sum(axis=-1), upper.sum(axis=-1)
        if np.any(lo > 1 + SUM_TOLERANCE) or np.any(hi < 1 - SUM_TOLERANCE):
            raise ValueError("the reading probabilities of a state admit no distribution")
        self.one_law = bool(np.array_equal(lower, upper))
        if self.one_law:
            lower = upper = lower / lo[..., None]
        self._lower, self._upper, self._tables = lower, upper, {}

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._lower.shape[-2]

    @property
    def n_readings(self) -> int:
        """:math:`|Y|`."""
        return self._lower.shape[-1]

    @property
    def n_inputs(self) -> int | None:
        """The number of inputs, or None when the reading does not depend on the input."""
        return self._lower.shape[0] if self._lower.ndim == 3 else None

    def bounds(self, p: int) -> tuple[np.ndarray, np.ndarray]:
        """The bounds as given, for the input ``p``."""
        if self._lower.ndim == 2:
            return self._lower, self._upper
        return self._lower[p], self._upper[p]

    def mean(self, V, p: int, highest: bool = False) -> np.ndarray:
        """Every reading gets its lower bound; the mass left goes to the readings in the order
        of ``V``, each up to its upper bound (`givan2000bounded`, order-maximizing
        distributions, here for readings)."""
        V = np.asarray(V, float)
        if V.shape != (self.n_states, self.n_readings):
            raise ValueError(f"V must have the shape ({self.n_states}, {self.n_readings})")
        lower, upper = self.bounds(p)
        if self.one_law:
            return np.einsum("qy,qy->q", lower, V)
        order = np.argsort(-V if highest else V, axis=1, kind="stable")
        v, lo, hi = (np.take_along_axis(a, order, 1) for a in (V, lower, upper))
        left = 1.0 - lo.sum(axis=1)
        gap = hi - lo
        before = np.cumsum(gap, axis=1) - gap  # room used up by the better readings
        extra = np.clip(left[:, None] - before, 0.0, gap)
        # mass missing or in excess by rounding is counted against the side asked for
        extra[:, 0] += np.maximum(left - gap.sum(axis=1), 0.0)
        extra[:, -1] += np.minimum(left, 0.0)
        return np.einsum("qy,qy->q", lo + extra, v)

    def _table(self, p: int, copies: int):
        """The sets as an interval model, one pair per line and state and one successor per
        reading, so that choices follow the same rules for rounding as those among next states."""
        key = (p if self._lower.ndim == 3 else 0, copies)
        if key not in self._tables:
            if len(self._tables) > 50:
                self._tables.clear()
            self._tables[key] = _weight_table(*(np.tile(a, (copies, 1)) for a in self.bounds(p)))
        return self._tables[key]

    def extreme(self, V, p: int, highest: bool = False) -> np.ndarray:
        """The distributions described in :meth:`mean`, each probability with a relative error of
        a few units of rounding (:meth:`ddma.core.IntervalTransitions.extreme`)."""
        V = np.asarray(V, float)
        if self.one_law:
            return np.broadcast_to(self.bounds(p)[0], V.shape)
        rows = np.arange(V.shape[0] * V.shape[1])
        _, idx, prob = self._table(p, len(V)).extreme(V.ravel(), highest, rows)
        out = np.zeros(V.size)
        out[idx] = prob
        return out.reshape(V.shape)

    def excess(self, V, p: int) -> np.ndarray:
        """See :meth:`Readings.excess`."""
        V = np.asarray(V, float)
        n = V.shape[0] * V.shape[1]
        out = self._table(p, len(V)).excess(V.ravel(), np.zeros(n), np.arange(n))
        return out.reshape(V.shape[:2])

    def confined(self, wanted, p: int) -> tuple[np.ndarray, np.ndarray]:
        """Possible when every other reading has the lower bound 0 and the upper bounds of the
        wanted ones sum to at least 1 (up to a rounding error of 1e-9)."""
        lower, upper = self.bounds(p)
        can = ~(~wanted & (lower > 0)).any(axis=2)
        can &= (upper * wanted).sum(axis=2) >= 1 - SUM_TOLERANCE
        free = self._table(p, 1)._free_mass()[0, : self.n_states] > 0
        return can, wanted & can[..., None] & (upper > 0) & ((lower > 0) | free[:, None])


@dataclass(frozen=True, eq=False)
class ReadingModel:
    """A finite random model that is seen only through readings.

    - ``transitions``: any :class:`~ddma.core.StochasticTransitions`, for the hidden state;
    - ``readings``: the sensor after each step (:class:`Readings`);
    - ``first``: a sensor for one reading *before* the first input, which must not depend on the
      input; None when the controller has to begin without a reading.

    An input that is not enabled in some state may be tried there, since the controller does not
    see the state; the run then fails."""

    transitions: StochasticTransitions
    readings: Readings
    first: Readings | None = None

    def __post_init__(self):
        T, seen = self.transitions, self.readings
        if not isinstance(T, StochasticTransitions):
            raise TypeError("transitions must be a StochasticTransitions (numbered inputs)")
        if seen.n_states != T.n_states:
            raise ValueError(f"the readings are for {seen.n_states} states, not {T.n_states}")
        if seen.n_inputs not in (None, T.n_inputs):
            raise ValueError(f"the readings are for {seen.n_inputs} inputs, not {T.n_inputs}")
        first = self.first
        if first is not None and (
            first.n_states != T.n_states
            or first.n_readings != seen.n_readings
            or first.n_inputs is not None
        ):
            raise ValueError(
                "the first reading needs the same states and readings, and no dependence on "
                "the input"
            )

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.transitions.n_states

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self.transitions.n_inputs

    @property
    def n_readings(self) -> int:
        """:math:`|Y|`."""
        return self.readings.n_readings

    @property
    def one_law(self) -> bool:
        """Whether every probability of the model is exactly known."""
        return (
            self.transitions.one_law
            and self.readings.one_law
            and (self.first is None or self.first.one_law)
        )


@dataclass(frozen=True, eq=False)
class Plan:
    """A controller with a finite memory, as a table with the lines :math:`s = 0, 1, \\dots`:

    - ``inputs`` (lines,): the input :math:`\\pi(s)`, or -1 when the plan ends in this line;
    - ``following`` (lines, readings): the next line :math:`\\eta(s, y)` after the reading ``y``
      (not used in a line where the plan ends);
    - ``start``: the first line; for a model with a reading before the first input
      (:attr:`ReadingModel.first`) an array with one line per reading."""

    inputs: np.ndarray
    following: np.ndarray
    start: int | np.ndarray = 0

    def __post_init__(self):
        inputs, following = np.asarray(self.inputs), np.asarray(self.following)
        start = np.asarray(self.start)
        for a, name in ((inputs, "inputs"), (following, "following"), (start, "start")):
            if not np.issubdtype(a.dtype, np.integer):
                raise ValueError(f"{name} must hold integers")
        n = inputs.size
        if inputs.ndim != 1 or not n or following.ndim != 2 or following.shape[0] != n:
            raise ValueError("a plan needs inputs (lines,) and following (lines, readings)")
        if inputs.min() < -1:
            raise ValueError("an input is a number >= 0, or -1 where the plan ends")
        if start.ndim > 1 or (start.ndim == 1 and start.size != following.shape[1]):
            raise ValueError("start must be one line, or one line per reading")
        used = np.concatenate([following[inputs >= 0].ravel(), start.ravel()])
        if used.min() < 0 or used.max() >= n:
            raise ValueError(f"a plan of {n} lines may only name the lines 0..{n - 1}")
        object.__setattr__(self, "inputs", inputs.astype(np.int64))
        object.__setattr__(self, "following", following.astype(np.int64))
        object.__setattr__(self, "start", int(start) if start.ndim == 0 else start.astype(np.int64))

    @property
    def n_lines(self) -> int:
        """The number of lines."""
        return self.inputs.size

    def first_line(self, reading: int | None = None) -> int:
        """The line a run starts in; ``reading``: the one before the first input, if any."""
        if isinstance(self.start, int):
            return self.start
        if reading is None:
            raise ValueError("this plan starts with a reading")
        return int(self.start[reading])

    def next_line(self, line: int, reading: int) -> int:
        """The line after the input of ``line`` was applied and ``reading`` was read."""
        if self.inputs[line] < 0:
            raise ValueError("the plan has ended")
        return int(self.following[line, reading])

    def tidied(self) -> Plan:
        """The same plan with only the lines that a run can visit, numbered in the order of
        first visit, and with equal lines merged."""
        inputs, following = self.inputs, self.following.copy()
        following[inputs < 0] = 0
        # merge: start from equal inputs and split until the following lines agree
        group = np.unique(inputs, return_inverse=True)[1].ravel()
        while True:
            after = np.where((inputs >= 0)[:, None], group[following], -1)
            new = np.unique(np.column_stack([group, after]), axis=0, return_inverse=True)[1]
            new = new.ravel()
            if new.max() == group.max():
                break
            group = new
        member = np.unique(group, return_index=True)[1]  # one line per group
        order, number = [], {}
        queue = list(np.ravel(group[self.start]))
        while queue:
            g = int(queue.pop(0))
            if g in number:
                continue
            number[g] = len(order)
            order.append(g)
            if inputs[member[g]] >= 0:
                queue.extend(group[following[member[g]]].tolist())
        lines = member[order]
        out = np.zeros((lines.size, following.shape[1]), np.int64)
        for i, s in enumerate(lines):
            if inputs[s] >= 0:
                out[i] = [number[int(g)] for g in group[following[s]]]
        start = group[self.start]
        start = (
            number[int(start)] if np.ndim(start) == 0 else np.array([number[int(g)] for g in start])
        )
        return Plan(inputs[lines], out, start)


class PlanTransitions(StochasticTransitions):
    """The model under a plan (module docstring): the state :math:`(q, s)` has the number
    ``q * plan.n_lines + s``, and there is one input. It is not enabled where the plan ends or
    where the input of the line is not enabled in :math:`q`."""

    def __init__(self, model: ReadingModel, plan: Plan):
        if plan.following.shape[1] != model.n_readings:
            raise ValueError(
                f"the plan is for {plan.following.shape[1]} readings, not {model.n_readings}"
            )
        if plan.inputs.max() >= model.n_inputs:
            raise ValueError("the plan uses an input that the model does not have")
        if (model.first is None) != isinstance(plan.start, int):
            raise ValueError(
                "a plan starts with one line per reading exactly when the model has a first reading"
            )
        self.model, self.plan = model, plan
        enabled = np.asarray(model.transitions.enabled_mask, bool)
        on = np.zeros((model.n_states, plan.n_lines), bool)
        acts = plan.inputs >= 0
        on[:, acts] = enabled[:, plan.inputs[acts]]
        self._enabled = on.reshape(-1, 1)

    @property
    def n_states(self) -> int:
        """:math:`|Q|` times the number of lines."""
        return self.model.n_states * self.plan.n_lines

    @property
    def n_inputs(self) -> int:
        """One."""
        return 1

    @property
    def one_law(self) -> bool:
        """Whether every probability is exactly known (then ``row`` gives the distribution)."""
        return self.model.transitions.one_law and self.model.readings.one_law

    @property
    def enabled_mask(self) -> np.ndarray:
        """(states, 1) bool."""
        return self._enabled

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """The formula of the module docstring, with two maxima for ``highest``: first the
        reading at every next state, then the next state."""
        V, pairs = self._values(V), self._pairs(pairs)
        L, T = self.plan.n_lines, self.model.transitions
        V = V.reshape(-1, L)
        q, line = np.divmod(pairs, L)
        out = np.empty(pairs.size)
        order = np.argsort(line, kind="stable")
        for at in np.split(order, np.flatnonzero(np.diff(line[order])) + 1):
            if at.size:
                s = line[at[0]]
                p = self.plan.inputs[s]
                W = self.model.readings.mean(V[:, self.plan.following[s]], p, highest)
                out[at] = T.mean(W, highest, q[at] * T.n_inputs + p, backend)
        return out

    def row(self, pair: int) -> np.ndarray:
        """The distribution (states,) of a pair when it is exactly known (:attr:`one_law`)."""
        if not self.one_law:
            raise ValueError("the pair has a set of distributions, not one")
        L, T = self.plan.n_lines, self.model.transitions
        out = np.zeros((self.model.n_states, L))
        if self._enabled[pair, 0]:
            q, s = divmod(int(pair), L)
            p = self.plan.inputs[s]
            joint = T.row(q * T.n_inputs + p)[:, None] * self.model.readings.bounds(p)[0]
            for y, s_next in enumerate(self.plan.following[s]):
                out[:, s_next] += joint[:, y]
        return out.ravel()

    # -------------------------------------------------------------- without a time limit
    # A step has two halves: first the next state is drawn and the line stays, then the reading
    # is drawn and the line changes. Both halves ask one question for all lines at once.
    @cached_property
    def _moves(self) -> StochasticTransitions:
        """The first half: from :math:`(q, s)` to :math:`(q', s)`."""
        L, T = self.plan.n_lines, self.model.transitions
        pairs = np.flatnonzero(self._enabled)
        q, s = np.divmod(pairs, L)
        ask = 1, pairs, q * T.n_inputs + self.plan.inputs[s], L, s
        try:
            return T.embedded(*ask)
        except NotImplementedError:
            return ShiftedTransitions(T, *ask)

    def _looks(self):
        """``(input, its lines, the lines that follow them)`` for the second half."""
        for p in np.unique(self.plan.inputs[self.plan.inputs >= 0]):
            lines = np.flatnonzero(self.plan.inputs == p)
            yield int(p), lines, self.plan.following[lines]

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.extreme`: the extreme reading at every next
        state, then the extreme next state for these means (R-0282, item 1)."""
        return self._extreme_about(V, None, highest, pairs)

    def _extreme_about(self, V, centre, highest: bool, pairs):
        V, pairs = self._values(V), self._pairs(pairs)
        n, L = self.model.n_states, self.plan.n_lines
        centre = V[pairs] if centre is None else np.asarray(centre, float)
        V = V.reshape(n, L)
        W, state, after, chance = np.zeros((n, L)), [], [], []
        for p, lines, following in self._looks():
            values = V[:, following].transpose(1, 0, 2)  # (lines, |Q|, |Y|)
            o = self.model.readings.extreme(values, p, highest)
            W[:, lines] = (o * values).sum(axis=2).T
            i, q, y = np.nonzero(o)
            state.append(q * L + lines[i])
            after.append(q * L + following[i, y])
            chance.append(o[i, q, y])
        ptr, half, gamma = self._moves._extreme_about(W.ravel(), centre, highest, pairs)
        if not pairs.size:
            return ptr, half, gamma
        # put the halves together; readings that lead to the same line are added up
        size = n * L
        key, back = np.unique(
            np.concatenate(state) * size + np.concatenate(after), return_inverse=True
        )
        chance = np.bincount(back.ravel(), np.concatenate(chance))
        first = np.append(0, np.cumsum(np.bincount(key // size, minlength=size)))
        size_of, e = _take(first, half)
        entry = _rows_of(size_of)
        # two rare chances: their product must not vanish (R-0300, Rounding)
        return size_of[ptr], key[e] % size, product_above(gamma[entry], chance[e])

    def excess(self, V, centre, pairs) -> np.ndarray:
        """See :meth:`ddma.core.StochasticTransitions.excess`: a bound for the readings at every
        next state, then one for the next state (R-0282, item 1), so no choice between sums is
        trusted."""
        V, pairs = self._values(V), self._pairs(pairs)
        centre = np.asarray(centre, float)
        out, near = self._rough_excess(V, centre, pairs)
        V = V.reshape(-1, self.plan.n_lines)
        for c in np.unique(centre[near]):
            at = near[centre[near] == c]
            W = np.zeros(V.shape)
            for p, lines, following in self._looks():
                mine = np.isin(lines, pairs[at] % self.plan.n_lines)
                if mine.any():
                    values = (V - c)[:, following[mine]].transpose(1, 0, 2)
                    W[:, lines[mine]] = self.model.readings.excess(values, p).T
            out[at] = self._moves.excess(W.ravel(), np.zeros(at.size), pairs[at])
        return out

    def confined(self, label, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.confined`: the next state must allow a
        reading that leads to a line with the label (R-0282, item 1)."""
        label, pairs = np.asarray(label), self._pairs(pairs)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        return self._confined_to(label, label[pairs], pairs)

    def _confined_to(self, label, want, pairs):
        label, want, pairs = np.asarray(label), np.asarray(want), np.asarray(pairs, np.int64)
        n, L = self.model.n_states, self.plan.n_lines
        table = label.reshape(n, L)
        can, keys = np.zeros(pairs.size, bool), [np.zeros(0, np.int64)]
        for w in np.unique(want):
            at = np.flatnonzero(want == w)
            used = np.unique(pairs[at] % L)
            may, reach = np.zeros((n, L), np.int64), np.zeros((n * L, L), bool)
            for p, lines, following in self._looks():
                mine = np.isin(lines, used)
                lines, following = lines[mine], following[mine]
                if lines.size:
                    wanted = table[:, following].transpose(1, 0, 2) == w
                    may[:, lines], read = (
                        a.T if a.ndim == 2 else a for a in self.model.readings.confined(wanted, p)
                    )
                    i, q, y = np.nonzero(read)
                    reach[q * L + lines[i], following[i, y]] = True
            if not may.any():
                continue
            ok, ptr, half = self._moves._confined_to(
                may.ravel(), np.ones(at.size, np.int64), pairs[at]
            )
            can[at] = ok
            entry, line = np.nonzero(reach[half])
            row = at[ok][_rows_of(ptr)][entry]
            keys.append(np.unique(row * self.n_states + half[entry] // L * L + line))
        key = np.sort(np.concatenate(keys))
        count = np.bincount(key // self.n_states, minlength=pairs.size)[can]
        return can, np.append(0, np.cumsum(count)), key % self.n_states

    def to_markov(self) -> MarkovTransitions:
        """The same model as a table, when every probability is exactly known."""
        if not self.one_law:
            raise ValueError("the pairs of this model have sets of distributions")
        pairs = self._pairs(None)
        ptr, idx, prob = self.extreme(np.zeros(self.n_states), False, pairs)
        key, back = np.unique(pairs[_rows_of(ptr)] * self.n_states + idx, return_inverse=True)
        prob = np.minimum(np.bincount(back.ravel(), prob, key.size), 1.0)
        count = np.bincount(key // self.n_states, minlength=self.n_states)
        return MarkovTransitions(1, np.append(0, np.cumsum(count)), key % self.n_states, prob)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> StochasticTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`."""
        if self.one_law:
            return self.to_markov().embedded(n_inputs, at, pairs, stride, shift)
        return ShiftedTransitions(self, n_inputs, at, pairs, stride, shift)

    def _unlimited(self, goal, free, policy, safety: bool, upper: bool):
        if self.one_law:
            return self.to_markov()._unlimited(goal, free, policy, safety, upper)
        return super()._unlimited(goal, free, policy, safety, upper)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        if self.one_law:
            return bool(np.all(np.abs(gamma - self.row(pair)) <= tol))
        raise NotImplementedError("membership is not decided for a model under a plan")

    def support(self) -> ExplicitTransitions:
        """The pairs (next state, next line) that can have a positive probability."""
        L, T = self.plan.n_lines, self.model.transitions
        ptr, idx = T.support()._cached_rows()
        lists = []
        for q, s in np.ndindex(self.model.n_states, L):
            if not self._enabled[q * L + s, 0]:
                lists.append(np.zeros(0, np.int64))
                continue
            p = self.plan.inputs[s]
            k = q * T.n_inputs + p
            after = np.asarray(idx[ptr[k] : ptr[k + 1]], np.int64)
            j, y = np.nonzero(_possible(self.model.readings, p)[after])
            lists.append(np.unique(after[j] * L + self.plan.following[s, y]))
        ptr = np.concatenate([[0], np.cumsum([a.size for a in lists])])
        return ExplicitTransitions(self._enabled, ptr, np.concatenate(lists))


def _possible(readings: Readings, p: int) -> np.ndarray:
    """(|Q|, |Y|) bool: the readings that can have a positive probability."""
    return readings.bounds(p)[1] > 0
