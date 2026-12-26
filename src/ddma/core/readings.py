"""Finite random models that the controller sees only through noisy readings, and plans for them.

The controllers of :mod:`ddma.core.finite_stochastic` see the state :math:`q`. Here the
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

  It is a :class:`~ddma.core.StochasticTransitions`, so the solvers for N steps check a plan
  without any change. Theory register R-0234; the product is that of `galesloot2025pessimistic`,
  Def. 4, which has exact readings, here with sets for the readings too.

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

import numpy as np

from .finite import ExplicitTransitions
from .finite_stochastic import SUM_TOLERANCE, StochasticTransitions

__all__ = ["IntervalReadings", "Plan", "PlanTransitions", "ReadingModel", "Readings"]


class Readings:
    """What a sensor may show: for each input :math:`p` and each state :math:`q'` that was just
    entered, a non-empty set :math:`O(p, q')` of distributions of the reading.

    A subclass implements :attr:`n_states`, :attr:`n_readings`, :attr:`n_inputs`, :meth:`mean`
    and :meth:`bounds`."""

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
        self._lower, self._upper = lower, upper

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
