"""Between the core's finite stochastic models and the table the outside solvers read.

The core record (:class:`ddma.core.StochasticTransitions`) and the exchange table
(:class:`~ddma.tools.probabilistic.IntervalMDPModel`) are separate on purpose: the core never
imports a tool. The table holds probability bounds only, so a richer set of distributions is
widened to intervals on the way out, and :attr:`ExportedModel.looser` says so.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ...core.finite_model.finite_stochastic import IntervalTransitions, StochasticTransitions
from .models import IntervalMDPModel

__all__ = ["ExportedModel", "from_interval_model", "to_interval_model"]


@dataclasses.dataclass(frozen=True)
class ExportedModel:
    """A core model as an exchange table.

    - ``model``: the table. States keep their numbers and ``pair_action`` holds the input
      numbers;
    - ``looser``: True when the intervals may allow more distributions than the core model.
      The lowest probability computed from the table is then still a valid lower bound for the
      core model and the highest a valid upper bound, but possibly not the exact values;
    - ``sink``: None, or the number of an extra last state. The table needs an action in every
      state, so a state without an enabled input moves to the sink, which stays put. **Put the
      sink in the set to avoid** when the goal is to stay safe: such a state then fails when a
      step has to be taken from it, as in the core. For reaching a target it changes nothing.
    """

    model: IntervalMDPModel
    looser: bool
    sink: int | None

    def mask(self, states, value: bool = False) -> np.ndarray:
        """A mask over the core model's states as one over the table's states; the sink, if
        there is one, gets ``value``."""
        states = np.asarray(states, bool).ravel()
        n = self.model.n_states - (self.sink is not None)
        if states.size != n:
            raise ValueError(f"the mask must have one entry per state ({n})")
        return states if self.sink is None else np.append(states, value)


def to_interval_model(model: StochasticTransitions) -> ExportedModel:
    """The exchange table of a core model (see :class:`ExportedModel`)."""
    intervals, looser = model.to_intervals()
    ptr, idx, lower, upper = intervals.table()
    n, m = intervals.n_states, intervals.n_inputs
    enabled = np.diff(ptr) > 0
    pairs = np.flatnonzero(enabled)
    count = enabled.reshape(n, m).sum(axis=1)
    action, size = pairs % m, np.diff(ptr)[pairs]
    stuck, sink = np.flatnonzero(count == 0), None
    if stuck.size:
        # one certain move to the sink from each stuck state and from the sink itself
        sink = n
        extra = np.append(stuck, sink)
        order = np.argsort(np.concatenate([pairs // m, extra]), kind="stable")
        action = np.concatenate([action, np.zeros(extra.size, np.int64)])[order]
        size = np.concatenate([size, np.ones(extra.size, np.int64)])[order]
        at = np.append(ptr[stuck * m], ptr[-1])  # where each new entry goes
        idx = np.insert(idx, at, sink)
        lower, upper = np.insert(lower, at, 1.0), np.insert(upper, at, 1.0)
        count = np.append(np.maximum(count, 1), 1)
    table = IntervalMDPModel(
        np.concatenate([[0], np.cumsum(count)]),
        action,
        np.concatenate([[0], np.cumsum(size)]),
        idx,
        lower,
        upper,
    )
    return ExportedModel(table, looser, sink)


def from_interval_model(table: IntervalMDPModel, n_inputs: int | None = None):
    """The core model (:class:`ddma.core.IntervalTransitions`) of an exchange table. The
    action labels become the input numbers, so they must be non-negative; ``n_inputs``
    defaults to the largest label plus one."""
    action = table.pair_action
    m = int(action.max()) + 1 if n_inputs is None else int(n_inputs)
    if action.min() < 0 or action.max() >= m:
        raise ValueError(f"the action labels must lie in 0..{m - 1}")
    pair = table.pair_states() * m + action
    order = np.argsort(pair)
    size = np.diff(table.succ_ptr)
    # entries of the rows in the order of the pair numbers
    first = np.repeat(table.succ_ptr[:-1][order], size[order])
    start = np.repeat(np.cumsum(size[order]) - size[order], size[order])
    take = first + np.arange(table.n_transitions) - start
    count = np.zeros(table.n_states * m, np.int64)
    count[pair] = size
    return IntervalTransitions(
        m,
        np.concatenate([[0], np.cumsum(count)]),
        table.succ[take],
        table.lower[take],
        table.upper[take],
    )
