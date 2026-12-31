"""Goals without a time limit on finite random models whose inputs are not numbered.

The solver behind ``horizon=None`` for a :class:`ddma.core.StochasticModel` that is no
:class:`~ddma.core.StochasticTransitions`, for example one with input vectors. Statements and
proofs: R-0142. It extends :mod:`ddma.core.goal.unlimited` (R-0095) and rests on the same idea: find
a candidate in any way, then check it with one application of the one-step operator.

**The controller.** It uses one input per state, the same at every step. With these inputs the
model has numbered inputs, so ``lower`` is a bound of :mod:`ddma.core.goal.unlimited`.

**What no controller exceeds.** The check has to cover *every* input of the set. It asks the model
the questions of the N-step solvers (:meth:`~ddma.core.StochasticModel.best_input` and
:meth:`~ddma.core.StochasticModel.highest_mean`), whose answers are numbers that no input exceeds.
With ``goal`` the states to reach (for safety the unsafe states), :math:`U \\ge 0` and
:math:`U = 1` on the goal,

- :math:`\\sup_a \\min_\\gamma \\sum \\gamma U \\le U` off the goal: nobody can guarantee to reach
  the goal with more than :math:`U` (``limit``); with :math:`\\max_\\gamma` nobody reaches it with
  more (``upper``);
- :math:`L \\le 1`, :math:`L = 0` where nothing is claimed, and
  :math:`\\inf_a \\max_\\gamma \\sum \\gamma L \\ge L + \\eta` where :math:`L > 0` off the goal: the
  adversary can force the goal with probability :math:`L` against every controller (``limit`` for
  safety); with :math:`\\min_\\gamma` it is reached with that probability in any case (``upper``).
  :math:`\\inf_a \\max_\\gamma \\sum \\gamma L` is minus the first question for :math:`-L`.

**Candidates.** A finite list of inputs per state gives a model with numbered inputs, whose
solvers give :math:`U` and :math:`L` with some room in the inequality. If an input from the whole
set breaks the inequality, it joins the list. If only the error of the answers breaks it, more
room is made; where the answers themselves are loose, the candidate is moved until it passes. If
that fails as well, the trivial value (1 for :math:`U`, 0 for :math:`L`) is taken in the states
concerned, so an unproven number is never returned.
"""

from __future__ import annotations

import numpy as np

from .unlimited import (
    MAX_ANSWERS,
    _avoiding_controller,
    _fixed,
    _forcing_adversary,
    _reaching_controller,
    highest_reach,
    lowest_reach,
    solve_unlimited,
)

__all__ = ["solve_unlimited_inputs"]

#: sweeps of value iteration that fill the list of inputs
SWEEPS = 30
#: most rounds in which inputs join the list, for the controller and for each bound
MAX_ROUNDS = 100
#: room per step that a candidate gets at first, and how often it is raised
ROOM, RAISES = 1e-12, 3
#: an answer whose error is larger than this is loose by itself, not by rounding
LOOSE = 1e-5
#: most steps, and room per step, of the iteration for loose answers
MAX_CLIMB, CLIMB_ROOM = 500, 1e-8
#: gain per step that counts as 0 when it is measured against the state's own value and no new
#: input explains it: rounding (as ``FREE_MASS_TOLERANCE``). Where the run moves on with
#: probability p per step, the value can be wrong by about this divided by p
TINY = 2e-15
#: inputs that value iteration finds are listed when they are this far (relative) from the others
APART = 1e-4
#: gain below which a new input does not count as better
GAIN = 1e-9


class _Listed:
    """The inputs found so far, as a model with numbered inputs."""

    def __init__(self, model):
        self.model = model
        self.states, self.inputs = np.zeros(0, np.int64), None
        self._finite = None

    def add(self, states, inputs, apart: float = 0.0, tidy: bool = True) -> bool:
        """Adds one input per state; False when all of them were there, for vectors up to
        ``apart`` times the spread of the list. ``tidy=False``: exactly these inputs."""
        states, inputs = np.asarray(states, np.int64), np.asarray(inputs)
        if tidy:
            inputs = self.model.tidy_inputs(inputs)
        if self.inputs is None:
            fresh = np.ones(states.size, bool)
            self.inputs = inputs[:0]
        else:
            width = 0.0
            if apart and self.inputs.dtype.kind == "f" and self.inputs.size:
                width = apart * np.ptp(self.inputs, axis=0)
            fresh = np.ones(states.size, bool)
            for i, (q, a) in enumerate(zip(states, inputs, strict=True)):
                near = np.abs(self.inputs[self.states == q] - a) <= width
                fresh[i] = not near.reshape(len(near), -1).all(axis=1).any()
        if fresh.any():
            self.states = np.concatenate([self.states, states[fresh]])
            self.inputs = np.concatenate([self.inputs, inputs[fresh]])
            self._finite = None
        return bool(fresh.any())

    @property
    def finite(self):
        """The model with numbered inputs."""
        if self._finite is None:
            self._finite = self.model.numbered(self.states, self.inputs)
            count = np.zeros(self.model.n_states, np.int64)
            slot = np.zeros(self.states.size, np.int64)
            for i, q in enumerate(self.states):
                slot[i], count[q] = count[q], count[q] + 1
            self._pairs = self.states * self._finite.n_inputs + slot
        return self._finite

    def pairs(self, states) -> np.ndarray:
        """The pairs of the numbered model in ``states`` (a mask)."""
        _ = self.finite
        return np.sort(self._pairs[states[self.states]])

    def chosen(self, pairs) -> np.ndarray:
        """The inputs of these pairs."""
        _ = self.finite
        order = np.argsort(self._pairs)
        return self.inputs[order[np.searchsorted(self._pairs, pairs, sorter=order)]]


def _low(model, V, states, near=None):
    """``(inputs, their lowest means, a number that no input's lowest mean exceeds)``."""
    b = model.best_input(V, states, near)
    return b.inputs, b.mean, np.maximum(b.limit, b.mean)


def _high(model, V, states, near=None):
    """The same for the highest mean."""
    inputs = np.array(model.high_input(V, states))
    mean = model.input_mean(V, states, inputs, highest=True)
    if near is not None:  # the better of the two
        other = model.input_mean(V, states, near, highest=True)
        first = other >= mean
        inputs[first], mean = near[first], np.maximum(mean, other)
    return inputs, mean, np.maximum(model.highest_mean(V, states, inputs), mean)


def _broken(ask, model, x, states, room):
    """Asks for the inputs that raise ``x`` most. ``(states, inputs, gain, bound)`` for the states
    in which it is not proven that no input gains more than ``-room`` per step; ``bound`` is what
    was proven."""
    if not states.size:
        return states, states, np.zeros(0), np.zeros(0)
    n = model.n_states
    inputs, mean, bound = ask(model, x, states)
    gain, bound = mean - x[states], bound - x[states]
    # differences of rounded numbers decide nothing: where the room is not clearly there, ask
    # again with the state's own value moved to 0, starting from the input found
    # (written so that an answer that is no number fails)
    unsure = np.flatnonzero(~(bound <= -room - 16 * n * np.finfo(float).eps))
    sharp = model.sharper()
    for i in unsure:
        near = model.tidy_inputs(inputs[i : i + 1])
        one, own, top = ask(sharp, x - x[states[i]], states[i : i + 1], near)
        inputs[i], gain[i], bound[i] = one[0], own[0], top[0]
    bad = unsure[~(bound[unsure] <= -room)]
    return states[bad], inputs[bad], gain[bad], bound[bad]


def _climb(ask, model, x, free, reach_most: bool, need: float):
    """Moves ``x`` to the trivial side by what the answers ask for until the check passes; None
    if it does not come to rest. For answers that are looser than the best input explains."""
    x, sign = x.copy(), 1.0 if reach_most else -1.0
    room = max(CLIMB_ROOM, 2 * need)
    for _ in range(MAX_CLIMB):
        asked = np.flatnonzero(free & ((x < 1) if reach_most else (x > 0)))
        states, _, gain, bound = _broken(ask, model, sign * x, asked, need)
        if need == 0:
            large = ~((bound <= TINY) & (gain <= 0))
            states, bound = states[large], bound[large]
        if not states.size:
            return x
        x[states] = np.clip(x[states] + sign * (bound + room), 0.0, 1.0)
    return None


def _candidate(finite, pairs, goal, rooms, reach_most: bool, against: bool, guess):
    """:math:`U` (``reach_most``) or :math:`L` for the inputs on the list. ``against``: the
    adversary works against the controller (``limit``), with answers that are fixed first;
    ``guess`` is a value near the best guaranteed one, for reaching."""
    if not reach_most:
        if against and pairs.size:
            finite = _fixed(finite, _forcing_adversary(finite, pairs, goal)[0], pairs)
        return lowest_reach(finite, pairs, goal, rooms, certain=False)
    if not against or not pairs.size:
        return highest_reach(finite, pairs, goal, rooms)
    best = None
    for _ in range(MAX_ANSWERS):
        answer = _fixed(finite, finite.extreme(guess, False, pairs), pairs)
        guess = highest_reach(answer, pairs, goal, rooms)
        if best is not None and guess.sum() >= best.sum() - GAIN:
            break
        best = guess
    return best if best.sum() <= guess.sum() else guess


def _bound(model, listed, goal, free, ask, reach_most: bool, against: bool, guess=None):
    """A bound that holds for every input: with ``reach_most`` the numbers :math:`U`, otherwise
    :math:`L` (module docstring). For ``against`` and ``guess`` see :func:`_candidate`."""
    n = model.n_states
    lost = np.zeros(n, bool)  # states that got the trivial value
    room = first = max(ROOM, 256 * n * np.finfo(float).eps)  # far above the rounding of a mean
    raises, rounds, climbed = 0, 0, False
    while True:
        finite, pairs = listed.finite, listed.pairs(free & ~lost)
        rooms = tuple(room * 10.0**k for k in range(3))
        if reach_most:
            x = _candidate(finite, pairs, goal | lost, rooms, True, against, guess)
            asked = np.flatnonzero(free & ~lost & (x < 1))
            need, sign = 0.0, 1.0
        else:
            x = _candidate(finite, pairs, goal, rooms, False, against, guess)
            asked = np.flatnonzero(free & ~lost & (x > 0))
            need, sign = room / 8, -1.0
        states, inputs, gain, bound = _broken(ask, model, sign * x, asked, need)
        rounds += 1
        # a gain of the size of rounding: take the input if it is new, else it counts as 0
        small = (need == 0) & (bound <= TINY)
        some = small & (gain > 0)
        if rounds > MAX_ROUNDS:
            small &= ~some
        elif some.any() and listed.add(states[some], inputs[some]):
            continue
        states, inputs, gain, bound = (v[~small] for v in (states, inputs, gain, bound))
        if not states.size:
            return x
        # inputs on the list leave room / 2 where the run moves on
        better = gain > -room / 4
        if rounds <= MAX_ROUNDS and better.any() and listed.add(states[better], inputs[better]):
            continue
        if not climbed and float((bound - gain).max()) > LOOSE:
            climbed, y = True, _climb(ask, model, x, free & ~lost, reach_most, need)
            if y is not None:
                return y
        if raises < RAISES:
            raises, rounds = raises + 1, 0
            room = max(10 * room, 4 * float((bound - gain).max()))
            continue
        lost[states] = True
        # the other states need not pay for these
        room, raises, rounds, climbed = first, 0, 0, False


def _improve(model, listed, goal, free, safety: bool):
    """Fills the list with good inputs: value iteration, then improving the controller found."""
    states, sign = np.flatnonzero(free), -1.0 if safety else 1.0
    V, near = goal.astype(float), None
    for _ in range(SWEEPS):
        best = model.best_input(sign * V, states, near)
        listed.add(states, best.inputs, APART)
        new, near = V.copy(), best.inputs
        new[states] = np.clip(sign * best.mean, 0.0, 1.0)
        change, V = float(np.abs(new - V).max()), new
        if change < 1e-4:
            break
    for _ in range(MAX_ROUNDS):
        choice, x = _controller(listed, goal, free, safety)
        near = listed.chosen(choice[states])
        best = model.best_input(sign * x, states, near)
        better = best.mean > sign * x[states] + GAIN
        if not better.any() or not listed.add(states[better], best.inputs[better]):
            return


def _controller(listed, goal, free, safety: bool):
    """``(pair per state, proven bound on its probability of the goal)``."""
    pairs = listed.pairs(free)
    if safety:
        return _avoiding_controller(listed.finite, pairs, goal)[:2]
    return _reaching_controller(listed.finite, pairs, goal)


def solve_unlimited_inputs(model, goal, free, policy, safety: bool, upper: bool = True):
    """As :func:`ddma.core.goal.unlimited.solve_unlimited` for a model that answers ``numbered``,
    ``best_input``, ``highest_mean``, ``high_input`` and ``enough_inputs``. The controller holds
    one input per state."""
    from ..finite_model.finite_stochastic import ProbabilityResult

    can = np.asarray(model.can_act, bool)
    if safety:
        goal = goal | (free & ~can)
    free = free & can
    states = np.flatnonzero(free)
    found = model._no_inputs(1)[0]
    if policy is not None:
        policy = np.asarray(policy)
        if policy.shape != found.shape:
            raise ValueError(f"without a time limit policy must have the shape {found.shape}")
        found = model._policy(policy, 1, states)[0]
    if not states.size:
        value = (~goal if safety else goal).astype(float)
        return ProbabilityResult(value, value.copy() if upper else None, found, None, value.copy())

    listed = _Listed(model)
    if policy is not None:
        listed.add(states, found[states], tidy=False)
        r = solve_unlimited(listed.finite, goal, free, None, safety)
        return ProbabilityResult(r.lower, r.upper if upper else None, found, None, r.limit)

    enough = model.enough_inputs(states)
    if enough is not None:
        listed.add(*enough, tidy=False)
        r = solve_unlimited(listed.finite, goal, free, None, safety)
        lower, limit = r.lower, r.limit
        found[states] = listed.chosen(states * listed.finite.n_inputs + r.policy[states])
    else:
        _improve(model, listed, goal, free, safety)
        value = _controller(listed, goal, free, safety)[1]
        limit = _bound(model, listed, goal, free, _low, not safety, True, value)
        # the check may have found better inputs
        choice, lower = _controller(listed, goal, free, safety)
        found[states] = listed.chosen(choice[states])
        if safety:
            lower, limit = 1 - lower, 1 - limit
        limit = np.maximum(limit, lower)
    if not upper:
        return ProbabilityResult(lower, None, found, None, limit)
    high = _bound(model, listed, goal, free, _high, not safety, False)
    high = np.maximum(1 - high if safety else high, lower)
    return ProbabilityResult(lower, high, found, None, np.minimum(limit, high))
