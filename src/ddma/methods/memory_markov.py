"""Markov chains on the last outputs, counted from observed signals (Banse, Romao, Abate and
Jungers 2023, `banse2023datadriven`; theory page ``R-0106``).

A system without inputs is only seen through its outputs :math:`y_0, y_1, \\dots`, which take
finitely many values. The **memory-**:math:`\\ell` **Markov model** (Def. 5 of the source) is
the Markov chain whose states are the words of the last :math:`\\ell` outputs:

.. math::

    P_\\ell(y_1 \\dots y_\\ell \\mid y_0 \\dots y_{\\ell-1})
        = \\frac{N(y_0 \\dots y_\\ell)}{N(y_0 \\dots y_{\\ell-1})}, \\qquad
    \\nu_\\ell(y_0 \\dots y_{\\ell-1}) = \\frac{N'(y_0 \\dots y_{\\ell-1})}{N'},

with :math:`N` the number of times a word occurs anywhere in the signals and :math:`N'` the
number of signals that start with it (eqs. (2), (3)). ddma counts in the denominator only the
occurrences that have a next output, so every row sums to 1; the source's quotient misses the
occurrences at the very end of a signal.

- :func:`memory_markov_model` counts the model from :class:`~ddma.core.Signal` records;
  :meth:`MemoryMarkovModel.from_words` builds it from given word weights (for example exact
  probabilities).
- :func:`behaviour_distance` is the :math:`d_h` of Def. 4: the probability that one model gives
  to words the other cannot produce, added over both sides. It is computed without listing the
  words.
- :func:`choose_memory` is the source's Algorithm 1: the shortest memory whose distance to the
  model with memory :math:`h` is at most a threshold.

**No guarantee.** The probabilities are frequencies in the data, and the outputs of a system are
in general not a Markov chain of any order. What holds, and what the source claims but does not
hold, is on the theory page. The model without its probabilities is the
:math:`\\ell`-complete abstraction of :func:`ddma.core.history_abstraction` (after its start-up).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite_stochastic import MarkovTransitions
from ..core.finite_model.random_abstraction import FiniteStochasticSystem
from ..core.geometry.sets import FiniteSet
from ..core.relation.behaviours import Signal, SymbolOutput

__all__ = [
    "BehaviourDistance",
    "MemoryMarkovModel",
    "MemorySearch",
    "behaviour_distance",
    "choose_memory",
    "memory_markov_model",
]

#: a probability below this is rounding in a difference of two sums
_ROUNDING = 1e-12


def _codes(rows: np.ndarray, base: int) -> np.ndarray:
    """One integer per row of symbols ``0 .. base - 1``, equal exactly for equal rows and
    ordered as the rows are."""
    code = np.zeros(rows.shape[0], dtype=np.int64)
    size = 1  # the codes are below this Python integer
    for column in rows.T:
        if size * base >= 2**62:
            seen, code = np.unique(code, return_inverse=True)
            code = code.reshape(-1).astype(np.int64)
            size = seen.size
        code = code * base + column
        size *= base
    return code


def _distinct(rows: np.ndarray, base: int, weights=None):
    """The distinct rows, in order, and the sum of ``weights`` (default: the count) of each."""
    codes = _codes(rows, base)
    if weights is None and base ** rows.shape[1] < 2**62:  # read the rows back from the codes
        codes, count = np.unique(codes, return_counts=True)
        powers = base ** np.arange(rows.shape[1] - 1, -1, -1, dtype=np.int64)
        return codes[:, None] // powers % base, count
    _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    return rows[first], np.bincount(inverse.reshape(-1), weights, minlength=first.size)


def _distinct_values(values: np.ndarray):
    """The distinct rows of numbers and the row number of each row. Column by column, as
    ``np.unique(axis=0)`` is slow on millions of rows."""
    columns = [np.unique(c, return_inverse=True)[1].reshape(-1) for c in values.T]
    numbers = np.stack(columns, axis=1)
    _, first, inverse = np.unique(
        _codes(numbers, int(numbers.max()) + 1), return_index=True, return_inverse=True
    )
    return values[first], inverse.reshape(-1)


def _find(table: np.ndarray, rows: np.ndarray, base: int) -> np.ndarray:
    """The row number in ``table`` (distinct rows) of each of ``rows``, -1 if absent."""
    n = table.shape[0]
    codes = _codes(np.concatenate([table, rows]), base)
    order = np.argsort(codes[:n], kind="stable")
    known = codes[:n][order]
    if n == 0:
        return np.full(rows.shape[0], -1)
    at = np.minimum(np.searchsorted(known, codes[n:]), n - 1)
    return np.where(known[at] == codes[n:], order[at], -1)


def _symbols(values) -> np.ndarray:
    """Outputs as rows of numbers."""
    a = np.asarray(values, dtype=float)
    return a.reshape(-1, 1) if a.ndim <= 1 else a


def _index_words(words, name: str, n_symbols: int | None = None) -> np.ndarray:
    a = np.asarray(words)
    if a.ndim != 2 or a.shape[0] == 0 or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a non-empty integer array with one word per row")
    if a.min() < 0 or (n_symbols is not None and a.max() >= n_symbols):
        raise ValueError(f"{name} must hold symbol numbers of the alphabet")
    return a.astype(np.int64)


def _weights(weights, n: int, name: str) -> np.ndarray:
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != n or not np.all(np.isfinite(w)) or w.min() < 0 or w.sum() <= 0:
        raise ValueError(f"{name} must be {n} finite numbers >= 0, not all 0")
    return w


@dataclass(frozen=True, eq=False)
class MemoryMarkovModel:
    """The Markov chain on the words of the last ``length`` outputs.

    - ``words``: (n, ``length``) symbol numbers, oldest first; row ``q`` is state ``q``, which
      outputs its last symbol;
    - ``alphabet``: (K, n_y) the output values, symbol ``i`` is ``alphabet[i]``;
    - ``transitions``: the chain, a :class:`~ddma.core.MarkovTransitions` with one input; a
      state without a successor was only seen at the end of a signal (:attr:`dead_ends`);
    - ``initial``: (n,) the probability that the first ``length`` outputs are this word;
    - ``n_windows``: how many words of ``length + 1`` outputs were counted (None if the model
      was not counted from signals).
    """

    words: np.ndarray
    alphabet: np.ndarray
    transitions: MarkovTransitions
    initial: np.ndarray
    n_windows: int | None = None

    @classmethod
    def from_words(
        cls, words, weights, alphabet, *, initial_words=None, initial_weights=None
    ) -> MemoryMarkovModel:
        """From weights of words of :math:`\\ell + 1` outputs: counts, or probabilities.

        ``words``: (m, :math:`\\ell + 1`) symbol numbers; ``weights``: (m,). ``initial_words``
        (k, :math:`\\ell`) and ``initial_weights``: the law of the first :math:`\\ell` outputs;
        by default that of the first :math:`\\ell` symbols of ``words``, which is right for a
        stationary signal."""
        alphabet = np.array(_symbols(alphabet))  # a copy: it is made read-only below
        K = alphabet.shape[0]
        if np.unique(alphabet, axis=0).shape[0] != K:
            raise ValueError("the output values in alphabet must differ")
        words = _index_words(words, "words", K)
        length = words.shape[1] - 1
        if length < 1:
            raise ValueError("words need at least two outputs (memory at least 1)")
        weights = _weights(weights, words.shape[0], "weights")
        if (initial_words is None) != (initial_weights is None):
            raise ValueError("give initial_words and initial_weights together")
        if initial_words is None:
            initial_words, initial_weights = words[:, :-1], weights
        first = _index_words(initial_words, "initial_words", K)
        if first.shape[1] != length:
            raise ValueError(f"initial_words must have {length} outputs")
        first_weights = _weights(initial_weights, first.shape[0], "initial_weights")

        words, weights = _distinct(words[weights > 0], K, weights[weights > 0])
        keep = first_weights > 0
        first, first_weights = _distinct(first[keep], K, first_weights[keep])
        states, _ = _distinct(np.concatenate([words[:, :-1], words[:, 1:], first]), K)
        source = _find(states, words[:, :-1], K)  # increasing, as the words are in order
        target = _find(states, words[:, 1:], K)
        n = states.shape[0]
        total = np.bincount(source, weights, minlength=n)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(source, minlength=n))])
        chain = MarkovTransitions(1, ptr, target, weights / total[source])
        initial = np.zeros(n)
        initial[_find(states, first, K)] = first_weights / first_weights.sum()
        for a in (states, alphabet, initial):
            a.setflags(write=False)
        return cls(states, alphabet, chain, initial)

    @property
    def length(self) -> int:
        """The memory :math:`\\ell`."""
        return int(self.words.shape[1])

    @property
    def n_states(self) -> int:
        """Number of words of ``length`` outputs."""
        return int(self.words.shape[0])

    @property
    def dead_ends(self) -> np.ndarray:
        """The states without a successor. Words that would continue from them are lost, so the
        probabilities of long words then add up to less than 1."""
        return np.flatnonzero(~self.transitions.enabled_mask[:, 0])

    def edges(self):
        """``(source, target, probability)`` of every transition."""
        ptr, target, probability = self.transitions.table()
        return np.repeat(np.arange(self.n_states), np.diff(ptr)), target, probability

    def edge_words(self) -> np.ndarray:
        """(m, ``length + 1``) the word of each transition, in the order of :meth:`edges`."""
        source, target, _ = self.edges()
        return np.concatenate([self.words[source], self.words[target, -1:]], axis=1)

    def state_of(self, outputs) -> int:
        """The state of the last ``length`` outputs (rows, oldest first), -1 if there is none."""
        s = self._numbers(outputs)
        if s.size != self.length:
            raise ValueError(f"give {self.length} outputs")
        return -1 if s.min() < 0 else int(_find(self.words, s[None], len(self.alphabet))[0])

    def _numbers(self, outputs) -> np.ndarray:
        y = _symbols(outputs)
        if y.shape[1] != self.alphabet.shape[1] or y.shape[0] == 0:
            raise ValueError(f"outputs must be rows of {self.alphabet.shape[1]} numbers")
        same = (y[:, None] == self.alphabet[None]).all(axis=2)
        return np.where(same.any(axis=1), same.argmax(axis=1), -1)

    def word_probability(self, outputs) -> float:
        """The probability that the model's first outputs are ``outputs``."""
        s, l = self._numbers(outputs), self.length  # noqa: E741
        if s.min() < 0:
            return 0.0
        if s.size <= l:
            return float(self.initial[(self.words[:, : s.size] == s).all(axis=1)].sum())
        windows = np.lib.stride_tricks.sliding_window_view(s, l)
        states = _find(self.words, windows, len(self.alphabet))
        if states.min() < 0:
            return 0.0
        p = self.initial[states[0]]
        for q, r in zip(states[:-1], states[1:]):
            p *= self.transitions.row(int(q))[r]
        return float(p)

    def always_probability(self, good, n_outputs: int) -> float:
        """The probability, in the model, that the first ``n_outputs`` outputs all have a true
        entry in ``good`` (one bool per symbol). A statement about the model, not the system."""
        good = np.asarray(good)
        if good.dtype != bool or good.shape != (len(self.alphabet),):
            raise ValueError("good must have one bool per symbol")
        steps = _length(n_outputs, self.length) - self.length
        start = self.initial * good[self.words].all(axis=1)
        value = self.transitions.safety_probability(good[self.words[:, -1]], steps).lower
        return float(start @ value)

    def system(self) -> FiniteStochasticSystem:
        """The system record of the chain: state ``q`` outputs the last symbol of its word."""
        return FiniteStochasticSystem(
            model=self.transitions,
            output_space=FiniteSet(self.alphabet),
            initial=self.initial > 0,
            output_map=SymbolOutput(self.alphabet[self.words[:, -1]]),
            name=f"Markov model with memory {self.length}",
        )


def _signals(signals) -> list:
    if isinstance(signals, Signal):
        signals = [signals]
    signals = list(signals) if isinstance(signals, Iterable) else []
    if not signals or not all(isinstance(s, Signal) for s in signals):
        raise TypeError("signals must be Signal records, at least one")
    if any(s.inputs is not None for s in signals):
        raise ValueError(
            "the signals have inputs; the model would mix them into its probabilities. For a "
            "closed loop or a fixed input, drop them: Signal(s.outputs)"
        )
    if len({s.outputs.shape[1] for s in signals}) > 1:
        raise ValueError("all signals need the same number of output coordinates")
    return signals


def _numbered(signals) -> tuple[list, np.ndarray]:
    """The signals as arrays of symbol numbers, grouped by length (one row per signal), and the
    alphabet."""
    alphabet, number = _distinct_values(np.concatenate([s.outputs for s in signals]))
    parts = np.split(number, np.cumsum([len(s) for s in signals])[:-1])
    groups: dict[int, list] = {}
    for p in parts:
        groups.setdefault(p.size, []).append(p)
    return [np.stack(g) for g in groups.values()], alphabet


def _count(groups, alphabet, length: int) -> MemoryMarkovModel:
    if any(g.shape[1] < length + 1 for g in groups):
        raise ValueError(f"memory {length} needs signals of at least {length + 1} outputs")
    K = alphabet.shape[0]
    words, counts, n_windows = [], [], 0
    for g in groups:
        view = np.lib.stride_tricks.sliding_window_view(g, length + 1, axis=1)
        w, c = _distinct(view.reshape(-1, length + 1), K)
        words.append(w)
        counts.append(c)
        n_windows += view.shape[0] * view.shape[1]
    starts = np.concatenate([g[:, :length] for g in groups])
    model = MemoryMarkovModel.from_words(
        np.concatenate(words),
        np.concatenate(counts),
        alphabet,
        initial_words=starts,
        initial_weights=np.ones(starts.shape[0]),
    )
    return MemoryMarkovModel(
        model.words, model.alphabet, model.transitions, model.initial, n_windows
    )


def memory_markov_model(signals, length: int) -> MemoryMarkovModel:
    """The memory-``length`` Markov model of observed signals ([banse2023datadriven], Sec. 2.3).

    ``signals``: :class:`~ddma.core.Signal` records without inputs, each with more than
    ``length`` outputs, drawn from the initial states of interest. Outputs are equal only when
    their numbers are equal, so they must be labels (a finite set), not measurements.

    Moves are counted anywhere in the signals, first words only at their start. If the signals
    settle down after a while, the moves describe the settled behaviour more and more as the
    signals get longer, and the model can start with words the system never starts with
    (``R-0106``, item 4)."""
    length = _length(length, 1, "length")
    return _count(*_numbered(_signals(signals)), length)


def _length(value, least: int, name: str = "n_outputs") -> int:
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{name} must be an integer of at least {least}")
    return int(value)


@dataclass(frozen=True)
class BehaviourDistance:
    """Result of :func:`behaviour_distance` for two models ``a`` and ``b``: the probability
    that ``a`` gives to words ``b`` cannot produce (``only_a``), the reverse (``only_b``), and
    the length of the words.

    ``lost_a`` and ``lost_b`` are the probabilities that a model loses on the way because it
    runs into a state without a successor (:attr:`MemoryMarkovModel.dead_ends`). They belong to
    no word, so :attr:`value` does not count them; if they are large, a small :attr:`value` says
    little."""

    only_a: float
    only_b: float
    n_outputs: int
    lost_a: float = 0.0
    lost_b: float = 0.0

    @property
    def value(self) -> float:
        """:math:`d_h`, the sum, between 0 and 2."""
        return self.only_a + self.only_b

    def __float__(self) -> float:
        return self.value


def _own_mass(model: MemoryMarkovModel, steps: int) -> float:
    """The probability of all words after ``steps`` moves (below 1 only through dead ends)."""
    source, target, p = model.edges()
    mass = model.initial
    for _ in range(steps):
        mass = np.bincount(target, mass[source] * p, minlength=model.n_states)
    return float(mass.sum())


def behaviour_distance(
    a: MemoryMarkovModel, b: MemoryMarkovModel, n_outputs: int
) -> BehaviourDistance:
    """How much of each model's behaviour the other cannot produce ([banse2023datadriven],
    Def. 4), on words of ``n_outputs`` outputs.

    Definition 3 of the source gives horizon :math:`h` words of :math:`h + 1` outputs; its
    figures are matched by words of :math:`h` outputs (``reproductions/l4dc2023_banse.py``), so
    the number of outputs is asked for directly. It must be at least the longer memory.

    The words are not listed: a word is possible in both models exactly when each of its moves
    is, so the probability of the common words is carried along the states of the model with the
    longer memory (``R-0106``, item 5).

    It compares which words are possible, not how likely they are: 0 does not mean equal
    probabilities. It is not a metric either, because the triangle inequality can fail
    (``R-0106``, item 6)."""
    if a.length > b.length:
        r = behaviour_distance(b, a, n_outputs)
        return BehaviourDistance(r.only_b, r.only_a, r.n_outputs, r.lost_b, r.lost_a)
    if a.alphabet.shape[1] != b.alphabet.shape[1]:
        raise ValueError("the models have outputs of different dimensions")
    n = _length(n_outputs, b.length)
    both, number = _distinct_values(np.concatenate([a.alphabet, b.alphabet]))
    K, la = both.shape[0], a.length
    in_a, in_b = number[: len(a.alphabet)], number[len(a.alphabet) :]
    a_moves, a_p = in_a[a.edge_words()], a.edges()[2]

    def move(words):  # the probability in a of the last move of each word, 0 if impossible
        at = _find(a_moves, words[:, -la - 1 :], K)
        return np.where(at >= 0, a_p[at], 0.0) if a_p.size else np.zeros(words.shape[0])

    words = in_b[b.words]
    at = _find(in_a[a.words], words[:, :la], K)
    mass_a = np.where(at >= 0, a.initial[at], 0.0)
    for k in range(la + 1, b.length + 1):
        mass_a = mass_a * move(words[:, :k])
    common = (mass_a > 0) & (b.initial > 0)
    mass_a, mass_b = mass_a * common, b.initial * common

    source, target, p_b = b.edges()
    p_a = move(in_b[b.edge_words()])
    p_b = np.where(p_a > 0, p_b, 0.0)
    for _ in range(n - b.length):
        mass_a = np.bincount(target, mass_a[source] * p_a, minlength=b.n_states)
        mass_b = np.bincount(target, mass_b[source] * p_b, minlength=b.n_states)

    def positive(gap):
        return gap if gap > _ROUNDING else 0.0

    own_a, own_b = _own_mass(a, n - la), _own_mass(b, n - b.length)
    return BehaviourDistance(
        positive(own_a - float(mass_a.sum())),
        positive(own_b - float(mass_b.sum())),
        n,
        positive(1.0 - own_a),
        positive(1.0 - own_b),
    )


@dataclass(frozen=True, eq=False)
class MemorySearch:
    """Result of :func:`choose_memory`: the chosen ``model``, the ``reference`` with memory
    ``horizon``, and ``distances[i]``, the distance of memory ``i + 1`` to it, with the
    probability lost in dead ends included."""

    model: MemoryMarkovModel
    reference: MemoryMarkovModel
    distances: tuple = field(default=())

    @property
    def horizon(self) -> int:
        """The memory of the reference model."""
        return self.reference.length


def choose_memory(signals, horizon: int, threshold: float) -> MemorySearch:
    """The shortest memory whose model is within ``threshold`` of the model with memory
    ``horizon`` ([banse2023datadriven], Algorithm 1 of the published version).

    All models are counted from the same signals and compared on words of ``horizon`` outputs.
    On these the reference is the data itself: the first ``horizon`` outputs of every signal.
    So the distance is the probability that the chosen model starts with a word that no signal
    starts with. With few signals that is mostly words that are possible but were not seen.
    Probability that a model loses in dead ends (:attr:`BehaviourDistance.lost_a`) is added to
    its distance: otherwise a short memory that loses most of its words would look close.

    The preprint (arXiv v1) instead stops when two consecutive memories are close. That can stop
    far too early (``R-0106``, item 7), so ddma does not offer it."""
    horizon = _length(horizon, 1, "horizon")
    if not threshold >= 0:
        raise ValueError("threshold must be >= 0")
    groups, alphabet = _numbered(_signals(signals))
    reference = _count(groups, alphabet, horizon)
    distances = []
    for length in range(1, horizon + 1):
        model = _count(groups, alphabet, length) if length < horizon else reference
        d = behaviour_distance(model, reference, horizon)
        distances.append(d.value + d.lost_a)
        if distances[-1] <= threshold:
            break
    return MemorySearch(model, reference, tuple(distances))
