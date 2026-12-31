"""Temporal logic on finite runs (LTLf) as a deterministic automaton.

LTLf has the syntax of LTL and reads a formula on a finite, non-empty word (De Giacomo and Vardi
2013, `degiacomo2013linear`, Sec. 2): ``X a`` asks for a next letter, ``G a`` holds when ``a``
holds up to the last letter, ``F a`` when it holds at some letter. In stochastic control the word
is the run of the system up to a time that is not fixed: a run satisfies the formula *when one of
its prefixes does* (`adams2022formal`, Sec. II, after Def. 1). ``G !o & F d`` then says "reach
``d``, and until then avoid ``o``"; what happens afterwards does not matter.

:func:`prefix_automaton` gives a deterministic automaton for that reading, to be used with
:func:`ddma.synthesis.random_goals.automaton_bounds` or any other solver of ddma that takes an
:class:`~ddma.core.Automaton`. It is built letter by letter from the rules that turn an LTLf formula
into an alternating automaton (`degiacomo2013linear`, Sec. 6): after a letter, what is left of the
formula is a positive Boolean combination of obligations for the next letter, and these
combinations are the states. They are kept as an irredundant "or" of "and"s, so there are finitely
many.

:func:`prefix_probability` solves such a goal on a finite random model. It gives the same kind of
answer as :func:`ddma.synthesis.stochastic.automaton_probability`, which takes every deterministic
automaton, but it only multiplies: that solver also solves linear systems with one unknown per cell
and automaton state, which is slow for models in which every cell can reach every other one, as with
Gaussian noise. The goal here is to reach the last automaton state, so two iterations bound the
probability without a time limit, wherever they are stopped (``R-0113``, item 3; for models with
sets of distributions compare `meggendorfer2025solving`, Alg. 3):

- from below, :math:`L \\leftarrow \\max(0, T L - \\delta)` from :math:`L = 0` off the goal, with
  :math:`T` the best guaranteed mean of the next step. Every iterate has
  :math:`T L \\ge L + \\delta` where :math:`L > 0`, which is the check of ``R-0095`` for a lower
  bound with one input per state;
- from above, :math:`U \\leftarrow \\min(U, T' U)` from :math:`U = 1` where the goal can be reached
  at all and 0 elsewhere, with :math:`T'` the largest mean that any input and any distribution give.
  A run that can wait for ever keeps :math:`U = 1`: valid, but not sharp. With Gaussian noise and
  a bounded set of cells every state can leave, and this does not happen.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..core.finite_model.finite_stochastic import StochasticTransitions
from ..core.goal.automata import Acceptance, Automaton, Edge
from ..core.goal.labels import CellLabels
from ..core.goal.ltl import Formula, parse_ltl
from .omega import _check_automaton, letter_moves
from .stochastic import AutomatonProbability

__all__ = ["holds_on_word", "prefix_automaton", "prefix_probability"]

#: taken off the lower values in every step: far above the rounding of a mean, and the lower bound
#: loses it times the expected number of steps
_DELTA = 1e-10
#: added to the upper values in every step, for the rounding of a mean
_ROUNDING = 1e-13

# a positive Boolean combination of obligations: a set of clauses ("or"), each a set of
# obligations ("and"); an obligation is (formula, negated)
_TRUE = frozenset({frozenset()})
_FALSE = frozenset()

#: each operator and its dual under negation
_DUAL = {"and": "or", "or": "and", "F": "G", "G": "F", "U": "R", "R": "U", "W": "M", "M": "W"}


def _reduced(clauses) -> frozenset:
    """Without the clauses that contain another one."""
    clauses = set(clauses)
    return frozenset(c for c in clauses if not any(d < c for d in clauses))


def _or(a, b):
    return _reduced(a | b)


def _and(a, b):
    return _reduced(c | d for c in a for d in b)


def _after(f: Formula, neg: bool, letter: frozenset, last: bool, known: dict) -> frozenset:
    """What ``f`` (``not f`` when ``neg``) asks of the rest of the word after ``letter``;
    :data:`_TRUE` or :data:`_FALSE` when ``letter`` is the last one."""
    key = (f, neg)
    if key in known:
        return known[key]

    def of(g, n=neg):
        return _after(g, n, letter, last, known)

    def later(g, n, strong):
        """``g`` at the next letter; ``strong``: there has to be one."""
        if last:
            return _FALSE if strong else _TRUE
        return frozenset({frozenset({(g, n)})})

    op, a = f.op, f.args
    if op in ("true", "false"):
        out = _TRUE if (op == "true") != neg else _FALSE
    elif op == "ap":
        out = _TRUE if (f.name in letter) != neg else _FALSE
    elif op == "not":
        out = of(a[0], not neg)
    elif op == "implies":
        out = (_and if neg else _or)(of(a[0], not neg), of(a[1]))
    elif op in ("equiv", "xor"):
        same = (op == "equiv") != neg
        out = _or(
            _and(of(a[0], False), of(a[1], not same)),
            _and(of(a[0], True), of(a[1], same)),
        )
    elif op == "X":
        out = later(a[0], neg, strong=not neg)
    else:
        op = _DUAL[op] if neg else op
        if op == "and":
            out = _and(of(a[0]), of(a[1]))
        elif op == "or":
            out = _or(of(a[0]), of(a[1]))
        elif op == "F":
            out = _or(of(a[0]), later(f, neg, True))
        elif op == "G":
            out = _and(of(a[0]), later(f, neg, False))
        elif op in ("U", "W"):
            out = _or(of(a[1]), _and(of(a[0]), later(f, neg, op == "U")))
        else:  # R, M
            out = _and(of(a[1]), _or(of(a[0]), later(f, neg, op == "M")))
    known[key] = out
    return out


def _step(state: frozenset, letter: frozenset, last: bool) -> frozenset:
    """The obligations after ``letter``, from the obligations ``state``."""
    known: dict = {}
    out = _FALSE
    for clause in state:
        part = _TRUE
        for f, neg in clause:
            part = _and(part, _after(f, neg, letter, last, known))
        out = _or(out, part)
    return out


def _formula(formula) -> Formula:
    return parse_ltl(formula) if isinstance(formula, str) else formula


def holds_on_word(formula, word) -> bool:
    """Whether the finite word satisfies the LTLf formula (`degiacomo2013linear`, Sec. 2).
    ``word``: a non-empty list of letters, each the set of the propositions that are true."""
    word = [frozenset(v) for v in word]
    if not word:
        raise ValueError("LTLf is defined on non-empty words")
    state = frozenset({frozenset({(_formula(formula), False)})})
    for letter in word[:-1]:
        state = _step(state, letter, False)
    return _step(state, word[-1], True) == _TRUE


def _letter_formula(letter: frozenset, aps) -> Formula:
    out = None
    for a in aps:
        lit = Formula.ap(a) if a in letter else Formula.make("not", Formula.ap(a))
        out = lit if out is None else Formula.make("and", out, lit)
    return Formula.true() if out is None else out


def prefix_automaton(formula, *, max_propositions: int = 8, max_states: int = 1000) -> Automaton:
    """A deterministic Büchi automaton that accepts an infinite word exactly when one of its
    non-empty prefixes satisfies the LTLf ``formula`` (a text for :func:`~ddma.core.parse_ltl` or a
    :class:`~ddma.core.Formula`).

    Once a prefix has been found, the automaton stays in a last state that accepts everything. It
    has no edge for a letter after which no prefix can satisfy the formula in a way that shows in
    the obligations; a formula that has become unsatisfiable for a less obvious reason keeps its
    state, which is not accepting. All letters are listed, so the number of propositions is
    limited; ``ValueError`` beyond ``max_propositions`` or ``max_states``."""
    f = _formula(formula)
    aps = tuple(sorted(f.atoms()))
    if len(aps) > max_propositions:
        raise ValueError(f"{len(aps)} propositions, more than max_propositions")
    letters = [
        frozenset(a for i, a in enumerate(aps) if bits >> i & 1) for bits in range(2 ** len(aps))
    ]
    first = frozenset({frozenset({(f, False)})})
    number, queue, moves = {first: 0}, [first], []
    for state in queue:
        to: dict = {}
        for letter in letters:
            new = "done" if _step(state, letter, True) == _TRUE else _step(state, letter, False)
            if new == _FALSE:
                continue
            if new != "done" and new not in number:
                if len(number) >= max_states:
                    raise ValueError(f"more than {max_states} states")
                number[new] = len(number)
                queue.append(new)
            to.setdefault(new, []).append(letter)
        moves.append(to)
    done = len(number)
    edges = []
    for src, to in enumerate(moves):
        for new, which in to.items():
            guard = None
            for letter in which:
                g = _letter_formula(letter, aps)
                guard = g if guard is None else Formula.make("or", guard, g)
            if len(which) == len(letters):
                guard = Formula.true()
            edges.append(Edge(src, guard, (done if new == "done" else number[new],)))
    edges.append(Edge(done, Formula.true(), (done,), frozenset({0})))
    return Automaton(
        done + 1, ((0,),), aps, 1, Acceptance("Inf", set=0), tuple(edges),
        acc_name=("Buchi",), name=f"some prefix satisfies {f}",
    )  # fmt: skip


def _is_prefix_automaton(aut: Automaton) -> bool:
    """Whether acceptance means reaching the last state, which is never left."""
    done = aut.n_states - 1
    marked = [e for e in aut.edges if e.acc]
    return (
        aut.acceptance_kind == "buchi"
        and len(marked) == 1
        and aut.out_edges(done) == (Edge(done, Formula.true(), (done,), frozenset({0})),)
    )


class _Moves:
    """The next automaton states per model state and automaton state: ``after[j, q, s]``, one for
    each letter ``j`` that the labels leave open (-1: rejected; repeated where there are fewer)."""

    def __init__(self, model, automaton, labels):
        self.model, self.n_s = model, automaton.n_states
        n_q, n_p = model.n_states, model.n_inputs
        cell, _, moves = letter_moves(automaton, labels, {}, n_q, n_p)
        size = max(len(v) for v in moves.values())
        table = np.empty((size, int(cell.max()) + 1, self.n_s), np.intp)
        for (c, _, s), options in moves.items():
            nxt = [to for to, _ in options]
            table[:, c, s] = nxt + nxt[-1:] * (size - len(nxt))
        self.after = table[:, cell]
        self.pairs = np.flatnonzero(np.asarray(model.enabled_mask, bool).ravel())
        self.n_p = n_p
        self.used = np.unique(self.after[self.after >= 0])
        self.used = self.used[self.used < self.n_s - 1]  # the last state has the value 1

    def next_values(self, V, highest: bool) -> np.ndarray:
        """Per (model state, input, automaton state) the lowest or highest mean of ``V``
        (model state, automaton state) after one step; the other side picks open letters too. A
        disabled input and a rejected letter have the value 0."""
        mean = np.zeros((self.n_s + 1, self.model.n_states * self.n_p))  # the last row is for -1
        for s in self.used:
            mean[s, self.pairs] = self.model.mean(V[:, s], highest, self.pairs)
        mean[self.n_s - 1, self.pairs] = 1.0
        return self._pick(mean, highest)

    def _pick(self, mean, highest: bool):
        n_q = self.model.n_states
        mean = mean.reshape(self.n_s + 1, n_q, self.n_p)
        out = None
        for after in self.after:  # (q, s)
            one = mean[after, np.arange(n_q)[:, None]]  # (q, s, p)
            out = one if out is None else (np.maximum if highest else np.minimum)(out, one)
        return out

    def can_finish(self, allowed) -> np.ndarray:
        """Per (model state, automaton state) whether the last automaton state can be reached with
        the inputs ``allowed`` (model state, automaton state, input): a question about possible
        moves only, not about their probabilities."""
        ptr, idx = self.model.support()._cached_rows()
        row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
        R = np.zeros((self.model.n_states, self.n_s), bool)
        R[:, -1] = True
        while True:
            hit = np.zeros((self.n_s + 1, ptr.size - 1), bool)
            for s in self.used:
                hit[s, row[R[idx, s]]] = True
            hit[self.n_s - 1, self.pairs] = True
            new = R | (self._pick(hit, True) & allowed).any(axis=2)
            if np.array_equal(new, R):
                return R
            R = new


def prefix_probability(
    model: StochasticTransitions,
    automaton: Automaton,
    labels: CellLabels | Mapping | None = None,
    *,
    policy=None,
    tol: float = 1e-4,
    max_sweeps: int = 2000,
) -> AutomatonProbability:
    """The best guaranteed probability that a run of ``model`` is accepted by an automaton of
    :func:`prefix_automaton`, without a time limit, and the controller that reaches it.

    ``labels`` and ``policy`` as in :func:`ddma.synthesis.stochastic.automaton_probability`, and the
    result is of the same kind. Every state needs an enabled input. ``lower`` and ``upper`` are
    valid wherever the iteration stops: each stops when ten steps change no value by more than
    ``tol`` or after ``max_sweeps`` steps. That is a test of progress, not of the distance to the
    best bounds. Where nothing can be guaranteed the controller takes the input with the largest
    upper value. The largest probability that any controller guarantees is not computed, so
    ``limit`` equals ``upper``."""
    if not isinstance(model, StochasticTransitions):
        raise TypeError("needs a model with numbered inputs")
    if not _is_prefix_automaton(automaton):
        raise ValueError("the automaton has to come from prefix_automaton")
    n_q = model.n_states
    if labels is None:
        labels = {}
    if isinstance(labels, Mapping):
        masks = [np.asarray(v, bool).reshape(-1) for v in labels.values()]
        if any(m.size != n_q for m in masks):
            raise ValueError(f"a state proposition needs one value per state ({n_q})")
        inside = np.stack(masks, axis=1) if masks else np.zeros((n_q, 0), bool)
        labels = CellLabels(tuple(labels), inside, ~inside)
    if not np.asarray(model.enabled_mask, bool).any(axis=1).all():
        raise ValueError(
            "a state without an enabled input: whether a run may end there is a question of the "
            "goal; let it stay in place, or use automaton_probability"
        )
    if labels.n_cells != n_q:
        raise ValueError(f"labels have {labels.n_cells} cells, the model {n_q} states")
    _check_automaton(automaton, labels, {})
    moves, n_s = _Moves(model, automaton, labels), automaton.n_states
    if policy is not None:
        policy = np.asarray(policy)
        if policy.shape != (n_q, n_s) or not np.issubdtype(policy.dtype, np.integer):
            raise ValueError(f"policy must hold integers, shape ({n_q}, {n_s})")
        if policy.max(initial=-1) >= model.n_inputs:
            raise ValueError("policy uses an input that does not exist")

    def best(values):
        """``(value, input)`` of the controller."""
        if policy is None:
            p = values.argmax(axis=2)
            return np.take_along_axis(values, p[..., None], axis=2)[..., 0], p
        got = np.take_along_axis(values, np.maximum(policy, 0)[..., None], axis=2)[..., 0]
        return np.where(policy >= 0, got, 0.0), policy

    # where every letter ends the formula, the goal is met now
    met = np.all(moves.after == n_s - 1, axis=0)
    if policy is not None:
        met &= policy >= 0

    def iterate(V, step):
        V[:, -1] = 1.0
        old = V
        for k in range(1, max_sweeps + 1):
            V = step(V)
            V[:, -1] = V[met] = 1.0
            if k % 10 == 0:
                if np.abs(V - old).max() <= tol:
                    break
                old = V
        return V

    L = iterate(
        np.zeros((n_q, n_s)),
        lambda V: np.maximum(best(moves.next_values(V, False))[0] - _DELTA, 0.0),
    )
    every = np.ones((n_q, n_s, model.n_inputs), bool)
    if policy is not None:
        every = np.arange(model.n_inputs) == policy[..., None]
    U = iterate(
        moves.can_finish(every).astype(float),
        lambda V: np.minimum(V, best(moves.next_values(V, True))[0] + _ROUNDING),
    )
    choice = best(moves.next_values(L, False))[1]  # the inputs for which T L >= L + delta
    hopeful = best(moves.next_values(U, True))[1]
    choice = np.where(L > 0, choice, np.where(U > 0, hopeful, -1)).astype(np.int32)
    if n_s > 1:  # in the last state every input will do
        on = np.asarray(model.enabled_mask, bool)
        choice[:, -1] = np.where(on.any(axis=1), on.argmax(axis=1), -1)
    U = np.maximum(U, L)
    return AutomatonProbability(L[:, 0], U[:, 0], U[:, 0], choice, L, automaton, {})
