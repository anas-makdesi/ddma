"""Splitting the cells that keep a temporal goal undecided (Dutreix and Coogan 2021, #31, M4.8).

Question: from which states does a random system without a choice of input meet an
:math:`\\omega`-regular goal :math:`\\Psi` with a probability of at least (at most) :math:`p`? The
method of `dutreix2021specification` answers in rounds:

1. An interval Markov chain on the cells of a partition: a lower and an upper bound on the
   probability of each move (Sec. IV; :func:`ddma.core.interval_abstraction`).
2. The smallest and the largest probability of :math:`\\Psi` over all chains inside the bounds, per
   cell (Sec. V, Thm. 2; :func:`ddma.synthesis.random_goals.automaton_bounds`). A cell is
   answered *yes* or *no* when both numbers are on the same side of :math:`p`; otherwise it is
   *undecided*.
3. While the undecided cells fill more than a given share of the domain, the cells that keep the
   two numbers apart are split and the rounds go on (Sec. VI; :func:`split_scores`, Alg. 3).

The answers are about the real system at every round, whatever cells are split (``R-0096``,
items 4 and 10): the choice of the cells only decides how fast the undecided part shrinks.

**Scores.** Follow the chain of the most helpful adversary from each undecided cell. A path with
probability :math:`P` that ends in a state :math:`z` adds :math:`P \\cdot (\\overline p(z) -
\\underline p(z))` to the cell of :math:`z`; it is not followed beyond a probability ``path_stop``,
and never comes back to a state it has already visited. If the adversary can bring the run from
:math:`z` for certain into a set where it circles for ever, although another adversary can avoid
that, the amount goes instead to the cells of this set with a move that can be switched off
(lower bound 0): these can break the set.

Three points are ddma's reading. The word of a run starts with the label of its first state; the
text of the source (Sec. III, Def. 7) skips this label, but its Fig. 7 is only obtained with it. The
source does not print the value of ``path_stop``. And its Alg. 3
ends a path at every state that can be brought for certain into such a set, also when the set itself
can never be broken (a violated safety goal stays violated). There is then no cell to give the
amount to; ddma treats such a state like any other one on the way and goes on.

**Beyond the source.** ``keep=True`` keeps for every cell the better of the bounds of all rounds,
since a split can make a bound worse (Sec. VI of the source says so); with ``keep=False`` each round
stands alone, as in the source. The dynamics need not be mixed monotone and the noise need not be
symmetric: any system that offers bounds on its landing probabilities will do.

Not covered: choosing inputs (the source has none; its follow-up `dutreix2022abstraction` does).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from ..core import (
    Abstraction,
    AdaptiveBoxPartition,
    Citation,
    Guarantee,
    LandingRanges,
    interval_abstraction,
    refinement_map,
)
from ..core.goal.automata import Automaton
from ..core.guarantee.builders import Scope
from ..synthesis.random_goals import AutomatonBounds, _state_labels, automaton_bounds
from ..synthesis.stochastic import extreme_runs

__all__ = ["GoalAnswer", "Round", "answer_goal", "split_scores"]

SOURCE = "dutreix2021specification"
SCOPE = Scope(disturbance="bounded", random_noise="any", needs=(LandingRanges,))

_PATHS = 20_000  # paths followed at once
#: per comparison: is the cell answered yes, is it answered no, from (lower, upper, p)
_ANSWERS = {
    ">=": lambda lo, up, p: (lo >= p, up < p),
    ">": lambda lo, up, p: (lo > p, up <= p),
    "<=": lambda lo, up, p: (up <= p, lo > p),
    "<": lambda lo, up, p: (up < p, lo >= p),
}


# ------------------------------------------------------------------ which cells to split
def _path_mass(chain, starts, ends, path_stop: float) -> np.ndarray:
    """Per state the total probability of the paths of ``chain`` from ``starts`` that end there:
    paths without a repeated state, not followed out of ``ends`` (a mask) and dropped when their
    probability is below ``path_stop``."""
    ptr, idx, prob = chain
    mass = np.zeros(ptr.size - 1)
    todo = [(np.asarray(starts)[:, None], np.ones(len(starts)))]
    while todo:
        path, p = todo.pop()
        if len(p) > _PATHS:
            half = len(p) // 2
            todo += [(path[:half], p[:half]), (path[half:], p[half:])]
            continue
        last = path[:, -1]
        np.add.at(mass, last, p)
        go = np.flatnonzero(~ends[last])
        size = ptr[last[go] + 1] - ptr[last[go]]
        row = np.repeat(go, size)
        e = np.repeat(ptr[last[go]] - (np.cumsum(size) - size), size) + np.arange(row.size)
        q = p[row] * prob[e]
        keep = (q >= path_stop) & (q > 0)
        row, to, q = row[keep], idx[e[keep]], q[keep]
        new = np.all(path[row] != to[:, None], axis=1)
        if new.any():
            todo.append((np.column_stack([path[row[new]], to[new]]), q[new]))
    return mass


def split_scores(
    abstraction: Abstraction, automaton: Automaton, sets: Mapping, undecided, *,
    path_stop: float = 0.01,
) -> np.ndarray:  # fmt: skip
    """How much each cell keeps the two bounds of the ``undecided`` cells (a mask) apart
    (`dutreix2021specification`, Alg. 3; module docstring). 0: splitting it does not help, as far
    as this rule can see.

    ``abstraction``: an interval model with one input. ``automaton`` and ``sets`` as in
    :func:`ddma.synthesis.random_goals.automaton_bounds`. In ddma a cell that lies only partly in
    a set counts as one whose moves can be switched off; the source has no such cells."""
    if not 0.0 < path_stop < 1.0:
        raise ValueError("path_stop must lie between 0 and 1")
    model, labels = abstraction.abstract.stochastic_transitions(), _state_labels(abstraction, sets)
    if model.n_inputs != 1:
        raise NotImplementedError("the rule is for a system without a choice of input")
    runs = extreme_runs(model, automaton, labels)
    n_q, n_s = runs.lower.shape
    K = n_q - 1
    undecided = np.asarray(undecided, bool)
    if undecided.shape != (K,):
        raise ValueError(f"undecided must hold {K} booleans, one per cell")
    # a set that no adversary can break or leave needs no splitting; its basin is on the way to it
    breakable = [
        c for c in runs.sets if np.any((runs.lower < 1 if c.wins else runs.upper > 0) & c.members)
    ]
    in_basin = np.zeros((n_q, n_s), bool)
    for c in breakable:
        in_basin |= c.basin
    mass = _path_mass(
        runs.best, np.flatnonzero(undecided) * n_s, in_basin.ravel(), path_stop
    ).reshape(n_q, n_s)
    amount = mass * (runs.upper - runs.lower)  # 0 where every adversary gives the same end
    ptr, _, low, up = model.table()
    row = np.repeat(np.arange(n_q), np.diff(ptr))
    loose = np.zeros(n_q, bool)
    loose[row[(low == 0) & (up > 0)]] = True
    loose |= ~np.all(labels.inside | labels.outside, axis=1)
    score = np.where(in_basin, 0.0, amount).sum(axis=1)
    for c in breakable:
        # the pairs where the run stops form one set; leave out those where it stops for certain
        part = c.members if c.wins else c.members & (runs.upper > 0)
        score += np.where(loose, amount[c.basin].sum() * part.sum(axis=1), 0.0)
    return score[:K]


# ------------------------------------------------------------------ the rounds
@dataclass(frozen=True)
class Round:
    """One round: number of ``cells``, volume share ``undecided`` of the undecided cells, and how
    many cells were ``split`` after it."""

    cells: int
    undecided: float
    split: int


@dataclass(frozen=True, eq=False)
class GoalAnswer:
    """What :func:`answer_goal` returns, per cell of ``partition``.

    - ``lower``, ``upper``: bounds on the probability of the goal from every state of the cell;
    - ``yes``, ``no`` (masks): the answers. ``undecided``: neither;
    - ``finished``: whether the undecided share is at most ``stop``;
    - ``rounds``: the history (:class:`Round`);
    - ``last``: the bounds of the last round alone, with the abstraction behind them;
    - ``guarantee``: what ``lower`` and ``upper`` claim about the system."""

    partition: AdaptiveBoxPartition
    lower: np.ndarray
    upper: np.ndarray
    yes: np.ndarray
    no: np.ndarray
    finished: bool
    rounds: tuple
    last: AutomatonBounds
    guarantee: Guarantee

    @property
    def undecided(self) -> np.ndarray:
        """The cells without an answer."""
        return ~(self.yes | self.no)

    def at(self, x) -> np.ndarray:
        """The answer at each row of ``x``: 1 yes, 0 no, -1 undecided or outside the partition."""
        x = np.atleast_2d(np.asarray(x, float))
        inside = np.all((x >= self.partition.lo) & (x <= self.partition.hi), axis=1)
        q = self.partition.index_of(np.where(inside[:, None], x, self.partition.lo))
        return np.where(inside, np.where(self.yes, 1, np.where(self.no, 0, -1))[q], -1)


def _volume_share(partition, mask) -> float:
    lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
    volume = np.prod((hi - lo) / (partition.hi - partition.lo), axis=1)
    return float(volume[mask].sum())


def _halve(partition, mask):
    """Cut the cells of ``mask`` in two across their longest edge (the first of several)."""
    q = np.flatnonzero(mask)
    lo, hi = partition.cell_boxes(q)
    edge = hi - lo
    # edges that differ only by rounding count as equal
    axis = np.argmax(edge >= edge.max(axis=1, keepdims=True) * (1 - 1e-9), axis=1)
    for a in np.unique(axis):  # a split renumbers the cells: find them again by their centres
        middle = (lo + hi)[axis == a] / 2
        partition = partition.split(partition.index_of(middle), axes=[int(a)])
    return partition


def answer_goal(
    system, partition, inputs, automaton: Automaton, sets: Mapping, compare: str, p: float, *,
    stop: float = 0.1, share: float = 0.1, path_stop: float = 0.01, choose: str = "paths",
    max_rounds: int = 20, max_cells: int = 10_000, keep: bool = True,
) -> GoalAnswer:  # fmt: skip
    """From which states is the probability of the goal ``compare`` :math:`p`? Cells are split
    until the undecided ones fill at most the share ``stop`` of the domain
    (`dutreix2021specification`, Sec. VI; module docstring).

    - ``system``: a random system that offers :class:`~ddma.core.LandingRanges`; ``inputs``: a
      partition of its inputs with one cell. For a system without inputs give it one that has no
      effect;
    - ``partition``: the first cells, a :class:`~ddma.core.RectangularPartition` or an
      :class:`~ddma.core.AdaptiveBoxPartition`;
    - ``automaton``: a deterministic automaton of the goal; ``sets``: its propositions. A mask over
      the cells of ``partition`` says exactly which first cells belong to the set, and their parts
      inherit it; a set such as a :class:`~ddma.core.Box` is compared with the cells of every round;
    - ``compare``: ``">="``, ``">"``, ``"<="`` or ``"<"``;
    - ``share``: a cell is split when its score is above this share of the highest one;
    - ``path_stop``: :func:`split_scores`;
    - ``choose``: ``"paths"`` splits by these scores; ``"undecided"`` splits every undecided
      cell, the authors' earlier rule, with which the source compares;
    - ``keep``: use for every cell the better bounds of all rounds.

    It also ends after ``max_rounds`` splits, before a round with more than ``max_cells`` cells,
    or when no cell has a positive score; ``finished`` is then False. The answers found are right in
    any case. Goals and labels are read as everywhere in ddma: the word of a run starts with the
    label of its first state. The noise must be known, not given by samples."""
    if compare not in _ANSWERS:
        raise ValueError(f"compare must be one of {', '.join(_ANSWERS)}")
    if not 0.0 <= p <= 1.0 or not 0.0 <= stop < 1.0 or not 0.0 <= share < 1.0:
        raise ValueError("p must lie in [0, 1], stop and share in [0, 1)")
    if choose not in ("paths", "undecided"):
        raise ValueError('choose must be "paths" or "undecided"')
    if inputs.n_cells != 1:
        raise NotImplementedError("the method is for a system without a choice of input")
    SCOPE.require(system)
    cells = (
        partition
        if isinstance(partition, AdaptiveBoxPartition)
        else AdaptiveBoxPartition(partition)
    )
    masks = {}
    for name, A in sets.items():
        if isinstance(A, np.ndarray):
            if A.dtype != bool or A.shape != (cells.n_cells,):
                raise ValueError(f"the mask {name!r} must hold one boolean per first cell")
            masks[name] = A
    model, history, claims = None, [], []
    lower, upper = np.zeros(cells.n_cells), np.ones(cells.n_cells)
    while True:
        model = interval_abstraction(system, cells, inputs, previous=model)
        now = {name: np.append(masks[name], False) if name in masks else A
               for name, A in sets.items()}  # fmt: skip
        bounds = automaton_bounds(model, automaton, now, specification=f"goal {compare} {p}")
        claims.append(bounds.guarantee)
        lo, up = bounds.lower[:-1], bounds.upper[:-1]
        lower, upper = (np.maximum(lower, lo), np.minimum(upper, up)) if keep else (lo, up)
        yes, no = _ANSWERS[compare](lower, upper, p)
        undecided = ~(yes | no)
        open_share, chosen = _volume_share(cells, undecided), np.zeros(cells.n_cells, bool)
        finished = open_share <= stop
        if not finished and len(history) < max_rounds:
            chosen = undecided
            if choose == "paths":
                score = split_scores(model, automaton, now, undecided, path_stop=path_stop)
                chosen = score > share * score.max()
            if cells.n_cells + chosen.sum() > max_cells:
                chosen = np.zeros(cells.n_cells, bool)
        history.append(Round(cells.n_cells, open_share, int(chosen.sum())))
        if not chosen.any():
            break
        finer = _halve(cells, chosen)
        old = refinement_map(finer, cells)
        masks = {name: A[old] for name, A in masks.items()}
        lower, upper, cells = lower[old], upper[old], finer
    guarantee = replace(
        bounds.guarantee,
        sources=(*bounds.guarantee.sources, Citation(SOURCE, "Thm. 2 and Sec. VI")),
        depends_on=tuple(claims[:-1]) + bounds.guarantee.depends_on
        if keep
        else bounds.guarantee.depends_on,
    )
    return GoalAnswer(cells, lower, upper, yes, no, finished, tuple(history), bounds, guarantee)
