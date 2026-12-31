"""My goal, given the promises of others, and whether they can always keep them (R-0355).

"If the other car opens its gap, I merge" can be satisfied in two ways: by merging, or by never
letting the gap open. A solver finds both. :func:`win_with_promises` therefore asks a second
question for every promise: **can its owner keep it, whatever I do?** It solves again with the roles
swapped: the owner's inputs are the input, and everything the others may do within their limits,
mine included, is the disturbance (:class:`ddma.core.Players`).

For finite games the requirement is published: an assumption must be realizable for the environment
(`chatterjee2008environment`, Sec. 3, condition (1)), implementable by the other player alone
(`anand2023computing`, Def. 3). On the real system each of the two answers holds by itself through
its own abstraction, and the two controllers may run at the same time [elementary; R-0355].

There are three answers for a state, and **"not proven" is not "can be blocked"**:

- *can keep it*: a controller of the owner is found and proven for the real system;
- *blocked under my controller*: while the controller found for me is used, no run of the model
  keeps the promise. The model has every run of the real system, so the owner can't keep it there
  either. Another controller of mine may still leave it possible, or none may: a start can be
  hopeless for the promise whatever I do;
- *not proven*: neither. The grid may be too coarse.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite import as_finite
from ..core.finite_model.rectangular import RectangularPartition
from ..core.goal.automata import Automaton
from ..core.goal.labels import CellLabels, box_tests, label_cells
from ..core.goal.promised_goals import PromisedGoal, goal_given_promises
from ..core.guarantee.guarantees import Citation, Guarantee, SatisfiedWithPromises
from ..core.system.players import Players
from ..core.system.timedomain import time_scope
from .emptiness import accepting_states
from .omega import OmegaController, letter_moves, synthesize_omega

__all__ = ["PromisesAnswer", "win_with_promises"]

SOURCES = (
    Citation("reissig2017feedback", "Thm. VI.3, once per player"),
    Citation("chatterjee2008environment", "Sec. 3, condition (1)"),
    Citation("anand2023computing", "Def. 3"),
)


def _bits(colours, n: int) -> np.ndarray:
    c = np.asarray(colours, np.uint64)[:, None]
    return (c >> np.arange(n, dtype=np.uint64)) & np.uint64(1) > 0


def _live_states(A: Automaton) -> np.ndarray:
    """The states from which some word is still accepted."""
    edges = [e for e in A.edges if any(e.guard.evaluate(v) for v in A._valuations())]
    colours = np.array([[s in e.acc for s in range(A.n_sets)] for e in edges], bool)
    return accepting_states(
        A.n_states,
        [e.src for e in edges],
        [e.dst[0] for e in edges],
        colours.reshape(len(edges), A.n_sets),
        A.acceptance,
    )


def _closed_loop(abst, c: OmegaController):
    """``(n, src, dst, colours)``: the runs of the model under controller ``c`` from its winning
    pairs; node ``(q, s)`` is ``q * n_aut + s``."""
    A = c.automaton
    names = [a for a in A.aps if a not in c.input_labels]
    labels = label_cells(abst.X, c.state_sets, names=names) if names else None
    ptr, idx = as_finite(abst).rows()
    n_q, n_s = c.winning.shape
    n_p = as_finite(abst).enabled_mask.shape[1]
    cell_class, input_class, moves = letter_moves(A, labels, c.input_labels, n_q, n_p)
    src, dst, col = [], [], []
    for s in range(n_s):
        q = np.flatnonzero(c.winning[:, s])
        p = c.input[q, s]
        kind = np.stack([cell_class[q], input_class[p]], axis=1)
        for ci, ii in np.unique(kind, axis=0):
            sel = (kind[:, 0] == ci) & (kind[:, 1] == ii)
            pair = q[sel] * n_p + p[sel]
            count = ptr[pair + 1] - ptr[pair]
            first = np.repeat(ptr[pair] - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
            to = np.asarray(idx, np.int64)[first + np.arange(count.sum())]
            at = np.repeat(q[sel] * n_s + s, count)
            for s2, colours in moves[ci, ii, s]:
                if s2 < 0:  # a run the winning controller has excluded
                    raise AssertionError("a winning pair allows a letter without an edge")
                src.append(at)
                dst.append(to * n_s + s2)
                col.append(np.full(to.size, colours, np.uint64))
    if not src:
        return n_q * n_s, np.zeros(0, int), np.zeros(0, int), np.zeros((0, A.n_sets), bool)
    return n_q * n_s, np.concatenate(src), np.concatenate(dst), _bits(np.concatenate(col), A.n_sets)


@dataclass(eq=False)
class PromisesAnswer:
    """What :func:`win_with_promises` found.

    - ``player``: whose goal it is; ``controller``: its controller, an
      :class:`~ddma.synthesis.omega.OmegaController` on ``abstraction`` that reaches the goal if all
      promises are kept.
    - ``keepers``: player name -> the controller with which this player keeps its promise whatever
      the others do, on ``keeper_abstractions[name]``. A real opponent need not use it: it
      shows that the promise *can* be kept.
    - ``players``: who decides what, with the limits that everything here rests on.
    - ``goal``: the joined goal of ``controller``.
    - ``guarantee``: the :class:`~ddma.core.Guarantee` for the real system from the states of
      :meth:`contains`, or None; then ``no_guarantee`` says why."""

    player: str
    controller: OmegaController
    abstraction: object
    keepers: dict
    keeper_abstractions: dict
    players: Players
    goal: PromisedGoal
    guarantee: Guarantee | None = None
    no_guarantee: str = ""
    _runs: tuple | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ at given states
    @staticmethod
    def _won(abst, cells, x) -> np.ndarray:
        q = np.asarray(abst.cell_of(np.atleast_2d(np.asarray(x, float))))
        return (q >= 0) & cells[np.maximum(q, 0)]

    def goal_if_promised(self, x) -> np.ndarray:
        """Per state (rows of ``x``): the player reaches its goal if the promises are kept."""
        return self._won(self.abstraction, self.controller.winning_cells(), x)

    def can_keep(self, name: str, x) -> np.ndarray:
        """Per state: player ``name`` can keep its promise from here, at the start of a run,
        whatever the others do. False means *not proven*, not that it can be blocked."""
        return self._won(self.keeper_abstractions[name], self.keepers[name].winning_cells(), x)

    def contains(self, x) -> np.ndarray:
        """Per state: both are proven, the goal if the promises are kept, and that every promise can
        be kept."""
        out = self.goal_if_promised(x)
        for name in self.keepers:
            out = out & self.can_keep(name, x)
        return out

    # ------------------------------------------------------------------ on the player's own cells
    def keepable_cells(self, name: str) -> np.ndarray:
        """The cells of ``abstraction`` in which every state is one of :meth:`can_keep`. When the
        two grids differ, a cell counts if all cells of the other grid that touch it do. If only the
        other grid is periodic in a coordinate, the last cells there never count, because their end
        is read as the first cell of the other grid."""
        mine, theirs = self.abstraction.X, self.keeper_abstractions[name].X
        round_axes = set(getattr(self.keeper_abstractions[name], "periodic", ()))
        round_axes -= set(getattr(self.abstraction, "periodic", ()))
        won = self.keepers[name].winning_cells()
        if not round_axes and (theirs is mine or _same_grid(mine, theirs)):
            return won
        if not hasattr(theirs, "closed_cells"):
            raise ValueError("the cells of the keeper form no grid: ask can_keep(name, x)")
        lo, hi = mine.cell_boxes(np.arange(mine.n_cells))
        covered = np.all((lo >= theirs.lo) & (hi <= theirs.hi), axis=1)
        for i in round_axes:
            covered &= hi[:, i] < theirs.hi[i]
        first, last = theirs.closed_cells(lo, hi)
        grid = won.reshape(theirs.shape)
        for q in np.flatnonzero(covered):
            box = tuple(slice(a, b + 1) for a, b in zip(first[q], last[q]))
            covered[q] = bool(grid[box].all())
        return covered

    def proven_cells(self) -> np.ndarray:
        """The cells of ``abstraction`` in which every state is one of :meth:`contains`."""
        out = self.controller.winning_cells()
        for name in self.keepers:
            out = out & self.keepable_cells(name)
        return out

    def blocked_cells(self, name: str) -> np.ndarray:
        """The winning cells from which ``name`` can't keep its promise while ``controller`` is
        used, whatever ``name`` does. This is proven, but it does not say that ``controller`` is
        the reason: from some starts the promise may be hopeless under every controller. It counts
        the whole run, also what happens after the goal is reached."""
        return self._impossible(self.goal.promises[list(self.keepers).index(name)])

    def hollow_cells(self) -> np.ndarray:
        """The winning cells from which ``controller`` never reaches the goal, whatever the others
        do: it wins only because a promise gets broken. Also found when each promise could be kept
        alone, but never all of them together."""
        return self._impossible(self.goal.goal)

    def _impossible(self, condition) -> np.ndarray:
        """Winning cells without a run of the model under ``controller`` that meets
        ``condition``."""
        c = self.controller
        if self._runs is None:
            self._runs = _closed_loop(self.abstraction, c)
        some = accepting_states(*self._runs, condition).reshape(c.winning.shape)
        return c.winning_cells() & ~some[:, c.initial_state]

    # ------------------------------------------------------------------ during the run
    def can_always_keep(self, name: str) -> bool:
        """Whether player ``name`` can still keep its promise from **every** state of its grid at
        every moment of a run, whatever happened before, **unless it is broken already**. If so, a
        promise that could be kept at the start and gets broken was broken by its owner's moves,
        never by the others. A promise can be broken at the start by nobody's move, so ask
        :meth:`can_keep` for the start as well. False means that this is not proven."""
        c, abst = self.keepers[name], self.keeper_abstractions[name]
        A = c.automaton
        names = list(A.aps)
        labels = _labels_as_read(abst.X, c.state_sets, names) if names else None
        n_q, n_s = c.winning.shape
        cell_class, _, moves = letter_moves(A, labels, {}, n_q, 1)
        live = _live_states(A)
        for s in np.flatnonzero(live & _reached(A)):
            for ci in np.unique(cell_class):
                if any(s2 >= 0 and live[s2] for s2, _ in moves[ci, 0, s]):
                    if not c.winning[cell_class == ci, s].all():
                        return False
        return True

    # ------------------------------------------------------------------ in words
    def in_words(self, among=None) -> str:
        """The answer in plain words, counted over the cells of ``abstraction``, or over the cells
        ``among`` (a mask, for example the possible starts)."""
        n_q = self.abstraction.X.n_cells
        among = np.ones(n_q, bool) if among is None else np.asarray(among, bool).reshape(n_q)
        total = int(among.sum())
        won = self.controller.winning_cells() & among

        def share(mask):
            return f"{int(mask.sum())} of {total} cells ({100 * mask.sum() / max(total, 1):.1f} %)"

        kept = " and ".join(f"{p} keeps its promise" for p in self.keepers)
        out = [f"{self.player} reaches the goal from {share(won)} if {kept}."]
        if not won.any():
            out.append("So nothing is said here about the promises: ask can_keep(name, x).")
        hollow = self.hollow_cells() & won
        if hollow.any():
            out.append(
                f"From {share(hollow)} this controller never reaches the goal: it wins only "
                "because a promise gets broken."
            )
        for name in self.keepers if won.any() else ():
            can = self.keepable_cells(name) & won
            if can.sum() == won.sum():
                text = f"{name} can keep its promise from all of them, whatever the others do."
            else:
                text = f"That {name} can keep its promise is proven from {share(can)}."
                blocked = self.blocked_cells(name) & won & ~can
                rest = won & ~can & ~blocked
                if blocked.any():
                    text += f" From {share(blocked)} it can't be kept while {self.player} uses "
                    text += "this controller; whether another one would leave it possible is open."
                if rest.any():
                    text += f" Not proven either way: {share(rest)}. That does not mean that the "
                    text += "promise can be blocked; a finer grid may prove it."
            out.append(text)
        limits = "; ".join(
            f"{p}: {B.lo.tolist()} to {B.hi.tolist()}" for p, B in self.players.limits.items()
        )
        out.append(f"Proven for both: {share(self.proven_cells() & among)}.")
        out.append(f"All of this holds as long as the inputs stay within the limits ({limits}).")
        if self.guarantee is None:
            out.append(f"About the models only: {self.no_guarantee}.")
        return "\n".join(out)


def _labels_as_read(X, sets, names):
    """Labels of the states that are *read* as a cell. A state on the border between two cells of a
    rectangular grid is read as the upper one, so the upper face belongs to a cell only at the end
    of the grid: the largest number below it closes the cell."""
    if not isinstance(X, RectangularPartition):
        return label_cells(X, sets, names=names)
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    hi = np.where(hi < X.hi, np.nextafter(hi, lo), hi)
    tests = [box_tests(sets[a], lo, hi) for a in names]
    return CellLabels(
        tuple(names),
        np.stack([inside for inside, _ in tests], axis=1),
        np.stack([~meets for _, meets in tests], axis=1),
    )


def _reached(A: Automaton) -> np.ndarray:
    seen, todo = {A.initial[0][0]}, [A.initial[0][0]]
    for s in todo:
        for e in A.out_edges(s):
            if e.dst[0] not in seen:
                seen.add(e.dst[0])
                todo.append(e.dst[0])
    return np.isin(np.arange(A.n_states), list(seen))


def _same_grid(a, b) -> bool:
    ea, eb = getattr(a, "edges", None), getattr(b, "edges", None)
    return (
        ea is not None
        and eb is not None
        and len(ea) == len(eb)
        and all(np.array_equal(x, y) for x, y in zip(ea, eb))
    )


def _check_view(players: Players, name: str, abst) -> None:
    """``abst`` is an abstraction of the view of ``name`` and uses inputs within its limits only."""
    record = abst.as_abstraction() if callable(getattr(abst, "as_abstraction", None)) else None
    if record is None or record.concrete is not players.view(name):
        raise ValueError(
            f"the abstraction of {name!r} is not one of this player's view: build it with "
            f"system=players.view({name!r}), so that all of them speak about the same system"
        )
    U, B = abst.U, players.limits[name]
    if hasattr(U, "points"):
        lo = hi = U.points
    else:
        lo, hi = U.cell_boxes(np.arange(U.n_cells))
    if np.any(lo < B.lo) or np.any(hi > B.hi):
        raise ValueError(
            f"the abstraction of {name!r} uses inputs beyond the limits of this player "
            f"({B.lo.tolist()} to {B.hi.tolist()}), which the others count on"
        )


def win_with_promises(
    players: Players,
    player: str,
    abstraction,
    goal: Automaton,
    promises: Mapping,
    propositions: Mapping,
    *,
    always: Automaton | None = None,
    input_labels: Mapping | None = None,
    name: str = "goal given the promises",
) -> PromisesAnswer:
    """Reach ``goal`` if the others keep their promises, and check that they always can.

    - ``players``: who decides which input, and the limits; ``player``: whose goal it is.
    - ``abstraction``: a grid abstraction of ``players.view(player)``, for example from
      :func:`~ddma.methods.symbolic.build_box_abstraction` with ``players.box_image(player)`` and
      ``system=players.view(player)``.
    - ``goal``: a deterministic automaton, owed if all promises are kept. ``always``: one that is
      owed in any case, for example "no crash".
    - ``promises``: player name -> ``(abstraction of this player's view, deterministic automaton)``.
      The grids may differ. A promise speaks about states, not about inputs.
    - ``propositions``: name -> set of states, for all automata. ``input_labels``: name -> bool
      array over the inputs of ``abstraction``, for ``goal`` and ``always`` only.

    Every player measures the whole state, and each side may assume that the others see its move
    first: both problems take the worst case.

    Returns a :class:`PromisesAnswer`. It never refuses a goal that is won by blocking; it shows it:
    :meth:`~PromisesAnswer.contains` is the part where the promises can be kept as well."""
    if not isinstance(players, Players):
        raise TypeError("players must be a ddma.core.Players")
    promises = {str(p): v for p, v in promises.items()}
    if player in promises:
        raise ValueError(f"{player!r} cannot promise something to itself")
    _check_view(players, player, abstraction)
    for p, (abst, A) in promises.items():
        _check_view(players, p, abst)
        about_inputs = set(A.aps) - set(propositions)
        if about_inputs:
            raise ValueError(
                f"the promise of {p!r} uses {sorted(about_inputs)}, which are no sets of states"
            )
    if set(input_labels or {}) & set(propositions):
        raise ValueError("a proposition names either states or inputs")
    joined = goal_given_promises([A for _, A in promises.values()], goal, always)
    mine = synthesize_omega(abstraction, joined.automaton, propositions, input_labels)
    keepers = {p: synthesize_omega(abst, A, propositions) for p, (abst, A) in promises.items()}
    out = PromisesAnswer(
        player,
        mine,
        abstraction,
        keepers,
        {p: a for p, (a, _) in promises.items()},
        players,
        joined,
    )
    for p, c in {player: mine, **keepers}.items():
        if c.guarantee is None:
            out.no_guarantee = f"nothing is known about the controller of {p}: {c.no_guarantee}"
            return out
    out.guarantee = Guarantee(
        SatisfiedWithPromises(
            name,
            player,
            tuple(promises),
            {p: (B.lo.tolist(), B.hi.tolist()) for p, B in players.limits.items()},
        ),
        sources=SOURCES,
        depends_on=(mine.guarantee, *(c.guarantee for c in keepers.values())),
        results=("R-0355",),
        time_scope=time_scope(players.system),
        note="from the states of contains(x); every player measures the whole state exactly",
    )
    return out
