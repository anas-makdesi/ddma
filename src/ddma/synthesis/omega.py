"""Controller synthesis for omega-regular specifications on finite abstractions.

The specification is a **deterministic** automaton (:class:`ddma.core.Automaton`, any
Emerson-Lei acceptance: Büchi, co-Büchi, Rabin, Streett, parity, ...), whose propositions
name sets of states (labelled on cells conservatively, :func:`ddma.core.label_cells`) or sets
of inputs (exact, the input set is finite). The trace of a closed loop is the sequence of
pairs :math:`(x_t, u_t)`; its word has letters
:math:`\\sigma_t = \\{a : x_t \\in A\\} \\cup \\{b : u_t \\in B\\}`. Without input
propositions this is the word :math:`L(x_0) L(x_1) \\dots` of the Specifications page, the
same word the Baier-Katoen product reads (`baier2008principles`, Def. 4.16 and Notation
10.128); the automaton here reads letter :math:`\\sigma_t` on the step from :math:`t` to
:math:`t+1`, because it needs the input :math:`u_t`.

**Product game** (:func:`product_game`; the standard product of a game graph with a
deterministic automaton, `gradel2002automata`, Ch. 1-2; for abstractions:
`belta2017formal`, Ch. 5, Def. 5.6). Three layers of
vertices:

1. controller vertex :math:`(q, s)` (cell :math:`q`, automaton state :math:`s`, which has read
   the letters before time :math:`t`): the controller picks an input :math:`p` enabled at
   :math:`q`;
2. labelling vertex :math:`(q, s, p)` (environment): the environment picks the valuation of
   the state propositions among those the cell's conservative labels allow (a cell lying
   only partly in a set allows both values, so the environment resolves what the abstraction
   does not know), the input propositions are fixed by :math:`p`; the automaton takes its
   edge for the letter, which carries the edge's acceptance sets as colours. With no edge for
   the letter, the play goes to a vertex where the controller is blocked (it loses);
3. move vertex :math:`(q, s', p)` (environment): the environment picks a successor cell
   :math:`q'` of :math:`(q, p)`, and the play is at :math:`(q', s')`.

Player 0 wins a play iff the colours seen infinitely often satisfy the acceptance condition,
which is then the condition on the automaton run of the word. The game is solved by
:func:`ddma.synthesis.games.solve_emerson_lei`.

**Transfer to the concrete system.** When the abstraction is related to the concrete system
by a feedback refinement relation (``x`` related to the cells containing it, e.g. every
:class:`ddma.methods.symbolic.GridAbstraction`), the controller that reads a cell of the current
state (quantizer), applies the strategy's input and updates the automaton state with the
letter of the *concrete* pair solves the concrete problem from every state whose cell is
winning with the initial automaton state. Proof (elementary, written out on the Games docs
page): every concrete run under this controller is a play of the product that follows the
winning strategy, because the concrete letter is a valuation the environment may pick
(conservative labels, Specifications page; input propositions exact) and the next state's
cell is a successor cell (`reissig2017feedback`, Def. V.2 (ii)); such a play stays in the
winning region and is won, so the automaton accepts the trace. Infinite runs only: every
enabled pair keeps the state in the abstraction's domain, so a concrete trajectory never
stops. This is :class:`OmegaController`.

**Progress facts** (``progress=`` of :func:`product_game` and :func:`synthesize_omega`;
:mod:`ddma.core.goal.progress`). A fact :math:`(G_j, V_j)` says that no concrete run stays for
ever in the cells of :math:`G_j` with inputs in the input cells of :math:`V_j`. Sun, Ozay,
Wolff, Liu and Murray 2014 (`sun2014efficient`, Sec. III-C, eq. (3)) reduce synthesis on an
abstraction with progress groups to synthesis without them for the specification
:math:`\\varphi_g \\rightarrow \\varphi`, where
:math:`\\varphi_g = \\bigwedge_j \\neg\\Diamond\\Box(G_j \\wedge V_j)` is exactly what the
groups force on the runs. ddma writes this implication into the acceptance condition: every
controller edge :math:`(q, s) \\to (q, s, p)` with :math:`(q, p) \\notin G_j \\times V_j`
carries a new colour :math:`c_j`, and the game is solved for
:math:`\\mathrm{Acc} \\vee \\bigvee_j \\mathrm{Fin}(c_j)` [elementary: each step of a play
passes exactly one controller edge, so a play sees :math:`c_j` infinitely often iff its
cell-input pairs do not stay in :math:`G_j \\times V_j` from some time on]. Transfer: a
concrete run under :class:`OmegaController` is a play that follows the winning strategy (the
argument above); its pairs :math:`(q_t, p_t)` have :math:`x_t \\in X_{q_t}`,
:math:`u_t \\in U_{p_t}`, so the facts, which hold for the concrete run, give
:math:`\\mathrm{Inf}(c_j)` for every :math:`j`; the play is won, so it satisfies
:math:`\\mathrm{Acc}` and the automaton accepts the trace (theory register R-0062, new: the
concrete reading of the facts and sets of inputs as in R-0061). Facts the abstraction
contradicts are refused (:meth:`ddma.core.FiniteTransitions.check_progress`), as otherwise
the controller would win vacuously by staying in them. The extra disjuncts keep a Rabin or
parity condition a Rabin condition, so positional strategies still exist for the controller
(the solver checks this on the Zielonka tree); the transfer holds through the cells only,
so ``labels=`` (tracking controllers, R-0058) and periodic grids are refused together with
facts. The transfer needs cells that partition the domain (every ddma grid), so that the
cell the controller reads is a successor cell; for a finite system given without cells the
facts are read on its runs and the result holds for the abstraction only.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.finite_model.finite import _facts, as_finite
from ..core.goal.automata import Acceptance, Automaton
from ..core.goal.labels import CellLabels
from ..core.guarantee.abstractions import Abstraction
from ..core.guarantee.guarantees import Citation
from ..core.relation.relations import Relation
from .games import Arena, GameSolution, solve_emerson_lei

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = ["OmegaController", "ProductGame", "product_game", "synthesize_omega"]


@dataclass
class ProductGame:
    """A product game (see the module docstring). ``arena``: the game arena; ``n_cells``,
    ``n_aut``, ``n_inputs``: the factor sizes. Vertex numbering: controller vertex
    ``(q, s)`` is ``q * n_aut + s``; labelling vertex ``(q, s, p)`` is
    ``off_label + (q * n_aut + s) * n_inputs + p``; move vertex ``(q, s', p)`` is
    ``off_move + (q * n_aut + s') * n_inputs + p``; the last vertex is the blocked vertex.
    ``acceptance``: the condition player 0 must meet on the arena's colours (the
    automaton's, or with progress facts the automaton's or :math:`\\mathrm{Fin}(c_j)` for a
    fact :math:`j`, colour :math:`c_j` = ``fact_colours[j]``); ``progress``: the facts used."""

    arena: Arena
    n_cells: int
    n_aut: int
    n_inputs: int
    off_label: int
    off_move: int
    blocked: int
    acceptance: Acceptance | None = None
    progress: tuple = ()
    fact_colours: tuple = ()

    def controller_vertex(self, q, s):
        """Index of the controller vertex ``(q, s)``."""
        return np.asarray(q) * self.n_aut + np.asarray(s)


def _successors(abst, backend: str = "auto"):
    """(ptr, idx): successor cells of pair (q, p) in idx[ptr[q*P+p]:ptr[q*P+p+1]] (empty
    rows for disabled pairs): the rows of the shared finite contract
    (:meth:`ddma.core.FiniteTransitions.rows`; a union of successor boxes is read exactly
    unless the abstraction's ``successor_sets`` is ``"hull"``;
    index boxes are enumerated by the compiled kernel unless ``backend="numpy"``)."""
    return as_finite(abst).rows(backend)


def _check_automaton(aut: Automaton, labels: CellLabels | None, input_labels: Mapping):
    if not aut.is_deterministic():
        raise ValueError(
            "the automaton must be deterministic (a nondeterministic automaton is not sound for "
            "games; translate to a deterministic parity or Rabin automaton, e.g. with Spot)"
        )
    if len(aut.initial) != 1:
        raise ValueError("the automaton needs exactly one initial state")
    state_names = set(labels.names) if labels is not None else set()
    both = state_names & set(input_labels)
    if both:
        raise ValueError(f"propositions labelled both on states and inputs: {sorted(both)}")
    missing = set(aut.aps) - state_names - set(input_labels)
    if missing:
        raise ValueError(f"no labels for the propositions {sorted(missing)}")


def letter_moves(automaton: Automaton, labels: CellLabels | None, input_labels, n_q: int, n_p: int):
    """The automaton's moves on the letters a cell and an input allow: ``(cell_class,
    input_class, moves)``. Cells (inputs) with the same knowledge of the propositions share a
    class number; ``moves[ci, ii, s]`` lists ``(next state, colour bits)`` for every valuation
    the conservative labels leave open (next state -1: no edge, the word is rejected)."""
    st_props = [a for a in automaton.aps if a not in input_labels]
    in_props = [a for a in automaton.aps if a in input_labels]
    # knowledge per cell: 1 true, 0 false, -1 unknown
    if st_props:
        cols = [labels.names.index(a) for a in st_props]
        know = np.where(labels.inside[:, cols], 1, np.where(labels.outside[:, cols], 0, -1)).astype(
            np.int8
        )
    else:
        know = np.zeros((n_q, 0), np.int8)
    cls_cell, cell_class = np.unique(know, axis=0, return_inverse=True)
    inp = (
        np.stack([input_labels[a] for a in in_props], axis=1)
        if in_props
        else np.zeros((n_p, 0), bool)
    )
    cls_inp, inp_class = np.unique(inp, axis=0, return_inverse=True)
    moves = {}
    step_cache: dict = {}
    for ci, kv in enumerate(cls_cell):
        unknown = [j for j, v in enumerate(kv) if v < 0]
        base = {st_props[j] for j, v in enumerate(kv) if v == 1}
        for ii, iv in enumerate(cls_inp):
            ibase = {in_props[j] for j, v in enumerate(iv) if v}
            for s in range(automaton.n_states):
                out = set()
                for bits in itertools.product((False, True), repeat=len(unknown)):
                    val = base | ibase | {st_props[unknown[j]] for j, b in enumerate(bits) if b}
                    key = (s, frozenset(val))
                    if key not in step_cache:
                        step_cache[key] = automaton.step(s, val)
                    es = step_cache[key]
                    if not es:
                        out.add((-1, 0))
                    for e in es:
                        out.add((e.dst[0], sum(1 << a for a in e.acc)))
                moves[ci, ii, s] = sorted(out)
    return np.asarray(cell_class).reshape(-1), np.asarray(inp_class).reshape(-1), moves


def product_game(
    abst,
    automaton: Automaton,
    labels: CellLabels | None,
    input_labels=None,
    backend="auto",
    progress=(),
) -> ProductGame:
    """Product of a finite abstraction and a deterministic automaton (module docstring).

    ``abst``: any finite abstraction that offers the shared contract
    (:func:`ddma.core.as_finite`: a :class:`ddma.core.FiniteTransitions`, a grid
    abstraction, a lattice model, or an object with ``enabled`` (n_cells, n_inputs) and
    ``successor_cells(q, p)``). ``labels``: conservative cell labels
    for the automaton's state propositions (:func:`ddma.core.label_cells`; may hold more
    propositions than the automaton uses). ``input_labels``: mapping name -> bool array
    (n_inputs,), the input propositions. ``backend``: "auto", "cpp" or "numpy" (how successor
    boxes are listed; the game is the same)."""
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    if backend == "cpp" and _core is None:
        raise RuntimeError("compiled kernel ddma._core is not installed")
    input_labels = {k: np.asarray(v, bool).reshape(-1) for k, v in (input_labels or {}).items()}
    _check_automaton(automaton, labels, input_labels)
    T = as_finite(abst)
    enabled = np.asarray(T.enabled_mask, bool)
    n_q, n_p = enabled.shape
    facts = _facts(progress)
    if facts and getattr(abst, "periodic", ()):
        raise ValueError(
            "progress facts on periodic grids: the cell of a state is read modulo the period, "
            "so a concrete run is not a play of the cells as R-0062 needs"
        )
    # fact colours come after every set an automaton edge may carry (colours are 64 bits)
    first_fact_colour = max([automaton.n_sets - 1, *automaton.acceptance.sets()], default=-1) + 1
    if facts and first_fact_colour + len(facts) > 64:
        raise ValueError(
            f"the automaton declares {automaton.n_sets} acceptance sets: no room for "
            f"{len(facts)} progress-fact colours among 64"
        )
    if facts and len(automaton.acceptance.sets()) + len(facts) > 20:
        raise ValueError(
            "at most 20 acceptance sets and progress facts together (the Zielonka tree of "
            "the condition is enumerated)"
        )
    for j, f in enumerate(facts):
        T.check_progress(f, j, backend=backend)  # also checks the sizes
    fact_colours = tuple(first_fact_colour + j for j in range(len(facts)))
    if labels is not None and labels.n_cells != n_q:
        raise ValueError(f"labels have {labels.n_cells} cells, the abstraction {n_q}")
    n_s = automaton.n_states
    for k, v in input_labels.items():
        if v.size != n_p:
            raise ValueError(f"input proposition {k!r} needs one value per input ({n_p})")
    cell_class, inp_class, moves = letter_moves(automaton, labels, input_labels, n_q, n_p)
    n_inp_class = int(inp_class.max(initial=0)) + 1

    n_ctrl = n_q * n_s
    off_label = n_ctrl
    off_move = off_label + n_ctrl * n_p
    blocked = off_move + n_ctrl * n_p
    n_v = blocked + 1
    owner = np.ones(n_v, np.int8)
    owner[:n_ctrl] = 0
    owner[blocked] = 0  # blocked controller: no out-edge, loses

    src, dst, col = [], [], []
    # layer 1: controller picks an enabled input
    qq, pp = np.nonzero(enabled)
    # with progress facts: colour c_j on the pairs outside G_j x V_j (module docstring)
    pair_col = np.zeros(qq.size, np.uint64)
    for f, cj in zip(facts, fact_colours):
        outside = ~(f.states[qq] & f.inputs[pp])
        pair_col[outside] |= np.uint64(1) << np.uint64(cj)
    for s in range(n_s):
        c = qq * n_s + s
        src.append(c)
        dst.append(off_label + c * n_p + pp)
        col.append(pair_col.copy())
    # layer 2: environment resolves unknown labels; automaton edge
    lab_q, lab_p = qq, pp  # labelling vertices exist for enabled pairs only
    for s in range(n_s):
        keys_c = cell_class[lab_q]
        keys_i = inp_class[lab_p]
        # group by (cell class, input class)
        combo = keys_c * n_inp_class + keys_i
        for k in np.unique(combo):
            sel = combo == k
            ci, ii = divmod(int(k), n_inp_class)
            v_lab = off_label + (lab_q[sel] * n_s + s) * n_p + lab_p[sel]
            for s2, cbits in moves[ci, ii, s]:
                src.append(v_lab)
                if s2 < 0:
                    dst.append(np.full(v_lab.size, blocked))
                else:
                    dst.append(off_move + (lab_q[sel] * n_s + s2) * n_p + lab_p[sel])
                col.append(np.full(v_lab.size, cbits, np.uint64))
    # layer 3: environment picks a successor cell
    ptr, idx = T.rows(backend)
    pair = qq * n_p + pp
    lens = ptr[pair + 1] - ptr[pair]
    rep_q = np.repeat(qq, lens)
    rep_p = np.repeat(pp, lens)
    # rows of disabled pairs are empty, so the rows of the enabled pairs, in order, are idx
    succ = np.asarray(idx, np.int64)
    for s in range(n_s):
        src.append(off_move + (rep_q * n_s + s) * n_p + rep_p)
        dst.append(succ * n_s + s)
        col.append(np.zeros(succ.size, np.uint64))
    # an enabled pair without successor cells models nothing: the controller loses there
    empty = pair[lens == 0]
    if empty.size:
        eq, ep = np.divmod(empty, n_p)
        for s in range(n_s):
            src.append(off_move + (eq * n_s + s) * n_p + ep)
            dst.append(np.full(empty.size, blocked))
            col.append(np.zeros(empty.size, np.uint64))
    arena = Arena(
        owner,
        np.concatenate(src) if src else np.zeros(0, np.int64),
        np.concatenate(dst) if dst else np.zeros(0, np.int64),
        np.concatenate(col) if col else np.zeros(0, np.uint64),
    )
    acc = automaton.acceptance
    for cj in fact_colours:
        acc = Acceptance("or", (acc, Acceptance("Fin", set=cj)))
    return ProductGame(arena, n_q, n_s, n_p, off_label, off_move, blocked, acc, facts, fact_colours)


_OWN_LABELS = (
    "labels given by the caller: the controller has to follow an abstract state "
    "(ddma.core.tracking_controller gives it and its guarantee)"
)


@dataclass
class OmegaController:
    """Controller with automaton memory from :func:`synthesize_omega`.

    ``winning`` (n_cells, n_aut): controller vertices won by the controller. ``input``
    (n_cells, n_aut): the abstract input of the positional strategy (-1 outside ``winning``).
    ``automaton``, ``input_labels``, ``state_sets``: what the memory update reads.
    ``solution``: the game solution (both regions, the Zielonka tree). ``progress``: the
    progress facts the controller relies on (its guarantee rests on them: conditional for a
    declared fact; R-0062).

    ``abstraction``: the model the game was solved on. ``carries``: whether the goal holds on
    the real system (a :class:`ddma.core.CarryOver`; None when the model states no relation).
    ``guarantee``: the :class:`ddma.core.Guarantee` of the controller on the real system, or
    None, then ``no_guarantee`` says why. ``own_labels``: the caller gave the labels of the
    abstract states, so nothing is known about reading cells."""

    winning: np.ndarray
    input: np.ndarray
    automaton: Automaton
    input_labels: dict
    state_sets: dict
    solution: GameSolution
    progress: tuple = ()
    abstraction: Any = None
    carries: Any = None
    guarantee: Any = None
    no_guarantee: str = ""
    own_labels: bool = False

    def transfer(self, record=None) -> tuple:
        """``(answer, guarantee, reason)``: what the controller is worth on the real system of
        ``record`` (a :class:`ddma.core.Abstraction` of the same model; default its own), see
        :func:`ddma.core.cell_controller_guarantee`."""
        from ..core.relation.goals import carry_over, cell_controller_guarantee

        if self.own_labels:
            if record is None:
                relation = getattr(self.abstraction, "relation", None)
                record = relation() if callable(relation) else relation
            if not isinstance(record, (Relation, Abstraction)):
                return None, None, _OWN_LABELS
            answer = carry_over(self.automaton, record, "control", inputs=self.goal_inputs())
            return answer, None, _OWN_LABELS
        note = (
            "controller with the automaton's state as memory, from every state whose cell is won "
            "with the initial memory; it reads the cell of the state and the letter of the real "
            "state (every run of the closed loop is a play that follows the winning strategy: "
            "argument on the Games page [elementary]); the runs of the closed loop never end"
        )
        return cell_controller_guarantee(
            self.automaton, "automaton", self.abstraction, record,
            inputs=self.goal_inputs(),
            sources=(Citation("gradel2002automata", "Ch. 1-2 (product with the automaton)"),),
            assumptions=self.assumptions(),
            results=("R-0062",) if self.progress else (),
            note=note,
        )  # fmt: skip

    def goal_inputs(self) -> tuple:
        """The propositions of the goal that speak of inputs."""
        return tuple(a for a in self.input_labels if a in self.automaton.aps)

    def assumptions(self) -> tuple:
        """The progress facts as :class:`ddma.core.Assumption` records (empty without
        facts); every one with ``certified = False`` makes the guarantee conditional."""
        from ..core.goal.progress import progress_assumptions

        return progress_assumptions(self.progress)

    @property
    def initial_state(self) -> int:
        """The automaton's initial state (the controller's initial memory)."""
        return int(self.automaton.initial[0][0])

    def winning_cells(self) -> np.ndarray:
        """Cells from which the controller wins with the initial memory."""
        return self.winning[:, self.initial_state].copy()

    def valuation(self, x, p: int) -> frozenset:
        """The letter of the concrete pair (state ``x``, abstract input ``p``): the state
        propositions whose set contains ``x`` and the input propositions true at ``p``."""
        x = np.asarray(x, float)
        if getattr(self.abstraction, "periodic", ()):  # as the cell is read
            x = np.asarray(self.abstraction.wrap(x), float).reshape(-1)
        out = {a for a, A in self.state_sets.items() if bool(np.all(A.contains(x)))}
        out |= {a for a, v in self.input_labels.items() if v[p]}
        return frozenset(a for a in out if a in self.automaton.aps)

    def next_memory(self, s: int, x, p: int) -> int:
        """Automaton state after reading the letter of ``(x, p)`` from state ``s``."""
        es = self.automaton.step(s, self.valuation(x, p))
        if not es:
            raise RuntimeError("the automaton has no edge for this letter (specification violated)")
        return int(es[0].dst[0])


def synthesize_omega(
    abst,
    automaton: Automaton,
    propositions: Mapping,
    input_labels=None,
    backend: str = "auto",
    labels: CellLabels | None = None,
    progress=(),
    model_only: bool = False,
) -> OmegaController:
    """Solve the product game of ``abst`` and the deterministic ``automaton``.

    ``propositions``: name -> set of states (anything :func:`ddma.core.label_cells`
    accepts, e.g. :class:`ddma.core.Box`); ``input_labels``: name -> bool array over the
    abstract inputs. Returns an :class:`OmegaController`; its ``input`` is a positional
    strategy of the product (cell, automaton state) -> input, which exists when the
    acceptance condition allows positional strategies for the controller (e.g. Rabin,
    parity, Büchi; :mod:`ddma.synthesis.games`), else ``ValueError``. ``backend``: "auto" (compiled
    kernel if installed), "cpp" or "numpy"; the result is the same.

    ``labels``: conservative labels of the abstract states computed by the caller (a
    :class:`ddma.core.CellLabels`), for a finite model without a cell partition ``X``, e.g.
    :func:`ddma.core.label_balls` on a lattice model; the concrete controller is then
    :func:`ddma.core.tracking_controller` (theory register R-0058). ``propositions`` still
    names the sets, which :meth:`OmegaController.valuation` reads at concrete states.

    ``progress``: progress facts (:mod:`ddma.core.goal.progress`) assumed of every concrete run;
    the game is solved for "the automaton accepts, or some fact is broken" (module
    docstring; after `sun2014efficient`, Sec. III-C; R-0062, new). They transfer through
    the cells only, so they cannot be combined with ``labels``.

    **What the controller is worth.** When ``abst`` states its relation to a real system
    (``as_abstraction()``), the goal has to carry over through it (:mod:`ddma.core.relation.goals`);
    otherwise :class:`ddma.core.GoalRefused` is raised before the game is solved, with the
    reasons. ``model_only=True`` solves the game anyway, for the model only. The result's
    ``guarantee`` speaks of the real system; it is None, with the reason in ``no_guarantee``,
    when no relation is stated or more than the cell has to be known at run time."""
    from ..core.goal.labels import label_cells
    from ..core.relation.goals import GoalRefused

    progress = _facts(progress)
    if progress and labels is not None:
        raise ValueError(
            "progress facts transfer only through the cells of a feedback refinement "
            "relation (R-0062), not through the labels of a tracking controller"
        )

    input_labels = {k: np.asarray(v, bool).reshape(-1) for k, v in (input_labels or {}).items()}
    names = [a for a in automaton.aps if a not in input_labels]
    own_labels = labels is not None
    if labels is None:
        labels = label_cells(abst.X, dict(propositions), names=names) if names else None
    else:
        missing = [a for a in names if a not in labels.names or a not in propositions]
        if missing:
            raise ValueError(f"labels and propositions must name {sorted(missing)}")
    out = OmegaController(
        None, None, automaton, input_labels, {a: propositions[a] for a in names}, None, progress,
        abst, own_labels=own_labels,
    )  # fmt: skip
    if model_only:
        out.no_guarantee = "solved for the model only (model_only=True)"
    else:
        out.carries, out.guarantee, out.no_guarantee = out.transfer()
    if out.carries is not None and not out.carries:
        raise GoalRefused(out.carries)
    game = product_game(abst, automaton, labels, input_labels, backend=backend, progress=progress)
    sol = solve_emerson_lei(game.arena, game.acceptance, backend=backend)
    if sol.strategy is None:
        raise ValueError(
            "the acceptance condition needs memory beyond the automaton for the controller; "
            "use a deterministic parity or Rabin automaton"
        )
    n_ctrl = game.n_cells * game.n_aut
    win = sol.win0[:n_ctrl].reshape(game.n_cells, game.n_aut)
    e = sol.strategy[:n_ctrl]
    inp = np.full(n_ctrl, -1, np.int64)
    ok = e >= 0
    inp[ok] = (game.arena.dst[e[ok]] - game.off_label) % game.n_inputs
    out.winning, out.input, out.solution = win, inp.reshape(game.n_cells, game.n_aut), sol
    return out
