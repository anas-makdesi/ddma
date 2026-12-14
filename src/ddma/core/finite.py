"""Finite transition systems: the one contract that all synthesis on finite abstractions uses.

A finite abstraction is, for synthesis, nothing but numbered states :math:`Q = \\{0, \\dots,
|Q| - 1\\}`, numbered inputs :math:`P = \\{0, \\dots, |P| - 1\\}` and the transition map
:math:`\\Delta(q, p) \\subseteq Q` (a finite transition system: `tabuada2009verification`,
Def. 1.1 restricted to finite state and input sets, without initial states, outputs and
output map; Concepts page, Transition system). :class:`FiniteTransitions` is that contract.
It knows nothing about what a state *is*: cells of any shape and size (boxes of a uniform or
non-uniform grid, refined trees, polytopes, images of boxes in another coordinate frame),
lattice points, regions of a PWA system, or states with modes and counters. Cell geometry,
coordinate frames, order cones and labels live in the partition and labelling layers, which
map state numbers to sets; nothing here assumes boxes, axis alignment or an orthant order.

**Convention** (`tabuada2009verification`, Sec. 1.1, the set :math:`U(x)` below Def. 1.1;
Concepts page): an input is enabled at :math:`q` iff :math:`\\Delta(q, p) \\ne \\emptyset`, so
:math:`\\operatorname{enab}(q) = \\{p : \\Delta(q, p) \\ne \\emptyset\\}`. Every
implementation keeps it: an enabled pair has at least one successor and a disabled pair has
none.

**Operators.** All fixed points are built on one pair-level operator,
:meth:`FiniteTransitions.all_in`: ``good[q, p]`` iff :math:`p \\in \\operatorname{enab}(q)`
and :math:`\\Delta(q, p) \\subseteq W`. Its projection :meth:`FiniteTransitions.pre`,
:math:`\\mathrm{Pre}(Z) = \\{q : \\exists p \\in \\operatorname{enab}(q),\\
\\Delta(q, p) \\subseteq Z\\}`, is the set inside the safety operator :math:`F_W` and the
reachability operator :math:`G_W` (there :math:`W` is the specification set; ddma calls
the set the controllable predecessor;
`tabuada2009verification`, Sec. 6.2, text after Def. 6.4, and Sec. 6.3, text after
Def. 6.9, both with ":math:`\\emptyset \\ne \\mathrm{Post}_u(x) \\subseteq Z`"; the
same set in `reissig2017feedback`, Sec. IX-A, inside its generalized Büchi fixed point).
:meth:`FiniteTransitions.safety` and :meth:`FiniteTransitions.reach_avoid` give the default
(textbook) fixed points; subclasses may compute the same sets faster (index boxes with
summed-area tables, the compiled kernel, linear-time attractors, lazy scans), never
different ones.

**Set solvers.** A form need not hold a table. Every fixed point is defined by the
operator; a form with ``explicit = False`` is asked only for the operator on the rows of
chosen states (:meth:`~FiniteTransitions.all_in_rows`, :meth:`~FiniteTransitions.all_in_among`),
while explicit forms may compute the same sets faster (the linear-time worklist with
counters reads the table and its reverse). Such a form gets the round-by-round reach-avoid
iteration (:meth:`~FiniteTransitions.reach_avoid_rounds`), which evaluates in each round
only the pairs of states not yet decided. Safety, reach-avoid, generalized Büchi and
finite-horizon safety therefore run on any form, including transitions computed on demand
(:class:`LazyIndexBoxTransitions`, :class:`OnDemandTransitions`): besides the basic contract
(:attr:`~FiniteTransitions.n_states`, :attr:`~FiniteTransitions.n_inputs`,
:meth:`~FiniteTransitions.successors`) a form only has to answer the operator on state
indices with dense masks, whatever it stores inside (a decision-diagram form would still
convert its answers to masks; a solver working on symbolic sets end to end is open). The
results hold dense (|Q|, |P|) tables of allowed inputs. The product game with an automaton
(:mod:`ddma.synthesis.omega`) still lists the transitions (:meth:`~FiniteTransitions.rows`,
which every form offers, slowly for on-demand forms).

**Forms.** The explicit table (compressed rows, :class:`ExplicitTransitions`) is one form;
:class:`DeterministicTransitions` (one successor per pair), :class:`IndexBoxTransitions`
(successors are boxes, or unions of boxes, of a product index grid: a fast path, not a
requirement), :class:`LazyIndexBoxTransitions` (index-box successors computed on demand)
and :class:`OnDemandTransitions` (any successor function, evaluated when asked) are others.
A symbolic form (sets as BDDs, implicit or learned transition maps) is a subclass that
implements :meth:`~FiniteTransitions.successors` and :meth:`~FiniteTransitions.all_in_rows`
(or :meth:`~FiniteTransitions.all_in`) and sets ``explicit = False``.

**Room left for later** (not used by any solver yet):

- ``kind``: how :math:`\\Delta(q, p)` is read; ``"nondeterministic"`` here. A stochastic
  finite system (a set of distributions on :math:`Q` per pair, with interval MDPs as a
  special case) is a sibling with its own kind, whose support rows are these rows; the
  qualitative solvers here then apply to its support, quantitative ones are its own. A
  random player beside the controller and the opponent gets its own predecessor operator
  in that sibling; the solvers here ask only for the operator, not for two players.
- ``progress``: facts of the form "under these inputs the system cannot stay in this set of
  states for ever" that a solver may add as fairness assumptions; empty here.

The class structure, the forms and the room left are a software design (new; no published
source); the operators and fixed points are the cited ones.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .capability import has
from .dynamics import FiniteDynamics

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "DeterministicTransitions",
    "ExplicitTransitions",
    "FiniteTransitions",
    "IndexBoxTransitions",
    "LazyIndexBoxTransitions",
    "OnDemandTransitions",
    "ReachResult",
    "SafetyResult",
    "as_finite",
]

_CHUNK = 2_000_000  # state-input pairs per vectorized block (bounds temporary memory)


@dataclass(frozen=True)
class SafetyResult:
    """Result of a safety fixed point: ``winning`` (|Q|,) the maximal controlled invariant
    subset, ``allowed`` (|Q|, |P|) the pairs with :math:`q` winning and every successor
    winning (``None`` when computed on demand, :class:`LazyIndexBoxTransitions`),
    ``iterations`` the rounds of the operator (``None`` when the algorithm has no rounds in
    this sense)."""

    winning: np.ndarray
    allowed: Optional[np.ndarray]
    iterations: Optional[int] = None


@dataclass(frozen=True)
class ReachResult:
    """Result of a reach-avoid fixed point: ``winning`` (|Q|,), ``value`` (|Q|,) the
    worst-case number of steps to the target under the controller of ``allowed`` (inf
    outside ``winning``), ``allowed`` (|Q|, |P|) the inputs whose
    successors all have a smaller value, ``iterations`` the rounds (``None`` if not
    counted). With progress facts, ``value`` is the round in which a state was won (a
    rank, not a number of steps: a fact bounds no time), ``group[q]`` the index of the
    fact by which ``q`` was won (-1: by the plain operator or in the target), and a state
    won by fact ``j`` allows the inputs of the fact whose successors all have a smaller
    value or the same value and group ``j``; ``progress`` holds the facts used."""

    winning: np.ndarray
    value: np.ndarray
    allowed: np.ndarray
    iterations: Optional[int] = None
    group: Optional[np.ndarray] = None
    progress: tuple = ()


def _use_cpp(backend: str) -> bool:
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    if backend == "cpp" and _core is None:
        raise RuntimeError("compiled kernel ddma._core is not installed")
    return backend != "numpy" and _core is not None


def _mask(W, n: int, name: str = "W") -> np.ndarray:
    W = np.asarray(W, dtype=bool).ravel()
    if W.size != n:
        raise ValueError(f"{name} must have one entry per state ({n}), got {W.size}")
    return W


def _facts(progress) -> tuple:
    """Progress facts as a tuple (a single fact, a sequence of facts, or None)."""
    if progress is None:
        return ()
    if hasattr(progress, "states") and hasattr(progress, "inputs"):
        return (progress,)
    return tuple(progress)


def _gather_csr(ptr, ids, rows):
    """Concatenated entries ``ids[ptr[r]:ptr[r+1]]`` of the given rows."""
    starts, ends = ptr[rows], ptr[rows + 1]
    lens = ends - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return ids[np.arange(total) + offs]


class FiniteTransitions:
    """The finite-transition-system contract (module docstring): states ``0..n_states-1``,
    inputs ``0..n_inputs-1`` and :math:`\\Delta(q, p)`.

    A subclass implements :attr:`n_states`, :attr:`n_inputs`, :attr:`enabled_mask` and
    :meth:`successors`; everything else has a default built on them and may be overridden
    by a faster computation of the same result. It offers the core capability
    :class:`~ddma.core.FiniteDynamics` (:meth:`enabled`, :meth:`successors`)."""

    #: how a transition set is read (``"nondeterministic"``; see the module docstring)
    kind = "nondeterministic"
    #: False for forms that do not hold the whole table (computed on demand, symbolic)
    explicit = True
    #: progress facts known for this form (module docstring); solvers use facts only when
    #: they are passed to them (``progress=``), never implicitly
    progress: tuple = ()

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: finite dynamics."""
        return (FiniteDynamics,)

    @property
    def n_states(self) -> int:  # pragma: no cover - abstract
        """:math:`|Q|`."""
        raise NotImplementedError

    @property
    def n_inputs(self) -> int:  # pragma: no cover - abstract
        """:math:`|P|`."""
        raise NotImplementedError

    @property
    def enabled_mask(self) -> np.ndarray:  # pragma: no cover - abstract
        """(|Q|, |P|) bool: :math:`p \\in \\operatorname{enab}(q)`."""
        raise NotImplementedError

    def successors(self, q: int, p: int) -> np.ndarray:  # pragma: no cover - abstract
        """:math:`\\Delta(q, p)`: distinct state indices (empty iff ``p`` is not enabled)."""
        raise NotImplementedError

    def enabled(self, q) -> np.ndarray:
        """:math:`\\operatorname{enab}(q)`: the enabled inputs at ``q``."""
        return np.flatnonzero(self.enabled_mask[int(q)])

    def rows(self, backend: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """``(ptr, idx)``: all transitions in compressed rows, pair ``(q, p)`` being row
        ``q * n_inputs + p`` (empty for a disabled pair), each row as :meth:`successors`
        gives it. ``backend`` lets a subclass use the compiled kernel."""
        en = np.asarray(self.enabled_mask, bool)
        n_p = self.n_inputs
        rows, lens = [], np.zeros(en.size, np.int64)
        for q, p in zip(*np.nonzero(en)):
            s = np.asarray(self.successors(int(q), int(p)), np.int64)
            rows.append(s)
            lens[q * n_p + p] = s.size
        ptr = np.concatenate([[0], np.cumsum(lens)])
        idx = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
        return ptr, idx

    def n_transitions(self) -> int:
        """Number of transitions :math:`\\sum_{q, p} |\\Delta(q, p)|`."""
        return int(self.rows()[0][-1])

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """(|Q|, |P|) bool: ``p`` enabled at ``q`` and :math:`\\Delta(q, p) \\subseteq W`
        (``W`` a boolean mask over the states). A form with ``explicit = False`` that
        implements :meth:`all_in_rows` is asked for every state's rows (no table is listed);
        otherwise the rows are listed once and cached."""
        W = _mask(W, self.n_states)
        if not self.explicit and type(self).all_in_rows is not FiniteTransitions.all_in_rows:
            return self.all_in_rows(np.arange(self.n_states), W, backend)
        ptr, idx = self._cached_rows()
        out = np.concatenate([[0], np.cumsum(~W[idx], dtype=np.int64)])
        n_bad = (out[ptr[1:]] - out[ptr[:-1]]).reshape(self.n_states, self.n_inputs)
        return np.asarray(self.enabled_mask, bool) & (n_bad == 0)

    def all_in_row(self, q: int, W, cache: Optional[dict] = None) -> np.ndarray:
        """Row ``q`` of :meth:`all_in`. ``cache``: a dict owned by the caller, used for one
        fixed ``W`` only, in which a subclass may keep work between calls."""
        return self.all_in(W)[int(q)]

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """(len(states), |P|): the rows of :meth:`all_in` for the given state indices. The
        default takes them from :meth:`all_in`; a form that does not hold its table
        evaluates only the pairs of these states."""
        states = np.asarray(states, np.intp).ravel()
        return self.all_in(W, backend)[states]

    def all_in_among(self, among, W, backend: str = "auto") -> np.ndarray:
        """(|Q|, |P|): the rows of :meth:`all_in` for the states of the mask ``among``,
        False elsewhere. Explicit forms take them from :meth:`all_in` (their fast paths);
        other forms evaluate the pairs of those states only (:meth:`all_in_rows`)."""
        among = _mask(among, self.n_states, "among")
        if self.explicit:
            return self.all_in(W, backend) & among[:, None]
        out = np.zeros((self.n_states, self.n_inputs), dtype=bool)
        rows = np.flatnonzero(among)
        if rows.size:
            out[rows] = self.all_in_rows(rows, W, backend)
        return out

    def pre(self, Z, among=None, backend: str = "auto") -> np.ndarray:
        """(|Q|,) bool, the controllable predecessor :math:`\\mathrm{Pre}(Z) = \\{q :
        \\exists p \\in \\operatorname{enab}(q),\\ \\Delta(q, p) \\subseteq Z\\}`, the set
        inside the operators :math:`F_W` and :math:`G_W` of `tabuada2009verification`,
        Sec. 6.2-6.3 (there :math:`W` is the specification set; the name "controllable
        predecessor" is ddma's). ``among``: optional mask; only those states are tested
        (the others are False)."""
        if among is None:
            return self.all_in(Z, backend).any(axis=1)
        return self.all_in_among(among, Z, backend).any(axis=1)

    def _cached_rows(self):
        r = self.__dict__.get("_rows")
        if r is None:
            ptr, idx = self.rows()
            r = (np.asarray(ptr, np.int64), np.asarray(idx, np.int64))
            self.__dict__["_rows"] = r
        return r

    def reverse_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """``(cptr, pair_of)``: the enabled pairs listing each state (compressed rows over
        states; pair ``q * n_inputs + p``), cached."""
        r = self.__dict__.get("_rev")
        if r is None:
            en = np.asarray(self.enabled_mask, bool).ravel()
            ptr, succ = self._cached_rows()
            rows = np.repeat(np.arange(en.size), np.diff(ptr))
            keep = en[rows]
            by_cell = np.argsort(succ[keep], kind="stable")
            pair_of = rows[keep][by_cell]
            cptr = np.zeros(self.n_states + 1, np.int64)
            np.add.at(cptr, succ[keep] + 1, 1)
            r = (np.cumsum(cptr), pair_of)
            self.__dict__["_rev"] = r
        return r

    def validate(self) -> None:
        """Check the convention enabled iff successors (raises ``ValueError``)."""
        ptr, _ = self._cached_rows()
        nonempty = (np.diff(ptr) > 0).reshape(self.n_states, self.n_inputs)
        en = np.asarray(self.enabled_mask, bool)
        if np.any(en & ~nonempty):
            q, p = np.argwhere(en & ~nonempty)[0]
            raise ValueError(f"pair ({q}, {p}) is enabled but has no successor")
        if np.any(~en & nonempty):
            q, p = np.argwhere(~en & nonempty)[0]
            raise ValueError(f"pair ({q}, {p}) is disabled but has successors")

    # ------------------------------------------------------------------ fixed points
    def safety(
        self,
        safe,
        fixed: Optional[np.ndarray] = None,
        max_iter: int = 100_000,
        backend: str = "auto",
    ) -> SafetyResult:
        """Maximal controlled invariant subset of ``safe``: the maximal fixed point of
        :math:`F_W(Z) = \\{q \\in Z \\cap W : \\exists p \\in \\operatorname{enab}(q),\\
        \\Delta(q, p) \\subseteq Z\\}` with :math:`W` = ``safe`` (`tabuada2009verification`,
        Thm. 6.6, which iterates from the whole state set; ddma iterates from :math:`W`,
        which gives the same limit because :math:`F_W(Q) \\subseteq W` [elementary]).
        ``fixed``: states the caller knows to lie in the result, kept without testing (ddma's
        shortcut; the result is unchanged only if the caller is right).
        ``iterations`` counts applications of :math:`F_W`, the last one being the one that
        changes nothing."""
        W = _mask(safe, self.n_states, "safe").copy()
        it = 0
        for _ in range(max_iter):
            it += 1
            if self.explicit:
                keep = self.all_in(W, backend).any(axis=1)
            else:  # on demand: evaluate only the pairs of the states still in the set
                keep = np.zeros_like(W)
                rows = np.flatnonzero(W if fixed is None else W & ~fixed)
                keep[rows] = self.all_in_rows(rows, W, backend).any(axis=1)
            if fixed is not None:
                keep |= fixed
            new = W & keep
            if np.array_equal(new, W):
                break
            W = new
        else:
            raise RuntimeError("safety fixed point did not converge")
        allowed = np.zeros((self.n_states, self.n_inputs), dtype=bool)
        rows = np.flatnonzero(W)
        allowed[rows] = self.all_in_rows(rows, W, backend)
        return SafetyResult(W, allowed, it)

    def reach_avoid(
        self, target, avoid=None, max_iter: int = 100_000, backend: str = "auto", progress=()
    ) -> ReachResult:
        """States from which ``target`` is reached while ``avoid`` is never entered: the
        least fixed point of :math:`G(Z) = (T \\setminus A) \\cup \\{q \\notin A : \\exists p
        \\in \\operatorname{enab}(q),\\ \\Delta(q, p) \\subseteq Z\\}` (target :math:`T`,
        avoid :math:`A`), ddma's reach-avoid variant [elementary] of :math:`G_W` of
        `tabuada2009verification`, Thm. 6.10, which has no avoid set. ``value[q] = k`` iff
        :math:`q \\in G^{k+1}(\\emptyset) \\setminus G^k(\\emptyset)` (targets have value 0); the
        allowed inputs are those whose successors all have a smaller value, as in the
        source's controller (6.2), so ``value`` is the worst-case number of steps under it.

        ``progress``: progress facts (:class:`ddma.core.ProgressFact`; default none, also
        when the form's ``progress`` slot holds facts); when there are any,
        :meth:`reach_avoid_progress` solves the game under them.

        Linear-time worklist form (cf. `gradel2002automata`, Ch. 2, attractor with counters,
        adapted to state-input pairs):
        every enabled pair keeps the number of its successors outside the reach set; when
        states enter the set in round k, only the pairs listing them are updated, and a pair
        whose count drops to zero wins its state in round k + 1. Rounds, values and allowed
        inputs are those of the round-by-round iteration."""
        facts = _facts(progress)
        if facts:
            return self.reach_avoid_progress(target, avoid, facts, max_iter, backend)
        if not self.explicit:
            return self.reach_avoid_rounds(target, avoid, max_iter, backend)
        target = _mask(target, self.n_states, "target")
        avoid = np.zeros_like(target) if avoid is None else _mask(avoid, self.n_states, "avoid")
        en2 = np.asarray(self.enabled_mask, bool)
        R = target & ~avoid
        value = np.where(R, 0.0, np.inf)
        allowed = np.zeros(en2.shape, dtype=bool)
        undecided = ~R & ~avoid & en2.any(axis=1)
        n_p = self.n_inputs
        en = en2.ravel()
        ptr, succ = self._cached_rows()
        cptr, pair_of = self.reverse_rows()
        count = np.bincount(
            np.repeat(np.arange(en.size), np.diff(ptr)), weights=~R[succ], minlength=en.size
        ).astype(np.int64)
        count[~en] = -1
        owner = np.arange(en.size) // n_p
        cand = np.flatnonzero(count == 0)
        rounds = 0
        for k in range(1, max_iter + 1):
            rounds = k
            cand = cand[undecided[owner[cand]]]
            if cand.size == 0:
                break
            won = np.zeros(self.n_states, bool)
            won[owner[cand]] = True
            allowed.reshape(-1)[cand] = True
            new = np.flatnonzero(won)
            value[new] = k
            R[new] = True
            undecided[new] = False
            hit = _gather_csr(cptr, pair_of, new)
            if hit.size == 0:
                cand = hit
                continue
            np.subtract.at(count, hit, 1)
            cand = np.unique(hit[count[hit] == 0])
        else:
            raise RuntimeError("reach-avoid fixed point did not converge")
        return ReachResult(R, value, allowed, rounds)

    def reach_avoid_rounds(
        self, target, avoid=None, max_iter: int = 100_000, backend: str = "auto"
    ) -> ReachResult:
        """The same sets, values and allowed inputs as :meth:`reach_avoid`, by the textbook
        round-by-round iteration :math:`Z_{k+1} = G(Z_k)` written with the operator only: in
        round :math:`k` the states not yet decided (outside :math:`Z_k` and the avoid set)
        get their rows of :meth:`all_in` for :math:`W = Z_k` (:meth:`all_in_rows`); those with
        a good input enter with value :math:`k`. States without an enabled input are dropped
        after the first round (one extra evaluation with :math:`W = Q`). It needs
        no table and no reversed table, so it is the reach-avoid solver of forms with
        ``explicit = False``; each round costs one evaluation of the pairs of the undecided
        states."""
        target = _mask(target, self.n_states, "target")
        avoid = np.zeros_like(target) if avoid is None else _mask(avoid, self.n_states, "avoid")
        R = target & ~avoid
        value = np.where(R, 0.0, np.inf)
        allowed = np.zeros((self.n_states, self.n_inputs), dtype=bool)
        undecided = np.flatnonzero(~R & ~avoid)
        if undecided.size:  # states with no enabled input never win
            alive = self.all_in_rows(undecided, np.ones(self.n_states, bool), backend)
            undecided = undecided[alive.any(axis=1)]
        rounds = 0
        for k in range(1, max_iter + 1):
            rounds = k
            if undecided.size == 0:
                break
            good = self.all_in_rows(undecided, R, backend)
            won = good.any(axis=1)
            if not won.any():
                break
            new = undecided[won]
            allowed[new] = good[won]
            value[new] = k
            R[new] = True
            undecided = undecided[~won]
        else:
            raise RuntimeError("reach-avoid fixed point did not converge")
        return ReachResult(R, value, allowed, rounds)

    def progress_set(self, fact, Z, avoid=None, backend: str = "auto"):
        """``(Y, good)`` for a progress fact :math:`(G, V)` and a set :math:`Z`: the greatest
        fixed point :math:`Y = \\nu Y.\\ (G \\setminus (A \\cup Z)) \\cap
        \\mathrm{Pre}_V(Y \\cup Z)`, with :math:`\\mathrm{Pre}_V` the controllable predecessor
        restricted to the inputs of :math:`V` and :math:`A` the avoid set, and ``good``
        (|Q|, |P|) the inputs of :math:`V` whose successors all lie in :math:`Y \\cup Z`
        (rows of :math:`Y` only). From :math:`Y`, these inputs keep the run in
        :math:`Y \\cup Z`; under the fact it cannot stay in :math:`Y \\subseteq G` for ever,
        so it enters :math:`Z` (adapted from the inner closure of Sun et al. 2014,
        Algorithm 1, which is stated for one action; ddma's greatest-fixed-point form for a
        set of inputs: R-0061, new)."""
        Z = _mask(Z, self.n_states, "Z")
        A = np.zeros_like(Z) if avoid is None else _mask(avoid, self.n_states, "avoid")
        fact.check_sizes(self.n_states, self.n_inputs)
        V = fact.inputs
        Y = fact.states & ~A & ~Z
        while True:
            good = self.all_in_among(Y, Y | Z, backend) & V[None, :]
            Yn = Y & good.any(axis=1)
            if np.array_equal(Yn, Y):
                return Y, good & Y[:, None]
            Y = Yn

    def check_progress(self, fact, index: int = 0, backend: str = "auto") -> None:
        """Raise ``ValueError`` when a progress fact :math:`(G, V)` contradicts the
        abstraction: when some nonempty :math:`S \\subseteq G` has, at each of its states, an
        input of :math:`V` whose successors all lie in :math:`S` (the greatest such set is
        :meth:`progress_set` with :math:`Z = \\emptyset`). Every concrete run from a cell of
        :math:`S` under those inputs then stays in :math:`X_S` for ever (each successor lies
        in a successor cell), so the fact cannot hold unless those cells hold no state
        [elementary; the condition generalises the well-formedness of Sun et al. 2014,
        Def. 2, to sets of inputs: for one action enabled on all of :math:`G`, as in their
        systems, the two conditions are equivalent]. Without this check such a fact would
        let the solver win those states vacuously."""
        fact.check_sizes(self.n_states, self.n_inputs)
        S, _ = self.progress_set(fact, np.zeros(self.n_states, bool), None, backend)
        if S.any():
            raise ValueError(
                f"progress fact {index} contradicts the abstraction: from {int(S.sum())} of "
                f"its states (e.g. state {int(np.flatnonzero(S)[0])}) inputs of the fact keep "
                "every successor inside its states for ever"
            )

    def reach_avoid_progress(
        self, target, avoid, progress, max_iter: int = 100_000, backend: str = "auto"
    ) -> ReachResult:
        """Reach-avoid under progress facts (:mod:`ddma.core.progress`): the states from
        which the controller reaches ``target`` without entering ``avoid`` on every run of
        the abstraction that satisfies every fact :math:`(G_j, V_j)` (no run stays in
        :math:`G_j` for ever using only inputs of :math:`V_j`).

        Rounds from :math:`Z_0 = T \\setminus A`: round :math:`k` adds the states of
        :math:`\\mathrm{Pre}(Z_{k-1}) \\setminus A` not yet won, if there are any; otherwise
        the set :math:`Y` of the first fact (in the given order) for which
        :meth:`progress_set` is nonempty. Every round adds states won in one way only, so a
        run under the allowed inputs keeps or lowers its round number, and keeps it only by
        staying in one :math:`Y \\subseteq G_j` with inputs of :math:`V_j`, which the fact
        excludes; it therefore reaches the target (soundness, R-0061, new, reviewed; the
        construction is adapted from Sun, Ozay, Wolff, Liu and Murray 2014, Algorithm 1 and
        Thm. 1, for single actions, which add both kinds of states in one pass). The
        iteration stops when no step adds a state, which is the least fixed point of the
        monotone map :math:`Z \\mapsto Z \\cup ((\\mathrm{Pre}(Z) \\cup \\bigcup_j Y_j(Z))
        \\setminus A)` (R-0061 (d): :math:`Z \\cup Y_j(Z)` equals :math:`Z` united with the
        greatest fixed point without the ":math:`\\setminus Z`", which is monotone in
        :math:`Z`; every step adds part of the map's image and the iteration stops only at
        its fixed point). The result is also complete: when every fact passes the check, it is
        exactly the set of states from which the controller wins the game in which plays
        that break a fact count as won (R-0061 (f), new, reviewed). Without
        facts it is :meth:`reach_avoid_rounds`. ``value`` is the round number (a rank, not a
        number of steps); ``group`` says which fact won each state."""
        facts = _facts(progress)
        checked = self.__dict__.setdefault("_checked_facts", {})
        for j, f in enumerate(facts):
            if checked.get(id(f)) is not f:  # facts are immutable: check each once per form
                self.check_progress(f, j, backend)
                checked[id(f)] = f
        target = _mask(target, self.n_states, "target")
        avoid = np.zeros_like(target) if avoid is None else _mask(avoid, self.n_states, "avoid")
        R = target & ~avoid
        value = np.where(R, 0.0, np.inf)
        group = np.full(self.n_states, -1, np.int64)
        allowed = np.zeros((self.n_states, self.n_inputs), dtype=bool)
        rounds = 0
        for k in range(1, max_iter + 1):
            rounds = k
            und = ~R & ~avoid
            if not und.any():
                break
            good = self.all_in_among(und, R, backend)
            won = good.any(axis=1)
            if won.any():
                allowed[won] = good[won]
                value[won] = k
                R |= won
                continue
            for j, f in enumerate(facts):
                Y, g = self.progress_set(f, R, avoid, backend)
                if Y.any():
                    allowed[Y] = g[Y]
                    value[Y] = k
                    group[Y] = j
                    R |= Y
                    break
            else:
                break
        else:
            raise RuntimeError("reach-avoid fixed point did not converge")
        return ReachResult(R, value, allowed, rounds, group, facts)


class ExplicitTransitions(FiniteTransitions):
    """The explicit table: ``enabled`` (|Q|, |P|) and the successors of pair ``(q, p)`` in
    ``idx[ptr[q * |P| + p] : ptr[q * |P| + p + 1]]`` (compressed rows; rows of disabled
    pairs are ignored). ``check``: verify that every enabled pair has a successor (the
    module's convention)."""

    def __init__(self, enabled, ptr, idx, check: bool = True):
        self._enabled = np.asarray(enabled, bool)
        if self._enabled.ndim != 2:
            raise ValueError("enabled must be (n_states, n_inputs)")
        self._ptr = np.asarray(ptr)
        self._idx = np.asarray(idx)  # no copy: stored rows may be large
        if self._ptr.size != self._enabled.size + 1:
            raise ValueError("ptr must have n_states * n_inputs + 1 entries")
        if self._idx.size and not np.issubdtype(self._idx.dtype, np.integer):
            raise ValueError("successor indices must be integers")
        if check:
            if self._idx.size and (
                self._idx.min() < 0 or self._idx.max() >= self._enabled.shape[0]
            ):
                raise ValueError("successor indices must lie in 0..n_states-1")
            lens = np.diff(self._ptr).reshape(self._enabled.shape)
            bad = self._enabled & (lens == 0)
            if bad.any():
                q, p = np.argwhere(bad)[0]
                raise ValueError(f"pair ({q}, {p}) is enabled but has no successor")

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._enabled.shape[0]

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._enabled.shape[1]

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return self._enabled

    def successors(self, q: int, p: int) -> np.ndarray:
        """The stored row of ``(q, p)`` (empty when disabled)."""
        q, p = int(q), int(p)
        if not self._enabled[q, p]:
            return np.zeros(0, np.intp)
        i = q * self.n_inputs + p
        return np.asarray(self._idx[int(self._ptr[i]) : int(self._ptr[i + 1])], np.intp)

    def rows(self, backend: str = "auto"):
        """The stored rows, with the rows of disabled pairs emptied."""
        en = self._enabled.reshape(-1)
        sp = self._ptr
        if np.all(en | (sp[1:] == sp[:-1])):
            return sp, self._idx
        lens = np.where(en, sp[1:] - sp[:-1], 0)
        ptr = np.concatenate([[0], np.cumsum(lens)])
        rows = np.flatnonzero(lens)
        offs = np.repeat(sp[rows] - ptr[rows], lens[rows])
        return ptr, self._idx[np.arange(int(ptr[-1])) + offs]

    def _cached_rows(self):
        r = self.__dict__.get("_rows")
        if r is None:
            r = self.rows()
            self.__dict__["_rows"] = r
        return r

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """``good[q, p]``: enabled and every stored successor in ``W`` (one pass)."""
        W = _mask(W, self.n_states)
        out = np.concatenate([[0], np.cumsum(~W[self._idx], dtype=np.int64)])
        n_bad = (out[self._ptr[1:]] - out[self._ptr[:-1]]).reshape(self._enabled.shape)
        return self._enabled & (n_bad == 0)

    def all_in_row(self, q: int, W, cache: Optional[dict] = None) -> np.ndarray:
        """Row ``q`` of :meth:`all_in`, reading only that state's rows."""
        W = np.asarray(W, bool).ravel()
        npi = self.n_inputs
        ptr = self._ptr[q * npi : (q + 1) * npi + 1]
        bad = ~W[self._idx[ptr[0] : ptr[-1]]]
        out = np.concatenate([[0], np.cumsum(bad, dtype=np.int64)])
        rel = ptr - int(ptr[0])
        return self._enabled[q] & ((out[rel[1:]] - out[rel[:-1]]) == 0)


class DeterministicTransitions(ExplicitTransitions):
    """A deterministic finite system: ``successor`` (|Q|, |P|) integer, the unique successor
    of each pair, ``-1`` for a disabled pair (for example the lattice models of
    :mod:`ddma.methods.incremental_stability`, which keep one nearest lattice point per pair, in the
    style of `pola2008approximately`)."""

    def __init__(self, successor):
        S = np.asarray(successor, np.int64)
        if S.ndim != 2:
            raise ValueError("successor must be (n_states, n_inputs)")
        en = S >= 0
        ptr = np.concatenate([[0], np.cumsum(en.ravel())]).astype(np.int64)
        super().__init__(en, ptr, S.ravel()[en.ravel()], check=False)
        self.successor = S

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """``good[q, p]``: the successor exists and lies in ``W``."""
        W = _mask(W, self.n_states)
        S = self.successor
        return (S >= 0) & np.where(S >= 0, W[np.maximum(S, 0)], False)


# ---------------------------------------------------------------------- index boxes
def _summed_area(shape, W: np.ndarray) -> np.ndarray:
    """n-D summed-area table of the complement of W (states outside W count 1)."""
    sat = np.zeros(tuple(s + 1 for s in shape), dtype=np.int64)
    sat[tuple(slice(1, None) for _ in shape)] = ~np.asarray(W, bool).reshape(shape)
    for ax in range(len(shape)):
        np.cumsum(sat, axis=ax, out=sat)
    return sat


def _bad_in_boxes(sat, first, last) -> np.ndarray:
    """Number of states outside W in each index box [first, last] (arrays (..., n))."""
    n = first.shape[-1]
    first = first.astype(np.intp)
    last = last.astype(np.intp) + 1
    count = np.zeros(first.shape[:-1], dtype=np.int64)
    for corner in itertools.product((0, 1), repeat=n):
        idx = tuple(np.where(c, last[..., j], first[..., j]) for j, c in enumerate(corner))
        sign = -1 if (n - sum(corner)) % 2 else 1
        count += sign * sat[idx]
    return count


def _box_cells(shape, f, la) -> np.ndarray:
    # int() first: small index dtypes (uint8) would wrap at b + 1
    axes = [np.arange(int(a), int(b) + 1) for a, b in zip(f, la)]
    grid = np.meshgrid(*axes, indexing="ij")
    return np.ravel_multi_index(tuple(g.ravel() for g in grid), shape)


class IndexBoxTransitions(FiniteTransitions):
    """Successor sets that are index boxes of a product numbering of the states (a fast
    path): state ``q`` has the multi-index ``np.unravel_index(q, shape)``, and
    :math:`\\Delta(q, p)` is the box ``first[q, p] .. last[q, p]`` (inclusive), or, with
    ``parts_first``/``parts_last`` (|Q|, |P|, L, n), the union of L boxes. The numbering is
    all that is used: the states may be cells of any shape, for example a grid in another
    coordinate frame. :meth:`all_in` counts states outside W in a box with an n-dimensional
    summed-area table (O(2^n) per box) or the compiled kernel."""

    def __init__(
        self, shape, enabled, first, last, parts_first=None, parts_last=None, keep_parts=False
    ):
        self.shape = tuple(int(s) for s in shape)
        #: the union of the parts is the model's own transition set, never read as its hull
        #: (``as_finite(..., "hull")`` keeps it); False for parts of grid abstractions
        self.keep_parts = bool(keep_parts)
        self.enabled_arr = np.asarray(enabled, bool)
        self.first, self.last = first, last
        self.parts_first, self.parts_last = parts_first, parts_last

    @property
    def n_states(self) -> int:
        """:math:`|Q|` (product of the shape)."""
        return int(np.prod(self.shape))

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self.enabled_arr.shape[1]

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return self.enabled_arr

    def _boxes(self, q, p):
        if self.parts_first is None:
            return [(self.first[q, p], self.last[q, p])]
        return list(zip(self.parts_first[q, p], self.parts_last[q, p]))

    def successors(self, q: int, p: int) -> np.ndarray:
        """The states of the box (of the union of the parts), sorted."""
        q, p = int(q), int(p)
        if not self.enabled_arr[q, p]:
            return np.zeros(0, np.intp)
        out = [_box_cells(self.shape, f, la) for f, la in self._boxes(q, p)]
        return np.unique(np.concatenate(out)) if len(out) > 1 else np.sort(out[0])

    def rows(self, backend: str = "auto"):
        """All rows; enumerated by the compiled kernel unless ``backend="numpy"``."""
        if backend != "numpy" and _core is not None:
            return _core.box_cells(
                self.first,
                self.last,
                self.enabled_arr.view(np.uint8),
                list(self.shape),
                self.parts_first,
                self.parts_last,
            )
        return super().rows(backend)

    def n_transitions(self) -> int:
        """Number of transitions (box volumes; the union of the parts when given)."""
        if self.parts_first is None:
            k = np.prod(self.last.astype(np.int64) - self.first + 1, axis=-1)
            return int(k[self.enabled_arr].sum())
        return super().n_transitions()

    def _core_args(self):
        return (self.first, self.last, self.enabled_arr.view(np.uint8), list(self.shape))

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """``good[q, p]`` by summed-area tables (row-chunked) or the compiled kernel."""
        W = _mask(W, self.n_states)
        if self.parts_first is not None:
            sat = _summed_area(self.shape, W)
            bad = _bad_in_boxes(sat, self.parts_first, self.parts_last)
            return self.enabled_arr & np.all(bad == 0, axis=-1)
        if _use_cpp(backend):
            W8 = np.ascontiguousarray(W, dtype=bool).view(np.uint8)
            return _core.box_all_in(*self._core_args(), W8).view(bool)
        sat = _summed_area(self.shape, W)
        good = np.zeros(self.enabled_arr.shape, dtype=bool)
        step = max(1, _CHUNK // max(1, self.n_inputs))
        for s in range(0, self.n_states, step):
            r = slice(s, s + step)
            good[r] = self.enabled_arr[r] & (_bad_in_boxes(sat, self.first[r], self.last[r]) == 0)
        return good

    def all_in_row(self, q: int, W, cache: Optional[dict] = None) -> np.ndarray:
        """Row ``q`` of :meth:`all_in`; the summed-area table of ``W`` is kept in
        ``cache``."""
        sat = None if cache is None else cache.get("sat")
        if sat is None:
            sat = _summed_area(self.shape, np.asarray(W, bool).ravel())
            if cache is not None:
                cache["sat"] = sat
        if self.parts_first is not None:
            bad = _bad_in_boxes(sat, self.parts_first[q], self.parts_last[q])
            return self.enabled_arr[q] & np.all(bad == 0, axis=-1)
        return self.enabled_arr[q] & (_bad_in_boxes(sat, self.first[q], self.last[q]) == 0)

    def safety(self, safe, fixed=None, max_iter: int = 100_000, backend: str = "auto"):
        """Same set as :meth:`FiniteTransitions.safety`, by a pointer scan: each state keeps
        its first input not yet ruled out; the set only shrinks, so an input that fails once
        fails for ever and every pair is examined at most once (compiled kernel when
        available). ``iterations`` is not counted (``None``)."""
        if self.parts_first is not None:
            return super().safety(safe, fixed, max_iter, backend)
        safe = _mask(safe, self.n_states, "safe")
        enabled, first, last = self.enabled_arr, self.first, self.last
        if _use_cpp(backend):
            f8 = None if fixed is None else np.ascontiguousarray(fixed).view(np.uint8)
            W, allowed, _ = _core.safety(*self._core_args(), safe.view(np.uint8), f8)
            return SafetyResult(W.view(bool), allowed.view(bool), None)
        W = safe.copy()
        active = W if fixed is None else None
        nq, npi = enabled.shape
        ptr = np.zeros(nq, dtype=np.int64)  # first input of each state not yet ruled out
        block = 16  # inputs scanned per state in one vectorized step
        for _ in range(max_iter):
            sat = _summed_area(self.shape, W)
            rows = np.flatnonzero(W if active is not None else (W & ~fixed))
            # 1. check the current pointers
            r = rows[ptr[rows] < npi]
            ok = np.zeros(r.size, dtype=bool)
            for s in range(0, r.size, _CHUNK):
                rr = r[s : s + _CHUNK]
                pp = ptr[rr]
                ok[s : s + _CHUNK] = enabled[rr, pp] & (
                    _bad_in_boxes(sat, first[rr, pp], last[rr, pp]) == 0
                )
            todo = r[~ok]
            ptr[todo] += 1
            # 2. move the failed pointers forward, `block` inputs at a time
            while todo.size:
                nxt = []
                for s in range(0, todo.size, max(1, _CHUNK // block)):
                    t = todo[s : s + max(1, _CHUNK // block)]
                    P = ptr[t][:, None] + np.arange(block)
                    valid = P < npi
                    Pc = np.minimum(P, npi - 1)
                    R = np.broadcast_to(t[:, None], P.shape)
                    good = valid & enabled[R, Pc]
                    good &= _bad_in_boxes(sat, first[R, Pc], last[R, Pc]) == 0
                    found = good.any(axis=1)
                    ptr[t[found]] = P[found, good[found].argmax(axis=1)]
                    lost = t[~found]
                    ptr[lost] = np.minimum(ptr[lost] + block, npi)
                    nxt.append(lost[ptr[lost] < npi])
                todo = np.concatenate(nxt)
            dead = rows[ptr[rows] >= npi]
            if dead.size == 0:
                break
            W[dead] = False
        else:
            raise RuntimeError("safety fixed point did not converge")
        allowed = self.all_in(W, "numpy") & W[:, None]
        return SafetyResult(W, allowed, None)

    def reach_avoid(
        self, target, avoid=None, max_iter: int = 100_000, backend: str = "auto", progress=()
    ):
        """Same sets as :meth:`FiniteTransitions.reach_avoid`, round by round on the boxes
        (compiled kernel when available: it also skips a state when no state won in the last
        round lies in the hull of its boxes). With parts (a union of boxes per pair) the same
        rounds run in NumPy on the parts' summed-area counts, without listing the
        transitions (memory O(|Q| |P| L), as for the boxes). With progress facts:
        :meth:`FiniteTransitions.reach_avoid_progress`."""
        facts = _facts(progress)
        if facts:
            return self.reach_avoid_progress(target, avoid, facts, max_iter, backend)
        target = _mask(target, self.n_states, "target")
        avoid = np.zeros_like(target) if avoid is None else _mask(avoid, self.n_states, "avoid")
        enabled = self.enabled_arr
        parts = self.parts_first is not None
        first, last = (self.parts_first, self.parts_last) if parts else (self.first, self.last)
        if not parts and _use_cpp(backend):
            R, value, allowed, it = _core.reach_avoid(
                *self._core_args(), target.view(np.uint8), avoid.view(np.uint8)
            )
            return ReachResult(R.view(bool), value, allowed.view(bool), None)
        R = target & ~avoid
        value = np.where(R, 0.0, np.inf)
        allowed = np.zeros(enabled.shape, dtype=bool)
        undecided = np.flatnonzero(~R & ~avoid & enabled.any(axis=1))
        L = first.shape[2] if parts else 1
        step = max(1, _CHUNK // max(1, self.n_inputs * L))
        rounds = 0
        for k in range(1, max_iter + 1):
            rounds = k
            sat = _summed_area(self.shape, R)
            new = []
            for s in range(0, undecided.size, step):
                r = undecided[s : s + step]
                bad = _bad_in_boxes(sat, first[r], last[r])
                good = enabled[r] & ((bad == 0).all(axis=-1) if parts else bad == 0)
                won = good.any(axis=1)
                allowed[r[won]] = good[won]
                new.append(r[won])
            new = np.concatenate(new) if new else np.zeros(0, dtype=np.intp)
            if new.size == 0:
                break
            value[new] = k
            R[new] = True
            undecided = undecided[~R[undecided]]
        else:
            raise RuntimeError("reach-avoid fixed point did not converge")
        return ReachResult(R, value, allowed, rounds)


class LazyIndexBoxTransitions(FiniteTransitions):
    """Index-box successors computed on demand: ``source.pair_boxes(Q, P) -> (ok, first,
    last)`` for arrays of pairs (for example a lazy :class:`ddma.SymbolicAbstraction`).
    One box per pair: a source whose successor sets are unions of boxes must give their
    hull here (sound, more conservative). Memory O(|Q|) for the transitions;
    :meth:`safety` evaluates a transition only when its scan reaches it, reach-avoid only
    the pairs of undecided states per round."""

    explicit = False

    def __init__(self, source, shape, n_inputs: int):
        self.source = source
        self.shape = tuple(int(s) for s in shape)
        self._n_inputs = int(n_inputs)

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return int(np.prod(self.shape))

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool, evaluating every pair (expensive)."""
        Q, P = np.divmod(np.arange(self.n_states * self.n_inputs), self.n_inputs)
        ok, _, _ = self.source.pair_boxes(Q, P)
        return np.asarray(ok, bool).reshape(self.n_states, self.n_inputs)

    def enabled(self, q) -> np.ndarray:
        """:math:`\\operatorname{enab}(q)`, evaluating the pairs of ``q``."""
        P = np.arange(self.n_inputs)
        ok, _, _ = self.source.pair_boxes(np.full(P.size, int(q), np.intp), P)
        return P[np.asarray(ok, bool)]

    def successors(self, q: int, p: int) -> np.ndarray:
        """The states of the box of ``(q, p)``, sorted (evaluated now)."""
        ok, f, la = self.source.pair_boxes(np.array([int(q)]), np.array([int(p)]))
        if not bool(np.asarray(ok)[0]):
            return np.zeros(0, np.intp)
        return np.sort(_box_cells(self.shape, np.asarray(f)[0], np.asarray(la)[0]))

    def all_in_row(self, q: int, W, cache: Optional[dict] = None) -> np.ndarray:
        """Row ``q`` of :meth:`all_in`, evaluating the pairs of ``q``; the summed-area
        table of ``W`` is kept in ``cache``."""
        sat = None if cache is None else cache.get("sat")
        if sat is None:
            sat = _summed_area(self.shape, np.asarray(W, bool).ravel())
            if cache is not None:
                cache["sat"] = sat
        P = np.arange(self.n_inputs)
        ok, first, last = self.source.pair_boxes(np.full(P.size, int(q)), P)
        return ok & (_bad_in_boxes(sat, first, last) == 0)

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """(|Q|, |P|), evaluating every pair (expensive)."""
        return self.all_in_rows(np.arange(self.n_states), W, backend)

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """Rows of :meth:`all_in` for ``states``, evaluating only their pairs (in blocks
        of about ``2e6`` pairs)."""
        states = np.asarray(states, np.intp).ravel()
        sat = _summed_area(self.shape, _mask(W, self.n_states))
        npi = self.n_inputs
        good = np.zeros((states.size, npi), dtype=bool)
        step = max(1, _CHUNK // max(1, npi))
        for s in range(0, states.size, step):
            r = states[s : s + step]
            Q, P = np.repeat(r, npi), np.tile(np.arange(npi), r.size)
            ok, f, la = self.source.pair_boxes(Q, P)
            ok = np.asarray(ok, bool)
            g = ok.copy()
            if ok.any():
                g[ok] = _bad_in_boxes(sat, np.asarray(f)[ok], np.asarray(la)[ok]) == 0
            good[s : s + step] = g.reshape(r.size, npi)
        return good

    def safety(self, safe, fixed=None, max_iter: int = 100_000, backend: str = "auto"):
        """Same set as :meth:`FiniteTransitions.safety` by a pointer scan that evaluates a
        transition only when it reaches it: states outside ``safe`` are never expanded and
        each state stops at its first good input. ``allowed`` is ``None`` (on demand)."""
        nq, npi, n = self.n_states, self.n_inputs, len(self.shape)
        W = _mask(safe, nq, "safe").copy()
        test = np.ones(nq, bool) if fixed is None else ~fixed  # states that are examined
        ptr = np.zeros(nq, dtype=np.int64)  # current candidate input of each state
        wf = np.zeros((nq, n), dtype=np.intp)  # its successor box, when known
        wl = np.zeros((nq, n), dtype=np.intp)
        known = np.zeros(nq, dtype=bool)
        for _ in range(max_iter):
            sat = _summed_area(self.shape, W)
            rows = np.flatnonzero(W & known & test)
            bad = _bad_in_boxes(sat, wf[rows], wl[rows]) != 0
            failed = rows[bad]
            ptr[failed] += 1
            known[failed] = False
            todo = np.flatnonzero(W & ~known & test & (ptr < npi))
            block = 1
            while todo.size:  # scan forward, evaluating 1, 2, 4, ... transitions per state
                P = ptr[todo][:, None] + np.arange(block)
                valid = P < npi
                ok, f, la = self.source.pair_boxes(
                    np.broadcast_to(todo[:, None], P.shape)[valid], P[valid]
                )
                f, la = f.astype(np.intp), la.astype(np.intp)
                gv = ok.copy()
                gv[ok] = _bad_in_boxes(sat, f[ok], la[ok]) == 0
                g = np.zeros(P.shape, dtype=bool)
                g[valid] = gv
                found = g.any(axis=1)
                j = g[found].argmax(axis=1)
                hit = todo[found]
                ptr[hit] += j
                where = np.full(P.size, -1)  # (row, column) of P -> index in evaluated pairs
                where[np.flatnonzero(valid.ravel())] = np.arange(gv.size)
                sel = where[np.flatnonzero(found) * block + j]
                wf[hit], wl[hit] = f[sel], la[sel]
                known[hit] = True
                miss = todo[~found]
                ptr[miss] = np.minimum(ptr[miss] + block, npi)
                todo = miss[ptr[miss] < npi]
                block = min(2 * block, 64)
            dead = np.flatnonzero(W & test & (ptr >= npi))
            if dead.size == 0:
                break
            W[dead] = False
        else:
            raise RuntimeError("safety fixed point did not converge")
        return SafetyResult(W, None, None)


class OnDemandTransitions(FiniteTransitions):
    """Transitions given by a function and evaluated only when a solver asks: ``post(q,
    p)`` returns :math:`\\Delta(q, p)` as state indices (empty iff ``p`` is not enabled at
    ``q``). Nothing is stored, so memory is O(|Q|) plus what the solver keeps; each
    evaluation of :meth:`all_in_rows` calls ``post`` once per pair of the given states. The
    successor function may be anything: a model evaluated on a cell, a learned stand-in for
    the table, a query to another tool (integer indices; a boolean mask is refused).
    ``enabled``: optional (|Q|, |P|) mask, used to skip disabled pairs without calling
    ``post`` (it must agree with ``post``)."""

    explicit = False

    def __init__(self, n_states: int, n_inputs: int, post, enabled=None):
        self._n_states, self._n_inputs = int(n_states), int(n_inputs)
        self.post = post
        self._enabled = None if enabled is None else np.asarray(enabled, bool)
        if self._enabled is not None and self._enabled.shape != (self._n_states, self._n_inputs):
            raise ValueError("enabled must be (n_states, n_inputs)")

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._n_states

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._n_inputs

    def successors(self, q: int, p: int) -> np.ndarray:
        """:math:`\\Delta(q, p)`, evaluated now (distinct, sorted)."""
        q, p = int(q), int(p)
        if self._enabled is not None and not self._enabled[q, p]:
            return np.zeros(0, np.intp)
        raw = np.asarray(self.post(q, p))
        if raw.size and not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"post({q}, {p}) must give integer state indices, got {raw.dtype}")
        s = np.unique(raw.astype(np.intp).ravel())
        if s.size and (s[0] < 0 or s[-1] >= self._n_states):
            raise ValueError(f"post({q}, {p}) gave state indices outside 0..n_states-1")
        return s

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool (the given mask, or every pair evaluated once and cached:
        expensive)."""
        if self._enabled is None:
            en = np.zeros((self._n_states, self._n_inputs), dtype=bool)
            for q in range(self._n_states):
                for p in range(self._n_inputs):
                    en[q, p] = self.successors(q, p).size > 0
            self._enabled = en
        return self._enabled

    def enabled(self, q) -> np.ndarray:
        """:math:`\\operatorname{enab}(q)`, evaluating the pairs of ``q``."""
        return np.flatnonzero([self.successors(q, p).size > 0 for p in range(self._n_inputs)])

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """Rows of :meth:`all_in` for ``states``, calling ``post`` for their pairs only."""
        W = _mask(W, self._n_states)
        states = np.asarray(states, np.intp).ravel()
        good = np.zeros((states.size, self._n_inputs), dtype=bool)
        for i, q in enumerate(states):
            for p in range(self._n_inputs):
                s = self.successors(q, p)
                good[i, p] = s.size > 0 and bool(W[s].all())
        return good

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """(|Q|, |P|), evaluating every pair."""
        return self.all_in_rows(np.arange(self._n_states), W, backend)

    def all_in_row(self, q: int, W, cache: Optional[dict] = None) -> np.ndarray:
        """Row ``q`` of :meth:`all_in`, evaluating the pairs of ``q`` only."""
        return self.all_in_rows([q], W)[0]


# ---------------------------------------------------------------------- dispatch
def as_finite(obj, successor_sets: Optional[str] = None) -> FiniteTransitions:
    """The :class:`FiniteTransitions` of ``obj``.

    ``obj`` may be one already; an object with a method ``finite_transitions()`` (the
    lattice and other method models); a grid abstraction (``enabled``, ``first``, ``last``
    and a partition ``X`` with ``shape``; stored exact rows ``succ_ptr``/``succ_idx`` when
    present; computed on demand when ``lazy``); or any object with ``enabled`` (|Q|, |P|)
    and ``successor_cells(q, p)``.

    ``successor_sets``: for a grid abstraction whose successor sets are unions of boxes
    (``parts_first``), ``"union"`` reads :math:`\\Delta(q, p)` as the union (the exact set
    the abstraction states) and ``"hull"`` as the hull box ``first..last`` (a superset,
    sound [elementary]; fewer, larger rows: faster and sparser, more conservative).
    ``None`` (default) takes the object's own attribute ``successor_sets`` when it has one,
    else ``"union"``: every consumer (safety, reach-avoid, Büchi, the transition-system
    view, the product game) reads the exact union unless the user chose the hull for that
    abstraction (decision F-60, 2026-12-11). An :class:`IndexBoxTransitions` with parts is
    read the same way unless it was built with ``keep_parts=True`` (a model whose
    transitions are the union by definition)."""
    if successor_sets is not None and successor_sets not in ("union", "hull"):
        raise ValueError("successor_sets must be 'union' or 'hull'")
    f = getattr(obj, "finite_transitions", None)
    if successor_sets is None and callable(f) and not isinstance(obj, FiniteTransitions):
        return f()  # a view (GridFiniteSystem, FiniteSystem) or model: its own reading
    if successor_sets is None:
        successor_sets = getattr(obj, "successor_sets", None) or "union"
    if isinstance(obj, IndexBoxTransitions) and successor_sets == "hull":
        if obj.parts_first is not None and not obj.keep_parts:
            return IndexBoxTransitions(obj.shape, obj.enabled_arr, obj.first, obj.last)
        return obj
    if isinstance(obj, FiniteTransitions):
        return obj
    if callable(f):
        try:
            return f(successor_sets=successor_sets)
        except TypeError:
            return f()
    if getattr(obj, "lazy", False) and hasattr(obj, "pair_boxes"):
        return LazyIndexBoxTransitions(obj, obj.X.shape, obj.n_inputs)
    if getattr(obj, "succ_ptr", None) is not None:
        return ExplicitTransitions(obj.enabled, obj.succ_ptr, obj.succ_idx, check=False)
    if hasattr(obj, "first") and hasattr(obj, "last") and hasattr(obj, "X"):
        pf = getattr(obj, "parts_first", None) if successor_sets == "union" else None
        pl = getattr(obj, "parts_last", None) if pf is not None else None
        return IndexBoxTransitions(obj.X.shape, obj.enabled, obj.first, obj.last, pf, pl)
    if hasattr(obj, "enabled") and hasattr(obj, "successor_cells"):
        en = np.asarray(obj.enabled, bool)
        n_p = en.shape[1]
        rows, lens = [], np.zeros(en.size, np.int64)
        for q, p in zip(*np.nonzero(en)):
            s = np.asarray(obj.successor_cells(int(q), int(p)), np.int64)
            rows.append(s)
            lens[q * n_p + p] = s.size
        ptr = np.concatenate([[0], np.cumsum(lens)])
        idx = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        return ExplicitTransitions(en, ptr, idx, check=False)
    if has(obj, FiniteDynamics):
        raise TypeError(
            "this object offers FiniteDynamics but no table; wrap it in a FiniteTransitions "
            "subclass"
        )
    raise TypeError(f"{type(obj).__name__} is not a finite transition system")
