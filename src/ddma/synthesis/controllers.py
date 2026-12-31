"""Controller synthesis on finite abstractions (safety, reach-avoid, generalized Büchi).

Every function reads the abstraction through the shared finite contract
:class:`ddma.core.FiniteTransitions` (:func:`ddma.core.as_finite`), so it works for any
finite system that offers it: grid abstractions with cells of any size and shape, stored
transition tables, lattice models, systems from other tools. The fixed points are the
contract's; for index-box successors (grids) they run on summed-area tables (O(2^n) per
transition) or in the compiled kernel (cpp/ddma_synthesis.hpp) when it is installed, and all
forms give the same sets as the textbook iterations.

**Before solving, every function asks whether the goal carries over** from the abstraction to the
real system through the relation the abstraction states (:func:`ddma.core.ask_carry_over`). If no
result is known, :class:`ddma.core.GoalRefused` is raised with the reasons, for example for an
abstraction that is right for most states of a cell only; this does not mean that the real system
misses the goal. ``model_only=True`` solves for the abstraction alone. A model without a relation
is solved as it is. The answer is the controller's ``carries``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from ..core.finite_model.finite import FiniteTransitions, _facts, as_finite
from ..core.relation.goals import Goal, ask_carry_over
from ..methods.data_abstraction import SymbolicAbstraction

__all__ = [
    "Controller",
    "GeneralizedBuchiController",
    "HorizonController",
    "generalized_buchi",
    "reach_avoid",
    "safety",
    "safety_horizon",
    "simulate",
]


def _finite(abs_) -> FiniteTransitions:
    """The finite transition system synthesis reads from ``abs_`` (:func:`ddma.core.as_finite`:
    a union of successor boxes is read exactly, unless the abstraction's
    ``successor_sets`` is ``"hull"``)."""
    return as_finite(abs_)


def _box_all_in(abs_, W: np.ndarray, backend: str = "auto") -> np.ndarray:
    """good[q, p]: p enabled at q and every successor lies in W
    (:meth:`ddma.core.FiniteTransitions.all_in`)."""
    return _finite(abs_).all_in(np.asarray(W, bool).ravel(), backend)


def _cells_of(abs_, x) -> np.ndarray:
    """Flat cell index of each row of ``x`` (-1 outside the grid), with periodic
    coordinates reduced modulo their period when the abstraction has periodic axes, and
    through the frame map when the grid lives in a frame
    (:class:`ddma.methods.frame_abstraction.FrameSymbolicAbstraction`)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if hasattr(abs_, "cell_of") and (
        getattr(abs_, "periodic", ()) or getattr(abs_, "frame", None) is not None
    ):
        return np.asarray(abs_.cell_of(x), np.int64)
    X = abs_.X
    q = np.full(len(x), -1, np.int64)
    inside = np.flatnonzero(np.asarray(X.contains(x), bool))
    if inside.size:
        q[inside] = X.index_of(x[inside])
    return q


def _first_true(row) -> int:
    """Index of the first True of a boolean row, -1 if none."""
    nz = np.flatnonzero(row)
    return int(nz[0]) if nz.size else -1


@dataclass
class Controller:
    """Symbolic controller: allowed[q, p] says input cell p may be used in state cell q.

    ``domain`` is the set of state cells where the controller is defined (the winning
    set); ``value`` is the number of steps to the target for reach-avoid controllers (with
    progress facts: the round in which the cell was won, a rank). ``progress``: the progress
    facts the controller relies on (:class:`ddma.core.ProgressFact`; its guarantee then
    rests on them); ``group``: which fact won each cell (-1: none). ``carries``: whether the
    goal carries over to the real system (a :class:`ddma.core.CarryOver`; None when the
    abstraction states no relation).
    """

    abstraction: SymbolicAbstraction
    allowed: Optional[np.ndarray]
    domain: np.ndarray
    value: Optional[np.ndarray] = None
    progress: tuple = ()
    group: Optional[np.ndarray] = None
    carries: Any = None

    def allowed_row(self, q: int) -> np.ndarray:
        """allowed[q, :]. For a lazy abstraction (allowed is None) it is computed on
        demand from the transitions of q and the domain."""
        if self.allowed is not None:
            return self.allowed[q]
        if not self.domain[q]:
            return np.zeros(self.abstraction.n_inputs, dtype=bool)
        T = getattr(self, "_T", None)
        if T is None:
            T = self._T = _finite(self.abstraction)
            self._row_cache = {}
        return T.all_in_row(q, self.domain, cache=self._row_cache)

    def _concrete(self, what: str):
        """Raise a clear error when the abstraction has no state and input partitions
        (``X``, ``U``): a finite system without geometry, such as a lattice model, gives
        winning sets, values and allowed inputs only."""
        a = self.abstraction
        if not (hasattr(a, "X") and hasattr(a, "U")):
            raise TypeError(
                f"{what} needs an abstraction with state and input partitions (X, U); "
                f"{type(a).__name__} is used at the symbolic level only (domain, value, "
                "allowed_row, allowed_inputs)"
            )

    def allowed_inputs(self, q: int) -> np.ndarray:
        """Flat indices of the allowed input cells at state cell ``q`` (empty outside the
        domain): the abstract-controller protocol of :func:`ddma.core.refine`."""
        return np.flatnonzero(self.allowed_row(int(q)))

    @property
    def guarantee(self):
        """What the controller is worth (roadmap M1.1): a :class:`ddma.core.Guarantee` with
        claim ``SpecificationSatisfied`` ("safety" for :func:`safety`, "reach_avoid" for
        :func:`reach_avoid`), depending on the guarantee of the abstraction's relation. None
        when nothing is known about the real system (:func:`ddma.core.cell_controller_guarantee`
        gives the reason)."""
        from ..core.guarantee._views import controller_guarantee

        self._concrete("guarantee")
        return controller_guarantee(self)

    def winning_fraction(self) -> float:
        """Fraction of the state cells in the domain (winning set)."""
        return float(np.mean(self.domain))

    @property
    def proves_steps(self) -> bool:
        """Whether :attr:`value` is a proven number of steps to the target: a reach-avoid
        controller (``value`` set) without progress facts (with them ``value`` is a rank)
        and with its table of allowed inputs (the inputs whose successors all have a
        smaller value, :func:`reach_avoid`). False on an abstraction that is right for most
        states only (:attr:`certifies_points`)."""
        return (
            self.value is not None
            and not self.progress
            and self.allowed is not None
            and self.certifies_points
        )

    @property
    def certifies_points(self) -> bool:
        """False when the abstraction's relation holds for most states of a cell only (its
        ``coverage``, a :class:`ddma.core.MostStates`; R-0097): then nothing is proven for a
        given state of the domain."""
        return getattr(self.abstraction, "coverage", None) is None

    def steps_bound(self, x) -> np.ndarray:
        """Proven worst-case number of steps to the target from each row of ``x``: the
        :attr:`value` of its cell, ``inf`` outside the domain or when :attr:`value` is not a
        step count (:attr:`proves_steps`).

        Why it is a bound: at a cell of value ``k > 0`` every allowed input leads to cells
        of value below ``k`` (:func:`reach_avoid`), so the abstract closed loop enters a
        target cell within ``k`` steps whatever the disturbance; the refined closed loop
        follows it (Reissig et al. 2017, Thm. VI.3), and a target cell lies inside the
        target. With cost 1 per step this is the upper bound of Reissig and Rungger 2019,
        Thm. IV.1 (equal to Algorithm 1's value: ddma test
        ``test_minimum_time_equals_reach_avoid_steps``; theory register R-0068 for ddma's
        grids)."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = np.full(len(x), np.inf)
        if not self.proves_steps or len(x) == 0:
            return out
        self._concrete("steps_bound")
        q = _cells_of(self.abstraction, x)
        ok = q >= 0
        ok[ok] = np.asarray(self.domain, bool).reshape(-1)[q[ok]]
        out[ok] = np.asarray(self.value, float).reshape(-1)[q[ok]]
        return out

    def domain_grid(self) -> np.ndarray:
        """Domain as a boolean array over the state grid shape (one flat axis when the cells
        form no grid)."""
        self._concrete("domain_grid")
        return self.domain.reshape(self.abstraction.X.shape)

    def input_cells(self, x) -> np.ndarray:
        """Allowed input-cell indices at the concrete state x (empty outside the domain).
        Periodic coordinates (:attr:`ddma.methods.symbolic.GridAbstraction.periodic`) are reduced
        modulo their period first."""
        self._concrete("input_cells")
        q = int(_cells_of(self.abstraction, x)[0])
        if q < 0:
            return np.array([], dtype=np.intp)
        return np.flatnonzero(self.allowed_row(q))

    def __call__(self, x, pick: str = "center", rng: Optional[np.random.Generator] = None):
        """A concrete input for state x: a point of an allowed input cell.

        ``pick`` = "center" (centre of the first allowed cell), "random" (uniform in a
        random allowed cell), or "min_norm" (the allowed cell centre with smallest norm).
        Any point of an allowed cell is admissible. Returns None outside the domain.
        With a finite input set (:class:`ddma.FinitePointPartition`) the cells are points,
        so every pick returns one of the allowed points.
        """
        ps = self.input_cells(x)
        if ps.size == 0:
            return None
        lo, hi = self.abstraction.U.cell_boxes(ps)
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            k = rng.integers(ps.size)
            return rng.uniform(lo[k], hi[k])
        centers = 0.5 * (lo + hi)
        if pick == "min_norm":
            return centers[np.argmin(np.linalg.norm(centers, axis=1))]
        return centers[0]

    def inputs_at(self, x) -> tuple[np.ndarray, np.ndarray]:
        """The inputs of :meth:`__call__` (``pick="center"``) at all rows of ``x`` at once:
        ``(u, has)``, ``u`` (len(x), m) the centre of the first allowed input cell and
        ``has`` whether the row lies in the domain with an allowed cell (``u`` is NaN
        where not). Row ``i`` equals ``self(x[i])`` where ``has[i]``."""
        self._concrete("inputs_at")
        x = np.atleast_2d(np.asarray(x, dtype=float))
        p = np.full(len(x), -1, np.intp)
        q_all = _cells_of(self.abstraction, x)
        inside = np.flatnonzero(q_all >= 0)
        if inside.size:
            q = q_all[inside]
            if self.allowed is not None:
                rows = self.allowed[q]
                p[inside] = np.where(rows.any(axis=1), rows.argmax(axis=1), -1)
            else:  # lazy: one allowed_row per distinct cell
                cells, back = np.unique(q, return_inverse=True)
                first = np.array([_first_true(self.allowed_row(int(c))) for c in cells])
                p[inside] = first[back.reshape(-1)]
        has = p >= 0
        lo, hi = self.abstraction.U.cell_boxes(np.maximum(p, 0))
        u = 0.5 * (lo + hi)
        u[~has] = np.nan
        return u, has

    def filter(self, x, u_desired):
        """Safety filter: the admissible input closest to ``u_desired`` (Euclidean).

        Returns ``u_desired`` unchanged when it lies in an allowed input cell, the
        nearest point of the allowed cells otherwise, and None outside the domain. With a
        finite input set the answer is the nearest allowed point.
        """
        ps = self.input_cells(x)
        if ps.size == 0:
            return None
        u = np.asarray(u_desired, dtype=float).ravel()
        lo, hi = self.abstraction.U.cell_boxes(ps)
        # keep a margin inside each cell so the returned point is not on a boundary
        # that belongs to a neighbouring (possibly forbidden) half-open cell
        eps = 1e-9 * (hi - lo)
        cand = np.clip(u, lo, hi - eps)
        return cand[np.argmin(np.linalg.norm(cand - u, axis=1))]


def safety(
    abs_: SymbolicAbstraction,
    safe: np.ndarray,
    max_iter: int = 100_000,
    backend: str = "auto",
    known_winning: Optional[np.ndarray] = None,
    check: bool = True,
    model_only: bool = False,
) -> Controller:
    """Maximal controlled invariant subset of ``safe`` (flat boolean mask over state cells).

    Greatest fixed point: remove cells with no input whose successors all stay in the
    current set, until nothing changes. Each state keeps a pointer to its first input not
    yet ruled out; the set only shrinks, so an input that fails once fails for ever and the
    pointer only moves forward. Over the whole fixed point every (state, input) pair is
    examined at most once, plus one check of the current pointer per state and round.

    ``backend``: "auto" (compiled kernel if installed, else NumPy), "cpp" or "numpy".
    Both give the same result as the textbook iteration.

    With a lazy abstraction (``SymbolicAbstraction(..., lazy=True)``) the same scan runs
    in NumPy and evaluates a transition only when the scan reaches it: states outside
    ``safe`` are never expanded and each state stops at its first good input. Memory is
    O(|Q|) instead of O(|Q| |P|); the controller computes its allowed inputs on demand.
    Same result.

    ``known_winning``: incremental update. A set of cells known to be controlled
    invariant inside ``safe``, typically the previous winning set after the model was
    refined (refined successor boxes can only shrink, so the old winning set stays
    controlled invariant and the new maximal set contains it). Every round of the
    fixed point contains the maximal set, so these cells are never removed: they are
    kept and not tested, and only the other cells are examined. The result is the
    same maximal set. With ``check=True`` (default) the assumption is verified first,
    in one cheap round, and a ValueError is raised if it does not hold. The saving is
    modest with the pointer scan (known cells cost one check per round anyway; most of
    the work is removing losing cells), about 10 % on the pendulum example; the main
    use is the guarantee that the winning set only grows during online refinement.

    ``model_only``: solve also when the goal is not known to carry over to the real system
    (module docstring).
    """
    safe = np.asarray(safe, dtype=bool).ravel()
    if safe.size != abs_.n_states:
        raise ValueError("safe must have one entry per state cell")
    fixed = None
    if known_winning is not None:
        fixed = np.asarray(known_winning, dtype=bool).ravel()
        if fixed.size != abs_.n_states:
            raise ValueError("known_winning must have one entry per state cell")
        if np.any(fixed & ~safe):
            raise ValueError("known_winning must be a subset of safe")
        if check and fixed.any():
            inner = safety(abs_, fixed, max_iter, backend, model_only=True)  # asked below
            if not np.array_equal(inner.domain, fixed):
                raise ValueError("known_winning is not controlled invariant for this abstraction")
        if not fixed.any():
            fixed = None
    carries = ask_carry_over("safety", abs_, model_only=model_only)
    res = _finite(abs_).safety(safe, fixed, max_iter, backend)
    return Controller(abs_, res.allowed, res.winning, carries=carries)


@dataclass
class HorizonController:
    """Finite-horizon safety controller made by :func:`safety_horizon`: at step ``k`` the
    input points allowed in state cell ``q`` are those enabled at ``q`` whose successor cells
    all lie in ``domains[k + 1]``.

    ``domains`` (N + 1, n_q): the cells from which the step-indexed safe sets can be kept
    from step ``k`` to the horizon ``N``. At ``k = N`` nothing remains to be enforced, so
    every enabled input is allowed. The allowed inputs are computed on demand (one summed-area
    table per step), so memory is O(N |Q|). ``carries`` as in :class:`Controller`.
    """

    abstraction: SymbolicAbstraction
    domains: np.ndarray
    carries: Any = None

    @property
    def horizon(self) -> int:
        """The horizon N in steps."""
        return self.domains.shape[0] - 1

    def allowed_row(self, q: int, k: int) -> np.ndarray:
        """Boolean row over the input points allowed in cell ``q`` at step ``k`` (all False
        outside ``domains[k]``)."""
        a = self.abstraction
        q, k = int(q), int(k)
        if not 0 <= k <= self.horizon or not self.domains[k, q]:
            return np.zeros(a.n_inputs, dtype=bool)
        T = self.__dict__.get("_T")
        if T is None:
            T = self.__dict__["_T"] = _finite(a)
        if k == self.horizon:
            row = np.zeros(T.n_inputs, dtype=bool)
            row[T.enabled(q)] = True
            return row
        cache = self.__dict__.setdefault("_row_cache", {}).setdefault(k, {})
        return T.all_in_row(q, self.domains[k + 1], cache=cache)

    def allowed_inputs(self, q: int, k: int) -> np.ndarray:
        """Flat indices of the input points allowed in cell ``q`` at step ``k``."""
        return np.flatnonzero(self.allowed_row(q, k))

    def winning_fraction(self, k: int = 0) -> float:
        """Fraction of the state cells in ``domains[k]``."""
        return float(np.mean(self.domains[k]))


def safety_horizon(
    abs_: SymbolicAbstraction, safe: np.ndarray, backend: str = "auto", *, model_only: bool = False
) -> HorizonController:
    """Finite-horizon safety with step-indexed safe sets: ``safe`` (N + 1, n_q) boolean,
    row ``k`` the cells allowed at step ``k``. Backward recursion
    :math:`\\mathcal W_N = S_N`, :math:`\\mathcal W_k = S_k \\cap \\{q : \\exists p` enabled with
    every successor cell in :math:`\\mathcal W_{k+1}\\}`; from a cell of
    :math:`\\mathcal W_0` the controller keeps every run of the abstraction in
    :math:`S_k` at each step :math:`k \\le N`, and so every run of a system related by a
    feedback refinement relation (the standard backward recursion for a bounded-horizon
    safety game; instance of [reissig2017feedback] Thm. VI.3 with the step counter as
    controller state; direct induction in R-0036, Theorem 2 [elementary]). ``model_only`` as in
    :func:`safety`.
    """
    safe = np.asarray(safe, dtype=bool)
    if safe.ndim != 2 or safe.shape[1] != abs_.n_states:
        raise ValueError(f"safe must have shape (N + 1, {abs_.n_states}), got {safe.shape}")
    N = safe.shape[0] - 1
    carries = ask_carry_over(Goal("safety", horizon=N), abs_, model_only=model_only)
    T = _finite(abs_)
    D = np.zeros_like(safe)
    D[N] = safe[N]
    for k in range(N - 1, -1, -1):
        if not D[k + 1].any():
            break
        D[k] = safe[k] & T.pre(D[k + 1], among=safe[k], backend=backend)
    return HorizonController(abs_, D, carries)


def reach_avoid(
    abs_: SymbolicAbstraction,
    target: np.ndarray,
    avoid: Optional[np.ndarray] = None,
    max_iter: int = 100_000,
    backend: str = "auto",
    progress=(),
    model_only: bool = False,
) -> Controller:
    """States that can be driven to ``target`` while avoiding ``avoid`` (least fixed point).

    ``value[q]`` is the number of steps needed (inf if unreachable). At a state with
    value k > 0 the allowed inputs are those whose successors all have value < k.
    Only undecided states are examined in each round; the compiled kernel also skips a
    state when no cell that entered the reach set in the last round lies in the hull of
    its successor boxes. ``backend`` as in :func:`safety`.

    With an abstraction whose transitions are computed on demand (a lazy
    ``SymbolicAbstraction``, any :class:`ddma.core.FiniteTransitions` with
    ``explicit = False``) the same sets come from the round-by-round iteration
    (:meth:`ddma.core.FiniteTransitions.reach_avoid_rounds`), which evaluates in each round
    the pairs of the undecided states only and lists no transitions (the controller still
    holds a dense table of allowed inputs).

    ``progress``: progress facts (:class:`ddma.core.ProgressFact`, :mod:`ddma.core.goal.progress`)
    the solver may assume of every run: a run cannot stay for ever in the cells of a fact
    while using only its inputs, so loops there do not stop the controller from winning
    (:meth:`ddma.core.FiniteTransitions.reach_avoid_progress`; R-0061, new, reviewed). The
    controller's ``value`` is then a rank, not a number of steps, and its guarantee carries
    the facts as assumptions (conditional for declared facts).

    ``model_only`` as in :func:`safety`.
    """
    target = np.asarray(target, dtype=bool).ravel()
    avoid = np.zeros_like(target) if avoid is None else np.asarray(avoid, dtype=bool).ravel()
    if target.size != abs_.n_states or avoid.size != abs_.n_states:
        raise ValueError("target and avoid must have one entry per state cell")
    progress = _facts(progress)
    carries = ask_carry_over("reach_avoid", abs_, model_only=model_only)
    res = _finite(abs_).reach_avoid(target, avoid, max_iter, backend, progress=progress)
    return Controller(abs_, res.allowed, res.winning, res.value, progress, res.group, carries)


@dataclass
class GeneralizedBuchiController:
    """Controller made by :func:`generalized_buchi`, with one memory value: the index ``i``
    of the target set it is driving to.

    ``domain``: the winning cells (the same for every memory value). ``reach[i]``: the
    reach controller towards ``goal[i]`` (``goal[i]``: cells of ``targets[i]`` with an
    input whose successors all stay in ``domain``). ``stay`` (n_q, p): the inputs whose
    successors all lie in ``domain``. Use :meth:`step`: in mode ``i`` at a cell of
    ``goal[i]`` it allows the ``stay`` inputs and moves to mode ``i + 1`` (mod k); elsewhere
    it allows ``reach[i]``'s inputs (successors closer to ``goal[i]``) and keeps the mode.
    ``carries`` as in :class:`Controller`.
    """

    abstraction: SymbolicAbstraction
    domain: np.ndarray
    goal: np.ndarray
    reach: list
    stay: np.ndarray
    iterations: int = 0
    progress: tuple = ()
    carries: Any = None

    @property
    def n_goals(self) -> int:
        """Number of target sets k."""
        return len(self.reach)

    def step(self, q: int, mode: int):
        """``(inputs, next_mode)``: the allowed input indices at cell ``q`` in ``mode``
        (empty outside the domain, and for ``q < 0``, a state outside the grid as
        :meth:`ddma.methods.symbolic.GridAbstraction.cell_of` reports it) and the memory value for
        the next step."""
        q, mode = int(q), int(mode)
        if q < 0 or not self.domain[q]:
            return np.zeros(0, np.intp), mode
        if self.goal[mode, q]:
            return np.flatnonzero(self.stay[q]), (mode + 1) % self.n_goals
        return np.flatnonzero(self.reach[mode].allowed[q]), mode

    def transfer(self, record=None) -> tuple:
        """``(answer, guarantee, reason)``: what the controller is worth on the real system of
        ``record`` (a :class:`ddma.core.Abstraction` of the same model; default its own), see
        :func:`ddma.core.cell_controller_guarantee`."""
        from ..core.goal.progress import progress_assumptions
        from ..core.guarantee.guarantees import Assumption, Citation
        from ..core.relation.goals import cell_controller_guarantee

        return cell_controller_guarantee(
            "generalized_buchi", "generalized_buchi", self.abstraction, record,
            sources=(Citation("reissig2017feedback", "Sec. IX-A"),),
            assumptions=(
                Assumption(
                    "conservative_labels",
                    "the cells of the safe set and of the targets lie inside those sets",
                ),
                *progress_assumptions(self.progress),
            ),
            results=("R-0061",) if self.progress else (),
            note="controller that remembers which target is next, from every state whose cell is "
            "in the domain; it reads the cell of the state; the runs of the closed loop never end",
        )  # fmt: skip

    @property
    def guarantee(self):
        """What the controller is worth on the real system: a :class:`ddma.core.Guarantee`, or
        None when nothing is known (:meth:`transfer` gives the reason)."""
        return self.transfer()[1]

    def winning_fraction(self) -> float:
        """Fraction of the state cells in the domain."""
        return float(np.mean(self.domain))


def generalized_buchi(
    abs_: SymbolicAbstraction,
    targets,
    safe: Optional[np.ndarray] = None,
    max_iter: int = 100_000,
    backend: str = "auto",
    progress=(),
    model_only: bool = False,
) -> GeneralizedBuchiController:
    """Cells from which the controller can stay in ``safe`` for ever and visit every set
    of ``targets`` (k flat boolean masks over the cells) infinitely often: the game
    "G safe and GF target_1 and ... and GF target_k" on the abstraction.

    Nested fixed point :math:`\\nu Z.\\, \\bigcap_i \\mu Y.\\, S \\cap
    (\\mathrm{pre}(Y) \\cup (A_i \\cap \\mathrm{pre}(Z)))`, with
    :math:`\\mathrm{pre}(Y)` the cells with an enabled input whose successors all lie in
    :math:`Y` (enabled pairs have successors). This is the formula of
    [reissig2017feedback], Sec. IX-A, which the source obtains from the GR(1) fixed point
    of `bloem2012synthesis`, Sec. 3.2, Eq. (3) (there in vector form, with Bloem's
    predecessor operator). Here each inner least fixed point is
    :func:`reach_avoid` with target :math:`S \\cap A_i \\cap Z \\cap \\mathrm{pre}(Z)`
    and avoid set :math:`\\neg Z` (inner sets kept inside the current :math:`Z`, which
    gives the same greatest fixed point [elementary; argument on the reissig2017 method
    page]); the outer iteration starts from :math:`Z = S` and stops when :math:`Z` no
    longer shrinks. The controller has one memory value, which target is next
    (`bloem2012synthesis`, Sec. 4.1), :class:`GeneralizedBuchiController`. With a feedback
    refinement relation from the
    concrete system, the controller applied to the cell of the concrete state (a
    quantizer) solves the concrete problem from every state whose cells are winning, by
    [reissig2017feedback] Thm. VI.3 when ``targets`` and ``safe`` are the cells inside the
    target sets and the cells inside the safe set.

    ``progress``: progress facts used by every inner reach fixed point
    (:func:`reach_avoid`); each visit to a target then rests on the facts (R-0061, new,
    reviewed). With facts that pass the check, the domain is exactly the set of cells from
    which the controller wins the game in which plays that break a fact count as won
    (R-0061 (g), new, reviewed).

    ``model_only`` as in :func:`safety`.
    """
    targets = np.asarray(targets, bool)
    if targets.ndim == 1:
        targets = targets[None]
    if targets.ndim != 2 or targets.shape[1] != abs_.n_states or targets.shape[0] == 0:
        raise ValueError("targets must be k >= 1 flat masks with one entry per state cell")
    safe = np.ones(abs_.n_states, bool) if safe is None else np.asarray(safe, dtype=bool).ravel()
    if safe.size != abs_.n_states:
        raise ValueError("safe must have one entry per state cell")
    carries = ask_carry_over("generalized_buchi", abs_, model_only=model_only)
    T = _finite(abs_)

    progress = _facts(progress)

    def reach(t, avoid):
        res = T.reach_avoid(t, avoid, max_iter, backend, progress=progress)
        return Controller(abs_, res.allowed, res.winning, res.value, progress, res.group)

    Z = safe.copy()
    rounds = 0
    while rounds < max_iter:
        rounds += 1
        stay = T.pre(Z, among=Z, backend=backend)
        goal = targets & stay[None]
        ctrls = [reach(goal[i], ~Z) for i in range(len(targets))]
        new = Z.copy()
        for c in ctrls:
            new &= c.domain
        if np.array_equal(new, Z):
            break
        Z = new
    else:
        raise RuntimeError("generalized Büchi fixed point did not converge")
    stay_in = T.all_in_among(Z, Z, backend)
    return GeneralizedBuchiController(abs_, Z, goal, ctrls, stay_in, rounds, progress, carries)


def simulate(
    step: Callable[[np.ndarray, np.ndarray, np.random.Generator], np.ndarray],
    controller: Controller,
    x0,
    n_steps: int,
    rng: Optional[np.random.Generator] = None,
    pick: str = "center",
    stop_in: Optional[np.ndarray] = None,
    nominal: Optional[Callable[[np.ndarray], np.ndarray]] = None,
):
    """Closed-loop simulation of the concrete system ``step(x, u, rng) -> x+``.

    With ``nominal`` (a function x -> desired input) the controller acts as a safety
    filter around it (:meth:`Controller.filter`); otherwise inputs are chosen by ``pick``.
    Stops early if the state leaves the controller domain (returns what was simulated)
    or, when ``stop_in`` (a state-cell mask) is given, once the state enters it.
    Returns (states (T+1, n), inputs (T, nu)).
    """
    rng = np.random.default_rng() if rng is None else rng
    xs, us = [np.asarray(x0, dtype=float)], []
    for _ in range(n_steps):
        x = xs[-1]
        if stop_in is not None:
            q = int(_cells_of(controller.abstraction, x)[0])
            if q >= 0 and stop_in[q]:
                break
        if nominal is not None:
            u = controller.filter(x, nominal(x))
        else:
            u = controller(x, pick=pick, rng=rng)
        if u is None:
            break
        us.append(np.asarray(u, dtype=float))
        xs.append(np.asarray(step(x, u, rng), dtype=float))
    nu = controller.abstraction.U.ndim
    return np.array(xs), (np.array(us) if us else np.zeros((0, nu)))
