"""Symbolic models without a grid, with sequences of different lengths (Girard and Gössler
2020).

As in :mod:`ddma.methods.input_sequences`, the states of the finite model are the last modes of
an incrementally stable switched system. Here their number is not fixed: a short sequence
stands for a large set of states, a long one for a small set. A controller that keeps the
system safe is searched with short sequences first; longer ones are built only where the short
ones are not precise enough. The model is never built as a whole.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`F_p`: the flow of mode :math:`p` over one period; :math:`x_s`: source state;
- :math:`w = (p_1, \\dots, p_k)`, oldest first [the source writes the newest first], with
  :math:`N_1 \\le k \\le N_2`; :math:`q_w = F_{p_k} \\circ \\dots \\circ F_{p_1}(x_s)`
  [:math:`y(w)`];
- :math:`V(x, x') = \\|x - x'\\|_P` with contraction :math:`f < 1` over one period
  [:math:`e^{-\\kappa\\tau}`; :math:`\\gamma = 1` in (4) for this :math:`V`];
- :math:`g`: the largest gap :math:`V(F_p(q_w), q_{w'})` over the transitions between
  sequences of length :math:`N_1` [:math:`\\eta^{N_1}(x_s)`, (7)];
- :math:`r_k = f^{k - N_1} g / (1 - f)`: the radius of the sequences of length :math:`k` (6);
- :math:`w \\xrightarrow{(p, l)} w'`: append :math:`p` and keep the last :math:`l` modes,
  :math:`N_1 \\le l \\le \\min(k + 1, N_2)`;
- a sequence is *coarser* than :math:`w` when it is an end piece of :math:`w` [prefix order].

The results (theory register R-0150, part 3)
--------------------------------------------

- :math:`R = \\{(w, x) : V(x, q_w) \\le r_{|w|}\\}` is a bisimulation relation between the
  model and the sampled system (`girard2020safety` Thm. 2), and a coarser sequence stands for
  a larger set of states (Lemma 1).
- So a sequence is controllable as soon as a coarser one is, and the controller that always
  goes to the coarsest controllable sequences wins from the same start states as the most
  permissive one (Lemma 3, Thm. 4, Sec. 4.1.2). :func:`adaptive_safety_controller` computes
  the sequences this controller reaches.
- A limit on the switching is a finite automaton that reads the modes (Sec. 3.5, Cor. 2):
  :class:`SwitchingRule`.

The search is the source's Algorithms 1 and 2 with two corrections (R-0150 page): as printed
they can report a sequence as uncontrollable at every length although a longer one is
controllable, and then miss start states.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from .input_sequences import _gap, _step
from .switched_symbolic import SwitchedCertificate

__all__ = [
    "AdaptiveSequences",
    "adaptive_sequences",
    "SwitchingRule",
    "ControlledPart",
    "SequenceBalls",
    "AdaptiveSafetyController",
    "adaptive_safety_controller",
]

GG20 = "girard2020safety"
_GOOD, _REFINE, _BAD = 1, 2, 3
_SLACK = 1e-12  # relative; a start state that the search accepts is found again


@dataclass(frozen=True)
class SwitchingRule:
    """A limit on the switching as a finite automaton (`girard2020safety` Sec. 3.5).

    ``next_state[q][p - 1]``: the automaton state after mode ``p`` in state ``q``, -1 when the
    mode is not allowed there; ``start``: the state before the first mode."""

    next_state: tuple
    start: int = 0

    def __post_init__(self):
        T = np.asarray(self.next_state)
        if T.ndim != 2 or not T.size or not np.issubdtype(T.dtype, np.integer):
            raise ValueError("next_state must be a table of whole numbers, one row per state")
        if T.min() < -1 or T.max() >= len(T) or not 0 <= self.start < len(T):
            raise ValueError("next_state and start must name rows of the table (or -1)")
        object.__setattr__(self, "next_state", tuple(tuple(int(v) for v in r) for r in T))

    @property
    def n_modes(self) -> int:
        """Number of modes the rule reads."""
        return len(self.next_state[0])

    @classmethod
    def allowed_pairs(cls, pairs) -> SwitchingRule:
        """The rule "mode ``j`` may follow mode ``i`` only where ``pairs[i - 1][j - 1]``"; every
        mode with a possible successor may come first."""
        A = np.asarray(pairs, bool)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("pairs must be a square table, one row and column per mode")
        m = len(A)
        to = np.arange(1, m + 1)
        first = np.where(A.any(axis=1), to, -1)
        return cls(tuple(map(tuple, np.vstack([first, np.where(A, to, -1)]))))

    @classmethod
    def without_modes(cls, n_modes: int, modes: Sequence[int]) -> SwitchingRule:
        """The rule that never uses the given ``modes`` (``1..m``)."""
        out = {int(p) for p in modes}
        if not out <= set(range(1, n_modes + 1)):
            raise ValueError(f"modes must be in 1..{n_modes}")
        return cls((tuple(-1 if p in out else 0 for p in range(1, n_modes + 1)),))


@dataclass(eq=False)
class AdaptiveSequences:
    """The model whose states are the last :math:`N_1` to :math:`N_2` modes
    (:func:`adaptive_sequences`). A state is written ``(k, s)``: length ``k`` and number
    :math:`s = \\sum_i p_i m^{k - i}` (modes from 0), as in
    :class:`~ddma.methods.input_sequences.SequenceModel`. Points are computed on demand."""

    flows: tuple
    switched: SwitchedCertificate
    source: np.ndarray
    min_depth: int
    max_depth: int
    gap: float
    tau: float | None = None
    exact_flow: bool = False
    _short: tuple = field(default=(), repr=False)  # the points of the lengths 0..N_1
    _children: dict = field(default_factory=dict, repr=False)

    @property
    def n_modes(self) -> int:
        """Number of modes :math:`m`."""
        return len(self.flows)

    @property
    def n_states(self) -> int:
        """Number of sequences of the whole model, :math:`\\sum_{k=N_1}^{N_2} m^k`."""
        return sum(self.n_modes**k for k in range(self.min_depth, self.max_depth + 1))

    def radius(self, k: int) -> float:
        """:math:`r_k`, the radius in :math:`V` of the sequences of length ``k`` (6)."""
        if not self.min_depth <= k <= self.max_depth:
            raise ValueError(f"lengths are {self.min_depth}..{self.max_depth}")
        f = self.switched.step_factor(self.tau)
        return f ** (k - self.min_depth) * self.gap / (1 - f)

    def halfwidths(self, k: int) -> np.ndarray:
        """Half the sides of the bounding box of :math:`R(w)` for sequences of length ``k``."""
        return self.radius(k) * np.sqrt(np.diag(np.linalg.inv(np.asarray(self.switched.P[0]))))

    def point(self, k: int, s: int) -> np.ndarray:
        """:math:`q_w` of the sequence ``(k, s)``, any length from 0."""
        k, s = int(k), int(s)  # Python integers: s can need more than 64 bits
        if k < len(self._short):
            return self._short[k][s]
        m, todo = self.n_modes, [(k, s)]
        # walk back to the longest beginning of the sequence that is known, then forward
        while todo[-1][0] > len(self._short) and (todo[-1][0] - 1, todo[-1][1] // m) not in (
            self._children
        ):
            todo.append((todo[-1][0] - 1, todo[-1][1] // m))
        for a, b in reversed(todo):
            before = (a - 1, b // m)
            if before not in self._children:
                self._children[before] = _step(self.flows, self.point(*before)[None])
        return self._children[k - 1, s // m][s % m]

    def sequence(self, k: int, s: int) -> tuple:
        """The modes (``1..m``, oldest first) of the sequence ``(k, s)``."""
        m, s = self.n_modes, int(s)
        return tuple(s // m ** (k - 1 - i) % m + 1 for i in range(k))

    def successor(self, k: int, s: int, mode: int, length: int) -> tuple[int, int]:
        """The state after ``mode`` (``1..m``) that keeps the last ``length`` modes."""
        if not self.min_depth <= length <= min(k + 1, self.max_depth):
            raise ValueError("the length must be in N_1..min(k + 1, N_2)")
        if not 1 <= mode <= self.n_modes:
            raise ValueError("needs a mode in 1..m")
        return length, (int(s) * self.n_modes + mode - 1) % self.n_modes**length

    def related(self, k: int, s: int, x) -> bool:
        """Whether the state ``x`` belongs to the sequence: :math:`V(x, q_w) \\le r_k`."""
        e = np.asarray(x, float).reshape(1, -1) - self.point(k, s)
        return bool(self.switched.norm(0, e)[0] <= self.radius(k) * (1 + _SLACK))

    def assumptions(self) -> tuple:
        """What the relation :math:`R` rests on, for the guarantees of the controllers."""
        c = self.switched
        out = [
            Assumption(
                "mode_jacobians",
                "each mode's Jacobian is the given matrix or lies in the given interval matrix "
                + ("on all of R^n" if c.region is None else "on the region box"),
                certified=False,
            ),
            Assumption("certificate", "V = ||x - x'||_P contracts by "
                       f"{c.step_factor(self.tau):.6g} per period",
                       parameters={"method": c.method}),
            Assumption("gap", f"g = {self.gap:.6g} over all transitions between sequences of "
                       f"length {self.min_depth}"),
            Assumption("exact_flow", "the flows are the true flows of the modes",
                       certified=self.exact_flow),
            Assumption("rounding", "floating-point rounding of the flows, the points, the gap and "
                       "the checks is not certified",
                       certified=False),
        ]  # fmt: skip
        return tuple(out)

    def is_published(self) -> bool:
        """Whether the relation rests on the source alone: continuous time, one Jacobian per
        mode, the true flows, and :math:`N_1 \\ge 2` (Thm. 2 assumes it; the source says
        without proof that :math:`N_1 = 1` is similar)."""
        c = self.switched
        return (
            c.time == "continuous"
            and c.region is None
            and self.min_depth >= 2
            and all(k == 1 for k in c.n_vertices)
            and self.exact_flow
        )


def adaptive_sequences(
    flows: Sequence[Callable],
    certificate: SwitchedCertificate,
    source,
    *,
    min_depth: int,
    max_depth: int,
    tau: float | None = None,
    exact_flow: bool = False,
    max_states: int = 5_000_000,
) -> AdaptiveSequences:
    """The model whose states are the sequences of the last ``min_depth`` to ``max_depth``
    modes (see the module).

    ``flows``, ``certificate`` (a common function for all modes), ``source`` and ``tau`` as in
    :func:`~ddma.methods.input_sequences.build_sequence_model`; ``exact_flow``: the flows are
    the true flows, not a numerical approximation (true for affine modes). Only the gap of the
    shortest sequences is computed here, over their :math:`m^{N_1 + 1}` transitions (at most
    ``max_states``)."""
    c = certificate
    x = np.asarray(source, float).reshape(-1)
    if not c.common:
        raise ValueError("needs a common Lyapunov function for all modes")
    if c.region is not None:
        raise ValueError(
            "needs a certificate on all of R^n: the points of the sequences may leave the region "
            "(the controllers of build_sequence_model check the region state by state)"
        )
    if len(flows) != c.n_modes:
        raise ValueError("give one flow per mode")
    if c.P[0].shape[0] != len(x):
        raise ValueError("the certificate and the source state have different dimensions")
    if not np.all(np.isfinite(x)):
        raise ValueError("the source state must be finite")
    if int(min_depth) != min_depth or int(max_depth) != max_depth:
        raise ValueError("the lengths must be whole numbers")
    if not 1 <= min_depth <= max_depth:
        raise ValueError("needs 1 <= min_depth <= max_depth")
    if len(flows) ** (min_depth + 1) > max_states:
        raise ValueError(f"min_depth {min_depth} has too many transitions (max_states)")
    if c.time == "discrete":
        tau = None
    short = [x[None]]
    for _ in range(int(min_depth)):
        short.append(_step(flows, short[-1]))
    g = _gap(flows, c, short[-1])
    return AdaptiveSequences(
        tuple(flows), c, x, int(min_depth), int(max_depth), float(g), tau, bool(exact_flow),
        tuple(short),
    )  # fmt: skip


@dataclass(frozen=True, eq=False)
class SequenceBalls(BallWitness):
    """The relation :math:`V(x, q_w) \\le r_{|w|}` as a witness: a
    :class:`~ddma.core.BallWitness` with one radius per state (``radii``) in one norm."""

    radii: object = None

    def __post_init__(self):
        super().__post_init__()
        r = np.asarray(self.radii, float)
        if r.shape != (len(self.centers),) or self.per_point != 1:
            raise ValueError("radii needs one entry per centre")
        object.__setattr__(self, "radii", r)
        # the base class holds the largest ball, which bounds the others
        if len(r) and r.max() > self.radius[0]:
            raise ValueError("radius must be the largest of radii")

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in the ball of the abstract state ``x_a`` (an index)."""
        s = int(np.asarray(x_a).reshape(-1)[0])
        if not 0 <= s < self.n_states:
            return False
        return bool(self.distance(x_c, [s])[0] <= self.radii[s] * (1 + 1e-12))

    def related(self, x_c) -> np.ndarray:
        """All abstract states related to the concrete state ``x_c``, as indices."""
        s = super().related(x_c)
        return s[self.distance(x_c, s) <= self.radii[s] * (1 + 1e-12)]

    def halfwidths(self, states=None) -> np.ndarray:
        """Half-widths of the bounding box of each ball (all states when ``states`` is None)."""
        s = np.arange(self.n_states) if states is None else np.asarray(states, int).reshape(-1)
        return self.radii[s][:, None] * np.sqrt(np.diag(np.linalg.inv(self.P[0])))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**super().to_dict(), "radii": sorted({float(r) for r in self.radii})}


class ControlledPart:
    """The controllable sequences of an :class:`AdaptiveSafetyController` with their moves, as a
    finite model of its own: the part of the whole model that the search built. State ``i`` is
    the ``i``-th key of ``moves``."""

    def __init__(self, ctrl: AdaptiveSafetyController):
        if not ctrl.moves:
            raise ValueError("no controllable sequence was found")
        self.model = m = ctrl.model
        self.states = tuple(ctrl.moves)
        number = {z: i for i, z in enumerate(self.states)}
        self.points = np.array([m.point(k, s) for k, s, _ in self.states])
        self.radii = np.array([m.radius(k) for k, _, _ in self.states])
        self.successor = np.full((len(self.states), m.n_modes), -1, dtype=np.int64)
        for i, z in enumerate(self.states):
            for p, t in ctrl.moves[z].items():
                self.successor[i, p - 1] = number[t]

    @property
    def n_states(self) -> int:
        """Number of controllable sequences."""
        return len(self.states)

    @property
    def inputs(self) -> np.ndarray:
        """The modes ``1..m`` as a column (the shared labels)."""
        return np.arange(1, self.model.n_modes + 1, dtype=float)[:, None]

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The moves as the shared finite contract (one successor per allowed mode)."""
        return DeterministicTransitions(self.successor)

    def relation(self) -> Relation:
        """:math:`R` between this part (left) and the sampled system: the real system answers
        every move by the same mode. The precision is that of the shortest sequence in it."""
        c, r = self.model.switched, float(self.radii.max())
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(r / c.alpha_lo),
            witness=SequenceBalls(self.points, r, P=np.asarray(c.P[0], float), radii=self.radii),
            interface=InputPoints(self.inputs),
            two_sided=False,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0150)."""
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=self.model.assumptions(),
            sources=(Citation(GG20, "Thm. 2, Cor. 2, Prop. 3"),),
            results=("R-0150",),
            status=None if self.model.is_published() else "new_unproven",
            note="the controllable sequences of different lengths, no grid",
        )

    def as_abstraction(self, system, mode_inputs=None):
        """The record view: a :class:`ddma.core.Abstraction` from the sampled ``system`` to
        this part (as :meth:`ddma.methods.switched_symbolic.SwitchedSymbolicModel.
        as_abstraction`). ``mode_inputs`` (m, k): the concrete input that selects each mode."""
        from ..core import SwitchedSystem
        from ..core.guarantee._views import lattice_as_abstraction

        m = self.model
        if isinstance(system, SwitchedSystem) and mode_inputs is None:
            if system.modes.n != m.n_modes:
                raise ValueError(f"the system has {system.modes.n} modes, the model {m.n_modes}")
            mode_inputs = np.arange(m.n_modes, dtype=float)[:, None]
        return lattice_as_abstraction(
            self, system, points=self.points,
            inputs=self.inputs if mode_inputs is None else mode_inputs,
            name="ddma.adaptive_sequences",
            parameters={"min_depth": m.min_depth, "max_depth": m.max_depth,
                        "n_modes": m.n_modes, "gap": m.gap},
        )  # fmt: skip


@dataclass(eq=False)
class AdaptiveSafetyController:
    """The safety controller of :func:`adaptive_safety_controller`.

    A state is ``(k, s, q)``: the sequence ``(k, s)`` of the model and the state ``q`` of the
    switching rule. ``moves``: for each controllable state that was reached, its allowed modes
    (``1..m``) with the state each one leads to. ``starts``: the coarsest controllable start
    states. ``explored``: how many states the search looked at."""

    model: AdaptiveSequences
    safe: Box
    avoid: tuple
    rule: SwitchingRule
    coarsest: bool
    starts: tuple
    moves: dict
    explored: int

    @property
    def n_states(self) -> int:
        """Number of controllable states that were reached."""
        return len(self.moves)

    @property
    def lengths(self) -> tuple[int, int] | None:
        """The shortest and the longest sequence among them; None when there are none."""
        ks = [k for k, _, _ in self.moves]
        return (min(ks), max(ks)) if ks else None

    @cached_property
    def _trees(self) -> list:
        """Per length: a k-d tree of the points of the start sequences, in coordinates where
        :math:`V` is the Euclidean distance, their numbers in ``starts``, and the radius."""
        from scipy.spatial import cKDTree

        out = []
        ks = np.array([z[0] for z in self.starts], int)
        for k in np.unique(ks):
            rows = np.flatnonzero(ks == k)
            Y = np.array([self.model.point(*self.starts[i][:2]) for i in rows])
            out.append(
                (cKDTree((Y - self.model.source) @ self._root), rows, self.model.radius(int(k)))
            )
        return out

    @cached_property
    def _root(self) -> np.ndarray:
        return np.linalg.cholesky(np.asarray(self.model.switched.P[0], float))

    def witness(self, x) -> np.ndarray:
        """For each row of ``x``: the number in ``starts`` of a start state that contains it, the
        shortest one, -1 when there is none."""
        X = np.atleast_2d(np.asarray(x, float))
        out = np.full(len(X), -1, dtype=np.int64)
        ok = np.all(np.isfinite(X), axis=1)
        for tree, rows, r in self._trees:
            left = np.flatnonzero(ok & (out < 0))
            if not left.size:
                break
            d, i = tree.query((X[left] - self.model.source) @ self._root)
            hit = d <= r * (1 + _SLACK)
            out[left[hit]] = rows[i[hit]]
        return out

    def start_state(self, x):
        """A start state that contains ``x``, or None."""
        i = int(self.witness(x)[0])
        return None if i < 0 else self.starts[i]

    def contains(self, x) -> np.ndarray:
        """For each row of ``x``: whether a start state contains it."""
        return self.witness(x) >= 0

    def safe_input(self, x) -> np.ndarray:
        """(k, 1): a mode for each row of ``x``, NaN outside the start states. Applying it and
        measuring again keeps the system safe for ever when every reached sequence is also a
        start sequence: no switching rule with several states, and all sequences as starts
        (``start=None``). Other controllers need :meth:`plan`, which remembers the sequence."""
        if len(self.rule.next_state) > 1 or not self._all_starts:
            raise ValueError("this controller needs memory: use plan")
        w = self.witness(x)
        out = np.full((len(w), 1), np.nan)
        for i in np.flatnonzero(w >= 0):
            out[i, 0] = next(iter(self.moves[self.starts[w[i]]]))
        return out

    def controlled_part(self) -> ControlledPart:
        """The controllable sequences and their moves as a finite model of its own, with its
        relation to the sampled system (:meth:`ControlledPart.as_abstraction` for the record)."""
        return ControlledPart(self)

    @cached_property
    def _all_starts(self) -> bool:
        first = set(self.starts)
        return all(z in first for z in self.moves)

    def plan(self, x, steps: int, choose: Callable | None = None) -> np.ndarray:
        """``steps`` modes (``1..m``) that keep the system started in ``x`` safe, found from
        ``x`` alone. ``choose(state, modes)`` picks one of the allowed modes (default: the
        first). ValueError when no start state contains ``x``."""
        z = self.start_state(x)
        if z is None:
            raise ValueError("the state is not in a controllable start sequence")
        out = []
        for _ in range(int(steps)):
            go = self.moves[z]
            p = next(iter(go)) if choose is None else choose(z, tuple(go))
            out.append(p)
            z = go[p]
        return np.array(out, dtype=np.int64)

    @property
    def guarantee(self) -> Guarantee:
        """From every state of a start sequence, any run of :attr:`moves` keeps the real
        system in ``safe`` and out of ``avoid`` at the sampling times, for ever."""
        published = self.model.is_published()
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=self.model.assumptions(),
            sources=(Citation(GG20, "Thm. 2, Lemma 1, Lemma 3, Cor. 2, Prop. 3"),),
            results=("R-0150",),
            status=None if published else "new_unproven",
            note="sequences of different lengths, no grid; safety is judged on the bounding "
            "box of R(w), which only makes it stricter for boxes",
        )


def adaptive_safety_controller(
    model: AdaptiveSequences,
    safe: Box,
    avoid: Sequence[Box] = (),
    *,
    rule: SwitchingRule | None = None,
    start=None,
    one_start: bool = False,
    coarsest: bool = True,
    max_explored: int = 2_000_000,
) -> AdaptiveSafetyController:
    """Keep the system in ``safe`` and out of the boxes ``avoid`` at the sampling times, with
    sequences as short as possible.

    ``rule``: a limit on the switching. ``start``: rows of start states; the search then begins
    from the sequences that contain one of them (None: from all sequences). ``one_start``:
    stop at the first controllable sequence of each start state, enough to control the system
    from there; a start state in none has no controller at these lengths. ``coarsest``: from
    each sequence keep only the moves to the shortest controllable sequences (the source's
    :math:`T^\\natural`); with False every mode keeps its move to the shortest controllable
    sequence it can reach (:math:`T^\\#`), which allows more and explores more. Both win from
    the same start states."""
    m, N1, N2 = model.n_modes, model.min_depth, model.max_depth
    n = len(model.source)
    for B in (safe, *avoid):
        if len(B.lo) != n:
            raise ValueError("the boxes and the system have different dimensions")
    rule = SwitchingRule(((0,) * m,)) if rule is None else rule
    if rule.n_modes != m:
        raise ValueError("the switching rule and the model have different numbers of modes")
    if start is not None:
        start = np.atleast_2d(np.asarray(start, float))
        if start.shape[1] != n or not np.all(np.isfinite(start)):
            raise ValueError("start needs finite states of the system, one per row")

    half = {k: model.halfwidths(k) for k in range(N1, N2 + 1)}
    lo, hi = np.asarray(safe.lo, float), np.asarray(safe.hi, float)
    boxes = [(np.asarray(B.lo, float), np.asarray(B.hi, float)) for B in avoid]
    status: dict = {}
    moves: dict = {}

    def judge(k, s) -> int:
        """0: R(w) is safe; else whether longer sequences can still be safe."""
        x, h = model.point(k, s), half[k]
        a, b = x - h, x + h
        if np.all(a >= lo) and np.all(b <= hi):
            if not any(np.all(b >= c) and np.all(a <= d) for c, d in boxes):
                return 0
        outside = np.any(b < lo) or np.any(a > hi)
        inside = any(np.all(a >= c) and np.all(b <= d) for c, d in boxes)
        return _BAD if outside or inside or k == N2 else _REFINE

    def known(z):
        """The status of ``z``, also from a coarser sequence that is bad at every length."""
        st = status.get(z)
        if st is None:
            k, s, q = z
            for j in range(N1, k):
                if status.get((j, s % m**j, q)) == _BAD:
                    return _BAD
        return st

    class Frame:
        """One state on the current path: its open modes, level by level."""

        __slots__ = ("z", "length", "open", "queue", "go", "refine", "wait")

        def __init__(self, z):
            k, s, q = z
            self.z, self.length = z, N1
            self.open = [p for p in range(m) if rule.next_state[q][p] >= 0]
            self.queue, self.go, self.refine = list(self.open), {}, False
            self.wait = None

    def search(root) -> bool:
        """Whether ``root`` is controllable: a depth-first search for a safe loop."""
        path: list = []
        on_path: set = set()

        def enter(z):
            """True or False when known, None when ``z`` was put on the path."""
            if z in on_path:
                return True
            st = known(z)
            if st is not None:
                return st == _GOOD
            if len(status) >= max_explored:
                raise ValueError(f"more than {max_explored} sequences (max_explored)")
            bad = judge(z[0], z[1])
            if bad:
                status[z] = bad
                return False
            path.append(Frame(z))
            on_path.add(z)
            return None

        ans = enter(root)
        if ans is not None:
            return ans
        while True:
            fr = path[-1]
            k, s, q = fr.z
            if ans is not None and fr.wait is not None:
                p, t = fr.wait
                fr.wait = None
                if ans:
                    fr.go[p + 1] = t
                    fr.open.remove(p)
                elif known(t) == _BAD:
                    fr.open.remove(p)
                elif t[0] == min(k + 1, N2):
                    fr.refine = True
            if not fr.queue:
                top = min(k + 1, N2)
                if fr.length < top and fr.open and not (coarsest and fr.go):
                    fr.length += 1
                    fr.queue = list(fr.open)
                else:
                    if fr.go:
                        status[fr.z], ans = _GOOD, True
                        moves[fr.z] = fr.go
                    else:
                        status[fr.z] = _REFINE if fr.refine and k < N2 else _BAD
                        ans = False
                    path.pop()
                    on_path.discard(fr.z)
                    if not path:
                        return ans
                    continue
            p = fr.queue.pop(0)
            L = fr.length
            fr.wait = (p, (L, (s * m + p) % m**L, rule.next_state[q][p]))
            ans = enter(fr.wait[1])

    def candidates(x, k, seqs) -> list:
        """The given sequences of length ``k`` that contain the start state ``x`` (None: all),
        the best one last."""
        if x is None:
            return [(k, v) for v in reversed(seqs)]
        v = model.switched.norm(0, x - np.array([model.point(k, t) for t in seqs]))
        near = np.argsort(-v, kind="stable")
        return [(k, seqs[i]) for i in near if v[i] <= model.radius(k)]

    starts: dict = {}
    for x in (None,) if start is None else start:
        todo = candidates(x, N1, range(m**N1))
        while todo:
            k, s = todo.pop()
            z = (k, s, rule.start)
            if search(z):
                starts[z] = None
                if one_start and x is not None:
                    break
            elif k < N2 and known(z) != _BAD:
                # one more mode at the old end
                todo += candidates(x, k + 1, [p * m**k + s for p in range(m)])
    return AdaptiveSafetyController(
        model, safe, tuple(avoid), rule, bool(coarsest), tuple(starts), moves, len(status)
    )
