"""Signals, behaviours and history states (core change CR-1, requirement 2).

A **signal** is a finite sequence of outputs :math:`y_0, y_1, \\dots, y_K` with time stamps
:math:`t_0 < t_1 < \\dots < t_K` and, optionally, the inputs :math:`u_0, u_1, \\dots` applied
in between (:class:`Signal`). The **behaviour** of a system :math:`T` is the set of output
sequences :math:`H(x_0) H(x_1) \\dots` of its runs from initial states: the finite behaviour
:math:`\\mathcal{B}(T)` (Tabuada 2009, Def. 1.3) and the infinite one
:math:`\\mathcal{B}^\\omega(T)` (Def. 1.4). :math:`T_c` is **behaviourally included** in
:math:`T_a` when :math:`\\mathcal{B}^\\omega(T_c) \\subseteq \\mathcal{B}^\\omega(T_a)`
(Def. 4.1, one common output set). Its **approximate** form asks every behaviour of
:math:`T_c` to be within :math:`\\varepsilon` of one of :math:`T_a`, in the distance of
Girard and Pappas 2007 (TAC), Sec. 4.1: the largest output distance at the same instants,
:math:`d(y, y') = \\sup_k \\rho(y_k, y'_k)` (:func:`signal_distance`; their distance
:math:`d_E` defined before Prop. 4.3; their directed language metric, Def. 4.4, is the least
:math:`\\varepsilon` for which the approximate inclusion holds). Timing mismatches (two
signals that agree up to a small shift in time) are not measured here: they belong to the
durations thread (CR-7).

What this module decides and builds:

- :func:`behaviour_inclusion`: whether a finite system is behaviourally included in another
  (exact or within :math:`\\varepsilon`), with a shortest concrete counterexample signal when
  it is not. Infinite behaviours are decided through finite prefixes (Baier and Katoen 2008,
  Thm. 3.30, after removing the concrete states with no infinite future; an abstract system
  with dead states and the approximate and labelled forms are new, unproven, R-0060).
- :func:`admits`: whether one signal (for example a simulated or measured run of a system
  with an infinite state set) is a behaviour of a finite system, exactly or within
  :math:`\\varepsilon`.
- :func:`history_abstraction`: the finite system whose states are the last :math:`l`
  outputs (the strongest :math:`l`-complete approximation of Moor and Raisch 1999,
  Def. 9, Prop. 10, realised as in their Thm. 12), built from a finite system (with a
  guarantee of behaviour inclusion) or from observed signals (no guarantee for signals not
  observed).
- :func:`as_behaviour_inclusion`: the behaviour inclusion implied by a simulation relation
  (Tabuada 2009, Prop. 4.9; approximate form R-0060).

The guarantee of a history abstraction is an inclusion of behaviours, not a relation between
states: its relation has kind ``behaviour_inclusion`` and no witness.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics import metric as as_metric
from .relations import Distance, Equal, Precision, Relation, RelationError

__all__ = [
    "Signal",
    "signal_distance",
    "InclusionResult",
    "AdmitResult",
    "behaviour_inclusion",
    "admits",
    "live_states",
    "SymbolOutput",
    "HistoryAbstraction",
    "history_abstraction",
    "as_behaviour_inclusion",
]


# ----------------------------------------------------------------------------- signals


@dataclass(frozen=True, eq=False)
class Signal:
    """A finite signal: outputs :math:`y_0, \\dots, y_K` at times :math:`t_0 < \\dots < t_K`,
    and optionally the inputs :math:`u_0, u_1, \\dots` applied between them.

    - ``outputs``: (K+1, n_y) array, row ``k`` is :math:`y_k` (a 1-D array is read as
      K+1 scalar outputs);
    - ``times``: (K+1,) strictly increasing time stamps; None means the steps
      :math:`0, 1, \\dots, K` of a discrete-time system;
    - ``inputs``: None, or (K, n_u) or (K+1, n_u), row ``k`` is the input :math:`u_k`
      applied at :math:`t_k` (for a finite system: input indices);
    - ``name``: a label.

    A signal is a prefix of a behaviour (Tabuada 2009, Def. 1.3: the finite external
    behaviour :math:`y_0 y_1 \\dots y_K`). Signals of systems with inputs keep the inputs
    so that input-output behaviours (Girard and Pappas 2007, Sec. 2.1: external trajectories
    with labels) can be compared as well.
    """

    outputs: Any
    times: Any = None
    inputs: Any = None
    name: str = ""

    def __post_init__(self):
        y = np.asarray(self.outputs)
        if y.dtype.kind not in "biuf":
            raise TypeError("outputs must be numbers (labels can be coded as numbers)")
        y = np.array(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2 or y.shape[0] == 0:
            raise ValueError("outputs must be a non-empty (K + 1, n_y) array")
        y.setflags(write=False)
        object.__setattr__(self, "outputs", y)
        if self.times is not None:
            t = np.array(self.times, dtype=float).reshape(-1)
            if t.size != y.shape[0]:
                raise ValueError(f"{t.size} time stamps for {y.shape[0]} outputs")
            if t.size > 1 and not np.all(np.diff(t) > 0):
                raise ValueError("time stamps must be strictly increasing")
            t.setflags(write=False)
            object.__setattr__(self, "times", t)
        if self.inputs is not None:
            u = np.array(self.inputs)
            if u.ndim == 1:
                u = u.reshape(-1, 1)
            if u.shape[0] not in (y.shape[0] - 1, y.shape[0]):
                raise ValueError(
                    f"{u.shape[0]} inputs for {y.shape[0]} outputs: give K or K + 1 inputs"
                )
            u.setflags(write=False)
            object.__setattr__(self, "inputs", u)

    def __len__(self) -> int:
        return int(self.outputs.shape[0])

    @property
    def stamps(self) -> np.ndarray:
        """The time stamps, or the steps :math:`0, \\dots, K` when none were given."""
        return np.arange(len(self), dtype=float) if self.times is None else self.times

    def prefix(self, n: int) -> Signal:
        """The first ``n`` samples :math:`y_0 \\dots y_{n-1}` (with their times and inputs)."""
        return self.window(0, n)

    def window(self, start: int, length: int) -> Signal:
        """The samples ``start`` to ``start + length - 1`` (times and inputs cut alike)."""
        start, length = int(start), int(length)
        if start < 0 or length < 1 or start + length > len(self):
            raise ValueError(f"window [{start}, {start + length}) outside 0..{len(self)}")
        sl = slice(start, start + length)
        u = None if self.inputs is None else self.inputs[sl]
        t = None if self.times is None else self.times[sl]
        return Signal(self.outputs[sl], t, u, self.name)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "signal",
            "name": self.name,
            "outputs": self.outputs.tolist(),
            "times": None if self.times is None else self.times.tolist(),
            "inputs": None if self.inputs is None else self.inputs.tolist(),
        }

    @classmethod
    def of_states(cls, system, states, inputs=None, times=None, name: str = "") -> Signal:
        """The signal :math:`H(x_0), H(x_1), \\dots` of a run ``states`` (rows) of
        ``system``, read through its output map."""
        xs = np.asarray(states)
        ys = [np.asarray(system.output(x), dtype=float).reshape(-1) for x in xs]
        return cls(np.vstack(ys), times, inputs, name)


def signal_distance(a: Signal, b: Signal, metric: Any = "inf", *, match_inputs=False) -> float:
    """:math:`\\sup_k \\rho(y_k, y'_k)`: the largest distance between the outputs of two
    signals at the same instants (Girard and Pappas 2007, TAC, Sec. 4.1, the metric
    :math:`d_E` on external trajectories, Prop. 4.3; ``metric`` is any
    :class:`~ddma.core.Metric` or a norm name).

    The two signals must have the same length and the same time stamps: a mismatch in timing
    raises ``ValueError`` (distances that allow it are left to the durations thread, CR-7).
    With ``match_inputs`` the distance is :math:`+\\infty` when the inputs differ, as in
    :math:`d_E`, where external trajectories with different labels are infinitely far
    apart; by default inputs are not compared (output behaviours, Tabuada 2009, Def. 4.1).
    """
    if len(a) != len(b):
        raise ValueError(f"signals of different lengths ({len(a)} and {len(b)})")
    if not np.array_equal(a.stamps, b.stamps):
        raise ValueError(
            "the signals have different time stamps; this distance compares outputs at the "
            "same instants (timing mismatches are left to the durations thread, CR-7)"
        )
    if match_inputs:
        ua, ub = a.inputs, b.inputs
        if ua is None or ub is None:
            raise ValueError("match_inputs needs the inputs of both signals")
        k = len(a) - 1  # the inputs between samples; a last input acts after y_K
        if ua[:k].shape != ub[:k].shape or not np.array_equal(ua[:k], ub[:k]):
            return float("inf")
    m = as_metric(metric)
    d = np.asarray(m.distance(a.outputs, b.outputs), dtype=float).reshape(-1)
    return float(d.max())


# ----------------------------------------------------------------------------- finite views


def _finite(system):
    """``(transitions, initial mask, outputs list)`` of a finite system: anything with
    ``finite_transitions()`` or a :class:`~ddma.core.FiniteTransitions` itself (then every
    state is initial and the output is the state index)."""
    from ..finite_model.finite import FiniteTransitions

    if isinstance(system, FiniteTransitions):
        ft, out, init = system, None, None
    elif hasattr(system, "finite_transitions"):
        ft, out, init = system.finite_transitions(), system, system.initial
    else:
        raise TypeError(
            "behaviours are decided for finite systems (a record with finite_transitions(), "
            "such as ddma.core.FiniteTransitionSystem)"
        )
    n = ft.n_states
    mask = _initial_mask(init, getattr(system, "state_space", None), n)
    if out is None:
        ys = [np.array([float(q)]) for q in range(n)]
    else:
        ys = [np.asarray(out.output(q)) for q in range(n)]
        if any(y.dtype.kind not in "biuf" for y in ys):
            raise TypeError(
                "behaviours are compared on numeric outputs: code labels as numbers (for "
                "example cold, fine, hot as -1, 0, 1)"
            )
    return ft, mask, ys


def _initial_mask(init, state_space, n: int) -> np.ndarray:
    """Boolean mask of the initial states :math:`Q_0 \\subseteq \\{0, \\dots, n-1\\}`."""
    from ..geometry.sets import IndexSet

    if init is None or init is state_space or (isinstance(init, IndexSet) and init.n == n):
        return np.ones(n, bool)
    if hasattr(init, "elements"):
        idx = np.asarray(init.elements()).reshape(-1)
    else:
        a = np.asarray(init)
        if a.dtype == bool:
            if a.shape != (n,):
                raise ValueError("an initial-state mask needs one entry per state")
            return a.copy()
        idx = a.reshape(-1)
    if idx.size and (np.any(idx != np.round(idx)) or idx.min() < 0 or idx.max() >= n):
        raise ValueError("initial states must be state indices 0..n-1")
    m = np.zeros(n, bool)
    m[idx.astype(np.intp)] = True
    return m


def _post_lists(ft) -> list[list[np.ndarray]]:
    """``post[q][p]``: the successors :math:`\\Delta(q, p)` (empty when ``p`` is disabled)."""
    en = np.asarray(ft.enabled_mask, bool)
    return [
        [
            np.asarray(ft.successors(q, p), np.intp) if en[q, p] else np.zeros(0, np.intp)
            for p in range(ft.n_inputs)
        ]
        for q in range(ft.n_states)
    ]


def live_states(system) -> np.ndarray:
    """Boolean mask of the states from which an infinite run starts (the greatest set
    :math:`L` with :math:`\\Delta(q, p) \\cap L \\ne \\emptyset` for some input :math:`p` at
    every :math:`q \\in L`). Removing the other states leaves the infinite behaviours
    unchanged and leaves a system with no terminal state, as Baier and Katoen 2008,
    Thm. 3.30 needs [elementary: a run through a removed state is finite]."""
    ft = system if hasattr(system, "enabled_mask") else _finite(system)[0]
    return _live(ft.n_states, _post_lists(ft))


def _live(n: int, post) -> np.ndarray:
    """Live states by a worklist over reverse edges: a state dies when its last successor
    (over all inputs) dies; linear in the number of transitions."""
    succ = [sorted({int(s) for row in post[q] for s in row}) for q in range(n)]
    count = np.array([len(x) for x in succ], np.int64)
    preds = [[] for _ in range(n)]
    for q in range(n):
        for s in succ[q]:
            preds[s].append(q)
    live = np.ones(n, bool)
    work = [q for q in range(n) if count[q] == 0]
    for q in work:
        live[q] = False
    while work:
        s = work.pop()
        for q in preds[s]:
            if live[q]:
                count[q] -= 1
                if count[q] == 0:
                    live[q] = False
                    work.append(q)
    return live


def _matcher(output_match, precision):
    m = Equal() if output_match is None else output_match
    p = Precision() if precision is None else precision
    if not isinstance(m, (Equal, Distance)):
        raise ValueError("behaviours are compared with Equal outputs or a Distance")
    if isinstance(m, Equal) and not p.exact:
        raise ValueError("Equal outputs need epsilon = 0; use Distance for epsilon > 0")
    if p.delta:
        raise ValueError("behaviour inclusion is not stochastic: delta must be 0")
    return m, p


def _match_matrix(ys_left, ys_right, match, precision) -> np.ndarray:
    """``M[i, j]``: output ``i`` of the left system matches output ``j`` of the right one."""
    out = np.zeros((len(ys_left), len(ys_right)), bool)
    if not len(ys_left) or not len(ys_right):
        return out
    shapes = {np.shape(y) for y in ys_left} | {np.shape(z) for z in ys_right}
    eps = precision.epsilon
    if len(shapes) == 1 and (isinstance(match, Equal) or np.ndim(eps) == 0):
        A = np.vstack([np.asarray(y, float).reshape(1, -1) for y in ys_left])
        B = np.vstack([np.asarray(z, float).reshape(1, -1) for z in ys_right])
        for i in range(A.shape[0]):
            if isinstance(match, Equal):
                out[i] = np.all(B == A[i], axis=1)
            else:
                d = np.asarray(match.metric.distance(np.repeat(A[i : i + 1], len(B), 0), B))
                out[i] = d.reshape(-1) <= float(eps)
        return out
    for i, y in enumerate(ys_left):
        for j, z in enumerate(ys_right):
            out[i, j] = match.matches(y, z, precision)
    return out


# ----------------------------------------------------------------------------- inclusion


@dataclass(frozen=True, eq=False)
class InclusionResult:
    """Answer of :func:`behaviour_inclusion`.

    - ``holds``: every behaviour of the left system is matched by one of the right system
      (infinite behaviours when ``horizon`` is None, otherwise finite behaviours with at
      most ``horizon`` steps);
    - ``counterexample``: when it does not hold, a shortest signal of the left system (with
      its input indices) that the right system cannot match; None otherwise;
    - ``states``: the left system's states along the counterexample;
    - ``explored``: number of (state, set of matching right states) pairs visited;
    - ``output_match``, ``precision``, ``match_inputs``, ``horizon``: what was checked.
    """

    holds: bool
    counterexample: Signal | None
    states: tuple
    explored: int
    output_match: Any
    precision: Precision
    match_inputs: bool
    horizon: int | None

    def __bool__(self) -> bool:
        return bool(self.holds)


def behaviour_inclusion(
    concrete,
    abstract,
    output_match=None,
    precision: Precision | None = None,
    *,
    match_inputs: bool = False,
    horizon: int | None = None,
) -> InclusionResult:
    """Decide :math:`\\mathcal{B}^\\omega(T_c) \\subseteq \\mathcal{B}^\\omega(T_a)` for two
    finite systems (Tabuada 2009, Def. 4.1), or its approximate form.

    ``output_match`` is :class:`~ddma.core.Equal` (default) or a
    :class:`~ddma.core.Distance` with a scalar or per-output ``precision``
    :math:`\\varepsilon`: then every behaviour of :math:`T_c` must have a behaviour of
    :math:`T_a` with :math:`\\rho(y_k, y'_k) \\le \\varepsilon` at every step (the largest
    gap at the same instants, Girard and Pappas 2007, TAC, Sec. 4.1). With ``match_inputs``
    the two runs must also use the same input indices at every step (their external
    trajectories with labels); by default only outputs are compared.

    Method: the concrete system is restricted to its live states (:func:`live_states`),
    which keeps its infinite behaviours and leaves no terminal state; then every finite
    behaviour of the restricted system is matched against the finite behaviours of
    :math:`T_a` by tracking the set of abstract states that can have produced the outputs so
    far (a breadth-first search over pairs (concrete state, set of abstract states)). For a
    finite :math:`T_a` without dead states and exact matching, inclusion of finite
    behaviours is equivalent to inclusion of infinite ones (Baier and Katoen 2008,
    Thm. 3.30; Tabuada 2009, proof of Prop. 4.4, :math:`\\mathcal{B}^\\omega = \\lim
    \\mathcal{B}` for finitely branching systems). The same diagonal argument for a
    :math:`T_a` with dead states, with :math:`\\rho \\le \\varepsilon` in place of equality
    and with input labels is new, unproven (R-0060). The search visits at most
    :math:`|Q_c| \\cdot 2^{|Q_a|}` pairs (exponential in the worst case); in practice the
    sets stay small when the outputs of :math:`T_a` tell its states apart.

    With ``horizon`` a non-negative integer, finite behaviours :math:`y_0 \\dots y_k` with
    :math:`k \\le` ``horizon`` of the whole concrete system are compared instead (no
    restriction to live states; Tabuada 2009, Def. 1.3).

    The concrete system may be any finite system record (``finite_transitions()``,
    ``initial``, ``output``); for a system with infinitely many states, test its signals
    with :func:`admits`.
    """
    match, prec = _matcher(output_match, precision)
    ft_c, init_c, ys_c = _finite(concrete)
    ft_a, init_a, ys_a = _finite(abstract)
    if match_inputs and ft_c.n_inputs != ft_a.n_inputs:
        raise ValueError("match_inputs needs the same input indices on both systems")
    if horizon is not None and int(horizon) < 0:
        raise ValueError("horizon must be a non-negative number of steps")
    M = _match_matrix(ys_c, ys_a, match, prec)
    post_c, post_a = _post_lists(ft_c), _post_lists(ft_a)
    keep = live_states(ft_c) if horizon is None else np.ones(ft_c.n_states, bool)
    any_a = [
        np.unique(np.concatenate(row)) if any(r.size for r in row) else np.zeros(0, np.intp)
        for row in post_a
    ]

    def step_abstract(S, p):
        if not S:
            return frozenset()
        rows = [post_a[q][p] for q in S] if match_inputs else [any_a[q] for q in S]
        return frozenset(int(s) for r in rows for s in r)

    parent: dict = {}
    queue: deque = deque()
    fail = None
    for qc in np.flatnonzero(init_c & keep):
        S = frozenset(int(qa) for qa in np.flatnonzero(init_a & M[qc]))
        key = (int(qc), S)
        if key in parent:
            continue
        parent[key] = (None, None, 0)
        if not S:
            fail = key
            break
        queue.append(key)
    while queue and fail is None:
        key = queue.popleft()
        qc, S = key
        depth = parent[key][2]
        if horizon is not None and depth >= int(horizon):
            continue
        for p in range(ft_c.n_inputs):
            succ = post_c[qc][p]
            if not succ.size:
                continue
            T = step_abstract(S, p)
            for qn in succ:
                if not keep[qn]:
                    continue
                Sn = frozenset(q for q in T if M[qn, q])
                nkey = (int(qn), Sn)
                if nkey in parent:
                    continue
                parent[nkey] = (key, p, depth + 1)
                if not Sn:
                    fail = nkey
                    break
                queue.append(nkey)
            if fail is not None:
                break
    cex, states = None, ()
    if fail is not None:
        path, inputs, k = [], [], fail
        while k is not None:
            prev, p, _ = parent[k]
            path.append(k[0])
            if prev is not None:
                inputs.append(p)
            k = prev
        path.reverse()
        inputs.reverse()
        ys = np.vstack([np.asarray(ys_c[q], float).reshape(1, -1) for q in path])
        cex = Signal(ys, inputs=np.asarray(inputs, np.intp) if inputs else None)
        states = tuple(int(q) for q in path)
    return InclusionResult(
        fail is None, cex, states, len(parent), match, prec, bool(match_inputs), horizon
    )


@dataclass(frozen=True, eq=False)
class AdmitResult:
    """Answer of :func:`admits`.

    - ``admitted``: the signal is a finite behaviour of the system (Tabuada 2009, Def. 1.3),
      exactly or within the precision;
    - ``matched``: number of leading samples matched (``len(signal)`` when admitted; the
      first sample that cannot be matched is ``signal.outputs[matched]``);
    - ``extendable``: admitted and some run producing it can go on for ever (so the signal
      is a prefix of an infinite behaviour);
    - ``last``: the states that can have produced the whole matched part, at its last
      sample.
    """

    admitted: bool
    matched: int
    extendable: bool
    last: frozenset

    def __bool__(self) -> bool:
        return bool(self.admitted)


def admits(
    system,
    signal: Signal,
    output_match=None,
    precision: Precision | None = None,
    *,
    match_inputs: bool = False,
) -> AdmitResult:
    """Whether the finite system ``system`` can produce ``signal`` (from an initial state),
    exactly or with every output within :math:`\\varepsilon` (``output_match`` a
    :class:`~ddma.core.Distance`; the largest gap at the same instants).

    The set of states consistent with the outputs so far is propagated forward:
    :math:`S_0 = \\{q \\in Q_0 : y_0 \\sim H(q)\\}`, :math:`S_{k+1} = \\{q' \\in
    \\Delta(S_k, \\cdot) : y_{k+1} \\sim H(q')\\}` [elementary: the definition of a finite
    behaviour, Tabuada 2009, Def. 1.3]. With ``match_inputs`` the signal's inputs are input
    indices of ``system`` and only those transitions are followed. Use it to test signals of
    a system with infinitely many states (simulated or measured runs) against a finite
    abstraction: a signal that is not admitted refutes behaviour inclusion when it is the
    start of a run that can go on for ever (for example a run of a non-blocking plant);
    otherwise it refutes only the inclusion of finite behaviours. Time stamps are not read
    (one sample of the signal is one transition).
    """
    match, prec = _matcher(output_match, precision)
    ft, init, ys = _finite(system)
    post = _post_lists(ft)
    if match_inputs:
        if signal.inputs is None or signal.inputs.shape[0] < len(signal) - 1:
            raise ValueError("match_inputs needs the K inputs of the signal")
        raw = np.asarray(signal.inputs)
        if raw.ndim != 2 or raw.shape[1] != 1:
            raise ValueError("match_inputs needs one input index per step (one column)")
        raw = raw[:, 0]
        if np.any(raw != np.round(raw)) or np.any(raw < 0) or np.any(raw >= ft.n_inputs):
            raise ValueError(f"input indices must be integers in 0..{ft.n_inputs - 1}")
        us = raw.astype(np.intp)
    S = frozenset(q for q in np.flatnonzero(init) if match.matches(signal.outputs[0], ys[q], prec))
    k = 1 if S else 0
    while S and k < len(signal):
        ps = [int(us[k - 1])] if match_inputs else range(ft.n_inputs)
        T = {int(s) for q in S for p in ps for s in post[q][p]}
        Sn = frozenset(q for q in T if match.matches(signal.outputs[k], ys[q], prec))
        if not Sn:
            break
        S = Sn
        k += 1
    ok = k == len(signal)
    ext = ok and bool(_live(ft.n_states, post)[list(S)].any())
    return AdmitResult(ok, k, ext, S if ok else frozenset())


# ----------------------------------------------------------------------------- histories


class SymbolOutput:
    """The output map of a history abstraction: state ``q`` outputs ``symbols[q]``, the last
    output of its string (the current output). ``symbols`` keeps the outputs in the form the
    concrete system gives them, so :class:`~ddma.core.Equal` compares like with like."""

    __name__ = "last_symbol"

    def __init__(self, symbols):
        self.symbols = tuple(np.asarray(s) for s in symbols)

    def __call__(self, q):
        """The output of state(s) ``q``."""
        a = np.asarray(q)
        if a.ndim == 0:
            return self.symbols[int(a)]
        return np.stack([self.symbols[int(i)] for i in a.reshape(-1)])


@dataclass(frozen=True, eq=False)
class HistoryAbstraction:
    """Result of :func:`history_abstraction`.

    - ``system``: the finite system (a :class:`~ddma.core.FiniteTransitionSystem` with one
      input) whose state ``q`` stands for the string ``strings[q]`` of the last at most
      :math:`l` outputs, oldest first, and outputs the last of them;
    - ``strings``: one tuple of symbol indices per state;
    - ``alphabet``: the distinct outputs, symbol ``i`` is ``alphabet[i]``;
    - ``length``: :math:`l`;
    - ``abstraction``: the :class:`~ddma.core.Abstraction` record with the relation
      ``behaviour_inclusion`` when the source was a finite system, None when it was a set
      of observed signals (no guarantee for signals not observed);
    - ``windows``: the number of distinct output strings of length :math:`l + 1` used.
    """

    system: Any
    strings: tuple
    alphabet: tuple
    length: int
    abstraction: Any = None
    windows: int = 0
    source: str = ""
    extra: dict = field(default_factory=dict)

    def state_of(self, outputs) -> int:
        """The state of the string ``outputs`` (rows, oldest first; -1 if it is no state)."""
        a = np.asarray(outputs, dtype=float)
        dim = np.asarray(self.alphabet[0]).size if self.alphabet else 1
        a = a.reshape(-1, dim) if a.ndim <= 1 else a
        keys = [_key(y) for y in a]
        idx = {k: i for i, k in enumerate(_key(a) for a in self.alphabet)}
        try:
            s = tuple(idx[k] for k in keys)
        except KeyError:
            return -1
        return self.extra["index"].get(s, -1)


def _key(y) -> tuple:
    return tuple(np.asarray(y, dtype=float).reshape(-1).tolist())


def _windows_of_finite(system, length: int):
    """Prefixes (from initial states, at most ``length + 1`` outputs) and windows (exactly
    ``length + 1`` outputs, at any time) of the infinite behaviours of a finite system, as
    tuples of symbol keys, with the symbols. Explores the reachable triples (state, last at
    most ``length`` outputs, whether the run is still within its first ``length``
    outputs) of the live part."""
    ft, init, ys = _finite(system)
    live = live_states(ft)
    post = _post_lists(ft)
    keys = [_key(y) for y in ys]
    sym = {}
    for q in range(ft.n_states):
        sym.setdefault(keys[q], ys[q])
    nxt = [sorted({int(s) for row in post[q] for s in row if live[s]}) for q in range(ft.n_states)]
    prefixes, windows = set(), set()
    seen, queue = set(), deque()
    for q in np.flatnonzero(init & live):
        item = (int(q), (keys[q],), True)
        prefixes.add(item[1])
        if item not in seen:
            seen.add(item)
            queue.append(item)
    while queue:
        q, tail, start = queue.popleft()
        for s in nxt[q]:
            w = tail + (keys[s],)
            if start:
                prefixes.add(w)
            if len(w) == length + 1:
                windows.add(w)
            item = (s, w[-length:], start and len(w) <= length)
            if item not in seen:
                seen.add(item)
                queue.append(item)
    return prefixes, windows, sym


def _windows_of_signals(signals, length: int, from_start: bool):
    prefixes, windows, sym = set(), set(), {}
    for sg in signals:
        ks = [_key(y) for y in sg.outputs]
        for y, k in zip(sg.outputs, ks):
            sym.setdefault(k, np.asarray(y))
        starts = [0] if from_start else range(len(ks))
        for t in starts:
            for r in range(1, min(len(ks) - t, length + 1) + 1):
                prefixes.add(tuple(ks[t : t + r]))
        for t in range(0, len(ks) - length):
            windows.add(tuple(ks[t : t + length + 1]))
    return prefixes, windows, sym


def history_abstraction(
    source,
    length: int,
    *,
    output_space=None,
    from_start: bool = True,
    name: str = "T_hist",
) -> HistoryAbstraction:
    """The finite system whose states are the last at most ``length`` (:math:`l`) outputs.

    Its states are the output strings :math:`(y_{k-r+1}, \\dots, y_k)` with
    :math:`1 \\le r \\le l` and its output is the last symbol :math:`y_k`. It starts in the
    one-symbol strings :math:`(y_0)` that the source can start with, and moves

    - from a string of length :math:`r < l` to the longer string :math:`(\\dots, y_k,
      y_{k+1})` when that string of :math:`r + 1` outputs starts a behaviour of the source
      (start-up);
    - from a string :math:`(y_{k-l+1}, \\dots, y_k)` to :math:`(y_{k-l+2}, \\dots,
      y_{k+1})` when the :math:`l + 1` outputs :math:`(y_{k-l+1}, \\dots, y_{k+1})` occur
      somewhere in a behaviour of the source.

    This is the past-induced state machine of Moor and Raisch 1999, Sec. 3, eqs. (5)-(9),
    which realises the strongest :math:`l`-complete approximation :math:`\\mathcal{B}_l` of
    the source's behaviour (Def. 9, Prop. 10, Thm. 12): every behaviour of the source is a
    behaviour of this system, and :math:`\\mathcal{B}_{l+1} \\subseteq \\mathcal{B}_l`
    (Cor. 11), so a longer memory never gives more behaviours. Moor and Raisch state both
    for time-invariant behaviours (a finite system with :math:`X_0 = X`); reading the
    windows "at any time" and the start-up strings "from an initial state" extends both
    facts to any initial set, new, unproven (R-0060).

    ``source``:

    - a finite system (``finite_transitions()``, ``initial``, ``output``): the strings are
      computed from its infinite behaviours (its live part), and ``abstraction`` is an
      :class:`~ddma.core.Abstraction` with the relation ``behaviour_inclusion``
      (:math:`\\mathcal{B}^\\omega(T) \\subseteq \\mathcal{B}^\\omega(T_{hist})`, equal
      outputs) and its guarantee;
    - an iterable of :class:`Signal` (observed runs, for example simulated or measured
      readings): the strings are those observed. With ``from_start`` (default) each signal
      is read as a run from an initial state, so its first outputs give the start-up
      strings; with ``from_start=False`` the signals are read as pieces of runs of a
      time-invariant system (any state may start a run, Moor and Raisch, Def. 7), so every
      observed string of at most :math:`l + 1` outputs is also a start-up string. The
      result then has no guarantee for signals not observed (``abstraction`` is None):
      data-driven versions with a confidence level (Coppola, Peruffo and Mazo 2023;
      Banse et al. 2025) are not built here.

    ``output_space``: the output set of the abstraction; by default the source's output
    set for a finite system (so behaviours compare in one common output set) and the
    observed symbols (a :class:`~ddma.core.FiniteSet`) for signals.

    The number of states is at most :math:`\\sum_{r=1}^{l} |Y|^r` for :math:`|Y|` distinct
    outputs. A state with no successor (a string seen only at the end of a signal) is
    blocking.
    """
    from ..finite_model.finite import ExplicitTransitions
    from ..geometry.sets import FiniteSet
    from ..guarantee.abstractions import Abstraction, Method
    from ..guarantee.guarantees import Citation, Guarantee, RelationHolds
    from ..system.systems import FiniteTransitionSystem

    length = int(length)
    if length < 1:
        raise ValueError("length l must be at least 1")
    from ..finite_model.finite import FiniteTransitions as _FT

    if isinstance(source, _FT):  # outputs are the state indices, as in _finite
        from ..geometry.sets import FiniteSet
        from ..system.systems import PointOutput

        pts = np.arange(source.n_states, dtype=float).reshape(-1, 1)
        source = FiniteTransitionSystem(
            model=source, output_space=FiniteSet(pts), output_map=PointOutput(pts)
        )
    finite = hasattr(source, "finite_transitions")
    if finite:
        prefixes, windows, sym = _windows_of_finite(source, length)
        kind = "finite system"
    else:
        signals = list(source) if isinstance(source, Iterable) else None
        if not signals or not all(isinstance(s, Signal) for s in signals):
            raise TypeError("source must be a finite system or an iterable of Signal")
        prefixes, windows, sym = _windows_of_signals(signals, length, from_start)
        kind = "observed signals"
    alphabet_keys = sorted(sym)
    sid = {k: i for i, k in enumerate(alphabet_keys)}
    alphabet = tuple(sym[k] for k in alphabet_keys)

    def code(h):
        return tuple(sid[k] for k in h)

    strings, index = [], {}

    def state(s):
        if s not in index:
            index[s] = len(strings)
            strings.append(s)
        return index[s]

    edges = set()
    starts = set()
    for h in prefixes:
        c = code(h)
        if len(c) == 1:
            starts.add(state(c))
        if 2 <= len(c) <= length:
            edges.add((state(c[:-1]), state(c)))
        if len(c) == length + 1:
            edges.add((state(c[:-1]), state(c[1:])))
    for h in windows:
        c = code(h)
        edges.add((state(c[:-1]), state(c[1:])))
    n = len(strings)
    succ = [[] for _ in range(n)]
    for a, b in sorted(edges):
        succ[a].append(b)
    enabled = np.array([[bool(s)] for s in succ], bool).reshape(n, 1)
    lens = [len(s) for s in succ]
    ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.array([b for s in succ for b in s], np.int64)
    ft = ExplicitTransitions(enabled, ptr, idx)
    if output_space is None:
        if finite:
            output_space = source.output_space
        else:
            output_space = FiniteSet(
                np.vstack([np.asarray(a, float).reshape(1, -1) for a in alphabet])
            )
    out = SymbolOutput([alphabet[s[-1]] for s in strings])
    init = np.zeros(n, bool)
    init[sorted(starts)] = True
    system = FiniteTransitionSystem(
        model=ft,
        output_space=output_space,
        initial=init,
        output_map=out,
        name=name,
    )
    abstraction = None
    if finite:
        relation = Relation("behaviour_inclusion", "concrete", Equal())
        X0_all = bool(_finite(source)[1].all())
        results = ("R-0059",) if X0_all else ("R-0059", "R-0060")
        g = Guarantee(
            RelationHolds(relation),
            sources=(
                Citation("moor1999supervisory", "Def. 9, Prop. 10, Thm. 12, eqs. (5)-(9)"),
                Citation("tabuada2009verification", "Def. 1.4, Def. 4.1"),
            ),
            results=results,
            note=(
                "strongest l-complete approximation of the source's behaviour, l = "
                f"{length}" + ("" if X0_all else "; source with X_0 != X: new, unproven (R-0060)")
            ),
        )
        abstraction = Abstraction(
            source,
            system,
            relation,
            (g,),
            Method(
                "ddma.core.history_abstraction",
                (Citation("moor1999supervisory", "Sec. 3"),),
                {"length": length},
            ),
        )
    return HistoryAbstraction(
        system,
        tuple(strings),
        alphabet,
        length,
        abstraction,
        len(windows),
        kind,
        {"index": dict(index)},
    )


# ----------------------------------------------------------------------------- relations


def as_behaviour_inclusion(abstraction):
    """The behaviour inclusion :math:`\\mathcal{B}^\\omega(T_c) \\subseteq
    \\mathcal{B}^\\omega(T_a)` implied by the simulation relation of ``abstraction``
    (:math:`T_c \\preceq_S T_a`, concrete on the left): Tabuada 2009, Prop. 4.9 for an
    exact relation; for an approximate one (a :class:`~ddma.core.Distance` and precision
    :math:`\\varepsilon`) every concrete behaviour is within :math:`\\varepsilon` of an
    abstract one at every step, by the same proof with the output condition of Def. 9.2.
    For non-blocking systems this is Girard and Pappas 2007, TAC, Thm. 4.20 with one input
    label; ddma cites R-0060 (new, unproven), which states it for any systems and any output
    match (scalar or per-output precision).

    Returns a new :class:`~ddma.core.Abstraction` on the same two systems whose relation has
    kind ``behaviour_inclusion`` and whose guarantee depends on the simulation's guarantees.
    """
    from ..guarantee.abstractions import Abstraction, Method
    from ..guarantee.guarantees import Citation, Guarantee, RelationHolds

    r = abstraction.relation
    if r is None or r.kind != "simulation" or r.left != "concrete":
        raise RelationError(
            "a behaviour inclusion follows from a simulation relation with the concrete "
            "system on the left (Tabuada 2009, Prop. 4.9)"
        )
    if not isinstance(r.output_match, (Equal, Distance)):
        raise RelationError("only equal outputs or a distance carry over to behaviours")
    if r.precision.per_step:
        raise RelationError("a per-step precision has no behaviour form here")
    rel = Relation(
        "behaviour_inclusion", "concrete", r.output_match, Precision(r.precision.epsilon)
    )
    exact = r.precision.exact
    g = Guarantee(
        RelationHolds(rel),
        sources=(
            Citation(
                "tabuada2009verification", "Prop. 4.9" if exact else "Prop. 4.9 with Def. 9.2"
            ),
        ),
        depends_on=tuple(abstraction.guarantees),
        results=("R-0059",) if exact else ("R-0059", "R-0060"),
        note="behaviour inclusion implied by a simulation relation",
    )
    return Abstraction(
        abstraction.concrete,
        abstraction.abstract,
        rel,
        (g,),
        Method("ddma.core.as_behaviour_inclusion", parameters={"from": abstraction.method.name}),
        (abstraction,),
    )
