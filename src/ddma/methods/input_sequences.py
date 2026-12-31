"""Symbolic models without a grid: the last inputs are the state (Zamani, Tkachev and Abate
2017; Zamani, Abate and Girard 2015, Sec. 5.3).

When every mode of a switched system forgets its initial state (incremental stability), the
state after :math:`N` periods depends almost only on the :math:`N` modes applied. So the
finite model needs no lattice of the state space: its states are the sequences
:math:`w = (p_1, \\dots, p_N)` of modes, oldest first, and it has :math:`m^N` states whatever
the dimension :math:`n`.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`F_p`: the flow of mode :math:`p` over one period :math:`\\tau`, or its step map in
  discrete time (as in :mod:`ddma.methods.switched_symbolic`);
- :math:`x_s`: source state; :math:`q_w = F_{p_N} \\circ \\dots \\circ F_{p_1}(x_s)`: the
  point of the sequence :math:`w` [:math:`\\overline H_q(x_q)`];
- :math:`w \\xrightarrow{p} (p_2, \\dots, p_N, p)`: the transitions (a shift);
- :math:`V(x, x') = \\|x - x'\\|_P`: common quadratic incremental Lyapunov function, with
  :math:`\\underline\\alpha = \\sqrt{\\lambda_{\\min}(P)}` and contraction :math:`f < 1` over
  one period (:math:`e^{-\\kappa\\tau}`), from
  :func:`ddma.methods.switched_symbolic.switched_certificate`;
- :math:`g = \\max_{w \\xrightarrow{p} w'} V(F_p(q_w), q_{w'})`: the largest gap of a
  transition [:math:`\\eta` in the Euclidean norm, (5.3)].

The result (theory register R-0150)
-----------------------------------

If :math:`f \\underline\\alpha\\varepsilon + g \\le \\underline\\alpha\\varepsilon`, then
:math:`R = \\{(x, w) : V(x, q_w) \\le \\underline\\alpha\\varepsilon\\}` is an
:math:`\\varepsilon`-approximate bisimulation relation between the sampled system and the
model: `zamani2017scalable` Cor. 5.8 (systems with inputs, without noise) and
`zamani2015switched` Thm. 5.5 (switched systems; without noise). Two sharpenings of ddma
[elementary]: the gap is measured in :math:`V` itself, where the sources bound it by
:math:`\\hat\\gamma(\\eta)`, and it is computed from all transitions. The bound of the
sources' Lemma 5.2 / 5.3, :math:`g \\le f^N \\max_p V(F_p(x_s), x_s)`, shows that it vanishes
as :math:`N` grows (:meth:`SequenceModel.gap_bound`).

The relation covers only the states near some point :math:`q_w`, not a whole box: the sources
restrict the initial states in the same way (Cor. 5.17, Thm. 5.7).

Controllers
-----------

:func:`sequence_safety_controller` and :func:`sequence_reach_controller` solve the model for
the goal contracted by :math:`\\varepsilon` and refine through :math:`R`
(`girard2012controller` Thm. 3.6 and 4.4, which hold for any two approximately bisimilar
systems with shared labels). Two things are special here [elementary]:

- a limit on the switching (for example "never the same light red four times in a row") is a
  set of sequences, so it needs no extra states (``admissible``,
  :meth:`SequenceModel.without_runs`);
- the model has one successor per mode, so a whole run can be planned from the first state
  alone, without measuring the state again (``plan``): the relation is kept by equal modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from .switched_symbolic import (
    CommonReachController,
    CommonSafetyController,
    SwitchedCertificate,
    _safe_points,
    _target_points,
)

__all__ = [
    "SequenceModel",
    "build_sequence_model",
    "source_state",
    "SequenceSafetyController",
    "SequenceReachController",
    "sequence_safety_controller",
    "sequence_reach_controller",
]

ZTA17 = "zamani2017scalable"
ZAG15 = "zamani2015switched"
GIR12 = "girard2012controller"
_CHUNK = 500_000


def _values(certificate, E) -> np.ndarray:
    """``V`` of each row of the differences ``E``."""
    return certificate.norm(0, E)


def _worst(flows, x, certificate) -> float:
    x = np.asarray(x, float)[None]
    return max(float(_values(certificate, np.asarray(F(x), float) - x)[0]) for F in flows)


def source_state(flows: Sequence[Callable], certificate: SwitchedCertificate, start) -> np.ndarray:
    """A source state :math:`x_s` with a small :math:`\\max_p V(F_p(x), x)`
    (`zamani2017scalable` (5.8)), searched from ``start``. The model is right for every
    source state; a better one only makes it more precise."""
    from scipy.optimize import minimize

    x0 = np.asarray(start, float).reshape(-1)
    best, val = x0, _worst(flows, x0, certificate)
    if val == 0:
        return best
    n = len(x0)

    def slack(z):
        x = z[None, :n]
        E = np.concatenate([np.asarray(F(x), float) - x for F in flows])
        return z[n] - (_values(certificate, E) / val) ** 2

    res = minimize(
        lambda z: z[n], np.append(x0, 1.0), method="SLSQP",
        constraints=[{"type": "ineq", "fun": slack}], options={"maxiter": 200, "ftol": 1e-12},
    )  # fmt: skip
    if np.all(np.isfinite(res.x)) and _worst(flows, res.x[:n], certificate) < val:
        best = res.x[:n]
    return best


@dataclass(eq=False)
class SequenceModel:
    """The finite model whose states are the last ``depth`` modes
    (:func:`build_sequence_model`).

    ``points`` (m^N, n): the point :math:`q_w` of each sequence; sequence
    :math:`(p_1, \\dots, p_N)` (modes from 0) has the number
    :math:`\\sum_k p_k m^{N - k}`; ``source``: :math:`x_s`; ``eps``: precision; ``gap``:
    :math:`g`, with the flow error included; ``switched``: the certificate."""

    points: np.ndarray
    depth: int
    source: np.ndarray
    eps: float
    gap: float
    first_step: float
    switched: SwitchedCertificate
    tau: float | None = None
    flow_error: float = 0.0
    flow_error_certified: bool = False

    @property
    def n_modes(self) -> int:
        """Number of modes :math:`m`."""
        return self.switched.n_modes

    @property
    def n_states(self) -> int:
        """Number of sequences, :math:`m^N`."""
        return len(self.points)

    @property
    def inputs(self) -> np.ndarray:
        """The modes ``1..m`` as a column (the shared labels)."""
        return np.arange(1, self.n_modes + 1, dtype=float)[:, None]

    @property
    def successor(self) -> np.ndarray:
        """The number of the sequence after each mode, an array of shape (m^N, m)."""
        s = np.arange(self.n_states, dtype=np.int64)[:, None] * self.n_modes
        return (s + np.arange(self.n_modes)) % self.n_states

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model as the shared finite contract; every synthesis function of ddma accepts
        it. ``successor_sets`` has no effect (one successor per pair)."""
        return DeterministicTransitions(self.successor)

    def sequence(self, state) -> np.ndarray:
        """The modes (``1..m``, oldest first) of the given state numbers, one row each."""
        s = np.atleast_1d(np.asarray(state, np.int64))
        if np.any((s < 0) | (s >= self.n_states)):
            raise ValueError(f"state numbers must be in 0..{self.n_states - 1}")
        m = self.n_modes
        return np.stack([(s // m**k) % m for k in range(self.depth - 1, -1, -1)], axis=1) + 1

    def without_runs(self, mode: int, length: int) -> np.ndarray:
        """Whether each sequence has no ``length`` equal modes ``mode`` (``1..m``) in a row,
        as a mask for ``admissible``."""
        if not (1 <= int(mode) <= self.n_modes) or int(length) < 1:
            raise ValueError("needs a mode in 1..m and a length >= 1")
        if length > self.depth:
            raise ValueError(f"sequences of length {self.depth} cannot show a run of {length}")
        s = np.arange(self.n_states, dtype=np.int64)
        run = np.zeros(self.n_states, np.int64)
        ok = np.ones(self.n_states, bool)
        for _ in range(self.depth):
            s, digit = np.divmod(s, self.n_modes)
            run = np.where(digit == mode - 1, run + 1, 0)
            ok &= run < length
        return ok

    def gap_bound(self) -> float:
        """The sources' bound :math:`f^N \\max_p V(F_p(x_s), x_s)` on the gap of the computed
        points (without the flow error)."""
        return self.switched.step_factor(self.tau) ** self.depth * self.first_step

    def is_published(self) -> bool:
        """Whether the relation rests on the sources alone: continuous time, one Jacobian per
        mode on all of :math:`\\mathbb R^n`, a certified flow."""
        c = self.switched
        return (
            c.time == "continuous"
            and c.region is None
            and all(k == 1 for k in c.n_vertices)
            and self.flow_error_certified
        )

    def relation(self) -> Relation:
        """:math:`R` as a core :class:`~ddma.core.Relation`, the model on the left, the modes
        as shared labels, Euclidean distance, two-sided (every sequence has a successor for
        every mode)."""
        c = self.switched
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(float(self.eps)),
            witness=BallWitness(self.points, c.alpha_lo * self.eps, P=np.asarray(c.P[0], float)),
            interface=InputPoints(self.inputs),
            two_sided=True,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0150)."""
        c = self.switched
        f = c.step_factor(self.tau)
        assumptions = [
            Assumption(
                "mode_jacobians",
                "each mode's Jacobian is the given matrix or lies in the given interval matrix "
                + ("on all of R^n" if c.region is None else "on the region box"),
                certified=False,
            ),
            Assumption("certificate", f"V = ||x - x'||_P contracts by {f:.6g} per period",
                       parameters={"method": c.method}),
            Assumption(
                "gap",
                f"g = {self.gap:.6g} <= (1 - f) alpha_lo eps = "
                f"{(1 - f) * c.alpha_lo * self.eps:.6g}, over all transitions",
            ),
            Assumption("rounding", "floating-point rounding of the checks is not certified",
                       certified=False),
        ]  # fmt: skip
        if c.time == "continuous":
            assumptions.append(
                Assumption(
                    "flow_error",
                    f"the computed flow is within rho = {self.flow_error:.3g} of the true flow",
                    certified=self.flow_error_certified,
                )
            )
        if c.region is not None:
            assumptions.append(
                Assumption("region", "related pairs stay in the region of the Jacobian bounds",
                           certified=False)
            )  # fmt: skip
        published = self.is_published()
        note = "symbolic model whose states are the last inputs (no grid)"
        if not published:
            note += "; rests on ddma's [elementary] steps (R-0150 page)"
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(assumptions),
            sources=(Citation(ZTA17, "Cor. 5.8"), Citation(ZAG15, "Thm. 5.5 without noise")),
            results=("R-0150",),
            status=None if published else "new_unproven",
            note=note,
        )

    def as_abstraction(self, system, mode_inputs=None):
        """The record view: a :class:`ddma.core.Abstraction` from the sampled ``system`` to
        this model (as :meth:`ddma.methods.switched_symbolic.SwitchedSymbolicModel.
        as_abstraction`). ``mode_inputs`` (m, k): the concrete input that selects each mode.
        The state set of ``system`` must hold every point :math:`q_w`; the points are where the
        modes lead and may lie outside a safe box (ValueError)."""
        from ..core import SwitchedSystem
        from ..core.guarantee._views import lattice_as_abstraction

        if isinstance(system, SwitchedSystem) and mode_inputs is None:
            if system.modes.n != self.n_modes:
                raise ValueError(f"the system has {system.modes.n} modes, the model {self.n_modes}")
            mode_inputs = np.arange(self.n_modes, dtype=float)[:, None]
        return lattice_as_abstraction(
            self, system, points=self.points,
            inputs=self.inputs if mode_inputs is None else mode_inputs,
            name="ddma.input_sequences",
            parameters={"eps": float(self.eps), "depth": int(self.depth),
                        "n_modes": int(self.n_modes)},
        )  # fmt: skip


def _step(flows, X, chunk=_CHUNK) -> np.ndarray:
    """The points of the sequences one mode longer than those with points ``X``."""
    out = np.empty((len(X), len(flows), X.shape[1]))
    for a in range(0, len(X), chunk):
        for p, F in enumerate(flows):
            Y = np.asarray(F(X[a : a + chunk]), float)
            out[a : a + chunk, p] = Y.reshape(-1, X.shape[1])
    return out.reshape(-1, X.shape[1])


def _gap(flows, certificate, X, chunk=_CHUNK) -> float:
    """The largest gap over all transitions of the sequences with points ``X``."""
    M, m = len(X), len(flows)
    g = 0.0
    for a in range(0, M, chunk):
        rows = np.arange(a, min(a + chunk, M))
        for p, F in enumerate(flows):
            E = np.asarray(F(X[rows]), float).reshape(len(rows), -1) - X[(rows * m + p) % M]
            v = float(_values(certificate, E).max())
            if not np.isfinite(v):
                raise ValueError("a flow returned values that are not finite")
            g = max(g, v)
    return g


def build_sequence_model(
    flows: Sequence[Callable],
    certificate: SwitchedCertificate,
    source,
    *,
    eps: float | None = None,
    depth: int | None = None,
    tau: float | None = None,
    flow_error: float = 0.0,
    flow_error_certified: bool = False,
    max_states: int = 5_000_000,
) -> SequenceModel:
    """The model whose states are the sequences of the last ``depth`` modes (see the module).

    ``flows[p](X) -> X+`` on rows, as in
    :func:`ddma.methods.switched_symbolic.build_switched_model`; ``certificate``: a common
    function for all modes; ``source``: :math:`x_s` (:func:`source_state` finds a good one).
    Give ``eps`` (then the shortest sequences that reach it), ``depth`` (then the smallest
    :math:`\\varepsilon`), or both (checked). ``flow_error`` :math:`\\rho` adds
    :math:`\\sqrt{\\lambda_{\\max}(P)}\\rho` to every gap."""
    c = certificate
    m = len(flows)
    x = np.asarray(source, float).reshape(-1)
    if not c.common:
        raise ValueError("needs a common Lyapunov function for all modes")
    if m != c.n_modes:
        raise ValueError("give one flow per mode")
    if c.P[0].shape[0] != len(x):
        raise ValueError("the certificate and the source state have different dimensions")
    if not np.all(np.isfinite(x)):
        raise ValueError("the source state must be finite")
    if eps is None and depth is None:
        raise ValueError("give eps or depth")
    if eps is not None and not eps > 0:
        raise ValueError("eps must be positive")
    if depth is not None and (int(depth) != depth or depth < 1):
        raise ValueError("depth must be a whole number >= 1")
    if not flow_error >= 0:
        raise ValueError("flow_error must be >= 0")
    if c.time == "discrete":
        tau = None
    f = c.step_factor(tau)
    room = (1 - f) * c.alpha_lo
    extra = c.alpha_hi * float(flow_error)
    if eps is not None and extra > room * eps:
        raise ValueError("flow_error alone is too large for eps")
    first = _worst(flows, x, c)
    X, N = x[None], 0
    while True:
        if len(X) * m > max_states:
            raise ValueError(
                f"{m}^{N + 1} sequences (max_states {max_states}); raise eps or lower depth"
            )
        X = _step(flows, X)
        N += 1
        if depth is not None and N < depth:
            continue
        g = _gap(flows, c, X) + extra
        need = g / room
        if depth is not None or need <= eps:
            break
    if eps is None:
        eps = need
    elif need > eps * (1 + 1e-12):
        raise ValueError(f"depth {N} gives precision {need:g}, above eps = {eps:g}")
    return SequenceModel(
        X, N, x, float(eps), float(g), first, c, tau, float(flow_error),
        bool(flow_error_certified),
    )  # fmt: skip


def _plan(ctrl, x, steps: int) -> np.ndarray:
    q = int(ctrl.witness(np.asarray(x, float)[None])[0])
    if q < 0:
        raise ValueError("the state is not related to a winning sequence")
    m, M = ctrl.model.n_modes, ctrl.model.n_states
    out = []
    for _ in range(int(steps)):
        if not ctrl.allowed[q].any():
            break
        p = int(np.argmax(ctrl.allowed[q]))
        out.append(p + 1)
        q = (q * m + p) % M
    return np.array(out, dtype=np.int64)


def _refined(model, kind: str, where: str) -> Guarantee:
    return Guarantee(
        SpecificationSatisfied(kind),
        sources=(Citation(GIR12, where), Citation(ZTA17, "Cor. 5.8")),
        depends_on=(model.guarantee,),
        results=("R-0150", "R-0044"),
        note="refinement through R for the goal contracted by eps; one allowed mode of a "
        "related winning sequence is a non-empty part of the source's controller [elementary]",
    )


class SequenceSafetyController(CommonSafetyController):
    """The maximal safety controller of a :class:`SequenceModel`
    (:func:`sequence_safety_controller`): ``winning`` and ``allowed`` over the sequences,
    ``safe_input`` from a measured state, :meth:`plan` without measuring."""

    def plan(self, x, steps: int) -> np.ndarray:
        """``steps`` modes (``1..m``) that keep the system started in ``x`` safe, found from
        ``x`` alone; ValueError when ``x`` is not related to a winning sequence."""
        return _plan(self, x, steps)

    @property
    def guarantee(self) -> Guarantee:
        """Safety from :meth:`contains`: `girard2012controller` Thm. 3.6 on R-0150."""
        return _refined(self.model, "safety", "Thm. 3.6, Lemma 3.2")


class SequenceReachController(CommonReachController):
    """The reach-avoid controller of a :class:`SequenceModel`
    (:func:`sequence_reach_controller`): ``value`` is the number of steps to the target,
    ``reach_input`` acts on a measured state, :meth:`plan` without measuring."""

    def plan(self, x) -> np.ndarray:
        """The modes (``1..m``) that take the system from ``x`` to the target, found from
        ``x`` alone (:meth:`entry_bound` many); ValueError when ``x`` is not related to a
        winning sequence."""
        bound = float(self.entry_bound(np.asarray(x, float)[None])[0])
        return _plan(self, x, bound if np.isfinite(bound) else 0)

    @property
    def guarantee(self) -> Guarantee:
        """Reach-avoid from :meth:`contains` within :meth:`entry_bound` steps:
        `girard2012controller` Thm. 4.4 on R-0150."""
        return _refined(self.model, "reach_avoid", "Thm. 4.4, (4.2), (4.3)")


def _safe_sequences(model, safe, avoid, admissible) -> np.ndarray:
    ok = _safe_points(model, safe, avoid)
    if admissible is not None:
        adm = np.asarray(admissible)
        if adm.dtype != bool or adm.shape != (model.n_states,):
            raise ValueError(f"admissible must hold one yes or no per sequence ({model.n_states})")
        ok &= adm
    return ok


def sequence_safety_controller(
    model: SequenceModel, safe: Box, avoid: Sequence[Box] = (), *, admissible=None
) -> SequenceSafetyController:
    """The maximal controller that keeps the points :math:`q_w` at least
    :math:`\\varepsilon` inside ``safe`` and more than :math:`\\varepsilon` away from every box
    of ``avoid``, so the real system in ``safe`` and out of ``avoid``. ``admissible``
    (m^N,): the sequences the controller may produce (a limit on the switching). It also
    judges the sequence a run starts from, whose modes were never applied; this only leaves
    out start states."""
    ask_carry_over("safety", model)
    res = model.finite_transitions().safety(_safe_sequences(model, safe, avoid, admissible))
    return SequenceSafetyController(
        model, safe, tuple(avoid), res.winning, res.allowed, res.iterations
    )


def sequence_reach_controller(
    model: SequenceModel, safe: Box, target: Box, avoid: Sequence[Box] = (), *, admissible=None
) -> SequenceReachController:
    """The controller that enters ``target`` in the fewest steps of the model while staying in
    ``safe`` and out of ``avoid``, both contracted by :math:`\\varepsilon`; ``admissible`` as in
    :func:`sequence_safety_controller`."""
    ask_carry_over("reach_avoid", model)
    ok = _safe_sequences(model, safe, avoid, admissible)
    res = model.finite_transitions().reach_avoid(ok & _target_points(model, target), ~ok)
    return SequenceReachController(
        model, safe, target, tuple(avoid), res.winning, res.value, res.allowed, res.iterations
    )
