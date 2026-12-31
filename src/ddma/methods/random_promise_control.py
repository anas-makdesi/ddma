"""Controllers of single random parts that keep promises with a probability (core part 14c, R-0241).

A part of a network has random noise, :math:`x^+ = f(x, u, w, \\varsigma)`, and receives :math:`w`
from its neighbours and from outside. :func:`control_random_part` looks for a controller of the
part alone that keeps its contract (:class:`~ddma.core.Contract`, boxes or promises with a time
limit) for ``horizon`` steps with the largest probability it can prove, **whatever** the part
receives inside the assumption, also when that reacts to everything that happened before:

1. a grid on the states and a list of inputs give, for each set of received values that occurs in
   the assumption, a finite model with a lower and an upper bound on the probability of each next
   cell (:func:`~ddma.core.interval_abstraction`, R-0096). A part with finitely many states
   (:class:`FiniteRandomPart`) needs no grid;
2. backward in time, for each cell, monitor state of the own promise and state of the assumption:
   the best input against the worst received value and the worst law (robust dynamic programming,
   ``nilim2005robust``, Thm. 1). The value is 0 where the own promise breaks and on leaving the
   grid.

Kazemi et al. 2024, eqs. (5), (6) (``kazemi2024assume``) have a recursion of the same kind for
reaching a goal, where the controller knows the label of the neighbour's state before it chooses the
input. Here promises are kept up to a last step, and the received value may answer to the input. It
is the version for random parts of :mod:`ddma.methods.promise_control`; ``knows`` has the same
meaning there.

:meth:`RandomPartController.closed_loop` is the part with its controller inside. It is a component
of :func:`ddma.core.interconnect` and brings its contract, with the proven probability, and the
proof with it. :func:`ddma.core.check_contracts` then combines the parts, and the joint model of the
network is never built. The numbers are lower bounds: a small one can mean that the grid is coarse.
They are computed in double precision without outward rounding.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.capability import has
from ..core.finite_model.finite_stochastic import MarkovTransitions
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import interval_abstraction
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box
from ..core.network.contracts import Contract, ContractCheck, _own_disturbances
from ..core.network.promises import Promise, Region, as_promise
from ..core.system.noise import BoxProbability, UniformNoise
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import identity_output
from .promise_control import KNOWS, _ahead, cell_moves

__all__ = [
    "ControlledRandomPart",
    "FiniteRandomPart",
    "RandomPartController",
    "control_random_part",
]


# ------------------------------------------------------------------- the two kinds of parts


class FiniteRandomPart:
    """A part with finitely many states and one law per state, input and received value.

    - ``values`` (S, n): the signal that each state shows to the network;
    - ``received``: boxes of received values; the part moves in the same way for all values of a
      box. Where boxes overlap, every one of them may apply;
    - ``laws``: one array (S, P, S) per box, ``laws[r][q, p, q2]`` the probability of the next
      state ``q2``;
    - ``inputs`` (P, m): the input values; default the numbers 0 to P - 1.

    As a component of a network its state is the number of the state."""

    def __init__(self, values, received, laws, inputs=None, name: str = ""):
        self.values = np.atleast_2d(np.asarray(values, dtype=float))
        S = self.values.shape[0]
        self.received = tuple(received)
        self.laws = tuple(np.asarray(T, dtype=float) for T in laws)
        if not self.received or len(self.received) != len(self.laws):
            raise ValueError("give one law table per box of received values")
        if len({B.dim for B in self.received}) != 1:
            raise ValueError("the boxes of received values must have the same dimension")
        P = self.laws[0].shape[1] if self.laws[0].ndim == 3 else 0
        if P < 1 or any(T.shape != (S, P, S) for T in self.laws):
            raise ValueError(f"each law table must have the shape ({S}, inputs, {S})")
        self.models = tuple(MarkovTransitions.from_dense(T) for T in self.laws)
        self.inputs = np.arange(P)[:, None] if inputs is None else np.asarray(inputs, dtype=float)
        self.inputs = np.atleast_2d(self.inputs).astype(float)
        if self.inputs.shape[0] != P:
            raise ValueError(f"give {P} input values")
        self.n_w, self.name = self.received[0].dim, name
        self.lo = self.hi = self.values
        self.n_cells = S

    def at(self, W: Box) -> tuple:
        """The models for received values in ``W``; ValueError when the boxes do not cover it."""
        rest = [Region.of(W)]
        for B in self.received:
            rest = [piece for R in rest for piece in R.minus(Region.of(B))]
        if rest:
            raise ValueError("the assumption allows received values for which the part has no law")
        meets = [np.all(B.lo <= W.hi) and np.all(B.hi >= W.lo) for B in self.received]
        return tuple(m for m, yes in zip(self.models, meets) if yes)

    # as a component
    def index(self, x) -> np.ndarray:
        """State numbers of component states (rows)."""
        return np.asarray(np.rint(x[:, 0]), dtype=int)

    def meeting(self, S: Box):
        """The states whose numbers lie in the box ``S``; None when ``S`` holds none or leaves the
        numbers."""
        if S.dim != 1 or S.lo[0] < 0 or S.hi[0] > self.n_cells - 1:
            return None
        q = np.arange(int(np.ceil(S.lo[0])), int(np.floor(S.hi[0])) + 1)
        return q if q.size and S.lo[0] == q[0] and S.hi[0] == q[-1] else None

    def shown(self, x) -> np.ndarray:
        """The signals of component states (rows)."""
        return self.values[np.clip(self.index(x), 0, self.n_cells - 1)]

    def step(self, X, U, W, S) -> np.ndarray:
        """Next states for uniform random numbers ``S`` in [0, 1] (rows). Of several boxes that
        hold the received value the first one is used; a value in no box, which only a neighbour
        with a broken promise can send, uses the nearest box."""
        q = self.index(X)
        p = np.argmin(np.abs(U[:, None] - self.inputs[None]).sum(axis=2), axis=1)
        out = np.empty((len(q), 1))
        for r, (row, w) in enumerate(zip(q, W)):
            far = [np.abs(np.clip(w, B.lo, B.hi) - w).max(initial=0.0) for B in self.received]
            law = np.cumsum(self.laws[int(np.argmin(far))][row, p[r]])
            out[r] = min(int(np.searchsorted(law, S[r, 0] * law[-1], "right")), len(law) - 1)
        return out

    def component(self) -> dict:
        """The fields of the part as a :class:`~ddma.core.StochasticSystem`."""
        n = self.values.shape[1]
        return {
            "states": Box([0.0], [self.n_cells - 1.0]),
            "disturbance": None,
            "noise": UniformNoise(Box([0.0], [1.0])),
            "n_z": n,
            "time": None,
            "initial": None,
        }


class _GridPart:
    """A :class:`~ddma.core.StochasticSystem` on a grid, one model per box of received values."""

    def __init__(self, system: StochasticSystem, X, cells, inputs):
        X = system.state_space if X is None else X
        if not isinstance(X, Box) or not np.all(np.isfinite([X.lo, X.hi])):
            raise ValueError("control_random_part needs a bounded box of states (X=)")
        if not has(system.law, BoxProbability):
            raise TypeError(
                "the noise needs known box probabilities (independent coordinates); a law known "
                "only from samples is not covered yet"
            )
        if system.output_map is not identity_output:
            raise ValueError(
                "the part must show its whole state (output map: identity); put another output "
                "into the couplings"
            )
        if system.measurement_noise is not None:
            raise ValueError("a sensor with noise is not covered")
        counts = np.broadcast_to(np.asarray(cells, dtype=int), (X.dim,))
        self.system, self.name = system, system.name
        self.grid = RectangularPartition.uniform(X.lo, X.hi, counts.tolist())
        self.inputs = np.asarray(inputs, dtype=float)
        self.inputs = self.inputs[:, None] if self.inputs.ndim == 1 else self.inputs
        self.n_w = int(system.n_w)
        self.n_cells = self.grid.n_cells
        self.lo, self.hi = self.grid.cell_boxes(np.arange(self.n_cells))
        self._made: dict = {}

    def at(self, W: Box) -> tuple:
        """The model for received values in ``W``."""
        key = (W.lo.tobytes(), W.hi.tobytes())
        if key not in self._made:
            part = self.system.with_disturbance(W) if self.n_w else self.system
            a = interval_abstraction(part, self.grid, FinitePointPartition(self.inputs))
            self._made[key] = (a.abstract.stochastic_transitions(),)
        return self._made[key]

    def index(self, x) -> np.ndarray:
        """Cells of states (rows), -1 outside the grid."""
        inside = self.grid.contains(x)
        out = np.full(len(x), -1)
        if inside.any():
            out[inside] = self.grid.index_of(x[inside])
        return out

    def meeting(self, S: Box):
        """The cells that meet the box ``S``; None when ``S`` leaves the grid."""
        if S.dim != self.grid.lo.size or np.any(S.lo < self.grid.lo) or np.any(S.hi > self.grid.hi):
            return None
        return np.flatnonzero(np.all((self.lo <= S.hi) & (self.hi >= S.lo), axis=1))

    def shown(self, x) -> np.ndarray:
        """The signal is the state."""
        return x

    def step(self, X, U, W, S) -> np.ndarray:
        """The part's own step."""
        return self.system.step(X, U, W, S)

    def component(self) -> dict:
        """The fields of the part as a component."""
        s = self.system
        return {
            "states": s.state_space,
            "disturbance": s.disturbance,
            "noise": s.noise,
            "n_z": int(s.n_x),
            "time": s.time,
            "initial": s.initial,
        }


# ------------------------------------------------------------------------------ the controller


@dataclass(eq=False)
class RandomPartController:
    """The controller found by :func:`control_random_part`.

    ``value`` (cells or states of the part,): from there the contract is kept for ``horizon`` steps
    with at least this probability. ``contract`` and ``knows`` as asked. The controller remembers
    the step number, the monitor state of its own promise and what it knows about the others."""

    part: Any
    contract: Contract
    knows: str
    value: np.ndarray
    initial: tuple
    _policy: list = field(repr=False, default_factory=list)
    _next: dict = field(repr=False, default_factory=dict)
    _assumed: Promise = field(repr=False, default=None)

    @property
    def horizon(self) -> int:
        """The number of steps."""
        return self.contract.horizon

    def probability(self, start: Box) -> float:
        """The probability proven for every start state in the box ``start`` (for a
        :class:`FiniteRandomPart`: the state numbers from ``start.lo`` to ``start.hi``); 0 when some
        start state lies outside the model."""
        q = self.part.meeting(start)
        return 0.0 if q is None else float(self.value[q].min())

    def act(self, memory, x) -> tuple[np.ndarray, np.ndarray]:
        """Inputs for the states ``x`` (rows) and the memories ``(g, m, k)`` (rows) after reading
        them. After the last step, after a broken promise or outside the model: the input with the
        smallest norm, and :math:`g = -1`."""
        M, x = np.array(memory, dtype=int).reshape(-1, 3), np.atleast_2d(np.asarray(x, float))
        choice = np.full(len(M), int(np.argmin(np.linalg.norm(self.part.inputs, axis=1))))
        live = np.flatnonzero((M[:, 0] >= 0) & (M[:, 1] >= 0) & (M[:, 2] < self.horizon))
        g = np.full(len(M), -1)
        if live.size:
            g[live] = as_promise(self.contract.guarantee).read(M[live, 0], self.part.shown(x[live]))
            q = np.full(len(M), -1)
            q[live] = self.part.index(x[live])
            g[q < 0] = -1
            for g2, m, k in {tuple(v) for v in np.c_[g, M[:, 1:]][g >= 0]}:
                rows = (g == g2) & (M[:, 1] == m) & (M[:, 2] == k)
                table = self._policy[k].get((g2, m))
                if table is None:  # this value lies in no region that the model saw
                    g[rows] = -1
                else:
                    choice[rows] = table[q[rows]]
        M[:, 0] = g
        return self.part.inputs[choice], M

    def after(self, memory, w) -> np.ndarray:
        """The memories (rows) after the step in which ``w`` (rows) was received."""
        M, w = np.array(memory, dtype=int).reshape(-1, 3), np.atleast_2d(np.asarray(w, float))
        live = np.flatnonzero(M[:, 0] >= 0)
        if live.size:
            if self.knows == "time":
                M[live, 1] = [self._next[m] for m in M[live, 1]]
            else:
                M[live, 1] = self._assumed.read(M[live, 1], w[live])
        M[M[:, 1] < 0, 0] = -1
        M[:, 2] = np.minimum(M[:, 2] + 1, self.horizon)
        return M

    def closed_loop(self, start: Box | None = None) -> ControlledRandomPart:
        """The part with this controller inside, started in the box ``start`` (default: the initial
        set of the part). Its ``contract`` states the probability proven for ``start``, or the one
        that was asked for."""
        if start is None:
            start = self.part.component()["initial"]
        if not isinstance(start, Box):
            raise TypeError("give the box of start states (start=)")
        return ControlledRandomPart.make(self, start)


@dataclass(frozen=True, kw_only=True)
class ControlledRandomPart(StochasticSystem):
    """A random part with its controller inside: state (state of the part, memory of the
    controller), output the part's signal, received value :math:`w`, no input. Use it in
    :func:`ddma.core.interconnect` with ``reads="output"`` and its own ``contract``; the proof goes
    with it (:meth:`certify_contract`)."""

    controller: Any = None
    start: Any = None
    contract: Any = None
    sealed: Any = None

    @classmethod
    def make(cls, controller: RandomPartController, start: Box) -> ControlledRandomPart:
        """The closed loop of ``controller`` from the box ``start``."""
        part, f = controller.part, controller.part.component()
        n, memory = f["states"].dim, np.array([*controller.initial, 0.0])

        def dynamics(X, U, W, S):
            u, M = controller.act(X[:, n:], X[:, :n])
            return np.hstack([part.step(X[:, :n], u, W, S), controller.after(M, W)])

        contract = controller.contract
        if contract.probability is None:
            p = controller.probability(start)
            contract = dataclasses.replace(contract, probability=p)
        extra = {} if f["time"] is None else {"time": f["time"]}
        loop = cls(
            dynamics=dynamics,
            state_space=Box(np.full(n + 3, -np.inf), np.full(n + 3, np.inf)),
            input_space=Box(np.zeros(0), np.zeros(0)),
            noise=f["noise"],
            disturbance=f["disturbance"],
            n_w=part.n_w,
            output_space=Box(np.full(f["n_z"], -np.inf), np.full(f["n_z"], np.inf)),
            output_map=lambda x: part.shown(np.atleast_2d(x)[:, :n]),
            initial=Box(np.r_[start.lo, memory], np.r_[start.hi, memory]),
            name=part.name,
            controller=controller,
            start=start,
            contract=contract,
            **extra,
        )
        object.__setattr__(loop, "sealed", loop._parts())
        return loop

    def _parts(self) -> tuple:
        """What the proof is about; a copy with another law, step, output or clock loses it."""
        return (
            self.dynamics, self.noise, self.output_map, self.disturbance, self.time,
            self.measurement_noise, self.n_w, self.controller, self.start,
        )  # fmt: skip

    def certify_contract(self, contract, *, reads, initial=None, name="") -> ContractCheck | None:
        """The proof of ``contract`` for this closed loop (:func:`ddma.core.check_component` asks
        this first): the same promises as those the controller was made for, up to the same step or
        an earlier one. None for any other contract."""
        c = self.controller
        made = c.contract
        same = (
            contract.guarantee is made.guarantee
            and contract.disturbances is made.disturbances
            and contract.inputs is None
        )
        if self.sealed is None or any(a is not b for a, b in zip(self.sealed, self._parts())):
            return None
        if not same or reads != "output" or contract.probability is None:
            return None
        if contract.horizon is None or contract.horizon > c.horizon:
            return None
        S = self.initial if initial is None else initial
        n = self.start.dim
        memory = (*c.initial, 0)
        if tuple(S.lo[n:]) != memory or tuple(S.hi[n:]) != memory:
            return None
        p = c.probability(Box(S.lo[:n], S.hi[:n]))
        how = f"dynamic programming over {c.horizon} steps on {c.part.n_cells} states or cells"
        if p >= contract.probability:
            return ContractCheck(name, "component", True, True, how)
        why = f"not decided: proven is only {p:.6g}, promised {contract.probability:.6g} ({how})"
        return ContractCheck(name, "component", True, False, why)


# --------------------------------------------------------------------------------- the search


def _worst(models, V, K: int, P: int) -> np.ndarray:
    """``[state, input]``: the lowest mean of ``V`` over the models (leaving the grid counts 0)."""
    out = np.full((K, P), np.inf)
    for model in models:
        full = np.zeros(model.n_states)
        full[:K] = V
        out = np.minimum(out, model.mean(full, pairs=np.arange(K * P)).reshape(K, P))
    return out


def control_random_part(
    part, contract: Contract, inputs=None, *, cells=None, knows: str = "time", X: Box | None = None
) -> RandomPartController:
    """A controller of one random part that keeps ``contract`` for ``contract.horizon`` steps with
    the largest probability that the model can prove (module docstring).

    ``part``: a :class:`~ddma.core.StochasticSystem` from
    :meth:`~ddma.core.StochasticSystem.from_nominal` whose whole state is shown to the network, with
    ``inputs`` (points) and ``cells`` per axis on the box ``X`` (default: the state set); or a
    :class:`FiniteRandomPart`, which has its own inputs. ``contract.disturbances`` is the assumption
    on :math:`w`; ``contract.inputs`` must be None. ``contract.probability`` may be None: then the
    closed loop promises what was proven.

    A small ``value`` does not prove that no controller is better: the grid may be too coarse."""
    if knows not in KNOWS:
        raise ValueError(f"knows must be one of {KNOWS}")
    if contract.inputs is not None:
        raise ValueError("the controller chooses the input: the contract cannot assume one")
    if contract.horizon is None:
        raise ValueError("a promise with a probability needs a last step: Contract(horizon=...)")
    if isinstance(part, FiniteRandomPart):
        if inputs is not None or cells is not None or X is not None:
            raise ValueError("a FiniteRandomPart has its own states and inputs")
        model, W0 = part, None
    elif isinstance(part, StochasticSystem):
        if inputs is None or cells is None:
            raise ValueError("give the input points and the number of cells per axis")
        model, W0 = _GridPart(part, X, cells, inputs), _own_disturbances(part)
    else:
        raise TypeError("control_random_part needs a StochasticSystem or a FiniteRandomPart")
    G = as_promise(contract.guarantee)
    if G.dim != model.component()["n_z"]:
        raise ValueError("the guarantee must be about the whole signal of the part")
    assumed = W0 if contract.disturbances is None else contract.disturbances
    if assumed is None:
        raise ValueError("a FiniteRandomPart needs an assumption (Contract.disturbances)")
    if contract.disturbances is None:  # say what was assumed: a copy may get another own set
        contract = dataclasses.replace(contract, disturbances=assumed)
    Aw = as_promise(assumed)
    if Aw.dim != model.n_w:
        raise ValueError("the assumption has the wrong dimension")
    ahead, _, m0 = _ahead(Aw, knows, model)
    moves = {g: cell_moves(G, g, model.lo, model.hi) for g in G.reachable()}
    N, K, P = contract.horizon, model.n_cells, len(model.inputs)

    # the pairs (g before the signal is read, m) that can occur at each step
    levels = [{(G.initial, m0)}]
    for _ in range(N):
        levels.append(
            {(t, m2) for g, m in levels[-1] for _, t in moves[g][0] for _, m2 in ahead[m]}
        )
    V = {(g, m): (~moves[g][1]).astype(float) for g, m in levels[N]}
    policy: list = [None] * N
    for k in range(N - 1, -1, -1):
        best, policy[k], new = {}, {}, {}
        for g, m in levels[k]:
            v = (~moves[g][1]).astype(float)
            for where, t in moves[g][0]:
                if (t, m) not in best:
                    Q = np.ones((K, P))  # no received value is allowed any more: nothing is owed
                    for models, m2 in ahead[m]:
                        Q = np.minimum(Q, _worst(models, V[t, m2], K, P))
                    choice = Q.argmax(axis=1)
                    policy[k][t, m] = choice
                    best[t, m] = np.clip(Q[np.arange(K), choice], 0.0, 1.0)
                v = np.where(where, np.minimum(v, best[t, m]), v)
            new[g, m] = v
        V = new
    after = {m: (nxt[0][1] if nxt else -1) for m, nxt in ahead.items()} if knows == "time" else {}
    start = (G.initial, m0)
    return RandomPartController(model, contract, knows, V[start], start, policy, after, Aw)
