"""Finite models of a plant controlled over a network (Zamani, Mazo, Khaled and Abate 2018).

The sensor sends the state :math:`x_k` at every sampling instant, the controller answers with
an input :math:`u_k`, and both packets cross a network: each arrives after a number of
sampling periods between a known least and a known largest delay, and may arrive out of order
(an older packet that arrives after a newer one is thrown away). `zamani2018symbolic` builds
the finite model of the whole loop from *any* finite model of the plant, with one map
:math:`\\mathcal L` ((4.6), Sec. 4.2): the state of the loop holds the last states, the last
inputs and the delays of their packets.

**What is here.**

- :class:`NetworkDelays`: the bounds on the delays and on consecutive lost packets.
- :func:`network_model`: the map :math:`\\mathcal L` on a finite transition system, with
  delays that vary (Sec. 4.2).
- :func:`network_transition_count`: the number of transitions of the model with constant
  delays, without building it (the numbers of the source's Table 1).
- :class:`DelayedInputTransitions`: the game that is left when every packet is held until
  its largest delay (the source's Sec. 6.2). There the past states in :math:`\\mathcal L` no
  longer influence the future, so its states are pairs of a plant state and the inputs on
  their way (R-0149, item 4; Chen et al. 2018 for games on graphs).
- :func:`network_reach_avoid`, :func:`network_safety`, :func:`network_recurrence`: synthesis,
  including the first instants, in which nothing has arrived yet.
- :class:`NetworkController`: the controller that runs behind the network. It computes the
  present state from the newest packet, the model and the inputs it sent (Sec. 6.2, Case 1
  with a deterministic finite model and quantized packets, Case 2 with the plant's exact step).
- :func:`simulate_network`: the loop with explicit packets, random delays and losses.

**Three places where ddma departs from the source** (R-0149, literature errata):

1. *Timing.* In the source's state tuple the oldest of the :math:`N` stored states is
   :math:`x_{k-N+1}`, but at time :math:`k` a packet with delay :math:`N` has only brought
   :math:`x_{k-N}` (its own (4.4)). ``timing="received"`` (default) stores one state more;
   ``timing="source"`` is the tuple as printed.
2. *Relation.* Thm. 5.1 is stated for alternating simulations in which the plant's input may
   depend on the plant's state. It then fails as soon as one input can be applied for more than
   one period; it holds when the same
   input is used on both sides, the source's modified condition (iii) of Sec. 5.1, which
   every feedback refinement relation has. Everything here rests on feedback refinement.
3. *Lost input packets.* A lost packet can not be held until its largest delay. Input packets
   here repeat the last inputs, as many as may be lost in a row.

The controller needs a plant without disturbance and packets with the exact state: otherwise the
present state is not a function of the packets. The source leaves synthesis with partial
information to later work (Remark 6.2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..core.finite_model.finite import (
    DeterministicTransitions,
    ExplicitTransitions,
    FiniteTransitions,
    _mask,
    as_finite,
)
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over
from ..synthesis.controllers import _cells_of, generalized_buchi, reach_avoid, safety

__all__ = [
    "DelayedInputTransitions",
    "NetworkController",
    "NetworkDelays",
    "NetworkModel",
    "newest_arrived",
    "network_model",
    "network_reach_avoid",
    "network_recurrence",
    "network_safety",
    "network_transition_count",
    "simulate_network",
]

ZMKA = "zamani2018symbolic"

#: the dummy symbol q of the source: no state was sent yet
NOTHING = -1


def _interval(v, name) -> tuple[int, int]:
    lo, hi = (v, v) if np.isscalar(v) else v
    if int(lo) != lo or int(hi) != hi or not 0 <= lo <= hi:
        raise ValueError(f"{name} must be integers 0 <= least <= largest, got {v!r}")
    return int(lo), int(hi)


@dataclass(frozen=True)
class NetworkDelays:
    """Bounds on the network, in sampling periods.

    ``sensor``, ``actuator``: ``(least, largest)`` delay of a packet that arrives, or one
    number for a constant delay (:math:`[N_{min}^{sc}; N_{max}^{sc}]`,
    :math:`[N_{min}^{ca}; N_{max}^{ca}]` of `zamani2018symbolic`, Sec. 4). ``sensor_losses``,
    ``actuator_losses``: the most packets lost in a row on that channel. A lost packet acts as
    one with a delay larger by that number: by then a newer packet has arrived (the source's
    remark in Sec. 4, after Heemels and van de Wouw 2010; R-0149, item 5)."""

    sensor: Any = (1, 1)
    actuator: Any = (1, 1)
    sensor_losses: int = 0
    actuator_losses: int = 0

    def __post_init__(self):
        object.__setattr__(self, "sensor", _interval(self.sensor, "sensor"))
        object.__setattr__(self, "actuator", _interval(self.actuator, "actuator"))
        for name in ("sensor_losses", "actuator_losses"):
            n = getattr(self, name)
            if not np.isscalar(n):
                raise ValueError(f"{name} must be one number, the most packets lost in a row")
            object.__setattr__(self, name, _interval(n, name)[0])

    @property
    def sensor_steps(self) -> int:
        """The delay every state packet is brought to: largest delay plus losses."""
        return self.sensor[1] + self.sensor_losses

    @property
    def actuator_steps(self) -> int:
        """The delay every input packet is brought to: largest delay plus losses."""
        return self.actuator[1] + self.actuator_losses


def newest_arrived(delays, first: int = 1) -> int:
    """The age of the newest packet that has arrived: the least :math:`\\ell` with
    :math:`N_\\ell \\le \\ell`, where ``delays[i]`` is the delay of the packet sent
    ``first + i`` periods ago. This is :math:`N_{max} - \\lambda(\\cdot)` of
    `zamani2018symbolic`, (4.2) and (4.5) (there from Cloosterman et al. 2009, Lemma 1);
    raises ``ValueError`` when none has arrived (some delay exceeds the bound)."""
    for i, d in enumerate(delays):
        if d <= first + i:
            return first + i
    raise ValueError("no packet has arrived: a delay exceeds the length of the memory")


class NetworkModel(ExplicitTransitions):
    """The finite model of the loop made by :func:`network_model`, an explicit transition
    system on the reachable states.

    ``states``: one tuple ``(xs, us, sensor_delays, actuator_delays)`` per state, newest
    first (``xs`` holds :data:`NOTHING` where no state was sent yet); ``plant_state``: the
    present state of the plant (the source's output map :math:`H_b`, before :math:`H_a`);
    ``waiting``: no state has reached the controller, so the last input is repeated;
    ``initial``: indices of the initial states; ``timing``: which tuple was used."""

    def __init__(self, states, enabled, ptr, idx, waiting, initial, delays, timing):
        super().__init__(enabled, ptr, idx, check=False)
        self.states = list(states)
        self.plant_state = np.array([s[0][0] for s in self.states], np.int64)
        self.waiting = np.asarray(waiting, bool)
        self.initial = np.asarray(initial, np.int64)
        self.delays, self.timing = delays, timing


def network_model(
    plant,
    delays: NetworkDelays,
    *,
    initial=None,
    initial_inputs=None,
    timing: str = "received",
    max_states: int = 200_000,
) -> NetworkModel:
    """The map :math:`\\mathcal L` of `zamani2018symbolic` ((4.6), Sec. 4.2) on a finite
    transition system ``plant``, restricted to the states reachable from the initial ones.

    A state holds the last states of the plant, the inputs on their way and the delays of
    all these packets. A transition with input :math:`u` moves the plant with the newest
    input that has arrived, stores :math:`u`, and gives the two new packets any delays within
    the bounds (nondeterministic). While no state has reached the controller only the last
    input can be sent again.

    ``initial``: plant states to start from (default: all); ``initial_inputs``: inputs held
    before the first packet (default: all). ``timing``: ``"received"`` stores
    :math:`x_k, \\dots, x_{k-N}`, so that a state packet of delay :math:`N` counts from the
    instant it arrives; ``"source"`` stores :math:`x_k, \\dots, x_{k-N+1}` as printed, which
    lets the controller act on each state one period early (R-0149, item 3). The first
    equals the second with both sensor bounds raised by one. ``delays`` with losses are
    widened to the largest delay plus the losses (R-0149, item 5).

    A pair is disabled when some choice of the delays would apply an input the plant does
    not have at its state (the source assumes that every input is enabled, Remark 3.4)."""
    T = as_finite(plant)
    if timing not in ("received", "source"):
        raise ValueError("timing must be 'received' or 'source'")
    s_lo, s_hi = delays.sensor[0], delays.sensor_steps
    a_lo, a_hi = delays.actuator[0], delays.actuator_steps
    if timing == "received":
        s_lo, s_hi = s_lo + 1, s_hi + 1
    elif s_lo < 1:
        raise ValueError("the source's tuple has no place for a sensor delay of 0")
    n_p = T.n_inputs
    q0 = range(T.n_states) if initial is None else [int(q) for q in np.ravel(initial)]
    u0 = range(n_p) if initial_inputs is None else [int(u) for u in np.ravel(initial_inputs)]
    empty = (NOTHING,) * (s_hi - 1)
    n_u = max(1, a_hi)  # at least the last input, which is sent again while nothing arrives
    index: dict = {}
    states: list = []

    def number(s):
        k = index.get(s)
        if k is None:
            if len(states) >= max_states:
                raise ValueError(f"more than max_states = {max_states} reachable states")
            k = index[s] = len(states)
            states.append(s)
        return k

    first = [
        number(((q,) + empty, (u,) * n_u, (s_hi,) * s_hi, (a_hi,) * a_hi)) for q in q0 for u in u0
    ]
    rows, enabled, waiting = [], [], []
    post: dict = {}
    k = 0
    while k < len(states):
        xs, us, ds, da = states[k]
        k += 1
        wait = xs[newest_arrived(ds) - 1] == NOTHING
        waiting.append(wait)
        en = np.zeros(n_p, bool)
        for u in range(n_p):
            succ: list = []
            ok = not wait or u == us[0]
            for d_new in range(a_lo, a_hi + 1) if ok else ():
                age = newest_arrived((d_new,) + da, first=0)
                p = u if age == 0 else us[age - 1]
                if (xs[0], p) not in post:
                    post[xs[0], p] = [int(z) for z in T.successors(xs[0], p)]
                nxt = post[xs[0], p]
                if not nxt:
                    ok = False
                    break
                us_n, da_n = ((u,) + us)[:n_u], ((d_new,) + da)[:a_hi]
                for ds_new in range(s_lo, s_hi + 1):
                    ds_n = (ds_new,) + ds[:-1]
                    succ += [((z,) + xs[:-1], us_n, ds_n, da_n) for z in nxt]
            en[u] = ok
            rows.append(np.array(sorted({number(s) for s in succ}) if ok else [], np.int64))
        enabled.append(en)
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    return NetworkModel(
        states, np.array(enabled), ptr, np.concatenate(rows), waiting, first, delays, timing
    )


def network_transition_count(plant, sensor: int, actuator: int, input_codes=None) -> int:
    """The number of transitions of :math:`\\mathcal L` with constant delays ``sensor`` and
    ``actuator`` (at least 1, the source's tuple), counted without building the model: over
    the tuples whose stored states follow each other under *some* input (the initial tuples
    with the dummy symbol are not counted),

    .. math:: M^{N^{ca}}\\; \\mathbf 1^\\top E^{N^{sc} - 1} d,

    with :math:`E` the 0-1 matrix "q' is a successor of q", :math:`d(q)` the number of
    transitions that leave :math:`q` and :math:`M` the number of inputs [elementary].

    ``input_codes``: count :math:`M` input codes instead of the plant's inputs. The numbers of
    Table 1 of `zamani2018symbolic` are reproduced with :math:`M` the next power of two (16
    codes for 9 inputs), so they count codes that stand for no input. Exact integers."""
    if sensor < 1 or actuator < 1:
        raise ValueError("sensor and actuator must be at least 1 (the source's tuple)")
    T = as_finite(plant)
    M = T.n_inputs if input_codes is None else int(input_codes)
    ptr, idx = T.rows()
    src = np.repeat(np.arange(T.n_states * T.n_inputs) // T.n_inputs, np.diff(ptr))
    out = np.bincount(src, minlength=T.n_states)
    edges = np.unique(src * np.int64(T.n_states) + idx)
    a, b = np.divmod(edges, T.n_states)
    # exact: Python integers when the count could leave 64 bits
    big = float(T.n_states) * float(max(1, out.max(initial=0))) ** sensor > 2.0**62
    count = np.ones(T.n_states, object if big else np.int64)
    for _ in range(sensor - 1):
        new = np.zeros_like(count)
        np.add.at(new, b, count[a])
        count = new
    return int((count * out).sum()) * M**actuator


class DelayedInputTransitions(FiniteTransitions):
    """The plant with every input applied ``delay`` periods after it is chosen: states
    :math:`(q, u_1, \\dots, u_d)` with :math:`u_i` the input chosen :math:`i` periods ago,

    .. math:: (q, u_1, \\dots, u_d) \\xrightarrow{u} (q', u, u_1, \\dots, u_{d-1}), \\qquad
              q' \\in \\Delta(q, u_d).

    This is :math:`\\mathcal L` for constant delays without its past states, which influence
    nothing once the first packet has arrived (R-0149, item 4). State number:
    :math:`q M^d + \\sum_i u_i M^{d-i}`. No table is stored; the operator on all pairs costs
    :math:`M^d` evaluations of the plant's (its fast paths are used)."""

    explicit = False

    def __init__(self, plant, delay: int):
        self.plant = as_finite(plant)
        self.delay = int(delay)
        if self.delay < 0:
            raise ValueError("delay must be at least 0")
        self.width = self.plant.n_inputs**self.delay

    @property
    def n_states(self) -> int:
        """:math:`|Q| M^d`."""
        return self.plant.n_states * self.width

    @property
    def n_inputs(self) -> int:
        """:math:`M`, the plant's inputs."""
        return self.plant.n_inputs

    def number(self, q, us=()) -> np.ndarray:
        """State number of plant state(s) ``q`` with the inputs ``us`` on their way
        (newest first)."""
        if len(us) != self.delay:
            raise ValueError(f"us must hold {self.delay} inputs, newest first")
        k = np.asarray(q, np.int64)
        for u in us:
            k = k * self.n_inputs + np.asarray(u, np.int64)
        return k

    def lift(self, mask) -> np.ndarray:
        """A mask over plant states as a mask over this system's states (the source's
        :math:`\\hat A = \\{x_* : H_*(x_*) \\in A\\}`, Sec. 6.1)."""
        return np.repeat(_mask(mask, self.plant.n_states), self.width)

    @property
    def enabled_mask(self) -> np.ndarray:
        """A row per state, a column per input: is the input applied now enabled at ``q``?"""
        en = np.asarray(self.plant.enabled_mask, bool)
        if self.delay == 0:
            return en
        # state = (q, tail, u_d): one row per q, repeated for every tail
        now = np.repeat(en, self.width // self.n_inputs, axis=0).reshape(-1)
        return np.repeat(now[:, None], self.n_inputs, axis=1)

    def successors(self, q: int, p: int) -> np.ndarray:
        """The states :math:`(q', u, u_1, \\dots, u_{d-1})`."""
        q, p = int(q), int(p)
        if self.delay == 0:
            return self.plant.successors(q, p)
        rest, now = divmod(q, self.n_inputs)
        T = self.width // self.n_inputs
        x, tail = divmod(rest, T)
        nxt = np.asarray(self.plant.successors(x, now), np.int64)
        return nxt * self.width + p * T + tail

    def n_transitions(self) -> int:
        """:math:`M^d` times the plant's transitions."""
        return self.plant.n_transitions() * self.width

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """``good[(q, u_1..u_d), u]``: :math:`\\Delta(q, u_d) \\times (u, u_1, \\dots,
        u_{d-1}) \\subseteq W`, one evaluation of the plant's operator per
        :math:`(u, u_1, \\dots, u_{d-1})`."""
        if self.delay == 0:
            return self.plant.all_in(W, backend)
        W = _mask(W, self.n_states)
        nq, m = self.plant.n_states, self.n_inputs
        T = self.width // m
        W = W.reshape(nq, m, T)
        out = np.zeros((nq, T, m, m), bool)
        for u in range(m):
            for t in range(T):
                Z = W[:, u, t]
                if Z.any():
                    out[:, t, :, u] = self.plant.all_in(Z, backend)
        return out.reshape(self.n_states, m)

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """Rows of :meth:`all_in`."""
        return self.all_in(W, backend)[np.asarray(states, np.intp).ravel()]

    def all_in_row(self, q, W, cache=None) -> np.ndarray:
        """One row of :meth:`all_in`, from the plant's successors of ``q`` alone."""
        if self.delay == 0:
            return self.plant.all_in_row(q, W, cache=cache)
        W = _mask(W, self.n_states)
        rest, now = divmod(int(q), self.n_inputs)
        T = self.width // self.n_inputs
        x, tail = divmod(rest, T)
        nxt = np.asarray(self.plant.successors(x, now), np.int64)
        if nxt.size == 0:
            return np.zeros(self.n_inputs, bool)
        k = nxt[:, None] * self.width + np.arange(self.n_inputs) * T + tail
        return W[k].all(axis=0)


# ----------------------------------------------------------------------------- synthesis


def _first_instants(T: FiniteTransitions, u0: int, end, steps: int, avoid, target):
    """``(start, extra)``: the plant states from which holding ``u0`` for ``steps`` periods
    ends in ``end`` (values ``end``, inf outside) or meets ``target`` on the way, never
    entering ``avoid``; ``start`` holds the worst-case number of steps (inf: lost)."""
    v = np.asarray(end, float).copy()
    if steps == 0:
        return v
    # the successors of this one input only: the table of all inputs can be far larger
    live = np.flatnonzero(np.asarray(T.enabled_mask, bool)[:, u0] & ~avoid & ~target)
    succ = [np.asarray(T.successors(q, u0), np.int64) for q in live]
    first = np.concatenate([[0], np.cumsum([len(s) for s in succ])])[:-1].astype(np.int64)
    idx = np.concatenate(succ) if succ else np.zeros(0, np.int64)
    for _ in range(steps):
        new = np.full(T.n_states, np.inf)
        if live.size:
            new[live] = 1 + np.maximum.reduceat(v[idx], first)
        new[target] = 0
        new[avoid] = np.inf
        v = new
    return v


@dataclass
class NetworkController:
    """A controller that runs behind the network (made by :func:`network_reach_avoid`,
    :func:`network_safety` or :func:`network_recurrence`).

    Every packet is held until the delays ``delays.sensor_steps`` and
    ``delays.actuator_steps`` (`zamani2018symbolic`, Sec. 6.2). During the first
    ``sensor_steps`` periods the input ``initial_input`` is sent; then, at each instant, the
    present state is computed from the newest state packet and the inputs applied since, and
    an allowed input of the game on :class:`DelayedInputTransitions` is sent.

    ``abstraction``: the plant's finite model (a grid with a feedback refinement relation to
    the plant); ``game``; ``controller``: the solution on the game; ``start_value`` (n_q,): the
    worst-case number of periods to the target (0 or inf for the other goals) from each cell at
    the first instant; ``step``: ``step(x, u) -> x_next`` for one state, the plant's exact step,
    or None to compute with the finite model, which must then be deterministic and lets the
    sensor send the cell only (Case 1). It is a controller with memory for the comparison harness
    (:class:`ddma.catalogue.MemoryController`)."""

    abstraction: Any
    delays: NetworkDelays
    game: DelayedInputTransitions
    controller: Any
    specification: str
    initial_input: int
    start_value: np.ndarray
    step: Optional[Callable] = None
    target: Optional[np.ndarray] = field(default=None, repr=False)

    memory_controller = True

    @property
    def start_cells(self) -> np.ndarray:
        """(n_q,) the cells from which the goal is met, counted from the first instant."""
        return np.isfinite(self.start_value)

    @property
    def guarantee(self) -> Guarantee:
        """``SpecificationSatisfied`` for the loop over the network from :attr:`start_cells`,
        at the sampling instants. The corrected timing, the repeated inputs and the first instants
        are ddma's additions, elementary and proven in R-0149."""
        d = self.delays
        exact = Assumption(
            "exact_plant_step" if self.step is not None else "deterministic_finite_model",
            "the plant follows the step used to compute the present state, without disturbance, "
            "and state packets carry the exact state"
            if self.step is not None
            else "the plant's finite model has one successor per pair and a feedback "
            "refinement relation to the plant, which has no disturbance",
            certified=False,  # about the plant, given by the caller
        )
        net = Assumption(
            "network_bounds",
            f"clocks are synchronized and packets carry the time they were sent; state packets "
            f"arrive within {d.sensor[1]} periods and at most {d.sensor_losses} in a row are "
            f"lost; input packets within {d.actuator[1]}, at most {d.actuator_losses}",
            certified=False,  # about the network, not checked by ddma
        )
        dep = getattr(self.abstraction, "guarantee", None)
        return Guarantee(
            SpecificationSatisfied(self.specification),
            assumptions=(exact, net),
            sources=(
                Citation(ZMKA, "(4.6), Thm. 5.1 with condition (iii) of Sec. 5.1, Sec. 6.2"),
                Citation("chen2018unsure", "Lemma 1 (games on graphs, pending actions)"),
                Citation("reissig2017feedback", "Thm. VI.3"),
            ),
            depends_on=() if dep is None else (dep,),
            results=("R-0149",),
            note="holds at the sampling instants from the cells of start_cells, when every "
            "packet is held until its largest delay (R-0149, items 3 to 6: ddma's corrections "
            "and additions, elementary)",
        )

    # ---- cells
    def cell_of(self, x) -> np.ndarray:
        """Cell index of each row of ``x`` (-1 outside the grid)."""
        return _cells_of(self.abstraction, x)

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is a first state from which the goal is met."""
        return np.isfinite(self.steps_bound(x))

    def steps_bound(self, x) -> np.ndarray:
        """:attr:`start_value` of the cell of each row (inf outside): for reach-avoid the
        proven worst-case number of periods to the target, counted from the first instant."""
        q = np.asarray(self.cell_of(np.atleast_2d(np.asarray(x, float))), np.int64).reshape(-1)
        out = np.full(q.size, np.inf)
        out[q >= 0] = self.start_value[q[q >= 0]]
        return out

    # ---- the controller's side of the network
    def predict(self, sample, inputs):
        """The present state from an old sample (a state, or a cell without ``step``) and the
        input indices applied since, oldest first."""
        if self.step is None:
            S = self.game.plant.successor
            for p in inputs:
                sample = int(S[sample, p]) if sample >= 0 else NOTHING
            return sample
        x = np.asarray(sample, float)
        for p in inputs:
            x = np.asarray(self.step(x, self.abstraction.U.points[p]), float).reshape(-1)
        return x

    def decide(self, k: int, sample_time: int, sample, sent, mode: int = 0, rng=None):
        """``(input index, next mode)`` at instant ``k`` from the sample taken at
        ``sample_time`` and ``sent``, the input indices sent so far (``sent[i]`` at instant
        ``i``). None when the present state is outside the controller's domain. ``mode``: the
        target a recurrence controller drives to. ``rng``: draw one of the allowed inputs
        (default: the first)."""
        if k < self.delays.sensor_steps:
            return self.initial_input, mode
        d = self.delays.actuator_steps
        u0 = self.initial_input

        def at(i):  # the input chosen at instant i (before the first: the one held)
            return sent[i] if i >= 0 else u0

        if sample is None or sample_time > k:
            raise ValueError("no state packet has arrived: a bound of NetworkDelays is broken")
        x = self.predict(sample, [at(i - d) for i in range(sample_time, k)])
        q = int(x) if self.step is None else int(self.cell_of(x)[0])
        if q < 0:
            return None, mode
        s = int(self.game.number(q, [at(k - i) for i in range(1, d + 1)]))
        c = self.controller
        if hasattr(c, "step"):  # recurrence: one memory value
            ps, mode = c.step(s, mode)
        else:
            ps = c.allowed_inputs(s) if c.domain[s] else []
        if len(ps) == 0:
            return None, mode
        return int(ps[0] if rng is None else rng.choice(ps)), mode

    # ---- memory-controller protocol (the harness steps the plant with the applied input)
    def _sample(self, x):
        return int(self.cell_of(x)[0]) if self.step is None else np.asarray(x, float).copy()

    def start(self, x):
        """The first memory: instant 0, the samples on their way, the inputs sent, the mode
        (None when the goal is not guaranteed from ``x``)."""
        if not self.contains(x)[0]:
            return None
        return 0, (self._sample(x),), (), 0

    def choose(self, x, memory):
        """``(u, a)``: the input that reaches the plant now, and what was sent. The state ``x``
        itself is not used: the choice rests on the sample ``sensor_steps`` old."""
        if memory is None:
            return None, None
        k, samples, sent, mode = memory
        t = max(0, k - self.delays.sensor_steps)
        p, mode = self.decide(k, t, samples[t - k - 1], sent, mode)
        if p is None:
            return None, None
        d = self.delays.actuator_steps
        now = p if d == 0 else (sent[k - d] if k >= d else self.initial_input)
        return self.abstraction.U.points[now], (p, mode)

    def update(self, memory, a, x, x_next):
        """The next memory: ``x_next`` is sent over the network."""
        k, samples, sent, _ = memory
        keep = self.delays.sensor_steps + 1
        return k + 1, (samples + (self._sample(x_next),))[-keep:], sent + (a[0],), a[1]


def _setup(goal, abstraction, delays, step, initial_input):
    if getattr(abstraction, "coverage", None) is not None:
        raise ValueError(
            "the abstraction is right for most states of a cell only (coverage), so nothing "
            "is proven for a single state"
        )
    ask_carry_over(goal, abstraction)
    if not hasattr(getattr(abstraction, "U", None), "points"):
        raise ValueError(
            "the abstraction's inputs must be points (FinitePointPartition): the controller "
            "computes the present state from the inputs it sent"
        )
    T = as_finite(abstraction)
    if step is None and not isinstance(T, DeterministicTransitions):
        ptr, idx = T._cached_rows()
        if np.any(np.diff(ptr) > 1):
            raise ValueError(
                "without the plant's step the finite model must be deterministic, since the "
                "present cell is computed with it (zamani2018symbolic, Sec. 6.2, Case 1)"
            )
        S = np.full(T.n_states * T.n_inputs, -1, np.int64)
        S[np.diff(ptr) == 1] = idx
        T = DeterministicTransitions(S.reshape(T.n_states, T.n_inputs))
    u0 = int(initial_input)
    if not 0 <= u0 < T.n_inputs:
        raise ValueError(f"initial_input must be an input index below {T.n_inputs}")
    return T, DelayedInputTransitions(T, delays.actuator_steps), u0


def _held(game, u0):
    """The game states in which only ``u0`` is on its way, one per plant state."""
    return game.number(np.arange(game.plant.n_states), [u0] * game.delay)


def network_reach_avoid(
    abstraction, delays: NetworkDelays, target, avoid=None, *, step=None, initial_input: int = 0
) -> NetworkController:
    """Reach ``target`` and never enter ``avoid`` (masks over the plant's cells) over the
    network. ``abstraction``: a grid abstraction whose relation to the plant is a feedback
    refinement relation; ``step`` and ``initial_input`` as in :class:`NetworkController`
    (``initial_input``: index of the input held until the first input packet arrives)."""
    T, game, u0 = _setup("reach_avoid", abstraction, delays, step, initial_input)
    target = _mask(target, T.n_states, "target")
    avoid = np.zeros_like(target) if avoid is None else _mask(avoid, T.n_states, "avoid")
    ctrl = reach_avoid(game, game.lift(target & ~avoid), game.lift(avoid))
    v = _first_instants(
        T, u0, ctrl.value[_held(game, u0)], delays.sensor_steps, avoid, target & ~avoid
    )
    return NetworkController(
        abstraction, delays, game, ctrl, "reach_avoid", u0, v, step, target & ~avoid
    )


def network_safety(
    abstraction, delays: NetworkDelays, safe, *, step=None, initial_input: int = 0
) -> NetworkController:
    """Stay in ``safe`` (a mask over the plant's cells) for ever over the network; arguments
    as in :func:`network_reach_avoid`."""
    T, game, u0 = _setup("safety", abstraction, delays, step, initial_input)
    safe = _mask(safe, T.n_states, "safe")
    ctrl = safety(game, game.lift(safe))
    end = np.where(ctrl.domain[_held(game, u0)], 0.0, np.inf)
    v = _first_instants(T, u0, end, delays.sensor_steps, ~safe, np.zeros_like(safe))
    v = np.where(np.isfinite(v), 0.0, np.inf)
    return NetworkController(abstraction, delays, game, ctrl, "safety", u0, v, step)


def network_recurrence(
    abstraction, delays: NetworkDelays, targets, avoid=None, *, step=None, initial_input: int = 0
) -> NetworkController:
    """Visit every set of ``targets`` (k masks over the plant's cells) infinitely often and
    never enter ``avoid``: the goal of `zamani2018symbolic`, Sec. 8.2, with the fixed point
    of :func:`ddma.generalized_buchi`; arguments as in :func:`network_reach_avoid`."""
    T, game, u0 = _setup("generalized_buchi", abstraction, delays, step, initial_input)
    targets = np.atleast_2d(np.asarray(targets, bool))
    none = np.zeros(T.n_states, bool)
    avoid = none if avoid is None else _mask(avoid, T.n_states, "avoid")
    ctrl = generalized_buchi(game, np.array([game.lift(t) for t in targets]), game.lift(~avoid))
    end = np.where(ctrl.domain[_held(game, u0)], 0.0, np.inf)
    v = _first_instants(T, u0, end, delays.sensor_steps, avoid, none)
    v = np.where(np.isfinite(v), 0.0, np.inf)
    return NetworkController(abstraction, delays, game, ctrl, "recurrence", u0, v, step)


# ----------------------------------------------------------------------------- simulation


def _losses(rng, share, most, history: deque) -> bool:
    """Draw whether a packet is lost, never more than ``most`` in a row."""
    lost = bool(rng.random() < share) and len(history) < most
    history.append(1) if lost else history.clear()
    return lost


def simulate_network(
    controller: NetworkController,
    plant_step: Callable,
    x0,
    n_steps: int,
    *,
    rng=None,
    loss_share: float = 0.3,
    pick: str = "first",
):
    """The loop with explicit packets: delays drawn uniformly within the bounds of
    ``controller.delays``, packets lost with probability ``loss_share`` as long as the bound on
    losses in a row allows it. State packets carry the state (or its cell) and the time;
    input packets the last ``actuator_losses + 1`` inputs and the time; the actuator holds each
    input until its largest delay. Nothing else passes between the two sides, so the run shows
    that the controller uses arrived packets only.

    ``plant_step(x, u) -> x_next``. A reach-avoid run ends at the target. ``pick``: ``"first"``
    or ``"random"`` among the allowed inputs. Returns a dict: ``x`` (T+1, n), ``u`` (T, m) the
    applied inputs, ``ages`` (T,) the age of the newest state packet at the controller (-1: none
    yet), ``reached`` (the instant the target was reached, or None), ``modes``. ``RuntimeError``
    when the controller has no input (a broken assumption), ``ValueError`` when the goal is not
    guaranteed from ``x0``."""
    if pick not in ("first", "random"):
        raise ValueError("pick must be 'first' or 'random'")
    rng = np.random.default_rng() if rng is None else rng
    c, d = controller, controller.delays
    x = np.asarray(x0, float).reshape(-1)
    if not c.contains(x)[0]:
        raise ValueError("x0 is not a state from which the goal is guaranteed (contains)")
    states, applied, ages, modes = [x], [], [], []
    to_controller: list = []  # (arrival, sent, sample)
    to_actuator: list = []  # (arrival, {instant: input})
    lost_s, lost_a = deque(), deque()
    newest, sent, mode = (-1, None), [], 0
    known: dict = {}

    def there(x):
        q = int(c.cell_of(x)[0])
        return c.target is not None and q >= 0 and bool(c.target[q])

    reached = 0 if there(x) else None
    for k in range(int(n_steps)):
        if reached is not None:
            break
        if not _losses(rng, loss_share, d.sensor_losses, lost_s):
            to_controller.append((k + int(rng.integers(d.sensor[0], d.sensor[1] + 1)), k,
                                  c._sample(x)))  # fmt: skip
        for _, t, sample in [m for m in to_controller if m[0] <= k]:
            if t > newest[0]:  # older packets that arrive later are thrown away
                newest = (t, sample)
        to_controller = [m for m in to_controller if m[0] > k]
        ages.append(k - newest[0] if newest[0] >= 0 else -1)
        p, mode = c.decide(k, newest[0], newest[1], sent, mode, rng if pick == "random" else None)
        if p is None:
            raise RuntimeError(f"no allowed input at instant {k}: an assumption is broken")
        sent.append(p)
        modes.append(mode)
        if not _losses(rng, loss_share, d.actuator_losses, lost_a):
            load = {i: sent[i] for i in range(max(0, k - d.actuator_losses), k + 1)}
            to_actuator.append((k + int(rng.integers(d.actuator[0], d.actuator[1] + 1)), load))
        for _, load in [m for m in to_actuator if m[0] <= k]:
            known.update(load)
        to_actuator = [m for m in to_actuator if m[0] > k]
        i = k - d.actuator_steps
        if i >= 0 and i not in known:
            raise RuntimeError(f"the input of instant {i} never arrived")
        u = c.abstraction.U.points[known[i] if i >= 0 else c.initial_input]
        applied.append(np.asarray(u, float))
        x = np.asarray(plant_step(x, u), float).reshape(-1)
        states.append(x)
        if there(x):
            reached = k + 1
    return {
        "x": np.array(states),
        "u": np.array(applied),
        "ages": np.array(ages, int),
        "modes": np.array(modes, int),
        "reached": reached,
    }
