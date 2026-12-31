"""Control when readings of the state are inexact and arrive late or not at all.

The sensor takes a reading :math:`\\hat y_k` of the state at every instant :math:`k`, with an
error (:class:`ddma.core.BoxMeasurement`). The reading reaches the controller some sampling
periods later, or never; the input needs some periods to reach the plant. The plant may have
an unknown disturbance, so the present state can not be computed from an old one, which
:mod:`ddma.methods.networked_control` (Zamani et al. 2018) needs.

**Idea** (theory register R-0266).

- *Late.* Every packet is held until its largest delay: :math:`s` periods for a reading and
  :math:`a` for an input. At instant :math:`k` the controller then knows what the readings up
  to instant :math:`k - s` say, and the inputs it chose since. That is the game in which the
  controller sees the abstract state at once, but each input acts :math:`d = s + a` periods
  after it is chosen (:class:`~ddma.methods.networked_control.DelayedInputTransitions`).
  Published for exactly known states: [chen2018unsure], Lemma 1 and Remark 1.
- *Lost.* Which readings may be lost is a finite automaton (:class:`ddma.core.ReadingLosses`,
  [yang2021missing]). Its state joins the abstract state. After a lost reading the controller
  keeps what may have happened: a larger knowledge box (:mod:`ddma.core.controller.knowledge`), or a
  set of cells (:class:`LostReadings`).

The two combine in any order, because both only change the finite system the game is played on.

**What is here.** :func:`late_safety` and :func:`late_reach_avoid_known` find a controller
(:class:`LateReadingController`) on three kinds of finite model:

- :class:`ddma.core.KnowledgeAbstraction`: remembers past readings; coordinates may be
  unmeasured; built for an :class:`ddma.core.Observation` with losses when readings may be lost;
- a grid of reading cells (:func:`ddma.core.build_measured_abstraction`): no memory;
- a grid abstraction of the exactly read state, with a disturbance.

The last two become a :class:`LostReadings` when readings may be lost. :func:`simulate_late`
runs the loop with explicit packets.

The delays given here are whole sampling periods. A delay shorter than a period belongs in the
model: :class:`ddma.methods.short_delays.ShortDelay` (R-0267) wraps any of the models above, and
whole periods are added to it as to the others.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

import numpy as np

from ..core.controller.knowledge import KnowledgeAbstraction, KnowledgeController
from ..core.controller.losses import ReadingLosses
from ..core.controller.observation import Observation, seen_by, with_losses
from ..core.finite_model.finite import ExplicitTransitions, _mask, as_finite
from ..core.guarantee.guarantees import (
    REACHED_AND_KNOWN,
    Assumption,
    Citation,
    Guarantee,
    SpecificationSatisfied,
)
from ..core.relation.goals import ask_carry_over
from ..synthesis.controllers import _cells_of, reach_avoid, safety, safety_horizon
from .networked_control import DelayedInputTransitions, NetworkDelays
from .short_delays import LIU_OZAY_DELAY, ShortDelay

__all__ = [
    "LateHorizonController",
    "LateReadingController",
    "LostReadings",
    "late_horizon",
    "late_reach_avoid_known",
    "late_safety",
    "simulate_late",
]

LATE_SOURCES = (
    Citation("chen2018unsure", "Lemma 1, Remark 1 (late information as late inputs)"),
    Citation("yang2021missing", "Assumption 1, Sec. 4 (loss pattern as an automaton)"),
)


class LostReadings(ExplicitTransitions):
    """A finite model whose state the controller sees only when a reading arrives.

    ``abstraction``: a finite model whose state is a function of the current reading alone (a
    grid abstraction of the exactly read state, or of reading cells). States are pairs of a set
    of its states and a state of the loss pattern: the set holds one state right after a
    reading arrives, and every state that may have followed after readings are lost. An input
    is enabled when it is enabled in the whole set. This is the subset construction for the
    automaton of [yang2021missing]; there the states between two readings are left out and
    the controller plans a word of inputs instead (R-0266, item 3).

    ``seen``: what the controller sees (:class:`ddma.core.Observation`);
    ``sets``: the sets as sorted tuples; ``loss_state``: the pattern's state;
    ``single`` (n,): the state for "state ``q`` was read first"."""

    def __init__(self, abstraction, losses: ReadingLosses, *, max_states: int = 500_000):
        if isinstance(abstraction, KnowledgeAbstraction):
            raise TypeError(
                "give the losses to build_knowledge_abstraction: Observation(sensor, losses)"
            )
        T = as_finite(abstraction)
        self.abstraction, self.losses = abstraction, losses
        self.seen = with_losses(seen_by(abstraction), losses)
        n, m = T.n_states, T.n_inputs
        en = np.asarray(T.enabled_mask, bool)
        index = {((q,), losses.start): q for q in range(n)}
        keys = list(index)
        post: dict = {}

        def number(key):
            k = index.get(key)
            if k is None:
                if len(keys) >= max_states:
                    raise ValueError(f"more than max_states = {max_states} states")
                k = index[key] = len(keys)
                keys.append(key)
            return k

        rows, enabled = [], []
        i = 0
        while i < len(keys):
            S, j = keys[i]
            i += 1
            ok = en[list(S)].all(axis=0)
            enabled.append(ok)
            for p in range(m):
                if not ok[p]:
                    rows.append(np.zeros(0, np.int64))
                    continue
                for q in S:
                    if (q, p) not in post:
                        post[q, p] = np.asarray(T.successors(q, p), np.int64)
                nxt = np.unique(np.concatenate([post[q, p] for q in S])).tolist()
                succ = {number(((z,), losses.arrived[j])) for z in nxt}
                if losses.lost[j] >= 0:
                    succ.add(number((tuple(nxt), losses.lost[j])))
                rows.append(np.array(sorted(succ), np.int64))
        ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
        super().__init__(np.array(enabled), ptr, np.concatenate(rows), check=False)
        self.sets = [k[0] for k in keys]
        self.loss_state = np.array([k[1] for k in keys], np.int64)
        self.single = np.arange(n)
        self._index = index

    def lift(self, mask) -> np.ndarray:
        """Mask of the states all of whose cells are in ``mask`` (a safe set or a target)."""
        mask = _mask(mask, self.single.size)
        return np.array([mask[list(S)].all() for S in self.sets], bool)

    def after(self, s: int, p: int, cell: Optional[int]) -> int:
        """The next state from ``s`` under input ``p``: the reading fell in ``cell``, or was lost
        (None). ValueError when that can not happen."""
        S, j = self.sets[s], self.loss_state[s]
        if cell is None:
            if self.losses.lost[j] < 0:
                raise ValueError(f"the loss pattern allows no loss now ({self.losses.name})")
            T = as_finite(self.abstraction)
            nxt = np.unique(np.concatenate([T.successors(q, p) for q in S]))
            key = (tuple(nxt.tolist()), self.losses.lost[j])
        else:
            key = ((int(cell),), self.losses.arrived[j])
        t = self._index.get(key)
        if t is None or t not in self.successors(s, p):
            raise ValueError("this reading can not follow: an assumption is broken")
        return t


# ------------------------------------------------------------------ reading a finite model


class _Reader:
    """What the controller needs from a finite model: the state after the first reading, after
    the next reading or loss, the states a true state may start in, labels."""

    def __init__(self, model):
        self.model = model
        self.boxes = isinstance(model, KnowledgeAbstraction)
        self.base = model.abstraction if isinstance(model, LostReadings) else model
        if getattr(self.base, "coverage", None) is not None:
            raise ValueError(
                "the abstraction is right for most states of a cell only (coverage), so "
                "nothing is proven for a single state"
            )
        self.finite = as_finite(model)
        if getattr(self.base, "estimator", None) is not None:
            raise TypeError(
                "late or lost readings change the estimate itself; a grid of estimates "
                "(build_estimate_abstraction) does not cover them"
            )
        wit = getattr(getattr(self.base, "relation", None), "witness", None)
        self.witness = wit if hasattr(wit, "reading_cell") else None  # a grid of reading cells
        self.seen = seen_by(model)
        self.losses = self.seen.losses
        if self.boxes:
            self.inputs = self.base.inputs
        else:
            if not hasattr(getattr(self.base, "U", None), "points"):
                raise ValueError("the abstraction's inputs must be points")
            self.inputs = np.asarray(self.base.U.points, float)

    def _cell(self, y) -> int:
        q = self.witness.reading_cell(y) if self.witness is not None else _cells_of(self.base, y)[0]
        if int(q) < 0:
            raise ValueError("the reading lies outside the grid")
        return int(q)

    def first(self, y) -> int:
        if not self.boxes:
            return self._cell(y)
        q = int(self.base.start[self.base.reading_cell(y)])
        if q < 0:
            raise ValueError("no state of X can be read in this reading's cell")
        return q

    def next(self, q: int, p: int, y) -> int:
        if self.boxes:
            b = self.base
            return b.update_lost(q, p) if y is None else b.update(q, p, b.reading_cell(y))
        if self.model is self.base:
            if y is None:
                raise ValueError("a reading is lost, but the model has no loss pattern")
            return self._cell(y)
        return self.model.after(q, p, None if y is None else self._cell(y))

    def starts(self, x):
        """States the controller may start in from the true state ``x``; () outside the grid."""
        if self.boxes:
            X = self.base.state_box
            if np.any(x < X.lo) or np.any(x > X.hi):
                return ()
            cells = KnowledgeController._start_cells(_Shim(self.base), x)
            return () if cells is None else tuple(int(self.base.start[c]) for c in cells)
        if self.witness is not None:
            X = self.base.state_box
            if np.any(x < X.lo) or np.any(x > X.hi):
                return ()
            return tuple(int(q) for q in self.witness.abstract_states(x))
        q = int(_cells_of(self.base, x)[0])
        return () if q < 0 else (q,)

    def label(self, mask, name) -> np.ndarray:
        if self.model is not self.base:
            return self.model.lift(mask)
        return _mask(mask, self.finite.n_states, name)

    def read(self, x, rng):
        """One reading of ``x`` (the state itself for a grid on the exact state)."""
        return self.seen.read(x[None], rng)[0]


class _ShortReader:
    """:class:`_Reader` for a :class:`~ddma.methods.short_delays.ShortDelay`: its states are pairs
    of a state of the inner model and the input of the period before."""

    def __init__(self, model: ShortDelay, initial_input: int):
        self.model, self.u0 = model, int(initial_input)
        self.inner = _Reader(model.model)
        self.base, self.seen, self.losses = self.inner.base, self.inner.seen, self.inner.losses
        self.finite, self.inputs = model, model.inputs
        self.read = self.inner.read

    def first(self, y) -> int:
        return int(self.model.number(self.inner.first(y), self.u0))

    def next(self, q: int, p: int, y) -> int:
        q, old = divmod(int(q), self.model.n_inputs)
        return int(self.model.number(self.inner.next(q, self.model.pair(old, p), y), p))

    def starts(self, x):
        return tuple(int(self.model.number(q, self.u0)) for q in self.inner.starts(x))

    def label(self, mask, name) -> np.ndarray:
        return self.model.lift(self.inner.label(mask, name))


def _reader(model, initial_input: int):
    if isinstance(model, ShortDelay):
        return _ShortReader(model, initial_input)
    return _Reader(model)


class _Shim:
    """Lets the reader use the start cells of :class:`KnowledgeController`."""

    _cells_meeting = KnowledgeController._cells_meeting

    def __init__(self, abstraction):
        self.abstraction = abstraction


# ------------------------------------------------------------------------- the controller


def _network_assumption(d: NetworkDelays, losses: ReadingLosses) -> Assumption:
    """The bounds on the network as an assumption (about the network, not checked by ddma)."""
    text = (
        "clocks are synchronized and packets carry the time they were sent; the reading of "
        f"instant 0 arrives; readings that never arrive: {losses.name}; the others arrive "
        f"within {d.sensor[1]} periods, inputs within {d.actuator[1]}"
    )
    for n, what in ((d.sensor_losses, "readings"), (d.actuator_losses, "inputs")):
        if n:
            text += f"; at most {n} packets of {what} lost in a row, each repeats the last {n}"
    return Assumption("network_bounds", text, certified=False)


@dataclass
class LateReadingController:
    """A controller whose readings are inexact, late and sometimes lost (made by
    :func:`late_safety` or :func:`late_reach_avoid_known`; R-0266).

    At instant :math:`k \\ge s` it takes in the reading of instant :math:`k - s` (or that it was
    lost), moves to the next abstract state with the input that acted then, and sends an input
    allowed by the game there with the inputs still on their way. Before instant :math:`s` it
    sends ``initial_input``.

    ``model``: the finite model; ``delays``: the bounds
    (:class:`~ddma.methods.networked_control.NetworkDelays`); ``game``: the model with inputs
    that act :math:`d = s + a` periods late; ``controller``: the solution on the game;
    ``specification``: ``"safety"`` or ``"reach_avoid_known"``."""

    model: Any
    delays: NetworkDelays
    game: DelayedInputTransitions
    controller: Any
    specification: str
    initial_input: int
    target: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self.reader = _reader(self.model, self.initial_input)
        self.reset()

    # ---- guarantee
    @property
    def seen(self) -> Observation:
        """What the controller sees: the sensor and losses of the model, and the delay in whole
        periods."""
        return replace(self.reader.seen, delay=self.delays.sensor_steps)

    @property
    def losses(self) -> ReadingLosses:
        """The loss pattern of the model."""
        return self.reader.losses

    @property
    def guarantee(self) -> Guarantee:
        """``SpecificationSatisfied`` at the sampling instants from the true states that
        :meth:`guaranteed` accepts."""
        net = _network_assumption(self.delays, self.losses)
        short = isinstance(self.model, ShortDelay)  # its delay is an assumption of the model
        dep = getattr(self.reader.base, "guarantee", None)
        game = "Thm. 6.6" if self.specification == "safety" else "Thm. 6.10, avoid states removed"
        return Guarantee(
            SpecificationSatisfied(self.specification),
            assumptions=(net,),
            sources=LATE_SOURCES
            + ((LIU_OZAY_DELAY,) if short else ())
            + (Citation("tabuada2009verification", game),),
            depends_on=() if dep is None else (dep,),
            results=("R-0266",) + (("R-0267",) if short else ()),
            note=(
                "the controller names an instant at which the target was reached, "
                f"{self.delays.sensor_steps} periods after it (R-0303); "
                if self.specification == REACHED_AND_KNOWN
                else ""
            )
            + "holds at the sampling instants, from instant 0 on, from every true state that "
            "LateReadingController.guaranteed accepts, when the safe and target masks mark "
            "only abstract states all of whose true states lie in the set [elementary]; "
            f"the input that acts before the first chosen one is input {self.initial_input}"
            + self.seen.caveat,
        )

    def _start(self, q) -> int:
        return int(self.game.number(q, [self.initial_input] * self.game.delay))

    def guaranteed(self, x) -> np.ndarray:
        """Mask over the rows of ``x``: true states at instant 0 from which the goal is met for
        every reading error, delay, loss and disturbance within the bounds."""
        x = np.atleast_2d(np.asarray(x, float))
        W = self.controller.domain
        out = np.zeros(len(x), bool)
        for t, xt in enumerate(x):
            qs = self.reader.starts(xt)
            out[t] = len(qs) > 0 and all(W[self._start(q)] for q in qs)
        return out

    def steps_bound(self, x) -> np.ndarray:
        """For reach-avoid: the most periods until the target is reached from each row of ``x``,
        counted from instant 0 (inf when not guaranteed)."""
        if self.controller.value is None:
            raise ValueError("only a reach-avoid controller has a bound on the steps")
        x = np.atleast_2d(np.asarray(x, float))
        v = np.where(self.controller.domain, self.controller.value, np.inf)
        out = np.full(len(x), np.inf)
        for t, xt in enumerate(x):
            qs = self.reader.starts(xt)
            if len(qs):
                out[t] = max(v[self._start(q)] for q in qs)
        return out

    # ---- running it
    def reset(self) -> None:
        """Forget everything: the next :meth:`step` is instant 0."""
        self._k = 0
        self._sent: list = []
        self._q: Optional[int] = None
        self._done = False

    def _applied(self, i: int) -> int:
        """Index of the input that acts at instant ``i``."""
        j = i - self.delays.actuator_steps
        return self._sent[j] if j >= 0 else self.initial_input

    def step(self, reading=None, *, pick: str = "first", rng=None) -> Optional[int]:
        """One instant: take in ``reading``, the reading of ``delays.sensor_steps`` instants ago
        (None: it was lost; not used before that many instants have passed), and return the
        index of the input to send now. None once a reach-avoid run is known to have reached
        the target, from then on until :meth:`reset`. ``pick``: ``"first"`` or ``"random"`` among
        the allowed inputs."""
        if pick not in ("first", "random"):
            raise ValueError("pick must be 'first' or 'random'")
        if self._done:
            return None
        k, s = self._k, self.delays.sensor_steps
        if k < s:
            p = self.initial_input
        else:
            if k == s:
                if reading is None:
                    raise ValueError("the reading of instant 0 must arrive")
                self._q = self.reader.first(reading)
            else:
                self._q = self.reader.next(self._q, self._applied(k - s - 1), reading)
            if self.target is not None and self.target[self._q]:
                self._done = True
                return None
            on_way = [
                self._sent[k - i] if k >= i else self.initial_input
                for i in range(1, self.game.delay + 1)
            ]
            g = int(self.game.number(self._q, on_way))
            ps = self.controller.allowed_inputs(g) if self.controller.domain[g] else []
            if len(ps) == 0:
                raise ValueError("no allowed input: the start is not guaranteed")
            if pick == "random":
                p = int((np.random.default_rng() if rng is None else rng).choice(ps))
            else:
                p = int(ps[0])
        self._sent.append(p)
        self._k = k + 1
        return p


def _setup(goal, model, delays, initial_input):
    u0 = int(initial_input)
    r = _reader(model, u0)
    ask_carry_over(goal, r.base)
    if not 0 <= u0 < r.finite.n_inputs:
        raise ValueError(f"initial_input must be an input index below {r.finite.n_inputs}")
    d = delays.sensor_steps + delays.actuator_steps
    return r, DelayedInputTransitions(r.finite, d), u0


def late_safety(
    model, delays: NetworkDelays, safe, *, initial_input: int = 0
) -> LateReadingController:
    """Keep the state in a safe set although readings are inexact, late and sometimes lost.

    - ``model``: a knowledge abstraction, a grid of reading cells, a grid abstraction of the
      exact state, or one of the last two as :class:`LostReadings` (module docstring); or any
      of them as a :class:`~ddma.methods.short_delays.ShortDelay`;
    - ``delays``: bounds in whole periods. ``sensor_losses`` and ``actuator_losses`` count lost
      *packets* when each packet repeats that many earlier readings or inputs, which turns a loss
      into a longer delay. Readings that are gone for good belong in the model;
    - ``safe``: mask over the states of the model (for a :class:`LostReadings`: of the
      abstraction inside it) all of whose true states are safe:
      :meth:`ddma.core.KnowledgeAbstraction.inside`, :func:`ddma.core.cells_inside`;
    - ``initial_input``: index of the input that acts until the first chosen one does (with a
      short delay also during that delay in the first period).

    The game has the model's states times :math:`M^{s + a}`, :math:`M` the number of inputs."""
    r, game, u0 = _setup("safety", model, delays, initial_input)
    ctrl = safety(game, game.lift(r.label(safe, "safe")))
    return LateReadingController(model, delays, game, ctrl, "safety", u0)


def late_reach_avoid_known(
    model, delays: NetworkDelays, target, avoid=None, *, initial_input: int = 0
) -> LateReadingController:
    """Reach a target **and know it**, and never enter ``avoid`` before, with inexact, late and
    sometimes lost readings. The controller names an instant at which the system was in the target
    (:data:`ddma.core.REACHED_AND_KNOWN`); with late readings it can do so only
    ``delays.sensor_steps`` periods after that instant, and nothing is claimed about the state in
    between. So the target is also reached in the usual sense. The verdict on an instant uses only
    readings taken up to that instant. From other starts the system may reach the target without
    the controller knowing, or only knowing it from later readings; those are not found (R-0303).

    ``target``: mask of the states of the model all of whose true states are in the
    target; ``avoid``: mask of those with *some* true state in the set to avoid
    (:meth:`ddma.core.KnowledgeAbstraction.meeting`, :func:`ddma.core.cells_meeting`); the rest
    as :func:`late_safety`."""
    r, game, u0 = _setup(REACHED_AND_KNOWN, model, delays, initial_input)
    target = r.label(target, "target")
    bad = np.zeros(r.finite.n_states, bool)
    if avoid is not None:  # a set of cells meets the avoid set when one of its cells does
        n = as_finite(r.base).n_states
        bad = ~r.label(~_mask(avoid, n, "avoid"), "avoid")
    goal = target & ~bad
    ctrl = reach_avoid(game, game.lift(goal), game.lift(bad))
    return LateReadingController(model, delays, game, ctrl, REACHED_AND_KNOWN, u0, goal)


# --------------------------------------------------------------------------- finite horizon


@dataclass(eq=False)
class LateHorizonController:
    """Finite-horizon safety of a linear plant's output with inexact, late and lost readings
    (made by :func:`late_horizon`), for the comparison's ``output_safety_control`` task.

    The task hands over one reading per period. The controller uses each one only when its
    delay has passed, and drops readings at random (seeded) as its loss pattern allows, so the
    task's runs check it behind the worst network it was built for."""

    model: Any
    delays: NetworkDelays
    game: DelayedInputTransitions
    controller: Any  # ddma.HorizonController on the game
    guarantee: Guarantee
    initial_input: int
    measures_plant: bool = field(default=True, init=False)

    def __post_init__(self):
        self.reader = _reader(self.model, self.initial_input)
        self._rng = np.random.default_rng(0)

    @property
    def seen(self) -> Observation:
        """What the controller sees."""
        return replace(self.reader.seen, delay=self.delays.sensor_steps)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def controller_object(self):
        """The controller (the harness's controller-provider capability)."""
        return self

    def _state(self, q, sent, k) -> int:
        d = self.game.delay
        return int(
            self.game.number(q, [sent[k - i] if k >= i else self.initial_input
                                 for i in range(1, d + 1)])
        )  # fmt: skip

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0`` (true states): the goal is met for every reading,
        delay, loss and disturbance."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        D = self.controller.domains[0]
        out = np.zeros(len(x0), bool)
        for t, x in enumerate(x0):
            qs = self.reader.starts(x)
            out[t] = len(qs) > 0 and all(D[self._state(q, (), 0)] for q in qs)
        return out

    def start(self, y0):
        """``(k, readings on their way, inputs sent, abstract state)`` at instant 0, or None when
        the first reading's state is not winning."""
        try:
            q = self.reader.first(y0)
        except ValueError:
            return None
        if not self.controller.domains[0][self._state(q, (), 0)]:
            return None
        s = self.delays.sensor_steps
        j = self.reader.losses.start
        return (0, (y0,), (), None, j) if s else (0, (), (), q, j)

    def choose(self, y=None, memory=None, pick: str = "center", rng=None):
        """``(u, p)``: the input that acts now and the index of the input sent now. The present
        reading ``y`` is not used: it was taken in by :meth:`start` or :meth:`update`."""
        if memory is None:
            return None, None
        k, _, sent, q, _ = memory
        s, a = self.delays.sensor_steps, self.delays.actuator_steps
        if q is None or k - s > self.horizon:
            p = self.initial_input
        else:
            ps = self.controller.allowed_inputs(self._state(q, sent, k), k - s)
            if ps.size == 0:
                return None, None
            if pick == "random":
                p = int(ps[(np.random.default_rng() if rng is None else rng).integers(ps.size)])
            else:
                p = int(ps[0])
        now = p if a == 0 else (sent[k - a] if k >= a else self.initial_input)
        return np.asarray(self.reader.inputs[now], float).copy(), p

    def update(self, memory, u_a, y_next):
        """The next memory from the index of the input sent and the next reading; None when a
        reading is impossible (it can not be for a sound oracle and error box)."""
        k, on_way, sent, q, j = memory
        s, a = self.delays.sensor_steps, self.delays.actuator_steps
        sent, k = sent + (int(u_a),), k + 1
        gone, j = self.reader.losses.draw(j, self._rng)
        on_way = on_way + (None if gone else y_next,)
        if k < s:
            return (k, on_way, sent, q, j)
        y, on_way = on_way[0], on_way[1:]
        try:
            if q is None:
                q = self.reader.first(y)
            else:
                i = k - s - 1 - a  # the input that acted just before this reading
                q = self.reader.next(q, sent[i] if i >= 0 else self.initial_input, y)
        except ValueError:
            return None
        return (k, on_way, sent, q, j)


def late_horizon(
    plant,
    X,
    V,
    W,
    safe_output,
    steps: int,
    delays: NetworkDelays,
    *,
    inputs,
    reading_cells,
    knowledge_cells,
    losses: Optional[ReadingLosses] = None,
    max_states: int = 2_000_000,
) -> LateHorizonController:
    """Keep the output of a linear plant in the box ``safe_output`` for ``steps`` periods, with
    knowledge boxes: :func:`ddma.methods.measured_control.knowledge_horizon` with late
    (``delays``) and lost (``losses``) readings. The input nearest 0 acts first."""
    from ..core import BoxMeasurement, build_knowledge_abstraction
    from .measured_control import HORIZON_GAME, SPEC, _check, output_safe_boxes, plant_oracle

    X, V, inputs = _check(plant, X, V, inputs)
    n = plant.A.shape[0]
    model = build_knowledge_abstraction(
        plant_oracle(plant, W),
        Observation(BoxMeasurement(n, V), losses),
        X,
        inputs,
        tuple(int(c) for c in reading_cells),
        tuple(int(c) for c in knowledge_cells),
        max_states=max_states,
        split=range(n),
    )
    u0 = int(np.argmin(np.linalg.norm(inputs, axis=1)))
    _, game, u0 = _setup("safety", model, delays, u0)
    safe = game.lift(output_safe_boxes(*model.boxes(), plant.C, safe_output))
    hc = safety_horizon(game, np.tile(safe, (int(steps) + 1, 1)))
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        assumptions=(_network_assumption(delays, model.losses),),
        sources=LATE_SOURCES + (HORIZON_GAME,),
        results=("R-0266",),
        depends_on=(model.guarantee,),
        note="knowledge boxes with lost readings, every packet held until its largest delay "
        "(R-0266); finite-horizon safety by backward recursion with the step as memory "
        "[elementary]",
    )
    return LateHorizonController(model, delays, game, hc, g, u0)


# ------------------------------------------------------------------------------ simulation


def simulate_late(
    controller: LateReadingController,
    plant_step: Callable,
    x0,
    n_steps: int,
    *,
    rng=None,
    loss_share: float = 0.5,
    pick: str = "random",
) -> dict:
    """The loop with explicit packets: every reading and every input travels for a random number
    of periods within ``controller.delays``, and is lost with probability ``loss_share`` where
    the loss pattern or the bounds on lost packets allow it. The controller gets arrived
    packets only.

    ``plant_step(x, u) -> x_next`` (it draws its own disturbance). For a
    :class:`~ddma.methods.short_delays.ShortDelay` it is ``plant_step(x, old, u)``, with the
    input of the period before, and it draws the moment of the switch too. A reach-avoid run ends
    when the controller knows that the target was reached. Returns a dict: ``x`` (T+1, n), ``u``
    (T, m) the inputs that acted, ``readings`` (T, n_y) with nan where the reading never
    arrived, ``known_reached``: the first instant for which the controller knows that the target
    was reached (or None)."""
    rng = np.random.default_rng() if rng is None else rng
    c, d, r = controller, controller.delays, controller.reader
    x = np.asarray(x0, float).reshape(-1)
    if not c.guaranteed(x)[0]:
        raise ValueError("x0 is not a state from which the goal is guaranteed (guaranteed)")
    c.reset()
    s, a = d.sensor_steps, d.actuator_steps
    xs, us, ys = [x], [], []
    to_controller, to_actuator = [], []  # (arrival, {instant: content})
    got, known, reading_of = {}, {}, {}
    j = None
    run_s, run_a = deque(), deque()  # packets lost in a row
    reached = None

    def packet_lost(most, run):
        lost = len(run) < most and bool(rng.random() < loss_share)
        run.append(1) if lost else run.clear()
        return lost

    for k in range(int(n_steps)):
        y = r.read(x, rng)
        if j is None:
            gone, j = False, c.losses.start
        else:
            gone, j = c.losses.draw(j, rng, loss_share)
        reading_of[k] = None if gone else y
        ys.append(np.full(len(y), np.nan) if gone else y)
        if not packet_lost(d.sensor_losses, run_s):  # it repeats the last readings
            back = range(max(0, k - d.sensor_losses), k + 1)
            load = {i: reading_of[i] for i in back if reading_of[i] is not None}
            to_controller.append((k + int(rng.integers(d.sensor[0], d.sensor[1] + 1)), load))
        for t, load in to_controller:
            if t <= k:
                got.update(load)
        to_controller = [m for m in to_controller if m[0] > k]
        p = c.step(got.get(k - s), pick=pick, rng=rng)
        if p is None:
            reached = k - s
            break
        if not packet_lost(d.actuator_losses, run_a):
            load = {i: c._sent[i] for i in range(max(0, k - d.actuator_losses), k + 1)}
            to_actuator.append((k + int(rng.integers(d.actuator[0], d.actuator[1] + 1)), load))
        for t, load in to_actuator:
            if t <= k:
                known.update(load)
        to_actuator = [m for m in to_actuator if m[0] > k]
        u = np.asarray(r.inputs[known[k - a] if k >= a else c.initial_input], float)
        if isinstance(c.model, ShortDelay):
            old = us[-1] if us else np.asarray(r.inputs[c.initial_input], float)
            x = plant_step(x, old, u)
        else:
            x = plant_step(x, u)
        us.append(u)
        x = np.asarray(x, float).reshape(-1)
        xs.append(x)
    return {
        "x": np.array(xs),
        "u": np.array(us).reshape(len(us), np.shape(r.inputs)[1]),
        "readings": np.array(ys),
        "known_reached": reached,
    }
