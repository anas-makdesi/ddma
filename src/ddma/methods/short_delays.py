"""Control when a reading or an input is late by less than one sampling period.

The input chosen for period :math:`k` reaches the plant a moment :math:`r_k \\in
[\\underline r, \\overline r]` after the sampling instant :math:`k\\tau`, with
:math:`\\overline r \\le \\tau`. Until then the input of the period before still acts:

.. math:: \\dot x(t) = f(x(t), u_{k-1}, w(t)) \\text{ on } [k\\tau, k\\tau + r_k), \\qquad
          \\dot x(t) = f(x(t), u_k, w(t)) \\text{ on } [k\\tau + r_k, (k+1)\\tau).

**Idea** (theory register R-0267). The next state depends on two inputs, the old one and the new
one, so

- the successor oracle takes *pairs* of inputs :math:`(u_{k-1}, u_k)`: the finite model is built
  as usual, with :func:`input_pairs` as its inputs and a :class:`SwitchedInputOracle` as its oracle;
- the game remembers the previous input: :class:`ShortDelay`, with states
  :math:`(q, u_{k-1})`.

The moment :math:`r_k` is not known to the controller, so a box has to cover every
switching time. On the stretch in which the input may switch, the oracle lets the input take
any value between the old and the new one at every moment. For a system that is monotone in the
state, the input and the disturbance, with one input, the box is then the tight one.

Nothing else changes: the model may be a grid on the exact state, a grid of reading cells, or
knowledge boxes; readings may be lost (:class:`~ddma.methods.late_readings.LostReadings`); and whole
periods of delay are added by :func:`~ddma.methods.late_readings.late_safety` as before. A total
delay of 2.3 periods is two whole periods and a short delay of :math:`0.3\\,\\tau`.

**The form of Liu and Ozay 2016** ([liu2016finite], Thm. 4.2) has another clock and no
memory: the next reading is taken one period after the new input *starts*, and the controller
forgets the old input, so the start of a step is widened by :math:`\\overline r v`, the
distance the state can move during the delay. :class:`WidenedStartOracle` is that form.
:class:`SwitchedInputOracle` with ``clock="restart"`` has the same clock and remembers the input.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.controller.observation import seen_by
from ..core.finite_model.finite import (
    ExplicitTransitions,
    FiniteTransitions,
    IndexBoxTransitions,
    _mask,
    as_finite,
)
from ..core.geometry.sets import unwiden, widen
from ..core.guarantee.guarantees import Assumption, Citation
from .interval_reachability import (
    CT_MONO,
    CT_MONO_TIRA,
    MARGIN,
    JacobianBounds,
    MixedMonotoneReachability,
    _box,
    _cells,
    _flow_integration,
    _integration_assumption,
    _merge,
)

__all__ = [
    "InputRangeFlow",
    "MixedMonotoneFlow",
    "MonotoneFlow",
    "ShortDelay",
    "SwitchedInputOracle",
    "WidenedStartOracle",
    "input_pairs",
]

LIU_OZAY_DELAY = Citation("liu2016finite", "Sec. 4.2, Thm. 4.2 (measurement error and delay)")

CLOCKS = ("fixed", "restart")


def input_pairs(inputs) -> np.ndarray:
    """The pairs (old input, new input) of the points ``inputs`` (M, m) as rows (M^2, 2 m): row
    ``old * M + new`` is ``(inputs[old], inputs[new])``. The inputs of a finite model whose
    oracle is a :class:`SwitchedInputOracle`."""
    U = np.atleast_2d(np.asarray(inputs, float))
    M = len(U)
    return np.hstack([np.repeat(U, M, axis=0), np.tile(U, (M, 1))])


# ------------------------------------------------------------------ flows with an input range


@runtime_checkable
class InputRangeFlow(Protocol):
    """Bounds on the states reached after any time under inputs that vary in a box.

    ``image(lo, hi, u_lo, u_hi, t) -> (ylo, yhi)``: rows of boxes (k, n) that contain
    :math:`x(t)` for every start in the box ``[lo, hi]``, every input signal with values in
    ``[u_lo, u_hi]`` (k, m) and every disturbance signal. ``assumption()``, ``sources``,
    ``name`` and ``margin`` as for :class:`ddma.core.SuccessorOracle`. Any reachability tool
    that allows an uncertain input can be wrapped this way."""

    name: str
    sources: tuple

    def image(self, lo, hi, u_lo, u_hi, t):
        """Boxes that contain every state after time ``t``."""
        ...

    def assumption(self) -> Assumption:
        """What the boxes rest on."""
        ...


class MonotoneFlow:
    """An :class:`InputRangeFlow` of a system that is monotone with respect to orthants in the
    state, the input and the disturbance: two solutions from opposite corners ([meyer2021interval]
    Prop. 3.2 with the input as one more disturbance).

    - ``flow_over(t)``: for any time ``t > 0``, returns the flow over the time ``t`` with
      input and disturbance held, a function ``(x, u, w) -> (k, n)`` for rows, e.g.
      ``lambda t: ode_flow(field, t)`` (:func:`~ddma.methods.interval_reachability.ode_flow`);
    - ``eps`` (n,), ``input_signs`` (m,), ``delta`` (n_w,): 0/1 vectors, the orthants of the
      state, the input and the disturbance (0: increasing; the conditions of
      :func:`~ddma.methods.interval_reachability.orthant_signs` with the inputs added to the
      disturbances);
    - ``W``: the disturbance box; ``origin``, ``certified``: where the signs come from."""

    margin = MARGIN

    def __init__(
        self,
        flow_over: Callable,
        eps,
        input_signs,
        delta=None,
        W=None,
        *,
        origin: str = "",
        certified: bool = True,
    ):
        def signs(a, name):
            a = np.zeros(0, int) if a is None else np.asarray(a, int).ravel()
            if not np.all(np.isin(a, (0, 1))):
                raise ValueError(f"{name} must be a 0/1 vector")
            return a.astype(bool)

        self.flow_over = flow_over
        self.eps = signs(eps, "eps")
        self.input_signs = signs(input_signs, "input_signs")
        self.delta = signs(delta, "delta")
        self.w_lo, self.w_hi = _box(W, self.delta.size)
        self.origin, self.certified = origin, bool(certified)
        self.name = "monotone flow"
        self.sources = (CT_MONO, CT_MONO_TIRA)
        # asked now, so that the assumption is complete before the first image
        self.integration = _flow_integration(flow_over(1.0))
        self._flows: dict = {}

    def image(self, lo, hi, u_lo, u_hi, t):
        """Componentwise least and largest end state of the two corner solutions, widened by
        :attr:`margin`."""
        lo, hi = _cells(lo, hi, self.eps.size)
        k = len(lo)
        if t not in self._flows:
            self._flows[t] = self.flow_over(t)

        def corners(sign, a, b):
            a, b = (np.broadcast_to(v, (k, sign.size)) for v in (a, b))
            return np.vstack([np.where(sign, b, a), np.where(sign, a, b)])

        y = np.asarray(
            self._flows[t](
                corners(self.eps, lo, hi),
                corners(self.input_signs, u_lo, u_hi),
                corners(self.delta, self.w_lo, self.w_hi),
            ),
            float,
        )
        return widen(np.minimum(y[:k], y[k:]), np.maximum(y[:k], y[k:]), MARGIN)

    def assumption(self) -> Assumption:
        """The signs, and the numerical integration of the flows."""
        sign = Assumption(
            name="orthant_monotone",
            statement="the vector field is monotone with respect to the orthants eps (state), "
            "input_signs (input) and delta (disturbance) on an invariant set that contains "
            "the solutions" + (f"; from: {self.origin}" if self.origin else ""),
            parameters={
                "eps": self.eps.astype(int).tolist(),
                "input_signs": self.input_signs.astype(int).tolist(),
                "delta": self.delta.astype(int).tolist(),
            },
            certified=self.certified,
            source=CT_MONO,
        )
        parts = [sign]
        if self.integration is not None:
            parts.append(_integration_assumption(self.integration, "any time used"))
        return _merge("monotone_flow", parts, CT_MONO, sign.parameters)


class MixedMonotoneFlow:
    """An :class:`InputRangeFlow` from bounds on the Jacobians of the vector field ``f(x, u,
    w)``: one trajectory of the embedding system ([meyer2021interval] Prop. 4.1 with the input
    as one more disturbance;
    :class:`~ddma.methods.interval_reachability.MixedMonotoneReachability`).

    ``bounds``: a :class:`~ddma.methods.interval_reachability.JacobianBounds` whose ``w`` part
    has the columns of :math:`\\partial f/\\partial u` first, then those of
    :math:`\\partial f/\\partial w`. The bounds must hold on the whole space; ``n_u``: input
    dimension; ``W``: the disturbance box."""

    margin = MARGIN

    def __init__(self, f: Callable, bounds: JacobianBounds, n_u: int, W=None):
        if not isinstance(bounds, JacobianBounds):
            raise TypeError("bounds must be one JacobianBounds that holds everywhere")
        self.f, self.bounds, self.n_u = f, bounds, int(n_u)
        if bounds.n_w < self.n_u:
            raise ValueError("the w part of the bounds needs a column per input first")
        self.w_lo, self.w_hi = _box(W, bounds.n_w - self.n_u)
        self.name = "mixed-monotone flow"
        self._tools: dict = {}
        self.sources = self._tool(1.0).sources

    def _tool(self, t):
        if t not in self._tools:
            m = self.n_u
            zero = np.zeros(self.bounds.n_w)
            self._tools[t] = MixedMonotoneReachability(
                lambda x, _u, z: self.f(x, z[:, :m], z[:, m:]),
                self.bounds,
                (zero, zero),  # the real box is given per row, in image
                continuous=True,
                tau=t,
            )
        return self._tools[t]

    def image(self, lo, hi, u_lo, u_hi, t):
        """The box of the embedding trajectory at time ``t``."""
        lo, hi = _cells(lo, hi, self.bounds.n)
        k = len(lo)

        def rows(u, w):
            return np.hstack([np.broadcast_to(v, (k, np.shape(v)[-1])) for v in (u, w)])

        tool, none = self._tool(t), np.zeros((k, 0))
        return tool._flow(
            lo, hi, none, rows(u_lo, self.w_lo), rows(u_hi, self.w_hi), tool._points(lo, hi, none)
        )

    def assumption(self) -> Assumption:
        """The Jacobian bounds and the numerical integration."""
        a = self._tool(1.0).assumption()
        return dataclasses.replace(
            a, statement="(inputs counted as disturbances, for every time used) " + a.statement
        )


# ------------------------------------------------------------------------- successor oracles


def _delay(delay, tau) -> tuple:
    lo, hi = (delay, delay) if np.isscalar(delay) else delay
    lo, hi = float(lo), float(hi)
    if not 0 <= lo <= hi <= tau:
        raise ValueError(
            "delay must be a number or (least, largest) with 0 <= least <= largest <= tau; add "
            "whole periods with NetworkDelays"
        )
    return lo, hi


class SwitchedInputOracle:
    """Successor oracle (:class:`ddma.core.SuccessorOracle`) for *pairs* of inputs: the old input
    acts until an unknown moment in ``delay`` after the reading, then the new one (R-0267).

    - ``flow``: an :class:`InputRangeFlow`; ``tau``: the sampling period;
    - ``delay``: ``(least, largest)`` time from the reading to the switch, at most ``tau``, or
      one number when the switch happens at a known moment (an actuator that waits until the
      largest delay);
    - ``clock``: ``"fixed"``: readings are taken every ``tau``, so the new input acts for the
      rest of the period. ``"restart"``: the next reading is taken ``tau`` after the switch, as
      in [liu2016finite]; it needs ``speed``, a bound (n,) on :math:`|\\dot x_j|` during the
      wait, also where the state has left the state box;
    - ``pieces``: the range of the delay is cut into this many parts, each with its own box; the
      successors are the union (their hull for knowledge boxes). One is
      enough for a monotone flow with one input and a fixed clock (the box is tight, R-0267,
      item 2).

    ``box_image(lo, hi, u)`` takes rows ``u = (old, new)`` as :func:`input_pairs` makes them."""

    def __init__(self, flow, tau: float, delay, *, clock: str = "fixed", pieces: int = 1,
                 speed=None):  # fmt: skip
        self.flow, self.tau = flow, float(tau)
        if not self.tau > 0:
            raise ValueError("tau must be positive")
        self.delay = _delay(delay, self.tau)
        if clock not in CLOCKS:
            raise ValueError(f"clock must be one of {CLOCKS}")
        self.clock = clock
        self.pieces = int(pieces)
        if self.pieces != pieces or self.pieces < 1:
            raise ValueError("pieces must be an integer >= 1")
        if self.delay[0] == self.delay[1]:
            self.pieces = 1
        self.speed = None if speed is None else np.asarray(speed, float).ravel()
        if self.speed is not None and not np.all(np.isfinite(self.speed) & (self.speed >= 0)):
            raise ValueError("speed must be finite and >= 0")
        if clock == "restart" and self.delay[0] < self.delay[1] and self.speed is None:
            raise ValueError(
                "clock='restart' with a delay that varies needs speed, a bound on |dx_j/dt|"
            )
        self.margin = getattr(flow, "margin", 0.0)
        self.name = f"input switches after {self.delay[0]:g} to {self.delay[1]:g}, {flow.name}"
        self.sources = tuple(dict.fromkeys(tuple(flow.sources) + (LIU_OZAY_DELAY,)))

    def box_image(self, lo, hi, u):
        """Boxes (k, n), or (pieces, k, n), that contain every next reading's state."""
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (lo, hi))
        k = len(lo)
        u = np.atleast_2d(np.asarray(u, float))
        u = np.broadcast_to(u, (k, u.shape[1]))
        if u.shape[1] % 2:
            raise ValueError("u needs rows (old input, new input); see input_pairs")
        m = u.shape[1] // 2
        old, new = u[:, :m], u[:, m:]
        both = np.minimum(old, new), np.maximum(old, new)
        # a time difference below rounding is none
        tiny = 1e-12 * self.tau

        def move(box, u_lo, u_hi, t):
            if t <= tiny:
                return box
            # the margin against rounding is put on once, by the last flow
            return unwiden(*self.flow.image(*box, u_lo, u_hi, t), self.margin)

        cuts = np.linspace(*self.delay, self.pieces + 1)
        out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            box = move((lo, hi), old, old, float(a))
            wait = float(b - a)
            if self.clock == "fixed":
                box = move(box, *both, wait)
                box = move(box, new, new, float(self.tau - b))
            else:
                if wait > tiny:  # the state at any moment of the wait, near one of its ends
                    end = move(box, old, old, wait)
                    near = self.speed * wait / 2
                    box = np.minimum(box[0], end[0]) - near, np.maximum(box[1], end[1]) + near
                box = move(box, new, new, self.tau)
            out.append(widen(*box, self.margin))
        if self.pieces == 1:
            return out[0]
        return np.stack([b[0] for b in out]), np.stack([b[1] for b in out])

    def assumption(self) -> Assumption:
        """What the flow rests on, and the bounds on the delay."""
        a = self.flow.assumption()
        what = (
            f"the input switches between {self.delay[0]:g} and {self.delay[1]:g} time units after "
            "each reading; readings are taken "
            + (f"every {self.tau:g}" if self.clock == "fixed" else f"{self.tau:g} after the switch")
        )
        if self.clock == "restart" and self.speed is not None:
            what += f"; |dx_j/dt| <= {self.speed.tolist()}"
        return dataclasses.replace(
            a, statement=f"{a.statement}; {what}", results=tuple(a.results) + ("R-0267",)
        )


class WidenedStartOracle:
    """The delay as Liu and Ozay treat it ([liu2016finite], Thm. 4.2, the term :math:`rM` of
    :math:`\\gamma_1`): the controller forgets the old input, so when the new one starts the state
    is only known to be within ``delay * speed`` of where it was read. The next reading is taken
    one period after the new input starts.

    ``oracle``: a successor oracle for one period; ``delay``: the largest delay :math:`r`;
    ``speed`` (n,): a bound :math:`M` on :math:`|\\dot x_j|` for every old input
    during the wait, also where the state has left the state box. The inputs are the
    plain ones, not pairs, and the game needs no memory of the old input. The error of the
    reading is added by :func:`ddma.core.build_measured_abstraction` (the terms
    :math:`\\varepsilon + \\eta`)."""

    def __init__(self, oracle, delay: float, speed):
        self.oracle, self.r = oracle, float(delay)
        self.speed = np.asarray(speed, float).ravel()
        if self.r < 0 or np.any(self.speed < 0) or not np.all(np.isfinite(self.speed)):
            raise ValueError("delay and speed must be finite and >= 0")
        self.margin = getattr(oracle, "margin", 0.0)
        self.name = f"start widened by a delay of {self.r:g}, {oracle.name}"
        self.sources = tuple(dict.fromkeys(tuple(oracle.sources) + (LIU_OZAY_DELAY,)))

    def box_image(self, lo, hi, u):
        """The oracle's boxes for the widened boxes ``[lo - r M, hi + r M]``."""
        m = self.r * self.speed
        return self.oracle.box_image(np.asarray(lo, float) - m, np.asarray(hi, float) + m, u)

    def assumption(self) -> Assumption:
        """What the oracle rests on, the bound on the delay and the speed."""
        a = self.oracle.assumption()
        return dataclasses.replace(
            a,
            statement=f"{a.statement}; the input starts at most {self.r:g} time units after each "
            f"reading and the next reading is taken one period after that; "
            f"|dx_j/dt| <= {self.speed.tolist()} for every input",
            results=tuple(a.results) + ("R-0267",),
        )


# ------------------------------------------------------------------- the game remembers u_{k-1}


class ShortDelay(FiniteTransitions):
    """A finite model for pairs of inputs, turned into the game in which the controller knows the
    old input and chooses the new one (R-0267): states :math:`(q, u)`, numbered
    ``q * M + u``, and

    .. math:: (q, u) \\xrightarrow{u'} (q', u'), \\qquad q' \\in \\Delta(q, (u, u')).

    ``model``: a finite model whose inputs are ``input_pairs(inputs)``: a grid abstraction, a grid
    of reading cells, knowledge boxes, or a
    :class:`~ddma.methods.late_readings.LostReadings` of one of the first two. Hand the result to
    :func:`ddma.methods.late_readings.late_safety` or
    :func:`~ddma.methods.late_readings.late_reach_avoid_known`, with masks over the states of
    ``model`` as usual."""

    explicit = False

    def __init__(self, model, inputs):
        self.model = model
        self.inputs = np.atleast_2d(np.asarray(inputs, float))
        self.pairs = as_finite(model)
        M = len(self.inputs)
        if self.pairs.n_inputs != M * M:
            raise ValueError(
                f"the model has {self.pairs.n_inputs} inputs, not the {M * M} pairs of "
                f"input_pairs(inputs)"
            )
        base = getattr(model, "abstraction", model)
        own = getattr(base, "inputs", None)
        if own is None:
            own = getattr(getattr(base, "U", None), "points", None)
        if own is not None and not np.array_equal(np.asarray(own, float), input_pairs(self.inputs)):
            raise ValueError("the model's inputs are not input_pairs(inputs)")
        self._by_new = [self._slice(new) for new in range(M)]

    def _slice(self, new: int) -> FiniteTransitions:
        """The model with the pairs ``(old, new)`` for one ``new``: its inputs are the old
        ones."""
        M = len(self.inputs)
        T, p = self.pairs, np.arange(M) * M + new
        en = np.asarray(T.enabled_mask, bool)[:, p]
        if isinstance(T, IndexBoxTransitions):
            parts = (None, None)
            if T.parts_first is not None:
                parts = T.parts_first[:, p], T.parts_last[:, p]
            # contiguous, as the compiled kernel needs them
            first, last = (np.ascontiguousarray(a[:, p]) for a in (T.first, T.last))
            en = np.ascontiguousarray(en)
            return IndexBoxTransitions(T.shape, en, first, last, *parts, keep_parts=T.keep_parts)
        ptr, idx = T.rows()
        i = (np.arange(T.n_states)[:, None] * T.n_inputs + p).ravel()
        lens = np.where(en.ravel(), ptr[i + 1] - ptr[i], 0)
        new_ptr = np.concatenate([[0], np.cumsum(lens)])
        take = np.arange(int(new_ptr[-1])) + np.repeat(ptr[i] - new_ptr[:-1], lens)
        return ExplicitTransitions(en, new_ptr, idx[take], check=False)

    @property
    def seen(self):
        """What the controller sees, as in the model (:class:`ddma.core.Observation`)."""
        return seen_by(self.model)

    @property
    def n_states(self) -> int:
        """States of the model times the number of inputs."""
        return self.pairs.n_states * len(self.inputs)

    @property
    def n_inputs(self) -> int:
        """Number of (single) inputs."""
        return len(self.inputs)

    @property
    def enabled_mask(self) -> np.ndarray:
        """Is the pair (old, new) enabled at ``q``? One row per state, one column per input."""
        return np.asarray(self.pairs.enabled_mask, bool).reshape(self.n_states, self.n_inputs)

    def pair(self, old: int, new: int) -> int:
        """Index of the pair ``(old, new)`` among the model's inputs."""
        return int(old) * self.n_inputs + int(new)

    def number(self, q, old) -> np.ndarray:
        """State number of model state(s) ``q`` with the old input ``old``."""
        return np.asarray(q, np.int64) * self.n_inputs + np.asarray(old, np.int64)

    def lift(self, mask) -> np.ndarray:
        """A mask over the model's states as a mask over this system's states."""
        return np.repeat(_mask(mask, self.pairs.n_states), self.n_inputs)

    def successors(self, q: int, p: int) -> np.ndarray:
        """The states :math:`(q', u')`."""
        q, old = divmod(int(q), self.n_inputs)
        nxt = np.asarray(self.pairs.successors(q, self.pair(old, p)), np.int64)
        return nxt * self.n_inputs + int(p)

    def n_transitions(self) -> int:
        """The transitions of the model."""
        return self.pairs.n_transitions()

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """``good[(q, old), new]``: one evaluation of the model's operator per new input, on its
        pairs only."""
        M = self.n_inputs
        W = _mask(W, self.n_states).reshape(-1, M)
        out = np.zeros((len(W), M, M), bool)
        for new, T in enumerate(self._by_new):
            if W[:, new].any():
                out[:, :, new] = T.all_in(W[:, new].copy(), backend)
        return out.reshape(self.n_states, M)

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """Rows of :meth:`all_in`."""
        return self.all_in(W, backend)[np.asarray(states, np.intp).ravel()]
