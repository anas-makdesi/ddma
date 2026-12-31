"""Steps of different length chosen by the controller (core change CR-7, requirement 3).

**The concrete system** (`janssens2025agile`, eq. (6)). A continuous-time system
:math:`\\dot x = f(x, u, w)` with the input held constant over a step. The duration of a step
is part of the input: the controller picks :math:`(u, \\tau)` with :math:`u \\in U` and
:math:`\\tau` in a finite set :math:`T \\subset (0, \\infty)`, and the next state is the
solution at time :math:`\\tau`, :math:`x^+ = \\varphi(\\tau, x, u, w)`. With
:math:`T = \\{\\tau\\}` this is the time-:math:`\\tau` sampled system of every other method of
ddma. Step :math:`k` ends at :math:`t_{k+1} = t_k + \\tau_k` (:math:`t_0 = 0`), so a
guarantee about this discrete-time system speaks about the continuous-time system at the
*chosen instants* :math:`t_k` (:class:`~ddma.core.TimeScope` ``"chosen_instants"``), and the
time to reach a target is the sum of the chosen durations (a running cost
:math:`\\ell = \\tau`, CR-5: :func:`input_durations` gives the cost per abstract input).

**Abstractions** (`janssens2025agile`, eqs. (7)-(8), Thm. 1; theory register R-0073). An
abstract input is a pair :math:`(p, \\tau)`: :math:`P_a = P \\times T`. If, for every
:math:`\\tau \\in T`, a finite system :math:`A_\\tau` with the same states is related to the
time-:math:`\\tau` sampled system by the same feedback refinement relation :math:`R` (for
example "x lies in cell q", Reissig et al. 2017, Def. V.2), then the finite system whose
input :math:`(p, \\tau)` has the transitions of :math:`p` in :math:`A_\\tau` is related to
the system with durations by :math:`R`: the two conditions of a feedback refinement are
stated input by input, so they carry over from each :math:`A_\\tau` [elementary; it is the
argument of the source's Thm. 1]. :class:`StackedTransitions` is that finite system;
:func:`ddma.methods.durations.stack_durations` does the same for grid abstractions and keeps
their record.

**Between the instants** (R-0074, new). The speed margin of R-0065 uses the length of the
step it covers: a time of step :math:`k` lies within :math:`\\tau_k/2` of :math:`t_k` or of
:math:`t_{k+1}`, so both ends of a step of length :math:`\\tau` must keep the margin
:math:`m_j = v_j \\tau / 2` from the unsafe sets. That is a condition on the step (on its
start cell and on all its successor cells), not on a state: :func:`keep_clear` disables the
pairs that break it, which keeps the relation a feedback refinement (disabling inputs:
Reissig et al. 2017, Def. V.2 quantifies over enabled inputs only [elementary]). Long steps
then need more room than short ones.

**Durations decided by the system** (Anas, 2026-12-15: the controller first, the system
later; built 2026-12-26). The next instant comes when a condition on the state is met, so an
abstract transition knows only an interval of possible durations. That is a system of its own,
:mod:`ddma.core.system.events`; the functions here refuse the chooser ``"system"`` and name it.
:func:`step_durations` reads the shortest and longest duration of a step off both kinds.

**Room left**:

- *distances that allow a mismatch in timing* are in :mod:`ddma.core.relation.delays` for two
  systems compared move by move. For two recorded signals sampled at different instants (the
  Skorokhod distance of `deshmukh2017quantifying`) they are open: the signals of CR-1 carry
  their own time stamps, so such a distance is a new function beside
  :func:`ddma.core.signal_distance`.

The record design is ddma's (no published source); the system, the abstraction and its
relation are the cited ones.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..finite_model.finite import FiniteTransitions, as_finite
from ..guarantee.guarantees import Citation
from .systems import DirectOutput

__all__ = [
    "Durations",
    "StackedTransitions",
    "duration_choosers",
    "input_durations",
    "keep_clear",
    "register_duration_chooser",
    "step_durations",
    "with_durations",
]

#: where steps of different length chosen by the controller come from
DURATION_SOURCE = Citation(
    "janssens2025agile", "eqs. (6)-(8), Thm. 1 (durations as part of the abstract input)"
)
#: theory-register IDs: the union over durations (published, R-0073) and the per-step margin
#: between the instants (new, R-0074)
STACK_RESULT = "R-0073"
MOVE_MARGIN_RESULT = "R-0074"

_CHOOSERS: dict[str, tuple[bool, str]] = {
    "controller": (
        True,
        "the controller picks the duration of each step from a finite set, as part of its "
        "input (janssens2025agile)",
    ),
    "system": (
        False,
        "the system decides when the step ends (a condition on the state is met), so it is no "
        "part of the input; use ddma.core.event_system and "
        "ddma.methods.event_steps.build_event_abstraction (sharifikolarijani2018formal)",
    ),
}


def duration_choosers() -> Mapping[str, tuple[bool, str]]:
    """Who may choose the duration of a step (read-only view): name -> (whether the builders of
    this module accept it as part of the input, description). ``"controller"`` is accepted;
    ``"system"`` (event-triggered) has its own system and builder, which the description
    names. Extend with
    :func:`register_duration_chooser`."""
    return MappingProxyType(_CHOOSERS)


def register_duration_chooser(
    name: str, built: bool, description: str, *, replace_existing: bool = False
) -> str:
    """Add a chooser of step durations (open registry). ``built``: whether builders accept
    it. Returns ``name``."""
    if name in _CHOOSERS and not replace_existing:
        raise ValueError(f"duration chooser {name!r} is already registered")
    _CHOOSERS[name] = (bool(built), str(description))
    return name


@dataclass(frozen=True)
class Durations:
    """The finite set :math:`T` of step durations and who chooses among them.

    - ``values``: distinct positive durations, kept sorted;
    - ``chooser``: a key of :func:`duration_choosers` (``"controller"``, the only one
      builders accept so far).
    """

    values: tuple
    chooser: str = "controller"

    def __post_init__(self):
        v = tuple(sorted(float(t) for t in np.atleast_1d(np.asarray(self.values, float))))
        if not v or any(not (0 < t < np.inf) for t in v) or len(set(v)) < len(v):
            raise ValueError("durations must be distinct positive finite numbers")
        object.__setattr__(self, "values", v)
        if self.chooser not in _CHOOSERS:
            raise ValueError(
                f"unknown duration chooser {self.chooser!r}; registered: {sorted(_CHOOSERS)}"
            )

    def require_built(self) -> None:
        """Raise ``NotImplementedError`` unless builders accept this chooser."""
        if not _CHOOSERS[self.chooser][0]:
            raise NotImplementedError(
                f"durations chosen by {self.chooser!r} cannot be part of the input: "
                + _CHOOSERS[self.chooser][1]
            )

    def __len__(self) -> int:
        return len(self.values)

    def describe(self) -> str:
        """A few words, e.g. ``"tau in {0.2, 0.3}, chosen by the controller"``."""
        vals = ", ".join(f"{t:g}" for t in self.values)
        return f"tau in {{{vals}}}, chosen by the {self.chooser}"

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "durations", "values": list(self.values), "chooser": self.chooser}


def _as_durations(durations) -> Durations:
    d = durations if isinstance(durations, Durations) else Durations(tuple(durations))
    d.require_built()
    return d


def with_durations(
    system,
    durations,
    *,
    flow: Callable | None = None,
    substeps: int = 10,
    name: str | None = None,
):
    """The discrete-time system whose input is :math:`(u, \\tau)`, :math:`\\tau \\in T`, and
    whose step is the solution of the continuous-time ``system`` at time :math:`\\tau` with
    the input (and the disturbance) held constant (`janssens2025agile`, eq. (6)).

    - ``system``: a continuous-time record (:class:`~ddma.core.ContinuousTimeSystem`, or a
      continuous-time :class:`~ddma.core.LinearSystem`).
    - ``durations``: the finite set :math:`T` (a :class:`Durations` or numbers).
    - ``flow(x, u, tau, w)``: the exact solution at time ``tau`` on rows, when known (for
      example ``ddma.benchmarks.vehicle_maze.flow``); the link is then recorded as
      ``"exact"`` (the caller vouches for it). Without it each step integrates the vector
      field numerically (``system.discretize(tau, substeps)``), recorded as
      ``"numerical"``.

    The input set is the product :math:`U \\times T` (:class:`~ddma.core.ProductSet`, factor
    names ``"u"`` and ``"tau"``): an input row is :math:`u` followed by its duration in the
    last column. The time domain is :class:`~ddma.core.DiscreteTime` with ``durations``
    and no period, so a guarantee about the result reads "at chosen instants"
    (:func:`~ddma.core.time_scope`). A duration outside :math:`T` raises ``ValueError``.
    """
    from ..geometry.products import ProductSet
    from ..geometry.sets import FiniteSet
    from .statespace import DiscreteTimeSystem
    from .timedomain import DiscreteTime, SampledFrom, is_continuous_time

    d = _as_durations(durations)
    if not is_continuous_time(system):
        raise ValueError("with_durations needs a continuous-time system")
    T = np.asarray(d.values, float)
    n_x, n_u = int(system.n_x), int(system.n_u)
    has_w = not (system.disturbance is None and not system.n_w)
    if flow is None:
        parts = {float(t): system.discretize(float(t), substeps) for t in T}

        def advance(x, u, t, w):
            return parts[t].dynamics(x, u, w)

        link = SampledFrom(
            "numerical",
            f"classical Runge-Kutta, {int(substeps)} steps per step, steps of the chosen durations",
            disturbance="constant" if has_w else "none",
        )
    else:
        if not callable(flow):
            raise TypeError("flow must be callable flow(x, u, tau, w)")

        def advance(x, u, t, w):
            return flow(x, u, t, w)

        link = SampledFrom(
            "exact",
            "flow given by the caller, steps of the chosen durations",
            disturbance="constant" if has_w else "none",
        )

    def dynamics(x, v, w):
        x = np.asarray(x, float)
        v = np.asarray(v, float)
        out = np.empty_like(x)
        tau = v[:, n_u]
        known = np.isin(tau, T)
        if not known.all():
            bad = float(tau[~known][0])
            raise ValueError(f"duration {bad} is not one of {d.values}")
        for t in np.unique(tau):
            rows = tau == t
            wk = None if w is None else np.asarray(w, float)[rows]
            out[rows] = np.asarray(advance(x[rows], v[rows, :n_u], float(t), wk), float).reshape(
                -1, n_x
            )
        return out

    outputs = system.output_map
    if isinstance(outputs, DirectOutput):  # the duration is no input of the old output map
        links = outputs.depends
        if links is not None:
            links = np.hstack([links, np.zeros((len(links), 1), bool)])
        outputs = DirectOutput(_WithoutDuration(system.output_map, n_u), links)
    U = ProductSet((system.input_space, FiniteSet(T.reshape(-1, 1))), names=("u", "tau"))
    out = DiscreteTimeSystem(
        dynamics,
        system.state_space,
        U,
        disturbance=system.disturbance,
        n_w=system.n_w,
        output_space=system.output_space,
        initial=system.initial,
        time=DiscreteTime(None, sampled_from=link, durations=d.values),
        measurement_noise=system.measurement_noise,
        output_map=outputs,
        name=(system.name + "_durations") if name is None else name,
        state_names=system.state_names,
        input_names=tuple(system.input_names) + ("tau",) if system.input_names else (),
        disturbance_names=system.disturbance_names,
    )
    if system.output_space is None:
        object.__setattr__(out, "output_space", None)
    return out


class _WithoutDuration:
    """A direct output map that gets the first ``n_u`` inputs only."""

    def __init__(self, outputs, n_u: int):
        self.outputs, self.n_u = outputs, n_u

    def __call__(self, x, v):
        return self.outputs(x, v[:, : self.n_u])


class StackedTransitions(FiniteTransitions):
    """The finite system whose inputs are those of several finite systems on the same
    states, one after the other: input :math:`p` of part :math:`j` is input
    ``offsets[j] + p``, with the transitions it has in part :math:`j`.

    With one part per duration :math:`\\tau \\in T` (each related to the time-:math:`\\tau`
    sampled system by the same feedback refinement relation) it is the abstraction of the
    system with durations (`janssens2025agile`, eqs. (7)-(8), Thm. 1; R-0073). ``durations``
    (optional, one per part) records the duration of each part; :attr:`input_durations`
    then gives it per input.

    The operators are the parts' own (:meth:`all_in` puts their answers side by side), so
    each part keeps its fast path; :meth:`rows` merges the parts' rows.
    """

    def __init__(self, parts: Sequence, durations: Sequence | None = None):
        parts = tuple(as_finite(p) for p in parts)
        if not parts:
            raise ValueError("StackedTransitions needs at least one part")
        n = parts[0].n_states
        if any(p.n_states != n for p in parts):
            raise ValueError("every part must have the same states")
        if durations is not None:
            durations = tuple(float(t) for t in durations)
            if len(durations) != len(parts):
                raise ValueError("one duration per part")
        self.parts = parts
        self.durations = durations
        sizes = [p.n_inputs for p in parts]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        self.explicit = all(p.explicit for p in parts)

    @property
    def n_states(self) -> int:
        """:math:`|Q|`, shared by the parts."""
        return int(self.parts[0].n_states)

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`: the sum of the parts' input counts."""
        return int(self.offsets[-1])

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool: the parts' masks side by side."""
        r = self.__dict__.get("_enabled")
        if r is None:
            r = np.hstack([np.asarray(p.enabled_mask, bool) for p in self.parts])
            self.__dict__["_enabled"] = r
        return r

    @property
    def input_durations(self) -> np.ndarray | None:
        """(|P|,): the duration of each input (None when no durations were given)."""
        if self.durations is None:
            return None
        sizes = np.diff(self.offsets)
        return np.repeat(np.asarray(self.durations, float), sizes)

    def part_of(self, p: int) -> tuple[int, int]:
        """``(j, p_j)``: the part an input comes from and its number there."""
        j = int(np.searchsorted(self.offsets, int(p), side="right") - 1)
        if not 0 <= j < len(self.parts) or p >= self.n_inputs:
            raise IndexError(f"input {p} out of range")
        return j, int(p) - int(self.offsets[j])

    def successors(self, q: int, p: int) -> np.ndarray:
        """:math:`\\Delta(q, p)`, the part's own."""
        j, pj = self.part_of(p)
        return self.parts[j].successors(q, pj)

    def all_in(self, W, backend: str = "auto") -> np.ndarray:
        """The parts' :meth:`~FiniteTransitions.all_in` side by side."""
        return np.hstack([p.all_in(W, backend) for p in self.parts])

    def all_in_rows(self, states, W, backend: str = "auto") -> np.ndarray:
        """The parts' :meth:`~FiniteTransitions.all_in_rows` side by side."""
        return np.hstack([p.all_in_rows(states, W, backend) for p in self.parts])

    def rows(self, backend: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """``(ptr, idx)`` in compressed rows, pair ``(q, p)`` being row
        ``q * n_inputs + p``, merged from the parts' rows."""
        n, n_p = self.n_states, self.n_inputs
        lens, ids, rowid = [], [], []
        for off, part in zip(self.offsets[:-1], self.parts):
            ptr, idx = part.rows(backend)
            ptr = np.asarray(ptr, np.int64)
            k = part.n_inputs
            ln = np.diff(ptr).reshape(n, k)
            lens.append(ln)
            q, pj = np.divmod(np.repeat(np.arange(n * k), np.diff(ptr)), k)
            rowid.append(q * n_p + off + pj)
            ids.append(np.asarray(idx, np.int64))
        lens = np.hstack(lens).ravel()
        ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        rowid = np.concatenate(rowid) if rowid else np.zeros(0, np.int64)
        order = np.argsort(rowid, kind="stable")
        idx = np.concatenate(ids)[order] if ids else np.zeros(0, np.int64)
        return ptr, idx


def input_durations(abst) -> np.ndarray:
    """(|P|,): the duration of every abstract input of ``abst`` (an abstraction built with
    durations: :class:`StackedTransitions` with durations, or a grid abstraction from
    :func:`ddma.methods.durations.stack_durations`). It is the running cost of time to
    target (:func:`ddma.cell_costs` with ``step=input_durations(abst)``). Raises
    ``ValueError`` when ``abst`` has no durations."""
    d = getattr(abst, "input_durations", None)
    if d is None:
        raise ValueError("this abstraction has no durations")
    return np.asarray(d, float).reshape(-1)


def step_durations(abst) -> tuple[np.ndarray, np.ndarray]:
    """``(shortest, longest)``, each (|Q|, |P|): the least and the largest time that a step
    from abstract state :math:`q` under abstract input :math:`p` can last. Equal when the
    controller chooses the duration (:func:`input_durations`), an interval when the system
    decides (:func:`ddma.methods.event_steps.build_event_abstraction`). The largest is the
    running cost of time to target, ``ddma.cell_costs(step=step_durations(abst)[1])``. Raises
    ``ValueError`` when ``abst`` has no durations."""
    lo, hi = getattr(abst, "shortest_steps", None), getattr(abst, "longest_steps", None)
    if lo is not None and hi is not None:
        return np.array(lo, float), np.array(hi, float)
    d = np.repeat(input_durations(abst)[None, :], abst.n_states, axis=0)
    return d, d.copy()


def keep_clear(abst, unsafe: np.ndarray) -> np.ndarray:
    """The pairs :math:`(q, p)` of the finite system ``abst`` that keep a step away from
    ``unsafe`` at both of its ends: :math:`p` enabled at :math:`q`, :math:`q` not unsafe
    and every successor not unsafe. (|Q|, |P|) bool.

    Use (R-0074, new): with ``unsafe`` the cells that meet the unsafe sets grown by the
    margin :math:`v\\tau/2` of a duration :math:`\\tau`
    (:func:`ddma.core.guarantee.intersample.grow`,
    :func:`ddma.core.guarantee.intersample.speed_margin`), restrict the part of that duration to
    these pairs; a closed-loop run then keeps out of the unsafe sets at all times, not only at the
    chosen instants. Disabling pairs keeps a feedback refinement (`reissig2017feedback`, Def. V.2:
    its conditions quantify over enabled inputs only) [elementary]."""
    T = as_finite(abst)
    unsafe = np.asarray(unsafe, bool).reshape(-1)
    if unsafe.size != T.n_states:
        raise ValueError("unsafe must have one entry per state")
    return T.all_in(~unsafe) & ~unsafe[:, None]
