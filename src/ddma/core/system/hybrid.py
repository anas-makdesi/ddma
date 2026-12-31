"""Hybrid systems: modes in the state, jumps between them, and one step of fixed length.

**The system** (Tabuada 2009, Def. 7.3 and 7.5; Henzinger 1996, Def. 1.3). A state is
a pair :math:`(m, x)` of a mode :math:`m \\in \\mathcal M` and a continuous state :math:`x` in
the mode's *region* :math:`\\mathrm{In}_m` (the source's invariant). The system moves in two
ways, kept apart here as in the source:

- *flow*: :math:`x` follows the dynamics of mode :math:`m` and must stay in
  :math:`\\mathrm{In}_m`;
- *jump*: an edge :math:`e : m \\to m'` may be taken when :math:`x` lies in its guard
  :math:`G_e`; the state becomes :math:`(m', R_e(x))` with the reset :math:`R_e`.

ddma's additions to the source: who decides about a jump, inputs and disturbances in the flow,
closed regions, a reset that has to land in the region only where the jump is taken, and flows
of any duration (Def. 7.5 ties a flow to a partition of the states).

A jump *may* happen in its guard and *must* happen only when the flow cannot go on in the
region (the reading of Tabuada 2009, Ex. 7.4, a remark there). Each jump says who decides
about it (:attr:`ModeJump.chosen_by`): the controller or the surroundings
(``"environment"``).

**One step** (ddma's reading, new; accepted by Anas 2026-12-24). A sampled controller sees the
system once per period :math:`\\tau`, so flow and jump must be put together into one step.
:class:`StepRule` says how:

- ``"jump_first"`` (default): the controller may order a jump, then the flow runs for one
  period (a switched system works like this: pick the mode, hold it);
- ``"flow_first"``: the flow runs, then the controller's jump is taken at the end (the order in
  the runs of timed automata, Alur and Dill 1994, Def. 3.8, whose steps have free length and
  always end with a jump);
- ``"until_event"``: no fixed length, the step ends when something happens. It is registered,
  and methods bring their own construction; the general builder refuses it.

At most ``max_jumps`` jumps may happen in a step of fixed length (1 by default). The controller
orders at most one of them, because it acts once per step; the others are made by the
surroundings. They may jump at any time of the step (``environment="anytime"``), both ends
included, or only at the step instants, at most once per instant (``"step_instants"``). The
latter is an assumption about them, which every guarantee names. Girard, Pola and Tabuada 2010,
Sec. 4, assume the same instants for a switching that a *controller* does; asking it of the
surroundings is ddma's reading.

:class:`HybridStep` is the resulting discrete-time system. Its finite model is built by
:func:`ddma.core.build_hybrid_abstraction` (:mod:`ddma.core.finite_model.hybrid_finite`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from ..bound.dynamics import PointDynamics, VectorField
from ..capability import has
from ..guarantee.guarantees import Assumption, Citation
from .modes import Modes
from .systems import _SignatureMixin
from .timedomain import ContinuousTime, DiscreteTime, SampledFrom, TimeDomain, Uncertainty

__all__ = [
    "AffineReset",
    "HybridInputs",
    "HybridStep",
    "HybridSystem",
    "HybridTime",
    "ModeJump",
    "ModeRegions",
    "StepRule",
    "jump_choosers",
    "register_jump_chooser",
    "register_step_rule",
    "step_rules",
]

HYBRID_SOURCE = Citation("tabuada2009verification", "Def. 7.3, Def. 7.5, Ex. 7.4")

_CHOOSERS: dict[str, tuple[bool, str]] = {
    "control": (True, "the controller decides whether the jump is taken"),
    "environment": (
        True,
        "the surroundings decide; a guarantee must hold whether or not they jump",
    ),
    "chance": (False, "the jump is taken with a probability; room left, no builder yet"),
}

_RULES: dict[str, tuple[bool, str]] = {
    "jump_first": (True, "a jump ordered by the controller, then flow for one period"),
    "flow_first": (True, "flow for one period, then a jump ordered by the controller"),
    "until_event": (
        False,
        "flow until something happens (a guard or the edge of the region is reached), then a "
        "jump; steps have no fixed length, and methods bring their own construction",
    ),
}


def jump_choosers() -> Mapping[str, tuple[bool, str]]:
    """Who may decide about a jump (read-only view): name -> (whether the general builder
    accepts it, description). Extend with :func:`register_jump_chooser`."""
    return MappingProxyType(_CHOOSERS)


def register_jump_chooser(
    name: str, built: bool, description: str, *, replace_existing: bool = False
) -> str:
    """Add a jump chooser (open registry). ``built``: whether the general builder accepts it.
    Returns ``name``."""
    if name in _CHOOSERS and not replace_existing:
        raise ValueError(f"jump chooser {name!r} is already registered")
    _CHOOSERS[name] = (bool(built), str(description))
    return name


def step_rules() -> Mapping[str, tuple[bool, str]]:
    """How flow and jump make one step (read-only view): name -> (whether the general builder
    accepts it, description). Extend with :func:`register_step_rule`."""
    return MappingProxyType(_RULES)


def register_step_rule(
    name: str, built: bool, description: str, *, replace_existing: bool = False
) -> str:
    """Add a step rule (open registry). ``built``: whether the general builder accepts it.
    Returns ``name``."""
    if name in _RULES and not replace_existing:
        raise ValueError(f"step rule {name!r} is already registered")
    _RULES[name] = (bool(built), str(description))
    return name


@dataclass(frozen=True)
class HybridTime(TimeDomain):
    """Hybrid time: time runs during the flow and stands still during a jump (Tabuada 2009,
    Def. 7.5, where flows are labelled with their duration and jumps are separate moves)."""

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "hybrid_time"}


def _d(v):
    return v.to_dict() if hasattr(v, "to_dict") else None


def _sum_out(a, c_lo, c_hi):
    """Outward-rounded ``[a + c_lo, a + c_hi]``; exact sums are kept as they are."""

    def add(x, c, way):
        s = x + c
        with np.errstate(invalid="ignore"):
            b = s - x
            err = (x - (s - b)) + (c - b)  # TwoSum: s + err = x + c exactly
        bad = np.isfinite(s) & ((err < 0) if way < 0 else (err > 0))
        return np.where(bad, np.nextafter(s, way * np.inf), s)

    return add(a, c_lo, -1), add(a, c_hi, 1)


class AffineReset:
    """The reset :math:`R(x) = A x + b`.

    :meth:`assign` gives the common case "set some coordinates to a value, keep the others"
    (a timer set back to 0). On boxes, a coordinate that is kept, shifted or set to a constant is
    exact up to outward rounding; any other is widened by a few units in the last place.
    """

    def __init__(self, A, b=None):
        self.A = np.atleast_2d(np.asarray(A, dtype=float))
        self.b = np.zeros(self.A.shape[0]) if b is None else np.asarray(b, dtype=float).reshape(-1)
        if self.b.size != self.A.shape[0]:
            raise ValueError("b needs one entry per row of A")
        if not (np.all(np.isfinite(self.A)) and np.all(np.isfinite(self.b))):
            raise ValueError("A and b must be finite")
        ones = (self.A == 1).sum(axis=1) == 1
        zeros = (self.A != 0).sum(axis=1)
        self._kept = ones & (zeros == 1)  # x_j + b
        self._exact = self._kept | (zeros == 0)

    @classmethod
    def assign(cls, n: int, values: Mapping[int, float]) -> AffineReset:
        """Set coordinate ``i`` to ``values[i]`` and keep the others (``n`` coordinates)."""
        A, b = np.eye(int(n)), np.zeros(int(n))
        for i, v in values.items():
            A[int(i)] = 0.0
            b[int(i)] = float(v)
        return cls(A, b)

    def __call__(self, x) -> np.ndarray:
        """:math:`R(x)` for one point or rows."""
        return np.asarray(x, dtype=float) @ self.A.T + self.b

    def box_image(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """Boxes containing the images of the boxes ``[lo, hi]`` (k, n)."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        P, N = np.maximum(self.A, 0), np.minimum(self.A, 0)

        def terms(M, z):  # with 0 * inf = 0
            with np.errstate(invalid="ignore"):
                t = M[None] * z[:, None, :]
            return np.where(M[None] == 0, 0.0, t).sum(axis=2)

        out_lo = _sum_out(terms(P, lo) + terms(N, hi), self.b, self.b)[0]
        out_hi = _sum_out(terms(P, hi) + terms(N, lo), self.b, self.b)[1]
        big = np.maximum(np.abs(np.where(np.isfinite(lo), lo, 0)), np.abs(
            np.where(np.isfinite(hi), hi, 0)))  # fmt: skip
        err = (big @ np.abs(self.A).T + np.abs(self.b)) * (4 + self.A.shape[1]) * 2.0**-52
        err = np.where(self._exact, 0.0, err)
        return out_lo - err, out_hi + err

    def open_image(self, open_hi) -> np.ndarray:
        """For boxes whose upper end on axis ``j`` is not part of the box where
        ``open_hi[:, j]``: the same flags of the images (True only for coordinates that are
        kept or shifted)."""
        op = np.atleast_2d(np.asarray(open_hi, bool))
        out = np.zeros((op.shape[0], self.A.shape[0]), bool)
        for i in np.flatnonzero(self._kept):
            out[:, i] = op[:, int(np.flatnonzero(self.A[i])[0])]
        return out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "affine_reset", "A": self.A.tolist(), "b": self.b.tolist()}


@dataclass(frozen=True, eq=False)
class ModeJump:
    """An edge :math:`e : m \\to m'` of a hybrid system (Tabuada 2009, Def. 7.3).

    - ``source``, ``target``: the modes (numbers or names);
    - ``guard``: the set :math:`G_e` where the jump may be taken (None: everywhere in the
      source's region). The source asks for :math:`G_e \\subseteq \\mathrm{In}_m`; here a
      state must lie in both the guard and the region, except at the end of a discrete-time
      flow, where a state that has left the region may still jump (a piecewise system read
      as a hybrid one, :meth:`HybridSystem.from_piecewise`; ddma's extension);
    - ``reset``: :math:`R_e`, None for "x stays", an :class:`AffineReset`, or any callable on
      rows that also has ``box_image(lo, hi)`` (needed by the finite model only);
    - ``chosen_by``: a key of :func:`jump_choosers`.
    """

    source: Any
    target: Any
    guard: Any = None
    reset: Any = None
    chosen_by: str = "control"
    name: str = ""

    def __post_init__(self):
        if self.chosen_by not in _CHOOSERS:
            raise ValueError(f"chosen_by must be one of {sorted(_CHOOSERS)}")
        if self.guard is not None and not callable(getattr(self.guard, "contains", None)):
            raise TypeError("a guard is a set (it needs contains)")
        if self.reset is not None and not callable(self.reset):
            raise TypeError("a reset is callable on rows of states")

    def in_guard(self, x):
        """Whether each row of ``x`` (or one point) lies in the guard."""
        x = np.asarray(x, dtype=float)
        if self.guard is None:
            return True if x.ndim <= 1 else np.ones(len(x), bool)
        r = np.asarray(self.guard.contains(np.atleast_2d(x)), bool).reshape(-1)
        return bool(r[0]) if x.ndim <= 1 else r

    def apply(self, x) -> np.ndarray:
        """:math:`R_e(x)` for one point or rows."""
        x = np.asarray(x, dtype=float)
        if self.reset is None:
            return x.copy()
        out = np.asarray(self.reset(np.atleast_2d(x)), dtype=float)
        return out[0] if x.ndim <= 1 else out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "jump",
            "source": self.source,
            "target": self.target,
            "guard": _d(self.guard),
            "reset": "identity"
            if self.reset is None
            else _d(self.reset) or getattr(self.reset, "__name__", type(self.reset).__name__),
            "chosen_by": self.chosen_by,
            "name": self.name,
        }


class ModeRegions:
    """The state set :math:`\\{(m, x) : x \\in \\mathrm{In}_m\\}` of a hybrid system. An
    element is a tuple of a mode number and a point; the modes may have different numbers of
    coordinates."""

    def __init__(self, modes: Modes, regions):
        self.modes = modes if isinstance(modes, Modes) else Modes(modes)
        self.regions = tuple(regions)
        if len(self.regions) != self.modes.n:
            raise ValueError(f"{self.modes.n} modes but {len(self.regions)} regions")

    def contains(self, z):
        """Membership of ``(m, x)``: one mode with a point (a boolean) or with rows (one
        boolean per row)."""
        m, x = z
        x = np.asarray(x, dtype=float)
        try:
            R = self.regions[self.modes.index(m)]
        except (KeyError, ValueError):
            return False if x.ndim <= 1 else np.zeros(len(x), bool)
        r = np.asarray(R.contains(np.atleast_2d(x)), bool).reshape(-1)
        return bool(r[0]) if x.ndim <= 1 else r

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "mode_regions",
            "modes": self.modes.to_dict(),
            "regions": [_d(r) for r in self.regions],
        }


@dataclass(frozen=True, eq=False)
class HybridSystem(_SignatureMixin):
    """A hybrid system: one region and one dynamics per mode, and jumps between the modes
    (Tabuada 2009, Def. 7.3; module docstring).

    Parameters
    ----------
    modes : a :class:`~ddma.core.Modes` set, a count or names.
    systems : one system per mode, all continuous-time (with ``rhs``) or all discrete-time
        (with ``step``). They may differ in the number of states, but share the number of
        inputs.
    regions : one set per mode, :math:`\\mathrm{In}_m`; default the systems' state spaces.
    jumps : the :class:`ModeJump` records.
    flows : optional exact solutions, one callable ``flow(x, u, t, w)`` on rows per mode (None
        entries allowed); used by :meth:`flow` instead of numerical integration. The caller
        vouches for them.
    input_space : optional set that every input must lie in, beside the mode's own.
    one_jump_per_instant : a fact about the system: its surroundings make at most one jump at
        an instant (a switched system picks one mode). Only read for discrete-time modes.

    The moves are :meth:`flow` and :meth:`jump`, never one step: that is what
    :class:`HybridStep` adds.
    """

    modes: Any = None
    systems: tuple = ()
    regions: tuple | None = None
    jumps: tuple = ()
    flows: tuple | None = None
    one_jump_per_instant: bool = False
    state_space: Any = field(default=None, init=False)
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=HybridTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""

    def __post_init__(self):
        put = object.__setattr__
        modes = self.modes if isinstance(self.modes, Modes) else Modes(self.modes)
        put(self, "modes", modes)
        systems = tuple(self.systems)
        put(self, "systems", systems)
        if len(systems) != modes.n:
            raise ValueError(f"{modes.n} modes but {len(systems)} systems")
        dt = all(has(s, PointDynamics) and isinstance(s.time, DiscreteTime) for s in systems)
        ct = all(has(s, VectorField) and isinstance(s.time, ContinuousTime) for s in systems)
        if not (dt or ct):
            raise TypeError(
                "every mode must be a discrete-time system with step, or every mode a "
                "continuous-time system with rhs"
            )
        put(self, "discrete", dt)
        if dt and any(s.time != systems[0].time for s in systems):
            raise ValueError("discrete-time modes must share one time domain")
        regions = self.regions
        regions = tuple(s.state_space for s in systems) if regions is None else tuple(regions)
        put(self, "regions", regions)
        put(self, "state_space", ModeRegions(modes, regions))
        if len({int(s.n_u) for s in systems}) != 1:
            raise ValueError("every mode must have the same number of inputs n_u")
        put(self, "n_u", int(systems[0].n_u))
        jumps = []
        for e in self.jumps:
            e = replace(e, source=modes.index(e.source), target=modes.index(e.target))
            jumps.append(e)
        put(self, "jumps", tuple(jumps))
        if self.flows is not None:
            put(self, "flows", tuple(self.flows))
            if len(self.flows) != modes.n:
                raise ValueError("give one flow (or None) per mode")
        self._check_dims()
        super().__post_init__()

    def _check_dims(self):
        n = [int(s.n_x) for s in self.systems]

        def need(what, S, k):
            d = getattr(S, "dim", None)
            if d is not None and int(d) != k:
                raise ValueError(f"{what} has {int(d)} coordinates, the mode has {k}")

        for m, R in enumerate(self.regions):
            need(f"the region of mode {self.modes.name(m)}", R, n[m])
        for i, e in enumerate(self.jumps):
            need(f"the guard of jump {i}", e.guard, n[e.source])
            shape = (n[e.target], n[e.source])
            if isinstance(e.reset, AffineReset) and e.reset.A.shape != shape:
                raise ValueError(f"the reset of jump {i} needs a matrix of shape {shape}")
            if e.reset is None and shape[0] != shape[1]:
                raise ValueError(f"jump {i} needs a reset: the modes differ in dimension")

    # -- moves --------------------------------------------------------------------------
    def can_jump(self, z, e: int):
        """Whether jump number ``e`` may be taken in ``z = (m, x)`` (one point or rows):
        ``m`` is its source and ``x`` lies in its guard and in the region."""
        m, x = z
        x = np.asarray(x, dtype=float)
        j = self.jumps[int(e)]
        if self.modes.index(m) != j.source:
            return False if x.ndim <= 1 else np.zeros(len(x), bool)
        return j.in_guard(x) & self.state_space.contains((m, x))

    def jump(self, z, e: int) -> tuple:
        """The state after jump number ``e``: ``(m', R_e(x))``. Raises ValueError where the
        jump cannot be taken or lands outside the target's region."""
        if not np.all(self.can_jump(z, e)):
            raise ValueError(f"jump {e} cannot be taken in {z!r}")
        return self._land(z[1], self.jumps[int(e)])

    def _land(self, x, j: ModeJump) -> tuple:
        out = (j.target, j.apply(x))
        if not np.all(self.state_space.contains(out)):
            raise ValueError(f"the jump to mode {j.target} lands outside that mode's region")
        return out

    def flow(self, z, u, duration: float | None = None, w=None) -> tuple:
        """The state after flowing for ``duration`` in mode ``m`` (one step, no ``duration``,
        for discrete-time modes), with ``u`` and ``w`` held constant.

        The continuous-time flow is the exact one of :attr:`flows` where given, else it is
        integrated numerically (``discretize``). The region is **not** checked, neither at
        the end nor on the way."""
        m, x = z
        m = self.modes.index(m)
        x = np.asarray(x, dtype=float)
        X = np.atleast_2d(x)
        s = self.systems[m]

        def rows(a, n):
            if a is None:
                return np.zeros((len(X), n))
            a = np.asarray(a, dtype=float)
            return a if a.ndim == 2 and len(a) == len(X) else np.tile(a.reshape(1, n), (len(X), 1))

        U, W = rows(u, self.n_u), rows(w, int(getattr(s, "n_w", 0) or 0))
        if self.discrete:
            if duration is not None:
                raise ValueError("a discrete-time flow is one step, without a duration")
            Y = s.step(X, U, W)
        elif duration is None or not float(duration) >= 0:
            raise ValueError("a continuous-time flow needs a duration >= 0")
        elif float(duration) == 0:
            Y = X.copy()
        elif self.flows is not None and self.flows[m] is not None:
            Y = self.flows[m](X, U, float(duration), W)
        else:
            Y = s.discretize(float(duration)).step(X, U, W)
        Y = np.asarray(Y, dtype=float)
        return m, (Y[0] if x.ndim <= 1 else Y)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: nothing (flow and jump are separate moves, no
        kernel of ddma steps them)."""
        return ()

    # -- readings of the other mode records ---------------------------------------------
    @classmethod
    def from_switched(cls, S, name: str = "") -> HybridSystem:
        """A :class:`~ddma.core.SwitchedSystem` as a hybrid system: every mode may jump to
        every other one, everywhere, with :math:`x` unchanged, decided by whoever chooses the
        mode of ``S``.

        With ``"jump_first"`` and jumps at the step instants only, its step is that of
        ``S``: pick the mode, then flow [elementary]."""
        jumps = tuple(
            ModeJump(a, b, chosen_by=S.chosen_by)
            for a in range(S.modes.n)
            for b in range(S.modes.n)
            if a != b
        )
        systems = S.systems
        if S.n_w:  # the switched system draws w from one set for all modes
            W = S.mode_disturbance
            systems = tuple(s if s.disturbance is W else replace(s, disturbance=W) for s in systems)
        return cls(
            modes=S.modes,
            systems=systems,
            regions=(S.state_space,) * S.modes.n,
            jumps=jumps,
            input_space=S.control_space,
            one_jump_per_instant=True,
            name=name or S.name,
        )

    @classmethod
    def from_piecewise(cls, P, name: str = "") -> HybridSystem:
        """A :class:`~ddma.core.PiecewiseSystem` as a hybrid system: the regions are those of
        ``P``, and the surroundings jump into mode :math:`m'` where :math:`x` lies in its
        region, with :math:`x` unchanged.

        In discrete time, with ``"flow_first"``, its step is that of ``P`` for every state
        whose successor lies in exactly one region [elementary]. Two differences remain: on a
        shared boundary ``P`` takes the lowest mode, the hybrid system any of them; and a
        state that ends in no region stays there in ``P`` but blocks here (the finite model
        disables such an input). Refused when ``P`` has its own rule ``mode_of``."""
        if P.mode_of is not None:
            raise ValueError("a piecewise system with its own rule mode_of has no region sets")
        n = P.modes.n
        jumps = tuple(
            ModeJump(a, b, guard=P.regions[b], chosen_by="environment")
            for a in range(n)
            for b in range(n)
            if a != b
        )
        return cls(
            modes=P.modes,
            systems=P.systems,
            regions=P.regions,
            jumps=jumps,
            input_space=P.input_space,
            one_jump_per_instant=True,
            name=name or P.name,
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = self._signature_dict()
        out.update(
            {
                "type": "hybrid_system",
                "modes": self.modes.to_dict(),
                "systems": [_d(s) for s in self.systems],
                "regions": [_d(r) for r in self.regions],
                "jumps": [e.to_dict() for e in self.jumps],
            }
        )
        return out


@dataclass(frozen=True)
class StepRule:
    """How flow and jump make one step (module docstring).

    - ``order``: a key of :func:`step_rules`;
    - ``period``: the length :math:`\\tau` of a step (continuous-time modes with a rule of
      fixed length; None otherwise);
    - ``max_jumps``: most jumps in one step, those of the controller (one at most) and of the
      surroundings together. An input is possible only where no run could make more. A jump at
      the very start or end of the step counts: a thermostat that needs one minute between two
      jumps can make three in a step of two minutes;
    - ``environment``: when the surroundings may jump, ``"anytime"`` during the step or only
      at the ``"step_instants"``, at most once at each. The latter is an assumption about them,
      listed by :meth:`assumptions`. Discrete-time modes have step instants only; there
      ``"anytime"`` means that the builder checks that no second jump could follow at the same
      instant.
    """

    order: str = "jump_first"
    period: float | None = None
    max_jumps: int = 1
    environment: str = "anytime"

    def __post_init__(self):
        if self.order not in _RULES:
            raise ValueError(f"unknown step rule {self.order!r}; registered: {sorted(_RULES)}")
        if self.environment not in ("anytime", "step_instants"):
            raise ValueError("environment must be 'anytime' or 'step_instants'")
        if self.period is not None and not 0 < float(self.period) < np.inf:
            raise ValueError("the period must be positive and finite")
        if not isinstance(self.max_jumps, (int, np.integer)) or self.max_jumps < 1:
            raise ValueError("max_jumps must be a whole number, at least 1")

    def assumptions(self, system: HybridSystem) -> tuple:
        """What the rule assumes about the real system beyond its record: that the
        surroundings jump at the step instants only, at most once at each
        (``environment="step_instants"`` and a jump they decide; not listed for discrete-time
        modes with ``one_jump_per_instant``), or, for ``"until_event"``, that time
        advances (no infinitely many jumps in finite time). Neither is checked, so a
        guarantee with one of them is conditional."""
        out = []
        env = any(e.chosen_by == "environment" for e in system.jumps)
        if self.order == "until_event":
            out.append(
                Assumption(
                    "time_advances",
                    "every run lasts for ever: no infinitely many jumps in finite time",
                    certified=False,
                )
            )
        elif (
            env
            and self.environment == "step_instants"
            and not (system.discrete and system.one_jump_per_instant)
        ):
            out.append(
                Assumption(
                    "synchronous_switching",
                    "the surroundings jump only at the step instants t = k tau, at most once "
                    "at each",
                    certified=False,
                )
            )
        return tuple(out)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "step_rule",
            "order": self.order,
            "period": self.period,
            "max_jumps": self.max_jumps,
            "environment": self.environment,
        }


class HybridInputs:
    """The input set of a hybrid step: rows :math:`(a, u)` with :math:`a = 0` for "no jump",
    :math:`a = e + 1` for "take jump number :math:`e`" (jumps the controller decides), and
    :math:`u` in the input set of some mode. Which inputs are possible in a state is a matter
    of the state."""

    def __init__(self, system: HybridSystem):
        self.orders = (0,) + tuple(
            i + 1 for i, e in enumerate(system.jumps) if e.chosen_by == "control"
        )
        self.input_spaces = tuple(s.input_space for s in system.systems)
        self.common = system.input_space
        self.n_u = system.n_u

    def contains(self, v):
        """Membership of a row ``(a, u_1, ..., u_n)`` or of rows."""
        V = np.asarray(v, dtype=float)
        single = V.ndim <= 1
        V = np.atleast_2d(V)
        if V.shape[1] != 1 + self.n_u:
            raise ValueError(f"an input is a row of 1 + {self.n_u} numbers (jump, u)")
        ok = np.isin(V[:, 0], self.orders)
        if self.n_u:
            inside = np.zeros(len(V), bool)
            for U in self.input_spaces:
                inside |= np.asarray(U.contains(V[:, 1:]), bool).reshape(-1)
            if self.common is not None:
                inside &= np.asarray(self.common.contains(V[:, 1:]), bool).reshape(-1)
            ok &= inside
        return bool(ok[0]) if single else ok

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "hybrid_inputs",
            "orders": list(self.orders),
            "input_spaces": [_d(U) for U in self.input_spaces],
            "common": _d(self.common),
        }


@dataclass(frozen=True, eq=False)
class HybridStep(_SignatureMixin):
    """The discrete-time system that a sampled controller of a :class:`HybridSystem` sees:
    one transition per step of the :class:`StepRule` (ddma's reading, new).

    An input :math:`(a, u)` is *possible* in :math:`(m, x)` when every run of the hybrid
    system over the step, whatever the surroundings and the disturbance do, makes at most
    ``max_jumps`` jumps, stays in the regions (a discrete-time flow may end outside its region
    where it must then jump), and reaches the end of the step; the successors are the ends of
    these runs. A run that reaches the edge of its region with no jump of the surroundings
    open to it cannot go on, so the input is then not possible.

    The time domain is that of the modes for discrete-time modes, and
    :class:`~ddma.core.DiscreteTime` with period :math:`\\tau`, sampled exactly, for
    continuous-time ones: a guarantee holds at the sampling instants unless more is said.
    :class:`HybridTime` for ``"until_event"``.
    """

    hybrid: Any = None
    rule: StepRule = field(default_factory=StepRule)
    state_space: Any = field(default=None, init=False)
    input_space: Any = field(default=None, init=False)
    output_space: Any = None
    initial: Any = None
    time: Any = field(default=None, init=False)
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""

    def __post_init__(self):
        H, rule = self.hybrid, self.rule
        if not isinstance(H, HybridSystem):
            raise TypeError("HybridStep needs a HybridSystem")
        fixed = rule.order != "until_event"
        if fixed and not H.discrete and rule.period is None:
            raise ValueError("continuous-time modes need a period: StepRule(period=tau)")
        if rule.period is not None and (H.discrete or not fixed):
            raise ValueError("a period is for steps of fixed length of continuous-time modes")
        noisy = any(s.disturbance is not None or getattr(s, "n_w", 0) for s in H.systems)
        env = tuple(i for i, e in enumerate(H.jumps) if e.chosen_by == "environment")
        put = object.__setattr__
        put(self, "state_space", H.state_space)
        put(self, "input_space", HybridInputs(H))
        if not fixed:
            put(self, "time", HybridTime())
        elif H.discrete:
            put(self, "time", H.systems[0].time)
        else:
            link = SampledFrom(
                "exact", "flow of the hybrid system over one period", disturbance="varying"
                if noisy else "none")  # fmt: skip
            put(self, "time", DiscreteTime(float(rule.period), sampled_from=link))
        if noisy or env:
            put(self, "disturbance", Uncertainty(support=_Surroundings(H, env)))
        if self.initial is None and H.initial is not H.state_space:
            put(self, "initial", H.initial)
        if not self.name:
            put(self, "name", H.name)
        super().__post_init__()

    @property
    def instants_only(self) -> bool:
        """Whether the surroundings can jump at the step instants only: by assumption
        (``environment="step_instants"``) or because the modes are discrete-time systems."""
        return self.hybrid.discrete or self.rule.environment == "step_instants"

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: nothing. :meth:`step` takes pairs and an event,
        so kernels that pass rows of numbers cannot use it."""
        return ()

    @property
    def once_per_instant(self) -> bool:
        """Whether the surroundings make at most one jump at an instant: by assumption
        (``environment="step_instants"``) or as a fact of a discrete-time system
        (:attr:`HybridSystem.one_jump_per_instant`)."""
        H = self.hybrid
        return self.rule.environment == "step_instants" or (H.discrete and H.one_jump_per_instant)

    def step(self, z, v, w=None, event=None) -> tuple:
        """One run over the step from ``z = (m, x)`` (one point): the state at its end.

        ``v``: the row :math:`(a, u)` of :class:`HybridInputs`. ``event``: what the
        surroundings do, None for nothing, ``(e, t)`` for their jump number ``e`` at time
        ``t`` of the step, or a sequence of such pairs in the order of the jumps (``t`` is
        ignored where they can jump at the step instants only). At the instant of the
        controller's jump, that jump comes first. ``w`` is held constant.

        For simulation: it follows *one* run, and raises ValueError when that run is not
        allowed (a jump outside its guard, more than ``max_jumps`` jumps, a region left at a
        point where it is looked at: before and after each jump and at the end). It does not
        look at the times between."""
        H, rule = self.hybrid, self.rule
        if rule.order == "until_event":
            raise TypeError("a step until an event has no fixed length: use flow and jump")
        z = (H.modes.index(z[0]), np.asarray(z[1], dtype=float))
        v = np.asarray(v, dtype=float).reshape(-1)
        if not self.input_space.contains(v):
            raise ValueError(f"not an input of this step: {v.tolist()}")
        a, u = int(v[0]), v[1:]
        self._need_region(z)
        events = _events(event)
        n = len(events) + bool(a)
        if n > rule.max_jumps:
            word = "two" if n == 2 else str(n)
            raise ValueError(f"{word} jumps in one step, but max_jumps is {rule.max_jumps}")
        if any(H.jumps[e].chosen_by != "environment" for e, _ in events):
            raise ValueError("that jump is the controller's: order it with the input")
        if self.once_per_instant and len(events) > 1:
            raise ValueError("the surroundings jump at most once at an instant")
        order = [(a - 1, 0.0)] if a else []
        first = rule.order == "jump_first"
        if self.instants_only:
            jumps = [e for e, _ in order + events]
            tau = None if H.discrete else float(rule.period)
            if first:
                for e in jumps:
                    z = H.jump(z, e)
            self._need_input(z[0], u)
            z = H.flow(z, u, tau, w)
            if first or not jumps:
                return self._need_region(z)
            j = H.jumps[jumps[0]]  # the end of a discrete-time flow may lie outside the region
            if j.source != z[0] or not j.in_guard(z[1]):
                raise ValueError(f"jump {jumps[0]} cannot be taken in {z!r}")
            if a or not H.discrete:
                self._need_region(z)
            z = H._land(z[1], j)
            for e in jumps[1:]:
                z = H.jump(z, e)
            return z
        tau, now = float(rule.period), 0.0
        if any(t is None for _, t in events):
            raise ValueError("give the time of each jump of the surroundings: (e, t)")
        events = [(e, float(t)) for e, t in events]
        times = [t for _, t in events]
        if any(not 0 <= t <= tau for t in times) or times != sorted(times):
            raise ValueError("the events must lie in the step, in the order of their times")
        if first:
            events = order + events
        elif a:  # at the end of the step, before what the surroundings do at that instant
            k = sum(t < tau for t in times)
            events = events[:k] + [(a - 1, tau)] + events[k:]
        over = False  # the controller's jump at the end is taken: nothing flows any more
        for e, t in events:
            ordered = a > 0 and e == a - 1
            if not over and not (first and ordered):
                self._need_input(z[0], u)
                z = self._need_region(H.flow(z, u, t - now, w))
            z, now = H.jump(z, e), t
            over = over or (ordered and not first)
        if over:
            return z
        self._need_input(z[0], u)
        return self._need_region(H.flow(z, u, tau - now, w))

    def _need_input(self, m, u):
        U = self.hybrid.systems[m].input_space
        if len(u) and not np.all(U.contains(np.atleast_2d(u))):
            raise ValueError(f"{u.tolist()} is not an input of mode {m}")

    def _need_region(self, z):
        if not self.state_space.contains(z):
            raise ValueError(f"the run leaves the region of mode {z[0]} at {z[1]}")
        return z

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = self._signature_dict()
        out.update(
            {"type": "hybrid_step", "hybrid": self.hybrid.to_dict(), "rule": self.rule.to_dict()}
        )
        return out


def _events(event) -> list:
    """The jumps of the surroundings of :meth:`HybridStep.step` as a list of ``(e, t)``; ``t``
    is None where none is given (it is read only where they can jump at any time)."""
    if event is None:
        return []
    event = list(event)
    if event and np.ndim(event[0]) == 0:
        event = [event]
    return [(int(e[0]), e[1] if len(e) > 1 else None) for e in event]


class _Surroundings:
    """What the surroundings may do in a step: pairs ``(event, w)`` with ``event`` as in
    :meth:`HybridStep.step` and ``w`` a disturbance of some mode."""

    def __init__(self, system: HybridSystem, jumps: tuple):
        self.jumps = jumps
        self.disturbances = tuple(s.disturbance for s in system.systems)

    def contains(self, d) -> bool:
        event, w = d
        if any(e not in self.jumps for e, _ in _events(event)):
            return False
        sup = [getattr(W, "support", None) for W in self.disturbances]
        return w is None or any(
            S is not None and bool(np.all(S.contains(np.asarray(w, float)))) for S in sup
        )

    def to_dict(self) -> dict:
        return {
            "type": "surroundings",
            "jumps": list(self.jumps),
            "disturbances": [_d(W) for W in self.disturbances],
        }
