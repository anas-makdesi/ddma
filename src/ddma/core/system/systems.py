"""The System signature and the first system records (roadmap M1.1).

:class:`System` is the signature shared by a transition system
:math:`T = (X, X_0, U, \\Delta, Y, H)` (Tabuada 2009, Def. 1.1; thesis Def. 9 with
:math:`X_0 = X`) and a Markov decision process :math:`M = (X, \\pi, \\kappa, U, H, Y)`
(Haesaert et al. 2017, Def. 1, 2): spaces, a start, an output map and a time domain. How the
system moves is a capability (point dynamics, set-valued successors, a kernel), added by
roadmap items M1.2 and M1.5, so a system known only through data and assumptions is a
System with no dynamics at all. The split into signature and capabilities is new (core
interface spec, 6 Dec 2026).

Defaults keep today's systems unchanged: :math:`Y = X` with :math:`H` the identity,
:math:`X_0 = X`, discrete time, no measurement noise.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..bound.dynamics import BoxDynamics, FiniteDynamics, IntervalMap, SetDynamics
from ..geometry.sets import IndexSet
from .timedomain import DiscreteTime

__all__ = [
    "System",
    "UnknownSystem",
    "DataDrivenSystem",
    "GridFiniteSystem",
    "FiniteTransitionSystem",
    "PointOutput",
    "ScaledOutput",
    "with_output",
    "DirectOutput",
    "identity_output",
]


@dataclass(frozen=True, eq=False)
class DirectOutput:
    """The output map of a system whose output depends directly on its input: :math:`y = h(x, u)`,
    such as a PI controller, whose command contains the reading of the same instant.

    ``function(x, u)`` maps rows of states and inputs to rows of outputs. ``depends``
    (n_y, n_u): nonzero where an output can change with an input at the same instant (default:
    everywhere). It is the caller's claim, and :func:`~ddma.core.interconnect` uses it to tell a
    loop from a chain. :math:`H(x)` alone is not defined, so a call without the input raises.
    The output may not depend directly on the disturbance.
    """

    function: Callable
    depends: Any = None

    __name__ = "direct_output"

    def __post_init__(self):
        if self.depends is not None:
            d = np.atleast_2d(np.asarray(self.depends) != 0)
            d.setflags(write=False)
            object.__setattr__(self, "depends", d)

    def __call__(self, x, u=None):
        """:math:`h(x, u)` for one point or rows."""
        if u is None:
            raise TypeError(
                "the output depends on the input (D != 0): H(x) is not defined; give the input "
                "too, output(x, u)"
            )
        x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
        if x.ndim <= 1:
            return np.asarray(self.function(np.atleast_2d(x), np.atleast_2d(u)), float)[0]
        return np.asarray(self.function(x, u), dtype=float)


def identity_output(x):
    """:math:`H(x) = x`."""
    return x


@runtime_checkable
class System(Protocol):
    """Signature shared by transition systems and Markov decision processes.

    ``state_space`` X, ``input_space`` U (control inputs only), ``output_space`` Y,
    ``initial`` (:math:`X_0`, or :math:`\\pi` for a stochastic system), ``time`` (a time
    domain object), ``disturbance`` w and ``measurement_noise`` v (each an
    :class:`~ddma.core.Uncertainty` or None), and the output map :meth:`output` (H).
    """

    state_space: Any
    input_space: Any
    output_space: Any
    initial: Any
    time: Any
    disturbance: Any
    measurement_noise: Any

    def output(self, x):
        """:math:`H(x)`."""
        ...


class _SignatureMixin:
    """Defaults and common methods of the system records."""

    def __post_init__(self):
        if self.output_space is None and not isinstance(self.output_map, DirectOutput):
            object.__setattr__(self, "output_space", self.state_space)
        if self.initial is None:
            object.__setattr__(self, "initial", self.state_space)
        if self.output_map is None:
            object.__setattr__(self, "output_map", identity_output)

    def output(self, x, u=None):
        """:math:`H(x)`, or :math:`h(x, u)` with a :class:`DirectOutput` (``u`` is then required,
        and is ignored otherwise)."""
        if isinstance(self.output_map, DirectOutput):
            return self.output_map(x, u)
        return self.output_map(x)

    def _signature_dict(self) -> dict:
        def d(v):
            return v.to_dict() if hasattr(v, "to_dict") else None

        return {
            "type": "system",
            "class": type(self).__name__,
            "name": self.name,
            "state_space": d(self.state_space),
            "input_space": d(self.input_space),
            "output_space": d(self.output_space),
            "initial": d(self.initial),
            "time": d(self.time),
            "disturbance": d(self.disturbance),
            "measurement_noise": d(self.measurement_noise),
            "output": getattr(self.output_map, "__name__", type(self.output_map).__name__),
        }

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return self._signature_dict()


@dataclass(frozen=True, eq=False)
class UnknownSystem(_SignatureMixin):
    """:math:`T_{sys}`: the real system, known through its signature, its assumptions and
    data. It offers no dynamics capability.

    ``output_space`` and ``initial`` default to the state space and ``output_map`` to the
    identity.
    """

    state_space: Any
    input_space: Any
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: nothing (no dynamics are known)."""
        return ()


@dataclass(frozen=True, eq=False)
class DataDrivenSystem(_SignatureMixin):
    """:math:`T_{data}`: a learned set-valued model plus the known part :math:`g`,
    :math:`\\Delta_{data}(x, u) = S(x, u) + g(x, u)` (thesis Eq. 4.8, 4.9).

    The signature with the ``model`` and ``g_bounds`` it is built from (M1.1), and the
    dynamics capabilities of the model contract (M1.2, :mod:`ddma.core.bound.dynamics`):
    :meth:`successor_box` and :meth:`successors`, available when ``model`` has
    ``successor_box`` or ``box_bounds`` (``features``: the (x, u) coordinates the map takes,
    default all). A grid map such as :class:`ddma.PartitionedSimulatingMap` has neither
    (it is evaluated per cell by :class:`ddma.SymbolicAbstraction`), and these raise
    TypeError; so ``isinstance(t, BoxDynamics)`` (a structural check) is true for every
    record but says nothing about its model: ask :func:`ddma.core.has`, which reads
    :meth:`capabilities`. A model with ``successor_box`` already includes g: setting
    ``g_bounds`` or ``features`` with one raises ValueError.
    """

    state_space: Any
    input_space: Any
    model: Any = None
    g_bounds: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    features: Any = None

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: the box and set forms of the model contract
        when ``model`` has ``successor_box`` or ``box_bounds``, else nothing."""
        from ..capability import has

        m = self.model
        if m is not None and (has(m, BoxDynamics) or has(m, IntervalMap)):
            return (BoxDynamics, SetDynamics)
        return ()

    def _box_dynamics(self):
        from ..bound.dynamics import as_box_dynamics

        return as_box_dynamics(self.model, self.g_bounds, self.features)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Box form of :math:`\\Delta_{data} = S + g` over rows of box pairs."""
        return self._box_dynamics().successor_box(x_lo, x_hi, u_lo, u_hi)

    def successors(self, x_set, u_set):
        """A :class:`Box` containing :math:`\\Delta_{data}(x, u)` for all x in ``x_set``,
        u in ``u_set`` (through the box hulls)."""
        from ..bound.dynamics import box_successors

        return box_successors(self._box_dynamics(), x_set, u_set)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the model by its class name."""
        out = self._signature_dict()
        out["model"] = None if self.model is None else type(self.model).__name__
        return out


@dataclass(frozen=True, eq=False)
class GridFiniteSystem(_SignatureMixin):
    """A finite transition system on the cell indices of a grid: :math:`T_{symb}` of a
    :class:`ddma.SymbolicAbstraction` (thesis Eq. 4.12, 4.13).

    States are the flat state-cell indices :math:`Q`, inputs the flat input-cell indices
    :math:`P`, outputs :math:`Y = Q` with :math:`H` the identity (thesis Thm. 3). Dynamics
    capability :class:`~ddma.core.FiniteDynamics`: :meth:`enabled` and :meth:`successors`,
    read from the abstraction (eager or lazy). The successor cells of a pair form an index
    box of the state grid (thesis Eq. 4.13), or a union of index boxes (Coogan and Arcak
    2015, eq. (34)) unless the abstraction's ``successor_sets`` is ``"hull"``, so this class
    is the grid instance of finite dynamics; other finite systems (interval MDPs, systems
    from other tools) offer :class:`~ddma.core.FiniteDynamics` with their own class. Called
    ``FiniteSystem`` before the M1 review (D6); that name is a deprecated alias.
    """

    abstraction: Any = None
    state_space: Any = None
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = "T_symb"

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: finite dynamics."""
        return (FiniteDynamics,)

    def __post_init__(self):
        a = self.abstraction
        if self.state_space is None:
            object.__setattr__(self, "state_space", IndexSet(a.X.n_cells))
        if self.input_space is None:
            object.__setattr__(self, "input_space", IndexSet(a.U.n_cells))
        super().__post_init__()

    def finite_transitions(self, successor_sets: str | None = None):
        """The shared finite contract of the abstraction (:func:`ddma.core.as_finite`; by
        default the abstraction's own reading, as the synthesis functions read it: a union
        of successor boxes exactly unless its ``successor_sets`` is ``"hull"``). Built once
        per reading and kept."""
        from ..finite_model.finite import as_finite

        if successor_sets is None:
            successor_sets = getattr(self.abstraction, "successor_sets", None) or "union"
        cache = self.__dict__.setdefault("_finite", {})
        if successor_sets not in cache:
            cache[successor_sets] = as_finite(self.abstraction, successor_sets=successor_sets)
        return cache[successor_sets]

    def enabled(self, q) -> np.ndarray:
        """:math:`enab(q)`: the enabled input cells at state cell ``q``."""
        return np.asarray(self.finite_transitions().enabled(q), np.intp)

    def successors(self, q, p) -> np.ndarray:
        """:math:`\\Delta(q, p)`: flat indices of the successor cells (empty if ``p`` is not
        enabled)."""
        return np.asarray(self.finite_transitions().successors(q, p), np.intp)


@dataclass(frozen=True, eq=False)
class PointOutput:
    """The output map :math:`H(q) = y_q` of a finite system whose states stand for points
    (lattice points, cell centres): ``points`` (N, n_y), row ``q`` is the output of state
    ``q``. Used where a relation compares outputs by a distance (an approximate
    (alternating) simulation, Tabuada 2009, Def. 9.2, 9.6), so the outputs must be points of
    the concrete output set."""

    points: Any
    __name__ = "point_output"

    def __post_init__(self):
        object.__setattr__(self, "points", np.atleast_2d(np.asarray(self.points, float)))

    def __call__(self, q):
        """The output point(s) of state(s) ``q``."""
        return self.points[np.asarray(q, dtype=np.intp)]


@dataclass(frozen=True, eq=False)
class ScaledOutput:
    """The output map :math:`H(x) = S^{-1} x` with :math:`S = \\operatorname{diag}(s)`:
    the state in scaled coordinates (a weighted infinity norm
    :math:`\\max_i |x_i - x'_i| / s_i` is the infinity norm of these outputs
    [elementary])."""

    scale: Any
    __name__ = "scaled_state"

    def __post_init__(self):
        object.__setattr__(self, "scale", np.asarray(self.scale, float).reshape(-1))

    def __call__(self, x):
        """:math:`S^{-1} x` (rows)."""
        return np.asarray(x, float) / self.scale


@dataclass(frozen=True, eq=False)
class FiniteTransitionSystem(_SignatureMixin):
    """A finite transition system on numbered states and inputs given by any object of the
    shared finite contract (:func:`ddma.core.as_finite`): ``model`` is that object (a
    :class:`~ddma.core.FiniteTransitions`, or a model with ``finite_transitions()``, such
    as a lattice model). States :math:`Q = \\{0, \\dots, |Q| - 1\\}` and inputs
    :math:`P = \\{0, \\dots, |P| - 1\\}` (:class:`~ddma.core.IndexSet`, read from the
    contract when not given); the output map and output set are given by the caller, for
    example :class:`PointOutput` with the concrete output set when the relation compares
    outputs by a distance. Tabuada 2009, Def. 1.1 with finite state and input sets;
    the record is the general counterpart of :class:`GridFiniteSystem`, which keeps the
    grid's cell indices as outputs. Dynamics capability
    :class:`~ddma.core.FiniteDynamics`."""

    model: Any = None
    state_space: Any = None
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    disturbance: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = "T_symb"

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: finite dynamics."""
        return (FiniteDynamics,)

    def __post_init__(self):
        if self.state_space is None or self.input_space is None:
            ft = self.finite_transitions()
            if self.state_space is None:
                object.__setattr__(self, "state_space", IndexSet(ft.n_states))
            if self.input_space is None:
                object.__setattr__(self, "input_space", IndexSet(ft.n_inputs))
        super().__post_init__()

    def finite_transitions(self, successor_sets: str | None = None):
        """The shared finite contract of ``model`` (:func:`ddma.core.as_finite`; by default
        the model's own reading), built once per reading and kept."""
        from ..finite_model.finite import as_finite

        if successor_sets is None:
            successor_sets = getattr(self.model, "successor_sets", None) or "union"
        cache = self.__dict__.setdefault("_finite", {})
        if successor_sets not in cache:
            cache[successor_sets] = as_finite(self.model, successor_sets=successor_sets)
        return cache[successor_sets]

    def enabled(self, q) -> np.ndarray:
        """:math:`enab(q)`: the enabled inputs at state ``q``."""
        return np.asarray(self.finite_transitions().enabled(q), np.intp)

    def successors(self, q, p) -> np.ndarray:
        """:math:`\\Delta(q, p)` (empty if ``p`` is not enabled)."""
        return np.asarray(self.finite_transitions().successors(q, p), np.intp)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the model by its class name."""
        out = self._signature_dict()
        out["model"] = None if self.model is None else type(self.model).__name__
        return out


def __getattr__(name):
    if name == "FiniteSystem":
        _warn_finite_system(3)
        return GridFiniteSystem
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _warn_finite_system(stacklevel):
    warnings.warn(
        "ddma.core.FiniteSystem is deprecated, use GridFiniteSystem (the grid instance "
        "of finite dynamics) or the FiniteDynamics capability (M1 review D6)",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def with_output(system, output_space, output) -> Any:
    """The same system with another output set and map :math:`(Y, H)`.

    A relation is stated for a choice of outputs: thesis Thm. 3 takes :math:`Y = Q` and
    :math:`H(x) = q(x)` on the concrete side. Works for the dataclass records of this
    module; other systems need their own way to change outputs.
    """
    if not dataclasses.is_dataclass(system):
        raise TypeError("with_output needs a system record of ddma.core")
    return dataclasses.replace(system, output_space=output_space, output_map=output)
