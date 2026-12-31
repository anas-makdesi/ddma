"""Modes and switched systems (core change "modes, products and interconnection").

A switched system has a finite set of modes :math:`\\mathcal M` and one dynamics per mode
(Girard, Pola and Tabuada 2010, Def. 2.1: :math:`\\Sigma = (\\mathbb R^n, P, \\mathcal P,
F)` with modes :math:`P = \\{1, \\dots, m\\}`; ddma writes a mode :math:`m \\in \\mathcal M`,
because :math:`p \\in P` names input cells in ddma's notation, and numbers modes from 0).
Sampled with period :math:`\\tau_s`, switching only at the sampling instants (their
assumption), the mode held over a period is the label of the transition (their Sec. 4,
labels :math:`L_1 = P`, :math:`x \\xrightarrow{p} x'` iff :math:`\\mathbf x(\\tau_s, x, p) =
x'`), so a mode is an input of the transition system.

:class:`SwitchedSystem` records who chooses the mode:

- ``chosen_by="control"``: the mode is part of the control input, :math:`U = \\mathcal M
  \\times U_c` (Girard, Pola and Tabuada 2010, Sec. 4, with a control input :math:`u_c`
  added; with no :math:`u_c`, :math:`U = \\mathcal M` as in the source);
- ``chosen_by="environment"``: the mode is part of the disturbance, :math:`W = \\mathcal M
  \\times W_c`, so a guarantee must hold for every switching. This is a modelling choice of
  ddma that follows the concurrent paradigm :math:`U = C \\times D` described in Tabuada
  2009, Sec. 6.1 (control part :math:`C`, adversarial part :math:`D`; the book itself
  then models disturbances implicitly by nondeterminism). The controller picks its input
  without knowing the mode of that step; if it does observe the mode, this model is
  conservative. Only the support of the controller-side disturbance is kept (no law is
  assumed for the mode).

:meth:`SwitchedSystem.from_inputs` reads a system whose finite input set lists the modes
(one input value per mode, as benchmark entries write switched systems) as a switched
system: mode :math:`m` is the system with its input held at the :math:`m`-th value.

Modes fixed by the state (piecewise-affine systems, Belta, Yordanov and Aydin Gol 2017,
Def. 6.1 and 6.2) are :class:`PiecewiseSystem`: the mode is the index of the region that
holds the state. Modes that are part of the state (a hybrid automaton with guards, resets
and invariants, Tabuada 2009, Def. 7.3; Henzinger 1996) are another record on the same
:class:`Modes` set: :class:`~ddma.core.HybridSystem` (:mod:`ddma.core.system.hybrid`), which can
also read the two records of this module.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..bound.dynamics import PointDynamics, VectorField
from ..capability import has
from ..geometry.products import ProductSet
from ..geometry.sets import Box, IndexSet
from .systems import DirectOutput, _SignatureMixin
from .timedomain import ContinuousTime, DiscreteTime, Uncertainty

__all__ = ["HeldInput", "Modes", "PiecewiseSystem", "SwitchedSystem"]


class Modes(IndexSet):
    """The finite mode set :math:`\\mathcal M`, numbered :math:`0, \\dots, |\\mathcal M| - 1`,
    with optional names (``Modes(3)`` or ``Modes(["heat", "off"])``).

    Elements are the mode numbers, so a mode set is an :class:`~ddma.core.IndexSet` (an
    abstraction can number modes and cells alike); :meth:`index` turns names into numbers.
    """

    def __init__(self, modes):
        if isinstance(modes, str):
            modes = (modes,)
        if isinstance(modes, (int, np.integer)):
            names: tuple = ()
            n = int(modes)
        else:
            names = tuple(str(m) for m in modes)
            n = len(names)
            if len(set(names)) != n:
                raise ValueError("mode names must be distinct")
        if n < 1:
            raise ValueError("a system needs at least one mode")
        super().__init__(n)
        self.names = names

    def index(self, mode) -> Any:
        """The number of a mode given by name or number (or an array of them)."""
        if isinstance(mode, str):
            if not self.names and mode.isdigit() and int(mode) < self.n:
                return int(mode)
            if mode not in self.names:
                raise KeyError(f"no mode named {mode!r}")
            return self.names.index(mode)
        a = np.asarray(mode)
        if a.dtype.kind in "US":
            return np.array([self.index(str(s)) for s in a.ravel()]).reshape(a.shape)
        ok = self.contains(a)
        if not np.all(ok):
            raise ValueError(f"not a mode of this set: {mode!r}")
        return int(a) if a.ndim == 0 else a.astype(np.intp)

    def name(self, i: int) -> str:
        """The name of mode ``i`` (its number as text when the modes have no names)."""
        i = int(i)
        if not 0 <= i < self.n:
            raise IndexError(f"mode {i} out of range")
        return self.names[i] if self.names else str(i)

    def __eq__(self, other) -> bool:
        if isinstance(other, Modes):
            return other.n == self.n and other.names == self.names
        # unnamed modes are the index set {0, ..., n-1}, in both argument orders
        return isinstance(other, IndexSet) and not self.names and other.n == self.n

    def __hash__(self) -> int:
        return hash(("IndexSet", self.n)) if not self.names else hash(("Modes", self.n, self.names))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "modes", "n": self.n, "names": list(self.names)}

    def __repr__(self) -> str:
        return f"Modes({list(self.names)!r})" if self.names else f"Modes({self.n})"


_CHOOSERS = ("control", "environment")


def _mode_column(m):
    """Mode numbers given as a column (one row per point, as an input-point interface
    passes them) or as integral floats read as plain mode numbers."""
    if isinstance(m, str):
        return m
    a = np.asarray(m)
    if a.dtype.kind in "US":
        return a.ravel() if a.ndim == 2 and a.shape[1] == 1 else a
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.dtype.kind == "f":
        if not np.all(a == np.round(a)):
            raise ValueError(f"not a mode number: {m!r}")
        a = a.astype(np.intp)
    return int(a) if a.ndim == 0 else a


class HeldInput:
    """The dynamics of ``system`` with the input held at ``value``: called as
    ``f(x, u, w)`` with ``u`` empty, it returns ``system.step(x, value, w)`` (``what="step"``)
    or ``system.rhs(x, value, w)`` (``what="rhs"``), one row of ``value`` for every row of
    ``x``. Picklable (no closure)."""

    def __init__(self, system, value, what: str = "step"):
        if what not in ("step", "rhs"):
            raise ValueError("what must be 'step' or 'rhs'")
        self.system = system
        self.value = np.asarray(value, dtype=float).reshape(-1)
        self.what = what

    def __call__(self, x, u, w=None):
        X = np.atleast_2d(np.asarray(x, dtype=float))
        U = np.tile(self.value, (X.shape[0], 1))
        n_w = int(getattr(self.system, "n_w", 0) or 0)
        W = np.zeros((X.shape[0], n_w)) if w is None else w
        return np.asarray(getattr(self.system, self.what)(X, U, W), dtype=float)


class _HeldOutput:
    """The output map :math:`x \\mapsto h(x, u)` with the input held at ``value``."""

    __name__ = "held_output"

    def __init__(self, outputs, value):
        self.outputs, self.value = outputs, np.asarray(value, dtype=float).reshape(-1)

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        u = self.value if x.ndim <= 1 else np.tile(self.value, (len(x), 1))
        return self.outputs(x, u)


class _ModeOutput:
    """:math:`(x, m) \\mapsto h(x, u_m)` on rows, for the mode numbers ``m``."""

    def __init__(self, outputs, values):
        self.outputs, self.values = outputs, values

    def __call__(self, x, m):
        m = np.asarray(m).reshape(-1)
        k = m.astype(int)
        if np.any(k != m) or np.any(k < 0) or np.any(k >= len(self.values)):
            raise ValueError(f"unknown mode in {m.tolist()}: {len(self.values)} modes")
        return self.outputs(x, self.values[k])


def _same_dims(systems, attr: str) -> int:
    vals = {int(getattr(s, attr)) for s in systems}
    if len(vals) != 1:
        raise ValueError(f"every mode must have the same {attr}, got {sorted(vals)}")
    return vals.pop()


@dataclass(frozen=True, eq=False)
class SwitchedSystem(_SignatureMixin):
    """:math:`x^+ = f_m(x, u_c, w_c)` (or :math:`\\dot x = f_m(x, u_c, w_c)`) with the mode
    :math:`m \\in \\mathcal M` chosen by the controller or by the environment.

    Parameters
    ----------
    modes : a :class:`Modes` set, or anything :class:`Modes` accepts (a count or names).
    systems : one system per mode, all :class:`~ddma.core.DiscreteTimeSystem` (or other
        records with ``step``) or all :class:`~ddma.core.ContinuousTimeSystem` (with
        ``rhs``), with the same ``n_x``, ``n_u`` and ``n_w``. The state space, the control
        input space :math:`U_c` and the disturbance :math:`W_c` are those of the first mode
        unless given.
    chosen_by : ``"control"`` (default) or ``"environment"`` (see the module docstring).

    The signature: ``state_space`` X; ``input_space`` :math:`\\mathcal M \\times U_c` when
    the controller chooses (just :math:`\\mathcal M` when :math:`n_u = 0`), else
    :math:`U_c`; ``disturbance`` an :class:`~ddma.core.Uncertainty` on :math:`\\mathcal M
    \\times W_c` when the environment chooses (on :math:`\\mathcal M` when :math:`n_w = 0`),
    else that of :math:`W_c`. Products are :class:`~ddma.core.ProductSet` in tuple layout:
    an input is a pair ``(m, u_c)``.

    Not a drop-in point system: its input (or disturbance) is a pair, so kernels that pass
    numeric rows of :math:`u` cannot use it, and :func:`~ddma.core.interconnect` refuses it.

    Capability: :meth:`step` in discrete time, :meth:`rhs` in continuous time
    (:meth:`discretize` gives the discrete-time switched system). :meth:`mode_system` gives
    the system of one mode, which is what a method that abstracts each mode separately
    reads.
    """

    modes: Any = None
    systems: tuple = ()
    chosen_by: str = "control"
    state_space: Any = None
    control_space: Any = None
    mode_disturbance: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    mode_values: Any = None
    input_space: Any = field(default=None, init=False)
    disturbance: Any = field(default=None, init=False)

    def __post_init__(self):
        modes = self.modes if isinstance(self.modes, Modes) else Modes(self.modes)
        object.__setattr__(self, "modes", modes)
        systems = tuple(self.systems)
        if len(systems) != modes.n:
            raise ValueError(f"{modes.n} modes but {len(systems)} systems")
        object.__setattr__(self, "systems", systems)
        if self.chosen_by not in _CHOOSERS:
            raise ValueError(f"chosen_by must be one of {_CHOOSERS}")
        dt = all(has(s, PointDynamics) and isinstance(s.time, DiscreteTime) for s in systems)
        ct = all(has(s, VectorField) and isinstance(s.time, ContinuousTime) for s in systems)
        if not (dt or ct):
            raise TypeError(
                "every mode must be a discrete-time system with step, or every mode a "
                "continuous-time system with rhs"
            )
        object.__setattr__(self, "_discrete", dt)
        n_x = _same_dims(systems, "n_x")
        n_u = _same_dims(systems, "n_u")
        n_w = _same_dims(systems, "n_w")
        object.__setattr__(self, "n_x", n_x)
        object.__setattr__(self, "n_u", n_u)
        object.__setattr__(self, "n_w", n_w)
        first = systems[0]
        if self.state_space is None:
            object.__setattr__(self, "state_space", first.state_space)
        if self.control_space is None:
            object.__setattr__(self, "control_space", first.input_space)
        if self.mode_disturbance is None:
            object.__setattr__(self, "mode_disturbance", first.disturbance)
        if self.time is None:
            object.__setattr__(self, "time", first.time)
        if self.chosen_by == "control":
            U = modes if n_u == 0 else ProductSet((modes, self.control_space), ("mode", "u"))
            W = self.mode_disturbance
        else:
            U = self.control_space
            sup = None if self.mode_disturbance is None else self.mode_disturbance.support
            if n_w == 0:
                W = Uncertainty(support=modes)
            elif sup is None:
                raise ValueError("the environment chooses the mode: give the disturbance set W_c")
            else:
                W = Uncertainty(support=ProductSet((modes, sup), ("mode", "w")))
        object.__setattr__(self, "input_space", U)
        object.__setattr__(self, "disturbance", W)
        super().__post_init__()

    @classmethod
    def from_inputs(cls, system, inputs, *, names=None, chosen_by: str = "control", name=""):
        """The switched system whose mode :math:`m` is ``system`` with its input held at
        ``inputs[m]`` (one row per mode; a :class:`~ddma.core.FiniteSet` gives its points).

        This is how a switched system written with the mode as a finite input reads as a
        :class:`SwitchedSystem` (Girard, Pola and Tabuada 2010, Sec. 4: the modes are the
        labels of the sampled system): each mode is a system without control input
        (:math:`n_u = 0`) on the same state space, with the same disturbance, time domain,
        output map and measurement noise, whose step (or vector field) is ``system``'s at the
        held input (:class:`HeldInput`), so the values are those of ``system``. The input
        values themselves are kept in :attr:`mode_values`.
        """
        from .statespace import ContinuousTimeSystem, DiscreteTimeSystem

        pts = getattr(inputs, "points", inputs)
        values = np.atleast_2d(np.asarray(pts, dtype=float))
        if values.shape[1] != int(system.n_u):
            raise ValueError(f"each input value needs {int(system.n_u)} entries")
        none = Box(np.zeros(0), np.zeros(0))
        common = {
            "state_space": system.state_space,
            "input_space": none,
            "disturbance": system.disturbance,
            "n_w": int(getattr(system, "n_w", 0) or 0),
            "output_space": getattr(system, "output_space", None),
            "initial": getattr(system, "initial", None),
            "time": system.time,
            "measurement_noise": getattr(system, "measurement_noise", None),
        }
        outputs = getattr(system, "output_map", None)
        direct = isinstance(outputs, DirectOutput)
        if direct and chosen_by != "control":
            raise TypeError("the output would depend on a mode that the environment chooses")
        maps = [_HeldOutput(outputs, v) if direct else outputs for v in values]
        if direct:
            outputs = DirectOutput(_ModeOutput(outputs, values))
        if has(system, PointDynamics) and isinstance(system.time, DiscreteTime):
            modes_ = tuple(
                DiscreteTimeSystem(
                    HeldInput(system, v, "step"), name=f"mode {i}", output_map=maps[i], **common
                )
                for i, v in enumerate(values)
            )
        elif has(system, VectorField) and isinstance(system.time, ContinuousTime):
            modes_ = tuple(
                ContinuousTimeSystem(
                    HeldInput(system, v, "rhs"), name=f"mode {i}", output_map=maps[i], **common
                )
                for i, v in enumerate(values)
            )
        else:
            raise TypeError(
                "needs a discrete-time system with step or a continuous-time one with rhs"
            )
        if direct and system.output_space is None:  # not Y = X
            for mode in modes_:
                object.__setattr__(mode, "output_space", None)
        out = cls(
            modes=len(values) if names is None else names,
            systems=modes_,
            chosen_by=chosen_by,
            state_space=system.state_space,
            initial=getattr(system, "initial", None),
            output_space=getattr(system, "output_space", None),
            measurement_noise=getattr(system, "measurement_noise", None),
            output_map=outputs,
            name=name or getattr(system, "name", ""),
            mode_values=values,
        )
        return out

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics or a vector field."""
        return (PointDynamics,) if self._discrete else (VectorField,)

    def mode_system(self, m):
        """The system of mode ``m`` (a number or a name)."""
        return self.systems[self.modes.index(m)]

    def _split(self, x, u, w):
        """Rows of x, mode numbers, control inputs and disturbances; ``single`` when one
        point was given."""
        single = np.ndim(x) <= 1
        X = np.atleast_2d(np.asarray(x, dtype=float))
        k = X.shape[0]
        if self.chosen_by == "control":
            m, uc = (u, None) if self.n_u == 0 else u
            wc = w
        else:
            if w is None:
                raise ValueError("the environment chooses the mode: give w = (mode, w_c)")
            m, wc = (w, None) if self.n_w == 0 else w
            uc = u
        mi = np.atleast_1d(self.modes.index(_mode_column(m)))
        M = np.broadcast_to(mi, (k,))
        return X, M, uc, wc, single

    def _apply(self, what: str, x, u, w):
        X, M, uc, wc, single = self._split(x, u, w)
        out = np.empty((X.shape[0], self.n_x))

        k = X.shape[0]

        def rows(a, idx, n):
            if n == 0 or a is None:
                return None
            A = np.asarray(a, dtype=float)
            if A.ndim <= 1:
                # one value for all rows, or (n = 1) one value per row
                A = A.reshape(k, 1) if (n == 1 and A.size == k and k > 1) else A.reshape(1, n)
            if A.shape[0] == 1:
                return np.repeat(A, len(idx), axis=0)
            return A[idx]

        for j in np.unique(M):
            idx = np.flatnonzero(M == j)
            sysj = self.systems[int(j)]
            out[idx] = getattr(sysj, what)(X[idx], rows(uc, idx, self.n_u), rows(wc, idx, self.n_w))
        return out[0] if single else out

    def step(self, x, u, w=None) -> np.ndarray:
        """:math:`x^+ = f_m(x, u_c, w_c)` for one point or rows. The controller's input is
        ``u = (m, u_c)`` (just ``m`` when :math:`n_u = 0`) and ``w = w_c``; with the
        environment choosing, ``u = u_c`` and ``w = (m, w_c)`` (just ``m`` when
        :math:`n_w = 0`). ``m`` is a mode number or name, one for all rows or one per row."""
        if not self._discrete:
            raise TypeError("a continuous-time switched system has rhs, not step")
        return self._apply("step", x, u, w)

    def rhs(self, x, u, w=None) -> np.ndarray:
        """:math:`f_m(x, u_c, w_c)` (continuous time), with ``u`` and ``w`` as in
        :meth:`step`."""
        if self._discrete:
            raise TypeError("a discrete-time switched system has step, not rhs")
        return self._apply("rhs", x, u, w)

    def discretize(self, tau: float, **kwargs) -> SwitchedSystem:
        """The switched system sampled with period ``tau``: each mode's
        ``discretize(tau, **kwargs)``, the mode held over the period and switching only at
        the sampling instants (Girard, Pola and Tabuada 2010, Sec. 4, period
        :math:`\\tau_s`). The guarantee of the numerical integration is that of each
        mode's ``discretize``."""
        if self._discrete:
            raise TypeError("the system is already in discrete time")
        systems = tuple(s.discretize(tau, **kwargs) for s in self.systems)
        return dataclasses.replace(
            self,
            systems=systems,
            time=systems[0].time,
            control_space=self.control_space,
            mode_disturbance=self.mode_disturbance,
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        out = self._signature_dict()
        out.update(
            {
                "modes": self.modes.to_dict(),
                "chosen_by": self.chosen_by,
                "mode_values": None
                if self.mode_values is None
                else np.asarray(self.mode_values).tolist(),
                "systems": [s.to_dict() if hasattr(s, "to_dict") else None for s in self.systems],
                "n_x": self.n_x,
                "n_u": self.n_u,
                "n_w": self.n_w,
            }
        )
        return out


@dataclass(frozen=True, eq=False)
class PiecewiseSystem(_SignatureMixin):
    """A system whose mode is fixed by the state: :math:`x^+ = f_m(x, u, w)` with :math:`m`
    the region :math:`X_m` that holds :math:`x`. With fixed affine :math:`f_m` (and an
    additive disturbance) it is the piecewise-affine system of Belta, Yordanov and Aydin Gol
    2017, Def. 6.2; their Def. 6.1 (affine, with uncertain parameters per region) is the
    case of affine :math:`f_m` whose disturbance enters per region. Any :math:`f_m` and the
    continuous-time form :math:`\\dot x = f_m(x, u, w)` are ddma's generalisation (the
    book is in discrete time).

    Parameters
    ----------
    modes : a :class:`Modes` set, or anything :class:`Modes` accepts (one mode per region).
    regions : one set per mode (anything with ``contains``, e.g. a
        :class:`~ddma.core.Polytope` or :class:`~ddma.core.Box`); their interiors should be
        disjoint and their union the domain (not checked).
    systems : one system per mode, as in :class:`SwitchedSystem` (all discrete-time with
        ``step`` or all continuous-time with ``rhs``, the same ``n_x``, ``n_u``, ``n_w``).
        Each mode steps with its own disturbance set; the record's ``input_space`` and
        ``disturbance`` (what a method reads as the whole system's) are those of the first
        mode unless given, so give them when the modes' sets differ.
    domain : the set :math:`X` the regions tile; default: the state space of the first
        mode.
    mode_of : optional map from rows of states to mode numbers (``-1``: outside the
        domain) that replaces the default rule (the first region whose ``contains`` holds;
        on a shared boundary the lowest mode number).

    A state in no region (``region_of`` gives ``-1``: outside the domain when the regions
    tile it) stays where it is: the mode "Out" with trivial dynamics of Belta et al. 2017,
    Sec. 6.1 (in continuous time ddma takes the zero vector field, its own choice). The book
    takes the regions open and ignores their boundaries (Sec. 6.3); a record must give every
    state of the domain one mode, so give closed regions (or a ``mode_of`` that covers the
    boundaries), and on a shared boundary ddma takes the lowest mode number (or ``mode_of``'s
    choice).
    """

    modes: Any = None
    regions: tuple = ()
    systems: tuple = ()
    domain: Any = None
    mode_of: Callable | None = None
    state_space: Any = None
    input_space: Any = None
    disturbance: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""

    def __post_init__(self):
        modes = self.modes if isinstance(self.modes, Modes) else Modes(self.modes)
        object.__setattr__(self, "modes", modes)
        systems, regions = tuple(self.systems), tuple(self.regions)
        if len(systems) != modes.n or len(regions) != modes.n:
            raise ValueError(f"{modes.n} modes need {modes.n} regions and {modes.n} systems")
        object.__setattr__(self, "systems", systems)
        object.__setattr__(self, "regions", regions)
        dt = all(has(s, PointDynamics) and isinstance(s.time, DiscreteTime) for s in systems)
        ct = all(has(s, VectorField) and isinstance(s.time, ContinuousTime) for s in systems)
        if not (dt or ct):
            raise TypeError(
                "every mode must be a discrete-time system with step, or every mode a "
                "continuous-time system with rhs"
            )
        object.__setattr__(self, "_discrete", dt)
        for attr in ("n_x", "n_u", "n_w"):
            object.__setattr__(self, attr, _same_dims(systems, attr))
        first = systems[0]
        for attr, default in (
            ("input_space", first.input_space),
            ("disturbance", first.disturbance),
            ("time", first.time),
            ("domain", first.state_space),
        ):
            if getattr(self, attr) is None:
                object.__setattr__(self, attr, default)
        if self.state_space is None:
            object.__setattr__(self, "state_space", self.domain)
        super().__post_init__()

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics or a vector field."""
        return (PointDynamics,) if self._discrete else (VectorField,)

    def mode_system(self, m):
        """The system of mode ``m`` (a number or a name)."""
        return self.systems[self.modes.index(m)]

    def region_of(self, x) -> np.ndarray:
        """The mode of each row of ``x`` (``-1`` outside every region)."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        if self.mode_of is not None:
            return np.asarray(self.mode_of(X), dtype=np.int64).reshape(X.shape[0])
        out = np.full(X.shape[0], -1, np.int64)
        for j, R in enumerate(self.regions):
            free = out < 0
            if not free.any():
                break
            inside = np.asarray(R.contains(X[free]), bool).reshape(-1)
            idx = np.flatnonzero(free)[inside]
            out[idx] = j
        return out

    def _apply(self, what: str, x, u, w):
        single = np.ndim(x) <= 1
        X = np.atleast_2d(np.asarray(x, dtype=float))
        k = X.shape[0]
        M = self.region_of(X)
        out = X.copy() if what == "step" else np.zeros_like(X)

        def rows(a, idx, n):
            if n == 0 or a is None:
                return None
            A = np.asarray(a, dtype=float)
            if A.ndim <= 1:
                # one value for all rows, or (n = 1) one value per row
                A = A.reshape(k, 1) if (n == 1 and A.size == k and k > 1) else A.reshape(1, n)
            if A.shape[0] == 1:
                return np.repeat(A, len(idx), axis=0)
            return A[idx]

        for j in np.unique(M[M >= 0]):
            idx = np.flatnonzero(M == j)
            sysj = self.systems[int(j)]
            out[idx] = getattr(sysj, what)(X[idx], rows(u, idx, self.n_u), rows(w, idx, self.n_w))
        return out[0] if single else out

    def step(self, x, u, w=None) -> np.ndarray:
        """:math:`x^+ = f_m(x, u, w)` with :math:`m` the mode of :math:`x`, for one point or
        rows; states in no region stay where they are (mode Out)."""
        if not self._discrete:
            raise TypeError("a continuous-time piecewise system has rhs, not step")
        return self._apply("step", x, u, w)

    def rhs(self, x, u, w=None) -> np.ndarray:
        """:math:`f_m(x, u, w)` with :math:`m` the mode of :math:`x` (zero for a state in no
        region, ddma's choice)."""
        if self._discrete:
            raise TypeError("a discrete-time piecewise system has step, not rhs")
        return self._apply("rhs", x, u, w)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        out = self._signature_dict()
        out.update(
            {
                "type": "piecewise_system",
                "modes": self.modes.to_dict(),
                "domain": self.domain.to_dict() if hasattr(self.domain, "to_dict") else None,
                "mode_rule": "first region"
                if self.mode_of is None
                else getattr(self.mode_of, "__qualname__", type(self.mode_of).__name__),
                "regions": [r.to_dict() if hasattr(r, "to_dict") else None for r in self.regions],
                "systems": [s.to_dict() if hasattr(s, "to_dict") else None for s in self.systems],
                "n_x": self.n_x,
                "n_u": self.n_u,
                "n_w": self.n_w,
            }
        )
        return out
