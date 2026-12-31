"""Interconnection of systems (core change "modes, products and interconnection").

Sources. Tabuada 2009, Def. 1.6 composes two systems :math:`S_a, S_b` through an
interconnection relation :math:`I \\subseteq X_a \\times X_b \\times U_a \\times U_b`: the
state set is :math:`\\pi_X(I) \\subseteq X_a \\times X_b`, the input set :math:`U_a \\times
U_b`, the output map :math:`(H_a, H_b)`, and a transition of the composition is a pair of
transitions whose states and inputs lie in :math:`I`. The trivial relation gives the product
:math:`S_a \\times S_b`, whose behaviours are all pairs of behaviours (Eq. (1.20)), and the
relation may use states for synchronisation (p. 20). Reissig, Weber and Rungger 2017,
Def. III.2 and III.3 compose systems by wiring outputs to inputs (serial composition and
closed loop); a closed loop needs one system to be Moore (its output does not depend on its
input), which "ensures that the closed loop does not contain a delay free cycle", and a
non-blocking condition (Z). Zamani and Arcak 2018, Def. 4.1 interconnect subsystems by a
static coupling of the internal outputs to the internal inputs, :math:`[w_1; \\dots; w_N] =
M [h_{21}(x_1); \\dots; h_{2N}(x_N)]`.

ddma's :class:`Network` is the wiring form. Components are systems with point dynamics
(:math:`x_i^+ = f_i(x_i, u_i, w_i)`) or vector fields, with the output :math:`y_i = H_i(x_i)`
or, for a controller that reacts at once, :math:`y_i = h_i(x_i, u_i)` (see below).
Two static maps (couplings) give each component's inputs from the component outputs
:math:`y = (H_1(x_1), \\dots, H_N(x_N))` and the external signals:

.. math::

   u = (u_1, \\dots, u_N) = \\alpha(y, u_e), \\qquad w = (w_1, \\dots, w_N) = \\beta(y, w_e),

with :math:`u_e \\in U_e` the external control input and :math:`w_e \\in W_e` the external
disturbance (in code ``v`` and ``d``). The composed system has state :math:`x = (x_1,
\\dots, x_N)` in the product of the component state sets, and :math:`x_i^+ = f_i(x_i,
\\alpha_i(y, u_e), \\beta_i(y, w_e))`. Relation to Tabuada's composition [elementary]:
counting each component's disturbance among its inputs (the concurrent paradigm
:math:`U = C \\times D` that Tabuada 2009, Sec. 6.1 describes), the network has the same
state transitions as the composition (pairwise, repeated) with :math:`I = \\{(x, u, w) :
\\exists u_e, w_e,\\ u = \\alpha(y, u_e),\\ w = \\beta(y, w_e)\\}`, but its transitions
are labelled by :math:`(u_e, w_e)` instead of :math:`(u, w)`; the two are the same system
when :math:`\\alpha(y, \\cdot)` and :math:`\\beta(y, \\cdot)` are one-to-one. With the
default couplings (:math:`u = u_e`, :math:`w = w_e`) and the default output (the stacked
component outputs) it is Tabuada's product :math:`S_1 \\times \\dots \\times S_N`, with
disturbances as labels. ``reads="state"`` lets couplings read states. ddma does not check
that a coupling value lies in the component's input set (Tabuada's transitions require it).

What the composed record does **not** claim: that relations between the components and
their abstractions carry over to the network. That needs a result per relation kind (for
coupled components: dissipativity-type conditions, Zamani and Arcak 2018, Thm. 4.2;
assume-guarantee contracts, Saoud, Girard and Fribourg 2021). ``contracts`` holds one
step-by-step invariance contract per component (:class:`~ddma.core.Contract`, discrete
time); :meth:`Network.check_contracts` checks them and their compatibility with the wiring
(:mod:`ddma.core.network.contracts`, R-0079).

Uncertainty: the external disturbance keeps the components' laws when every component with
a disturbance has one (sampled independently, a modelling choice of ddma), else only the
support. Components with measurement noise are refused: model the noise with a coupling.

**Random components** (:class:`~ddma.core.StochasticSystem`; core part 14c). When at least one
component has random noise, the composed system is a :class:`~ddma.core.StochasticSystem`; its noise
is the components' noise side by side: independent by default, or drawn from a joint law given as
``noise`` (parts that feel the same weather). ``Network.noise_groups`` says which components may
share noise; :func:`~ddma.core.check_contracts` reads it (R-0241).

**Outputs that depend directly on inputs** (R-0376). The output of a PI controller contains the
reading of the same instant (:class:`~ddma.core.DirectOutput`, or a
:class:`~ddma.core.LinearSystem` with :math:`D \\neq 0`). Then :math:`y` appears on both sides of
:math:`y_i = h_i(x_i, \\alpha_i(y, u_e))`. When no output needs itself through such links, the
outputs are computed one after the other and are unique (Broman et al. 2013, Lemma 1). A loop at
the same instant is refused, with the names of the parts.

**Parts in continuous time with parts that act at fixed times** (R-0376). The discrete-time parts
must all have the same period :math:`\\tau`. They read the outputs at :math:`t = k\\tau`, and their
own outputs are held until :math:`(k + 1)\\tau`; the continuous-time parts keep acting on each other
in between. The composed system is in discrete time, one step per period, with
:math:`u_e` and :math:`w_e` held over it: it is the real network at the instants
:math:`k\\tau`, up to the numerical integration, which is exact (a matrix exponential) for linear
parts with linear couplings. ``Network.sampled`` lists the parts that act at fixed times.

**One system taken apart.** A network can be given part by part (:func:`interconnect`) or as one
large system that is split (:func:`split_system`): every part keeps some of the states and inputs
and receives the states of the others that it depends on [elementary: the equations are only
sorted]. Both ways give the same record, and methods for networks read only this record.
``Network.state_index`` and ``Network.input_index`` say where the states of a part, and the inputs
that it decides, stand in the state and in the input of the whole system.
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
from ..geometry.sets import Box, FiniteSet
from ..system.noise import GaussianNoise, IndependentNoise, Normal1D, Uniform1D
from ..system.statespace import (
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    LinearSystem,
    rk4_step,
)
from ..system.stochastic import StochasticDynamics, StochasticSystem
from ..system.systems import DirectOutput
from ..system.timedomain import ContinuousTime, DiscreteTime, EventTime, SampledFrom, Uncertainty
from .instants import (
    direct_links,
    evaluation_order,
    flow_between,
    is_direct,
    is_linear,
    linear_network,
)

__all__ = ["Coupling", "LinearCoupling", "Network", "finest_parts", "interconnect", "split_system"]


def _mat(M, rows: int, cols: int, name: str) -> np.ndarray:
    if M is None:
        return np.zeros((rows, cols))
    a = np.asarray(M, dtype=float)
    if a.ndim == 1 and rows * cols == a.size:
        a = a.reshape(rows, cols)
    if a.shape != (rows, cols):
        raise ValueError(f"{name} must have shape {(rows, cols)}, got {a.shape}")
    a = a.copy()
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class LinearCoupling:
    """A linear static coupling :math:`(y, v) \\mapsto F_y\\, y + F_v\\, v` (on rows).

    ``F_y`` maps the stacked component outputs (or states, with ``reads="state"`` on the
    network) and ``F_v`` the external signal; either may be None (zero). Zamani and Arcak
    2018, Def. 4.1 is ``LinearCoupling(F_y=M)`` as the disturbance coupling, with each
    component's output map :math:`H_i = h_{2i}` (their internal output) and their internal
    input carried on ddma's :math:`w` channel.
    """

    F_y: Any = None
    F_v: Any = None

    def bind(self, n_out: int, n_y: int, n_v: int) -> LinearCoupling:
        """The coupling with both matrices checked against the network's sizes."""
        return LinearCoupling(_mat(self.F_y, n_out, n_y, "F_y"), _mat(self.F_v, n_out, n_v, "F_v"))

    def __call__(self, y, v) -> np.ndarray:
        return y @ self.F_y.T + v @ self.F_v.T

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "linear_coupling",
            "F_y": np.asarray(self.F_y).tolist(),
            "F_v": np.asarray(self.F_v).tolist(),
        }


@dataclass(frozen=True, eq=False)
class Coupling:
    """Any static coupling ``function(y, v)`` on rows, with a claim on what it reads.

    ``reads`` (inputs, signals): nonzero where an input can change with a signal of the parts. For a
    plain function ddma has to assume that every input depends on every signal, which makes a loop
    out of every part whose output depends directly on its input.
    """

    function: Callable
    reads: Any

    def bind(self, n_out: int, n_y: int, n_v: int) -> Coupling:
        """The coupling with ``reads`` checked against the network's sizes."""
        return Coupling(self.function, _mat(self.reads, n_out, n_y, "reads") != 0)

    def __call__(self, y, v) -> np.ndarray:
        return self.function(y, v)

    def to_dict(self) -> dict:
        """Plain-data form."""
        name = getattr(self.function, "__name__", type(self.function).__name__)
        return {"type": "coupling", "function": name, "reads": np.asarray(self.reads).tolist()}


def _reads(coupling, n_out: int, n_y: int) -> np.ndarray:
    """(n_out, n_y): where a value of the coupling can change with a signal of the parts."""
    if isinstance(coupling, LinearCoupling):
        return np.asarray(coupling.F_y) != 0
    if isinstance(coupling, Coupling):
        return np.asarray(coupling.reads)
    return np.ones((n_out, n_y), bool)


def _identity_coupling(n: int, n_y: int) -> LinearCoupling:
    return LinearCoupling(None, np.eye(n)).bind(n, n_y, n)


def _dim(space) -> int | None:
    d = getattr(space, "dim", None)
    return None if d is None else int(d)


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


@dataclass(frozen=True, eq=False)
class Network:
    """Components wired by static couplings, and the composed system (see the module
    docstring for the equations and sources).

    Build one with :func:`interconnect` or :func:`split_system`. Attributes: ``components`` and
    ``names``;
    ``input_coupling`` :math:`\\alpha` and ``disturbance_coupling`` :math:`\\beta`;
    ``reads`` (``"output"`` or ``"state"``); ``contracts`` (one
    :class:`~ddma.core.Contract` or None per component, in component order; see
    :meth:`check_contracts`);
    ``system``, the composed :class:`~ddma.core.DiscreteTimeSystem` or
    :class:`~ddma.core.ContinuousTimeSystem` on the product of the component state sets,
    which every method that takes a system can read; ``noise_groups``, for random components, the
    component numbers in groups: the noise of different groups is independent, inside a group it may
    be shared (every component is in one group; None without random components);
    ``noise_checked``: whether ddma checked that each component's own noise has the same law in the
    joint one; ``state_index``: per component the positions of its states in the state of
    ``system`` (one block after the other for :func:`interconnect`); ``input_index``: per component
    the positions of the external inputs that it decides, None when nobody said so (several
    components may *receive* the same external input, but only one can decide it);
    ``order``: the outputs of parts that react at once, in the order in which they are
    computed (empty when there are none); ``outside``: the outputs among them that can depend on the
    external input of the same instant; ``sampled``: the numbers of the components that act at
    fixed times in a network that also has continuous-time components, else empty.
    """

    components: tuple
    names: tuple
    input_coupling: Any
    disturbance_coupling: Any
    reads: str
    system: Any
    contracts: Any = None
    sizes: dict = field(default_factory=dict)
    noise_groups: tuple | None = None
    noise_checked: bool = True
    state_index: tuple | None = None
    input_index: tuple | None = None
    order: tuple = ()
    outside: Any = ()
    sampled: tuple = ()

    def __post_init__(self):
        ends = np.cumsum([0, *(int(c.n_x) for c in self.components)])
        idx = self.state_index
        if idx is None:
            idx = [range(a, b) for a, b in zip(ends[:-1], ends[1:])]
        idx = _index_lists(idx, [int(c.n_x) for c in self.components], int(ends[-1]), "state_index")
        object.__setattr__(self, "state_index", idx)
        if self.input_index is not None:
            m = int(self.sizes["n_v"])
            idx = _index_lists(self.input_index, [None] * len(self.components), m, "input_index")
            object.__setattr__(self, "input_index", idx)

    def split(self, x) -> tuple:
        """The states of the components in a network state (or rows)."""
        a = np.asarray(x, dtype=float)
        n = sum(len(s) for s in self.state_index)
        if a.shape[-1] != n:
            raise ValueError(f"a network state has {n} coordinates, got shape {a.shape}")
        return tuple(a[..., s] for s in self.state_index)

    def join(self, parts) -> np.ndarray:
        """The network state (or rows) with the given states of the components (inverse of
        :meth:`split`)."""
        z = np.concatenate([np.asarray(p, dtype=float) for p in parts], axis=-1)
        out = np.empty_like(z)
        out[..., np.concatenate(self.state_index)] = z
        return out

    def part(self, x, i) -> np.ndarray:
        """The state of component ``i`` (number or name) in a network state (or rows)."""
        return self.split(x)[self._pos(i)]

    @property
    def neighbours(self) -> tuple:
        """Per component the numbers of the components it reads, in order (with its own number when
        a coupling leads its output back to it). Read from a :class:`LinearCoupling` or from
        :class:`Coupling`; behind any other coupling every component may read every other. What
        reaches a component through the direct output of another one is not listed."""
        N, s = len(self.components), self.sizes
        width = [int(c.n_x) for c in self.components] if self.reads == "state" else s["n_ys"]
        owner = np.repeat(np.arange(N), width)
        found = [set() for _ in range(N)]
        for coupling, sizes in (
            (self.input_coupling, s["n_u"]),
            (self.disturbance_coupling, s["n_w"]),
        ):
            ends = np.cumsum([0, *sizes])
            for i in range(N):
                if ends[i] == ends[i + 1]:
                    continue
                rows = _reads(coupling, ends[-1], len(owner))[ends[i] : ends[i + 1]]
                found[i].update(owner[np.any(rows, axis=0)].tolist())
        return tuple(tuple(sorted(f)) for f in found)

    @property
    def own_inputs(self) -> bool:
        """Whether every component receives exactly the external inputs that it decides
        (``input_index``), unchanged and in that order. Then a controller of one component alone can
        choose them."""
        c = self.input_coupling
        if self.input_index is None or not isinstance(c, LinearCoupling) or np.any(c.F_y):
            return False
        at, n = np.concatenate(self.input_index), int(self.sizes["n_v"])
        return tuple(map(len, self.input_index)) == tuple(self.sizes["n_u"]) and np.array_equal(
            c.F_v, np.eye(n)[at]
        )

    def _pos(self, i) -> int:
        if isinstance(i, str):
            return self.names.index(i)
        return int(i)

    def component_inputs(self, x, v, d=None) -> tuple:
        """The inputs ``(u_i, w_i)`` each component receives at network state ``x`` under
        external input ``v`` and disturbance ``d`` (rows; one pair per component)."""
        return _inputs(self, np.atleast_2d(np.asarray(x, dtype=float)), v, d)

    def linear_system(self) -> LinearSystem:
        """The composed system as one :class:`~ddma.core.LinearSystem`, when all components are
        linear and both couplings are :class:`LinearCoupling` (else TypeError). The matrices follow
        from those of the components (R-0376), with a matrix exponential when some components act at
        fixed times. It moves as ``system`` does, up to rounding, and more methods can read it."""
        return linear_network(self)

    def require_plain(self, what: str) -> None:
        """Raise NotImplementedError when a component's output depends directly on its input or
        some components act at fixed times in a continuous-time network; ``what`` needs neither."""
        direct = [nm for c, nm in zip(self.components, self.names) if is_direct(c)]
        whole = "Use the system of the whole network"
        if self.sampled:
            why = f"part {self.names[self.sampled[0]]!r} acts at fixed times, others all the time"
        elif direct:
            why = f"the output of part {direct[0]!r} depends directly on its input"
            whole = (
                "Join each controller with what it controls into a network of its own that shows "
                "only outputs without such a link (outputs=), and use its system as one part, or "
                "use the system of the whole network"
            )
        else:
            return
        raise NotImplementedError(
            f"{what} looks at one part at a time and does not cover this network: {why}. {whole}"
        )

    def check_contracts(self, contracts=None, **kwargs):
        """Check the components' contracts and their compatibility with the couplings
        (:func:`ddma.core.check_contracts`; keyword arguments are passed on)."""
        from .contracts import check_contracts

        return check_contracts(self, contracts, **kwargs)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""

        def d(c):
            return c.to_dict() if hasattr(c, "to_dict") else type(c).__name__

        random = (
            {}
            if self.noise_groups is None
            else {"noise_groups": [list(g) for g in self.noise_groups]}
        )
        return {
            "type": "network",
            "names": list(self.names),
            "components": [d(c) for c in self.components],
            "input_coupling": d(self.input_coupling),
            "disturbance_coupling": d(self.disturbance_coupling),
            "reads": self.reads,
            "contracts": None
            if self.contracts is None
            else [None if c is None else c.to_dict() for c in self.contracts],
            "system": self.system.to_dict(),
            "state_index": [i.tolist() for i in self.state_index],
            "input_index": None
            if self.input_index is None
            else [i.tolist() for i in self.input_index],
            **({"order": [i.tolist() for i in self.order]} if self.order else {}),
            **({"sampled": list(self.sampled)} if self.sampled else {}),
            **random,
        }


def _index_lists(given, sizes, total: int, name: str) -> tuple:
    """One integer array per component, together every number below ``total`` once."""
    idx = tuple(np.array(list(i), dtype=np.intp).reshape(-1) for i in given)
    if len(idx) != len(sizes) or any(k is not None and len(i) != k for i, k in zip(idx, sizes)):
        raise ValueError(f"{name} needs one list per component, as long as its part")
    if not np.array_equal(np.sort(np.concatenate(idx)), np.arange(total)):
        raise ValueError(f"{name} must hold every number from 0 to {total - 1} exactly once")
    for i in idx:
        i.setflags(write=False)
    return idx


def _rows(a, k: int, n: int) -> np.ndarray:
    if a is None:
        return np.zeros((k, n))
    A = np.asarray(a, dtype=float)
    A = A.reshape(1, n) if A.ndim <= 1 else A
    return np.repeat(A, k, axis=0) if A.shape[0] == 1 and k > 1 else A


def _columns(values, k: int, n: int) -> np.ndarray:
    A = np.asarray(values, dtype=float).reshape(k, -1)
    if A.shape[1] != n:
        raise ValueError("a coupling returned the wrong number of columns")
    return A


def _slices(sizes) -> list:
    ends = np.cumsum([0, *sizes])
    return [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]


def _signals(net: Network, X: np.ndarray, v=None, held=None, check=True) -> np.ndarray:
    """What the couplings read at the network states ``X`` (rows) under the external input ``v``.
    ``held``: signals of an earlier instant, kept by the parts that act at fixed times."""
    parts, k = net.split(X), X.shape[0]
    if net.reads == "state":
        return np.hstack(parts)
    comps, at = net.components, _slices(net.sizes["n_ys"])
    fixed = () if held is None else net.sampled
    Y = np.zeros((k, sum(net.sizes["n_ys"])))
    for i, (c, p, r) in enumerate(zip(comps, parts, at)):
        if i in fixed:
            Y[:, r] = held[:, r]
        elif not is_direct(c):
            Y[:, r] = np.asarray(c.output(p), dtype=float).reshape(k, -1)
    if not net.order:
        return Y
    V, n_u = _rows(v, k, net.sizes["n_v"]), sum(net.sizes["n_u"])
    takes, linear = _slices(net.sizes["n_u"]), isinstance(net.input_coupling, LinearCoupling)
    reads = _reads(net.input_coupling, n_u, Y.shape[1])
    waits = np.zeros(Y.shape[1], bool)
    waits[np.concatenate(net.order)] = True

    def outputs(i, U):
        return np.asarray(comps[i].output(parts[i], U[:, takes[i]]), dtype=float).reshape(k, -1)

    # what is not known yet stands as 0; what is computed now does not depend on it
    for now in net.order:
        with np.errstate(all="ignore"):
            U = np.array(_columns(net.input_coupling(Y, V), k, n_u))
            U[:, np.any(reads[:, waits], axis=1)] = 0.0
            for i, r in enumerate(at):
                mine = now[(now >= r.start) & (now < r.stop)]
                if len(mine) and i not in fixed:
                    Y[:, mine] = outputs(i, U)[:, mine - r.start]
        waits[now] = False
    if check and not (linear and all(is_linear(c) for c in comps if is_direct(c))):
        _check_claims(net, X, Y, V, held, outputs, fixed)
    return Y


def _check_claims(net, X, Y, V, held, outputs, fixed) -> None:
    """The order rests on claims of the user (``depends``, ``reads``): a wrong one must not pass
    unseen. The outputs are put into the equations again, and those that should not depend on the
    external input are computed for another value of it from its set."""

    def differ(a, b):
        return not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)

    U = _columns(net.input_coupling(Y, V), len(Y), sum(net.sizes["n_u"]))
    at = _slices(net.sizes["n_ys"])
    free = np.setdiff1d(np.arange(Y.shape[1]), net.outside)
    alone = Y
    if V.size and len(free):
        try:
            other = _some_point(net.system.input_space, V.shape[1])
        except TypeError:  # a set without a point that ddma can name
            other = V
        if np.any(V != other):
            alone = _signals(net, X, np.tile(other, (len(V), 1)), held, check=False)
    # an infinite value elsewhere in the network turns others into nan: that shows no link
    alone = np.where(np.isnan(alone), Y, alone)
    for i, r in enumerate(at):
        if not is_direct(net.components[i]) or i in fixed:
            continue
        own = free[(free >= r.start) & (free < r.stop)]
        if differ(outputs(i, U), Y[:, r]) or differ(alone[:, own], Y[:, own]):
            raise ValueError(
                f"the output of part {net.names[i]!r} does not fit its input: depends= of a "
                "DirectOutput or reads= of a Coupling leaves out a link that exists"
            )


def _inputs(net: Network, X, v, d, Y=None):
    k, s = X.shape[0], net.sizes
    V = _rows(v, k, s["n_v"])
    Y = _signals(net, X, V) if Y is None else Y
    U = _columns(net.input_coupling(Y, V), k, sum(s["n_u"]))
    W = _columns(net.disturbance_coupling(Y, _rows(d, k, s["n_d"])), k, sum(s["n_w"]))
    return tuple((U[:, a], W[:, b]) for a, b in zip(_slices(s["n_u"]), _slices(s["n_w"])))


class _ProductLaw:
    """Independent laws of the components' disturbances, sampled side by side."""

    def __init__(self, laws, dims):
        self.laws, self.dims = laws, dims

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` stacked draws, one law after the other."""
        n = int(n)
        return np.hstack(
            [
                np.asarray(law.sample(rng, n), dtype=float).reshape(n, k)
                for law, k in zip(self.laws, self.dims)
            ]
        )


class _StackedNoise(_ProductLaw):
    """Independent noise of several components, side by side."""

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return int(sum(self.dims))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "stacked_noise", "laws": [law.to_dict() for law in self.laws]}


def _same_law(joint, a: slice, law) -> bool | None:
    """Whether the coordinates ``a`` of the joint noise have the law ``law``; None when ddma cannot
    read one of the two laws. A correlated Gaussian with a cut-off counts as another law than any
    that ddma can read, since the cut-off of one coordinate changes the others."""
    known = (GaussianNoise, IndependentNoise)
    if not isinstance(joint, known) or not isinstance(law, known):
        return None
    if joint.components is not None:  # independent coordinates
        if law.components is None:
            return False
        pairs = list(zip(joint.components[a], law.components))
        if any(type(p) is not type(q) for p, q in pairs):
            return False
        if any(type(p) not in (Normal1D, Uniform1D) for p, _ in pairs):
            return True if all(p is q for p, q in pairs) else None
        return all(
            np.allclose(list(vars(p).values()), list(vars(q).values()), rtol=1e-12, atol=1e-12)
            for p, q in pairs
        )
    if joint.cut_off is not None or not isinstance(law, GaussianNoise) or law.cut_off is not None:
        return False
    return bool(
        np.allclose(law.mean, joint.mean[a], rtol=1e-12, atol=1e-12)
        and np.allclose(law.cov, joint.cov[a, a], rtol=1e-12, atol=1e-15)
    )


def _joint_noise(comps, names, noise, groups) -> tuple:
    """``(law of all components' noise, groups of components that may share noise, whether each
    component keeps its own law)``."""
    size = [int(c.n_noise) if has(c, StochasticDynamics) else 0 for c in comps]
    ends = np.cumsum([0, *size])
    alone = tuple((i,) for i in range(len(comps)))
    if noise is None:
        if groups is not None:
            raise ValueError("noise_groups describe a joint law: give it as noise=")
        at = [i for i, k in enumerate(size) if k]
        return _StackedNoise([comps[i].law for i in at], [size[i] for i in at]), alone, True
    if int(noise.dim) != ends[-1]:
        raise ValueError(f"the joint noise has {noise.dim} coordinates, the components {ends[-1]}")
    random = np.array(size) > 0
    if isinstance(noise, GaussianNoise):  # also when it is cut off
        block = [slice(a, b) for a, b in zip(ends, ends[1:])]
        link = np.array([[bool(np.any(noise.cov[a, b])) for b in block] for a in block])
        if not isinstance(noise.cut_off, Box | None) and groups is None:
            link |= random[:, None] & random[None]  # the cut-off set may link them
    elif isinstance(noise, IndependentNoise):
        link = np.zeros((len(comps), len(comps)), bool)
    else:  # nothing is known: one group, unless the user knows more
        link = random[:, None] & random[None] & (groups is None)
    noisy = np.flatnonzero(random)
    same = [_same_law(noise, slice(ends[i], ends[i + 1]), comps[i].law) for i in noisy]
    for i, ok in zip(noisy, same):
        if ok is False:
            raise ValueError(
                f"component {names[i]!r} has another law alone than in the joint noise (or one of "
                "a kind that ddma cannot compare); its promise was made for its own law"
            )
    checked = all(ok is True for ok in same)
    if groups is not None:
        groups = tuple(tuple(names.index(str(g)) for g in group) for group in groups)
        if sorted(i for g in groups for i in g) != list(range(len(comps))):
            raise ValueError("noise_groups must hold every component exactly once")
        of = {i: k for k, g in enumerate(groups) for i in g}
        if any(of[i] != of[j] for i, j in zip(*np.nonzero(link))):
            raise ValueError("noise_groups separate components whose noise is correlated")
        return noise, groups, checked
    found, left = [], list(range(len(comps)))
    while left:
        group, todo = [], [left[0]]
        while todo:
            i = todo.pop()
            if i in group:
                continue
            group.append(i)
            todo += [j for j in left if link[i, j] or link[j, i]]
        found.append(tuple(sorted(group)))
        left = [i for i in left if i not in group]
    return noise, tuple(found), checked


class _StackedOutput:
    """The output map :math:`(H_1(x_1), \\dots, H_N(x_N))` of a network, or the ``columns`` of it
    that the network shows."""

    __name__ = "stacked_component_outputs"

    def __init__(self, comps, columns):
        self.comps, self.columns = comps, columns
        self.slices = _slices([int(c.n_x) for c in comps])

    def __call__(self, x):
        a = np.asarray(x, dtype=float)
        single = a.ndim <= 1
        A = np.atleast_2d(a)
        ys = [
            np.asarray(c.output(A[:, s]), dtype=float).reshape(A.shape[0], -1)
            for c, s in zip(self.comps, self.slices)
        ]
        out = np.hstack(ys)[:, self.columns]
        return out[0] if single else out


class _OrderedOutput:
    """The same when some outputs depend directly on inputs, but none that is shown on the external
    input."""

    __name__ = "stacked_component_outputs"

    def __init__(self, holder, columns):
        self.holder, self.columns = holder, columns

    def __call__(self, x):
        a = np.asarray(x, dtype=float)
        out = _signals(self.holder["net"], np.atleast_2d(a))[:, self.columns]
        return out[0] if a.ndim <= 1 else out


class _DirectStackedOutput(DirectOutput):
    """The same when a shown output depends on the external input of the same instant."""

    __name__ = "stacked_component_outputs"

    def __init__(self, holder, columns, depends):
        super().__init__(lambda x, v: _signals(holder["net"], x, v)[:, columns], depends)
        object.__setattr__(self, "columns", columns)


def _reach(direct, reads, F_v) -> np.ndarray:
    """(n_y, n_v): where an output depends on an external input at the same instant."""
    D = np.asarray(direct, int)
    needs, found = (D @ np.asarray(reads, int)) > 0, (D @ np.asarray(F_v, int)) > 0
    for _ in range(len(found)):
        found = found | ((needs.astype(int) @ found.astype(int)) > 0)
    return found


def _mixed_time(comps, names, noisy) -> tuple:
    """``(numbers of the parts that act at fixed times, their period)``; ``((), None)`` unless the
    network has both discrete-time and continuous-time parts."""
    dt = [isinstance(c.time, DiscreteTime) for c in comps]
    flows = [has(c, VectorField) and isinstance(c.time, ContinuousTime) for c in comps]
    if not any(dt) or not any(flows):
        return (), None
    for c, nm, z, d, f in zip(comps, names, noisy, dt, flows):
        if f:
            continue
        if z or not d or not has(c, PointDynamics):
            raise TypeError(
                f"component {nm!r} cannot be wired to continuous-time components: it needs step "
                "and no random noise"
            )
        if c.time.period is None or c.time.durations is not None:
            raise ValueError(
                f"component {nm!r} is wired to continuous-time components, so it must act at fixed "
                "times: give it time=DiscreteTime(period=...)"
            )
        if c.time.sampled_from is not None:
            raise ValueError(
                f"component {nm!r} is a sampled continuous-time system: its output is not held "
                "between the instants. Wire the continuous-time system itself"
            )
    sampled = tuple(i for i, d in enumerate(dt) if d)
    periods = sorted({float(comps[i].time.period) for i in sampled})
    if len(periods) > 1:
        raise ValueError(f"components have different sampling periods {periods}")
    return sampled, periods[0]


def _step_of(comps, names, reads, own, owner):
    """The time of a discrete-time network. What it says about continuous time (``sampled_from``)
    must hold for every part. Sampled parts that read each other do so through values held over a
    period, so then the network is no sample of a continuous-time system. The same holds for a
    part that disturbs itself, and when the steps of two sampled parts can have different lengths.

    ``reads`` (parts, signals): where a part reads a signal; ``own`` (parts): where a part reads
    itself through its disturbance; ``owner``: the part of each signal."""
    linked = [i for i, c in enumerate(comps) if c.time.sampled_from is not None]
    if not linked:
        return comps[0].time
    weak = {"exact": 2, "numerical": 1}

    def says(i):
        link = comps[i].time.sampled_from
        return weak.get(link.scheme, 1) if link.at_instants else 0

    time = comps[min(linked, key=says)].time
    chosen = [i for i in linked if comps[i].time.durations is not None]
    note = None
    if chosen and len(linked) > 1:
        time = comps[chosen[0]].time
        note = f"the steps of the sampled parts can differ in length ({names[chosen[0]]!r})"
    for i in linked:
        near = set(owner[reads[i]].tolist()) & set(linked) - {i}
        if near or own[i]:
            both = f"{names[i]!r} reads {names[min(near) if near else i]!r}"
            note = f"sampled parts read each other through values held over a period ({both})"
            break
    if note is not None:
        return dataclasses.replace(time, sampled_from=SampledFrom("approximation", note))
    kinds = {comps[i].time.sampled_from.disturbance for i in linked}
    kind = next(k for k in ("constant", "varying", "none") if k in kinds)
    if time.sampled_from.disturbance == kind:
        return time
    worst = dataclasses.replace(time.sampled_from, disturbance=kind)
    return dataclasses.replace(time, sampled_from=worst)


def interconnect(
    components,
    *,
    names=None,
    input_coupling=None,
    disturbance_coupling=None,
    input_space=None,
    disturbance=None,
    reads: str = "output",
    output_space=None,
    output_map: Callable | None = None,
    outputs=None,
    initial=None,
    contracts=None,
    name: str = "",
    noise=None,
    noise_groups=None,
    input_index=None,
    substeps: int = 10,
) -> Network:
    """Wire ``components`` into a :class:`Network` (module docstring: the equations).

    Parameters
    ----------
    components : systems in discrete time with ``step`` or in continuous time with ``rhs``, with
        Euclidean state sets. An output may depend directly on the inputs :math:`u_i` (not on
        :math:`w_i`), but not in a loop. When both kinds of time occur, the discrete-time
        components need one common period; the result is then in discrete time (module docstring).
    names : distinct component names (default ``"0"``, ``"1"``, ...).
    input_coupling, disturbance_coupling : :math:`\\alpha(y, u_e)` and
        :math:`\\beta(y, w_e)`: a :class:`LinearCoupling`, or any callable on rows ``(y, v)``
        (resp. ``(y, d)``) returning the stacked :math:`u` (resp. :math:`w`); a
        :class:`Coupling` also says what it reads. Default:
        :math:`u = u_e` with :math:`U_e = U_1 \\times \\dots \\times U_N`, and :math:`w = w_e`
        with :math:`W_e = W_1 \\times \\dots \\times W_N` (the plain product).
    input_space, disturbance : the external :math:`U_e` and :math:`W_e` (a set or an
        :class:`~ddma.core.Uncertainty`). Required with a non-default coupling; for a
        :class:`LinearCoupling` they fix ``n_v`` and ``n_d``.
    reads : ``"output"`` (couplings see :math:`y_i = H_i(x_i)`, default) or ``"state"``.
    output_space, output_map, initial, name : the composed system's signature (default:
        output = the stacked component outputs :math:`(H_1(x_1), \\dots, H_N(x_N))` as in
        Tabuada 2009, Def. 1.6, with output set the product of the component output sets;
        initial set = the product of the components' initial sets when all are given as
        sets, else the state set).
    outputs : names of the components whose outputs the network shows (default: all), for example
        only the room of a room with its controller.
    contracts : one :class:`~ddma.core.Contract` (or None) per component, as a sequence or a
        dict by name; stored in component order and checked by
        :meth:`Network.check_contracts`.
    noise : only with random components: the joint law of their noise, side by side in component
        order. Default: independent components, each with its own law. In a joint law every
        component must keep its own one: checked for Gaussian, uniform and independent noise,
        else assumed. A part with finitely many states has uniform noise on [0, 1].
    noise_groups : lists of component names; the noise of different groups is independent. Default:
        read from the covariance of a Gaussian ``noise``, else one group of all random components.
    input_index : per component the positions of the external inputs that it decides
        (:attr:`Network.input_index`). Default: its own inputs with the default input coupling,
        else unknown.
    substeps : Runge-Kutta steps per period for continuous-time components next to components that
        act at fixed times; not used when the continuous-time side is linear.
    """
    comps = tuple(components)
    if not comps:
        raise ValueError("a network needs at least one component")
    names = tuple(str(i) for i in range(len(comps))) if names is None else tuple(map(str, names))
    if len(names) != len(comps) or len(set(names)) != len(names):
        raise ValueError("give one distinct name per component")
    if reads not in ("output", "state"):
        raise ValueError('reads must be "output" or "state"')
    noisy = [has(c, StochasticDynamics) and hasattr(c, "n_noise") for c in comps]
    dt = all(
        (has(c, PointDynamics) or z) and isinstance(c.time, DiscreteTime)
        for c, z in zip(comps, noisy)
    )
    ct = all(has(c, VectorField) and isinstance(c.time, ContinuousTime) for c in comps)
    if not any(noisy) and (noise is not None or noise_groups is not None):
        raise ValueError("noise is for networks with random components")
    if any(isinstance(c.time, EventTime) for c in comps) and len(comps) > 1:
        raise ValueError(
            "a component whose steps end at events of its own cannot be wired to others step by "
            "step: their steps end at different times. Wire the continuous-time systems and "
            "give the network one rule (ddma.core.event_system)"
        )
    sampled, period = _mixed_time(comps, names, noisy)
    if not (dt or ct or sampled):
        raise TypeError(
            "every component must be discrete-time with step or continuous-time with rhs"
        )
    if dt:
        periods = {getattr(c.time, "period", None) for c in comps}
        if len(periods) > 1:
            raise ValueError(f"components have different sampling periods {periods}")
    n_x = [int(c.n_x) for c in comps]
    n_u = [int(c.n_u) for c in comps]
    n_w = [int(c.n_w) for c in comps]
    X = ProductSet([c.state_space for c in comps], names)
    if not X.flat:
        raise TypeError("every component needs a Euclidean state set")

    # sizes of the component outputs, and of the signals the couplings read
    for c, nm in zip(comps, names):
        if _dim(c.input_space) is None:
            raise TypeError(
                f"component {nm!r} has a non-Euclidean input set (e.g. a switched system whose "
                "input is (mode, u_c)): it cannot be wired by numeric couplings"
            )
    y_dims = []
    for c, nm in zip(comps, names):
        at = (np.zeros((1, int(c.n_u))),) if is_direct(c) else ()
        if at and reads == "state":
            raise ValueError(
                f"the output of component {nm!r} depends directly on its input, and couplings that "
                'read states do not see it: use reads="output"'
            )
        y0 = np.asarray(c.output(np.zeros((1, int(c.n_x))), *at), dtype=float)
        y_dims.append(int(y0.reshape(1, -1).shape[1]))
    n_y = sum(n_x) if reads == "state" else sum(y_dims)

    def external(given, coupling, comp_sets, n_each, what):
        if coupling is None:
            if given is not None:
                raise ValueError(f"{what} is given but no coupling uses it")
            sets = list(comp_sets)
            if all(s is None for s in sets) and sum(n_each) == 0:
                return _identity_coupling(0, n_y), None, 0
            if any(s is None for s in sets):
                sets = [_whole(n) if s is None else s for s, n in zip(sets, n_each)]
            return _identity_coupling(sum(n_each), n_y), ProductSet(sets), sum(n_each)
        sset = given.support if isinstance(given, Uncertainty) else given
        n = _dim(sset) if given is not None else 0
        if n is None:
            raise ValueError(f"{what} needs a dimension")
        if isinstance(coupling, LinearCoupling | Coupling):
            coupling = coupling.bind(sum(n_each), n_y, n)
        elif not callable(coupling):
            raise TypeError(f"the coupling for {what} must be callable")
        return coupling, given, n

    for c, nm in zip(comps, names):
        if getattr(c, "measurement_noise", None) is not None:
            raise ValueError(
                f"component {nm!r} has measurement noise: model it with a coupling that adds "
                "an external disturbance to its output"
            )
    w_sets = [None if c.disturbance is None else c.disturbance.support for c in comps]
    alpha, V, n_v = external(
        input_space, input_coupling, [c.input_space for c in comps], n_u, "input_space"
    )
    beta, D, n_d = external(disturbance, disturbance_coupling, w_sets, n_w, "disturbance")
    if V is None:
        V = Box(np.zeros(0), np.zeros(0))
    if D is not None and not isinstance(D, Uncertainty):
        laws = [
            None if c.disturbance is None else c.disturbance.distribution
            for c, k in zip(comps, n_w)
            if k
        ]
        law = None
        if disturbance_coupling is None and laws and all(x is not None for x in laws):
            law = _ProductLaw(tuple(laws), tuple(k for k in n_w if k))
        D = Uncertainty(support=D, distribution=law)
    order, outside, holder = (), (), {}
    owner = np.repeat(np.arange(len(comps)), y_dims)
    waits = np.array([is_direct(c) for c in comps])[owner]
    if waits.any():
        links, read = direct_links(comps, names, n_u, y_dims), _reads(alpha, sum(n_u), n_y)
        order = evaluation_order(waits, links, read, owner, names)
        F_v = alpha.F_v if isinstance(alpha, LinearCoupling) else np.ones((sum(n_u), n_v))
        reach = _reach(links, read, np.asarray(F_v) != 0)
        outside = np.flatnonzero(reach.any(axis=1))
    if output_map is None:
        chosen = range(len(comps)) if outputs is None else [names.index(str(o)) for o in outputs]
        columns = np.concatenate([np.flatnonzero(owner == i) for i in chosen]).astype(np.intp)
        if waits.any():
            output_map = (
                _DirectStackedOutput(holder, columns, reach[columns])
                if reach[columns].any()
                else _OrderedOutput(holder, columns)
            )
        else:
            output_map = _StackedOutput(comps, columns)
        if output_space is None:
            outs = [(comps[i].output_space, y_dims[i]) for i in chosen]
            outs = [o if getattr(o, "contains", None) else _whole(k) for o, k in outs]
            output_space = ProductSet(outs, [names[i] for i in chosen])
    elif outputs is not None:
        raise ValueError("give outputs or output_map, not both")
    sizes = {"n_u": tuple(n_u), "n_w": tuple(n_w), "n_v": n_v, "n_d": n_d, "n_y": n_y}
    sizes["n_ys"] = tuple(y_dims)
    if input_index is None and input_coupling is None:
        ends = np.cumsum([0, *n_u])
        input_index = [range(a, b) for a, b in zip(ends[:-1], ends[1:])]

    if initial is None:
        inits = [c.initial for c in comps]
        initial = (
            ProductSet(inits, names) if all(getattr(s, "contains", None) for s in inits) else None
        )

    what = "step" if dt else "rhs"

    n_s = [int(c.n_noise) if z else 0 for c, z in zip(comps, noisy)]
    cs = np.cumsum([0, *n_s])

    def dynamics(x, v, d, s=None):
        net = holder["net"]
        Xr = np.atleast_2d(np.asarray(x, dtype=float))
        parts = net.split(Xr)
        ins = _inputs(net, Xr, v, d)
        outs = [
            np.asarray(
                c.step(p, u, w, s[:, cs[i] : cs[i + 1]]) if noisy[i] else getattr(c, what)(p, u, w),
                dtype=float,
            ).reshape(Xr.shape[0], -1)
            for i, (c, p, (u, w)) in enumerate(zip(comps, parts, ins))
        ]
        return np.hstack(outs)

    exact = (
        sampled
        and all(is_linear(c) for i, c in enumerate(comps) if i not in sampled)
        and isinstance(alpha, LinearCoupling)
        and isinstance(beta, LinearCoupling)
    )

    def period_step(x, v, d):
        """One period: the sampled parts act once, the others flow with these outputs held."""
        net = holder["net"]
        Xr = np.atleast_2d(np.asarray(x, dtype=float))
        k = Xr.shape[0]
        Vr, Dr = _rows(v, k, n_v), _rows(d, k, n_d)
        Y = _signals(net, Xr, Vr)
        parts, ins, out = net.split(Xr), _inputs(net, Xr, Vr, Dr, Y), np.empty_like(Xr)
        for i in sampled:
            out[:, net.state_index[i]] = np.asarray(
                comps[i].step(parts[i], *ins[i]), dtype=float
            ).reshape(k, -1)
        flows = [i for i in range(len(comps)) if i not in sampled]
        at = np.concatenate([net.state_index[i] for i in flows])
        if exact:
            F, G = holder["flow"]
            part_of = np.repeat(np.arange(len(comps)), n_x if reads == "state" else y_dims)
            shown = np.flatnonzero(np.isin(part_of, sampled))
            out[:, at] = Xr[:, at] @ F.T + np.hstack([Y[:, shown], Vr, Dr, np.ones((k, 1))]) @ G.T
            return out

        def rates(z, _u, _w):
            Z = Xr.copy()
            Z[:, at] = z
            now, ins = net.split(Z), _inputs(net, Z, Vr, Dr, _signals(net, Z, Vr, held=Y))
            return np.hstack(
                [np.asarray(comps[i].rhs(now[i], *ins[i]), float).reshape(k, -1) for i in flows]
            )

        out[:, at] = rk4_step(rates, Xr[:, at], None, None, period, substeps)
        return out

    time = comps[0].time
    if dt:
        widths = n_x if reads == "state" else y_dims
        owner_of = np.repeat(np.arange(len(comps)), widths)
        seen, own = np.zeros((len(comps), n_y), bool), np.zeros(len(comps), bool)
        for coupling, sizes_in in ((alpha, n_u), (beta, n_w)):
            table = _reads(coupling, sum(sizes_in), n_y)
            for i, rows in enumerate(_slices(sizes_in)):
                read = table[rows].any(axis=0)
                seen[i] |= read
                if coupling is beta:
                    own[i] = np.any(owner_of[read] == i)
        time = _step_of(comps, names, seen, own, owner_of)
    if sampled:
        link = SampledFrom(
            "exact" if exact else "numerical",
            "matrix exponential"
            if exact
            else f"classical Runge-Kutta, {int(substeps)} steps per period",
            disturbance="constant" if n_d else "none",
        )
        time = DiscreteTime(period, sampled_from=link)
    common = dict(
        state_space=X,
        input_space=V,
        disturbance=D,
        n_w=n_d,
        output_space=output_space,
        output_map=output_map,
        initial=initial,
        time=time,
        name=name,
    )
    groups, checked = None, True
    if any(noisy):
        law, groups, checked = _joint_noise(comps, names, noise, noise_groups)
        system = StochasticSystem(dynamics=dynamics, noise=law, **common)
    elif sampled:
        system = DiscreteTimeSystem(dynamics=period_step, **common)
    elif dt:
        system = DiscreteTimeSystem(dynamics=dynamics, **common)
    else:
        system = ContinuousTimeSystem(vector_field=dynamics, **common)
    if contracts is not None:
        from .contracts import _contracts_of

        probe = Network(comps, names, alpha, beta, reads, system, None, sizes)
        contracts = _contracts_of(probe, contracts)
    net = Network(
        components=comps,
        names=names,
        input_coupling=alpha,
        disturbance_coupling=beta,
        reads=reads,
        system=system,
        contracts=contracts,
        sizes=sizes,
        noise_groups=groups,
        noise_checked=checked,
        input_index=input_index,
        order=order,
        outside=outside,
        sampled=sampled,
    )
    holder["net"] = net
    if exact:
        holder["flow"] = flow_between(net, period)
    return net


# ------------------------------------------------------------------- one system, taken apart


def finest_parts(depends) -> tuple:
    """``(states, inputs)``: the finest split of a system into parts that share no input, one tuple
    of numbers per part.

    ``depends`` (n_x, n_x + n_u): nonzero where the next state (or the derivative) of the row can
    change with the state or input of the column, for example the largest sizes of the partial
    derivatives. An input that moves two states joins them; an input that moves none goes to the
    first part."""
    D = np.asarray(depends) != 0
    n = D.shape[0]
    if D.ndim != 2 or D.shape[1] < n or n == 0:
        raise ValueError("depends needs one row per state and one column per state and input")
    label = np.arange(n)
    for col in D[:, n:].T:
        hit = np.unique(label[col])
        if len(hit):
            label[np.isin(label, hit)] = hit[0]
    kinds = np.unique(label)
    owner = np.array([label[np.argmax(c)] if c.any() else kinds[0] for c in D[:, n:].T], int)
    return (
        tuple(tuple(np.flatnonzero(label == k).tolist()) for k in kinds),
        tuple(tuple(np.flatnonzero(owner == k).tolist()) for k in kinds),
    )


def _slice_of(S, idx, what: str):
    """The projection of a box, a product of boxes or a finite set to the coordinates ``idx``."""
    idx = list(idx)
    if isinstance(S, FiniteSet):
        if not idx:
            return Box(np.zeros(0), np.zeros(0))
        return FiniteSet(np.unique(S.points[:, idx], axis=0))
    if isinstance(S, ProductSet) and S.flat and all(isinstance(f, Box) for f in S.factors):
        S = S.box_hull()
    if not isinstance(S, Box):
        raise TypeError(f"{what} must be a box to be split, got {type(S).__name__}")
    return Box(S.lo[idx], S.hi[idx])


def _some_point(S, n: int) -> np.ndarray:
    """A point of a box, a finite set or a product of them."""
    if isinstance(S, FiniteSet):
        return np.array(S.points[0], dtype=float)
    if isinstance(S, ProductSet) and S.flat:
        return np.concatenate([_some_point(f, int(f.dim)) for f in S.factors])
    S = _slice_of(S, range(n), "the set")
    lo = np.where(np.isfinite(S.lo), S.lo, np.where(np.isfinite(S.hi), S.hi, 0.0))
    hi = np.where(np.isfinite(S.hi), S.hi, lo)
    return (lo + hi) / 2


def split_system(system, states=None, inputs=None, *, depends=None, names=None) -> Network:
    """One system taken apart into a :class:`Network` whose ``system`` is ``system`` itself.

    Part :math:`i` has the states ``states[i]`` and decides the inputs ``inputs[i]`` (every number
    in exactly one part). It receives, as its disturbance :math:`w_i`, first the states of other
    parts that it depends on, in increasing order, then the whole disturbance of the system. An
    input decided by another part that moves its states too is received after its own inputs. All
    parts read states (``reads="state"``).

    Parameters
    ----------
    system : with point dynamics in discrete time or a vector field in continuous time, without
        random noise or measurement noise. Its state set must be a box; its input set a box or a
        finite set (a part gets the projection).
    states, inputs : default: the finest split without a shared input (:func:`finest_parts`).
    depends : (n_x, n_x + n_u), nonzero where a next state (row) can change with a state or input
        (column). Read from the matrices of a :class:`~ddma.core.LinearSystem`. For any other
        system it is the caller's claim, for example from bounds of the derivatives; by default
        every state depends on everything.
    names : as in :func:`interconnect`.
    """
    if has(system, StochasticDynamics) and hasattr(system, "n_noise"):
        raise TypeError("a system with random noise cannot be split: use interconnect")
    if isinstance(system.time, EventTime):
        raise TypeError("a system whose steps end at events cannot be split")
    if getattr(system, "measurement_noise", None) is not None:
        raise TypeError("a system with measurement noise cannot be split")
    discrete = has(system, PointDynamics) and isinstance(system.time, DiscreteTime)
    if not discrete and not (has(system, VectorField) and isinstance(system.time, ContinuousTime)):
        raise TypeError("needs a system in discrete time with step or in continuous time with rhs")
    n, m, n_w = int(system.n_x), int(system.n_u), int(system.n_w)
    linear = isinstance(system, LinearSystem)
    known = np.hstack([system.A, system.B]) != 0 if linear else np.ones((n, n + m), bool)
    D = known if depends is None else np.asarray(depends) != 0
    if D.shape != (n, n + m):
        raise ValueError(f"depends must have shape {(n, n + m)}, got {D.shape}")
    if linear and np.any(known & ~D):
        raise ValueError("depends misses an entry of the matrices of the system")
    if (states is None) != (inputs is None):
        raise ValueError("give both states and inputs, or neither")
    if states is None:
        states, inputs = finest_parts(D)
    states = _index_lists(states, [None] * len(states), n, "states")
    inputs = _index_lists(inputs, [None] * len(states), m, "inputs")
    if any(len(s) == 0 for s in states):
        raise ValueError("every part needs a state")
    names = tuple(map(str, range(len(states)) if names is None else names))
    if len(names) != len(states) or len(set(names)) != len(names):
        raise ValueError("give one distinct name per part")

    X, U = system.state_space, system.input_space
    outside = None if system.disturbance is None else system.disturbance.support
    base = _some_point(X, n), _some_point(U, m)
    start = system.initial
    if start is not None:
        try:
            _slice_of(start, [], "the initial set")
        except TypeError:
            start = None  # the parts then start anywhere in their state sets
    parts, near_x, heard_u = [], [], []
    for s, a in zip(states, inputs):
        read = D[s].any(axis=0)
        near = np.setdiff1d(np.flatnonzero(read[:n]), s)
        heard = np.concatenate([a, np.setdiff1d(np.flatnonzero(read[n:]), a)]).astype(np.intp)
        near_x.append(near)
        heard_u.append(heard)
        W = [_slice_of(X, near, "the state set")] if len(near) else []
        if n_w:
            W.append(_whole(n_w) if outside is None else outside)
        common = dict(
            state_space=_slice_of(X, s, "the state set"),
            input_space=_slice_of(U, heard, "the input set"),
            disturbance=ProductSet(W) if W else None,
            n_w=len(near) + n_w,
            initial=None if start is None else _slice_of(start, s, "the initial set"),
            time=system.time,
            name=names[len(parts)],
        )
        if linear:
            E = np.hstack([system.A[np.ix_(s, near)], system.E[s]])
            part = LinearSystem(
                system.A[np.ix_(s, s)], system.B[np.ix_(s, heard)], E=E, c=system.c[s], **common
            )
        else:
            f = _rows_of(system.step if discrete else system.rhs, s, near, heard, base)
            part = (
                DiscreteTimeSystem(dynamics=f, **common)
                if discrete
                else ContinuousTimeSystem(vector_field=f, **common)
            )
        parts.append(part)

    place = np.empty(n, np.intp)  # where a state stands in the stacked signals
    place[np.concatenate(states)] = np.arange(n)
    n_wi = [int(p.n_w) for p in parts]
    F_y, F_d = np.zeros((sum(n_wi), n)), np.zeros((sum(n_wi), n_w))
    for near, at in zip(near_x, np.cumsum([0, *n_wi])):
        k = len(near)
        F_y[at + np.arange(k), place[near]] = 1.0
        F_d[at + k + np.arange(n_w), np.arange(n_w)] = 1.0
    F_u = np.zeros((sum(map(len, heard_u)), m))
    F_u[np.arange(len(F_u)), np.concatenate(heard_u)] = 1.0
    n_u, n_x = tuple(map(len, heard_u)), tuple(map(len, states))
    return Network(
        components=tuple(parts),
        names=names,
        input_coupling=LinearCoupling(F_v=F_u).bind(len(F_u), n, m),
        disturbance_coupling=LinearCoupling(F_y, F_d).bind(len(F_y), n, n_w),
        reads="state",
        system=system,
        sizes={"n_u": n_u, "n_w": tuple(n_wi), "n_v": m, "n_d": n_w, "n_y": n, "n_ys": n_x},
        state_index=states,
        input_index=inputs,
    )


def _rows_of(f, s, near, heard, base):
    """The rows ``s`` of ``f(x, u, w)`` as a map of the part's own states, its inputs ``heard`` and
    ``(x[near], w)``; everything else stays at the point ``base``, as it has no influence."""
    k = len(near)

    def part(x, u, w):
        X, U = np.tile(base[0], (len(x), 1)), np.tile(base[1], (len(x), 1))
        X[:, s], X[:, near], U[:, heard] = x, w[:, :k], u
        return np.asarray(f(X, U, w[:, k:]), dtype=float)[:, s]

    return part
