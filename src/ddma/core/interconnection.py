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
(:math:`x_i^+ = f_i(x_i, u_i, w_i)`) or vector fields, and must be Moore (output map
:math:`H_i(x_i)`; a :class:`~ddma.core.LinearSystem` with :math:`D \\neq 0` is refused).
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
(:mod:`ddma.core.contracts`, R-0079).

Uncertainty: the external disturbance keeps the components' laws when every component with
a disturbance has one (sampled independently, a modelling choice of ddma), else only the
support. Components with measurement noise are refused: model the noise with a coupling.

**Random components** (:class:`~ddma.core.StochasticSystem`; core part 14c). When at least one
component has random noise, the composed system is a :class:`~ddma.core.StochasticSystem`; its noise
is the components' noise side by side: independent by default, or drawn from a joint law given as
``noise`` (parts that feel the same weather). ``Network.noise_groups`` says which components may
share noise; :func:`~ddma.core.check_contracts` reads it (R-0241).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .capability import has
from .dynamics import PointDynamics, VectorField
from .noise import GaussianNoise, IndependentNoise, Normal1D, Uniform1D
from .products import ProductSet
from .sets import Box
from .statespace import ContinuousTimeSystem, DiscreteTimeSystem
from .stochastic import StochasticDynamics, StochasticSystem
from .timedomain import ContinuousTime, DiscreteTime, EventTime, Uncertainty

__all__ = ["LinearCoupling", "Network", "interconnect"]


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

    Build one with :func:`interconnect`. Attributes: ``components`` and ``names``;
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
    joint one.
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

    def part(self, x, i) -> np.ndarray:
        """The state of component ``i`` (number or name) in a network state (or rows)."""
        return self.system.state_space.split(x)[self._pos(i)]

    def _pos(self, i) -> int:
        if isinstance(i, str):
            return self.names.index(i)
        return int(i)

    def component_inputs(self, x, v, d=None) -> tuple:
        """The inputs ``(u_i, w_i)`` each component receives at network state ``x`` under
        external input ``v`` and disturbance ``d`` (rows; one pair per component)."""
        return _inputs(self, np.atleast_2d(np.asarray(x, dtype=float)), v, d)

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
            **random,
        }


def _signals(net: Network, X: np.ndarray) -> np.ndarray:
    parts = net.system.state_space.split(X)
    if net.reads == "state":
        return X
    ys = []
    for c, p in zip(net.components, parts):
        y = np.asarray(c.output(p), dtype=float)
        ys.append(y.reshape(p.shape[0], -1))
    return np.hstack(ys)


def _inputs(net: Network, X, v, d):
    k = X.shape[0]
    s = net.sizes

    def rows(a, n):
        if a is None:
            return np.zeros((k, n))
        A = np.asarray(a, dtype=float)
        A = A.reshape(1, n) if A.ndim <= 1 else A
        return np.repeat(A, k, axis=0) if A.shape[0] == 1 and k > 1 else A

    Y = _signals(net, X)
    U = np.asarray(net.input_coupling(Y, rows(v, s["n_v"])), dtype=float).reshape(k, -1)
    W = np.asarray(net.disturbance_coupling(Y, rows(d, s["n_d"])), dtype=float).reshape(k, -1)
    if U.shape[1] != sum(s["n_u"]) or W.shape[1] != sum(s["n_w"]):
        raise ValueError("a coupling returned the wrong number of columns")
    cu = np.cumsum([0] + list(s["n_u"]))
    cw = np.cumsum([0] + list(s["n_w"]))
    return tuple(
        (U[:, cu[i] : cu[i + 1]], W[:, cw[i] : cw[i + 1]]) for i in range(len(net.components))
    )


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
    """The output map :math:`(H_1(x_1), \\dots, H_N(x_N))` of a network."""

    __name__ = "stacked_component_outputs"

    def __init__(self, comps):
        self.comps = comps
        dims = [int(c.n_x) for c in comps]
        ends = np.cumsum([0] + dims)
        self.slices = [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]

    def __call__(self, x):
        a = np.asarray(x, dtype=float)
        single = a.ndim <= 1
        A = np.atleast_2d(a)
        ys = [
            np.asarray(c.output(A[:, s]), dtype=float).reshape(A.shape[0], -1)
            for c, s in zip(self.comps, self.slices)
        ]
        out = np.hstack(ys)
        return out[0] if single else out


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
    initial=None,
    contracts=None,
    name: str = "",
    noise=None,
    noise_groups=None,
) -> Network:
    """Wire ``components`` into a :class:`Network` (module docstring: the equations).

    Parameters
    ----------
    components : systems, all in discrete time with ``step`` or all in continuous time with
        ``rhs``, with Euclidean state sets. Mixing time domains is refused (a sampled link
        between them is a later core change).
    names : distinct component names (default ``"0"``, ``"1"``, ...).
    input_coupling, disturbance_coupling : :math:`\\alpha(y, u_e)` and
        :math:`\\beta(y, w_e)`: a :class:`LinearCoupling`, or any callable on rows ``(y, v)``
        (resp. ``(y, d)``) returning the stacked :math:`u` (resp. :math:`w`). Default:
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
    contracts : one :class:`~ddma.core.Contract` (or None) per component, as a sequence or a
        dict by name; stored in component order and checked by
        :meth:`Network.check_contracts`.
    noise : only with random components: the joint law of their noise, side by side in component
        order. Default: independent components, each with its own law. In a joint law every
        component must keep its own one: checked for Gaussian, uniform and independent noise,
        else assumed. A part with finitely many states has uniform noise on [0, 1].
    noise_groups : lists of component names; the noise of different groups is independent. Default:
        read from the covariance of a Gaussian ``noise``, else one group of all random components.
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
    if not (dt or ct):
        raise TypeError(
            "components must all be discrete-time with step or all continuous-time with rhs"
        )
    if not any(noisy) and (noise is not None or noise_groups is not None):
        raise ValueError("noise is for networks with random components")
    if any(isinstance(c.time, EventTime) for c in comps) and len(comps) > 1:
        raise ValueError(
            "a component whose steps end at events of its own cannot be wired to others step by "
            "step: their steps end at different times. Wire the continuous-time systems and "
            "give the network one rule (ddma.core.event_system)"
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
        try:
            y0 = np.asarray(c.output(np.zeros((1, int(c.n_x)))), dtype=float)
        except TypeError as err:
            raise ValueError(
                f"component {nm!r} is not Moore (its output needs the input): {err}"
            ) from err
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
        if isinstance(coupling, LinearCoupling):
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
    if output_map is None:
        output_map = _StackedOutput(comps)
        if output_space is None:
            outs = [
                o if getattr(o, "contains", None) else _whole(k)
                for o, k in zip((c.output_space for c in comps), y_dims)
            ]
            output_space = ProductSet(outs, names)
    sizes = {"n_u": tuple(n_u), "n_w": tuple(n_w), "n_v": n_v, "n_d": n_d, "n_y": n_y}

    if initial is None:
        inits = [c.initial for c in comps]
        initial = (
            ProductSet(inits, names) if all(getattr(s, "contains", None) for s in inits) else None
        )

    holder: dict = {}
    what = "step" if dt else "rhs"

    n_s = [int(c.n_noise) if z else 0 for c, z in zip(comps, noisy)]
    cs = np.cumsum([0, *n_s])

    def dynamics(x, v, d, s=None):
        net = holder["net"]
        Xr = np.atleast_2d(np.asarray(x, dtype=float))
        parts = net.system.state_space.split(Xr)
        ins = _inputs(net, Xr, v, d)
        outs = [
            np.asarray(
                c.step(p, u, w, s[:, cs[i] : cs[i + 1]]) if noisy[i] else getattr(c, what)(p, u, w),
                dtype=float,
            ).reshape(Xr.shape[0], -1)
            for i, (c, p, (u, w)) in enumerate(zip(comps, parts, ins))
        ]
        return np.hstack(outs)

    common = dict(
        state_space=X,
        input_space=V,
        disturbance=D,
        n_w=n_d,
        output_space=output_space,
        output_map=output_map,
        initial=initial,
        time=comps[0].time,
        name=name,
    )
    groups, checked = None, True
    if any(noisy):
        law, groups, checked = _joint_noise(comps, names, noise, noise_groups)
        system = StochasticSystem(dynamics=dynamics, noise=law, **common)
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
    )
    holder["net"] = net
    return net
