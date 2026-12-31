"""Assume-guarantee contracts between the parts of a network (core requirement 10, CR-9; with
time limits: core part 14b; with a probability: core part 14c).

A **contract** :math:`C_i = (A_i, G_i)` of component :math:`i` of a
:class:`~ddma.core.Network` says what the component assumes about what it receives at each
step, :math:`r_i(k) = (u_i(k), w_i(k)) \\in A_i`, and what it guarantees about the signal the
couplings read from it, :math:`z_i(k) \\in G_i` (its output :math:`y_i = H_i(x_i)`, or its
state when the network reads states). Both are sets of values at one instant (invariance
contracts). ddma reads a contract **step by step**:

.. math::

   \\Sigma_i \\models C_i \\iff \\text{for every run and every } K \\ge 0:\\quad
   \\big(\\forall k < K:\\ r_i(k) \\in A_i\\big) \\implies
   \\big(\\forall k \\le K:\\ z_i(k) \\in G_i\\big),

so in particular the guarantee holds at :math:`k = 0`. The form "if the assumption holds at
every step for ever, the guarantee holds at every step for ever" (the form printed in the
TAC 2024 cruise-control specification (39), ``makdesi2024datadriven``, Sec. V-B) follows
from it, and is equal to it when every run can be continued inside the assumption; with
parts that can block (a controller defined only on its domain) it does not compose
(new, reviewed, R-0080, with a counterexample).

**Composition rule** (R-0079: Saoud, Girard and Fribourg 2018, ECC, Def. 5 "strong
satisfaction", Thm. 1, Thm. 2, ``saoud2018composition``; the general static couplings,
nesting and the checks below are [elementary] extensions). Discrete time, Moore components
(ddma's networks require it), static couplings :math:`r_i = c_i(z, e)` with
:math:`e = (u_e, w_e)` the external signals.
If every component satisfies its contract and the contracts are **compatible**,

.. math::

   \\forall z \\in G_1 \\times \\dots \\times G_N,\\ \\forall e \\in E,\\ \\forall i:\\quad
   c_i(z, e) \\in A_i, \\tag{C}

then the network satisfies the contract :math:`(E, G_1 \\times \\dots \\times G_N)` step by
step: every run whose external signals stay in :math:`E` keeps every :math:`z_i` in
:math:`G_i`, and the network can itself be a component of a larger network. The proof is an
induction over the steps; it needs no finiteness, determinism or boxes.

What this module checks:

- :func:`check_compatibility`: condition (C). Exact (up to floating-point rounding, which is
  not directed, as in the other box computations of ddma) for a
  :class:`~ddma.core.LinearCoupling` with boxes, by interval arithmetic: each coordinate of
  an affine map over a box ranges over an interval whose ends are attained at vertices
  [elementary; ``belta2017formal``, App. A.3, Eq. (A.4) for the vertex form]. For any other
  coupling only tested on samples (a failure is a counterexample; a pass proves nothing).
- :func:`check_component`: a certificate of :math:`\\Sigma_i \\models C_i` by an invariant
  set :math:`I_i` (R-0079, item 3 [elementary]): :math:`X_{0,i} \\subseteq I_i`, :math:`H_i(I_i)
  \\subseteq G_i` and every successor from :math:`I_i` under every received value in
  :math:`A_i` lies in :math:`I_i`. The last check uses the component's box successor map
  (``successor_box``, e.g. a :class:`~ddma.core.LinearSystem`), with the disturbance set
  replaced by the assumed one; components without it are only tested on samples.
- :func:`check_contracts`: both, for a whole network, with a :class:`~ddma.core.Guarantee`
  that the network keeps every guarantee when every check is proven.
- :func:`falsify_contracts`: simulates the network with external signals in :math:`E` and
  reports the first step at which a guarantee fails (a sound test of the conclusion, never a
  proof).

**Contracts with a time limit** (core part 14b, R-0239). Every box in a contract, and the
external assumption, can also be a :class:`~ddma.core.Promise` about the whole signal: a
timetable, a deadline, "back within". With :math:`A_i, G_i` sets of histories of the kind "once
broken, always broken", the reading stays step by step,

.. math::

   \\forall K \\ge 0:\\quad r_i(0), \\dots, r_i(K-1) \\in A_i \\implies
   z_i(0), \\dots, z_i(K) \\in G_i,

and the contracts are compatible when histories :math:`z_j(0..K) \\in G_j` of all parts and
:math:`e(0..K) \\in E` of the outside always give :math:`r_i(0..K) \\in A_i`. Then every promise
holds in the network: this is the Composition Theorem of Abadi and Lamport (1995, Thm. 3,
``abadi1995conjoining``) for safety properties. "Always in one box" is the special case above, and
contracts made of boxes only are checked exactly as before. The checks for promises are in R-0239:
sound, but not always able to decide; then ``proven`` is False and ``how`` says why.

Once the received signal has broken the assumption, for example because a neighbour broke its
promise, a component owes nothing any more (Anas, 26 Dec 2026).

**Contracts with a probability** (core part 14c, R-0241). A part with random noise
(:class:`~ddma.core.StochasticSystem`) promises: "from every allowed start, I keep my contract
step by step up to step ``horizon`` with probability at least ``probability``, whatever I receive,
even if what I receive reacts to everything that happened before". The probability is for the whole
run, not for one step. The conditions of compatibility are the same as without probabilities, and
then all parts together keep their promises with the probability of
:func:`~ddma.core.joint_probability`: the product of the parts' numbers when their noise is
independent, one minus the sum of the failure probabilities when they may share noise. A part must
be proven against signals that react: testing it with recorded signals proves nothing about the
network (the coin that comes back, R-0241).

Not covered here: continuous time (refused; the circular argument needs extra conditions, see
:mod:`ddma.methods.continuous_contracts`, ``saoud2021assume``), promises without a time limit
("some day", refused by :class:`~ddma.core.Promise`), promises that hold again after a neighbour's
fault.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry.sets import Box
from ..guarantee.guarantees import Assumption, Citation, Guarantee
from ..system.noise import clopper_pearson
from ..system.timedomain import DiscreteTime, Uncertainty
from . import _timed_contracts as _timed
from .joint_probability import joint_probability
from .promises import Promise, Region, as_promise

__all__ = [
    "Contract",
    "ContractCheck",
    "ContractReport",
    "ContractsKept",
    "KeptEstimate",
    "check_compatibility",
    "check_component",
    "check_contracts",
    "estimate_contracts",
    "falsify_contracts",
]

_TOL = 1e-12


def _box(S, what: str) -> Box:
    if isinstance(S, Box):
        return S
    lo, hi = getattr(S, "lo", None), getattr(S, "hi", None)
    if lo is not None and hi is not None:
        return Box(lo, hi)
    hull = getattr(S, "box_hull", None)
    if callable(hull):
        raise TypeError(f"{what} must be a box, got {type(S).__name__} (its hull is not exact)")
    raise TypeError(f"{what} must be a box, got {type(S).__name__}")


def _inside(lo, hi, B: Box) -> bool:
    return bool(np.all(lo >= B.lo - _TOL) and np.all(hi <= B.hi + _TOL))


def _plain(b):
    if b is None:
        return None
    if isinstance(b, Promise):
        return b.to_dict()
    if isinstance(b, dict):
        return {str(k): _plain(v) for k, v in b.items()}
    return {"lo": b.lo.tolist(), "hi": b.hi.tolist()}


@dataclass(frozen=True, eq=False)
class Contract:
    """A contract of one component, read step by step (module docstring).

    - ``guarantee`` :math:`G_i`: a box of values of the signal the couplings read from the
      component (its output, or its state when the network reads states).
    - ``inputs``, ``disturbances``: the assumption :math:`A_i = A_i^u \\times A_i^w` on the
      input :math:`u_i` and the disturbance :math:`w_i` the component receives (boxes).
      None: the component's own input set (resp. the box hull of its disturbance support),
      so an assumption on one channel only is easy to state.
    - ``invariant`` :math:`I_i` (optional): a box of component states used as the
      certificate of :func:`check_component`; default: the states whose read signal lies in
      :math:`G_i` when the network reads states, else none (then only samples).
    - ``note``: free text, e.g. where the contract comes from.

    ``guarantee``, ``inputs`` and ``disturbances`` can each be a :class:`~ddma.core.Promise`
    (timetable, deadline, "back within") instead of a box. ``invariant`` is then a box, or a
    mapping from states of the guarantee's monitor to boxes of component states that the proof may
    use; it is rarely needed.

    ``probability`` and ``horizon`` are for a component with random noise: it keeps the contract up
    to step ``horizon`` (the signals :math:`z_i(0), \\dots, z_i(N)`) with at least this probability.
    None and None: surely, for ever.
    """

    guarantee: Any
    inputs: Any = None
    disturbances: Any = None
    invariant: Any = None
    note: str = ""
    probability: float | None = None
    horizon: int | None = None
    reading: str = field(default="step_by_step", init=False)

    def __post_init__(self):
        if self.probability is not None and not 0.0 <= self.probability <= 1.0:
            raise ValueError("a probability lies in [0, 1]")
        if self.horizon is not None:
            N = self.horizon
            if isinstance(N, bool) or N != int(N) or N < 0:
                raise ValueError("horizon must be a whole number of steps >= 0")
            object.__setattr__(self, "horizon", int(N))
        for k in ("guarantee", "inputs", "disturbances", "invariant"):
            v = getattr(self, k)
            if isinstance(v, Promise) and k != "invariant":
                continue
            if isinstance(v, Mapping) and k == "invariant":
                object.__setattr__(self, k, {int(s): _box(B, k) for s, B in v.items()})
            elif v is not None or k == "guarantee":
                object.__setattr__(self, k, _box(v, k))
        if isinstance(self.invariant, dict) and not self.timed:
            raise TypeError("a contract of boxes takes one box as its invariant")

    @property
    def timed(self) -> bool:
        """Whether the contract has a promise about a whole signal."""
        return any(isinstance(v, Promise) for v in (self.guarantee, self.inputs, self.disturbances))

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""

        d = _plain
        return {
            "type": "contract",
            "reading": self.reading,
            "guarantee": d(self.guarantee),
            "inputs": d(self.inputs),
            "disturbances": d(self.disturbances),
            "invariant": d(self.invariant),
            "note": self.note,
            **_chance(self.probability, self.horizon),
        }


def _chance(probability, horizon) -> dict:
    """The entries of the plain-data form that only a promise with a probability has."""
    if probability is None and horizon is None:
        return {}
    return {"probability": probability, "horizon": horizon}


@dataclass(frozen=True, eq=False)
class ContractsKept:
    """Claim: every run of the network whose external input stays in ``inputs`` and external
    disturbance in ``disturbances`` keeps each component's read signal in its contract's
    guarantee at every step, step by step (R-0079). With random components: with probability at
    least ``probability`` all of them do so up to step ``horizon``, for every outside, also one that
    reacts to the past (R-0241)."""

    names: tuple = ()
    inputs: Any = None
    disturbances: Any = None
    probability: float | None = None
    horizon: int | None = None
    kind: str = field(default="contracts_kept", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""

        d = _plain
        return {
            "kind": self.kind,
            "names": list(self.names),
            "inputs": d(self.inputs),
            "disturbances": d(self.disturbances),
            **_chance(self.probability, self.horizon),
        }


@dataclass(frozen=True, eq=False)
class ContractCheck:
    """Outcome of one check: ``holds`` (False once a violation is found), ``proven`` (True
    only for an exact or sound computation that found none), ``how`` (``"interval"``,
    ``"successor_box"``, ``"samples"``, ``"not decided: ..."``, ...), ``failures`` (plain-language
    lines, each with a witness when there is one)."""

    name: str
    what: str
    holds: bool
    proven: bool
    how: str
    failures: tuple = ()

    def __bool__(self) -> bool:
        return self.holds


@dataclass(frozen=True, eq=False)
class ContractReport:
    """All checks of a network's contracts; ``guarantee`` is set when every check is
    proven (otherwise None: the composition rule does not apply). For a network with random
    components, ``probability`` is what is then proven for all promises together up to step
    ``horizon`` (None: for ever)."""

    compatibility: tuple
    components: tuple
    guarantee: Any = None
    probability: float | None = None
    horizon: int | None = None

    @property
    def holds(self) -> bool:
        """No check found a violation."""
        return all(c.holds for c in self.compatibility + self.components)

    @property
    def proven(self) -> bool:
        """Every check is proven, so the composition rule applies."""
        return all(c.proven for c in self.compatibility + self.components)

    def failures(self) -> tuple:
        """Every failure line of every check."""
        return tuple(f for c in self.compatibility + self.components for f in c.failures)

    def __bool__(self) -> bool:
        return self.proven


# --------------------------------------------------------------------------- helpers


def _is_random(comp) -> bool:
    return callable(getattr(comp, "sample_step", None)) and hasattr(comp, "n_noise")


def _contracts_of(net, contracts) -> tuple:
    contracts = net.contracts if contracts is None else contracts
    if contracts is None:
        raise ValueError("no contracts given (pass contracts= or set them on the network)")
    if isinstance(contracts, dict):
        contracts = {str(k): v for k, v in contracts.items()}
        unknown = set(contracts) - set(net.names)
        if unknown:
            raise ValueError(f"contracts for unknown components {sorted(unknown)}")
        out = tuple(contracts.get(nm) for nm in net.names)
    else:
        out = tuple(contracts)
        if len(out) != len(net.components):
            raise ValueError("give one contract per component (None for none)")
    for c in out:
        if c is not None and not isinstance(c, Contract):
            raise TypeError("contracts must be Contract records (or None)")
    return out


def _require_dt(net) -> None:
    if not isinstance(net.system.time, DiscreteTime):
        raise NotImplementedError(
            "ddma.core.check_contracts composes contracts in discrete time only; for "
            "continuous time use ddma.methods.continuous_contracts (Saoud, Girard and Fribourg "
            "2021)"
        )
    net.require_plain("the check of contracts")


def _own_inputs(comp) -> Box:
    return _support_box(comp.input_space, "the component's input set")


def _own_disturbances(comp):
    n_w = int(comp.n_w)
    if n_w == 0:
        return Box(np.zeros(0), np.zeros(0))
    sup = getattr(comp, "disturbance", None)
    if sup is None:
        return Box(np.full(n_w, -np.inf), np.full(n_w, np.inf))
    return _support_box(sup, "the component's disturbance set")


def _support_box(S, what: str) -> Box:
    """The box of a set or of an :class:`~ddma.core.Uncertainty`'s support (box hull for a
    set that is not a box: a sound over-approximation, used only where larger is safe)."""
    if isinstance(S, Uncertainty):
        S = S.support
    if isinstance(S, Box):
        return S
    if getattr(S, "factors", None) is not None:
        return _as_box(S, what)
    hull = getattr(S, "box_hull", None)
    return hull() if callable(hull) else _box(S, what)


def _assumed(comp, c: Contract | None) -> tuple[Box, Box]:
    U = _own_inputs(comp) if c is None or c.inputs is None else c.inputs
    W = _own_disturbances(comp) if c is None or c.disturbances is None else c.disturbances
    if U.dim != int(comp.n_u) or W.dim != int(comp.n_w):
        raise ValueError("an assumption has the wrong dimension for its component")
    return U, W


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _external(space, n: int, what: str) -> Box:
    if n == 0:
        return Box(np.zeros(0), np.zeros(0))
    if space is None:
        return _whole(n)
    if isinstance(space, Promise):
        if space.dim != n:
            raise ValueError(f"the promise on the external {what} needs dimension {n}")
        return space
    return _support_box(space, what)


def _affine_range(F_y, F_v, ylo, yhi, vlo, vhi) -> tuple[np.ndarray, np.ndarray]:
    """Exact range of :math:`F_y y + F_v v` over two boxes (vertex form, 0 * inf = 0)."""

    def part(F, lo, hi):
        if F.size == 0:
            return np.zeros(F.shape[0]), np.zeros(F.shape[0])
        with np.errstate(invalid="ignore"):
            a, b = F * lo, F * hi
        a = np.where(F == 0, 0.0, a)
        b = np.where(F == 0, 0.0, b)
        return np.minimum(a, b).sum(axis=1), np.maximum(a, b).sum(axis=1)

    l1, h1 = part(F_y, ylo, yhi)
    l2, h2 = part(F_v, vlo, vhi)
    return l1 + l2, h1 + h2


def _signal_box(net, contracts) -> Box:
    """The box :math:`G_1 \\times \\dots \\times G_N` of what the couplings read (a
    component without a contract guarantees nothing: the whole space)."""
    lo, hi = [], []
    for c, n in zip(contracts, _signal_dims(net)):
        G = _whole(n) if c is None else c.guarantee
        if G.dim != n:
            raise ValueError(f"a guarantee has dimension {G.dim}, the component's signal {n}")
        lo.append(G.lo)
        hi.append(G.hi)
    return Box(np.concatenate(lo), np.concatenate(hi))


def _signal_dims(net) -> tuple:
    """Per component, the size of the signal the couplings read from it."""
    if net.reads == "state":
        return tuple(int(c.n_x) for c in net.components)
    return tuple(
        int(np.asarray(c.output(np.zeros((1, int(c.n_x)))), dtype=float).size)
        for c in net.components
    )


def _as_box(S, what: str) -> Box:
    """A box, or a product of boxes as one box."""
    fs = getattr(S, "factors", None)
    if fs is not None:
        bs = [_as_box(f, what) for f in fs]
        return Box(np.concatenate([b.lo for b in bs]), np.concatenate([b.hi for b in bs]))
    return _box(S, what)


def _sample_box(B: Box, rng, n: int) -> np.ndarray:
    lo = np.where(np.isfinite(B.lo), B.lo, np.where(np.isfinite(B.hi), B.hi - 1e3, -1e3))
    hi = np.where(np.isfinite(B.hi), B.hi, lo + 2e3)
    pts = rng.uniform(lo, hi, size=(n, B.dim))
    # the corners carry the extremes of monotone and affine maps: always include some
    k = min(n, 2 ** min(B.dim, 8))
    corners = rng.integers(0, 2, size=(k, B.dim)).astype(bool)
    pts[:k] = np.where(corners, hi, lo)
    return pts


# --------------------------------------------------------------------------- checks


def check_compatibility(
    net, contracts=None, *, inputs=None, disturbances=None, samples: int = 2000, seed: int = 0
) -> tuple:
    """Condition (C) of the module docstring, per coupling: every value the couplings can
    produce from signals inside the guarantees and external signals inside ``inputs`` (the
    assumed :math:`U_e`; default the network's external input set) and ``disturbances``
    (default the external disturbance support) lies in each component's assumption.

    Returns two :class:`ContractCheck` (input coupling, disturbance coupling). A
    :class:`~ddma.core.LinearCoupling` is checked exactly by interval arithmetic; any other
    coupling on ``samples`` points (corners included), which can only find violations.
    With a :class:`~ddma.core.Promise` in a contract or outside, the condition is about histories
    (module docstring) and the monitors of the promises are run side by side (R-0239, item 2).
    """
    from .interconnection import LinearCoupling

    _require_dt(net)
    cs = _contracts_of(net, contracts)
    s = net.sizes
    Ue = _external(net.system.input_space if inputs is None else inputs, s["n_v"], "inputs")
    We = _external(
        (getattr(net.system, "uncertainty", None) or net.system.disturbance)
        if disturbances is None
        else disturbances,
        s["n_d"],
        "disturbances",
    )
    assumed = [_assumed(c, k) for c, k in zip(net.components, cs)]
    if isinstance(Ue, Promise) or isinstance(We, Promise) or any(c and c.timed for c in cs):
        return _timed_compatibility(net, cs, assumed, (Ue, We), samples, seed)
    Y = _signal_box(net, cs)
    out = []
    for what, coupling, ext, idx in (
        ("inputs", net.input_coupling, Ue, 0),
        ("disturbances", net.disturbance_coupling, We, 1),
    ):
        A_lo = np.concatenate([a[idx].lo for a in assumed])
        A_hi = np.concatenate([a[idx].hi for a in assumed])
        sizes = s["n_u"] if idx == 0 else s["n_w"]
        ends = np.cumsum([0] + list(sizes))
        if A_lo.size == 0:
            out.append(ContractCheck("network", f"compatibility ({what})", True, True, "empty"))
            continue
        if isinstance(coupling, LinearCoupling):
            lo, hi = _affine_range(
                np.asarray(coupling.F_y), np.asarray(coupling.F_v), Y.lo, Y.hi, ext.lo, ext.hi
            )
            how, proven = "interval", True
            bad = np.flatnonzero((lo < A_lo - _TOL) | (hi > A_hi + _TOL))
            fails = []
            for j in bad:
                i = int(np.searchsorted(ends, j, side="right") - 1)
                fails.append(
                    f"component {net.names[i]!r}, {what[:-1]} coordinate {j - ends[i]}: the "
                    f"coupling can send values in [{lo[j]:.6g}, {hi[j]:.6g}], the contract "
                    f"assumes [{A_lo[j]:.6g}, {A_hi[j]:.6g}]"
                )
        else:
            rng = np.random.default_rng(seed)
            ys, es = _sample_box(Y, rng, samples), _sample_box(ext, rng, samples)
            vals = np.asarray(coupling(ys, es), dtype=float).reshape(samples, -1)
            viol = (vals < A_lo - _TOL) | (vals > A_hi + _TOL)
            how, proven = "samples", False
            fails = []
            for j in np.flatnonzero(viol.any(axis=0)):
                r = int(np.flatnonzero(viol[:, j])[0])
                i = int(np.searchsorted(ends, j, side="right") - 1)
                fails.append(
                    f"component {net.names[i]!r}, {what[:-1]} coordinate {j - ends[i]}: at "
                    f"signals {ys[r].tolist()} and external {es[r].tolist()} the coupling "
                    f"sends {vals[r, j]:.6g}, outside [{A_lo[j]:.6g}, {A_hi[j]:.6g}]"
                )
        out.append(
            ContractCheck(
                "network",
                f"compatibility ({what})",
                not fails,
                proven and not fails,
                how,
                tuple(fails),
            )
        )
    return tuple(out)


def _timed_compatibility(net, cs, assumed, external, samples, seed) -> tuple:
    """:func:`check_compatibility` with promises about whole signals (R-0239, item 2)."""
    from .interconnection import LinearCoupling

    dims = _signal_dims(net)
    shown = [
        as_promise(_whole(n) if c is None else c.guarantee) for c, n in zip(cs, dims, strict=True)
    ]
    for P, n in zip(shown, dims):
        if P.dim != n:
            raise ValueError(f"a guarantee has dimension {P.dim}, the component's signal {n}")
    signals = [*shown, *(as_promise(E) for E in external if E.dim)]
    ends = np.cumsum([0, *dims])
    rng = np.random.default_rng(seed)
    out = []
    for idx, (what, coupling) in enumerate(
        (("inputs", net.input_coupling), ("disturbances", net.disturbance_coupling))
    ):
        rows = np.cumsum([0, *net.sizes["n_u" if idx == 0 else "n_w"]])
        outside, name = as_promise(external[idx]) if external[idx].dim else None, "compatibility"
        fails, open_ = [], []
        if not isinstance(coupling, LinearCoupling):
            fails = _sampled_histories(
                net, coupling, shown, outside, assumed, idx, rows, samples, rng
            )
            how = "samples"
            open_ = [how]
        else:
            how = "monitors of the promises"
            Fy, Fv = np.asarray(coupling.F_y), np.asarray(coupling.F_v)
            for i, nm in enumerate(net.names):
                r = slice(rows[i], rows[i + 1])
                if rows[i] == rows[i + 1]:
                    continue
                heard = [
                    (Fy[r, ends[j] : ends[j + 1]], P)
                    for j, P in enumerate(shown)
                    if np.any(Fy[r, ends[j] : ends[j + 1]])
                ]
                if outside is not None and np.any(Fv[r]):
                    heard.append((Fv[r], outside))
                ok, text = _timed.compatible(
                    as_promise(assumed[i][idx]), heard, rng, samples, signals
                )
                if ok is False:
                    fails.append(f"component {nm!r}, {what}: {text}")
                elif ok is None:
                    open_.append(f"component {nm!r}, {what}: {text}")
            if open_:
                how = "not decided: " + "; ".join(open_)
        proven = not fails and not open_
        out.append(
            ContractCheck("network", f"{name} ({what})", not fails, proven, how, tuple(fails))
        )
    return tuple(out)


def _sampled_histories(net, coupling, shown, outside, assumed, idx, rows, samples, rng) -> list:
    """Random histories that keep all promises, and the first step at which an assumption breaks
    (for couplings that are not linear)."""
    A = [as_promise(a[idx]) for a in assumed]
    signals = [*shown, *([] if outside is None else [outside])]
    states = [np.full(samples, P.initial) for P in signals]
    mine = [np.full(samples, P.initial) for P in A]
    alive = np.ones(samples, bool)
    for k in range(min(max(P.n_states for P in [*signals, *A]), 200) + 10):
        drawn = [_timed.draw(P, st, rng) for P, st in zip(signals, states)]
        states = [d[1] for d in drawn]
        alive &= np.all([st >= 0 for st in states], axis=0)
        y = np.hstack([d[0] for d in drawn[: len(shown)]])
        e = np.zeros((samples, 0)) if outside is None else drawn[-1][0]
        got = np.asarray(coupling(y, e), dtype=float).reshape(samples, -1)
        for i, P in enumerate(A):
            if rows[i] == rows[i + 1]:
                continue
            before, mine[i] = mine[i], P.read(mine[i], got[:, rows[i] : rows[i + 1]])
            bad = np.flatnonzero(alive & (before >= 0) & (mine[i] < 0))
            if bad.size:
                v = np.round(got[bad[0], rows[i] : rows[i + 1]], 6).tolist()
                return [
                    f"component {net.names[i]!r}: a history that keeps every promise sends {v} at "
                    f"step {k}, which the assumption does not allow ({P.text})"
                ]
    return []


def _linear_output(comp) -> bool:
    """The component's output map is :math:`y = C x` (a LinearSystem with its own C)."""
    from ..system.statespace import LinearSystem
    from ..system.systems import identity_output

    if not isinstance(comp, LinearSystem):
        return False
    om = comp.output_map
    return om is None or om is identity_output or type(om).__name__ == "_LinearOutput"


def _network_initial_parts(net) -> tuple:
    """Per component, a box containing its part of the network's initial set."""
    init = net.system.initial
    fs = getattr(init, "factors", None)
    order = np.concatenate(net.state_index)
    sizes = [int(c.n_x) for c in net.components]
    if (  # the factors are the components
        fs is not None
        and [getattr(f, "dim", None) for f in fs] == sizes
        and np.array_equal(order, np.arange(len(order)))
    ):
        return tuple(_support_box(f, "the network's initial set") for f in fs)
    B = _support_box(net.system.state_space if init is None else init, "the initial set")
    if B.dim != len(order):
        raise ValueError(
            f"the network's initial set has dimension {B.dim}, its state has {len(order)}"
        )
    return tuple(Box(B.lo[s], B.hi[s]) for s in net.state_index)


def _own_first_states(net) -> tuple:
    """Per component its own set of first states, where the network starts in it and the component
    proves its contract itself (``certify_contract``), else None. Such a set need not be a box."""
    fs = getattr(net.system.initial, "factors", None) or ()
    order = np.concatenate(net.state_index)
    if len(fs) != len(net.components) or not np.array_equal(order, np.arange(len(order))):
        return (None,) * len(net.components)
    return tuple(
        getattr(c, "initial", None)
        if callable(getattr(c, "certify_contract", None)) and fs[i] is getattr(c, "initial", None)
        else None
        for i, c in enumerate(net.components)
    )


def _initial_box(comp, given):
    if given is not None:
        return _box(given, "initial")
    init = getattr(comp, "initial", None)
    init = comp.state_space if init is None else init
    return _as_box(init, "the component's initial set")


def _with_disturbance(comp, W: Box):
    """The component with its disturbance set replaced by ``W`` (for its successor box)."""
    if int(comp.n_w) == 0:
        return comp
    try:
        return dataclasses.replace(comp, disturbance=W)
    except (TypeError, ValueError):
        own = _own_disturbances(comp)
        if _inside(W.lo, W.hi, own):
            return comp  # the own set is larger: still a sound over-approximation
        raise TypeError(
            "cannot use the assumed disturbances with this component (no replace() and the "
            "assumption is larger than its own disturbance set)"
        ) from None


def check_component(
    comp,
    contract: Contract,
    *,
    reads: str = "output",
    initial=None,
    name: str = "",
    samples: int = 2000,
    seed: int = 0,
) -> ContractCheck:
    """Whether ``comp`` satisfies ``contract`` step by step, through the invariant-set
    certificate of R-0079 (item 3): :math:`X_{0} \\subseteq I`, :math:`H(I) \\subseteq G`,
    and :math:`F(I, A) \\subseteq I`.

    :math:`I` is ``contract.invariant`` (default: :math:`G` itself when ``reads="state"``).
    ``initial``: the initial set to use (default: the component's own, or its state set).
    The step is proven with ``comp.successor_box`` over the boxes :math:`I \\times A^u` and
    the assumed disturbance box; without it, or without an invariant, the contract is only
    tested on ``samples`` one-step draws (never proven). A local controller is part of the
    component (pass the closed loop).

    With a :class:`~ddma.core.Promise` in the contract the certificate has one list of boxes per
    combination of monitor states (R-0239, item 3); it is searched, and ``contract.invariant``
    can help. A component can also bring its own proof: a method
    ``certify_contract(contract, *, reads, initial, name)`` that returns a proven
    :class:`ContractCheck` or None is asked first (parts with a controller from
    :mod:`ddma.methods.promise_control` have one).
    """
    if not isinstance(getattr(comp, "time", None), DiscreteTime):
        raise NotImplementedError("contracts are checked in discrete time only")
    if reads not in ("output", "state"):
        raise ValueError('reads must be "output" or "state"')
    own = getattr(comp, "certify_contract", None)
    if callable(own):
        done = own(contract, reads=reads, initial=initial, name=name)
        if done is not None:
            return done
    if _is_random(comp):
        why = (
            "the component is random: its contract needs a probability and a horizon"
            if contract.probability is None
            else "no proof for this random component; build its controller, and the proof with it, "
            "with ddma.methods.random_promise_control"
        )
        return ContractCheck(name, "component", True, False, f"not decided: {why}")
    G = contract.guarantee
    U, W = _assumed(comp, contract)
    if contract.timed:
        X0 = _initial_box(comp, initial)
        return _timed_component(comp, contract, reads, X0, U, W, name, samples, seed)
    inv = contract.invariant
    if inv is None and reads == "state":
        inv = G
    X0 = _initial_box(comp, initial)
    fails = []
    proven = True
    if inv is None:
        return _sampled_component(comp, contract, reads, X0, U, W, name, samples, seed)
    if inv.dim != int(comp.n_x):
        raise ValueError("the invariant must be a box of component states")
    # (1) initial states inside inv
    if not _inside(X0.lo, X0.hi, inv):
        fails.append(
            f"initial set [{X0.lo.tolist()}, {X0.hi.tolist()}] is not inside the invariant "
            f"[{inv.lo.tolist()}, {inv.hi.tolist()}] (the guarantee must hold at step 0)"
        )
    # (2) read signal of inv inside G
    if reads == "state":
        hl, hh, how_h = inv.lo, inv.hi, "exact"
    else:
        C, D = getattr(comp, "C", None), getattr(comp, "D", None)
        if C is not None and D is not None and not np.any(D) and _linear_output(comp):
            Cm = np.asarray(C, dtype=float)
            hl, hh = _affine_range(
                Cm, np.zeros((Cm.shape[0], 0)), inv.lo, inv.hi, np.zeros(0), np.zeros(0)
            )
            how_h = "exact"
        else:
            rng = np.random.default_rng(seed)
            pts = _sample_box(inv, rng, samples)
            ys = np.asarray(comp.output(pts), dtype=float).reshape(samples, -1)
            hl, hh = ys.min(axis=0), ys.max(axis=0)
            how_h = "samples"
            proven = False
    if not _inside(hl, hh, G):
        fails.append(
            f"read signal over the invariant ranges over [{np.round(hl, 6).tolist()}, "
            f"{np.round(hh, 6).tolist()}], outside the guarantee [{G.lo.tolist()}, {G.hi.tolist()}]"
        )
    # (3) one step from inv under the assumption stays in inv
    sb = getattr(comp, "successor_box", None)
    if callable(sb):
        sys_w = _with_disturbance(comp, W)
        lo, hi = sys_w.successor_box(inv.lo, inv.hi, U.lo, U.hi)
        lo, hi = np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1)
        how = "successor_box" if how_h == "exact" else "successor_box + samples"
        if not _inside(lo, hi, inv):
            fails.append(
                f"one step from the invariant under the assumption reaches "
                f"[{np.round(lo, 6).tolist()}, {np.round(hi, 6).tolist()}], not inside "
                f"[{inv.lo.tolist()}, {inv.hi.tolist()}]"
            )
    else:
        rng = np.random.default_rng(seed)
        xs, us, ws = (
            _sample_box(inv, rng, samples),
            _sample_box(U, rng, samples),
            _sample_box(W, rng, samples),
        )
        nx = np.asarray(comp.step(xs, us, ws), dtype=float).reshape(samples, -1)
        out = ~np.all((nx >= inv.lo - _TOL) & (nx <= inv.hi + _TOL), axis=1)
        if out.any():
            r = int(np.flatnonzero(out)[0])
            fails.append(
                f"from state {xs[r].tolist()} with input {us[r].tolist()} and disturbance "
                f"{ws[r].tolist()} the next state {nx[r].tolist()} leaves the invariant"
            )
        how, proven = "samples", False
    return ContractCheck(name, "component", not fails, proven and not fails, how, tuple(fails))


def _timed_component(comp, contract, reads, X0, U, W, name, samples, seed) -> ContractCheck:
    """:func:`check_component` with promises about whole signals (R-0239, item 3)."""
    G = as_promise(contract.guarantee)
    received = _timed.received_promises(U, W)
    rng = np.random.default_rng(seed)
    found = _timed.break_component(comp, reads, G, received, _sample_box(X0, rng, samples), rng)
    if found is not None:
        line = (
            f"a sampled run with allowed received values breaks the guarantee at step {found[0]}: "
            f"signal {found[1]} ({G.text})"
        )
        return ContractCheck(name, "component", False, False, "samples", (line,))
    C, D = getattr(comp, "C", None), getattr(comp, "D", None)
    linear = C is not None and (D is None or not np.any(D)) and _linear_output(comp)
    if not callable(getattr(comp, "successor_box", None)):
        why = "the component has no successor boxes"
    elif reads != "state" and not linear:
        why = "the component's output is not linear"
    else:

        def read(B):
            if reads == "state":
                return Region.of(B), True
            lo, hi = _affine_range(
                np.asarray(C, dtype=float),
                np.zeros((G.dim, 0)),
                B.lo,
                B.hi,
                np.zeros(0),
                np.zeros(0),
            )
            return Region.of(Box(lo, hi)), False

        def step(B, u, w):
            return _with_disturbance(comp, w).successor_box(B.lo, B.hi, u.lo, u.hi)

        why = _timed.prove_component(step, read, G, received, X0, contract.invariant, reads)
        if why is None:
            return ContractCheck(name, "component", True, True, "boxes per monitor state")
    return ContractCheck(name, "component", True, False, f"not decided: {why}")


def _sampled_component(comp, contract, reads, X0, U, W, name, samples, seed) -> ContractCheck:
    """No invariant: test short runs from the initial set with received values in A."""
    rng = np.random.default_rng(seed)
    G = contract.guarantee
    xs = _sample_box(X0, rng, samples)
    fails = []
    for k in range(10):
        z = (
            xs
            if reads == "state"
            else np.asarray(comp.output(xs), dtype=float).reshape(samples, -1)
        )
        bad = ~np.all((z >= G.lo - _TOL) & (z <= G.hi + _TOL), axis=1)
        if bad.any():
            r = int(np.flatnonzero(bad)[0])
            fails.append(f"a sampled run leaves the guarantee at step {k}: signal {z[r].tolist()}")
            break
        xs = np.asarray(
            comp.step(xs, _sample_box(U, rng, samples), _sample_box(W, rng, samples)), dtype=float
        ).reshape(samples, -1)
    return ContractCheck(
        name, "component", not fails, False, "samples (no invariant given)", tuple(fails)
    )


def check_contracts(
    net,
    contracts=None,
    *,
    inputs=None,
    disturbances=None,
    samples: int = 2000,
    seed: int = 0,
) -> ContractReport:
    """Check every component's contract and their compatibility (module docstring).

    ``contracts``: one :class:`Contract` per component (sequence, or dict by name; None for a
    component without one, which then guarantees nothing); default ``net.contracts``.
    ``inputs``, ``disturbances``: the external assumption :math:`E` (boxes; default the
    network's external sets). Each component is checked from its part of the network's
    initial set (the factor of a product, else the matching coordinates of its box hull; the
    whole state set when none is given), since the network's runs start there. When every
    check is proven the report carries a :class:`~ddma.core.Guarantee`
    with claim :class:`ContractsKept` (R-0079, published). With random components the claim has a
    probability and a time limit, also in ``report.probability`` and ``report.horizon`` (R-0241).
    """
    _require_dt(net)
    cs = _contracts_of(net, contracts)
    comp_checks = []
    inits = _network_initial_parts(net)
    own = _own_first_states(net)
    for comp, c, nm, init, mine in zip(net.components, cs, net.names, inits, own):
        if c is None:
            continue
        if mine is not None:  # the part may prove its promise from its own first states, box or not
            done = comp.certify_contract(c, reads=net.reads, initial=None, name=nm)
            if done is not None:
                comp_checks.append(done)
                continue
        comp_checks.append(
            check_component(
                comp, c, reads=net.reads, initial=init, name=nm, samples=samples, seed=seed
            )
        )
    compat = check_compatibility(
        net, cs, inputs=inputs, disturbances=disturbances, samples=samples, seed=seed
    )
    report = ContractReport(tuple(compat), tuple(comp_checks))
    if not report.proven:
        return report
    s = net.sizes
    Ue = _external(net.system.input_space if inputs is None else inputs, s["n_v"], "inputs")
    We = _external(
        (getattr(net.system, "uncertainty", None) or net.system.disturbance)
        if disturbances is None
        else disturbances,
        s["n_d"],
        "disturbances",
    )
    names = tuple(nm for nm, c in zip(net.names, cs) if c is not None)
    if isinstance(Ue, Promise) or isinstance(We, Promise) or any(c and c.timed for c in cs):
        g = _timed_guarantee(names, Ue, We, comp_checks)
    else:
        g = _box_guarantee(names, Ue, We)
    if net.noise_groups is None:
        return dataclasses.replace(report, guarantee=g)
    return _with_probability(net, cs, report, g)


def _box_guarantee(names, Ue, We) -> Guarantee:
    """The guarantee of compatible contracts made of boxes (R-0079)."""
    return Guarantee(
        ContractsKept(names, Ue, We),
        assumptions=(
            Assumption(
                "environment",
                "external input in E_u and external disturbance in E_w at every step "
                "(not checked by ddma)",
                parameters={"inputs": Ue, "disturbances": We},
            ),
        ),
        sources=(Citation("saoud2018composition", "Def. 5, Thm. 1, Thm. 2 (strong satisfaction)"),),
        results=("R-0079",),
        note=(
            "step-by-step reading; components certified by invariant boxes, compatibility by "
            "interval arithmetic; floating-point rounding not directed"
        ),
    )


def _with_probability(net, cs, report: ContractReport, sure: Guarantee) -> ContractReport:
    """The report of a network with random components (R-0241): the parts' probabilities combined
    by the groups of parts that may share noise. ``sure``: the guarantee without randomness."""
    random = [_is_random(comp) and c is not None for comp, c in zip(net.components, cs)]
    p = [c.probability if z else 1.0 for c, z in zip(cs, random)]
    limits = [c.horizon for c, z in zip(cs, random) if z and c.horizon is not None]
    N = min(limits) if limits else None
    total = joint_probability(p, net.noise_groups)
    assumptions = [
        Assumption(
            "noise",
            "the noise of a step is independent of the past, of the outside signals of that step "
            "and between the groups of components (not checked by ddma)",
            parameters={"groups": [[net.names[i] for i in g] for g in net.noise_groups]},
        )
    ]
    if not net.noise_checked:
        assumptions.append(
            Assumption(
                "own_noise",
                "in the joint noise every component has the law that it has alone (not checked)",
            )
        )
    g = dataclasses.replace(
        sure,
        claim=dataclasses.replace(sure.claim, probability=total, horizon=N),
        assumptions=(*sure.assumptions, *assumptions),
        sources=(
            Citation("lavaei2023compositional", "Thm. 3.3 (product, independent noise)"),
            Citation("kazemi2024assume", "Thm. 10 (neighbours inside their promises)"),
            Citation("vin2025scenicprover", "Thm. 4(1) (sum of the failures, shared noise)"),
            *sure.sources,
        ),
        results=("R-0241", *sure.results),
        note="probability of the whole run, not of one step; groups that share noise: sum of "
        "the failure probabilities; proof for parts in a circle in R-0241; " + sure.note,
    )
    return dataclasses.replace(report, guarantee=g, probability=total, horizon=N)


def _timed_guarantee(names, Ue, We, checks) -> Guarantee:
    """The guarantee of compatible contracts with promises about whole signals (R-0239)."""
    return Guarantee(
        ContractsKept(names, Ue, We),
        assumptions=(
            Assumption(
                "environment",
                "the external input and the external disturbance keep the promises E_u and E_w "
                "(not checked by ddma)",
                parameters={"inputs": Ue, "disturbances": We},
            ),
        ),
        sources=(
            Citation("abadi1995conjoining", "Thm. 3 (Composition Theorem), safety properties"),
            Citation("saoud2018composition", "Def. 5, Thm. 1, Thm. 2 (strong satisfaction)"),
        ),
        results=("R-0239",),
        note=(
            "step-by-step reading on histories; parts proven by "
            + ", ".join(sorted({c.how for c in checks}))
            + "; floating-point rounding not directed"
        ),
    )


def _watch(net, cs, inputs, disturbances, steps: int, runs: int, rng):
    """Simulates random runs and yields, per step and component with a contract, ``(step,
    component number, runs whose signal is outside the guarantee, signals)``."""
    s = net.sizes
    Ue = _external(net.system.input_space if inputs is None else inputs, s["n_v"], "inputs")
    We = _external(
        (getattr(net.system, "uncertainty", None) or net.system.disturbance)
        if disturbances is None
        else disturbances,
        s["n_d"],
        "disturbances",
    )
    parts = _network_initial_parts(net)
    X0 = Box(net.join([p.lo for p in parts]), net.join([p.hi for p in parts]))
    x = _sample_box(X0, rng, runs)
    for S, at in zip(_own_first_states(net), net.state_index):
        if S is not None and not isinstance(S, Box) and callable(getattr(S, "sample", None)):
            x[:, at] = S.sample(rng, runs)
    ends = np.cumsum([0] + list(_signal_dims(net)))
    from .interconnection import _signals

    alive = np.ones(runs, bool)
    shown = [
        np.full(runs, c.guarantee.initial) if c and isinstance(c.guarantee, Promise) else None
        for c in cs
    ]
    outside = [np.full(runs, E.initial) if isinstance(E, Promise) else None for E in (Ue, We)]

    def external(E, j):
        if not isinstance(E, Promise):
            return _sample_box(E, rng, runs) if E.dim else np.zeros((runs, 0))
        values, outside[j] = _timed.draw(E, outside[j], rng)
        return values

    for k in range(steps + 1):
        z = _signals(net, x)
        for i, c in enumerate(cs):
            if c is None:
                continue
            zi = z[:, ends[i] : ends[i + 1]]
            if shown[i] is not None:
                shown[i] = c.guarantee.read(shown[i], zi)
                bad = alive & (shown[i] < 0)
            else:
                G = c.guarantee
                bad = alive & ~np.all((zi >= G.lo - _TOL) & (zi <= G.hi + _TOL), axis=1)
            yield k, i, bad, zi
        if k == steps:
            break
        v, d = external(Ue, 0), external(We, 1)
        for st in outside:  # a run whose outside has no allowed value left proves nothing more
            alive &= True if st is None else st >= 0
        if _is_random(net.system):
            x = net.system.sample_step(rng, x, v, d)
        else:
            x = np.asarray(net.system.step(x, v, d), dtype=float).reshape(runs, -1)


def falsify_contracts(
    net,
    contracts=None,
    *,
    inputs=None,
    disturbances=None,
    steps: int = 50,
    runs: int = 200,
    seed: int = 0,
):
    """Simulate ``runs`` network runs of ``steps`` steps from the network's initial set,
    external signals drawn uniformly in the external assumption, and return the first
    violation found as ``(run, step, component name, signal)``, or None. A test of the
    conclusion of the composition rule, never a proof. A network with random components may break
    a promise now and then: use :func:`estimate_contracts` for it."""
    _require_dt(net)
    if _is_random(net.system):
        raise TypeError(
            "one broken promise does not contradict a probability: use estimate_contracts"
        )
    cs = _contracts_of(net, contracts)
    rng = np.random.default_rng(seed)
    for k, i, bad, zi in _watch(net, cs, inputs, disturbances, steps, runs, rng):
        if bad.any():
            r = int(np.flatnonzero(bad)[0])
            return (r, k, net.names[i], zi[r].tolist())
    return None


@dataclass(frozen=True)
class KeptEstimate:
    """How often all promises were kept in ``runs`` simulated runs: ``frequency``, and the
    Clopper-Pearson interval ``[lo, hi]`` that contains the true probability, for outside signals
    drawn in this way, with confidence ``1 - beta``. ``parts``: the frequency per component."""

    frequency: float
    lo: float
    hi: float
    beta: float
    runs: int
    parts: dict

    def contradicts(self, probability: float) -> bool:
        """The simulation speaks against "at least ``probability``" (with confidence
        ``1 - beta``)."""
        return self.hi < probability


def estimate_contracts(
    net,
    contracts=None,
    *,
    inputs=None,
    disturbances=None,
    steps: int | None = None,
    runs: int = 2000,
    seed: int = 0,
    beta: float = 1e-3,
) -> KeptEstimate:
    """How often a network with random components keeps all its promises in simulation, up to
    ``steps`` (default: the shortest horizon of the contracts). Start states and outside signals are
    drawn at random and do not react, so the number is usually above the proven one; a proven number
    above ``hi`` (for no more steps than its horizon) would show a mistake, with the confidence of
    the interval. A test, never a proof."""
    _require_dt(net)
    cs = _contracts_of(net, contracts)
    if steps is None:
        limits = [c.horizon for c in cs if c is not None and c.horizon is not None]
        if not limits:
            raise ValueError("give steps: no contract has a horizon")
        steps = min(limits)
    broken = np.zeros((len(cs), int(runs)), bool)
    rng = np.random.default_rng(seed)
    for _, i, bad, _ in _watch(net, cs, inputs, disturbances, int(steps), int(runs), rng):
        broken[i] |= bad
    kept = int(np.sum(~broken.any(axis=0)))
    lo, hi = clopper_pearson(kept, int(runs), beta)
    parts = {nm: float(np.mean(~broken[i])) for i, nm in enumerate(net.names) if cs[i] is not None}
    return KeptEstimate(kept / runs, float(lo), float(hi), float(beta), int(runs), parts)
