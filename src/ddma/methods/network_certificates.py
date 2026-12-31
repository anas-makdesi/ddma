"""One certificate per part of a network, joined by contracts (R-0331).

A network has parts :math:`x_i^+ = f_i(x_i, u_i, w_i)`, and :math:`w_i` is made of what part
:math:`i` reads from its neighbours and of outside signals. Each part gets its own function
:math:`V_i` and its own level :math:`\\ell_i`. The set :math:`S_i = \\{V_i \\le \\ell_i\\}` is what
the part promises:

1. the *promise* :math:`G_i` is the box of values the others can read from part :math:`i` while
   :math:`x_i \\in S_i`;
2. the *assumption* :math:`A_i` is the box of all :math:`w_i` that the coupling can make from the
   neighbours' promises and the outside;
3. :func:`~ddma.core.check_certificate` proves for each part alone that :math:`S_i` is never left
   for every :math:`w_i \\in A_i`.

Then no part ever leaves its set in the network. This is the composition rule of contracts
(`saoud2018composition`, Thm. 2; R-0079), with a set :math:`\\{V_i \\le \\ell_i\\}` of any shape as
the invariant of a part; :func:`ddma.core.check_contracts` applies it. That a network of robust
invariant sets is kept when every part keeps what its neighbours assume is also
`chen2021safety`, Thm. 2. The functions may be of different kinds: an ellipsoid for one part, a set
of boxes or a polynomial for the next. The dynamics of every part must be known, up to signals from
known sets; a model error is wired as an outside signal.

Example. :math:`x_1^+ = 0.5 x_1 + 0.25 x_2 + d_1`, the same for :math:`x_2`, and
:math:`|d_i| \\le 1`. With :math:`V_i = x_i^2` and the level 16 each part promises
:math:`|x_i| \\le 4`. Part 1 then receives at most :math:`0.25 \\cdot 4 + 1 = 2` and reaches at most
:math:`0.5 \\cdot 4 + 2 = 4`: kept. With :math:`|x_i| \\le 3` it can reach 3.25: not kept.

- :func:`certify_network` proves given functions, for any network of discrete-time parts with a
  linear coupling;
- :func:`find_certificates` looks for ellipsoids and linear feedbacks of a linear network, with
  small semidefinite programs, each for one part
  (:func:`~ddma.methods.invariant_ellipsoids.largest_ellipsoid`).

A search that fails says nothing about the network.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import (
    AffineFeedback,
    Box,
    Certificate,
    CertificateNotProven,
    CertificateProblem,
    Citation,
    Contract,
    ContractCheck,
    Decrease,
    DiscreteTimeSystem,
    Ellipsoid,
    Evidence,
    Guarantee,
    LinearCoupling,
    LinearSystem,
    Network,
    Polytope,
    Quadratic,
    barrier_decrease,
    check_certificate,
    interconnect,
)
from ..core.geometry.polytope import as_polytope
from .invariant_ellipsoids import largest_ellipsoid

__all__ = [
    "CertifiedPart",
    "LevelSet",
    "NetworkCertificate",
    "PartFunction",
    "certify_network",
    "find_certificates",
]

CHEN = "chen2021safety"


@dataclass(frozen=True, eq=False)
class PartFunction:
    """What one part brings: the function ``V``, the ``level`` that is never crossed and the
    ``controller`` of its inputs (an :class:`~ddma.core.AffineFeedback`,
    :class:`~ddma.core.SomeInput`, ...; None for a part without inputs).

    ``decrease``: the inequality to prove; default the weakest one that keeps the level
    (:func:`~ddma.core.barrier_decrease`). ``options``: passed on to
    :func:`~ddma.core.check_certificate` (``rule``, ``tol``, ``evidence``, ...)."""

    V: Any
    level: float = 1.0
    controller: Any = None
    decrease: Decrease | None = None
    options: dict = dataclasses.field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class LevelSet:
    """The states of one part with :math:`V \\le` ``level`` in its state set, as a set of first
    states; ``hull`` is a box around it."""

    certificate: Certificate
    level: float
    hull: Box

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self.hull.dim

    def contains(self, x):
        """Per row (or for one point) whether it lies in the set."""
        return self.certificate.contains(x, self.level)

    def box_hull(self) -> Box:
        """The box around the set."""
        return self.hull

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` random points of the set: uniform in the box around it, a point outside is moved
        towards a point of the set."""
        lo, hi = self.hull.lo, self.hull.hi
        if not np.all(np.isfinite(np.r_[lo, hi])):
            raise ValueError("cannot draw from a set without bounds")
        known = np.vstack(
            [np.zeros(self.dim), (lo + hi) / 2, rng.uniform(lo, hi, (2000, self.dim))]
        )
        known = known[self.contains(known)]
        if not len(known):
            raise ValueError("no point of the set was found by drawing")
        X = rng.uniform(lo, hi, (n, self.dim))
        for _ in range(100):
            out = ~self.contains(X)
            if not out.any():
                return X
            X[out] = known[0] + rng.random((int(out.sum()), 1)) * (X[out] - known[0])
        X[~self.contains(X)] = known[0]
        return X

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "level_set",
            "V": self.certificate.V.to_dict() if hasattr(self.certificate.V, "to_dict") else None,
            "level": self.level,
            "hull": {"lo": self.hull.lo.tolist(), "hi": self.hull.hi.tolist()},
        }


@dataclass(frozen=True, kw_only=True)
class CertifiedPart(DiscreteTimeSystem):
    """A part with its controller inside and the proof of its promise. It has no input and receives
    :math:`w`. :func:`ddma.core.check_component` asks :meth:`certify_contract`."""

    certificate: Any = None
    level: float = 1.0
    contract: Any = None
    reads: str = "output"
    sealed: Any = None

    @classmethod
    def make(cls, certificate, level: float, contract: Contract, start, reads) -> CertifiedPart:
        """The closed loop of a part from the set ``start``; ``reads``: what the promise is
        about, the "output" or the "state"."""
        s, controller = certificate.problem.system, certificate.problem.controller

        def dynamics(X, U, W):
            u = np.zeros((len(X), 0)) if controller is None else controller.answer(X)
            return s.step(X, u, W)

        loop = cls(
            dynamics=dynamics,
            state_space=s.state_space,
            input_space=Box(np.zeros(0), np.zeros(0)),
            disturbance=s.disturbance,
            n_w=int(s.n_w),
            output_space=s.output_space,
            output_map=s.output,
            initial=start,
            time=s.time,
            name=getattr(s, "name", ""),
            certificate=certificate,
            level=level,
            contract=contract,
            reads=reads,
        )
        object.__setattr__(loop, "sealed", loop._parts())
        return loop

    def _parts(self) -> tuple:
        """What the proof is about; a copy with another step, set, output or level loses it."""
        return (
            self.dynamics, self.state_space, self.disturbance, self.output_map, self.time,
            self.measurement_noise, self.n_w, self.certificate, self.level, self.contract,
            self.reads,
        )  # fmt: skip

    def certify_contract(self, contract, *, reads, initial=None, name="") -> ContractCheck | None:
        """The proof of ``contract`` from the first states ``initial`` (None: the part's own), or
        None when it is not the contract the certificate was made for."""
        if self.sealed is None or any(a is not b for a, b in zip(self.sealed, self._parts())):
            return None
        if contract is not self.contract or reads != self.reads:
            return None
        S = self.initial if initial is None else initial
        how = f"certificate, rule {self.certificate.rule!r}"
        if isinstance(S, LevelSet):
            if S.certificate is not self.certificate or not S.level <= self.level:
                return None
        else:
            try:
                self.certificate.safety(level=self.level, start=S)
            except CertificateNotProven as e:
                return ContractCheck(name, "component", True, False, f"not decided: {e}")
        return ContractCheck(name, "component", True, True, how)


@dataclass(frozen=True, eq=False)
class NetworkCertificate:
    """The proven certificates of the parts and what they give together.

    ``certificates``, ``levels``: per part; ``promises``, ``assumptions``: per part the boxes
    :math:`G_i` and :math:`A_i`; ``closed``: the network with the controllers inside;
    ``report``: the answer of :func:`ddma.core.check_contracts`; ``guarantee``: no part ever
    leaves its set, for every outside signal in the given sets, from the first states
    ``closed.components[i].initial``. What the proofs of the parts assume (a ``tol`` above 0 for
    example) stays with them: ``guarantee.conditional()`` and ``all_assumptions()`` show it."""

    network: Network
    certificates: tuple
    levels: tuple
    promises: tuple
    assumptions: tuple
    closed: Network
    report: Any
    guarantee: Guarantee

    def contains(self, x):
        """Whether every part of a network state (or of each row) is in its set."""
        parts = self.network.split(x)
        ok = [c.contains(z, v) for c, z, v in zip(self.certificates, parts, self.levels)]
        return bool(np.all(ok)) if np.ndim(x) == 1 else np.all(ok, axis=0)

    def control(self, x) -> np.ndarray:
        """The input of the network at a state (or per row). Each part uses its own state only."""
        X = np.atleast_2d(np.asarray(x, float))
        out = np.zeros((len(X), int(self.network.sizes["n_v"])))
        if out.shape[1]:
            for c, z, at in zip(self.certificates, self.network.split(X), self.network.input_index):
                if len(at):
                    out[:, at] = c.problem.controller.answer(z)
        return out[0] if np.ndim(x) == 1 else out

    def safe_input(self, x):
        """:meth:`control` inside the set, None outside."""
        return self.control(x) if self.contains(np.asarray(x, float).reshape(-1)) else None

    def log_volume(self) -> float:
        """The logarithm of the volume of the set of all network states that are kept (parts with
        :class:`~ddma.core.Quadratic` functions whose ellipsoids lie in the state sets)."""
        total = 0.0
        for c, v in zip(self.certificates, self.levels):
            if not isinstance(c.V, Quadratic):
                raise TypeError("the volume is computed for ellipsoids only")
            n = c.V.dim
            total += 0.5 * (n * math.log(math.pi * v) - np.linalg.slogdet(c.V.M)[1])
            total -= math.lgamma(n / 2 + 1)
        return float(total)

    def to_dict(self) -> dict:
        """Plain-data form."""

        def boxes(Bs):
            return [{"lo": B.lo.tolist(), "hi": B.hi.tolist()} for B in Bs]

        return {
            "type": "network_certificate",
            "names": list(self.network.names),
            "certificates": [c.to_dict() for c in self.certificates],
            "levels": list(self.levels),
            "promises": boxes(self.promises),
            "assumptions": boxes(self.assumptions),
            "guarantee": self.guarantee.to_dict(),
        }


# ------------------------------------------------------------------------------- one network


def _checked(net) -> None:
    if not isinstance(net, Network):
        raise TypeError("needs a ddma.core.Network (split_system takes one large system apart)")
    net.require_plain("one function per part")
    if not isinstance(net.disturbance_coupling, LinearCoupling):
        raise TypeError("the parts must read each other through a LinearCoupling")
    if int(net.sizes["n_v"]) and not net.own_inputs:
        raise ValueError("every part must receive its own inputs only (Network.own_inputs)")
    if not int(net.sizes["n_v"]) and any(net.sizes["n_u"]):
        raise ValueError("a neighbour or a constant drives an input: wire it as a disturbance")
    if net.noise_groups is not None:
        raise TypeError("random parts need a probability: ddma.methods.random_promise_control")
    for c, nm in zip(net.components, net.names):
        if net.reads == "output" and _output_rows(c) is None:
            raise TypeError(f"the output of part {nm!r} is not linear in its state")


def _output_rows(comp):
    """The matrix of the signal that the others read; None when it is not linear."""
    from ..core.network.contracts import _linear_output
    from ..core.system.systems import identity_output

    if isinstance(comp, LinearSystem):
        if not _linear_output(comp) or np.any(comp.D):
            return None
        return np.asarray(comp.C, float) if comp.C is not None else np.eye(comp.n_x)
    om = getattr(comp, "output_map", None)
    return np.eye(int(comp.n_x)) if om is None or om is identity_output else None


def _signal_rows(net, i: int) -> np.ndarray:
    c = net.components[i]
    return np.eye(int(c.n_x)) if net.reads == "state" else _output_rows(c)


def _reach(part, f: PartFunction, rows) -> Box:
    """The box of ``rows @ x`` over the level set, with the bounds that the proof uses too. The
    certificate made here is only a calculator: nothing about steps is known yet."""
    c = Certificate(
        CertificateProblem(part, f.V, barrier_decrease(f.level)), Evidence(), {"decrease": 0.0}
    )
    hi = c._largest_on(rows, f.level)
    lo = -c._largest_on(-rows, f.level)
    if np.any(hi == -np.inf) or np.any(lo > hi):
        raise CertificateNotProven(f"no state has V <= {f.level:g}")
    return Box(lo, hi)


def _received(net, promises: Sequence[Box], outside: Box) -> tuple:
    """Per part the box of :math:`w_i` over all promises and outside signals, rounded outwards."""
    F, D = (np.asarray(M, float) for M in (net.disturbance_coupling.F_y,
                                           net.disturbance_coupling.F_v))  # fmt: skip
    M = np.hstack([F, D])
    lo = np.concatenate([*(B.lo for B in promises), outside.lo])
    hi = np.concatenate([*(B.hi for B in promises), outside.hi])
    ends = np.cumsum([0, *net.sizes["n_w"]])
    out = []
    for a, b in zip(ends[:-1], ends[1:]):
        l_, h_ = np.zeros(b - a), np.zeros(b - a)
        for r in range(b - a):
            j = np.flatnonzero(M[a + r])
            m = M[a + r, j]
            low, high = np.where(m > 0, lo[j], hi[j]) * m, np.where(m > 0, hi[j], lo[j]) * m
            room = 2.3e-16 * (len(j) + 2)
            l_[r] = low.sum() - room * np.abs(low).sum()
            h_[r] = high.sum() + room * np.abs(high).sum()
        out.append(Box(l_, h_))
    return tuple(out)


def _outside(net, given) -> Box:
    from ..core.network.contracts import _external

    space = given
    if space is None:
        space = getattr(net.system, "uncertainty", None) or net.system.disturbance
    return _external(space, int(net.sizes["n_d"]), "disturbances")


def _first_states(net, given) -> tuple:
    """Per part its set of first states, or None: the whole set of the part."""
    from ..core.network.contracts import _network_initial_parts

    N = len(net.components)
    if given is not None:
        given = tuple(given)
        if len(given) != N:
            raise ValueError("give one set of first states per part")
        return given
    whole, declared = net.system.state_space, net.system.initial
    if declared is None or declared is whole:
        return (None,) * len(net.components)
    factors = getattr(declared, "factors", None) or ()
    order = np.concatenate(net.state_index)
    sizes = [int(c.n_x) for c in net.components]
    if [getattr(f, "dim", None) for f in factors] == sizes and np.array_equal(
        order, np.arange(len(order))
    ):
        sets = tuple(factors)
    else:  # a box around the first states of each part
        sets = _network_initial_parts(net)
        if not isinstance(declared, Box):
            return sets
    # a part whose first states are all its states has no first states of its own
    return tuple(
        None
        if S is c.state_space
        or (
            isinstance(S, Box) and isinstance(c.state_space, Box) and _key(S) == _key(c.state_space)
        )
        else S
        for S, c in zip(sets, net.components)
    )


def _key(S):
    """Equal boxes have equal keys."""
    return (S.lo.tobytes(), S.hi.tobytes()) if isinstance(S, Box) else id(S)


def _receiving(part, W: Box):
    """The part with ``W`` as its set of received values."""
    if not int(part.n_w):
        return part
    try:
        return dataclasses.replace(part, disturbance=W)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"a part of the kind {type(part).__name__} cannot take a new set of received values"
        ) from e


def certify_network(net: Network, functions, *, start=None, disturbance=None) -> NetworkCertificate:
    """Prove that no part of ``net`` ever leaves its set :math:`\\{V_i \\le \\ell_i\\}`, one part at
    a time (module docstring); raise :class:`~ddma.core.CertificateNotProven` otherwise.

    ``functions``: one :class:`PartFunction` per part, as a sequence or a dict by name. ``start``:
    per part a set of first states (a box or an ellipsoid; of other sets the box
    around them counts); default the first states that the network
    declares, or the whole set of the part when these are all states. ``disturbance``: the
    set of the outside signals (default: that of the network; its box hull is used). The state set
    of a part is its safe set: a proof shows that the part stays in it.

    Parts that are alike (the same records, the same received values) are proven once."""
    _checked(net)
    if isinstance(functions, dict):
        if set(functions) != set(net.names):
            raise ValueError(f"give one function for each of the parts {list(net.names)}")
        functions = [functions[nm] for nm in net.names]
    functions = tuple(functions)
    N = len(net.components)
    if len(functions) != N:
        raise ValueError(f"{N} parts need {N} functions, not {len(functions)}")
    starts = _first_states(net, start)

    known: dict = {}
    promises = []
    for i, (part, f) in enumerate(zip(net.components, functions)):
        key = (id(part), id(f))
        if key not in known:
            known[key] = _reach(part, f, _signal_rows(net, i))
        promises.append(known[key])
    out = _outside(net, disturbance)
    received = _received(net, promises, out)

    done: dict = {}
    certificates, contracts, closed = [], [], []
    for i, (part, f) in enumerate(zip(net.components, functions)):
        W, G = received[i], promises[i]
        key = (id(part), id(f), W.lo.tobytes(), W.hi.tobytes(), _key(starts[i]))
        if key not in done:
            done[key] = _prove_part(net, i, part, f, W, G, starts[i])
        c, g = done[key]
        contract = Contract(G, disturbances=W, note="level set of a certificate")
        S = starts[i]
        if S is None:
            S = LevelSet(c, f.level, _reach(part, f, np.eye(int(part.n_x))))
        certificates.append((c, g))
        contracts.append(contract)
        closed.append(CertifiedPart.make(c, f.level, contract, S, net.reads))
    loop = interconnect(
        closed,
        names=list(net.names),
        reads=net.reads,
        disturbance_coupling=net.disturbance_coupling,
        disturbance=out,
        contracts=contracts,
    )
    report = loop.check_contracts()
    if not report.proven:  # e.g. an outside set that is not bounded
        raise CertificateNotProven("the promises do not fit together: " + "; ".join(
            report.failures() or [c.how for c in report.components if not c.proven]))  # fmt: skip
    g = report.guarantee
    parts = tuple({id(x): x for _, x in certificates}.values())
    g = dataclasses.replace(
        g,
        sources=(*g.sources, Citation(CHEN, "Thm. 2 (robust invariant sets per part)")),
        results=("R-0331", *g.results),
        depends_on=(*g.depends_on, *parts),
        note="each part keeps its set {V_i <= level_i} from the first states of its record in "
        "the closed network, proven by its own certificate; "
        "compatibility by interval arithmetic",
    )
    return NetworkCertificate(
        net, tuple(c for c, _ in certificates), tuple(f.level for f in functions),
        tuple(promises), received, loop, dataclasses.replace(report, guarantee=g), g,
    )  # fmt: skip


def _prove_part(net, i, part, f: PartFunction, W: Box, G: Box, start) -> tuple:
    """The certificate of one part and its statement: from ``start`` it keeps its set, and what the
    others read stays in ``G``."""
    name = net.names[i]
    if int(part.n_u) and f.controller is None:
        raise ValueError(f"part {name!r} has an input: give its controller (or SomeInput())")
    d = barrier_decrease(f.level) if f.decrease is None else f.decrease
    try:
        c = check_certificate(_receiving(part, W), f.V, d, f.controller, **f.options)
        C = _signal_rows(net, i)
        ok = [np.isfinite(b) for b in (G.hi, G.lo)]
        safe = Polytope(np.vstack([C[ok[0]], -C[ok[1]]]), np.r_[G.hi[ok[0]], -G.lo[ok[1]]])
        return c, c.safety(safe if safe.n_rows else None, level=f.level, start=start)
    except CertificateNotProven as e:
        raise CertificateNotProven(
            f"part {name!r}, receiving values in [{W.lo.tolist()}, {W.hi.tolist()}]: {e}",
            e.slacks,
            e.counterexample,
        ) from e


# ------------------------------------------------------------------------------------ search


def _scaled(S, t: float):
    """The set ``S`` made smaller towards 0 by the factor ``t``, as a polytope."""
    if t == 1:
        return S
    if isinstance(S, Box):
        return Box(t * S.lo, t * S.hi)
    P = as_polytope(S)
    return Polytope(P.H, t * P.k, P.H_eq, t * P.k_eq)


def _cut(S, rows, G: Box):
    """The states of ``S`` whose signal ``rows @ x`` lies in ``G`` (rows of zeros say nothing)."""
    P, some = as_polytope(S), np.any(rows != 0, axis=1)
    rows, G = rows[some], Box(G.lo[some], G.hi[some])
    return Polytope(np.vstack([P.H, rows, -rows]), np.r_[P.k, G.hi, -G.lo], P.H_eq, P.k_eq)


def _solve_parts(parts, received, starts, alpha, solver, cache: dict) -> list:
    """One ellipsoid per part (parts that are alike are solved once)."""
    out = []
    for s, W, S in zip(parts, received, starts):
        P = as_polytope(s.state_space)
        U = as_polytope(s.input_space) if s.n_u else None
        key = tuple(np.asarray(a, float).tobytes() for a in (
            s.A, s.B, s.E if s.n_w else np.zeros(0), np.zeros(0) if s.c is None else s.c,
            P.H, P.k, P.H_eq, P.k_eq, W.lo, W.hi,
            *(() if U is None else (U.H, U.k, U.H_eq, U.k_eq))))  # fmt: skip
        key = (*key, _key(S))
        if key not in cache:
            try:
                cache[key] = largest_ellipsoid(
                    _receiving(s, W), design=s.n_u > 0, start=S, alpha=alpha, solver=solver
                )
            except CertificateNotProven as e:
                cache[key] = e
        if isinstance(cache[key], CertificateNotProven):
            raise cache[key]
        out.append(cache[key])
    return out


def find_certificates(
    net: Network, *, start=None, disturbance=None, scales=None, rounds: int = 3,
    gain: float = 1e-3, alpha: float | None = None, solver: str | None = None,
) -> NetworkCertificate:  # fmt: skip
    """Look for one ellipsoid and one linear feedback :math:`u_i = K_i x_i` per part of a linear
    network, and prove them (:func:`certify_network`). Needs CVXPY.

    First every part assumes that its neighbours stay in :math:`t X_j`, the state sets made smaller
    by one factor ``t``, and the largest ellipsoid inside :math:`t X_i` that is kept is computed for
    each part alone. The factors ``scales`` are tried in order (default 1, 0.9, ..., 0.1): a smaller
    one means weaker pushes from the neighbours, but also less room for the part itself. The search
    starts at the first factor that works for all parts and goes on until the product of the
    volumes no longer grows.

    Then the promises are improved up to ``rounds - 1`` times: each part assumes only what its
    neighbours have just been proven to do, and may not promise less than before. The old sets are
    still allowed, so the product of the volumes does not fall; the search stops when its logarithm
    grows by less than ``gain`` (R-0331, item 3).

    ``start``, ``disturbance``: as in :func:`certify_network`; each ellipsoid is asked to
    contain the smallest box with its centre at 0 around the first states of its part. If that
    finds nothing, the search is repeated without this wish, and the check decides. The state sets
    and input sets must have 0 inside. ``alpha``, ``solver``: as in
    :func:`~ddma.methods.invariant_ellipsoids.largest_ellipsoid`."""
    _checked(net)
    for c, nm in zip(net.components, net.names):
        if not isinstance(c, LinearSystem):
            raise TypeError(f"part {nm!r} is not linear: give its function to certify_network")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    scales = tuple(k / 10 for k in range(10, 0, -1)) if scales is None else tuple(scales)
    if not scales or not all(0 < t <= 1 for t in scales):
        raise ValueError("scales must be numbers in (0, 1]")
    out = _outside(net, disturbance)
    starts = tuple(_around_zero(S) for S in _first_states(net, start))
    if any(S is not None for S in starts):
        try:
            return _search(
                net, starts, start, out, disturbance, scales, rounds, gain, alpha, solver
            )
        except CertificateNotProven:
            pass  # asking for the boxes can be too much: the check decides about the first states
    starts = (None,) * len(net.components)
    return _search(net, starts, start, out, disturbance, scales, rounds, gain, alpha, solver)


def _search(
    net, starts, start, out, disturbance, scales, rounds, gain, alpha, solver
) -> NetworkCertificate:
    """The search of :func:`find_certificates` for ellipsoids that contain ``starts``."""
    rows = [_signal_rows(net, i) for i in range(len(net.components))]
    cache: dict = {}
    best, kept, last = None, None, None
    for t in scales:
        parts = [
            dataclasses.replace(c, state_space=_scaled(c.state_space, t)) for c in net.components
        ]
        promises = [_range(C, s.state_space) for C, s in zip(rows, parts)]
        try:
            new = _solve_parts(parts, _received(net, promises, out), starts, alpha, solver, cache)
        except CertificateNotProven as e:
            last = e
            if best is None:
                continue
            break
        if best is not None and sum(e.size for e in new) <= sum(e.size for e in best):
            break
        best, kept = new, parts
    if best is None:
        raise CertificateNotProven(f"no certificates were found for any of the scales: {last}")
    for _ in range(rounds - 1):
        promises = [_reach(s, PartFunction(Quadratic(e.P)), C) for s, e, C in zip(kept, best, rows)]
        tight = [
            dataclasses.replace(s, state_space=_cut(s.state_space, C, G))
            for s, C, G in zip(kept, rows, promises)
        ]
        try:
            new = _solve_parts(tight, _received(net, promises, out), starts, alpha, solver, cache)
        except CertificateNotProven:
            break  # the solver missed what it had before: keep that
        grown = sum(e.size for e in new) - sum(e.size for e in best)
        if grown > 0:
            best = new
        if not grown > 2 * gain:  # size is twice the logarithm of the volume, up to a constant
            break
    same: dict = {}
    functions = []
    for e in best:
        if id(e) not in same:
            same[id(e)] = PartFunction(
                Quadratic(e.P), 1.0, None if e.K is None else AffineFeedback(e.K),
                Decrease(e.alpha, 1.0 - e.alpha, level=1.0),
                {"rule": "matrix", "multipliers": "formula", "tol": 0.0},
            )  # fmt: skip
        functions.append(same[id(e)])
    return certify_network(net, functions, start=start, disturbance=disturbance)


def _around_zero(S):
    """The smallest box with its centre at 0 around a set of first states (an ellipsoid with its
    centre at 0 is kept)."""
    if S is None or (isinstance(S, Ellipsoid) and not np.any(S.center)):
        return S
    B = S if isinstance(S, Box) else S.box_hull()
    r = np.maximum(np.abs(B.lo), np.abs(B.hi))
    return Box(-r, r)


def _range(C, S) -> Box:
    """The box of ``C @ x`` over a set."""
    from ..core.geometry._lp_bounds import upper_bounds

    if isinstance(S, Box) and np.array_equal(C, np.eye(S.dim)):
        return S
    P = as_polytope(S)
    keep = np.isfinite(P.k)
    parts = (P.H[keep], P.k[keep], P.H_eq, P.k_eq)
    return Box(-upper_bounds(-C, *parts), upper_bounds(C, *parts))
