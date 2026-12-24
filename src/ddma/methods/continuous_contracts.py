"""Assume-guarantee contracts between the parts of a network in continuous time
(Saoud, Girard and Fribourg 2021, ``saoud2021assume``; theory register R-0159).

The parts :math:`\\dot x_i = f_i(x_i, r_i)`, :math:`r_i = (u_i, w_i)`, of a continuous-time
:class:`~ddma.core.Network` receive :math:`r_i(t) = c_i(z(t), e(t))` from static couplings, where
:math:`z_i = H_i(x_i)` is what the couplings read and :math:`e = (u_e, w_e)` is external. The
**invariance contract** of part :math:`i` assumes :math:`r_i(t) \\in A_i` and guarantees
:math:`x_i(t) \\in K_i` and :math:`z_i(t) \\in G_i` (Def. 7). Two readings (Def. 5):

- **weak**: if the assumption holds on :math:`[0, t]`, the guarantee holds on :math:`[0, t]`;
- **strong**: the guarantee on :math:`z_i` then even holds on :math:`[0, t + \\delta]` for some
  :math:`\\delta > 0`, which may depend on the run and on :math:`t`.

In discrete time the step-by-step reading of :mod:`ddma.core.contracts` settles every loop. In
continuous time there is no next step, and weak contracts around a loop can fail (Example 6:
:math:`\\dot x = \\sqrt{w}`, :math:`w = x` leaves 0 along :math:`t^2/4`). One of three theorems
is needed, and :func:`check_network_contracts` looks for one:

- **Theorem 1**: no loop in the wiring; weak contracts suffice.
- **Theorem 3**: vector fields, outputs and couplings are Lipschitz; weak contracts suffice, also
  in loops.
- **Theorem 2**: every loop contains a part with a strong contract, and the guarantees are closed.
  A weak contract becomes strong when its guarantee is enlarged by a **margin**
  :math:`\\varepsilon > 0` (Prop. 2).

Weak satisfaction is certified by the box :math:`K_i` itself (Prop. 4, "if"): the vector field
points into :math:`K_i` on each of its faces, for every received value in :math:`A_i`. For a
:class:`~ddma.core.LinearSystem` this is decided in exact arithmetic, two numbers per coordinate,
so the cost grows with the size of the parts and not with the product of their state sets.

ddma always works with explicit sets :math:`K_i`. The source's Theorem 3 asks only for weak
satisfaction; read literally, with runs that must stay in a state set :math:`X_i \\neq
\\mathbb{R}^{n_i}`, that is not enough (counterexample in R-0159, item 6).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from ..core import Assumption, Citation, Guarantee
from ..core.contracts import (
    _external,
    _linear_output,
    _network_initial_parts,
    _sample_box,
    _signal_dims,
    _support_box,
)
from ..core.interconnection import LinearCoupling
from ..core.sets import Box
from ..core.statespace import LinearSystem, rk4_step
from ..core.timedomain import ContinuousTime
from ..numerics.polynomials import round_down, round_up

__all__ = [
    "CompositionRule",
    "ContinuousContractsKept",
    "FaceCheck",
    "InvarianceContract",
    "NetworkContractReport",
    "check_invariant_box",
    "check_network_contracts",
    "composition_rule",
    "falsify_network_contracts",
]

SOURCE = "saoud2021assume"
LIPSCHITZ = ("all", "state", "none")


# ------------------------------------------------------------------- exact intervals
#
# An interval vector is a pair of lists whose entries are Fractions or infinite floats.


def _exact(v):
    v = float(v)
    if math.isnan(v):
        raise ValueError("a bound is not a number")
    return v if math.isinf(v) else Fraction(v)


def _exact_box(B: Box) -> tuple[list, list]:
    return [_exact(v) for v in B.lo], [_exact(v) for v in B.hi]


def _float_box(iv) -> tuple[np.ndarray, np.ndarray]:
    """Floats that contain the interval vector (rounded outwards)."""
    lo = [v if isinstance(v, float) else round_down(v) for v in iv[0]]
    hi = [v if isinstance(v, float) else round_up(v) for v in iv[1]]
    return np.array(lo, dtype=float), np.array(hi, dtype=float)


def _least(row, lo, hi, start=Fraction(0)):
    """``(value, argument)``: the smallest value of ``start + row @ v`` over the box, and where
    it is attained (entries that do not matter: the lower bound)."""
    total, at = start, list(lo)
    for j in np.flatnonzero(row):
        c = Fraction(float(row[j]))
        at[j] = lo[j] if c > 0 else hi[j]
        if isinstance(at[j], float):  # infinite
            total = -math.inf
        elif total != -math.inf:
            total += c * at[j]
    return total, at


def _image(M, lo, hi) -> tuple[list, list]:
    """The exact range of each coordinate of ``M @ v`` over the box."""
    return (
        [_least(row, lo, hi)[0] for row in M],
        [-_least(-row, lo, hi)[0] for row in M],
    )


def _within(a, b) -> bool:
    return all(x >= y for x, y in zip(a[0], b[0])) and all(x <= y for x, y in zip(a[1], b[1]))


# ------------------------------------------------------------------------- records


@dataclass(frozen=True, eq=False)
class InvarianceContract:
    """The contract of one part of a continuous-time network, with its certificate.

    - ``invariant`` :math:`K_i`: a closed box of states, the guarantee on the state. It must
      contain the initial states.
    - ``inputs``, ``disturbances``: the assumption :math:`A_i` on :math:`u_i` and :math:`w_i`
      (boxes). None: whatever the couplings can deliver while the other parts keep their
      guarantees, the smallest assumption that fits (linear couplings only).
    - ``guarantee`` :math:`G_i`: a closed box for the signal that the couplings read. None: the
      image of :math:`K_i`.
    - ``margin`` :math:`\\varepsilon \\ge 0`: with a positive margin the part has a strong contract
      for the guarantee :math:`G_i` enlarged by :math:`\\varepsilon` on every side (Prop. 2). Only
      used when Theorem 2 is needed; the state still stays in :math:`K_i`.
    - ``lipschitz``: ``"all"`` if near :math:`K_i \\times A_i` the vector field is Lipschitz in
      :math:`(x, u, w)` and the output map is Lipschitz; ``"state"`` if the vector field is
      Lipschitz in :math:`x` only, with one constant for all received values in :math:`A_i`, and
      the output map is continuous; ``"none"``. Known for a :class:`~ddma.core.LinearSystem`; for
      any other system it is the user's statement and becomes an assumption of the guarantee.
    - ``bounds``: for a nonlinear part, a function ``(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi) -> (lo,
      hi)`` that bounds :math:`f_i` over boxes, for example a
      :class:`~ddma.methods.embedding.InclusionFunction`. Without it the faces are only sampled.
    """

    invariant: Box
    inputs: Any = None
    disturbances: Any = None
    guarantee: Any = None
    margin: float = 0.0
    lipschitz: str | None = None
    bounds: Callable | None = None
    note: str = ""

    def __post_init__(self):
        for k in ("invariant", "inputs", "disturbances", "guarantee"):
            v = getattr(self, k)
            if v is None and k != "invariant":
                continue
            if not isinstance(v, Box):
                raise TypeError(f"{k} must be a Box, got {type(v).__name__}")
        if not (math.isfinite(self.margin) and self.margin >= 0):
            raise ValueError("margin must be a finite number >= 0")
        if self.lipschitz is not None and self.lipschitz not in LIPSCHITZ:
            raise ValueError(f"lipschitz must be one of {LIPSCHITZ} or None")


@dataclass(frozen=True, eq=False)
class FaceCheck:
    """Whether the vector field points into a box on all of its faces.

    - ``holds``: no face was found where it points outwards; ``proven``: this holds on the whole
      of every face.
    - ``how``: ``"exact"`` (linear part, exact arithmetic), ``"bounds"`` (the given bounds of the
      vector field, evaluated in floating point) or ``"samples"``.
    - ``slack``: the smallest inward speed found over all faces (negative: outwards; ``inf``: the
      box has no finite face).
    - ``worst``: ``(coordinate, side, x, u, w)`` where the slack was found (``u``, ``w``, ``x``
      are None for ``"bounds"``), None without faces.
    """

    holds: bool
    proven: bool
    how: str
    slack: float
    worst: tuple | None = None

    def __bool__(self) -> bool:
        return self.proven


@dataclass(frozen=True, eq=False)
class CompositionRule:
    """Which theorem of the source composes the contracts: ``theorem`` 1, 2, 3 or None,
    ``why`` in words, and ``open_loop``, a loop without a strong contract when there is none."""

    theorem: int | None
    why: str
    open_loop: tuple = ()

    def __bool__(self) -> bool:
        return self.theorem is not None


@dataclass(frozen=True, eq=False)
class ContinuousContractsKept:
    """Claim: on every time interval :math:`[0, t]` on which the external signals stay in
    ``inputs`` and ``disturbances``, every run of the network keeps the state of each part in its
    box of ``states`` (R-0159)."""

    names: tuple = ()
    states: tuple = ()
    inputs: Any = None
    disturbances: Any = None
    kind: str = field(default="continuous_contracts_kept", init=False)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""

        def d(b):
            return {"lo": b.lo.tolist(), "hi": b.hi.tolist()}

        return {
            "kind": self.kind,
            "names": list(self.names),
            "states": [d(b) for b in self.states],
            "inputs": d(self.inputs),
            "disturbances": d(self.disturbances),
        }


@dataclass(frozen=True, eq=False)
class NetworkContractReport:
    """Outcome of :func:`check_network_contracts`.

    - ``rule``: the :class:`CompositionRule`; ``faces``: one :class:`FaceCheck` per part.
    - ``assumptions``: per part the boxes ``(A_u, A_w)`` that were used (rounded outwards).
    - ``failures``: every reason why there is no guarantee, in words.
    - ``guarantee``: set when a theorem applies and every check is proven, otherwise None.
    """

    names: tuple
    rule: CompositionRule
    faces: tuple
    assumptions: tuple
    failures: tuple
    guarantee: Any = None

    @property
    def proven(self) -> bool:
        """Every part and the composition are proven."""
        return self.guarantee is not None

    def __bool__(self) -> bool:
        return self.proven


# ------------------------------------------------------------------ one component


def _face_points(K: Box, j: int, value: float, pts: np.ndarray) -> np.ndarray:
    out = np.array(pts)
    out[:, j] = value
    return out


def _check_faces(comp, K: Box, U, W, bounds, samples: int, seed: int) -> FaceCheck:
    """``U`` and ``W`` are exact interval vectors."""
    k_lo, k_hi = _exact_box(K)
    n = K.dim
    sides = [
        (j, s, v)
        for j in range(n)
        for s, v in ((1, k_lo[j]), (-1, k_hi[j]))
        if not isinstance(v, float)
    ]
    if not sides:
        return FaceCheck(True, True, "no finite face", math.inf)
    best, worst = math.inf, None

    def side(s):
        return "lower" if s > 0 else "upper"

    if isinstance(comp, LinearSystem) and bounds is None:
        M = np.hstack([comp.A, comp.B, comp.E])
        n_u = comp.B.shape[1]
        for j, s, v in sides:
            lo = k_lo[:j] + [v] + k_lo[j + 1 :] + U[0] + W[0]
            hi = k_hi[:j] + [v] + k_hi[j + 1 :] + U[1] + W[1]
            inward, at = _least(s * M[j], lo, hi, s * Fraction(float(comp.c[j])))
            if worst is None or inward < best:
                pt = np.array([float(a) for a in at])
                best = inward
                worst = (j, side(s), pt[:n], pt[n : n + n_u], pt[n + n_u :])
        ok = best >= 0
        return FaceCheck(ok, ok, "exact", float(best), worst)

    (u_lo, u_hi), (w_lo, w_hi) = _float_box(U), _float_box(W)
    if bounds is not None:
        for j, s, v in sides:
            lo, hi = np.array(K.lo), np.array(K.hi)
            lo[j] = hi[j] = float(v)
            f_lo, f_hi = bounds(lo, hi, u_lo, u_hi, w_lo, w_hi)
            f_lo, f_hi = np.asarray(f_lo, float).reshape(-1), np.asarray(f_hi, float).reshape(-1)
            if f_lo.size != n or f_hi.size != n:
                raise ValueError(f"bounds must return two vectors of length {n}")
            inward = float(f_lo[j] if s > 0 else -f_hi[j])
            if not inward >= best:  # also catches nan
                best, worst = inward, (j, side(s), None, None, None)
        ok = best >= 0
        return FaceCheck(ok, ok, "bounds", best, worst)

    rng = np.random.default_rng(seed)
    x = _sample_box(K, rng, samples)
    u = _sample_box(Box(u_lo, u_hi), rng, samples)
    w = _sample_box(Box(w_lo, w_hi), rng, samples)
    for j, s, v in sides:
        xj = _face_points(K, j, float(v), x)
        inward = s * np.asarray(comp.rhs(xj, u, w), dtype=float).reshape(samples, n)[:, j]
        r = int(np.argmin(inward))  # a nan counts as the minimum
        if not inward[r] >= best:
            best, worst = float(inward[r]), (j, side(s), xj[r], u[r], w[r])
    return FaceCheck(best >= 0, False, "samples", best, worst)


def _require_ct(comp) -> None:
    if not isinstance(getattr(comp, "time", None), ContinuousTime):
        raise TypeError(
            "a continuous-time system is needed; ddma.core.check_contracts covers discrete time"
        )


def _given(S, own, n: int, what: str):
    """The box ``S``, or the box hull of the system's own set ``own`` when ``S`` is None."""
    if n == 0:
        return Box(np.zeros(0), np.zeros(0))
    if S is None and own is None:
        return Box(np.full(n, -np.inf), np.full(n, np.inf))
    B = _support_box(own, what) if S is None else S
    if not isinstance(B, Box) or B.dim != n:
        raise ValueError(f"{what} must be a box of dimension {n}")
    return B


def check_invariant_box(
    comp,
    invariant: Box,
    *,
    inputs=None,
    disturbances=None,
    bounds=None,
    samples: int = 2000,
    seed: int = 0,
) -> FaceCheck:
    """Whether the vector field of ``comp`` points into the box ``invariant`` on all its faces,
    for every input in ``inputs`` and disturbance in ``disturbances`` (default: the system's own
    sets).

    For a box this is the tangency condition of the source's Def. 9 (R-0159, item 2): on the face
    :math:`x_j = \\underline{k}_j` the :math:`j`-th speed is never negative, on :math:`x_j =
    \\overline{k}_j` never positive. If the vector field is Lipschitz in the state, runs that start
    in the box then stay in it while the received values stay in their sets (Prop. 4).
    :func:`check_network_contracts` also checks that premise; this function does not. ``bounds``:
    see :class:`InvarianceContract`.
    """
    _require_ct(comp)
    if not isinstance(invariant, Box) or invariant.dim != int(comp.n_x):
        raise ValueError("invariant must be a box of states")
    U = _given(inputs, comp.input_space, int(comp.n_u), "inputs")
    W = _given(disturbances, comp.disturbance, int(comp.n_w), "disturbances")
    return _check_faces(comp, invariant, _exact_box(U), _exact_box(W), bounds, samples, seed)


# ------------------------------------------------------------------- composition


def _find_loop(edges) -> tuple:
    """A loop of the directed graph as a tuple of nodes, or () when there is none."""
    succ: dict = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    state: dict = {}
    for root in succ:
        if root in state:
            continue
        path, stack = [root], [iter(succ[root])]
        state[root] = 1
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                stack.pop()
                state[path.pop()] = 2
            elif state.get(nxt) == 1:
                return tuple(path[path.index(nxt) :])
            elif nxt not in state:
                state[nxt] = 1
                path.append(nxt)
                stack.append(iter(succ.get(nxt, ())))
    return ()


def composition_rule(
    edges, *, strong=(), closed: bool = True, lipschitz_invariants: bool = False
) -> CompositionRule:
    """Which theorem of the source composes contracts that hold weakly for every part.

    ``edges``: pairs ``(j, i)`` when part ``i`` reads a signal of part ``j`` (``(i, i)`` for a part
    that reads itself). ``strong``: the parts whose contract holds strongly, for example because
    their output is sampled or delayed (Examples 7, 8) or by a margin (Prop. 2). ``closed``: the
    guarantees on the signals are preserved in the limit (Assumption 1), which holds for closed sets
    and left-continuous signals. ``lipschitz_invariants``: every part has an invariant set
    :math:`K_i` as its certificate, and vector fields, outputs and couplings are Lipschitz.

    That every guarantee fits the assumptions it feeds is a premise of all three theorems and is
    not checked here.
    """
    edges = [tuple(e) for e in edges]
    loop = _find_loop(edges)
    if not loop:
        return CompositionRule(1, "the wiring has no loop")
    if lipschitz_invariants:
        return CompositionRule(3, "invariant sets, and everything is Lipschitz")
    strong = set(strong)
    # every loop contains a strong part iff no loop is left without the strong parts
    loop = _find_loop([(a, b) for a, b in edges if a not in strong and b not in strong])
    if loop:
        return CompositionRule(None, "a loop has no part with a strong contract", loop)
    if not closed:
        return CompositionRule(None, "the guarantees are not closed (Assumption 1)")
    return CompositionRule(2, "every loop has a part with a strong contract")


def _dependencies(net) -> list:
    """Pairs (j, i): part i may read part j."""
    s = net.sizes
    N = len(net.components)
    z = np.cumsum([0] + list(_signal_dims(net)))
    out = set()
    for coupling, sizes in (
        (net.input_coupling, s["n_u"]),
        (net.disturbance_coupling, s["n_w"]),
    ):
        ends = np.cumsum([0] + list(sizes))
        for i in range(N):
            if ends[i] == ends[i + 1]:
                continue
            if not isinstance(coupling, LinearCoupling):
                out.update((j, i) for j in range(N))
                continue
            rows = np.asarray(coupling.F_y)[ends[i] : ends[i + 1]]
            used = np.any(rows != 0, axis=0)
            out.update((j, i) for j in range(N) if used[z[j] : z[j + 1]].any())
    return sorted(out)


def _contract_list(net, contracts) -> tuple:
    if isinstance(contracts, dict):
        unknown = set(contracts) - set(net.names)
        if unknown:
            raise ValueError(f"contracts for unknown components {sorted(unknown)}")
        contracts = [contracts.get(nm) for nm in net.names]
    out = tuple(contracts)
    if len(out) != len(net.components):
        raise ValueError("give one contract per component")
    for c, comp, nm in zip(out, net.components, net.names):
        if not isinstance(c, InvarianceContract):
            raise TypeError(f"component {nm!r} needs an InvarianceContract")
        if c.invariant.dim != int(comp.n_x):
            raise ValueError(f"the invariant of {nm!r} must be a box of its states")
    return out


def _level(comp, c: InvarianceContract) -> str:
    """What is Lipschitz: for a linear part known, otherwise as stated."""
    known = isinstance(comp, LinearSystem) and _linear_output(comp)
    if c.lipschitz is None:
        return "all" if known else "none"
    return c.lipschitz


def _signal_of(net, comp, c: InvarianceContract):
    """``(interval, proven)``: the range of the read signal over the invariant."""
    K = _exact_box(c.invariant)
    if net.reads == "state":
        return K, True
    if _linear_output(comp):
        return _image(np.asarray(comp.C, dtype=float), *K), True
    from ..core.systems import identity_output

    if comp.output_map is None or comp.output_map is identity_output:
        return K, True
    y = np.asarray(comp.output(_sample_box(c.invariant, np.random.default_rng(0), 2000)), float)
    y = y.reshape(2000, -1)
    return ([_exact(v) for v in y.min(axis=0)], [_exact(v) for v in y.max(axis=0)]), False


def check_network_contracts(
    net,
    contracts,
    *,
    inputs=None,
    disturbances=None,
    initial: str = "network",
    samples: int = 2000,
    seed: int = 0,
) -> NetworkContractReport:
    """Whether every run of a continuous-time network keeps every part in its box.

    ``net``: a :class:`~ddma.core.Network` of continuous-time parts
    (:func:`ddma.core.interconnect`). ``contracts``: one :class:`InvarianceContract` per part, in
    order or by name. ``inputs``, ``disturbances``: the external sets :math:`E` (boxes; default: the
    network's own). ``initial``: ``"network"`` (the network's initial set, which must lie in the
    boxes; its whole state set when none is given) or ``"invariant"`` (the claim is about runs that
    start in the boxes).

    Checks, in this order: which theorem composes the contracts (:func:`composition_rule`, from
    the zero pattern of the couplings and the Lipschitz statements), that :math:`H_i(K_i)
    \\subseteq G_i`, that the couplings map the guarantees and :math:`E` into every
    :math:`A_i`, that the initial states lie in :math:`K_i`, and the faces of :math:`K_i`
    (:func:`check_invariant_box`). Linear couplings and linear parts are decided exactly. A
    nonlinear coupling is refused: move it into the vector field of the part that reads it.
    """
    if not isinstance(net.system.time, ContinuousTime):
        raise TypeError("a continuous-time network is needed; ddma.core.check_contracts covers DT")
    if initial not in ("network", "invariant"):
        raise ValueError('initial must be "network" or "invariant"')
    for g in (net.input_coupling, net.disturbance_coupling):
        if not isinstance(g, LinearCoupling):
            raise TypeError(
                "only linear couplings can be proven: move a nonlinear coupling into the vector "
                "field of the part that reads it"
            )
    cs = _contract_list(net, contracts)
    comps, names, s = net.components, net.names, net.sizes
    levels = [_level(comp, c) for comp, c in zip(comps, cs)]
    failures = []

    # the theorem
    edges = _dependencies(net)
    rule = composition_rule(
        edges,
        strong=[i for i, c in enumerate(cs) if c.margin > 0],
        lipschitz_invariants=all(v == "all" for v in levels),
    )
    if not rule:
        loop = " -> ".join(repr(names[i]) for i in rule.open_loop + rule.open_loop[:1])
        failures.append(
            f"no theorem composes the contracts: in the loop {loop} no part has a strong "
            "contract (a positive margin), and not every part is Lipschitz"
        )
    for nm, v in zip(names, levels):
        if v == "none":
            failures.append(
                f"component {nm!r}: nothing says that its vector field is Lipschitz in the state "
                "(set lipschitz=), so the face condition proves nothing"
            )

    # what the couplings read
    G_lo, G_hi, clipped = [], [], []
    for i, (comp, c, n) in enumerate(zip(comps, cs, _signal_dims(net))):
        Y, known = _signal_of(net, comp, c)
        if not known:
            failures.append(f"component {names[i]!r}: its output range was only sampled")
        if c.guarantee is not None:
            if c.guarantee.dim != n:
                raise ValueError(f"the guarantee of {names[i]!r} must have dimension {n}")
            G = _exact_box(c.guarantee)
            if not _within(Y, G):
                failures.append(f"component {names[i]!r}: its output can leave the guarantee")
            Y = G
        if rule.theorem == 2 and c.margin > 0:
            eps = Fraction(float(c.margin))
            Y = [v - eps for v in Y[0]], [v + eps for v in Y[1]]
            space = comp.state_space if net.reads == "state" else comp.output_space
            if isinstance(space, Box) and space.dim == n:  # B_eps(G_Y) within M(Y)
                S = _exact_box(space)
                cut = (
                    [max(a, b) for a, b in zip(Y[0], S[0])],
                    [min(a, b) for a, b in zip(Y[1], S[1])],
                )
                if cut != Y:
                    clipped.append(names[i])
                Y = cut
        G_lo += Y[0]
        G_hi += Y[1]

    # what every part receives
    Ue = _external(net.system.input_space if inputs is None else inputs, s["n_v"], "inputs")
    own = getattr(net.system, "uncertainty", None) or net.system.disturbance
    We = _external(own if disturbances is None else disturbances, s["n_d"], "disturbances")
    received = []
    for coupling, ext in ((net.input_coupling, Ue), (net.disturbance_coupling, We)):
        if ext.dim != np.asarray(coupling.F_v).shape[1]:
            raise ValueError("an external set has the wrong dimension")
        E = _exact_box(ext)
        M = np.hstack([np.asarray(coupling.F_y), np.asarray(coupling.F_v)])
        received.append(_image(M, G_lo + E[0], G_hi + E[1]))
    ends = [np.cumsum([0] + list(s[k])) for k in ("n_u", "n_w")]

    faces, used = [], []
    parts = _network_initial_parts(net) if initial == "network" else [c.invariant for c in cs]
    for i, (comp, c) in enumerate(zip(comps, cs)):
        A = []
        for (lo, hi), e, S, what in (
            (received[0], ends[0], c.inputs, "inputs"),
            (received[1], ends[1], c.disturbances, "disturbances"),
        ):
            r = lo[e[i] : e[i + 1]], hi[e[i] : e[i + 1]]
            if S is not None:
                if S.dim != len(r[0]):
                    raise ValueError(f"the assumed {what} of {names[i]!r} have the wrong size")
                a = _exact_box(S)
                if not _within(r, a):
                    failures.append(
                        f"component {names[i]!r}: the couplings can send {what} outside the "
                        "assumption"
                    )
                r = a
            A.append(r)
        used.append(tuple(Box(*_float_box(a)) for a in A))
        if not _within(_exact_box(parts[i]), _exact_box(c.invariant)):
            failures.append(f"component {names[i]!r}: it can start outside its invariant")
        f = _check_faces(comp, c.invariant, A[0], A[1], c.bounds, samples, seed + i)
        faces.append(f)
        if not f.proven:
            where = f"coordinate {f.worst[0]}, {f.worst[1]} face"
            failures.append(
                f"component {names[i]!r}: the vector field points outwards on a face ({where}, "
                f"speed {-f.slack:.6g})"
                if not f.holds
                else f"component {names[i]!r}: the faces were only sampled"
            )

    g = None
    if not failures:
        g = _guarantee(net, cs, levels, rule, Ue, We, initial, clipped)
    return NetworkContractReport(tuple(names), rule, tuple(faces), tuple(used), tuple(failures), g)


def _guarantee(net, cs, levels, rule, Ue, We, initial, clipped) -> Guarantee:
    names = net.names
    out = [
        Assumption(
            "environment",
            "the external signals are measurable and stay in E (not checked by ddma)",
            parameters={"inputs": Ue, "disturbances": We},
        )
    ]
    if initial == "invariant":
        out.append(Assumption("initial_states", "every part starts in its box K_i"))
    stated = [
        f"{nm}: {v}"
        for nm, v, comp in zip(names, levels, net.components)
        if not (isinstance(comp, LinearSystem) and _linear_output(comp))
    ]
    if stated:
        out.append(
            Assumption(
                "lipschitz",
                "near K_i x A_i the vector field is Lipschitz, in the state or in all arguments "
                f"with the output map, as stated by the user ({', '.join(stated)})",
            )
        )
    bounded = []
    for nm, c in zip(names, cs):
        if c.bounds is None:
            continue
        a = getattr(c.bounds, "assumption", None)
        if callable(a):
            out.append(a(f"the faces of the box of {nm!r}"))
        else:
            bounded.append(nm)
    if bounded:
        out.append(
            Assumption(
                "vector_field_bounds",
                f"the given functions bound the vector fields of {', '.join(bounded)} over boxes",
            )
        )
    if clipped:
        out.append(
            Assumption(
                "signal_set",
                f"the signals of {', '.join(clipped)} have no values outside their own set",
            )
        )
    where = {
        1: "Thm. 1 (no loops), Prop. 4",
        2: "Thm. 2 (strong contracts in loops), Prop. 2, Prop. 4",
        3: "Thm. 3 (invariant sets), Prop. 4",
    }[rule.theorem]
    return Guarantee(
        ContinuousContractsKept(tuple(names), tuple(c.invariant for c in cs), Ue, We),
        assumptions=tuple(out),
        sources=(Citation(SOURCE, where),),
        results=("R-0159",),
        note="linear parts and couplings in exact arithmetic; given bounds in floating point",
    )


def falsify_network_contracts(
    net,
    contracts,
    *,
    inputs=None,
    disturbances=None,
    horizon: float,
    step: float,
    runs: int = 200,
    tol: float = 1e-6,
    seed: int = 0,
):
    """Simulate ``runs`` runs of the network that start in the boxes (corners included), with
    external signals that are constant over each ``step``, and return the first sample outside
    a box by more than ``tol`` as ``(run, time, component name, state)``, or None.

    A test, never a proof: the integration (Runge-Kutta) has no error bound, and where
    solutions are not unique it follows only one of them (it does not find the runaway solution of
    Example 6).
    """
    if not isinstance(net.system.time, ContinuousTime):
        raise TypeError("a continuous-time network is needed")
    if not (step > 0 and horizon > 0):
        raise ValueError("horizon and step must be positive")
    cs = _contract_list(net, contracts)
    s = net.sizes
    Ue = _external(net.system.input_space if inputs is None else inputs, s["n_v"], "inputs")
    own = getattr(net.system, "uncertainty", None) or net.system.disturbance
    We = _external(own if disturbances is None else disturbances, s["n_d"], "disturbances")
    lo = np.concatenate([c.invariant.lo for c in cs])
    hi = np.concatenate([c.invariant.hi for c in cs])
    rng = np.random.default_rng(seed)
    x = _sample_box(Box(lo, hi), rng, runs)
    ends = np.cumsum([0] + [int(c.n_x) for c in net.components])
    for k in range(1, max(1, math.ceil(horizon / step - 1e-9)) + 1):
        v = _sample_box(Ue, rng, runs) if Ue.dim else np.zeros((runs, 0))
        d = _sample_box(We, rng, runs) if We.dim else np.zeros((runs, 0))
        x = rk4_step(net.system.rhs, x, v, d, step)
        bad = ~((x >= lo - tol) & (x <= hi + tol))
        if bad.any():
            r, j = (int(a) for a in np.argwhere(bad)[0])
            i = int(np.searchsorted(ends, j, side="right") - 1)
            return r, k * step, net.names[i], x[r, ends[i] : ends[i + 1]].tolist()
    return None
