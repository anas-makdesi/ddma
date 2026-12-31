"""Neural simulation relations: one controller for two systems (Nadali et al. 2024).

A controller was designed for a *source* system (the abstract one here)
:math:`\\hat x^+ = \\hat f(\\hat x, \\hat u),\\ \\hat y = \\hat h(\\hat x)`. It is to run on
another, given *target* system (the concrete one) :math:`x^+ = f(x, u),\\ y = h(x)`. Two networks
are learned ([nadali2024transfer], Def. 8): :math:`V(x, \\hat x)`, which says which pairs of
states are related, and the interface :math:`u = K(x, \\hat x, \\hat u)`, which answers every
source input. The relation is

.. math:: R = \\{(x, \\hat x) \\in X \\times \\hat X : V(x, \\hat x) \\ge \\tfrac12,\\
          \\|h(x) - \\hat h(\\hat x)\\|_\\infty \\le \\varepsilon\\}.

If every related pair and every source input that keeps the source in :math:`\\hat X` lead to a
related pair again (the *step condition*), then R is an :math:`\\varepsilon`-approximate
alternating simulation relation (Def. 5; [tabuada2009verification], Def. 9.6), and whatever
controller drives the source, the outputs of the target stay within :math:`\\varepsilon` of those of
the source as long as the source stays in :math:`\\hat X`.

**What differs from the source** (R-0114, with proofs). Its Thm. 10 is false as printed: a
start pair with outputs far apart satisfies (10). With start pairs from its data set the conditions
(10)-(16) cannot hold together unless :math:`\\mathcal L_V e/2 = \\eta` exactly, because (13)
asks V to grow by :math:`\\eta` at every step. Here a step only has to stay in R. The source
also asks for the step condition for all inputs in :math:`\\hat U`; on both of its examples some
inputs always drive the source out of :math:`\\hat X`, so no relation exists. Here only inputs with
:math:`\\hat f(\\hat x, \\hat u) \\in \\hat X` count.

Two proofs of the step condition:

- :func:`check_on_samples`: the source's way (Thm. 10, corrected): both systems are only
  evaluated, on a grid of pairs and inputs, and Lipschitz constants cover the points in between.
  The grid has 1/e points per axis, so this is for few states.
- :func:`certify_relation`: ddma's way, for known equations: on a box of pairs and inputs the two
  systems are replaced by their first-order expansions with proven remainders
  (:mod:`ddma.numerics.taylor`) and the two networks are written exactly with one binary variable
  per undecided neuron ([tjeng2019evaluating]); a mixed-integer linear program then looks for a
  related pair with an unrelated successor. Boxes on which the remainder hides the answer are split.

:func:`fit_relation` trains the networks; it evaluates both systems and needs no equations. Nothing
in the guarantee depends on it. "No related pair with an unrelated successor" is proven by
multipliers (weak duality), so it does not rest on the answers of a solver. Rounding: the programs
are written in floating point, not outward rounded; ``margin`` keeps a distance from that.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    DiscreteTimeSystem,
    Guarantee,
    Method,
    Precision,
    Relation,
    RelationHolds,
)
from ..core.relation.relations import Distance
from ..numerics.taylor import EnclosureError, TaylorModel, taylor_variables
from .network_training import (
    Adam,
    backward,
    difference_gradient,
    forward,
    random_network,
    train_networks,
)
from .neural_network import NeuralNetwork

__all__ = [
    "InterfaceNetwork",
    "NeuralRelation",
    "RelationCertificate",
    "SampleCheck",
    "SystemPair",
    "TransferLipschitz",
    "as_abstraction",
    "box_cover",
    "certify_relation",
    "certify_starts",
    "check_on_samples",
    "cover_size",
    "fit_relation",
    "learn_relation",
    "transfer",
    "validity_conditions",
]

SOURCE = "nadali2024transfer"
DEFINITION = Citation(SOURCE, "Defs. 5 and 8, Prop. 6")
SAMPLES = Citation(SOURCE, "Assumption 9, Thm. 10 (corrected in R-0114)")
PROGRAMS = Citation("tjeng2019evaluating", "Sec. 4.1, eq. (6)")
RESULT = "R-0114"
LEVEL = 0.5  # the threshold of V in the source


# ---------------------------------------------------------------------------- grids of points


def _counts(lo, hi, e):
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.shape != hi.shape or np.any(lo > hi) or not np.all(np.isfinite(hi - lo)):
        raise ValueError("the box must be finite with lo <= hi")
    e = np.broadcast_to(np.asarray(e, float), lo.shape)
    if np.any(~(e > 0)):
        raise ValueError("the width e must be positive")
    # one cell less than the ceiling when the quotient is an integer up to rounding
    return lo, hi, np.maximum(np.ceil((hi - lo) / e * (1 - 1e-12)).astype(np.int64), 1)


def cover_size(lo, hi, e) -> int:
    """Number of points of :func:`box_cover` (an exact integer, also when it is astronomic)."""
    return int(np.prod([int(k) for k in _counts(lo, hi, e)[2]], dtype=object))


def box_cover(lo, hi, e, *, batch: int = 65536) -> Iterator[np.ndarray]:
    """The centres of a grid of cells of width at most ``e`` (a number or one per axis) that covers
    the box ``[lo, hi]``: every point is within ``e / 2`` of a centre in every coordinate
    ([nadali2024transfer], eq. (9)). Yields arrays of at most ``batch`` rows."""
    lo, hi, k = _counts(lo, hi, e)
    width = (hi - lo) / k
    total = cover_size(lo, hi, e)
    for first in range(0, total, int(batch)):
        idx = np.arange(first, min(first + int(batch), total))
        yield lo + width * (np.stack(np.unravel_index(idx, k), axis=1) + 0.5)


# ----------------------------------------------------------------------------- the interface


@dataclass(frozen=True, eq=False)
class InterfaceNetwork:
    """The interface :math:`K(x, \\hat x, \\hat u)` ([nadali2024transfer], Def. 8): a network on
    rows :math:`(x, \\hat x, \\hat u)` whose output is clipped to the box ``[lo, hi]`` of target
    inputs, so it always is an admissible input (the source does not say how it ensures that).
    Implements the :class:`ddma.core.Interface` protocol."""

    network: NeuralNetwork
    lo: np.ndarray
    hi: np.ndarray
    name: str = field(default="interface_network", init=False)

    def __post_init__(self):
        for key in ("lo", "hi"):
            v = np.asarray(getattr(self, key), float).reshape(-1)
            object.__setattr__(self, key, v)
        if self.lo.size != self.network.n_out or self.hi.size != self.network.n_out:
            raise ValueError("the network must have one output per target input")
        if np.any(self.lo > self.hi):
            raise ValueError("the input box needs lo <= hi")

    def __call__(self, z) -> np.ndarray:
        """Inputs for rows ``z`` = :math:`(x, \\hat x, \\hat u)`."""
        return np.clip(self.network(z), self.lo, self.hi)

    def concrete_inputs(self, x_c, x_a, u_a) -> np.ndarray:
        """The target input answering ``u_a`` at the pair ``(x_c, x_a)``."""
        z = [np.asarray(v, float).reshape(-1) for v in (x_c, x_a, u_a)]
        return self(np.concatenate(z)[None])[0]

    def lipschitz_bound(self) -> float:
        """A Lipschitz constant in the infinity norm (clipping does not raise it)."""
        return self.network.lipschitz_bound()

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "network": self.network.to_dict(),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
        }


# ----------------------------------------------------------------------------- the two systems


def _rows(y, shape):
    """A result with one row per state; one number per state is a single column."""
    y = y if isinstance(y, TaylorModel) else np.asarray(y, float)
    if len(y.shape) == 1 and y.shape[0] == shape[0] and (shape[1] is None or shape[1] == 1):
        y = np.stack([y], axis=1)
    if len(y.shape) != 2 or y.shape[0] != shape[0] or shape[1] not in (None, y.shape[1]):
        raise ValueError(f"the system returned the shape {tuple(y.shape)}, not one row per state")
    return y


def _matrix(system, name) -> np.ndarray:
    """The matrix H of a linear output map ``h(x) = H x``; other output maps are refused."""
    X = system.state_space
    out = _rows(system.output_map(taylor_variables(X.lo[None], X.hi[None])), (1, None))
    r = np.where(X.hi > X.lo, 0.5 * (X.hi - X.lo), 1.0)
    if not isinstance(out, TaylorModel):
        raise ValueError(f"the output map of the {name} must be linear, y = H x")
    H = out.linear[0] / r
    size = 2e-14 * np.abs(H) @ (np.abs(X.lo) + np.abs(X.hi))  # rounding, in any units
    if not np.all(np.maximum(np.abs(out.r_lo[0]), np.abs(out.r_hi[0])) <= size):
        raise ValueError(f"the output map of the {name} must be linear, y = H x")
    probe = np.vstack([X.lo, X.hi, 0.3 * X.lo + 0.7 * X.hi])
    got = _rows(system.output_map(probe), (3, None))
    if got.shape[1] != len(H) or not np.all(np.abs(got - probe @ H.T) <= size):
        raise ValueError(f"the output map of the {name} must be linear, y = H x")
    return H


class SystemPair:
    """A target and a source system with the same outputs, and coordinates for pairs of states.

    ``target`` (concrete) and ``source`` (abstract) are :class:`ddma.core.DiscreteTimeSystem`
    records without disturbance, with box state and input sets and linear output maps
    :math:`y = H x`, :math:`\\hat y = \\hat H \\hat x`. A pair is written as

    .. math:: s = (H x - \\hat H \\hat x,\\ E x,\\ \\hat x),

    the output error, the other target states (E picks coordinates that complete H) and the
    source state. In these coordinates the pairs with outputs within :math:`\\varepsilon` fill a
    thin box, and a relation is usually a statement about the first two parts only.
    """

    def __init__(self, target: DiscreteTimeSystem, source: DiscreteTimeSystem):
        for name, s in (("target", target), ("source", source)):
            if not isinstance(s, DiscreteTimeSystem):
                raise TypeError(f"the {name} must be a DiscreteTimeSystem")
            if s.n_w:
                raise ValueError(f"the {name} has a disturbance: only systems without are covered")
            if s.measurement_noise is not None:
                raise ValueError(f"the {name} has measurement noise, but K reads exact states")
            if not (isinstance(s.state_space, Box) and isinstance(s.input_space, Box)):
                raise ValueError(f"the {name} needs boxes as state and input sets")
        self.target, self.source = target, source
        self.X, self.U = target.state_space, target.input_space
        self.Xh, self.Uh = source.state_space, source.input_space
        self.n, self.nh = self.X.lo.size, self.Xh.lo.size
        self.m, self.mh = self.U.lo.size, self.Uh.lo.size
        self.H, self.Hh = _matrix(target, "target"), _matrix(source, "source")
        p = len(self.H)
        if len(self.Hh) != p:
            raise ValueError("the two systems must have the same number of outputs")
        # in units of the state set, every output with the largest coefficient 1
        unit = np.where(self.X.hi > self.X.lo, 0.5 * (self.X.hi - self.X.lo), 1.0)
        S = self.H * unit
        top = np.abs(S).max(axis=1, keepdims=True)
        if not np.all(top > 0) or np.linalg.matrix_rank(S / top) < p:
            raise ValueError("the outputs of the target must be linearly independent")
        rows, basis = self.H, np.linalg.qr((S / top).T)[0]
        for _ in range(self.n - p):  # the coordinates of x that complete H best
            left = 1 - np.sum(basis**2, axis=1)
            i = int(np.flatnonzero(left >= left.max() - 1e-9)[0])
            new = np.eye(self.n)[i] - basis @ basis[i]
            new -= basis @ (basis.T @ new)
            basis = np.column_stack([basis, new / np.linalg.norm(new)])
            rows = np.vstack([rows, np.eye(self.n)[i]])
        # s = Q (x, x_hat), (x, x_hat) = P s
        self.Q = np.block(
            [
                [rows, np.vstack([-self.Hh, np.zeros((self.n - p, self.nh))])],
                [np.zeros((self.nh, self.n)), np.eye(self.nh)],
            ]
        )
        self.P = np.linalg.inv(self.Q)
        # entries that are only rounding, in any units
        self.P[np.abs(self.P) < 1e-14 * (np.abs(self.P) @ np.abs(self.Q) @ np.abs(self.P))] = 0.0
        self.p = p

    def step(self, z, u, uh):
        """The next pair for rows ``z`` = :math:`(x, \\hat x)`, ``u``, ``uh`` (also for Taylor
        models)."""
        a = self._next(self.target, z[:, : self.n], u)
        return np.concatenate([a, self._next(self.source, z[:, self.n :], uh)], axis=1)

    @staticmethod
    def _next(system, x, u):
        """The next states of one system, one row per state."""
        return _rows(system.dynamics(x, u, np.zeros((x.shape[0], 0))), x.shape)

    def error(self, z) -> np.ndarray:
        """:math:`\\|h(x) - \\hat h(\\hat x)\\|_\\infty` for rows :math:`(x, \\hat x)`."""
        return np.abs(z[:, : self.n] @ self.H.T - z[:, self.n :] @ self.Hh.T).max(axis=1)

    def output_rounding(self) -> np.ndarray:
        """What rounding may do to the difference of the outputs on the state sets."""
        far = [np.maximum(np.abs(b.lo), np.abs(b.hi)) for b in (self.X, self.Xh)]
        return 2e-14 * (np.abs(self.H) @ far[0] + np.abs(self.Hh) @ far[1])

    def region(self, epsilon) -> tuple:
        """``(lo, hi)`` in the coordinates s: a box that contains every pair in
        :math:`X \\times \\hat X` with outputs within ``epsilon``."""
        lo, hi = np.r_[self.X.lo, self.Xh.lo], np.r_[self.X.hi, self.Xh.hi]
        c, r = self.Q @ (lo + hi) / 2, np.abs(self.Q) @ (hi - lo) / 2
        a, b = c - r, c + r
        a[: self.p] = np.maximum(a[: self.p], -epsilon)
        b[: self.p] = np.minimum(b[: self.p], epsilon)
        return a, b


@dataclass(frozen=True, eq=False)
class NeuralRelation:
    """The relation R of the module docstring for a pair of systems: the network ``V`` on rows
    :math:`(x, \\hat x)`, the interface ``K`` and the precision ``epsilon``
    ([nadali2024transfer], Def. 8). It is a candidate until its step condition is proven. As a
    witness (:meth:`contains`) it decides whether two states are related. ``V`` is used as a plain
    network; the source squeezes its values into [0, 1], which plays no role in the guarantee."""

    pair: SystemPair
    V: NeuralNetwork
    K: InterfaceNetwork
    epsilon: float
    name: str = field(default="neural_relation", init=False)

    def __post_init__(self):
        p = self.pair
        if self.V.n_in != p.n + p.nh or self.V.n_out != 1:
            raise ValueError("V must map (x, x_hat) to one number")
        if self.K.network.n_in != p.n + p.nh + p.mh:
            raise ValueError("K must take (x, x_hat, u_hat)")
        if not (np.array_equal(self.K.lo, p.U.lo) and np.array_equal(self.K.hi, p.U.hi)):
            raise ValueError("K must be clipped to the input box of the target")
        if not self.epsilon > 0:
            raise ValueError("epsilon must be positive")

    def related(self, z) -> np.ndarray:
        """Which rows ``z`` = :math:`(x, \\hat x)` are in R."""
        p, z = self.pair, np.atleast_2d(np.asarray(z, float))
        inside = np.all(z >= np.r_[p.X.lo, p.Xh.lo], axis=1)
        inside &= np.all(z <= np.r_[p.X.hi, p.Xh.hi], axis=1)
        return inside & (self.V(z)[:, 0] >= LEVEL) & (p.error(z) <= self.epsilon)

    def contains(self, x_c, x_a) -> bool:
        """Whether the target state ``x_c`` is related to the source state ``x_a``."""
        z = np.r_[np.asarray(x_c, float).reshape(-1), np.asarray(x_a, float).reshape(-1)]
        return bool(self.related(z[None])[0])

    def share(self, rng, points: int = 100_000) -> float:
        """Estimated share of related pairs among those of the state sets whose outputs are within
        epsilon (uniform samples; a measure of size, not part of any proof)."""
        p = self.pair
        lo, hi = p.region(self.epsilon)
        z = rng.uniform(lo, hi, (int(points), len(lo))) @ p.P.T
        inside = np.all((z >= np.r_[p.X.lo, p.Xh.lo]) & (z <= np.r_[p.X.hi, p.Xh.hi]), axis=1)
        return float(self.related(z[inside]).mean()) if inside.any() else 0.0

    def step(self, z, uh) -> np.ndarray:
        """The next pairs for rows ``z`` and source inputs ``uh``, the target using K."""
        return self.pair.step(z, self.K(np.hstack([z, uh])), uh)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "V": self.V.to_dict(),
            "level": LEVEL,
            "epsilon": float(self.epsilon),
        }


# ----------------------------------------------------------------------- the check on samples


@dataclass(frozen=True)
class TransferLipschitz:
    """Lipschitz constants in the infinity norm ([nadali2024transfer], Assumptions 2 and 9):
    ``x, u, h`` of the target, ``xh, uh, hh`` of the source, ``V`` and ``K`` of the networks."""

    x: float
    u: float
    h: float
    xh: float
    uh: float
    hh: float
    V: float
    K: float

    def moves(self, e, eh) -> tuple:
        """How far the two successors move at most when a pair moves by ``e / 2`` and a source
        input by ``eh / 2``: ``(target, source)``."""
        a = self.x * e / 2 + self.u * self.K * max(e, eh) / 2
        return a, self.xh * e / 2 + self.uh * eh / 2


def validity_conditions(L: TransferLipschitz, e: float, eh: float) -> dict:
    """The left-hand sides of the validity conditions ([nadali2024transfer], Assumption 9), for grid
    widths ``e`` (pairs) and ``eh`` (source inputs):

    - ``"output"`` (14), to be at most :math:`\\gamma`;
    - ``"step"``: how much V can change at the successor. The source's (15) allows
      :math:`2 \\eta`; the corrected theorem needs :math:`\\eta` (R-0114). The source writes the
      share of K with e/2 where its input :math:`\\hat u` moves by :math:`\\hat e/2` too; the
      larger one is used here;
    - ``"level"`` (16), to be at most :math:`\\eta`."""
    a, b = L.moves(e, eh)
    return {"output": L.h * a + L.hh * b, "step": L.V * max(a, b), "level": L.V * e / 2}


@dataclass(frozen=True, eq=False)
class SampleCheck:
    """What :func:`check_on_samples` found: ``holds``; ``n_pairs`` grid pairs, of which
    ``n_related`` may lie near R, ``n_steps`` steps evaluated, ``n_failed`` of them without the
    needed margin, ``worst`` = the smallest margins left (V, output, state set; negative: missing)
    and one failed ``example`` :math:`(x, \\hat x, \\hat u)` or None."""

    relation: NeuralRelation
    constants: TransferLipschitz
    e: float
    eh: float
    n_pairs: int
    n_related: int
    n_steps: int
    n_failed: int
    worst: tuple
    example: np.ndarray | None

    @property
    def holds(self) -> bool:
        """The step condition is proven, given the Lipschitz constants, and some grid pair lies
        near R (its cell may still hold no related pair)."""
        return self.n_failed == 0 and self.n_steps > 0

    def assumptions(self) -> tuple:
        """What the proof rests on."""
        L = self.constants
        return (
            Assumption(
                "lipschitz_constants",
                "the Lipschitz constants of the two systems in the infinity norm are correct on "
                "their state and input boxes",
                parameters={k: getattr(L, k) for k in ("x", "u", "h", "xh", "uh", "hh")},
                source=Citation(SOURCE, "Assumption 2"),
            ),
        )

    source = SAMPLES


def check_on_samples(
    relation: NeuralRelation,
    lipschitz,
    e: float,
    eh: float,
    *,
    max_steps: int = 200_000_000,
    batch: int = 4096,
) -> SampleCheck:
    """Prove the step condition from evaluations on a grid ([nadali2024transfer], Thm. 10,
    corrected: R-0114, item 3).

    ``lipschitz``: ``(L_x, L_u, L_h, L_xh, L_uh, L_hh)`` of the two systems in the infinity
    norm, given by the caller; those of the networks are computed. ``e``, ``eh``: grid widths for
    pairs (coordinates :math:`x, \\hat x`) and source inputs. Refused above ``max_steps``
    evaluations: the count grows like :math:`e^{-(n + \\hat n)} \\hat e^{-\\hat m}`.

    A grid pair can have a related pair in its cell only when
    :math:`V \\ge 1/2 - \\mathcal L_V e/2` and its outputs are close enough. For each of these and
    each grid input whose cell may keep the source in :math:`\\hat X`, the next pair must satisfy
    the three conditions of R (V, outputs, the target's state set) with a margin of
    the largest change between grid points.
    """
    p, eps = relation.pair, relation.epsilon
    L = TransferLipschitz(*map(float, lipschitz), relation.V.lipschitz_bound(),
                          relation.K.lipschitz_bound())  # fmt: skip
    lo, hi = np.r_[p.X.lo, p.Xh.lo], np.r_[p.X.hi, p.Xh.hi]
    if not all(np.isfinite(v) and v >= 0 for v in vars(L).values()):
        raise ValueError("the Lipschitz constants must be finite and not negative")
    n_pairs, n_inputs = cover_size(lo, hi, e), cover_size(p.Uh.lo, p.Uh.hi, eh)
    if n_pairs * n_inputs > max_steps:
        raise ValueError(
            f"{n_pairs * n_inputs:.3g} evaluations are needed, more than {max_steps:.3g}"
        )
    grid_u = np.vstack(list(box_cover(p.Uh.lo, p.Uh.hi, eh)))
    need = validity_conditions(L, e, eh)
    a, b = L.moves(e, eh)
    n_related = n_steps = n_failed = 0
    worst, example = np.full(3, np.inf), None
    for z in box_cover(lo, hi, e, batch=batch):
        near = relation.V(z)[:, 0] >= LEVEL - need["level"]
        near &= p.error(z) <= eps + (L.h + L.hh) * e / 2
        z = z[near]
        n_related += len(z)
        for part in range(0, len(z), 256):
            zz = np.repeat(z[part : part + 256], len(grid_u), axis=0)
            uh = np.tile(grid_u, (len(zz) // len(grid_u), 1))
            y = relation.step(zz, uh)
            if not np.all(np.isfinite(y)):
                raise ValueError("the dynamics return values that are not finite")
            yh = y[:, p.n :]
            stays = np.all((yh >= p.Xh.lo - b) & (yh <= p.Xh.hi + b), axis=1)
            y, zz, uh = y[stays], zz[stays], uh[stays]
            if not len(y):
                continue
            n_steps += len(y)
            x = y[:, : p.n]
            left = np.stack(
                [
                    relation.V(y)[:, 0] - LEVEL - need["step"],
                    eps - need["output"] - p.error(y),
                    np.minimum(x - p.X.lo, p.X.hi - x).min(axis=1) - a,
                ]
            )
            bad = ~(left.min(axis=0) >= 0)
            n_failed += int(bad.sum())
            worst = np.minimum(worst, left.min(axis=1))
            if example is None and bad.any():
                i = int(left.min(axis=0).argmin())
                example = np.r_[zz[i], uh[i]]
    return SampleCheck(relation, L, float(e), float(eh), n_pairs, n_related, n_steps, n_failed,
                       tuple(map(float, worst)), example)  # fmt: skip


# ------------------------------------------------------------------- the proof by programs


def _folded(network, A, c) -> NeuralNetwork:
    """The network z -> N(A z + c)."""
    W, b = list(network.weights), list(network.biases)
    b[0] = b[0] + W[0] @ c
    W[0] = W[0] @ A
    return NeuralNetwork(W, b, slope=network.slope, activation=network.activation)


def _rounding(network, M, far) -> np.ndarray:
    """What rounding may do to the outputs of a network whose input is a product of the matrix M
    with numbers up to ``far``: large numbers that cancel are off by their last digits."""
    size = np.abs(M) @ far
    for W, b in zip(network.weights, network.biases):
        size = np.abs(W) @ size + np.abs(b)
    return 1e-15 * size


class _Program:
    """A mixed-integer linear program that is written row by row."""

    def __init__(self):
        self.lo, self.hi, self.binary = [], [], []
        self.i, self.j, self.v, self.L, self.U = [], [], [], [], []

    def var(self, lo, hi, binary=False) -> int:
        self.lo.append(float(lo))
        self.hi.append(float(hi))
        self.binary.append(int(binary))
        return len(self.lo) - 1

    def row(self, terms, lo, hi):
        """``lo <= sum of coefficient * variable <= hi``; terms: (variable, coefficient)."""
        k = len(self.L)
        for j, v in terms:
            if v != 0.0:
                self.i.append(k)
                self.j.append(j)
                self.v.append(float(v))
        self.L.append(float(lo))
        self.U.append(float(hi))

    def network(self, N: NeuralNetwork, x, lo, hi) -> list:
        """Add the hidden layers of a (leaky) ReLU network with input variables ``x`` in the box
        ``[lo, hi]``; returns ``(terms, constant)`` of each output. A neuron whose sign is not
        settled by its proven range [l, u] gets a binary d ([tjeng2019evaluating], eq. (6)):
        y >= v, y <= v - (1 - d) l, 0 <= y <= u d, for its positive part y."""
        if N.activation != "relu":
            raise ValueError(
                f"only (leaky) ReLU networks can be written exactly, not {N.activation}"
            )
        ranges = N._ranges(0.5 * (lo + hi)[None], 0.5 * (hi - lo)[None])
        x = [[(j, 1.0)] for j in x]  # each layer input as a sum of variables
        for (W, b), (low, up) in zip(zip(N.weights[:-1], N.biases[:-1]), ranges):
            out = []
            for w, c, a, z in zip(W, b, low[0], up[0]):
                v = [(j, w_k * q) for w_k, terms in zip(w, x) for j, q in terms]
                if z <= 0 and not N.slope:
                    out.append([])
                    continue
                y0 = self.var(a, z)  # the neuron's input; one row, so that sums stay short
                self.row([*v, (y0, -1.0)], -c, -c)
                if a >= 0:
                    out.append([(y0, 1.0)])
                elif z <= 0:
                    out.append([(y0, N.slope)])
                else:
                    y, d = self.var(0.0, z), self.var(0, 1, True)
                    self.row([(y, 1.0), (y0, -1.0)], 0.0, np.inf)
                    self.row([(y, 1.0), (y0, -1.0), (d, -a)], -np.inf, -a)
                    self.row([(y, 1.0), (d, -z)], -np.inf, 0.0)
                    # sigma(v) = slope v + (1 - slope) max(v, 0)
                    out.append([(y, 1.0 - N.slope), (y0, N.slope)] if N.slope else [(y, 1.0)])
            x = out
        W, b = N.weights[-1], N.biases[-1]
        return [
            ([(j, w_k * q) for w_k, terms in zip(w, x) for j, q in terms], float(c))
            for w, c in zip(W, b)
        ]

    def scaled(self):
        """``(A, L, U, mid, half, binary)`` of the program in variables over [-1, 1] (binaries
        over {0, 1}), every row with the largest coefficient 1; None when the numbers are too
        large or too small for that. The solver drops coefficients of about 1e-9, so those up to
        1e-8 are taken out here and widen the limits of their row, like the rounding of the
        shift: no solution is lost."""
        from scipy.sparse import csr_matrix, diags

        lo, hi, binary = np.array(self.lo), np.array(self.hi), np.array(self.binary, bool)
        n = len(lo)
        mid = np.where(binary, 0.0, 0.5 * (lo + hi))
        half = np.where(binary, 1.0, 0.5 * (hi - lo))
        A = csr_matrix((self.v, (self.i, self.j)), shape=(len(self.L), n))
        L, U = np.array(self.L), np.array(self.U)
        shift, size = A @ mid, abs(A) @ (np.abs(mid) + half)
        size = (
            size + np.where(np.isfinite(L), np.abs(L), 0) + np.where(np.isfinite(U), np.abs(U), 0)
        )
        if not (np.all(np.isfinite(size)) and np.all(np.isfinite(np.r_[mid, half]))):
            return None
        A = (A @ diags(half)).tocsr()
        top = abs(A).max(axis=1).toarray().reshape(-1)
        top = np.where(top > 0, top, 1.0)
        if top.min() < 1e-290:
            return None
        A = (diags(1 / top) @ A).tocsr()
        small = np.abs(A.data) <= 1e-8
        loose = csr_matrix((np.abs(A.data) * small, A.indices, A.indptr), A.shape).sum(axis=1)
        loose = np.asarray(loose).reshape(-1) + (1e-14 + 1e-15 * n) * size / top
        A.data[small] = 0.0
        A.eliminate_zeros()
        L, U = (L - shift) / top - loose, (U - shift) / top + loose
        # limits that every point meets; the solver reads 1e20 as infinity, but not 1e19
        reach = np.asarray(abs(A).sum(axis=1)).reshape(-1)
        L, U = np.where(L < -reach, -np.inf, L), np.where(U > reach, np.inf, U)
        return A, L, U, mid, half, binary

    def solve(self, seconds) -> tuple:
        """``(True, None)`` when the program provably has no solution; else ``(False, point)``
        with a point that meets the rows up to the solver's accuracy and the last row as well as
        its branch allows (None when time ran out or the numbers are too extreme)."""
        scaled = self.scaled()
        if scaled is None:
            return False, None
        A, L, U, mid, half, binary = scaled
        proven, x = _no_solution(A, L, U, binary, time.monotonic() + float(seconds))
        return proven, None if x is None else mid + half * x


def _no_solution(A, L, U, binary, end) -> tuple:
    """Whether no x with ``L <= A x <= U``, :math:`x_j \\in \\{0, 1\\}` for ``binary`` and
    :math:`x_j \\in [-1, 1]` for the others exists: ``(True, None)`` with a proof, else
    ``(False, x)`` with the point that stopped it (None when the time ``end`` did).

    Branch and bound on the binaries. A branch, a box [l, u] of x, is closed only by numbers
    :math:`y \\ge 0`, one per one-sided row :math:`g_i x \\le h_i`, with
    :math:`\\min_{l \\le x \\le u} (y^T G) x > y^T h` by more than the rounding of this one line,
    which no solution can satisfy (weak duality), however inexact y is. A solver only proposes y:
    the multipliers of a linear program in which every row may be missed at a price, so that it
    always has a solution. Solvers of integer programs were not reliable enough: HiGHS 1.12 was
    seen to call programs with solutions infeasible.

    First the last row, the goal of the search, is met as well as possible while the others cost
    1000 times more; if that proves nothing and other rows are missed, all rows count alike."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, vstack

    up, down = np.isfinite(U), np.isfinite(L)
    G = csr_matrix(vstack([A[up], -A[down]]))
    h = np.r_[U[up], -L[down]]
    k, n = G.shape
    if not k:
        return False, np.zeros(n)
    goal = np.zeros((k, 1))
    if up[-1]:
        goal[int(up.sum()) - 1] = 1.0
    T = csr_matrix(hstack([G, -goal, goal - 1.0]))
    size, unit = abs(G), 4e-16 * (n + k + 4)
    columns = size.T.tocsr()
    first = np.r_[np.zeros(n), 1.0, 1000.0], -np.inf if up[-1] else 0.0
    second = np.r_[np.zeros(n), 1.0, 1.0], 0.0

    def attempt(lo, hi, cost, least):
        """``(closed, x, y, how far other rows are missed)``."""
        bounds = np.column_stack([np.r_[lo, least, 0.0], np.r_[hi, np.inf, np.inf]])
        res = linprog(cost, A_ub=T, b_ub=h, bounds=bounds, method="highs")
        if res.status != 0:
            return False, None, None, np.inf
        y = np.maximum(-res.ineqlin.marginals, 0.0)
        q = G.T @ y
        gap = np.minimum(q * lo, q * hi).sum() - y @ h
        rounding = unit * ((columns @ y).sum() + y @ np.abs(h))
        return bool(gap > rounding), res.x[:n], y, res.x[-1]

    todo = [(np.where(binary, 0.0, -1.0), np.ones(n))]
    while todo:
        if time.monotonic() > end:
            return False, None
        lo, hi = todo.pop()
        closed, x, y, missed = attempt(lo, hi, *first)
        if not closed and missed > 1e-9:
            closed, x2, y2, _ = attempt(lo, hi, *second)
            x, y = (x, y) if x2 is None else (x2, y2)
        if closed:
            continue
        free = np.flatnonzero(binary & (lo < hi))
        part = np.full(len(free), 0.5) if x is None else np.minimum(x[free], 1 - x[free])
        if not free.size or part.max() <= 1e-9 and missed <= 1e-9:
            return False, x
        # split the undecided neuron on which the multipliers weigh most
        weight = np.ones(len(free)) if y is None else (columns @ y)[free]
        i = int((part * (weight + 1e-9)).argmax())
        j, high = free[i], x is not None and x[free[i]] >= 0.5
        for v in (0.0, 1.0) if high else (1.0, 0.0):  # the nearer side is looked at first
            a, b = lo.copy(), hi.copy()
            a[j] = b[j] = v
            todo.append((a, b))
    return True, None


def _program_assumption(margin, programs) -> Assumption:
    return Assumption(
        "integer_programs",
        "the mixed-integer programs, written in floating point with a margin on each condition, "
        "stand for the exact ones; that they have no solution is proven by multipliers",
        parameters={"margin": margin, "programs": programs},
        source=PROGRAMS,
    )


@dataclass(frozen=True, eq=False)
class RelationCertificate:
    """What :func:`certify_relation` found.

    - ``holds``: the step condition is proven on all of R, and R has related pairs.
    - ``counterexamples``: rows :math:`(x, \\hat x, \\hat u)` with a related pair whose successor
      is not related although the source stays in its set (checked by evaluation).
    - ``near_misses``: rows where a condition fails only up to the margin; each leaves its box
      undecided.
    - ``open_boxes``: boxes left undecided; ``n_boxes`` examined; ``n_programs`` solved.
    - ``n_binary``: most binary variables in one program; ``margin``: see the function."""

    relation: NeuralRelation
    counterexamples: np.ndarray
    near_misses: np.ndarray
    open_boxes: int
    n_boxes: int
    n_programs: int
    n_binary: int
    margin: float
    example: np.ndarray | None

    @property
    def holds(self) -> bool:
        """The step condition is proven."""
        return not len(self.counterexamples) and not self.open_boxes and self.example is not None

    def assumptions(self) -> tuple:
        """What the proof rests on."""
        return (
            Assumption(
                "known_dynamics",
                "the two systems follow the given equations exactly, without disturbance; the "
                "equations have a value at every state and input of the sets (tried on samples)",
            ),
            _program_assumption(self.margin, self.n_programs),
        )

    source = PROGRAMS

    def __repr__(self) -> str:
        return (
            f"RelationCertificate({'holds' if self.holds else 'does not hold'}, "
            f"epsilon={self.relation.epsilon:g}, {len(self.counterexamples)} counterexamples, "
            f"{self.open_boxes} undecided, {self.n_boxes} boxes, {self.n_programs} programs)"
        )


class _Prover:
    """The programs of :func:`certify_relation` on boxes in (s, u_hat)."""

    def __init__(self, relation, margin, seconds):
        self.r, self.p = relation, relation.pair
        self.margin, self.seconds = margin, seconds
        p, zero = self.p, np.zeros(self.p.n + self.p.nh)
        self.V = _folded(relation.V, p.P, zero)
        T = np.block(
            [[p.P, np.zeros((len(p.P), p.mh))], [np.zeros((p.mh, len(p.P))), np.eye(p.mh)]]
        )
        self.K = _folded(relation.K.network, T, np.zeros(len(T)))
        self.ns = len(p.P)
        a, b = p.region(relation.epsilon)
        self.scale = np.maximum(0.5 * (b - a), 1e-12)  # size of the error, the states
        self.n_binary = self.n_programs = 0
        self.state_lo = np.r_[p.X.lo, p.Xh.lo]
        self.state_hi = np.r_[p.X.hi, p.Xh.hi]
        far = np.maximum(np.abs(self.state_lo), np.abs(self.state_hi))
        Z, far_u = np.abs(p.P) @ np.abs(p.Q), np.maximum(np.abs(p.Uh.lo), np.abs(p.Uh.hi))
        self.V_rounding = _rounding(relation.V, Z, far)
        self.K_rounding = _rounding(relation.K.network, np.eye(len(T)), np.r_[Z @ far, far_u])

    def images(self, lo, hi, u_lo, u_hi) -> TaylorModel:
        """The next pair in the coordinates s, on the box of (s, u_hat) and inputs u."""
        t = taylor_variables(np.hstack([lo, u_lo]), np.hstack([hi, u_hi]))
        k = self.ns + self.p.mh
        return self.p.step(t[:, : self.ns] @ self.p.P.T, t[:, k:], t[:, self.ns : k]) @ self.p.Q.T

    def raw_inputs(self, lo, hi) -> tuple:
        """Bounds of the interface before clipping, widened like its rows by the rounding: where
        large weights cancel, the bounds alone would cut off the exact value."""
        a, b = self.K.box_bounds(lo, hi)
        return a - self.K_rounding, b + self.K_rounding

    def inputs(self, lo, hi) -> tuple:
        a, b = self.raw_inputs(lo, hi)
        return np.clip(a, self.p.U.lo, self.p.U.hi), np.clip(b, self.p.U.lo, self.p.U.hi)

    def remainder(self, lo, hi) -> np.ndarray:
        """Largest remainder of the images per box, relative to the size of each coordinate."""
        try:
            y = self.images(lo, hi, *self.inputs(lo, hi))
        except EnclosureError:  # undefined somewhere on one of the boxes
            if len(lo) == 1:
                return np.array([np.inf])
            return np.concatenate([self.remainder(a[None], b[None]) for a, b in zip(lo, hi)])
        return ((y.r_hi - y.r_lo) / self.scale).max(axis=1)

    def misses(self, z, y) -> bool:
        """Whether the pair is related and the next one is not, both up to twice the margin."""
        t, p, eps = 2 * self.margin, self.p, self.r.epsilon
        width = self.state_hi - self.state_lo
        if self.r.V(z)[0, 0] < LEVEL - t or p.error(z)[0] > eps * (1 + t):
            return False
        if np.any(y[0, p.n :] < p.Xh.lo - t * width[p.n :]) or np.any(
            y[0, p.n :] > p.Xh.hi + t * width[p.n :]
        ):
            return False
        x, w = y[0, : p.n], width[: p.n]
        return bool(
            self.r.V(y)[0, 0] < LEVEL + t
            or p.error(y)[0] > eps * (1 - t)
            or np.any(x < p.X.lo + t * w)
            or np.any(x > p.X.hi - t * w)
        )

    def goals(self):
        """Every condition on the next pair: the value of V, then rows ``(g, limit, size)`` in s
        with ``g s <= limit`` (outputs within epsilon, the target in X)."""
        p, eps = self.p, self.r.epsilon
        out = [None]
        for i in range(p.p):
            for sign in (1.0, -1.0):
                out.append((sign * np.eye(self.ns)[i], eps, eps))
        for i in range(p.n):
            size = max(p.X.hi[i] - p.X.lo[i], 1e-12)
            out += [(p.P[i], p.X.hi[i], size), (-p.P[i], -p.X.lo[i], size)]
        return out

    def program(self, lo, hi, goal):
        """The search for a related pair in the box whose successor misses the goal by less than
        the margin or by more: ``(there is none, point)``; None when bounds alone exclude it. A
        box on which the dynamics have no enclosure stays open."""
        p, m = self.p, _Program()
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        x, reach = p.P @ c[: self.ns], np.abs(p.P) @ r[: self.ns]
        tol = 1e-9 * (1 + np.abs(x) + reach)
        if np.any(x + reach < self.state_lo - tol) or np.any(x - reach > self.state_hi + tol):
            return None  # no pair of the state sets
        u_lo, u_hi = (v[0] for v in self.inputs(lo[None], hi[None]))
        try:
            y = self.images(lo[None], hi[None], u_lo[None], u_hi[None])[0]
        except EnclosureError:
            return False, None
        half = np.r_[r, 0.5 * (u_hi - u_lo)]
        y_lo, y_hi = y.range()
        if goal is not None:
            g, limit, size = goal
            top = np.maximum(g, 0) @ y_hi + np.minimum(g, 0) @ y_lo
            if top <= limit - self.margin * size:
                return None
        z = [m.var(a, b) for a, b in zip(lo, hi)]
        # the pair is related: in the state sets, outputs within epsilon, V >= 1/2
        for row, a, b in zip(p.P, self.state_lo, self.state_hi):
            m.row(list(zip(z, row)), a, b)
        ((terms, const),) = m.network(self.V, z[: self.ns], lo[: self.ns], hi[: self.ns])
        m.row(terms, LEVEL - const - self.V_rounding[0], np.inf)
        # u = K(s, u_hat), clipped
        u = []
        raw_lo, raw_hi = (v[0] for v in self.raw_inputs(lo[None], hi[None]))
        for i, (terms, const) in enumerate(m.network(self.K, z, lo, hi)):
            v = m.var(raw_lo[i], raw_hi[i])
            m.row([*terms, (v, -1.0)], -const - self.K_rounding[i], -const + self.K_rounding[i])
            a, b = p.U.lo[i], p.U.hi[i]
            if raw_lo[i] < a or raw_hi[i] > b:
                clip = NeuralNetwork([[[1.0], [1.0]], [[1.0, -1.0]]], [[-a, -b], [a]])
                box = np.array([raw_lo[i]]), np.array([raw_hi[i]])
                ((terms, const),) = m.network(clip, [v], *box)
                v = m.var(u_lo[i], u_hi[i])
                m.row([*terms, (v, -1.0)], -const, -const)
            u.append(v)
        # the next pair: first-order expansion plus a remainder, in s
        slope = np.where(half > 0, y.linear / np.where(half > 0, half, 1.0), 0.0)
        const = y.value - slope @ np.r_[c, 0.5 * (u_lo + u_hi)]
        nxt = []
        for i in range(self.ns):
            v = m.var(y_lo[i], y_hi[i])
            rest = m.var(y.r_lo[i], y.r_hi[i])
            m.row([*zip([*z, *u], slope[i]), (rest, 1.0), (v, -1.0)], -const[i], -const[i])
            nxt.append(v)
        for v, a, b in zip(nxt[p.n :], p.Xh.lo, p.Xh.hi):  # the source stays in its set
            m.row([(v, 1.0)], a, b)
        if goal is None:
            ((terms, const),) = m.network(self.V, nxt, y_lo, y_hi)
            m.row(terms, -np.inf, LEVEL + self.margin - const)
        else:
            terms = [(v, -a) for v, a in zip(nxt, g)]
            m.row(terms, -np.inf, -(limit - self.margin * size))
        self.n_binary = max(self.n_binary, sum(m.binary))
        self.n_programs += 1
        proven, point = m.solve(self.seconds)
        return proven, None if point is None else point[: len(z)]


def certify_relation(
    relation: NeuralRelation,
    *,
    margin: float = 1e-5,
    max_boxes: int = 2000,
    max_counterexamples: int = 50,
    seconds: float = 60.0,
) -> RelationCertificate:
    """Prove the step condition of a relation for two systems with known equations (R-0114, item 4;
    see the module docstring).

    The dynamics of both systems must be written with the NumPy operations that
    :mod:`ddma.numerics.taylor` lists. ``margin``: distance kept from the solver's tolerances, in
    V and relative to :math:`\\varepsilon` or to the width of X. ``max_boxes``: budget of boxes
    (a box counts once per condition). ``seconds``: limit for one program. A box with a
    counterexample is not examined further. SciPy (its solver HiGHS) is needed.

    With V independent of the source state, the answer does not depend on how large
    :math:`\\hat X` is, apart from the remainders of the expansions.
    """
    if not margin > 0:
        raise ValueError("margin must be positive")
    p, prover = relation.pair, _Prover(relation, float(margin), float(seconds))
    width = prover.state_hi - prover.state_lo
    far = np.maximum(np.abs(prover.state_lo), np.abs(prover.state_hi))
    if not np.all((width == 0) | (1e-14 * far <= margin * width)):
        raise ValueError("the state boxes are too far from 0 for floating point: shift them")
    if not np.all(p.output_rounding() <= margin * relation.epsilon):
        raise ValueError("the outputs are too large for floating point beside epsilon: shift them")
    if not np.all(prover.V_rounding <= 0.1 * margin):
        raise ValueError(
            "V is too steep for floating point with states of this size: scale it or shift them"
        )
    _check_defined(p)
    a, b = p.region(relation.epsilon)
    a, b = np.r_[a, p.Uh.lo], np.r_[b, p.Uh.hi]
    todo = [(a, b, goal) for goal in prover.goals()[::-1]]
    found, close, n_boxes, left = [], [], 0, 0
    while todo:
        if n_boxes >= max_boxes or len(found) >= max_counterexamples:
            left += len(todo)
            break
        lo, hi, goal = todo.pop()
        n_boxes += 1
        answer = prover.program(lo, hi, goal)
        if answer is None or answer[0]:
            continue
        if answer[1] is not None:
            s = np.clip(answer[1], lo, hi)
            z, uh = (p.P @ s[: prover.ns])[None], s[None, prover.ns :]
            y = relation.step(z, uh)
            stays = np.all((y[:, p.n :] >= p.Xh.lo) & (y[:, p.n :] <= p.Xh.hi))
            if relation.related(z)[0] and stays and not relation.related(y)[0]:
                found.append(np.r_[z[0], uh[0]])
                continue
            if prover.misses(z, y):  # up to the margin: splitting would not end
                close.append(np.r_[z[0], uh[0]])
                left += 1
                if left > max_counterexamples:
                    left += len(todo)
                    break
                continue
        # halve the box where that shrinks the remainder most
        k = len(lo)
        A, B = np.tile(lo, (2 * k, 1)), np.tile(hi, (2 * k, 1))
        mid = 0.5 * (lo + hi)
        B[np.arange(k), np.arange(k)] = mid
        A[np.arange(k, 2 * k), np.arange(k)] = mid
        now = prover.remainder(lo[None], hi[None])[0]
        after = prover.remainder(A, B).reshape(2, k).max(axis=0)
        axis = int(after.argmin()) if after.min() < min(0.999 * now, np.inf) else int(
            ((hi - lo) / np.maximum(b - a, 1e-300)).argmax()
        )  # fmt: skip
        if hi[axis] - lo[axis] <= 1e-9 * (b[axis] - a[axis]):
            left += 1
            continue
        todo += [(A[k + axis], B[k + axis], goal), (A[axis], B[axis], goal)]
    return RelationCertificate(
        relation,
        np.array(found) if found else np.zeros((0, len(a))),
        np.array(close) if close else np.zeros((0, len(a))),
        left,
        n_boxes,
        prover.n_programs,
        prover.n_binary,
        float(margin),
        _some_pair(relation),
    )


def _check_defined(p, points=4096):
    """Refuse dynamics without a value at a state of the sets (a root of a negative number):
    corners and random points are tried."""
    lo, hi = np.r_[p.X.lo, p.Xh.lo, p.U.lo, p.Uh.lo], np.r_[p.X.hi, p.Xh.hi, p.U.hi, p.Uh.hi]
    rng = np.random.default_rng(0)
    w = rng.random((points, len(lo)))
    w[: points // 2] = np.round(w[: points // 2])  # corners
    if len(lo) <= 11:  # all of them
        w[: 2 ** len(lo)] = np.stack(np.unravel_index(np.arange(2 ** len(lo)), (2,) * len(lo)), 1)
    v = np.clip(lo + (hi - lo) * w, lo, hi)
    n = p.n + p.nh
    with np.errstate(all="ignore"):
        y = p.step(v[:, :n], v[:, n : n + p.m], v[:, n + p.m :])
    if not np.all(np.isfinite(y)):
        i = int(np.flatnonzero(~np.all(np.isfinite(y), axis=1))[0])
        raise ValueError(f"the dynamics have no finite value at (x, x_hat, u, u_hat) = {v[i]}")


def _some_pair(relation, points=20000):
    """One related pair, or None: a relation without pairs satisfies the step condition too."""
    p = relation.pair
    a, b = p.region(relation.epsilon)
    s = a + (b - a) * np.random.default_rng(0).random((points, len(a)))
    z = np.vstack([0.5 * (a + b), s]) @ p.P.T
    hit = np.flatnonzero(relation.related(z))
    return z[hit[0]] if hit.size else None


def certify_starts(
    relation: NeuralRelation, A, a, x0_hat: Box, x0: Box, *, margin: float = 1e-5
) -> bool:
    """Whether every source start :math:`\\hat x_0` in the box ``x0_hat`` is related to the target
    start :math:`A \\hat x_0 + a`, which must lie in the box ``x0``: condition (4) of
    [nadali2024transfer], with the target start given by a formula instead of searched on a grid."""
    p = relation.pair
    A = np.asarray(A, float).reshape(p.n, p.nh)
    a = np.asarray(a, float).reshape(p.n)
    lo, hi = x0_hat.lo, x0_hat.hi
    if np.any(lo < p.Xh.lo) or np.any(hi > p.Xh.hi):
        raise ValueError("the source starts must lie in its state set")

    def within(M, m, low, high, width):
        c, r = M @ (0.5 * (lo + hi)) + m, np.abs(M) @ (0.5 * (hi - lo))
        # rounding of this line, and never much beside the width
        tol = 1e-15 * (np.abs(M) @ np.maximum(np.abs(lo), np.abs(hi)) + np.abs(m))
        tol = np.minimum(tol, 1e-9 * width)
        return np.all(c - r >= low - tol) and np.all(c + r <= high + tol)

    low, high = np.maximum(x0.lo, p.X.lo), np.minimum(x0.hi, p.X.hi)
    if not within(A, a, low, high, p.X.hi - p.X.lo):
        return False
    eps = relation.epsilon
    if not np.all(p.output_rounding() <= margin * eps):  # large numbers cancel here
        return False
    if not within(p.H @ A - p.Hh, p.H @ a, -eps, eps, eps):
        return False
    # V on the graph of the starts, in the coordinates s so that differences cancel exactly
    graph = np.vstack([A, np.eye(p.nh)])
    V = _folded(relation.V, p.P, np.zeros(len(p.P)))
    offset = p.Q @ np.r_[a, np.zeros(p.nh)]
    far = np.maximum(np.abs(lo), np.abs(hi))
    far = np.r_[np.abs(A) @ far + np.abs(a), far]
    if not np.all(_rounding(relation.V, np.abs(p.P) @ np.abs(p.Q), far) <= 0.1 * margin):
        return False  # large numbers cancel here
    V = _folded(V, p.Q @ graph, offset)
    m = _Program()
    z = [m.var(u, v) for u, v in zip(lo, hi)]
    ((terms, const),) = m.network(V, z, lo, hi)
    m.row(terms, -np.inf, LEVEL + margin - const)
    return m.solve(60.0)[0]


# --------------------------------------------------------------------------------- training


def _linear_feedback(following, n, d, m, slow, fast) -> tuple:
    """An affine interface ``(F, f)``, w = F t + f, from differences of the next pair at the
    centre, and the closed loop's left eigenvectors (rows): the part of the source that acts on
    the first ``n`` coordinates is cancelled as well as possible (least squares), and the error is
    fed back so that as many eigenvalues as there are independent inputs lie near ``fast`` and
    the others near ``slow``."""
    from scipy.signal import place_poles

    h, zero = 1e-4, np.zeros((1, d))
    w0 = np.zeros((1, m))
    A = (following(h * np.eye(d), np.zeros((d, m))) - following(-h * np.eye(d), np.zeros((d, m)))).T
    B = (following(np.zeros((m, d)), h * np.eye(m)) - following(np.zeros((m, d)), -h * np.eye(m))).T
    A, B, c = A / (2 * h), B / (2 * h), following(zero, w0)[0]
    quick = int(np.linalg.matrix_rank(B))
    # distinct, so that the eigenvectors are real and independent
    poles = np.r_[
        1 - (1 - slow) * (1 + 0.05 * np.arange(n - quick)), fast * 0.95 ** np.arange(quick)
    ]
    try:
        gain = place_poles(A[:, :n], B, poles).gain_matrix
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError("no linear feedback found; pass start=, or other poles") from error
    values, right = np.linalg.eig(A[:, :n] - B @ gain)
    if np.abs(values.imag).max() > 1e-6 or np.linalg.cond(right) > 1e8:
        raise ValueError("the linear closed loop has no real basis of eigenvectors")
    off = np.linalg.lstsq(B, -np.column_stack([A[:, n:], c]), rcond=None)[0]
    return np.hstack([-gain, off[:, :-1]]), off[:, -1], np.linalg.inv(right.real)


def _affine_network(F, f, hidden, rng) -> NeuralNetwork:
    """A ReLU network that equals F t + f on :math:`[-1, 1]^d`: in every layer the first neurons
    carry the affine map and stay active there, the others start without effect on the output."""
    m, d = F.shape
    if min(hidden) < m:
        raise ValueError(f"the hidden layers of K need at least {m} neurons")
    N = random_network((d, *hidden, m), rng)
    lift = 2.0 * np.abs(F).sum(axis=1) + 1.0
    N.weights[0][:m], N.biases[0][:m] = F, lift
    for W, b in zip(N.weights[1:-1], N.biases[1:-1]):
        W[:m], b[:m] = np.eye(m, W.shape[1]), 0.0
    N.weights[-1][:], N.biases[-1][:] = np.eye(m, N.weights[-1].shape[1]), f - lift
    return N


def _polytope_network(T, limit, nv, hidden, rng) -> NeuralNetwork:
    """A classifier whose set V >= 1/2 is {sum_i max(0, |T_i t| / b_i - c) <= 1 - c}, c = 0.8: a
    box in the coordinates T t with its corners cut. Where these coordinates shrink at every
    step, a pair of the set stays in it. The b_i give the largest box inside |t| <= ``limit``.
    The first 2 n neurons carry it, the others start without effect on the output."""
    from scipy.optimize import minimize

    n, c = len(T), 0.8
    if len(hidden) != 1 or hidden[0] < 2 * n:
        raise ValueError(f"the start needs one hidden layer of V with at least {2 * n} neurons")
    R = np.abs(np.linalg.inv(T))
    first = np.full(n, np.log(limit / R.sum(axis=1).max()))
    sides = minimize(
        lambda q: -q.sum(), first, method="SLSQP", jac=lambda q: -np.ones(n),
        constraints={"type": "ineq", "fun": lambda q: limit - R @ np.exp(q)},
    ).x  # fmt: skip
    sides = np.exp(sides)
    sides *= limit / max((R @ sides).max(), limit)
    N = random_network((nv, *hidden, 1), rng)
    N.weights[0][: 2 * n] = 0.0
    N.weights[0][: 2 * n, :n] = np.vstack([T, -T]) / np.r_[sides, sides][:, None]
    N.biases[0][: 2 * n] = -c
    N.weights[1][:] = 0.0
    N.weights[1][0, : 2 * n] = -LEVEL / (1 - c)
    N.biases[1][:] = 2 * LEVEL
    return N


def fit_relation(
    pair: SystemPair,
    epsilon: float,
    *,
    rng,
    hidden_V=(12,),
    hidden_K=(16,),
    rounds: int = 400,
    batch: int = 2048,
    rate: float = 1e-3,
    decrease: float = 0.05,
    gap: float = 0.05,
    inner: float = 0.95,
    interface_rate: float = 0.03,
    slow: float = 0.997,
    fast: float = 0.3,
    use_source_state: bool = False,
    start: NeuralRelation | None = None,
    examples=None,
) -> NeuralRelation:
    """Train V and K from evaluations of the two systems, without any guarantee.

    **Start.** K starts as a linear feedback for the pair's linearisation at the centre, and V as
    a box with cut corners in the eigenvector coordinates of that closed loop (ddma's choice;
    training from random weights left rare violations that no amount of training removed). Both
    are ordinary networks, and every weight is trained afterwards. ``slow``, ``fast``: where the
    closed loop's eigenvalues are placed.

    **Losses.** The roles of the source's losses ([nadali2024transfer], Sec. 3) are kept, their
    form is not (R-0114, "How ddma uses it"): V falls below 1/2 - ``gap`` for pairs with outputs
    further apart than ``inner * epsilon`` or target states that close to the boundary of X (its
    l_4), exceeds 1/2 near the middle (l_1), and at the next pair :math:`V - 1/2` must be at
    least ``(1 - decrease) (V - 1/2) + decrease * gap`` where V is above 1/2 (in place of l_3).
    K is trained through this last loss, at ``interface_rate`` times the rate of V: it steers to
    where V is large, not towards equal outputs one step ahead (the source's l_k), which leaves
    errors that act with a delay of two steps uncorrected.

    Every 100 rounds the hardest points are searched; the networks returned are those with the
    most related pairs among the ones with a sufficient margin there. ``rounds=0`` returns the
    start. Only source inputs that keep the source in its set are drawn. ``use_source_state``:
    whether V may depend on the source state too; without it V sees the output error and the
    remaining target states. ``start``: continue from this relation; ``examples``: rows
    :math:`(x, \\hat x, \\hat u)` to train on more often, such as counterexamples.
    ``rng``: a :class:`numpy.random.Generator`.
    """
    p = pair
    ns, eps = p.n + p.nh, float(epsilon)
    a, b = p.region(eps)
    c, r = 0.5 * (a + b), np.maximum(0.5 * (b - a), 1e-12)
    uc, ur = 0.5 * (p.Uh.lo + p.Uh.hi), np.maximum(0.5 * (p.Uh.hi - p.Uh.lo), 1e-12)
    mid, half = 0.5 * (p.U.lo + p.U.hi), np.maximum(0.5 * (p.U.hi - p.U.lo), 1e-12)
    if start is not None:  # a start whose V depends on the source state keeps doing so
        first = start.V.weights[0] @ (p.P * r)
        use_source_state |= bool(np.abs(first[:, p.n :]).max() > 1e-9 * np.abs(first).max())
    nv = ns if use_source_state else p.n
    # normalised coordinates t = (s - c) / r; v = the first nv of them
    to_pair, from_pair = p.P * r, p.Q / r[:, None]
    shift = c / r
    if start is None:
        V = K = None
    else:
        V = _folded(start.V, to_pair, p.P @ c)
        V.weights[0] = V.weights[0][:, :nv].copy()
        T = np.block([[to_pair, np.zeros((ns, p.mh))], [np.zeros((p.mh, ns)), np.diag(ur)]])
        K = _folded(start.K.network, T, np.r_[p.P @ c, uc])
        K.weights[-1] = K.weights[-1] / half[:, None]
        K.biases[-1] = (K.biases[-1] - mid) / half
        for N in (V, K):  # own copies: the optimiser works in place
            N.weights = [w.copy() for w in N.weights]
            N.biases = [w.copy() for w in N.biases]
    lo_z, hi_z = np.r_[p.X.lo, p.Xh.lo], np.r_[p.X.hi, p.Xh.hi]
    if examples is not None and len(examples):
        examples = np.atleast_2d(np.asarray(examples, float))
        extra = np.hstack([examples[:, :ns] @ from_pair.T - shift, (examples[:, ns:] - uc) / ur])
    else:
        extra = None

    def allowed(t):
        """Pairs in the state sets with an input that keeps the source in its set."""
        z = (t[:, :ns] + shift) @ to_pair.T
        nxt = p._next(p.source, z[:, p.n :], uc + ur * t[:, ns:])
        ok = np.all((nxt >= p.Xh.lo) & (nxt <= p.Xh.hi), axis=1)
        return ok & np.all((z >= lo_z) & (z <= hi_z), axis=1)

    def draw(count):
        t = rng.uniform(-1, 1, (count, ns + p.mh))
        ends = rng.random(t.shape) < 0.1  # the worst cases often sit at the ends
        t[ends] = np.sign(t[ends])
        ok = allowed(t)
        for _ in range(8):
            if ok.all():
                break
            t[~ok, ns:] = rng.uniform(-1, 1, (int((~ok).sum()), p.mh))
            ok = allowed(t)
        return t[ok]

    def following(t, w):
        z, uh = (t[:, :ns] + shift) @ to_pair.T, uc + ur * t[:, ns:]
        return p.step(z, mid + half * np.clip(w, -1, 1), uh) @ from_pair.T - shift

    def outside(count):
        """Pairs that must not be related: one coordinate too large, by a little or a lot."""
        t = rng.uniform(-1.15, 1.15, (count, nv))
        j, i = rng.integers(p.n, size=count), np.arange(count)
        little = rng.random(count) < 0.5
        size = np.where(little, rng.uniform(inner, 1.15, count), np.exp(rng.uniform(0, 2.2, count)))
        t[i, j] = rng.choice([-1.0, 1.0], count) * size
        return t

    if K is None:
        F, f, T = _linear_feedback(
            lambda t, w: following(t, w)[:, : p.n], p.n, ns + p.mh, p.m, slow, fast
        )
        K = _affine_network(F, f, hidden_K, rng)
        V = _polytope_network(T, inner, nv, hidden_V, rng)
    opt = {"V": Adam(V, rate=rate, clip=1.0), "K": Adam(K, rate=rate * interface_rate, clip=1.0)}

    def outwards(t, limit=None):
        """Moved out along their largest coordinate until it reaches the limit."""
        i, j = np.arange(len(t)), np.abs(t[:, : p.n]).argmax(axis=1)
        t[i, j] = np.sign(t[i, j]) * np.maximum(np.abs(t[i, j]), inner if limit is None else limit)
        return t

    hard = {"pairs": extra, "outside": None}

    def search():
        """The points where the conditions are closest to failing, among many new ones and
        many close to those found before."""
        t = [draw(8 * batch)]
        if hard["pairs"] is not None:
            for size in (0.1, 0.01, 0.003):
                moved = np.clip(near(hard["pairs"], 2 * batch, size), -1, 1)
                t.append(moved[allowed(moved)])
            t.append(hard["pairs"])
        t = np.vstack(t)
        now = V(t[:, :nv])[:, 0]
        t, now = t[now >= LEVEL - gap], now[now >= LEVEL - gap]
        if len(t):
            nxt = V(following(t, K(t))[:, :nv])[:, 0]
            short = (1 - decrease) * (now - LEVEL) - (nxt - LEVEL)
            hard["pairs"] = t[np.argsort(-short)[: batch // 2]]
            if extra is not None:
                hard["pairs"] = np.vstack([hard["pairs"], extra])
        t = [outside(8 * batch)]
        if hard["outside"] is not None:
            t += [outwards(near(hard["outside"], 2 * batch, size)) for size in (0.1, 0.01, 0.003)]
        t = np.vstack(t)
        hard["outside"] = t[np.argsort(-V(t)[:, 0])[: batch // 2]]

    def near(points, count, size=0.01):
        t = points[rng.integers(len(points), size=count)]
        return t + rng.normal(scale=size, size=t.shape)

    def add(*parts):
        return [sum(g) for g in zip(*parts)]

    def gradients(i):
        if i % 50 == 0:
            search()
        t = draw(batch)
        if hard["pairs"] is not None:
            moved = np.clip(near(hard["pairs"], batch // 2, 0.003), -1, 1)
            t = np.vstack([t, moved[allowed(moved)]])
        n = max(len(t), 1)
        raw, tape_K = forward(K, t)
        s = following(t, raw)
        now, tape_0 = forward(V, t[:, :nv])
        nxt, tape_1 = forward(V, s[:, :nv])
        weight = 1 / (1 + np.exp(-np.clip((now - LEVEL + 0.05) / 0.03, -50, 50)))
        short = (1 - decrease) * (now - LEVEL) + decrease * gap - (nxt - LEVEL)
        g = (short > 0) * weight / (n * decrease)
        far = outside(batch)
        far[: batch // 2] = outwards(near(hard["outside"], batch // 2, 0.003))
        v_far, tape_far = forward(V, far)
        close = rng.uniform(-1, 1, (batch, nv))
        close[:, : p.n] *= 0.5
        v_close, tape_close = forward(V, close)
        g_next, to_next = backward(V, tape_1, -g)
        out = {
            "V": add(
                backward(V, tape_0, (1 - decrease) * g)[0],
                g_next,
                backward(V, tape_far, (v_far > LEVEL - gap) / batch)[0],
                backward(V, tape_close, (v_close < LEVEL + 3 * gap) * (-0.3 / batch))[0],
            )
        }
        G = np.zeros_like(s)
        G[:, :nv] = to_next
        G[:, : p.n] += weight * np.sign(s[:, : p.n]) * (np.abs(s[:, : p.n]) > 0.9) * 0.3 / n
        # through the target, by differences; the clip is left aside and discouraged instead
        g_u = difference_gradient(lambda w: following(t, w), np.clip(raw, -1 + 1e-4, 1 - 1e-4), G)
        g_u[(np.abs(raw) >= 1) & (g_u * raw < 0)] = 0.0
        g_u += np.sign(raw) * np.clip(np.abs(raw) - 0.95, 0.0, None) * 0.1 / n
        out["K"] = backward(K, tape_K, g_u)[0]
        return out

    best = [(-np.inf, 0.0), None]
    probe = rng.uniform(-1, 1, (8 * batch, nv))

    def keep_best(_):
        """Training moves back and forth: keep the networks with the most related pairs among
        those with a sufficient margin at the hardest points found."""
        search()
        t = hard["pairs"] if hard["pairs"] is not None else np.zeros((0, ns + p.mh))
        t = t[V(t[:, :nv])[:, 0] >= LEVEL]
        far = hard["outside"]
        far = far[np.abs(far[:, : p.n]).max(axis=1) >= 1]
        score = LEVEL - V(outwards(np.vstack([far, hard["outside"]]), 1.0)).max()
        if len(t):
            score = min(score, V(following(t, K(t))[:, :nv]).min() - LEVEL)
        score = min(score, 0.3 * decrease * gap), (V(probe)[:, 0] >= LEVEL).mean()
        if len(t) and score > best[0]:
            best[:] = score, [q.copy() for N in (V, K) for q in (*N.weights, *N.biases)]
        return False

    keep_best(0)
    if rounds:
        train_networks(opt, gradients, rounds=rounds, stop=keep_best, check_every=100)
    if best[1] is not None:
        for q, old in zip((q for N in (V, K) for q in (*N.weights, *N.biases)), best[1]):
            q[:] = old
    # back to plain networks on (x, x_hat) and (x, x_hat, u_hat). Writing the first layer as
    # M Q with M zero on the source state makes that state cancel exactly in V
    M = np.zeros((V.weights[0].shape[0], ns))
    M[:, :nv] = V.weights[0] / r[:nv]
    W = [M @ p.Q, *V.weights[1:]]
    B = [V.biases[0] - M @ c, *V.biases[1:]]
    T = np.block([[from_pair, np.zeros((ns, p.mh))], [np.zeros((p.mh, ns)), np.diag(1 / ur)]])
    K = _folded(K, T, np.r_[-shift, -uc / ur])
    K.weights[-1] = K.weights[-1] * half[:, None]
    K.biases[-1] = mid + half * K.biases[-1]
    V = NeuralNetwork(W, B, slope=V.slope, activation=V.activation)
    return NeuralRelation(p, V, InterfaceNetwork(K, p.U.lo, p.U.hi), eps)


def learn_relation(
    pair: SystemPair, epsilon: float, *, rng, attempts: int = 6, rounds: int = 400,
    certify: Callable | None = None, enough: float = 1.0,
    start: NeuralRelation | None = None, examples=None, **options,
) -> tuple:  # fmt: skip
    """Train, try to prove, and train on with the counterexamples (the loop of
    [nadali2024transfer], Alg. 1, whose stopping test is a proof as well).

    The start of :func:`fit_relation` is tried first, then ``attempts`` times ``rounds`` rounds of
    training, each continuing from the last. Returns ``(relation, certificate)`` of the
    proven relation with the largest :meth:`NeuralRelation.share`, or of the last attempt when
    none was proven: ask ``certificate.holds``. Stops early once a proven share reaches
    ``enough``. ``certify``: function of a relation (default :func:`certify_relation`);
    ``start`` (instead of the usual start) and ``examples`` as in :func:`fit_relation`, which
    also takes the ``options``."""
    certify = certify_relation if certify is None else certify
    seed = int(rng.integers(2**31))
    relation, best = start, None
    for k in range(int(attempts) + 1):
        relation = fit_relation(
            pair, epsilon, rng=rng, rounds=rounds if k else 0, start=relation, examples=examples,
            **options,
        )  # fmt: skip
        certificate = certify(relation)
        if certificate.holds:
            share = relation.share(np.random.default_rng(seed))
            if best is None or share > best[0]:
                best = share, relation, certificate
            if share >= enough:
                break
        for key in ("counterexamples", "near_misses"):
            new = getattr(certificate, key, None)
            if new is not None and len(new):
                examples = new if examples is None else np.vstack([examples, new])
    return best[1:] if best is not None else (relation, certificate)


# ----------------------------------------------------------------------------- using the result


def transfer(relation: NeuralRelation, x0, x0_hat, controller: Callable, steps: int) -> dict:
    """Run source and target together: ``controller(k, x_hat)`` picks the source input and the
    interface answers it. Returns arrays ``x``, ``x_hat`` (steps + 1 rows), ``u``, ``u_hat``,
    the output ``error`` at every step and ``source_inside``, whether the source has stayed in its
    set so far: the guarantee speaks about these steps. The start must be a related pair, and
    the controller must stay in the source's input box; both are checked."""
    p = relation.pair
    if not relation.contains(x0, x0_hat):
        raise ValueError("the two starting states are not related")
    z = np.r_[np.asarray(x0, float).reshape(-1), np.asarray(x0_hat, float).reshape(-1)][None]
    Z, inputs, answers = [z[0]], [], []
    for k in range(int(steps)):
        uh = np.asarray(controller(k, z[0, p.n :]), float).reshape(1, p.mh)
        if not (np.all(uh >= p.Uh.lo) and np.all(uh <= p.Uh.hi)):
            raise ValueError(f"the source input {uh[0]} of step {k} is outside its box")
        u = relation.K(np.hstack([z, uh]))
        z = np.asarray(p.step(z, u, uh), float)
        Z.append(z[0])
        inputs.append(u[0])
        answers.append(uh[0])
    Z = np.array(Z)
    inside = np.all((Z[:, p.n :] >= p.Xh.lo) & (Z[:, p.n :] <= p.Xh.hi), axis=1)
    return {
        "x": Z[:, : p.n],
        "x_hat": Z[:, p.n :],
        "u": np.array(inputs).reshape(-1, p.m),
        "u_hat": np.array(answers).reshape(-1, p.mh),
        "error": p.error(Z),
        "source_inside": np.logical_and.accumulate(inside),
    }


def as_abstraction(relation: NeuralRelation, certificate, *, starts=None) -> Abstraction:
    """The proven relation as a :class:`ddma.core.Abstraction`: the source is an abstraction of the
    target, :math:`\\hat S \\preceq_{AS}^{\\varepsilon} S` with the witness V and the interface K
    (R-0114). ``certificate``: from :func:`certify_relation` or :func:`check_on_samples`; one
    that does not hold, or was made for another relation, is refused. ``starts``: ``(A, a)``, the
    target start :math:`A \\hat x_0 + a` for every initial state of the source, proven here
    (:func:`certify_starts`); without it, that every start of the source has a related
    start of the target is an assumption of the guarantee."""
    if certificate.relation is not relation:
        raise ValueError("the certificate was made for another relation")
    if not certificate.holds:
        raise ValueError("the step condition of the relation is not proven")
    p = relation.pair
    assumptions = certificate.assumptions()
    if starts is None:
        assumptions += (
            Assumption(
                "related_starts",
                "every initial state of the source has a related initial state of the target",
                source=Citation(SOURCE, "Def. 5, condition (4)"),
            ),
        )
    else:
        first, given = p.source.initial, p.target.initial
        if given is not None and not isinstance(given, Box):
            raise ValueError("starts can only be proven for a box of initial target states")
        from_ = first if isinstance(first, Box) else p.Xh
        if not certify_starts(relation, *starts, from_, p.X if given is None else given):
            raise ValueError("the given starts are not proven to be related")
        if not isinstance(certificate, RelationCertificate):
            assumptions += (_program_assumption(1e-5, 1),)
    kind = Relation(
        "alternating_simulation", left="abstract", output_match=Distance("inf"),
        precision=Precision(relation.epsilon), witness=relation, interface=relation.K,
    )  # fmt: skip
    g = Guarantee(
        RelationHolds(kind),
        assumptions=assumptions,
        sources=(DEFINITION, certificate.source),
        results=(RESULT,),
        note="from related starts, while the source stays in its state set; source inputs that "
        "lead out of it are not answered",
    )
    method = Method(
        "ddma.neural_simulation",
        sources=(DEFINITION,),
        parameters={
            "epsilon": relation.epsilon,
            "hidden_V": list(relation.V.hidden),
            "hidden_K": list(relation.K.network.hidden),
        },
    )
    return Abstraction(p.target, p.source, kind, (g,), method)
