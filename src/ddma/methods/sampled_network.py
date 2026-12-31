"""Symbolic models of the agents of an unknown network, from sampled runs of single agents, when
the couplings are unknown too (Samari, Nejati and Lavaei 2026).

Catalogue #178 of ddma's abstraction plan (wave 12, roadmap M2.51). An agent
:math:`x_i^+ = f_i(x_i, u_i, w_i)` is unknown but can be run from chosen states; the signal
:math:`w_i = g_i(x)` it gets from the other agents is unknown as well, except that it stays in a
known set :math:`W_i`. Each agent gets its own small symbolic model. A run of the network stays
close to the runs of the models of its agents, whatever the couplings are.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`c_q` [:math:`\\hat x_i`]: centre of cell :math:`q`, half-widths :math:`h`;
  :math:`\\hat w` [:math:`\\hat w_i`]: the one value of the coupling signal the symbolic model uses;
  :math:`\\delta(q, p)`: the cell of :math:`f(c_q, u_p, \\hat w)` [:math:`\\hat f_i`, (5)].
- :math:`V(d) = d^\\top P d`, :math:`d = x - c_q`: the alternating sub-bisimulation function
  [:math:`\\mathcal V_i`]; :math:`r`: level, :math:`\\|d\\|_P = \\sqrt{V(d)} \\le r`;
  :math:`\\varepsilon`: precision (Euclidean).
- :math:`L_x, L_w`: matrices with :math:`|f(x, u, w) - f(x', u, w')| \\le L_x |x - x'| +
  L_w |w - w'|` componentwise; :math:`\\varrho_x, \\varrho_w`: half-widths of the boxes around the
  samples.
- Source constants (its Def. 4 and Thm. 2): :math:`\\alpha, \\gamma, \\psi, \\rho`,
  :math:`\\mu, \\varpi`, :math:`\\mathscr L, \\sigma`.

What the source gives and what ddma builds (theory register R-0161)
-------------------------------------------------------------------

The source fits :math:`\\mathcal V_i` on samples by a linear program and checks
:math:`\\mu_i + \\mathscr L_i \\sigma_i \\le 0`. This condition says nothing about the precision:
with a constant among the basis functions, as in all its case studies, it can be met for **every**
agent, by a function whose relation is all of :math:`X_i \\times \\hat X_i`
(:func:`constant_certificate`). The three printed functions are of this kind: their precision is
larger than the state set (:func:`least_source_precision`). The network's precision also grows with
the square root of the number of agents.

ddma keeps the idea (single agents, one worst case over all coupling values, samples on a grid and
Lipschitz constants) and changes four things (:func:`build_agent_model`):

1. no constant term, and the precision itself is minimised: the smallest level that a step does not
   leave, which only needs samples near each cell centre;
2. one value :math:`\\hat w` instead of a grid of :math:`\\hat W_i`. The relation holds for
   every :math:`w` anyway, and the error is halved;
3. the relation is kept agent by agent (:class:`NetworkModel`), so that the precision of an agent
   does not depend on the number of agents;
4. a step may leave :math:`X_i`: the symbolic transition is then missing, and the safe sets of the
   controllers are shrunk by the precision. The source assumes :math:`f_i(X_i, U_i, W_i) \\subseteq
   X_i`, which fails in its case studies.

Limits. The agents must forget their initial state by themselves. For models with one successor per
state and input, as here and in the source, an arbitrary signal from the neighbours has a price that
no function and no amount of data removes, as long as agent and model get the same inputs
(:func:`coupling_floor`). A model with sets of successors (:mod:`ddma.methods.symbolic`, with the
neighbours as a disturbance) has neither limit, but its successors are uncertain. The Lipschitz
constants are given, not estimated.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core import Box, Citation, Guarantee, Network
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from .sampled_bisimulation import (
    SampledSafetyController,
    _cell_index,
    _grid_points,
    _Separable,
    _shape,
    safety_controller,
)
from .sampled_random_bisimulation import _shapes

__all__ = [
    "AgentModel",
    "NetworkModel",
    "NetworkSafetyController",
    "build_agent_model",
    "build_network_model",
    "constant_certificate",
    "coupling_floor",
    "least_source_precision",
    "source_precision",
    "source_program",
]

SNL = "samari2026smallgain"
SURVEY = "samari2026datadriven"
TABUADA = "tabuada2009verification"
ROUNDING = 1e-12  # relative, added to computed levels
MAX_VALUES = 2e8  # state samples x inputs x coupling samples x state dimension


# ---------------------------------------------------------------- the source's formulas
def source_precision(alpha: float, gamma: float, psi: float, eta: float = 1.0) -> float:
    """Theorem 1 of the source: :math:`\\varepsilon = \\sqrt{\\psi / ((1 - \\gamma) \\eta
    \\alpha)}`, for :math:`0 < \\eta < 1`; ``eta = 1`` gives the infimum. For a network,
    :math:`\\psi` is the sum over the agents (Thm. 2)."""
    if not (alpha > 0 and 0 < gamma < 1 and psi >= 0 and 0 < eta <= 1):
        raise ValueError("need alpha > 0, 0 < gamma < 1, psi >= 0 and 0 < eta <= 1")
    return math.sqrt(psi / ((1 - gamma) * eta * alpha))


def least_source_precision(
    v_min: float, v_pair: float, mu: float, alpha: float, gamma: float, varpi: float = 0.0,
    agents: int = 1,
) -> float:  # fmt: skip
    """The least precision that Theorem 1 of the source can give for a solution of its program (14)
    of which :math:`\\psi` is not printed (R-0161, item 2).

    ``v_min``: a lower bound of :math:`\\mathcal V_i` over all pairs of states after a step;
    ``v_pair``: the value of :math:`\\mathcal V_i` at one sampled pair. Constraint (14c) there gives
    :math:`\\psi_i \\ge v_{\\min} - \\gamma v_{pair} - \\mu - \\varpi`. ``agents``: number of equal
    agents."""
    psi = v_min - gamma * v_pair - mu - varpi
    return source_precision(alpha, gamma, agents * max(psi, 0.0))


def constant_certificate(diameter: float, sigma: float, gamma: float, varpi: float = 1e-6) -> dict:
    """A solution of the source's program that meets its condition (16) for **every** agent
    (R-0161, item 1): :math:`\\mathcal V_i \\equiv c`, :math:`\\alpha = 1`, :math:`\\rho = 0`.

    ``diameter``: largest distance of a state to a symbolic state; ``sigma``: the largest
    distance to a sample. Returned: ``c``, ``alpha``, ``psi``, ``mu``, the Lipschitz constant
    ``lipschitz`` and the precision ``epsilon``, which is never smaller than ``diameter``."""
    if not (diameter > 0 and sigma >= 0 and 0 < gamma < 1 and varpi > 0):
        raise ValueError("need diameter, varpi > 0, sigma >= 0 and 0 < gamma < 1")
    L = 2.0 * diameter  # of ||x - x_hat||^2; the constant function adds nothing
    c = diameter**2 + L * sigma + varpi
    mu = diameter**2 - c
    psi = (1 - gamma) * c - mu
    return {
        "c": c, "alpha": 1.0, "psi": psi, "mu": mu, "lipschitz": L, "varpi": varpi,
        "epsilon": source_precision(1.0, gamma, psi),
    }  # fmt: skip


def source_program(d, d_next, dw, terms, gamma: float, coef_bound: float | None = None):
    """The source's sampled program (14) for given pairs of states, with a constant term.

    ``d`` (K, n): :math:`x^z - \\hat x` per sampled triple (sample, symbolic state, input);
    ``d_next`` (K, n): the difference after the step; ``dw`` (K, p): :math:`w^z - \\hat w`;
    ``terms``: the powers (i, k) of :math:`\\mathcal V = \\sum_j q_j d_{i_j}^{k_j} + q_0`;
    ``coef_bound``: a bound on every constant (``None``: none, as printed). :math:`\\alpha = 1` is
    fixed; without ``coef_bound`` this only scales the solution. Returns the
    constants as a dict, or None when the program has no minimum: without bounds on the constants it
    never has one (R-0161, item 1). The source's Remark 15 mentions such bounds."""
    from scipy.optimize import linprog

    d, d_next = np.atleast_2d(np.asarray(d, float)), np.atleast_2d(np.asarray(d_next, float))
    w2 = np.sum(np.atleast_2d(np.asarray(dw, float)) ** 2, axis=1)
    F, G = (_Separable(terms, np.zeros(len(terms))).features(v) for v in (d, d_next))
    K, one, zero = len(d), np.ones((len(d), 1)), np.zeros((len(d), 1))
    # unknowns: q_1..q_z, q_0, psi, rho, mu, varpi
    A = np.vstack([
        np.hstack([-F, zero, zero, -one, zero]),
        np.hstack([-F, zero, zero, -one, zero]),
        np.hstack([G - gamma * F, -one, -w2[:, None], -one, zero]),
        np.hstack([0 * F, zero, w2[:, None], zero, -one]),
    ])  # fmt: skip
    b = np.concatenate([np.zeros(K), -np.sum(d * d, axis=1), np.zeros(2 * K)])
    B, z = coef_bound, F.shape[1]
    lower = None if B is None else -B
    bounds = [(lower, B)] * z + [(0, B), (0, B), (None, None), (0, None)]
    cost = np.zeros(z + 4)
    cost[-2:] = 1.0
    r = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if r.status == 3:
        return None
    if r.status != 0:
        raise RuntimeError(f"linear program failed: {r.message}")
    psi, rho, mu, varpi = r.x[z:]
    return {
        "q": r.x[: z - 1], "constant": r.x[z - 1], "alpha": 1.0, "gamma": float(gamma),
        "psi": psi, "rho": rho, "mu": mu, "varpi": varpi,
        "epsilon": source_precision(1.0, gamma, psi),
    }  # fmt: skip


def coupling_floor(a: float, b: float, radius: float) -> float:
    """What the unknown couplings cost at least (R-0161, item 5): for one agent
    :math:`x^+ = a x + b w + g(u)`, :math:`|a| < 1`, and :math:`w` anywhere in an interval of
    half-width ``radius``. A symbolic model whose successor depends on its state and input alone
    cannot have a relation with the agent, both under the same inputs, of a precision below
    :math:`|b| \\cdot radius / (1 - |a|)`, as long as the runs stay in X. A feedback between the
    model's input and the agent's could do better."""
    if not (abs(a) < 1 and radius >= 0):
        raise ValueError("need |a| < 1 and radius >= 0")
    return abs(b) * radius / (1 - abs(a))


# ---------------------------------------------------------------- one agent
def _corner_norm(half, P) -> float:
    """The largest :math:`\\|d\\|_P` over the box :math:`|d| \\le half` (at a corner)."""
    n = len(half)
    E = np.array(list(itertools.product((1.0, -1.0), repeat=n)))[: 2 ** (n - 1)] * half
    return float(np.sqrt(np.einsum("ki,ij,kj->k", E, P, E).max()))


def _bound_matrix(L, n: int, m: int, name: str) -> np.ndarray:
    A = np.asarray(L, float)
    if A.shape != (n, m) or not np.all(np.isfinite(A)) or np.any(A < 0):
        raise ValueError(f"{name} must be a finite, non-negative matrix of shape ({n}, {m})")
    return A


def _bounded(B: Box, name: str) -> tuple:
    lo, hi = np.asarray(B.lo, float), np.asarray(B.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)):
        raise ValueError(f"{name} must be a bounded box")
    return lo, hi


@dataclass(frozen=True, eq=False)
class AgentModel:
    """Symbolic model of one agent with its relation (:func:`build_agent_model`).

    ``points`` (M, n): cell centres; ``inputs`` (k, m); ``successor`` (M, k): the cell of
    :math:`f(c_q, u_p, \\hat w)`, -1 when it leaves X; ``domain`` X; ``couplings`` W; ``w_hat``;
    ``P``, ``level`` r; ``slack``: the part of the level that covers the states and coupling
    values between the samples, for one step; ``n_state_samples``, ``n_coupling_samples``."""

    points: np.ndarray
    inputs: np.ndarray
    successor: np.ndarray
    domain: Box
    couplings: Box
    w_hat: np.ndarray
    shape: tuple
    P: np.ndarray
    level: float
    slack: float
    L_x: np.ndarray
    L_w: np.ndarray
    n_state_samples: int
    n_coupling_samples: int
    lipschitz_certified: bool = True
    tried: tuple = field(default=(), repr=False)

    @property
    def rho(self) -> float:
        """The level of V, so the relation is :math:`\\{V \\le \\rho\\}`, :math:`\\rho = r^2`."""
        return self.level**2

    @property
    def eps(self) -> float:
        """Precision: largest Euclidean distance of related states."""
        return float(self.level / math.sqrt(np.linalg.eigvalsh(self.P)[0]))

    @property
    def halfwidths(self) -> np.ndarray:
        """Largest distance of related states in each coordinate."""
        return self.level * np.sqrt(np.diag(np.linalg.inv(self.P)))

    @property
    def informative(self) -> bool:
        """False when the relation allows an error as large as X in some coordinate from the
        middle of X: it then gives no safety controller for any set inside X."""
        w = np.asarray(self.domain.hi, float) - np.asarray(self.domain.lo, float)
        return bool(np.all(2 * self.halfwidths < w))

    @property
    def n_states(self) -> int:
        """Number of symbolic states."""
        return len(self.points)

    @property
    def n_inputs(self) -> int:
        """Number of symbolic inputs."""
        return len(self.inputs)

    @property
    def n_simulations(self) -> int:
        """Runs of the agent for one step: samples and cell centres, per input."""
        return (self.n_state_samples * self.n_coupling_samples + self.n_states) * self.n_inputs

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model as the shared finite contract (one successor per enabled pair)."""
        return DeterministicTransitions(self.successor)

    def relation(self) -> Relation:
        """:math:`\\{(x, q) : \\|x - c_q\\|_P \\le r\\}`: an approximate alternating simulation of
        the symbolic model by the agent, input ``p`` answered by ``inputs[p]``, for every
        coupling signal in W and as long as the agent's state is in X."""
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.eps),
            witness=BallWitness(self.points, self.level, P=self.P),
            interface=InputPoints(self.inputs),
        )

    @property
    def assumptions(self) -> tuple:
        """What the relation assumes about the agent."""
        return (
            Assumption(
                "agent_lipschitz",
                "|f(x, u, w) - f(x', u, w')| <= L_x |x - x'| + L_w |w - w'| componentwise on "
                "X x W, for each input",
                parameters={"L_x": self.L_x, "L_w": self.L_w},
                certified=self.lipschitz_certified,
            ),
            Assumption(
                "coupling_signal",
                "the signal the agent gets from the other agents lies in W at every step",
                parameters={
                    "w_lo": np.asarray(self.couplings.lo, float),
                    "w_hi": np.asarray(self.couplings.hi, float),
                },
            ),
            Assumption("no_other_disturbance", "nothing else acts on the agent; exact runs"),
            Assumption(
                "domain",
                "the relation is claimed for states in X; a successor outside X is still within "
                "the bound, but its own successors are not covered (the safety synthesis keeps "
                "related states in X)",
            ),
            Assumption(
                "rounding", "floating-point rounding is not certified", certified=False
            ),
        )  # fmt: skip

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0161, item 3)."""
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=self.assumptions,
            sources=(
                Citation(SNL, "Defs. 4 and 5, Sec. IV"),
                Citation(SURVEY, "Thm. 2, (8)"),
            ),
            results=("R-0161",),
            status="new_unproven",
            note="smallest level kept by every step near a cell centre, no constant term; ddma's "
            "[elementary] steps, R-0161",
        )

    def as_abstraction(self, system):
        """The record view for one agent; ``system`` is the agent with the coupling signal as
        its disturbance (:func:`ddma.core.guarantee._views.lattice_as_abstraction`)."""
        from ..core.guarantee._views import lattice_as_abstraction

        return lattice_as_abstraction(
            self, system, points=self.points, inputs=self.inputs, name="ddma.sampled_network",
            parameters={"cells": list(self.shape), "eps": self.eps,
                        "n_simulations": self.n_simulations},
        )  # fmt: skip


def _least_level(succ_points, on, F, offsets, keys, P, start, stretch, slack, stop):
    """The least level r with: ||x - c_q||_P <= r implies ||f(x, u_p, w) - c_delta(q, p)||_P <= r.

    ``F`` (samples, k, K_w, n): successors of the state samples; ``keys``: the distinct vectors
    from a cell centre to a sample; ``offsets(j)``: the pairs (cell, sample) with vector ``j``.
    Taken in the order of their norm, so that the level found so far says when to stop."""
    norm = np.sqrt(np.einsum("ki,ij,kj->k", keys, P, keys))
    r = start
    for j in np.argsort(norm, kind="stable"):
        if norm[j] > (r + stretch) * (1 + ROUNDING):
            break
        q, s = offsets(j)
        d = F[s] - succ_points[q][:, :, None, :]
        v = np.einsum("...i,ij,...j->...", d, P, d).max(axis=2)
        v = v[on[q]]
        if v.size:
            r = max(r, float(np.sqrt(max(v.max(), 0.0))) * (1 + ROUNDING) + slack)
        if r > stop:
            return None
    return r


def build_agent_model(
    step: Callable,
    X: Box,
    W: Box,
    inputs,
    cells,
    L_x,
    L_w,
    *,
    w_hat=None,
    samples: int | Sequence[int] = 3,
    coupling_samples: int | Sequence[int] = 5,
    shapes: Sequence | None = None,
    lipschitz_certified: bool = True,
    max_values: float = MAX_VALUES,
) -> AgentModel:
    """Symbolic model of one agent from runs of the agent alone (R-0161, item 3).

    ``step(x, u, w) -> x+``: the agent, with rows of states and coupling values and one input.
    ``X``, ``W``: boxes of its states and of the coupling signal; an edge of W may have length 0,
    and W may have no axis (an agent without neighbours).
    ``inputs`` (k, n_u); ``cells`` per axis. ``L_x`` (n, n), ``L_w`` (n, p): bounds of the absolute
    partial derivatives of f on X x W, for every input. ``samples``: state samples per cell and
    axis; ``coupling_samples``: values of w per axis (the more, the less ``L_w`` matters).
    ``w_hat``: the coupling value of the symbolic model (default: the centre of W). ``shapes``:
    matrices P to try (default: the identity and matrices fitted to a linear model of the
    samples); the one with the smallest precision is kept, and the choice needs no confidence,
    since the level is proven for each of them."""
    lo, hi = _bounded(X, "X")
    wlo, whi = _bounded(W, "W")
    if np.any(lo >= hi):
        raise ValueError("X must have interior points")
    n, a = len(lo), hi - lo
    L_x = _bound_matrix(L_x, n, n, "L_x")
    L_w = _bound_matrix(L_w, n, len(wlo), "L_w")
    shape, per_cell = _shape(cells, n), _shape(samples, n)
    wshape = _shape(coupling_samples, len(wlo))
    wshape = tuple(1 if whi[j] == wlo[j] else k for j, k in enumerate(wshape))
    U = np.asarray(inputs, float)
    if U.ndim != 2 or not len(U):
        raise ValueError("inputs must have shape (k, n_u): one row per input")
    w_hat = (wlo + whi) / 2 if w_hat is None else np.asarray(w_hat, float).reshape(-1)
    if w_hat.shape != wlo.shape or np.any(w_hat < wlo) or np.any(w_hat > whi):
        raise ValueError("w_hat must be a point of W")
    fine = tuple(s * m for s, m in zip(shape, per_cell))
    n_s, n_w = math.prod(fine), math.prod(wshape)
    if float(n_s) * n_w * len(U) * n > max_values:
        raise ValueError(
            f"{n_s} state samples x {n_w} coupling values x {len(U)} inputs exceed max_values = "
            f"{max_values:g}: take fewer cells or samples"
        )
    c, xs = _grid_points(X, shape), _grid_points(X, fine)
    ws = _grid_points(W, wshape) if len(wlo) else np.empty((1, 0))

    def run(x, u, w):
        y = np.asarray(step(x, u, w), float).reshape(-1, n)
        if len(y) != len(x) or not np.all(np.isfinite(y)):
            raise ValueError("the step map must return one finite successor per row")
        return y

    succ = np.empty((len(c), len(U)), np.int64)
    F = np.empty((n_s, len(U), n_w, n))
    for p, u in enumerate(U):
        succ[:, p] = _cell_index(run(c, u, np.tile(w_hat, (len(c), 1))), lo, a, shape)
        F[:, p] = run(np.repeat(xs, n_w, 0), u, np.tile(ws, (n_s, 1))).reshape(n_s, n_w, n)
    if not np.any(succ >= 0):
        raise ValueError("every cell centre leaves X under every input")
    half = a / np.array(shape) / 2
    rx, rw = a / np.array(fine) / 2, (whi - wlo) / np.array(wshape) / 2
    dev = L_x @ rx + L_w @ rw  # a step between the samples differs by at most this

    # cell k has centre (2 k + 1) a / (2 shape), sample j lies at (2 j + 1) a / (2 fine)
    fine_a, cell_a = np.array(fine), np.array(per_cell)
    span = [np.arange(-m * (s - 1), m * s) for s, m in zip(shape, per_cell)]
    shift = np.stack(np.meshgrid(*span, indexing="ij"), -1).reshape(-1, n)
    keys = (2 * shift + 1 - cell_a) * a / (2 * fine_a)
    qi = np.stack(np.unravel_index(np.arange(len(c)), shape), -1)

    def offsets(j):
        k = qi * cell_a + shift[j]
        ok = np.all((k >= 0) & (k < fine_a), axis=1)
        return np.flatnonzero(ok), np.ravel_multi_index(tuple(k[ok].T), fine)

    if shapes is None:
        shapes = [np.eye(n)]
        if n > 1:
            y = F.mean(axis=2) - F.mean(axis=(0, 2))
            A = np.linalg.lstsq(xs - xs.mean(0), y.reshape(n_s, -1), rcond=None)[0]
            A = A.reshape(n, len(U), n).mean(axis=1).T
            shapes = list(_shapes(A))
    points = c[succ]  # rows with succ = -1 are masked by ``on``
    best, tried = None, []
    for P in shapes:
        P = np.asarray(P, float)
        ev = np.linalg.eigvalsh(P) if P.shape == (n, n) and np.allclose(P, P.T) else [0.0]
        if not ev[0] > 0:
            raise ValueError(f"every shape must be a symmetric positive definite ({n}, {n}) matrix")
        root = math.sqrt(ev[0])
        stop = np.inf if best is None else best[0] * root
        r = _least_level(
            points, succ >= 0, F, offsets, keys, P, _corner_norm(half, P) * (1 + ROUNDING),
            _corner_norm(rx, P), _corner_norm(dev, P), stop,
        )  # fmt: skip
        eps = math.inf if r is None else r / root
        tried.append(eps)
        if best is None or eps < best[0]:
            best = (eps, P, r, _corner_norm(dev, P))
    _, P, r, slack = best
    return AgentModel(
        c, U, succ, X, W, w_hat, shape, P, r, slack, L_x, L_w, n_s, n_w,
        bool(lipschitz_certified), tuple(tried),
    )  # fmt: skip


# ---------------------------------------------------------------- the network
@dataclass(frozen=True, eq=False)
class _Product:
    """The product model of a small network, as the record view needs it."""

    successor: np.ndarray
    guarantee: Guarantee

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        return DeterministicTransitions(self.successor)


@dataclass(frozen=True, eq=False)
class NetworkModel:
    """Symbolic model of a network: the models of its agents side by side (R-0161, item 4).

    ``models``: the distinct agent models; ``which`` (N,): the model of each agent (default:
    one agent per model). The network's state is the stack of the agents' states, in order, and
    so is its input; ``state_index``, ``input_index`` (one index list per agent, as in
    :class:`~ddma.core.Network`) give another order. :func:`build_network_model` reads all of this
    from a network; without one, agents whose wiring is unknown can be put side by side here. The
    couplings may be any functions as long as the signal of each agent lies in its W
    whenever all states lie in their X; ddma cannot check this without knowing them."""

    models: tuple
    which: np.ndarray | None = None
    state_index: tuple | None = None
    input_index: tuple | None = None

    def __post_init__(self):
        models = tuple(self.models)
        if not models:
            raise ValueError("a network needs at least one agent model")
        which = np.arange(len(models)) if self.which is None else np.asarray(self.which)
        if which.ndim != 1 or not which.size or not np.issubdtype(which.dtype, np.integer):
            raise ValueError("which must hold one model number per agent")
        if which.min() < 0 or which.max() >= len(models):
            raise ValueError("which names a model that does not exist")
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "which", which)
        for name, sizes in (
            ("state_index", [models[k].points.shape[1] for k in which]),
            ("input_index", [models[k].inputs.shape[1] for k in which]),
        ):
            given = getattr(self, name)
            if given is None:
                ends = np.cumsum(sizes)
                idx = tuple(np.arange(e - s, e) for s, e in zip(sizes, ends))
            else:
                idx = tuple(np.asarray(i, np.int64).reshape(-1) for i in given)
                if [len(i) for i in idx] != sizes or not np.array_equal(
                    np.sort(np.concatenate(idx)), np.arange(sum(sizes))
                ):
                    raise ValueError(f"{name} must split the coordinates among the agents")
            object.__setattr__(self, name, idx)

    @property
    def n_agents(self) -> int:
        """Number of agents."""
        return len(self.which)

    @property
    def eps_agent(self) -> float:
        """Largest error of one agent (Euclidean); it does not depend on the number of agents."""
        return max(self.models[k].eps for k in np.unique(self.which))

    @property
    def eps(self) -> float:
        """Euclidean error of the whole state: the root of the sum of the squares."""
        e = np.array([m.eps for m in self.models])
        return float(np.sqrt(np.sum(e[self.which] ** 2)))

    @property
    def domain(self) -> Box:
        """The box of all states, in the network's order."""
        n = sum(len(i) for i in self.state_index)
        lo, hi = np.empty(n), np.empty(n)
        for k, i in zip(self.which, self.state_index):
            lo[i], hi[i] = self.models[k].domain.lo, self.models[k].domain.hi
        return Box(lo, hi)

    def _agent_guarantees(self) -> tuple:
        """The guarantees of the distinct models, the least precise first."""
        used = [self.models[k] for k in np.unique(self.which)]
        return tuple(m.guarantee for m in sorted(used, key=lambda m: -m.eps))

    def assumptions(self) -> tuple:
        """The assumption about the couplings."""
        return (
            Assumption(
                "couplings",
                "whenever every agent's state lies in its X, the signal of every agent lies in "
                "its W (the couplings may be unknown otherwise)",
            ),
        )

    def guarantee(self, max_states: float = 1e6) -> Guarantee:
        """The guarantee of the product relation: each agent related to its own model. For the
        small networks of :meth:`relation` only, since it holds the product model; the guarantee of
        a large network is the one of its controller (:meth:`safety`), agent by agent."""
        return self._guarantee(self.relation(max_states))

    def _guarantee(self, relation) -> Guarantee:
        return Guarantee(
            RelationHolds(relation),
            assumptions=self.assumptions(),
            sources=(Citation(SNL, "Thm. 2"),),
            depends_on=self._agent_guarantees(),
            results=("R-0161",),
            status="new_unproven",
            note="kept agent by agent, so the error of one agent does not grow with their number",
        )

    def _product(self, max_states: float):
        """Cell centres, inputs and transitions of the product model, in the network's order."""
        ms = [self.models[k] for k in self.which]
        if any(m.points.shape[1] != 1 for m in ms):
            raise ValueError("the product record is available for agents with one state each")
        N = math.prod(m.n_states for m in ms)
        K = math.prod(m.n_inputs for m in ms)
        if N * K > max_states:
            size = sum(math.log10(m.n_states * m.n_inputs) for m in ms)
            raise ValueError(
                f"the product of the {len(ms)} models has about 1e{size:.0f} pairs of state and "
                f"input, more than max_states = {max_states:g}; the controller (safety) states the "
                "guarantee of a large network agent by agent"
            )
        qs = np.unravel_index(np.arange(N), [m.n_states for m in ms])
        ps = np.unravel_index(np.arange(K), [m.n_inputs for m in ms])
        pts = np.empty((N, len(ms)))
        U = np.empty((K, sum(m.inputs.shape[1] for m in ms)))
        succ, dead = np.zeros((N, K), np.int64), np.zeros((N, K), bool)
        for m, q, p, i, j in zip(ms, qs, ps, self.state_index, self.input_index):
            pts[:, i], U[:, j] = m.points[q], m.inputs[p]
            s = m.successor[q[:, None], p[None, :]]
            dead |= s < 0
            succ = succ * m.n_states + s
        eps = np.empty(len(ms))
        for m, i in zip(ms, self.state_index):
            eps[i] = m.eps
        return pts, U, np.where(dead, -1, succ), eps

    def relation(self, max_states: float = 1e6) -> Relation:
        """The relation of the product model, for agents with one state each: every agent within
        its own precision."""
        pts, U, _, eps = self._product(max_states)
        return self._relation(pts, U, eps)

    @staticmethod
    def _relation(pts, U, eps) -> Relation:
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(eps),
            witness=BallWitness(pts, 1.0, norm="inf", scale=eps),
            interface=InputPoints(U),
        )

    def as_abstraction(self, system, max_states: float = 1e6):
        """The record of a small network (at most ``max_states`` states times inputs of the product;
        agents with one state each). ``system``: the network, without inputs from outside other
        than the agents' inputs."""
        from ..core.guarantee._views import lattice_as_abstraction

        pts, U, succ, eps = self._product(max_states)
        return lattice_as_abstraction(
            _Product(succ, self._guarantee(self._relation(pts, U, eps))), system,
            points=pts, inputs=U, name="ddma.sampled_network",
            parameters={"agents": self.n_agents, "eps_agent": self.eps_agent},
        )  # fmt: skip

    def safety(self, safe: Box | None = None) -> NetworkSafetyController:
        """Local controllers that keep every agent in its part of the box ``safe`` (default: X),
        each found on the agent's own model (Tabuada 2009, Thm. 6.6)."""
        dom = self.domain
        safe = dom if safe is None else safe
        lo, hi = np.asarray(safe.lo, float), np.asarray(safe.hi, float)
        if lo.shape != np.shape(dom.lo):
            raise ValueError("safe must be a box of the network's states")
        found, local = {}, []
        for k, i in zip(self.which, self.state_index):
            key = (int(k), tuple(lo[i]), tuple(hi[i]))
            if key not in found:
                found[key] = (len(found), safety_controller(self.models[k], Box(lo[i], hi[i])))
            local.append(found[key][0])
        return NetworkSafetyController(
            self, Box(lo, hi), tuple(c for _, c in found.values()), np.array(local)
        )


def build_network_model(net: Network, inputs, cells, L_x, L_w, **settings) -> NetworkModel:
    """The symbolic models of all parts of a :class:`~ddma.core.Network` in discrete time, each from
    runs of that part alone (:func:`build_agent_model`).

    Part ``i`` is run from the box of its state set, with its disturbance :math:`w_i` (what it
    receives) anywhere in the box of its disturbance set. Every part must receive the inputs that
    it decides, unchanged (:attr:`~ddma.core.Network.own_inputs`). Which part reads which is not
    used. That the couplings only send values from these sets while all states are in theirs stays
    an assumption of the result; :func:`~ddma.core.split_system` builds the sets so that it holds.
    ``inputs``, ``L_x``, ``L_w``: one entry per part; ``cells`` and the other settings of
    :func:`build_agent_model` are the same for all parts, ``cells`` may also be a list with one
    entry per part. Parts given as one and the same record with equal entries share one model."""
    N = len(net.components)
    net.require_plain("a model per part")
    if not net.own_inputs:
        raise ValueError(
            "every part must receive exactly the inputs that it decides (input_index), unchanged"
        )
    cells = cells if isinstance(cells, list) else [cells] * N
    for name, given in (("inputs", inputs), ("cells", cells), ("L_x", L_x), ("L_w", L_w)):
        if len(given) != N:
            raise ValueError(f"{name} needs one entry per part ({N}), got {len(given)}")
    models, which, made = [], [], {}
    for i, part in enumerate(net.components):
        entry = inputs[i], cells[i], L_x[i], L_w[i]
        key = (id(part), *((np.shape(a), np.asarray(a, float).tobytes()) for a in entry))
        if key not in made:
            if part.n_w and part.disturbance is None:
                raise ValueError(f"part {net.names[i]!r} needs a set for what it receives")
            W = part.disturbance.support.box_hull() if part.n_w else Box(np.zeros(0), np.zeros(0))
            X = part.state_space.box_hull()
            made[key] = len(models)
            models.append(build_agent_model(part.step, X, W, *entry, **settings))
        which.append(made[key])
    return NetworkModel(tuple(models), np.array(which), net.state_index, net.input_index)


@dataclass(frozen=True, eq=False)
class NetworkSafetyController:
    """Local safety controllers of a :class:`NetworkModel`: agent ``i`` uses only its own state and
    ``controllers[which[i]]``. A network state is covered when **every** agent's state is, since an
    agent that leaves X may send a signal outside the W of the others."""

    network: NetworkModel
    safe: Box
    controllers: tuple[SampledSafetyController, ...]
    which: np.ndarray

    def _groups(self):
        for g, ctrl in enumerate(self.controllers):
            agents = np.flatnonzero(self.which == g)
            xi = np.array([self.network.state_index[i] for i in agents])
            ui = np.array([self.network.input_index[i] for i in agents])
            yield ctrl, xi, ui

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``: an input that keeps the network safe (NaN where the
        state is not covered)."""
        x = np.atleast_2d(np.asarray(x, float))
        n = sum(len(i) for i in self.network.state_index)
        if x.ndim != 2 or x.shape[1] != n:
            raise ValueError(f"the network has {n} states: x must have shape (k, {n})")
        u = np.empty((len(x), sum(len(i) for i in self.network.input_index)))
        has = np.ones(len(x), bool)
        for ctrl, xi, ui in self._groups():
            v, ok = ctrl.safe_inputs(x[:, xi].reshape(-1, xi.shape[1]))
            u[:, ui.reshape(-1)] = v.reshape(len(x), ui.size)
            has &= ok.reshape(len(x), len(xi)).all(axis=1)
        u[~has] = np.nan
        return u, has

    def safe_input(self, x) -> np.ndarray:
        """The input of :meth:`safe_inputs` alone."""
        return self.safe_inputs(x)[0]

    def __call__(self, x):
        return self.safe_input(x)

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is a state from which safety is guaranteed."""
        return self.safe_inputs(x)[1]

    @property
    def n_winning(self) -> int:
        """Winning cells of the local models together, 0 when one agent has none."""
        w = [c.n_winning for c in self.controllers]
        return int(sum(w)) if min(w) else 0

    @property
    def guarantee(self) -> Guarantee:
        """Every agent stays in its part of ``safe`` for ever, from :meth:`contains`."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=self.network.assumptions(),
            sources=(Citation(TABUADA, "Thm. 6.6"), Citation(SNL, "Sec. V")),
            depends_on=self.network._agent_guarantees(),
            results=("R-0161", "R-0091"),
            status="new_unproven",
            note="all agents together: while all states are in X every signal is in its W, so "
            "every agent stays related to a winning cell, and all states are in X again "
            "[elementary, R-0161 item 4]",
        )
