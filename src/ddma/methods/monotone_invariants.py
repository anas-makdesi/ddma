"""Invariant sets of monotone systems from their corners: check one, grow one, find the largest.

Source: A. Saoud, M. Arcak, "Characterization, verification and computation of robust controlled
invariants for monotone dynamical systems", arXiv 2306.13822v1 (2023)
[`saoud2023characterization`], read in full 2026-12-26.

Setting (Sec. 2.3, Def. 4): :math:`x^+ = f(x, u, d)` whose next state grows with the state in an
order :math:`\\preceq`, here :math:`\\sigma_i x_i \\le \\sigma_i y_i`; perhaps also with the input
and the disturbance. The safe set is lower closed: with a safe state, everything below it is safe.

- **Check** (Prop. 6, Alg. 1): a lower set :math:`K = \\bigcup_j {\\downarrow} a_j` can be kept if
  and only if at every corner :math:`a_j` some input keeps the next state in :math:`K` under the
  largest disturbance. With an input order the least input is enough. :func:`check_lower_set` asks
  the rule ``"pieces"`` of :func:`ddma.core.check_certificate`.
- **Grow** (Def. 7, Prop. 7 (ii)): if a run :math:`x_0, x_1, \\dots, x_N` stays safe and
  :math:`x_N \\preceq x_k` for some :math:`k < N`, then :math:`\\bigcup_{k<N} {\\downarrow} x_k`
  can be kept. :func:`feasible_run` looks for such a run, :func:`corner_above` for a set with
  one corner.
- **Largest set** (Alg. 2): the states are searched by bisection. :func:`largest_invariant`.

**Where Algorithm 2 needs a condition that the source does not state.** It calls a state lost when
every input *sequence* leads out of the safe set for some disturbance, and concludes that the
state, and everything above the states of its runs, is not in the largest invariant set. A
controller that sees the state can do better than a fixed sequence. The conclusion holds if there is
one largest disturbance (Prop. 10) and the runs are those of this disturbance, which is what this
module asks for. A counterexample with two is item 7 of R-0309. `sadraddini2019formal` has the
same assumption (one maximal disturbance) from the start.

A slip in the printed Algorithm 2: lines 24 to 28 exchange :math:`F_1` and :math:`F_2`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core.bound.dynamics import PointDynamics
from ..core.capability import has
from ..core.certificate.box_union import BoxUnion, PieceInputs
from ..core.certificate.certificates import (
    Certificate,
    CertificateNotProven,
    SomeInput,
    check_certificate,
)
from ..core.certificate.decrease import barrier_decrease
from ..core.geometry.sets import Box, FiniteSet
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, ModelContainment
from ..core.system.systems import DataDrivenSystem
from ..core.system.timedomain import DiscreteTime
from .invariance import BoxEnvelope, MonotoneEnvelope, max_min_cones, maximal_points

__all__ = [
    "InvariantFront",
    "MonotoneStep",
    "PairConeModel",
    "Run",
    "box_envelope_certificate",
    "check_lower_set",
    "corner_above",
    "envelope_certificate",
    "feasible_run",
    "largest_invariant",
]

SOURCE = "saoud2023characterization"
SYNTH = "makdesi2026synthesis"
EMBED = "makdesi2026embeddings"


def _signs(s, n: int, name: str) -> np.ndarray:
    s = np.ones(n) if s is None else np.array(s, float).reshape(-1)
    if s.shape != (n,) or not np.all(np.isin(s, (-1.0, 1.0))):
        raise ValueError(f"{name} must hold {n} entries of +1 or -1")
    return s


class MonotoneStep:
    """The step :math:`f(x, u, d)` of a system that is monotone in an order (Def. 4 of the
    source), with the box of its successors read from two corners (Prop. 2) [elementary].

    ``f(x, u, d)``: successors for rows ``x`` (k, n), ``u`` (k, m), ``d`` (k, p). ``state_signs``
    :math:`\\sigma` (+1 or -1, default +1): :math:`\\sigma \\odot f` grows with
    :math:`\\sigma \\odot x`. ``input_signs``: the same for the input; **None: nothing is
    known** about the input (modes, for example), and then only single inputs can be asked for.
    ``d_least``, ``d_largest``: the disturbances with the least and the largest next state,
    for every x and u; both must be values that the
    disturbance can take (None: no disturbance). ``origin``: why f is monotone. It is an
    assumption: :meth:`violation` looks for a counterexample, nothing proves it here.
    ``one_by_one``: call f with one row at a time, so that the last digit of a row does not
    depend on the other rows."""

    #: the upper end of :meth:`successor_box` is a next state that occurs
    attains_corners = True

    def __init__(self, f: Callable, n: int, m: int, state_signs=None, input_signs=None,
                 d_least=None, d_largest=None, origin: str = "given",
                 one_by_one: bool = False):  # fmt: skip
        self.f, self.n, self.n_u = f, int(n), int(m)
        self.state_signs = _signs(state_signs, self.n, "state_signs")
        if input_signs is None and self.n_u:
            self.input_signs = None
        else:
            self.input_signs = _signs(input_signs, self.n_u, "input_signs")
        if (d_least is None) != (d_largest is None):
            raise ValueError("give both d_least and d_largest, or neither")
        empty = np.zeros(0)
        self.d_least = empty if d_least is None else np.array(d_least, float).reshape(-1)
        self.d_largest = empty if d_largest is None else np.array(d_largest, float).reshape(-1)
        if self.d_least.shape != self.d_largest.shape:
            raise ValueError("d_least and d_largest must have the same length")
        self.origin, self.one_by_one = origin, bool(one_by_one)
        self.n_evaluations = 0

    @classmethod
    def of(cls, system, state_signs=None, input_signs=None, disturbance_signs=None,
           origin: str = "given") -> MonotoneStep:  # fmt: skip
        """The step of a discrete-time system record whose disturbance set is a box and whose
        next state grows with :math:`\\rho \\odot d`, ``disturbance_signs`` :math:`\\rho` (default
        +1)."""
        if not has(system, PointDynamics):
            raise TypeError("the system must offer step(x, u, w)")
        if getattr(system, "measurement_noise", None) is not None:
            raise ValueError("the controller sees the exact state here; remove measurement_noise")
        least = largest = None
        if getattr(system, "n_w", 0):
            D = None if system.disturbance is None else system.disturbance.support
            if not isinstance(D, Box):
                raise TypeError("the disturbance set must be a box: it has one largest element")
            rho = _signs(disturbance_signs, D.dim, "disturbance_signs")
            least, largest = np.where(rho > 0, D.lo, D.hi), np.where(rho > 0, D.hi, D.lo)
            if not (np.all(np.isfinite(least)) and np.all(np.isfinite(largest))):
                raise ValueError("the disturbance set must be bounded")
        return cls(system.step, system.n_x, system.n_u, state_signs, input_signs, least, largest,
                   origin)  # fmt: skip

    def _f(self, x, u, d) -> np.ndarray:
        self.n_evaluations += len(x)
        d = np.broadcast_to(d, (len(x), d.size))
        if self.one_by_one and len(x) > 1:
            y = [self.f(x[k : k + 1], u[k : k + 1], d[k : k + 1]) for k in range(len(x))]
        else:
            y = self.f(x, u, d)
        return np.asarray(y, float).reshape(len(x), self.n)

    def highest(self, x, u) -> np.ndarray:
        """The largest next state of rows ``x`` under the inputs ``u``."""
        x, u = (np.atleast_2d(np.asarray(a, float)) for a in (x, u))
        return self._f(x, np.broadcast_to(u, (len(x), u.shape[1])), self.d_largest)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)``: the box between the least and the largest next state. A row whose
        corner is infinite gets an infinite end there, and f is not evaluated."""
        x_lo, x_hi, u_lo, u_hi = (
            np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi, u_lo, u_hi)
        )
        s, t = self.state_signs, self.input_signs
        if t is None:
            if np.any(u_lo != u_hi):
                raise ValueError(
                    "no order is known for the input, so only single inputs can be asked for: "
                    "give a finite input set, or input_signs"
                )
            t = np.ones(self.n_u)
        ends = []
        for sign, d in ((-1, self.d_least), (1, self.d_largest)):
            x = np.where(s * sign > 0, x_hi, x_lo)
            u = np.where(t * sign > 0, u_hi, u_lo)
            y = np.broadcast_to(s * sign * np.inf, x.shape).copy()
            ok = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(u), axis=1)
            if ok.any():
                y[ok] = self._f(x[ok], u[ok], d)
            ends.append(y)
        a, b = ends
        return np.where(s > 0, a, b), np.where(s > 0, b, a)

    def violation(self, states: Box, inputs=None, n: int = 2000, seed: int = 0) -> dict | None:
        """Two states (and inputs, if they are ordered) in the wrong order after one step, from
        ``n`` random pairs in the bounded box ``states``; None when none was found, which proves
        nothing."""
        rng = np.random.default_rng(seed)

        def pair(box, signs):
            a, b = rng.uniform(box.lo, box.hi, (2, n, len(box.lo)))
            same = rng.random(a.shape) < 0.5  # steps along few axes find most violations
            b = np.where(same, a, b)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            return np.where(signs > 0, lo, hi), np.where(signs > 0, hi, lo)

        x, y = pair(states, self.state_signs)
        if not self.n_u:
            u = v = np.zeros((n, 0))
        elif isinstance(inputs, FiniteSet):
            u, v = inputs.points[rng.integers(len(inputs), size=(2, n))]
            t = self.input_signs
            if t is None:
                v = u
            else:  # keep the pairs that are ordered
                v = np.where(np.all(t * u <= t * v, axis=1)[:, None], v, u)
        elif inputs is None:
            raise ValueError("give the input set")
        elif self.input_signs is None:
            u = v = rng.uniform(inputs.lo, inputs.hi, (n, self.n_u))
        else:
            u, v = pair(inputs, self.input_signs)
        a, b = self.d_least, self.d_largest
        for low, high in ((b, b), (a, b), (a, a)):
            p, q = self._f(x, u, low), self._f(y, v, high)
            wrong = self.state_signs * (p - q)
            bad = np.any(wrong > 1e-12 * (1 + np.abs(p) + np.abs(q)), axis=1)
            if bad.any():
                r = int(np.argmax(bad))
                return {"lower": (x[r], u[r], low), "upper": (y[r], v[r], high),
                        "next": (p[r], q[r])}  # fmt: skip
        return None

    def system(self, states: Box, inputs=None, time=None, name: str = "") -> DataDrivenSystem:
        """The system on the box ``states`` (unbounded below in the order, or with any lower end)
        with the inputs ``inputs`` (a box, a finite set, or None), for
        :func:`ddma.core.check_certificate`."""
        U = Box(np.zeros(0), np.zeros(0)) if inputs is None else inputs
        return DataDrivenSystem(
            states, U, model=self, time=DiscreteTime() if time is None else time, name=name
        )

    @property
    def guarantee(self) -> Guarantee:
        """The boxes contain every successor, if f is monotone as stated."""
        signs = None if self.input_signs is None else self.input_signs.tolist()
        return Guarantee(
            ModelContainment(),
            assumptions=(
                Assumption(
                    "monotone",
                    "sigma * f(x, u, d) grows with sigma * x"
                    + ("" if signs is None or not self.n_u else ", with tau * u")
                    + (", and is largest at d_largest and least at d_least"
                       if self.d_least.size else "")
                    + "; " + self.origin,
                    parameters={
                        "sigma": self.state_signs.tolist(),
                        "tau": signs,
                        "d_least": self.d_least.tolist(),
                        "d_largest": self.d_largest.tolist(),
                    },
                    source=Citation(SOURCE, "Def. 4"),
                ),
            ),
            sources=(Citation(SOURCE, "Prop. 2"),),
            note="next states of two corners; floating point, not rounded outward",
        )  # fmt: skip


# ------------------------------------------------------------------------------------ check a set


def check_lower_set(system, corners, controller=None, scale=1.0, tol: float = 1e-9) -> Certificate:
    """Algorithm 1 of the source: can the states at or below one of ``corners`` be kept?

    ``system``: from :meth:`MonotoneStep.system`; its state set is the lower closed safe set.
    Returns a :class:`~ddma.core.Certificate` with :math:`V \\le 0` on the set (then
    ``safety()`` is the statement about all runs, and ``correct(x, u)`` a safe input near a
    request). Raises :class:`~ddma.core.CertificateNotProven` with a corner from which no input
    works; then the set can't be kept (Prop. 6). ``controller``: default, some input is looked for
    at each corner."""
    signs = getattr(system.model, "state_signs", None)
    V = BoxUnion.lower_set(corners, signs, scale)
    if controller is None and system.input_space.dim:
        controller = SomeInput()
    return check_certificate(system, V, barrier_decrease(0.0), controller, rule="pieces", tol=tol)


# ----------------------------------------------------------------------------------------- runs


@dataclass(frozen=True, eq=False)
class Run:
    """The answer of :func:`feasible_run` for one first state.

    ``verdict``: ``"kept"``: :math:`\\bigcup {\\downarrow}` ``states`` (with the sets it was allowed
    to end in) can be kept, using ``inputs[k]`` below ``states[k]``; ``"lost"``: no controller keeps
    the first state safe, and the same holds for every row of ``states``; ``"open"``: the search
    ended before an answer."""

    verdict: str
    states: np.ndarray
    inputs: np.ndarray


def _input_list(model: MonotoneStep, inputs) -> np.ndarray:
    """The inputs that have to be tried (Thm. 5 (iv)): the least one if the input is ordered."""
    if not model.n_u:
        return np.zeros((1, 0))
    if inputs is None:
        raise ValueError("give the input set")
    if isinstance(inputs, FiniteSet):
        U, t = inputs.points, model.input_signs
        # the minimal elements: every other input leads to a higher next state
        return U if t is None else -t * maximal_points(-t * U)
    if model.input_signs is None:
        raise ValueError("inputs from a box need input_signs; give a finite set of inputs instead")
    u = np.where(model.input_signs > 0, inputs.lo, inputs.hi)
    if not np.all(np.isfinite(u)):
        raise ValueError("the input box has no least element")
    return u[None]


def _top(model: MonotoneStep, safe: Box) -> np.ndarray:
    """The upper ends of the safe set in ordered coordinates."""
    s = model.state_signs
    if not np.all(np.isneginf(np.where(s > 0, safe.lo, -safe.hi))):
        raise ValueError("the safe set must be lower closed in the order: no lower ends")
    return np.where(s > 0, safe.hi, -safe.lo)


def feasible_run(model: MonotoneStep, x0, safe: Box, inputs=None, steps: int = 200,
                 push=0.0, kept=None, lost=None, max_nodes: int = 20_000,
                 tol: float = 1e-9) -> Run:  # fmt: skip
    """Look for a run from ``x0`` that comes back below itself (Def. 7 of the source, open loop).

    ``safe``: the lower closed safe set. ``steps``: longest run. ``push`` :math:`\\ge 0` (per
    coordinate): continue from a state higher by this much than the true next state. A run that
    climbs towards a limit never comes back below itself; a pushed one gets past the limit
    [elementary: with :math:`f(x_k) \\preceq x_{k+1}` and :math:`f(x_{N-1}) \\preceq x_k` the
    proof of Prop. 7 is unchanged]. A state counts as lost only without push.
    ``kept``, ``lost``: corners known already; a run may end below a kept one, and is lost
    above a lost one. Several inputs are tried depth first. A state is lost only if the runs pass
    the safe set by more than ``tol`` times (1 + the size of the limit); a smaller miss may be
    rounding and leaves the answer open."""
    s = model.state_signs
    top = _top(model, safe)
    with np.errstate(invalid="ignore"):
        edge = top + tol * (1 + np.abs(top))  # infinite where top is
    U = _input_list(model, inputs)
    push = np.broadcast_to(np.asarray(push, float), (model.n,))
    if np.any(push < 0):
        raise ValueError("push must be >= 0")
    kept = np.zeros((0, model.n)) if kept is None else np.asarray(kept, float) * s
    lost = np.zeros((0, model.n)) if lost is None else np.asarray(lost, float) * s
    exact = not np.any(push)
    path = [np.asarray(x0, float).reshape(model.n) * s]  # ordered coordinates from here on
    used: list = []
    dead: list = []

    def gone(z, limit) -> bool:
        return bool(np.any(z > limit)) or bool(np.any(np.all(lost <= z, axis=1)))

    def back(rows, z) -> bool:
        return bool(np.any(np.all(rows >= z, axis=1)))

    def result(verdict, states, U_used) -> Run:
        U_used = np.array(U_used, float).reshape(len(U_used), model.n_u)
        return Run(verdict, np.array(states).reshape(len(states), model.n) * s, U_used)

    if gone(path[0], top):
        return result("lost", path, [])
    if back(kept, path[0]):
        return result("kept", [], [])
    todo = [0]  # per state of the path the next input to try
    cut, nodes = False, 0
    while path:
        j = todo[-1]
        if j == len(U):  # every input was tried
            z = path.pop()
            todo.pop()
            if used:
                used.pop()
            dead.append((z, cut))
            continue
        todo[-1] += 1
        nodes += 1
        if nodes > max_nodes:
            return result("open", path, used)
        y = model.highest((path[-1] * s)[None], U[j][None])[0] * s
        if np.any(np.isnan(y)) or np.any(np.isinf(y) & (y >= top) & np.isinf(top)):
            raise ValueError(f"the next state of {path[-1] * s} is not a finite state")
        z = y + push
        if np.all(y <= top) and (back(np.array(path), y) or back(kept, y)):
            return result("kept", path, [*used, U[j]])
        if gone(z, edge) or any(np.all(a <= z) for a, open_ in dead if not open_):
            continue
        if np.any(z > top):
            cut = True
            continue
        if len(path) >= steps:
            cut = True
            continue
        path.append(z)
        used.append(U[j])
        todo.append(0)
    if cut or not exact:
        return result("open", [dead[-1][0]], [])
    return result("lost", [a for a, _ in dead], [])


def corner_above(model: MonotoneStep, start, safe: Box, inputs=None, room=1e-3,
                 steps: int = 100_000) -> np.ndarray | None:  # fmt: skip
    """One corner :math:`a` with ``start`` :math:`\\preceq a`, the whole set
    :math:`{\\downarrow} a` safe, and the next state at or below :math:`a`; None when the search
    leaves the safe set or runs out of ``steps``.

    :math:`a \\leftarrow \\max(a, f(a) + \\text{room})` in each coordinate until
    :math:`f(a) \\preceq a`. The answer is a lower set with a single corner (Prop. 6 of
    the source), so it is checked by one step of the system, in any
    dimension. A larger ``room`` needs fewer steps and gives a larger set. Only for a system
    without inputs to choose, or with a least input."""
    s = model.state_signs
    U = _input_list(model, inputs)
    if len(U) != 1:
        raise ValueError("several inputs to choose from: use feasible_run or largest_invariant")
    top = _top(model, safe)
    z = np.asarray(start, float).reshape(model.n) * s
    for _ in range(int(steps)):
        if not np.all(z <= top):
            return None
        y = model.highest((z * s)[None], U)[0] * s
        if np.all(y <= z):
            return z * s
        if not np.all(np.isfinite(y)):
            return None
        z = np.maximum(z, y + room)
    return None


# --------------------------------------------------------------------------------- largest set


@dataclass(frozen=True, eq=False)
class InvariantFront:
    """What :func:`largest_invariant` found, for the states of the box ``region``.

    ``certificate``: the check of the set :math:`K` with corners ``corners`` (None: nothing is
    kept). ``safe``: the safe set. ``lost``: states from which no controller stays safe; everything
    above them is lost too (computed without rounding outward, see :func:`feasible_run`).
    ``open_lo``, ``open_hi``: the boxes that hold every safe state of the region that is neither in
    :math:`K` nor lost. ``precision``: where it is finite, every state that can be kept is in
    :math:`K` after moving down by at most this much in each coordinate (so :math:`K \\subseteq
    K^* \\subseteq K +` this box in the region; the source's Algorithm 2 has a ball instead of a
    box); infinite when the
    bottom of some open box was not decided. ``n_steps``: steps of the system computed."""

    region: Box
    safe: Box
    state_signs: np.ndarray
    certificate: Certificate | None
    corners: np.ndarray
    lost: np.ndarray
    open_lo: np.ndarray
    open_hi: np.ndarray
    precision: np.ndarray
    n_steps: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def guarantee(self) -> Guarantee | None:
        """Safety of every run from :math:`K` with the controller of the certificate."""
        return None if self.certificate is None else self.certificate.safety()

    def contains(self, x) -> np.ndarray:
        """Per row: whether the state is in :math:`K`."""
        X = np.atleast_2d(np.asarray(x, float))
        if self.certificate is None:
            return np.zeros(len(X), bool)
        return self.certificate.contains(X, 0.0)

    def answer_at(self, x) -> np.ndarray:
        """Per row 1 (kept), -1 (no controller stays safe from here) or 0 (not decided)."""
        X = np.atleast_2d(np.asarray(x, float))
        out = np.where(self.contains(X), 1, 0)
        s = self.state_signs
        for k in range(0, len(X), 1024):
            z = X[k : k + 1024, None, :] * s
            if len(self.lost):
                out[k : k + 1024][np.any(np.all(self.lost * s <= z, axis=2), axis=1)] = -1
        out[np.any((X < self.safe.lo) | (X > self.safe.hi), axis=1)] = -1
        return out.astype(np.int8)

    def safe_input(self, x, u=None) -> np.ndarray | None:
        """A checked input at one state, the nearest to ``u`` if given; None outside."""
        x = np.asarray(x, float).reshape(-1)
        if not self.contains(x)[0]:
            return None
        c = self.certificate.problem.controller
        if c is None:
            return np.zeros(0)
        return c.answer(x) if u is None else self.certificate.correct(x, u)


class _Front:
    """Corners of a lower set (rows of ordered coordinates), each with an input."""

    def __init__(self, n: int, m: int):
        self.Z, self.U = np.zeros((0, n)), np.zeros((0, m))
        self.clean = 0

    def add(self, Z, U) -> None:
        self.Z, self.U = np.vstack([self.Z, Z]), np.vstack([self.U, U])
        if len(self.Z) > 2 * self.clean + 64:
            self.tidy()

    def tidy(self) -> None:
        if len(self.Z):
            self.Z, k = maximal_points(self.Z, return_index=True)
            self.U = self.U[k]
        self.clean = len(self.Z)


def largest_invariant(model: MonotoneStep, safe: Box, region: Box, inputs=None, precision=0.1,
                      steps: int = 200, max_tests: int = 200_000) -> InvariantFront:  # fmt: skip
    """Algorithm 2 of the source: the largest set of the bounded box ``region`` that can be kept in
    the lower closed box ``safe``, up to ``precision`` in each coordinate (a number or one per
    coordinate).

    The region is halved where it is undecided. A box whose top is kept is kept, one whose bottom
    is lost is lost, and one that is smaller than the precision is left open. The strategy is
    bisection, not the one of the multi-criteria optimisation paper that the source adapts, with a
    guarantee of the same kind. The work grows like the area of the boundary, so this is for few
    dimensions. The result is checked once more, corner by corner
    (:func:`check_lower_set`)."""
    n, s = model.n, model.state_signs
    eps = np.broadcast_to(np.asarray(precision, float), (n,))
    if not np.all(eps > 0):
        raise ValueError("precision must be positive")
    top = _top(model, safe)
    ends = np.stack([region.lo * s, region.hi * s])
    a, b = ends.min(axis=0), ends.max(axis=0)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("the region must be bounded")
    b = np.minimum(b, top)
    if np.any(a > b):
        raise ValueError("the region has no safe state")
    before = model.n_evaluations
    kept, lost = _Front(n, model.n_u), _Front(n, 0)
    verdicts: dict = {}

    def verdict(z) -> str:
        if np.any(np.all(kept.Z >= z, axis=1)):
            return "kept"
        if np.any(np.all(-lost.Z <= z, axis=1)):
            return "lost"
        key = z.tobytes()
        if key not in verdicts:
            if len(verdicts) >= max_tests:
                return "open"
            known = {"kept": kept.Z * s, "lost": -lost.Z * s}
            r = feasible_run(model, z * s, safe, inputs, steps, **known)
            if r.verdict == "open":
                r = feasible_run(model, z * s, safe, inputs, steps, 1e-3 * eps, **known)
            verdicts[key] = r.verdict
            if r.verdict == "kept":
                kept.add(r.states * s, r.inputs)
            elif r.verdict == "lost":
                lost.add(-(r.states * s), np.zeros((len(r.states), 0)))
        return verdicts[key]

    queue, left = deque([(a, b)]), []
    while queue:
        a, b = queue.popleft()
        if verdict(b) == "kept":
            continue
        bottom = verdict(a)
        if bottom == "lost":
            continue
        if np.all(b - a <= eps) or len(verdicts) >= max_tests:
            left.append((a, b))
            continue
        j = int(np.argmax((b - a) / eps))
        mid = 0.5 * (a[j] + b[j])
        if not a[j] < mid < b[j]:
            left.append((a, b))
            continue
        b1, a2 = b.copy(), a.copy()
        b1[j] = a2[j] = mid
        queue.append((a, b1))
        queue.append((a2, b))
    kept.tidy()
    lost.tidy()
    # an open box may have been settled by a later run
    left = [(a, b) for a, b in left
            if not np.any(np.all(kept.Z >= b, axis=1)) and not np.any(np.all(-lost.Z <= a, axis=1))
            ]  # fmt: skip
    good = all(bool(np.any(np.all(kept.Z >= a, axis=1))) for a, _ in left)
    widest = np.max([b - a for a, b in left], axis=0) if left else np.zeros(n)
    lo, hi = (np.array([q[e] for q in left]).reshape(-1, n) * s for e in (0, 1))
    certificate = None
    if len(kept.Z):
        U = Box(np.zeros(0), np.zeros(0)) if inputs is None else inputs
        pieces = BoxUnion.lower_set(kept.Z * s, s)
        c = PieceInputs(pieces.lo, pieces.hi, kept.U, kept.U) if model.n_u else None
        # the same calls of f as in the search, so that rounding can't change an answer
        again = MonotoneStep(
            model.f, n, model.n_u, s, model.input_signs, model.d_least, model.d_largest,
            model.origin, one_by_one=True,
        )  # fmt: skip
        certificate = check_lower_set(again.system(safe, U), kept.Z * s, c)
        model.n_evaluations += again.n_evaluations
    return InvariantFront(
        region, safe, s, certificate, kept.Z * s, -lost.Z * s,
        np.minimum(lo, hi), np.maximum(lo, hi),
        widest if good else np.full(n, np.inf), model.n_evaluations - before,
        {"tests": len(verdicts)},
    )  # fmt: skip


# --------------------------------------------------- the IFAC 2026 envelopes as certificates


def envelope_certificate(env: MonotoneEnvelope, X, Xn, U=None, w_lo=0.0, w_hi=0.0, x_lo=None,
                         x_hi=None, tol: float = 1e-9) -> Certificate:  # fmt: skip
    """The set of :func:`ddma.monotone_envelope` (`makdesi2026synthesis`) as a certificate, checked
    again from the same data on a second way.

    The search of the envelope combines one data point per coordinate. The check here does not
    know which ones: it takes the smallest model that contains every monotone system with these
    data (:class:`ddma.MinimalSimulatingMap`, `makdesi2024datadriven`, Thm. 1), and does the
    corner test on it with every input that the envelope allows. ``x_lo``, ``x_hi``: the safe
    box, as for the envelope. With flipped coordinates the envelope itself is new, unproven
    (R-0022); this check does not use that step (R-0309, item 5)."""
    from .msm import MinimalSimulatingMap

    if not env.n_corners:
        raise ValueError("the envelope is empty")
    X, Xn = (np.asarray(a, float).reshape(len(a), -1) for a in (X, Xn))
    U = np.zeros((len(X), 0)) if U is None else np.asarray(U, float).reshape(len(X), -1)
    s, t = env.state_signs, np.asarray(env.input_signs, float)
    n, m = X.shape[1], U.shape[1]
    model = MinimalSimulatingMap(
        np.hstack([X, U]), Xn, w_lo, w_hi, signs=np.outer(s, np.concatenate([s, t]))
    )
    lo = np.full(n, -np.inf) if x_lo is None else np.broadcast_to(np.asarray(x_lo, float), (n,))
    hi = np.full(n, np.inf) if x_hi is None else np.broadcast_to(np.asarray(x_hi, float), (n,))
    inputs = Box(env.u_lo, env.u_hi) if m else Box(np.zeros(0), np.zeros(0))
    system = DataDrivenSystem(Box(lo, hi), inputs, model=model)
    controller = None
    if m:
        # the limits come from the data; only inputs of [u_lo, u_hi] are certified
        P = np.asarray(env.pairs_U, float)
        some = np.all(np.where(t > 0, P >= env.u_lo, P <= env.u_hi), axis=1)
        if not some.any():
            raise CertificateNotProven("no pair of the envelope allows an input of [u_lo, u_hi]")
        P = np.clip(P[some], env.u_lo, env.u_hi)
        T = BoxUnion.lower_set(np.asarray(env.pairs_T, float)[some], s)
        controller = PieceInputs(
            T.lo, T.hi, np.where(t > 0, env.u_lo, P), np.where(t > 0, P, env.u_hi)
        )
    V = BoxUnion.lower_set(env.corners, s)
    return check_certificate(system, V, barrier_decrease(0.0), controller, rule="pieces", tol=tol)


class PairConeModel:
    """Box dynamics from pairs of data points and bounds of the derivatives
    (`makdesi2026embeddings`, Props. 1 to 3): for the box spanned by a pair, the smallest
    box around what the growth cones of its two points allow. It answers for these boxes
    only, and gives no bound for others. The paper has no disturbance; with one, the cones are
    those of :func:`ddma.embedding_envelope`, whose guarantee says what they rest on."""

    def __init__(self, env: BoxEnvelope, X, Xn, U, A_lo, A_hi, B_lo=None, B_hi=None,
                 w_lo=0.0, w_hi=0.0):  # fmt: skip
        self.env = env
        X, Xn = (np.asarray(a, float).reshape(len(a), -1) for a in (X, Xn))
        U = np.zeros((len(X), 0)) if U is None else np.asarray(U, float).reshape(len(X), -1)
        n, m = X.shape[1], U.shape[1]
        a = np.broadcast_to(np.asarray(A_lo, float), (n, n))
        b = np.broadcast_to(np.asarray(A_hi, float), (n, n))
        if m:
            a = np.hstack([a, np.broadcast_to(np.asarray(B_lo, float), (n, m))])
            b = np.hstack([b, np.broadcast_to(np.asarray(B_hi, float), (n, m))])
        width = np.broadcast_to(np.asarray(w_hi, float) - np.asarray(w_lo, float), (n,))
        i, j = env.pairs.T
        Z = np.hstack([X, U])
        delta = (Z[j] - Z[i])[:, None, :]
        # how fast an output can grow, or fall, along the way from one point to the other
        up = np.maximum(np.maximum(delta * a, delta * b), 0.0)
        down = np.maximum(np.maximum(-delta * a, -delta * b), 0.0)
        self.hi = max_min_cones(Xn[i] + width, Xn[j] + width, up, down)
        self.lo = -max_min_cones(-(Xn[i] - width), -(Xn[j] - width), down, up)
        self.keys = {self._key(*q): k for k, q in enumerate(zip(env.lo, env.hi, env.ulo, env.uhi))}

    @staticmethod
    def _key(*parts) -> bytes:
        return (np.concatenate([np.ravel(p) for p in parts]).astype(float) + 0.0).tobytes()

    @property
    def guarantee(self) -> Guarantee:
        """What the boxes rest on: the claim and the assumptions of the envelope."""
        g = self.env.guarantee
        return Guarantee(
            ModelContainment(), assumptions=g.assumptions, sources=g.sources, status=g.status,
            note=g.note, results=g.results,
        )  # fmt: skip

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)`` for boxes of the envelope; infinite for any other box."""
        rows = zip(*(np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi, u_lo, u_hi)))
        k = np.array([self.keys.get(self._key(*r), -1) for r in rows])[:, None]
        return np.where(k < 0, -np.inf, self.lo[k[:, 0]]), np.where(k < 0, np.inf, self.hi[k[:, 0]])


def box_envelope_certificate(env: BoxEnvelope, X, Xn, U=None, A_lo=None, A_hi=None, B_lo=None,
                             B_hi=None, w_lo=0.0, w_hi=0.0, tol: float = 1e-9
                             ) -> Certificate:  # fmt: skip
    """The set of :func:`ddma.embedding_envelope` (`makdesi2026embeddings`) as a certificate.

    Each box :math:`[\\ell, h]` is one corner: with the pair :math:`(h, \\ell)` as the state of the
    monotone embedding, "the next box lies in the box" is the corner test for one point. The bound
    of the next box is the one of the envelope (:class:`PairConeModel`), so unlike
    :func:`envelope_certificate` this is a new reading, not a second proof."""
    if not env.n_boxes:
        raise ValueError("the envelope is empty")
    model = PairConeModel(env, X, Xn, U, A_lo, A_hi, B_lo, B_hi, w_lo, w_hi)
    m = env.ulo.shape[1]
    U_all = Box(env.ulo.min(axis=0), env.uhi.max(axis=0)) if m else Box(np.zeros(0), np.zeros(0))
    n = env.lo.shape[1]
    system = DataDrivenSystem(Box(np.full(n, -np.inf), np.full(n, np.inf)), U_all, model=model)
    controller = PieceInputs(env.lo, env.hi, env.ulo, env.uhi) if m else None
    V = BoxUnion(env.lo, env.hi)
    return check_certificate(system, V, barrier_decrease(0.0), controller, rule="pieces", tol=tol)
