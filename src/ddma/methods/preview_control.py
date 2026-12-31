"""Staying safe when changes of the system are announced (Liu and Ozay 2019).

The system has several modes, somebody else changes the mode, and a
:class:`~ddma.core.PreviewAutomaton` says what is promised about the changes: which ones can
happen, how many steps ahead each is announced, and how long a mode lasts at least. From which
states can a controller keep the system safe for ever, and with which inputs?

:func:`preview_safe_sets` computes one set for each thing that can be known
(`liu2019safety`, Algs. 1 and 2, corrected as in the theory register, R-0409). With
:math:`S_m` the safe set of mode :math:`m`, :math:`a_{mm'}` the least notice, :math:`h_m` the least
stay, :math:`\\underline a_m = \\min_{m'} a_{mm'}` and
:math:`\\mathrm{Pre}_m(V) = \\{x : \\exists u\\ \\forall w,\\ \\emptyset \\ne f_m(x, u, w)
\\subseteq V\\}`:

- *announced*, :math:`l` steps before mode :math:`m'`: :math:`C^0_{mm'} = W_{m'}` and
  :math:`C^l_{mm'} = S_m \\cap \\mathrm{Pre}_m(C^{l-1}_{mm'})`;
- *waiting*, the mode can change at any time: :math:`D_m`, the largest set in
  :math:`S_m \\cap \\bigcap_{m'} C^{a_{mm'}}_{mm'}` that mode :math:`m` can stay in;
- *counting down*, the mode lasts at least :math:`k > \\underline a_m` more steps:
  :math:`K^k_m = S_m \\cap \\mathrm{Pre}_m(K^{k-1}_m) \\cap \\bigcap_{a_{mm'} \\ge k}
  C^{a_{mm'}}_{mm'}`, with :math:`K^{\\underline a_m}_m = D_m`;
- *just entered*: :math:`W_m = K^{h_m}_m`; for a mode that is never left, :math:`W_m = D_m` is the
  largest set in :math:`S_m` that it can stay in.

The sets :math:`W_m` start as :math:`S_m` and shrink until nothing changes.

Two kinds of modes are taken:

- **linear systems** with polytopes: the sets are polytopes, :math:`\\mathrm{Pre}` removes the input
  from the inequalities (Fourier and Motzkin). Every step has to land deeper in its target than
  needed, by ``margin`` (the idea of `rungger2017computing`); this ends the loops and leaves room
  for rounding. All sets are checked once more at the end, so they are safe. Starts that are safe
  without any room to spare are not found;
- **finite models**, one per mode on the same cells, such as :class:`ddma.SymbolicAbstraction` of
  learned models: the sets are sets of cells, the largest ones for these models.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.finite_model.finite import FiniteTransitions, as_finite
from ..core.geometry.polytope import Polytope, as_polytope
from ..core.geometry.sets import Box
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over, cell_controller_guarantee
from ..core.system.modes import SwitchedSystem
from ..core.system.preview import PreviewAutomaton, PreviewPhase, PreviewWatch
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import is_discrete_time, time_scope

__all__ = ["NoSafeInput", "PreviewController", "PreviewSets", "preview_safe_sets"]

SOURCE = "liu2019safety"
RESULT = "R-0409"


class NoSafeInput(RuntimeError):
    """The state is in none of the inputs' safe sets: nothing is proven from here."""


# ------------------------------------------------------------------------------------- polytopes


_EXACT = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def _ball(H, k):
    """Centre and radius of the largest ball in the (bounded) set; radius -inf if empty."""
    from scipy.optimize import linprog

    n = np.linalg.norm(H, axis=1)
    d = H.shape[1]
    r = linprog(
        np.r_[np.zeros(d), -1.0],
        A_ub=np.c_[H, n],
        b_ub=k,
        bounds=[(None, None)] * d + [(None, 1.0)],
        method="highs",
        options=_EXACT,
    )
    return (r.x[:-1], r.x[-1]) if r.status == 0 else (None, -math.inf)


def _fewer_rows(H, k, least: float):
    """The rows that matter, scaled to length 1; None when the set holds no ball of radius
    ``least``. A row matters if it is a corner of the hull of :math:`h_i / (k_i - h_i c)`, with
    :math:`c` inside [elementary: polar duality]."""
    from scipy.spatial import ConvexHull, QhullError

    n = np.linalg.norm(H, axis=1)
    flat = n <= 1e-13
    if np.any(k[flat] < 0):
        return None
    H, k = H[~flat] / n[~flat, None], k[~flat] / n[~flat]
    c, r = _ball(H, k)
    if r < least:
        return None
    P = H / (k - H @ c)[:, None]
    if H.shape[1] == 1:
        keep = np.unique([np.argmax(P[:, 0]), np.argmin(P[:, 0])])
    else:
        try:
            keep = np.sort(ConvexHull(P).vertices)
        except QhullError as e:
            raise RuntimeError("the corners of a set were not found (rounding); try a larger "
                               "margin") from e  # fmt: skip
    return H[keep], k[keep]


def _corners(V) -> np.ndarray:
    from scipy.spatial import HalfspaceIntersection

    H, k = V
    if H.shape[1] == 1:
        return (k / H[:, 0])[:, None]
    return HalfspaceIntersection(np.c_[H, -k], _ball(H, k)[0]).intersections


def _without_inputs(H, G, k, least: float):
    """The rows of :math:`\\{x : \\exists u,\\ H x + G u \\le k\\}`: inputs are removed one by one
    (Fourier and Motzkin [elementary]), with rows that don't matter dropped before every input but
    the last, for which the set of all :math:`(x, u)` has to be bounded. None if it is empty."""
    n = H.shape[1]
    for j in range(G.shape[1] - 1, -1, -1):
        if j:
            few = _fewer_rows(np.c_[H, G], k, least)
            if few is None:
                return None
            H, G, k = few[0][:, :n], few[0][:, n:], few[1]
        g = G[:, j]
        size = np.abs(np.c_[H, G]).max(axis=1)
        up, down = g > 1e-13 * size, g < -1e-13 * size
        rest = ~(up | down)
        A = np.c_[H, G[:, :j]]
        Au, ku = A[up] / g[up, None], k[up] / g[up]
        Ad, kd = A[down] / -g[down, None], k[down] / -g[down]
        A = np.vstack([A[rest], (Au[:, None] + Ad[None]).reshape(-1, A.shape[1])])
        k = np.concatenate([k[rest], (ku[:, None] + kd[None]).ravel()])
        H, G = A[:, :n], A[:, n:]
    return H, k


def _ends(U) -> tuple:
    b = U.box_hull()
    return b.lo, b.hi


class _PolytopeSets:
    """Sets as rows ``(H, k)`` in coordinates in which the safe sets have half width about 1;
    None is the empty set."""

    def __init__(self, systems, safe, margin: float):
        if not 1e-7 <= margin < 0.1:
            raise ValueError("margin is a small part of the width of the safe set, at least 1e-7 "
                             "(below, the linear solver is not exact enough)")  # fmt: skip
        self.systems, self.margin = systems, margin
        n = systems[0].n_x
        boxes = [S.box_hull() for S in safe if not S.is_empty()] or [Box(-np.ones(n), np.ones(n))]
        lo = np.min([b.lo for b in boxes], axis=0)
        hi = np.max([b.hi for b in boxes], axis=0)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(hi <= lo):
            raise ValueError("the safe sets must be bounded and not flat")
        self.mid, self.half = (hi + lo) / 2, (hi - lo) / 2
        self.least = margin / 2
        self.n = n
        self.inputs = []  # rows for inputs in units of their half width, middle, half width
        self.limits = [(np.zeros(0),) * 2 if s.n_u == 0 else _ends(s.input_space) for s in systems]
        for s in systems:
            if s.n_u == 0:
                self.inputs.append((np.zeros((0, 0)), *(np.zeros(0) for _ in range(3))))
                self._refuse_rounding(s, np.zeros(0))
                continue
            U = as_polytope(s.input_space, s.n_u)
            b = s.input_space.box_hull()
            finite = np.all(np.isfinite(b.lo)) and np.all(np.isfinite(b.hi))
            if not finite or np.any(b.hi <= b.lo) or U.H_eq.shape[0]:
                raise ValueError("the input sets must be bounded and not flat (put a fixed input "
                                 "into c)")  # fmt: skip
            mid, half = (b.hi + b.lo) / 2, (b.hi - b.lo) / 2
            self.inputs.append((U.H * half, U.k - U.H @ mid, mid, half))
            self._refuse_rounding(s, np.abs(mid) + half)
        self.safe = [self._scaled(S) for S in safe]

    def _refuse_rounding(self, s, u):
        """An error when the rounding of the constant terms is not far below the margin (a small
        safe set far from the origin)."""
        x = np.abs(self.mid) + self.half
        size = np.abs(s.A) @ x + np.abs(s.B) @ u + np.abs(s.c) + x
        if s.n_w:
            size = size + np.abs(np.asarray(s.disturbance.support.support(s.E), float))
            size = size + np.abs(np.asarray(s.disturbance.support.support(-s.E), float))
        if np.any(10 * np.finfo(float).eps * size / self.half > self.margin / 8):
            raise ValueError("the safe set is too small for its distance from the origin: rounding "
                             "is not far below the margin; shift the origin into it")  # fmt: skip

    def _scaled(self, S: Polytope):
        if S.is_empty():
            return None
        if S.H_eq.shape[0]:
            raise ValueError("a safe set with equations is flat")
        H, k = S.H * self.half, S.k - S.H @ self.mid
        size = np.linalg.norm(H, axis=1)
        size[size == 0] = 1.0
        return _fewer_rows(H / size[:, None], k / size, self.least)

    def rows(self, m: int, V, inside: float):
        """Rows ``(H, G, k)`` of all :math:`(x, u)` with ``u`` allowed whose next states lie in
        ``V``, deeper than its border by ``inside`` in every coordinate. ``u`` is in units of the
        half width of its set."""
        s, (H, k), (Hu, ku, u_mid, u_half) = self.systems[m], V, self.inputs[m]
        J = H / self.half  # the rows of V for states in their own units
        k = k - inside * np.abs(H).sum(axis=1) - J @ (s.A @ self.mid + s.B @ u_mid + s.c - self.mid)
        if s.n_w:
            k = k - np.asarray(s.disturbance.support.support(J @ s.E), float)
        A = np.vstack([J @ s.A * self.half, np.zeros((len(ku), self.n))])
        return A, np.vstack([J @ s.B * u_half, Hu]), np.concatenate([k, ku])

    def pre(self, m: int, V):
        """States of mode ``m`` from which one input leads into ``V``, less the margin (with
        several inputs only the safe ones)."""
        if V is None or self.safe[m] is None:
            return None
        H, G, k = self.rows(m, V, self.margin)
        if G.shape[1] > 1:
            Hs, ks = self.safe[m]
            H = np.vstack([H, Hs])
            G, k = np.vstack([G, np.zeros((len(ks), G.shape[1]))]), np.concatenate([k, ks])
        return _without_inputs(H, G, k, self.least)

    def meet(self, *sets):
        if any(V is None for V in sets):
            return None
        return _fewer_rows(
            np.vstack([V[0] for V in sets]), np.concatenate([V[1] for V in sets]), self.least
        )

    def close(self, old, new) -> bool:
        """Whether ``old`` is in ``new`` up to half the margin."""
        if old is None:
            return True
        if new is None:
            return False
        H, k = new
        room = self.margin / 2 * np.abs(H).sum(axis=1)
        return bool(np.all(_corners(old) @ H.T <= k + room))

    def stay(self, m: int, V, max_rounds: int):
        for _ in range(max_rounds):
            new = self.meet(V, self.pre(m, V))
            if new is None or self.close(V, new):
                return new
            V = new
        raise RuntimeError(f"the set that mode {m} can stay in was not found in {max_rounds} "
                           "rounds; a larger margin ends the search sooner")  # fmt: skip

    def leads(self, m: int, V, T) -> bool:
        """The final check: from every corner of ``V``, and so from every state [elementary: the
        same mixture of the corners' inputs], an input leads into ``T`` with a quarter of the
        margin to spare."""
        if V is None:
            return True
        if T is None:
            return False
        A, G, k = self.rows(m, T, self.margin / 4)
        if G.shape[1] > 1:
            return all(self._choose(G, k - A @ z, None) is not None for z in _corners(V))
        A, k = _without_inputs(A, G, k, self.least)
        return bool(np.all(_corners(V) @ A.T <= k))

    def inside(self, V, T) -> bool:
        if V is None:
            return True
        if T is None:
            return False
        room = 1e-3 * self.margin  # rows of T are rows of V up to rounding
        return bool(np.all(_corners(V) @ T[0].T <= T[1] + room))

    def public(self, V) -> Polytope:
        if V is None:
            return Polytope.empty(self.n)
        H, k = V
        J = H / self.half
        return Polytope(J, k + J @ self.mid)

    def contains(self, V, x) -> bool:
        if V is None:
            return False
        z = (np.asarray(x, float).reshape(-1) - self.mid) / self.half
        return bool(np.all(V[0] @ z <= V[1] + 1e-12))  # rounding, far below the margin

    def input(self, m: int, V, x, prefer):
        """An input that leads from ``x`` into ``V``: the deepest one, or the one nearest to
        ``prefer`` (largest coordinate difference)."""
        if V is None:
            return None
        A, G, k = self.rows(m, V, self.margin / 8)
        _, _, mid, half = self.inputs[m]
        z = (np.asarray(x, float).reshape(-1) - self.mid) / self.half
        u = self._choose(G, k - A @ z, None if prefer is None else (prefer - mid) / half)
        return None if u is None else np.clip(mid + half * u, *self.limits[m])

    @staticmethod
    def _choose(G, k, prefer):
        """A point with :math:`G u \\le k`: the middle, or the one nearest to ``prefer``; or
        None."""
        from scipy.optimize import linprog

        n_u = G.shape[1]
        if n_u == 0:
            return np.zeros(0) if np.all(k >= 0) else None
        if n_u == 1:
            g = G[:, 0]
            if np.any(k[g == 0] < 0):
                return None
            lo = np.max(k[g < 0] / g[g < 0], initial=-np.inf)
            hi = np.min(k[g > 0] / g[g > 0], initial=np.inf)
            if not lo <= hi:
                return None
            return np.array([(lo + hi) / 2 if prefer is None else np.clip(prefer[0], lo, hi)])
        size = np.linalg.norm(G, axis=1)
        flat = size == 0
        if np.any(k[flat] < 0):
            return None
        G, k = G[~flat] / size[~flat, None], k[~flat] / size[~flat]
        size = np.ones(len(k))
        exact, k = k, k - 2e-9 * n_u  # room for the solver, checked below
        if prefer is None:  # the middle: the largest ball
            M, b, c = np.c_[G, size], k, np.r_[np.zeros(n_u), -1.0]
        else:
            one, eye = np.ones((n_u, 1)), np.eye(n_u)
            M = np.vstack([np.c_[G, 0 * size], np.c_[eye, -one], np.c_[-eye, -one]])
            b, c = np.concatenate([k, prefer, -prefer]), np.r_[np.zeros(n_u), 1.0]
        bounds = [(None, None)] * n_u + [(0, None)]
        for method in ("highs", "highs-ds", "highs-ipm"):
            r = linprog(c, A_ub=M, b_ub=b, bounds=bounds, method=method, options=_EXACT)
            if r.status == 2:
                return None
            if r.status == 0 and np.all(G @ r.x[:-1] <= exact):
                return r.x[:-1]
        raise RuntimeError("the linear solver found no exact enough input, although there may be "
                           "one")  # fmt: skip


# ----------------------------------------------------------------------------------------- cells


class _CellSets:
    """Sets as masks over the states of finite models, one model per mode."""

    def __init__(self, models, safe):
        self.models = models
        self.finite = [as_finite(m) for m in models]
        self.safe = safe

    def pre(self, m: int, V):
        return self.finite[m].pre(V)

    def meet(self, *sets):
        return np.logical_and.reduce(sets)

    def close(self, old, new) -> bool:
        return bool(np.array_equal(old, new))

    def stay(self, m: int, V, max_rounds: int):
        return np.asarray(self.finite[m].safety(V).winning, bool)

    def leads(self, m: int, V, T) -> bool:
        return bool(np.all(self.finite[m].pre(T)[V]))

    def inside(self, V, T) -> bool:
        return not np.any(V & ~T)

    def public(self, V) -> np.ndarray:
        return V

    def _cell(self, x) -> int:
        model = self.models[0]
        if not hasattr(model, "X"):
            return int(x)
        from ..synthesis.controllers import _cells_of

        return int(_cells_of(model, x)[0])

    def contains(self, V, x) -> bool:
        q = self._cell(x)
        return q >= 0 and bool(V[q])

    def input(self, m: int, V, x, prefer):
        q = self._cell(x)
        if q < 0:
            return None
        p = np.flatnonzero(self.finite[m].all_in_row(q, V))
        if not p.size:
            return None
        U = getattr(self.models[m], "U", None)
        if U is None:
            return int(p[0]) if prefer is None or prefer not in p else int(prefer)
        lo, hi = U.cell_boxes(p)
        mid = (lo + hi) / 2
        far = np.linalg.norm(mid - (0.0 if prefer is None else prefer), axis=1)
        return mid[int(np.argmin(far))]


# ------------------------------------------------------------------------------------ the result


@dataclass(eq=False)
class PreviewSets:
    """The sets of :func:`preview_safe_sets` (letters as in the module docstring).

    A set is a :class:`~ddma.core.Polytope`, or a mask over the cells. ``start[m]``
    (:math:`W_m`): mode ``m`` has just been entered; ``waiting[m]`` (:math:`D_m`): mode ``m`` is on
    and can change at any time the promises allow; ``counting[m][k]`` (:math:`K^k_m`);
    ``announced[m, j][l]`` (:math:`C^l_{mj}`). ``rounds``: how often all modes were gone through.
    ``guarantee``: what is proven, None (with ``reason``) if nothing is known about a real system.
    """

    preview: PreviewAutomaton
    start: tuple
    waiting: tuple
    counting: tuple
    announced: Mapping
    rounds: int
    guarantee: Guarantee | None
    reason: str = ""
    _ops: Any = field(default=None, repr=False)
    _raw: Any = field(default=None, repr=False)

    def _now(self, phase: PreviewPhase):
        """The set for what is known now."""
        W, D, K, C = self._raw
        m, j, steps = phase.mode, phase.next_mode, phase.steps
        if j is not None and steps < len(C[m, j]):
            return W[j] if steps == 0 else C[m, j][steps]
        # a notice that comes earlier than promised is used when its promised time is there
        return K[m].get(phase.left, D[m])

    def _next(self, phase: PreviewPhase):
        """The set for the next state, if no news comes."""
        m, j, steps, left = phase.mode, phase.next_mode, phase.steps, max(phase.left - 1, 0)
        if j is None:
            return self._now(PreviewPhase(m, left))
        if steps == 1:
            return self._raw[0][j]
        return self._now(PreviewPhase(m, left, j, steps - 1))

    def contains(self, x, mode, *, entered: bool = True) -> bool:
        """Whether safety is proven from the state ``x`` in ``mode``, which has just been entered,
        or (``entered=False``) has been on for an unknown time without a notice."""
        m = self.preview.modes.index(mode)
        V = (self._raw[0] if entered else self._raw[1])[m]
        return self._ops.contains(V, x) and self._ops.contains(self._ops.safe[m], x)

    def safe_input(self, x, phase: PreviewPhase, prefer=None):
        """An input that keeps the system safe from ``x`` when ``phase`` is what is known, or None
        if there is no proven one (``x`` unsafe already, or nothing found). ``prefer``: an input to
        stay near to."""
        if not self._ops.contains(self._ops.safe[phase.mode], x):
            return None
        prefer = None if prefer is None else np.asarray(prefer, float).reshape(-1)
        if prefer is not None and not np.all(np.isfinite(prefer)):
            raise ValueError("prefer must be finite")
        if isinstance(self._ops, _CellSets) and not hasattr(self._ops.models[0], "U"):
            prefer = None if prefer is None else int(prefer[0])
        return self._ops.input(phase.mode, self._next(phase), x, prefer)

    def controller(self, *, entered: bool = True) -> PreviewController:
        """A :class:`PreviewController` for one run. ``entered=False``: the run starts in the
        middle of a mode, from ``waiting`` instead of ``start``. If a change was announced
        before the run, give what is left of the notice with the first step; when that is shorter
        than promised, an input is not certain."""
        return PreviewController(self, entered)

    def to_dict(self) -> dict:
        """Plain-data form."""

        def plain(S):
            return S.to_dict() if hasattr(S, "to_dict") else np.flatnonzero(S).tolist()

        return {
            "type": "preview_sets",
            "preview": self.preview.to_dict(),
            "start": [plain(S) for S in self.start],
            "waiting": [plain(S) for S in self.waiting],
            "counting": [{str(k): plain(S) for k, S in c.items()} for c in self.counting],
            "announced": [
                [i, j, [plain(S) for S in sets]] for (i, j), sets in self.announced.items()
            ],
            "rounds": self.rounds,
            "guarantee": None if self.guarantee is None else self.guarantee.to_dict(),
        }


@dataclass(eq=False)
class PreviewController:
    """The controller of one run: give it the state, the mode and any notice at every step."""

    sets: PreviewSets
    entered: bool = True
    watch: PreviewWatch = field(init=False)

    def __post_init__(self):
        self.watch = self.sets.preview.watch(entered=self.entered)

    def reset(self, *, entered: bool | None = None) -> None:
        """Start a new run; ``entered`` as in :meth:`PreviewSets.controller` (None: as before)."""
        self.watch.reset(entered=entered)
        self.entered = self.watch.entered

    def step(self, x, mode, notice=None, prefer=None):
        """The input for this step. ``notice``: ``(mode, steps)`` when a change is announced now.
        Raises :class:`~ddma.core.PreviewBroken` when a promise about the changes is broken, and
        :class:`NoSafeInput` when no input is proven: always from an unsafe state, and
        possibly from a start outside of ``sets.start`` (``sets.waiting`` for ``entered=False``)."""
        phase = self.watch.see(mode, notice)
        u = self.sets.safe_input(x, phase, prefer)
        if u is None:
            raise NoSafeInput(f"no input is proven to be safe from {x!r} in {phase}")
        return u


# ---------------------------------------------------------------------------------- the algorithm


def _solve(ops, preview: PreviewAutomaton, max_rounds: int) -> tuple:
    """``(W, D, K, C, rounds)`` by Algorithms 1 and 2 of the source, corrected (R-0409)."""
    n, S = preview.modes.n, ops.safe
    after = [preview.targets(m) for m in range(n)]
    W, D, K, C = list(S), list(S), [{} for _ in range(n)], {}
    for m in range(n):
        if not after[m]:
            W[m] = D[m] = S[m] if S[m] is None else ops.stay(m, S[m], max_rounds)
    rounds = 0
    while True:
        rounds += 1
        old = list(W)
        for m in range(n):
            if not after[m]:
                continue
            due = {}
            for j in after[m]:
                a = preview.least_notice(m, j)
                sets = [W[j]]
                for _ in range(a):
                    sets.append(ops.meet(S[m], ops.pre(m, sets[-1])))
                C[m, j], due[j] = sets, (a, sets[a])
            first = min(a for a, _ in due.values())
            # S[m]: the source leaves it out, which matters when no change is announced (F-1291)
            V = ops.meet(S[m], *(c for _, c in due.values()))
            D[m] = V if V is None else ops.stay(m, V, max_rounds)
            V, K[m] = D[m], {}
            for k in range(first + 1, preview.least_stay(m) + 1):
                V = ops.meet(S[m], ops.pre(m, V), *(c for a, c in due.values() if a >= k))
                K[m][k] = V
            W[m] = V
        if all(ops.close(a, b) for a, b in zip(old, W)):
            break
        if rounds >= max_rounds:
            raise RuntimeError(f"the sets still shrink after {max_rounds} rounds; a larger margin "
                               "ends the search sooner")  # fmt: skip
    for (_, j), sets in C.items():
        sets[0] = W[j]
    for m in range(n):  # D was cut with sets W that may have been larger by half the margin
        now = [W[j] for j in after[m] if preview.least_notice(m, j) == 0]
        if now:
            D[m] = ops.meet(D[m], *now)
    return W, D, K, C, rounds


def _check(ops, preview: PreviewAutomaton, W, D, K, C) -> None:
    """All conditions of R-0409, item 1, on the final sets."""
    good = True
    for m in range(preview.modes.n):
        good &= ops.inside(D[m], ops.safe[m]) and ops.leads(m, D[m], D[m])
        first = min((preview.least_notice(m, j) for j in preview.targets(m)), default=0)
        for k, V in K[m].items():
            good &= ops.inside(V, ops.safe[m]) and ops.leads(m, V, K[m].get(k - 1, D[m]))
        for j in preview.targets(m):
            sets = C[m, j]
            a = len(sets) - 1
            good &= all(
                ops.inside(sets[i], ops.safe[m]) and ops.leads(m, sets[i], sets[i - 1])
                for i in range(1, a + 1)
            )
            told = [D[m], *(K[m][k] for k in range(first + 1, a + 1) if k in K[m])]
            good &= all(ops.inside(V, sets[a]) for V in told)
    if not good:
        raise RuntimeError("the sets that were found do not pass the final check (rounding): try a "
                           "larger margin")  # fmt: skip


def _promises(preview: PreviewAutomaton) -> Assumption:
    name = preview.modes.name
    said = [f"{name(i)} to {name(j)}: {a}" for (i, j), (a, _) in preview.notice.items()]
    return Assumption(
        "preview",
        "the mode changes only as promised; steps by which each change is announced at least: "
        + (", ".join(said) or "no change")
        + f"; least number of steps in each mode: {list(preview.stay)}",
        parameters={"preview": preview.to_dict()},
    )


def preview_safe_sets(
    system, preview: PreviewAutomaton, safe, *, margin: float = 1e-6, max_rounds: int = 200,
    model_only: bool = False,
) -> PreviewSets:  # fmt: skip
    """The states from which a system whose changes are announced can be kept safe for ever, with
    the inputs (module docstring).

    ``system``: one entry per mode of ``preview``, all :class:`~ddma.core.LinearSystem` in discrete
    time, or all finite models on the same cells (abstractions such as
    :class:`ddma.SymbolicAbstraction`, or :class:`~ddma.core.FiniteTransitions`); or a
    :class:`~ddma.core.SwitchedSystem` of linear systems with ``chosen_by="environment"``, whose
    modes are matched by name when both sides have names, else by position; its output map and
    initial states are not used. The
    controller sees the mode before it picks its input. ``safe``: the safe set, one for all modes or
    a list with one per mode: a bounded polytope or box, or a mask over the cells. The state set of
    a linear system counts as a part of its safe set.

    ``margin`` (linear systems): every step has to land this much inside its target, as a part of
    the half width of the safe set in each coordinate. ``max_rounds``: gives up with an error after
    so many rounds. ``model_only`` (finite models): solve also when safety is not known to carry
    over to the real system; then ``guarantee`` is None.

    An empty set means that no safe start was found. For finite models there is none. For linear
    systems it only means none with this margin: also large sets are missed when safety has no
    room to spare at every step (x+ = u + w, |w| <= 1, safe |x| <= 1)."""
    if isinstance(system, SwitchedSystem):
        if system.chosen_by != "environment":
            raise ValueError("the controller chooses the modes of this system: nothing to announce")
        system = _modes_of(system, preview)
    systems = tuple(system)
    n = preview.modes.n
    if len(systems) != n:
        raise ValueError(f"{n} modes but {len(systems)} systems")
    per_mode = isinstance(safe, (list, tuple)) and len(safe) == n and np.ndim(safe[0]) != 0
    per_mode = per_mode or (isinstance(safe, (list, tuple)) and hasattr(safe[0], "support"))
    safe = list(safe) if per_mode else [safe] * n
    if len(safe) != n:
        raise ValueError(f"{n} modes but {len(safe)} safe sets")
    if all(isinstance(s, LinearSystem) for s in systems):
        ops, promise = _linear(systems, safe, margin)
    elif any(isinstance(s, LinearSystem) for s in systems):
        raise TypeError("the modes must be all linear systems or all finite models")
    else:
        ops, promise = _finite(systems, safe, model_only)
    W, D, K, C, rounds = _solve(ops, preview, max_rounds)
    _check(ops, preview, W, D, K, C)
    guarantee, reason = promise(preview)
    show = ops.public
    return PreviewSets(
        preview,
        tuple(show(V) for V in W),
        tuple(show(V) for V in D),
        tuple({k: show(V) for k, V in c.items()} for c in K),
        {key: tuple(show(V) for V in sets) for key, sets in C.items()},
        rounds,
        guarantee,
        reason,
        ops,
        (W, D, K, C),
    )


def _equal(a, b) -> bool:
    if a is b:
        return True
    return type(a) is type(b) and hasattr(a, "to_dict") and a.to_dict() == b.to_dict()


def _modes_of(system: SwitchedSystem, preview: PreviewAutomaton) -> tuple:
    """The systems of the modes in the order of ``preview``; an error for anything that was
    declared for all modes together and that the systems of the modes don't say themselves."""
    first = system.systems[0]
    for mine, theirs in (("state_space", "state_space"), ("control_space", "input_space"),
                         ("mode_disturbance", "disturbance")):  # fmt: skip
        if not _equal(getattr(system, mine), getattr(first, theirs, None)):
            raise ValueError(f"{mine} is set on the switched system: give it to the system of "
                             "every mode")  # fmt: skip
    _same_time([time_scope(system), *(time_scope(s) for s in system.systems)])
    if system.measurement_noise is not None:
        raise ValueError("the controller needs the exact state; this system has measurement_noise")
    a, b = system.modes.names, preview.modes.names
    if not a or not b:
        return system.systems
    if set(a) != set(b):
        raise ValueError(f"the modes have other names in the system {a} than in preview {b}")
    return tuple(system.mode_system(name) for name in b)


def _same_time(scopes):
    """The common time scope of all modes."""
    if len({None if t is None else (t.describe(), t.period) for t in scopes}) > 1:
        raise ValueError("the modes must have the same time domain (period and way of sampling)")
    return scopes[0]


_ALGORITHM = Citation(SOURCE, "Algs. 1 and 2, Lemma 2")
_NOTE = (
    "from every state of the start set of a mode that has just been entered, or of its waiting "
    "set when the run starts in the middle of a mode (entered=False), with the state and "
    "the mode seen exactly at every step"
)


def _linear(systems, safe, margin) -> tuple:
    dims = {(s.n_x, s.n_u) for s in systems}
    if len(dims) != 1:
        raise ValueError("every mode needs the same number of states and of inputs")
    for names in ("state_names", "input_names"):
        if len({tuple(getattr(s, names)) for s in systems} - {()}) > 1:
            raise ValueError(f"the modes must have the same {names}, in the same order")
    n = systems[0].n_x
    sets = []
    for s, S in zip(systems, safe):
        if not is_discrete_time(s):
            raise TypeError("the modes must be systems in discrete time (see discretize)")
        if getattr(s, "measurement_noise", None) is not None:
            raise ValueError("the controller needs the exact state; this system has "
                             "measurement_noise")  # fmt: skip
        if s.n_w and (s.disturbance is None or not hasattr(s.disturbance.support, "support")):
            raise ValueError("a mode with a disturbance input needs a bounded disturbance set")
        S = as_polytope(S, n)
        if s.state_space is not None and hasattr(s.state_space, "box_hull"):
            S = S.intersection(s.state_space)
        sets.append(S)
    scope = _same_time([time_scope(s) for s in systems])
    ops = _PolytopeSets(systems, sets, margin)

    def promise(preview):
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(
                _promises(preview),
                Assumption(
                    "disturbance_bounds", "w in W_m at every step in mode m, for the exact linear "
                    "map of the mode",
                ),
            ),
            sources=(_ALGORITHM, Citation("rungger2017computing", "Thm. 2")),
            results=(RESULT,),
            time_scope=scope,
            note=f"{_NOTE}; computed in floating point, every step checked with room to spare "
            f"(a quarter of {margin:g} of the half width of the safe set)",
        ), ""  # fmt: skip

    return ops, promise


def _same_cells(a, b) -> bool:
    if a is b:
        return True
    if a is None or b is None or type(a) is not type(b) or a.shape != b.shape:
        return False
    every = np.arange(math.prod(a.shape))
    return all(np.array_equal(p, q) for p, q in zip(a.cell_boxes(every), b.cell_boxes(every)))


def _same_reading(a, b) -> bool:
    """Whether both models find the cell of a state in the same way."""
    if tuple(getattr(a, "periodic", ())) != tuple(getattr(b, "periodic", ())):
        return False
    F, G = getattr(a, "frame", None), getattr(b, "frame", None)
    if F is None and G is None:
        return True
    if F is None or G is None or F.to_dict() != G.to_dict():
        return False
    P, Q = as_polytope(a.domain, F.matrix.shape[0]), as_polytope(b.domain, F.matrix.shape[0])
    return P.to_dict() == Q.to_dict()


def _model_time(model):
    for obj in (getattr(model, "sim_map", None), model):
        t = None if obj is None else time_scope(obj)
        if t is not None:
            return t
    return None


def _one_mode(model) -> tuple:
    """What is known when a controller reads the cell of the state and stays in one mode: the
    :class:`ddma.Controller` guarantee of this model, or ``(None, reason)``. Its proof is about
    single steps (from a cell, an allowed input leads into the successor cells), which is what the
    steps in changing modes use too (R-0409)."""
    if hasattr(model, "sim_map") or getattr(model, "frame", None) is not None:
        from ..synthesis.controllers import Controller

        return Controller(model, None, np.zeros(model.n_states, bool)).guarantee, ""
    return cell_controller_guarantee("safety", "safety", model)[1:]


def _finite(models, safe, model_only: bool) -> tuple:
    ops_models = [as_finite(m) for m in models]
    size = {m.n_states for m in ops_models}
    if len(size) != 1:
        raise ValueError("the finite models of all modes must have the same states")
    seen = [m if hasattr(m, "X") else getattr(m, "abstraction", m) for m in models]
    X = getattr(seen[0], "X", None)
    if any(
        not (_same_cells(X, getattr(m, "X", None)) and _same_reading(seen[0], m)) for m in seen[1:]
    ):
        raise ValueError("the finite models of all modes must have the same cells")
    known = [t for t in map(_model_time, seen) if t is not None]
    if known:
        _same_time(known)
    masks = [np.array(S, bool).reshape(-1) for S in safe]
    if any(S.size != ops_models[0].n_states for S in masks):
        raise ValueError(f"a safe set needs one flag per state ({ops_models[0].n_states})")
    for m in models:
        if not isinstance(m, FiniteTransitions):
            ask_carry_over("safety", m, model_only=model_only)

    def promise(preview):
        depends, sources, results = [], [_ALGORITHM], [RESULT]
        scopes = []
        for m in {id(m): m for m in models}.values():
            g, reason = _one_mode(m)
            if g is None:
                return None, reason
            depends += g.depends_on
            sources += g.sources
            results += g.results
            scopes.append(g.time_scope)
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(_promises(preview),),
            sources=tuple(dict.fromkeys(sources)),
            depends_on=tuple({id(g): g for g in depends}.values()),
            results=tuple(dict.fromkeys(results)),
            time_scope=_same_time(scopes),
            note=_NOTE,
        ), ""

    return _CellSets(models, masks), promise
