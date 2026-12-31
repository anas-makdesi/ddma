"""Sets that contain every run of :math:`\\dot x(t) \\in F(x(t))` over a time horizon.

``F`` is given by affine bounds on boxes: for every box B, affine functions below and above
every value :math:`F` can take there (:class:`ddma.methods.neural_network.LinearBounds`). A
certified neural abstraction gives such bounds, and so does a vector field itself
(:class:`ddma.methods.neural_abstraction.TaylorBounds`), so the network and the function it
replaces are compared with one and the same algorithm. This is the safety check of a neural
abstraction ([abate2022neural], Sec. 4 and Cor. 1) without an outside tool: the source
translates the network into a hybrid automaton and gives it to SpaceEx.

One step of length h, from a zonotope Z that holds the state (conservative linearisation,
[althoff2008reachability], with affine bounds in place of the Lagrange remainder; the same
structure for perturbed equations in [kapela2009lohner], Sec. 6):

1. find a box B that no run leaves within h (steps outward until the box and h times the
   speeds possible on B fit into it);
2. on B, :math:`\\dot x \\in M (x - c) + E` with M the mean slope of the bounds and E the box of
   what the two bounds leave open;
3. move Z by the linear system with every measurable e(t) in E, and reduce its order.

No differentiability of F is used, not even continuity: any affine bounds do. Runs are only
followed while they stay in the domain X, on which the bounds hold; a run that leaves X is not
followed further, as in the source, where a trajectory lies in X by definition (Def. 1).
:attr:`InclusionTube.inside` says whether the computed sets stay inside X, so that no run can
have left.

Theory register: R-0112. Rounding: ordinary floating point; every step widens its box by a
relative 1e-12 (a heuristic, not a proof).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import (
    Assumption,
    Box,
    Citation,
    Guarantee,
    ReachSetInclusion,
    Zonotope,
)
from ..core.system.exponential import ExponentialOutOfRange, linear_flow
from ..core.system.timedomain import TimeScope
from ..numerics.taylor import EnclosureError

__all__ = ["InclusionTube", "TubeFailure", "inclusion_tube"]

LINEARISATION = Citation(
    "althoff2008reachability", "Secs. II-V, Prop. 1 (conservative linearization)"
)
RESULT = "R-0112"
_WIDEN = 1e-12


class TubeFailure(RuntimeError):
    """No box that keeps every run for one step was found: the sets grew too fast."""


@dataclass(frozen=True, eq=False)
class InclusionTube:
    """Boxes over consecutive time intervals.

    ``t0``, ``t1`` (K,): the intervals; ``lo``, ``hi`` (K, P, n): for each interval one box per
    part of the initial set, NaN once no run of that part is left in X; every run from the
    initial set that has stayed in X lies in one of the boxes of the interval at every time of
    it. ``sets``: for every interval, per part, a zonotope with the same property (tighter where
    the runs move along a slanted set), or None. ``final``: zonotopes that hold the states at
    the end. ``inside``: no box touches a face of X."""

    t0: np.ndarray
    t1: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    sets: tuple
    final: tuple
    inside: bool
    guarantee: Guarantee

    def hull(self) -> tuple:
        """``(lo, hi)`` (K, n): the box hull per interval (NaN when no run is left)."""
        lo = np.where(np.isnan(self.lo), np.inf, self.lo).min(axis=1)
        hi = np.where(np.isnan(self.hi), -np.inf, self.hi).max(axis=1)
        gone = lo > hi
        return np.where(gone, np.nan, lo), np.where(gone, np.nan, hi)

    def misses(self, bad: Box) -> bool:
        """True: no run that stays in X meets the closed box ``bad`` within the horizon
        (proven). False: undecided."""
        if bad.lo.size != self.lo.shape[2]:
            raise ValueError(f"the unsafe box needs {self.lo.shape[2]} coordinates")
        apart = ((self.hi < bad.lo) | (self.lo > bad.hi)).any(axis=2)
        apart |= np.isnan(self.lo).any(axis=2)
        return not any(
            self.sets[k][p].meets_boxes(bad.lo[None], bad.hi[None])[0]
            for k, p in np.argwhere(~apart)
        )

    def __repr__(self) -> str:
        return (
            f"InclusionTube([0, {self.t1[-1]:g}], {len(self.t0)} steps, {self.lo.shape[1]} "
            f"parts, {'inside X' if self.inside else 'reaches the border of X'})"
        )


def _held(bounds, lo, hi, X, h, tries):
    """A box around ``[lo, hi]`` (cut to X) that no run leaves within h while it stays in X,
    with the bounds on it: ``(lo, hi, LinearBounds row, tight lo, tight hi)``."""
    pad = _WIDEN * (1 + np.maximum(np.abs(lo), np.abs(hi)))
    a, b = lo - pad, hi + pad
    for _ in range(tries):
        a, b = np.maximum(a, X.lo), np.minimum(b, X.hi)
        try:
            F = bounds(a[None], b[None])
        except EnclosureError as err:
            raise TubeFailure(f"no bounds on a box the runs may visit: {err}") from err
        v_lo, v_hi = (v[0] for v in F.interval())
        if not (np.all(np.isfinite(v_lo)) and np.all(np.isfinite(v_hi))):
            raise TubeFailure("the bounds are not finite on a box the runs may visit")
        n_lo = lo + h * np.minimum(v_lo, 0) - pad
        n_hi = hi + h * np.maximum(v_hi, 0) + pad
        # strictly inside on every face that is not a face of X
        if np.all((n_lo > a) | (a <= X.lo)) and np.all((n_hi < b) | (b >= X.hi)):
            return a, b, F, np.maximum(n_lo, X.lo), np.minimum(n_hi, X.hi)
        grow = 0.1 * h * (v_hi - v_lo) + 2 * pad
        a, b = np.minimum(a, n_lo - grow), np.maximum(b, n_hi + grow)
    raise TubeFailure("no box keeps the runs for one step: take a smaller step or smaller parts")


def _phi(M, h):
    """:math:`e^{Mh}`, :math:`\\int_0^h e^{Ms} ds` and :math:`\\int_0^h e^{|M|s} ds`."""
    eye = np.eye(len(M))
    P, _, G = linear_flow(M, h, c=eye)
    return P, G, linear_flow(np.abs(M), h, c=eye)[2]


def inclusion_tube(
    bounds: Callable,
    initial: Box,
    domain: Box,
    horizon: float,
    *,
    step: float,
    parts=1,
    order: int = 20,
    tries: int = 40,
    source: Guarantee | None = None,
) -> InclusionTube:
    """Boxes that contain every run of :math:`\\dot x \\in F(x)` from ``initial`` while it stays
    in ``domain``, at every time in ``[0, horizon]``.

    Parameters
    ----------
    bounds : ``(lo, hi) -> LinearBounds``: affine bounds of F on boxes inside the domain, with
        every disturbance and error already in them, e.g.
        :meth:`ddma.methods.neural_regions.PiecewiseAffineAbstraction.linear_bounds`,
        :meth:`ddma.methods.neural_abstraction.NeuralAbstraction.linear_bounds` or a
        :class:`~ddma.methods.neural_abstraction.TaylorBounds`.
    initial : box of initial states, cut to the domain.
    step : the largest time step; the horizon is divided evenly.
    parts : split the initial box into this many parts per axis (a number, or one per axis).
    order : largest number of generators per state kept in the zonotopes.
    source : the guarantee the bounds rest on, recorded in the result.
    """
    X, n = domain, domain.lo.size
    if initial.lo.size != n:
        raise ValueError("the initial set and the domain differ in dimension")
    if not (horizon > 0 and step > 0):
        raise ValueError("horizon and step must be positive")
    parts = np.broadcast_to(np.asarray(parts), (n,))
    if np.any(parts < 1) or np.any(parts != np.floor(parts)):
        raise ValueError("parts must be whole numbers of at least 1")
    K = int(np.ceil(horizon / step - 1e-9))
    h = horizon / K
    cuts = [np.linspace(a, b, int(p) + 1) for a, b, p in
            zip(initial.lo, initial.hi, parts)]  # fmt: skip
    cells = list(itertools.product(*[range(len(c) - 1) for c in cuts]))
    out_lo, out_hi = np.full((K, len(cells), n), np.nan), np.full((K, len(cells), n), np.nan)
    sets = [[None] * len(cells) for _ in range(K)]
    final, inside = [], True
    for p, cell in enumerate(cells):
        lo = np.array([c[i] for c, i in zip(cuts, cell)])
        hi = np.array([c[i + 1] for c, i in zip(cuts, cell)])
        inside &= bool(np.all(lo >= X.lo) and np.all(hi <= X.hi))
        z, G = 0.5 * (lo + hi), np.diag(0.5 * (hi - lo))
        for k in range(K):
            lo, hi = np.maximum(lo, X.lo), np.minimum(hi, X.hi)
            if np.any(lo > hi):
                break  # no run of this part has stayed in X
            a, b, F, t_lo, t_hi = _held(bounds, lo, hi, X, h, tries)
            out_lo[k, p], out_hi[k, p] = t_lo, t_hi
            inside &= bool(np.all(t_lo > X.lo) and np.all(t_hi < X.hi))
            # the state at t_k plus at most h times the speeds on the box
            v_lo, v_hi = (h * v[0] for v in F.interval())
            m_lo, m_hi = np.minimum(v_lo, 0), np.maximum(v_hi, 0)
            pad = _WIDEN * (1 + np.maximum(np.abs(a), np.abs(b)))
            move = np.diag(0.5 * (m_hi - m_lo) + pad)
            sets[k][p] = Zonotope(z + 0.5 * (m_lo + m_hi), np.hstack([G, move]))
            c, r = 0.5 * (a + b), 0.5 * (b - a)
            S = 0.5 * (F.A_lo[0] + F.A_hi[0])
            e_lo = F.b_lo[0] - np.abs(F.A_lo[0] - S).sum(-1)
            e_hi = F.b_hi[0] + np.abs(F.A_hi[0] - S).sum(-1)
            M = np.divide(S, r, out=np.zeros_like(S), where=r > 0)
            side = t_hi - t_lo
            try:
                P, I1, W = _phi(M, h)
            except ExponentialOutOfRange:
                small = False
            else:
                z = c + P @ (z - c) + I1 @ (0.5 * (e_lo + e_hi))
                w = W @ (0.5 * (e_hi - e_lo)) + _WIDEN * (1 + np.abs(z))
                G = np.hstack([P @ G, np.diag(w)])
                rad = np.abs(G).sum(axis=1)
                small = np.all(np.isfinite(z)) and np.all(rad <= 10 * side + 1e-9 * (1 + np.abs(c)))
            if small:
                Z = Zonotope(z, G).reduce(order)
            else:  # a steep field on a small box: the box of the whole step is better
                Z = Zonotope(0.5 * (t_lo + t_hi), np.diag(0.5 * side + pad))
            z, G = Z.center, Z.generators
            rad = np.abs(G).sum(axis=1)
            lo, hi = np.maximum(z - rad, t_lo), np.minimum(z + rad, t_hi)
        else:
            final.append(Z)
    g = Guarantee(
        ReachSetInclusion(horizon=K),
        assumptions=(
            Assumption(
                "bounds_of_F",
                "on every box in the domain the affine bounds enclose all values of F",
                parameters={"lo": X.lo.tolist(), "hi": X.hi.tolist()},
            ),
        ),
        sources=(LINEARISATION, Citation("abate2022neural", "Thm. 1, Cor. 1")),
        results=(RESULT,),
        depends_on=() if source is None else (source,),
        time_scope=TimeScope("all_times", note=f"every time in [0, {horizon:g}]"),
        note="for runs while they stay in the domain; floating point, not outward rounded",
    )
    t = h * np.arange(K + 1)
    return InclusionTube(
        t[:-1], t[1:], out_lo, out_hi, tuple(map(tuple, sets)), tuple(final), inside, g
    )
