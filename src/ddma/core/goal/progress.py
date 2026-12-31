"""Progress facts on finite abstractions (core change CR-2, requirement 5).

A **progress fact** :math:`(G, V)` on a finite abstraction with states :math:`Q` and inputs
:math:`P` says: no run of the concrete system stays for ever in the cells of :math:`G
\\subseteq Q` while all its inputs lie in the input cells of :math:`V \\subseteq P`
(:math:`X_G = \\bigcup_{q \\in G} X_q`, :math:`U_V = \\bigcup_{p \\in V} U_p`). An
abstraction built from cells cannot see such a fact: a cell can have a transition back to
itself although no real state stays in it for long. Solvers on the abstraction use the fact
as a fairness assumption on its runs (:meth:`ddma.core.FiniteTransitions.reach_avoid` with
``progress=``), so a loop inside :math:`G` under inputs of :math:`V` no longer lets the
opponent keep the run away from the target.

Sources. Progress groups and augmented finite transition systems: Ozay, Liu, Prabhakar
and Murray, ACC 2013 (`ozay2013computing`); Sun, Ozay, Wolff, Liu and Murray, ACC 2014
(`sun2014efficient`), Def. 1 (a progress group
:math:`G \\in \\mathcal{G}(a)` for one action :math:`a`: "the system cannot remain
indefinitely" in :math:`G` under :math:`a`), the progress condition (3) as an environment
assumption, and Algorithm 1 with Theorem 1 (the controllable predecessor under progress
groups), from which ddma's solver is adapted; there the facts are stated on executions of
the abstraction. ddma's facts take a *set* :math:`V` of inputs (one fact for a set is stronger than
one per input: switching among the inputs of :math:`V` is also excluded), and they are
statements about the concrete system that transfer to the abstraction through the
quantizer; both are ddma's and new: R-0061 (new, reviewed).

Where a fact comes from (decided by Anas, 2026-12-14: both):

- **computed** (:func:`progress_from_increment_bound`): a method bounds the change of a
  ranking function over each cell and input cell; a decrease by at least
  :math:`\\delta > 0` per step, with the ranking function bounded below on :math:`X_G`,
  gives the fact [elementary: a run that stayed in :math:`X_G` would lower the ranking
  function without bound]. :func:`affine_increment_bound` is such a bound for a part of the
  dynamics that is affine and known exactly.
- **declared** (:func:`declare_progress`): the user states the ranking function and the
  decrease; ddma tests it on samples of the system and refuses the fact if a sample
  contradicts it. A sample test can find a wrong fact but cannot prove one, so a guarantee
  that uses a declared fact is conditional (its assumption is not certified).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

import numpy as np

from ..guarantee.guarantees import Assumption

__all__ = [
    "ProgressFact",
    "affine_increment_bound",
    "declare_progress",
    "progress_assumptions",
    "progress_from_increment_bound",
]

_ORIGINS = ("declared", "computed")


@dataclass(frozen=True, eq=False)
class ProgressFact:
    """A progress fact :math:`(G, V)` (module docstring).

    ``states``: (|Q|,) bool, the abstract states :math:`G`; ``inputs``: (|P|,) bool, the
    inputs :math:`V`. ``origin``: ``"declared"`` (by the user, tested on samples) or
    ``"computed"`` (by a method). ``certified``: False when the fact is not known to hold
    (always for a declared fact); a guarantee resting on it is then conditional.
    ``statement``: the fact in words, with the ranking function and decrease that justify
    it. ``parameters``: the numbers (decrease, sample count, seed, ...). ``source``: who or
    what produced it."""

    states: np.ndarray
    inputs: np.ndarray
    origin: str
    certified: bool
    statement: str = ""
    parameters: Mapping = field(default_factory=dict)
    source: str = ""

    def __post_init__(self):
        if self.origin not in _ORIGINS:
            raise ValueError(f"origin must be one of {_ORIGINS}")
        s = np.asarray(self.states, bool).ravel()
        v = np.asarray(self.inputs, bool).ravel()
        if not s.any() or not v.any():
            raise ValueError("a progress fact needs at least one state and one input")
        if self.origin == "declared" and self.certified:
            raise ValueError("a declared progress fact is tested on samples, never certified")
        object.__setattr__(self, "states", s)
        object.__setattr__(self, "inputs", v)

    def check_sizes(self, n_states: int, n_inputs: int) -> None:
        """Raise ``ValueError`` unless the masks fit a system with these sizes."""
        if self.states.size != n_states or self.inputs.size != n_inputs:
            raise ValueError(
                f"progress fact for {self.states.size} states and {self.inputs.size} inputs, "
                f"system has {n_states} and {n_inputs}"
            )

    def assumption(self) -> Assumption:
        """The fact as an :class:`~ddma.core.Assumption` of a guarantee (name
        ``"progress"``, certified as the fact, register result R-0061)."""
        return Assumption(
            "progress",
            self.statement
            or (
                f"no concrete run stays for ever in the cells of {int(self.states.sum())} "
                f"abstract states while its inputs lie in {int(self.inputs.sum())} input cells"
            ),
            origin="given",
            parameters={"origin": self.origin, "source": self.source, **dict(self.parameters)},
            certified=bool(self.certified),
            results=("R-0061",),
        )


def progress_assumptions(facts) -> tuple:
    """The :class:`~ddma.core.Assumption` of each fact (empty for no facts)."""
    return tuple(f.assumption() for f in (facts or ()))


def _cells(abstraction):
    X, U = getattr(abstraction, "X", None), getattr(abstraction, "U", None)
    if X is None or U is None or not hasattr(X, "cell_boxes") or not hasattr(U, "cell_boxes"):
        raise TypeError("progress facts from cells need state and input partitions with boxes")
    if getattr(abstraction, "frame", None) is not None:
        raise TypeError("cells in a coordinate frame: give the boxes in the system's coordinates")
    if getattr(abstraction, "periodic", ()):
        raise TypeError(
            "periodic axes: a run can circle for ever inside the cells while a ranking function "
            "on the unwrapped coordinates keeps dropping, so facts are not made on such grids"
        )
    return X, U


def _masks(abstraction, states, inputs):
    X, U = _cells(abstraction)
    s = np.asarray(states, bool).ravel()
    v = np.asarray(inputs, bool).ravel()
    if s.size != X.n_cells or v.size != U.n_cells:
        raise ValueError("states and inputs must be masks over the state and input cells")
    if not s.any() or not v.any():
        raise ValueError("a progress fact needs at least one state and one input")
    return X, U, s, v


def affine_increment_bound(c, A, B=None, offset=None, extra_lo=None, extra_hi=None):
    """An increment bound for :func:`progress_from_increment_bound` when the ranking
    function is linear, :math:`h(x) = c^\\top x`, and the part of the dynamics it sees is
    affine and known: :math:`c^\\top x^+ = c^\\top (A x + B u + \\text{offset}) + e` with
    :math:`e \\in [\\text{extra\\_lo}, \\text{extra\\_hi}]` (a scalar range for everything
    else, for example the disturbance's effect; zero when omitted).

    Returns ``bound(x_lo, x_hi, u_lo, u_hi) -> (k,)``: the maximum of
    :math:`c^\\top((A - I) x + B u + \\text{offset}) + \\text{extra\\_hi}` over each box, which
    is exact for a linear function on a box (the maximum of :math:`a^\\top x` over a box is
    :math:`\\sum_j \\max(a_j \\underline{x}_j, a_j \\overline{x}_j)` [elementary])."""
    c = np.asarray(c, float).ravel()
    A = np.atleast_2d(np.asarray(A, float))
    n = c.size
    if A.shape != (n, n):
        raise ValueError("A must be (n, n) with n = len(c)")
    a = c @ (A - np.eye(n))
    b = None if B is None else c @ np.asarray(B, float).reshape(n, -1)
    off = 0.0 if offset is None else float(c @ np.asarray(offset, float).ravel())
    hi_extra = 0.0 if extra_hi is None else float(extra_hi)
    if extra_lo is not None and float(extra_lo) > hi_extra:
        raise ValueError("extra_lo must not exceed extra_hi")

    def _max(coef, lo, hi):  # max of coef^T z over the box; 0 * inf counts as 0
        with np.errstate(invalid="ignore"):
            m = np.maximum(coef * lo, coef * hi)
        return np.where(coef == 0, 0.0, m).sum(axis=1)

    def bound(x_lo, x_hi, u_lo, u_hi):
        out = _max(a, x_lo, x_hi) + off + hi_extra
        if b is not None:
            out = out + _max(b, u_lo, u_hi)
        return out

    return bound


def progress_from_increment_bound(
    abstraction,
    states,
    inputs,
    bound: Callable,
    decrease: float,
    rank_lower_bound: Optional[float] = None,
    certified: bool = False,
    source: str = "",
) -> ProgressFact:
    """A computed progress fact for the cells ``states`` and input cells ``inputs`` of a
    grid abstraction (masks over ``abstraction.X`` and ``abstraction.U``).

    ``bound(x_lo, x_hi, u_lo, u_hi) -> (k,)`` must bound from above the change
    :math:`h(f(x, u, w)) - h(x)` of a ranking function :math:`h` over each cell box, input
    cell box and every disturbance (for example :func:`affine_increment_bound`). The fact
    holds if the bound is at most :math:`-\\delta` (``decrease``) on every pair of ``states``
    and ``inputs`` and :math:`h` is bounded below on the cells (``rank_lower_bound``, or
    automatically when :math:`h` is continuous and the cells are bounded) [elementary].
    Raises ``ValueError`` naming a pair where the bound is above :math:`-\\delta`.
    ``certified``: whether the bound is known to hold for the concrete system; ddma cannot
    check a bound it is given, so the default is False (a guarantee using the fact is then
    conditional). Pass True only for a bound that holds by construction, for example
    :func:`affine_increment_bound` of a part of the dynamics that is known exactly.
    ``rank_lower_bound`` is recorded, not checked."""
    X, U, s, v = _masks(abstraction, states, inputs)
    delta = float(decrease)
    if not delta > 0:
        raise ValueError("decrease must be positive")
    qs, ps = np.flatnonzero(s), np.flatnonzero(v)
    x_lo, x_hi = X.cell_boxes(qs)
    if not (np.all(np.isfinite(x_lo)) and np.all(np.isfinite(x_hi))) and rank_lower_bound is None:
        raise ValueError("unbounded cells: give rank_lower_bound")
    u_lo, u_hi = U.cell_boxes(ps)
    Q = np.repeat(np.arange(qs.size), ps.size)
    P = np.tile(np.arange(ps.size), qs.size)
    b = np.asarray(bound(x_lo[Q], x_hi[Q], u_lo[P], u_hi[P]), float).ravel()
    bad = np.flatnonzero(~(b <= -delta))
    if bad.size:
        i = bad[np.argmax(b[bad])]
        raise ValueError(
            f"no progress: the change of the ranking function may reach {b[i]:.6g} > "
            f"{-delta:.6g} at state cell {qs[Q[i]]}, input cell {ps[P[i]]}"
        )
    return ProgressFact(
        s,
        v,
        "computed",
        bool(certified),
        statement=(
            f"a ranking function bounded below on the cells drops by at least {delta:g} per "
            "step from every cell of G under every input of V (increment bound over cells), "
            "so no concrete run stays in X_G for ever with inputs in U_V"
        ),
        parameters={
            "decrease": delta,
            "largest_increment": float(b.max()),
            "rank_lower_bound": rank_lower_bound,
        },
        source=source or "progress_from_increment_bound",
    )


def declare_progress(
    abstraction,
    system,
    states,
    inputs,
    rank: Callable,
    decrease: float,
    n_samples: int = 100_000,
    seed: int = 0,
    statement: str = "",
) -> ProgressFact:
    """A progress fact declared by the user and tested on samples of ``system``.

    The user states a ranking function ``rank(x) -> (k,)`` (:math:`h`), bounded below on the
    cells of ``states`` (true for a continuous :math:`h` on bounded cells), and a decrease
    :math:`\\delta > 0`: from every state of :math:`X_G` under every input of :math:`U_V` and
    every disturbance, the successor either leaves :math:`X_G` or has
    :math:`h(x^+) \\le h(x) - \\delta`. That gives the fact [elementary]. ddma draws
    ``n_samples`` triples: a cell of :math:`G` and an input cell of :math:`V` uniformly,
    then :math:`x`, :math:`u` uniformly in them and :math:`w` from the disturbance's law
    (uniform on its support when no law is given), and raises ``ValueError`` on the first
    sample that contradicts the statement. A passed test does not prove the fact: the result
    is a fact with ``certified = False``, so guarantees using it are conditional."""
    from ..system.statespace import _sample_uncertainty

    X, U, s, v = _masks(abstraction, states, inputs)
    delta = float(decrease)
    if not delta > 0:
        raise ValueError("decrease must be positive")
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    qs, ps = np.flatnonzero(s), np.flatnonzero(v)
    q = qs[rng.integers(0, qs.size, n)]
    p = ps[rng.integers(0, ps.size, n)]
    x_lo, x_hi = X.cell_boxes(q)
    u_lo, u_hi = U.cell_boxes(p)
    if not (np.all(np.isfinite(x_lo)) and np.all(np.isfinite(x_hi))):
        raise ValueError("declared progress facts need bounded cells (samples are drawn in them)")
    x = x_lo + rng.random(x_lo.shape) * (x_hi - x_lo)
    u = u_lo + rng.random(u_lo.shape) * (u_hi - u_lo)
    w = _sample_uncertainty(system.disturbance, rng, n, system.n_w)
    xn = np.asarray(system.step(x, u, w), float).reshape(n, -1)
    h, hn = np.asarray(rank(x), float).ravel(), np.asarray(rank(xn), float).ravel()
    inside = np.zeros(n, bool)
    if hasattr(X, "covers"):
        cov = np.asarray(X.covers(xn), bool)
    else:  # a successor outside the grid's box has left X_G
        lo, hi = X.grid_bounds() if hasattr(X, "grid_bounds") else (X.lo, X.hi)
        cov = np.all((xn >= lo) & (xn < hi), axis=1)
    if cov.any():
        inside[cov] = s[np.asarray(X.index_of(xn[cov]), np.intp)]
    bad = np.flatnonzero(inside & ~(hn <= h - delta))
    if bad.size:
        i = bad[0]
        raise ValueError(
            f"declared progress fact contradicted by a sample: x = {x[i]}, u = {u[i]}, "
            f"w = {w[i]}, rank drops by {h[i] - hn[i]:.6g} < {delta:g} and the successor stays "
            "in the cells"
        )
    return ProgressFact(
        s,
        v,
        "declared",
        False,
        statement=statement
        or (
            f"declared: a ranking function bounded below on the cells drops by at least "
            f"{delta:g} per step while the run stays in X_G with inputs in U_V (tested on "
            f"{n} samples, not proved)"
        ),
        parameters={
            "decrease": delta,
            "n_samples": n,
            "seed": int(seed),
            "smallest_drop_seen": float(np.min(np.where(inside, h - hn, np.inf)))
            if inside.any()
            else None,
        },
        source="declare_progress",
    )
