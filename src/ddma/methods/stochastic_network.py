"""Neural networks with random noise as interval models, and splitting cells for a goal in LTLf.

Adams, Lahijanian and Laurenti 2022 (`adams2022formal`): the system switches between networks and
Gaussian noise is added,

.. math:: x^+ = f_a(x) + \\varsigma, \\qquad a \\in \\{0, \\dots, m - 1\\},

the controller picks :math:`a`, and a goal in temporal logic on finite runs is to be met with the
largest probability. The networks are the dynamics here, not an approximation of something else: no
claim is made about the system the networks were trained on.

1. :func:`network_system` builds the random system. On a cell, each network lies between two
   affine functions :math:`\\check f \\le f \\le \\hat f`
   (:meth:`~ddma.methods.neural_network.NeuralNetwork.linear_bounds`). The box around their values
   gives bounds on the probability of landing in another cell (Thm. 1; ``R-0090``), and the
   convex hull of the boxes :math:`[\\check f(v), \\hat f(v)]` at the corners :math:`v` of the
   cell gives larger lower bounds (Prop. 1, Lemma 1): :class:`AffineBoundSystem`.
2. :func:`ddma.core.interval_abstraction` makes the interval model from them.
3. :func:`trace_bounds` finds a controller for the goal and its probability (Sec. V, Thm. 2).
4. :func:`refine_for_trace` splits the cells that matter most and starts again (Sec. V-A).

For noise with a full covariance matrix, :func:`whiten` moves to the coordinates in which it is the
identity; a network followed or preceded by a linear map is again a network.

What ddma does differently is listed on the method page; the statements are in ``R-0113``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.multiresolution import AdaptiveBoxPartition
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import CellOrOutside, interval_abstraction
from ..core.geometry.sets import Box, FiniteSet
from ..core.goal.ltl import Formula, parse_ltl
from ..core.guarantee.abstractions import Abstraction
from ..core.system.noise import GaussianNoise, coordinate_least
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import LandingRange, StochasticSystem, _boxes
from ..synthesis.finite_traces import prefix_automaton, prefix_probability
from ..synthesis.random_goals import AutomatonBounds, _state_labels, automaton_bounds
from .formula_refinement import _given, _parents
from .neural_network import LinearBounds, NeuralNetwork

__all__ = [
    "AffineBoundSystem",
    "TraceBounds",
    "TraceRefinement",
    "network_system",
    "refine_for_trace",
    "trace_bounds",
    "whiten",
]

HULLS = ("overlap", "all", "none")
SCORES = ("into", "out_of")
AXES = ("longest_image", "source")
_INSIDE = "inside_cells"
_DECIDED = 1e-7  # the lower values lose 1e-10 per step


# ------------------------------------------------------------------ the system
@dataclass(frozen=True, eq=False)
class AffineBoundSystem(StochasticSystem):
    """A random system whose noise-free part has affine bounds on boxes.

    ``affine_bounds(x_lo, x_hi, u_lo, u_hi)`` returns, per row, affine functions below and above
    :math:`f_0(\\cdot, u)` on the box of states, for every input of the input box, as a
    :class:`~ddma.methods.neural_network.LinearBounds` in the states
    (:math:`x = c + r \\odot t`, :math:`t \\in [-1, 1]^n`). Any map with such bounds will do,
    not only a network. The noise scale has to be constant.

    The means that can occur from a cell lie in the convex hull of the boxes
    :math:`[\\check f(v), \\hat f(v)]`, :math:`v` the corners of the cell (`adams2022formal`,
    Prop. 1). The probability of landing in a box is log-concave in the mean, so its smallest
    value over the hull is taken at a corner of one of these boxes (Lemma 1), and for each
    :math:`v` coordinate by coordinate, because the noise coordinates are independent (``R-0113``,
    item 2). ``hull`` says for which targets this is done:

    - ``"overlap"``: those that meet the box around the hull, as in the source (App. I-A.2);
    - ``"all"``: every target; never worse, and costs :math:`2^n` evaluations for each;
    - ``"none"``: only the box around the hull (Thm. 1).

    The upper bounds are those of the box in every case."""

    affine_bounds: Callable = None
    hull: str = "overlap"

    def __post_init__(self):
        super().__post_init__()
        if not callable(self.affine_bounds):
            raise TypeError("affine_bounds must be a function of a box of states and of inputs")
        if self.hull not in HULLS:
            raise ValueError(f"hull must be one of {HULLS}")
        form = self.noise_form
        if form is None or callable(form.scale) or form.clip_to is not None:
            raise ValueError("affine bounds need f(x, u) + s * noise with a constant scale s")
        if self.n_w:
            raise ValueError("a worst-case disturbance has to be part of affine_bounds: n_w = 0")

    def landing_range(self, x_lo, x_hi, u_lo, u_hi, targets, beta=None) -> LandingRange:
        """As :meth:`ddma.core.StochasticSystem.landing_range`, with the larger lower bounds."""
        out = super().landing_range(x_lo, x_hi, u_lo, u_hi, targets, beta)
        components = getattr(self.law, "components", None)
        if self.hull == "none" or components is None:
            return out
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi))
        k, n = x_lo.shape
        u_lo, u_hi = (np.asarray(v, float).reshape(-1, self.n_u) for v in (u_lo, u_hi))
        u_lo, u_hi = (np.broadcast_to(v, (k, self.n_u)) for v in (u_lo, u_hi))
        B = self.affine_bounds(x_lo, x_hi, u_lo, u_hi)
        lo, hi, _ = _boxes(targets, n)
        a, b = B.interval()
        if self.hull == "all":
            row, col = np.divmod(np.arange(k * len(lo)), len(lo))
        else:
            meet = np.ones((k, len(lo)), bool)
            for i in range(n):
                meet &= (lo[None, :, i] <= b[:, None, i]) & (hi[None, :, i] >= a[:, None, i])
            row, col = np.nonzero(meet)
        scale = np.broadcast_to(1.0 if self.noise_form.scale is None else self.noise_form.scale, n)
        signs = 1.0 - 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        # values of both functions at the corners: (corners, k, n)
        low = B.b_lo + np.einsum("kij,vj->vki", B.A_lo, signs)
        high = B.b_hi + np.einsum("kij,vj->vki", B.A_hi, signs)
        low, high = np.minimum(low, high), np.maximum(low, high)
        # the targets share their sides: per coordinate a table (corner, box of states, side)
        tables = []
        for i, law in enumerate(components):
            side, at = np.unique(np.stack([lo[:, i], hi[:, i]]), axis=1, return_inverse=True)
            table = coordinate_least(
                law, side[0], side[1], low[:, :, i, None], high[:, :, i, None], scale[i]
            )
            tables.append((table, at.reshape(-1)[col]))
        best = np.full(row.size, np.inf)
        for v in range(len(signs)):
            p = 1.0
            for table, at in tables:
                p = p * table[v][row, at]
            best = np.minimum(best, p)
        better = out.lo.copy()
        # the products are rounded, as in IndependentNoise.box_range
        best = np.where(best == 1.0, 1.0, best * (1 - n * np.finfo(float).eps))
        better[row, col] = np.maximum(better[row, col], best)
        return LandingRange(better, np.maximum(out.hi, better), out.beta)


class _Networks:
    """One network per input value 0, 1, ...: values, boxes and affine bounds."""

    def __init__(self, networks):
        self.networks = tuple(networks)
        self._last = None

    def _which(self, u_lo, u_hi):
        if np.any(u_lo != u_hi):
            raise ValueError("the bounds need one network per row: a point as the input cell")
        return u_lo[:, 0].astype(int)

    def step(self, x, u, w=None):
        """:math:`f_a(x)` per row."""
        a = np.asarray(u)[:, 0].astype(int)
        out = np.empty(x.shape)
        for i in np.unique(a):
            out[a == i] = self.networks[i](x[a == i])
        return out

    def affine_bounds(self, x_lo, x_hi, u_lo, u_hi) -> LinearBounds:
        """The affine bounds of the network of each row. The last answer is kept, since a model
        asks for the same rows several times."""
        a = self._which(u_lo, u_hi)
        if self._last is not None:
            key, B = self._last
            if all(np.array_equal(p, q) for p, q in zip(key, (x_lo, x_hi, a))):
                return B
        k, n = x_lo.shape
        B = LinearBounds(*(np.empty(s) for s in ((k, n, n), (k, n), (k, n, n), (k, n))))
        for i in np.unique(a):
            rows = np.flatnonzero(a == i)
            for at in range(0, rows.size, 4096):
                r = rows[at : at + 4096]
                one = self.networks[i].linear_bounds(x_lo[r], x_hi[r])
                B.A_lo[r], B.b_lo[r], B.A_hi[r], B.b_hi[r] = one.A_lo, one.b_lo, one.A_hi, one.b_hi
        self._last = ((x_lo.copy(), x_hi.copy(), a.copy()), B)
        return B

    def box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """The box around the affine bounds."""
        a, b = self.affine_bounds(x_lo, x_hi, u_lo, u_hi).interval()
        return np.minimum(a, b), np.maximum(a, b)  # on a point the two cross by rounding


def network_system(
    networks: Sequence[NeuralNetwork], states: Box, noise, *, hull: str = "overlap", name: str = ""
) -> AffineBoundSystem:
    """:math:`x^+ = f_a(x) + \\varsigma` with one network per input :math:`a = 0, \\dots, m - 1`
    (`adams2022formal`, eq. (1)). One network alone is a system whose only input is 0.

    ``states``: the box :math:`X_{safe}`. ``noise``: a law with independent coordinates, such as
    ``GaussianNoise(0.0, std=...)``; for a full covariance matrix see :func:`whiten`. ``hull``:
    see :class:`AffineBoundSystem`."""
    networks = tuple(networks)
    if not networks or any(f.n_in != states.dim or f.n_out != states.dim for f in networks):
        raise ValueError(f"give networks from R^{states.dim} to itself")
    maps = _Networks(networks)
    nominal = DiscreteTimeSystem(
        maps.step, states, FiniteSet(np.arange(len(networks), dtype=float)[:, None]),
        name=name or "networks with noise", input_names=("network",),
    )  # fmt: skip
    base = StochasticSystem.from_nominal(nominal, noise, nominal_box=maps.box)
    return AffineBoundSystem(
        base.dynamics, base.state_space, base.input_space, noise=base.noise, name=base.name,
        input_names=base.input_names, affine_bounds=maps.affine_bounds, hull=hull,
    )  # fmt: skip


def whiten(networks: Sequence[NeuralNetwork], noise: GaussianNoise) -> tuple:
    """``(T, networks, noise)`` in the coordinates :math:`z = T x` in which the Gaussian noise has
    the identity as covariance: :math:`T = \\Lambda^{-1/2} V^\\top` for the covariance
    :math:`V \\Lambda V^\\top` (`adams2022formal`, Sec. IV), and
    :math:`z \\mapsto T f_a(T^{-1} z)` is the network with :math:`W_1 T^{-1}` as first and
    :math:`T W_L, T b_L` as last layer [elementary].

    Cells, :math:`X_{safe}` and the sets of the goal are then boxes in :math:`z`."""
    if noise.cut_off is not None:
        raise TypeError("noise that is cut off has no independent coordinates after a rotation")
    values, V = np.linalg.eigh(noise.cov)
    if values.min() <= 1e-12 * values.max():
        raise ValueError("the covariance matrix is singular")
    T = (V / np.sqrt(values)).T
    back = V * np.sqrt(values)
    out = []
    for f in networks:
        W, b = list(f.weights), list(f.biases)
        W[0] = W[0] @ back
        W[-1], b[-1] = T @ W[-1], T @ b[-1]
        out.append(NeuralNetwork(W, b, slope=f.slope, activation=f.activation))
    return T, out, GaussianNoise(T @ noise.mean, np.eye(noise.dim))


# ------------------------------------------------------------------ the goal
@dataclass(frozen=True, eq=False)
class TraceBounds:
    """What :func:`trace_bounds` returns, per cell and, last, for the outside.

    - ``lower``: with ``controller`` the goal is met with at least this probability
      (`adams2022formal`, eq. (11));
    - ``own_upper``: with ``controller`` it is met with at most this probability (eq. (12));
    - ``upper``: no controller of the class named in ``guarantee`` does better;
    - ``goal``: the :class:`~ddma.synthesis.random_goals.AutomatonBounds` behind them."""

    lower: np.ndarray
    own_upper: np.ndarray
    upper: np.ndarray
    goal: AutomatonBounds

    @property
    def controller(self):
        """The controller; its memory is a state of the goal's automaton."""
        return self.goal.controller

    @property
    def guarantee(self):
        """What is claimed for ``lower`` and ``upper``."""
        return self.goal.guarantee

    def classify(self, p: float) -> tuple:
        """``(yes, no)``: the cells from which the controller meets the goal with probability at
        least ``p``, and those from which it does so with a smaller one (Fig. 3 of the source)."""
        return self.lower >= p, self.own_upper < p


def _sets_for(abstraction: Abstraction, sets: Mapping, stay_inside: bool) -> dict:
    witness = abstraction.relation.witness
    out = dict(sets)
    if stay_inside:
        if not isinstance(witness, CellOrOutside):
            raise TypeError("stay_inside needs a model made of cells and one state outside")
        if _INSIDE in out:
            raise ValueError(f"{_INSIDE!r} is a reserved name")
        mask = np.ones(witness.partition.n_cells + 1, bool)
        mask[witness.outside] = False
        out[_INSIDE] = mask
    return out


def trace_bounds(
    abstraction: Abstraction, formula, sets: Mapping, *, stay_inside: bool = True
) -> TraceBounds:
    """A controller that makes the probability large that some prefix of the run satisfies the LTLf
    ``formula``, with bounds for the real system (`adams2022formal`, Problem 1 and Thm. 2; the
    bounds of ddma: ``R-0103``, ``R-0096``, item 10).

    ``sets``: name -> set of states, or a mask over the states of the model. ``stay_inside``: until
    the formula is satisfied the state has to stay in the cells (:math:`X_{safe}`), as in the
    source. There is no time limit. ``formula`` is read by
    :func:`~ddma.synthesis.finite_traces.prefix_automaton`, for example ``G !o & F d``."""
    f = parse_ltl(formula) if isinstance(formula, str) else formula
    sets = _sets_for(abstraction, sets, stay_inside)
    goal = f
    if stay_inside:
        goal = Formula.make("and", Formula.make("G", Formula.ap(_INSIDE)), f)
    automaton = prefix_automaton(goal)
    missing = f.atoms() - set(sets)
    if missing:
        raise ValueError(f"no set given for {sorted(missing)}")
    sets = {name: sets[name] for name in automaton.aps}
    result = automaton_bounds(
        abstraction, automaton, sets, specification=str(f), solve=prefix_probability
    )
    finite = abstraction.abstract.stochastic_transitions()
    labels = _state_labels(abstraction, sets)
    own = prefix_probability(finite, automaton, labels, policy=result.model.policy)
    # both are upper bounds for this controller
    own_upper = np.minimum(own.upper, result.upper)
    return TraceBounds(result.lower, np.maximum(own_upper, result.lower), result.upper, result)


# ------------------------------------------------------------------ splitting cells
@dataclass(frozen=True, eq=False)
class TraceRefinement:
    """What :func:`refine_for_trace` returns: the last ``cells``, their ``abstraction`` and its
    ``result``, and per round ``history`` = (number of cells, mean of ``lower``, mean of
    ``own_upper``), the means weighted by volume."""

    cells: AdaptiveBoxPartition
    abstraction: Abstraction
    result: TraceBounds
    history: list = field(repr=False)

    def volume(self, mask) -> float:
        """Volume of the cells in ``mask`` (one entry per cell, with or without the outside)."""
        lo, hi = self.cells.cell_boxes(np.arange(self.cells.n_cells))
        return float(np.prod(hi - lo, axis=1)[np.asarray(mask)[: self.cells.n_cells]].sum())


def _score(model, result: TraceBounds, rule: str) -> np.ndarray:
    """:math:`\\theta(q)`: the gap of a cell times the summed widths of the intervals on the
    probabilities of moving into it from the cells (as in the source), or out of it. A gap of the
    size of the numerical tolerance counts as none."""
    ptr, idx, lower, upper = model.table()
    width = upper - lower
    n = model.n_states
    if rule == "into":
        cells = slice(ptr[(n - 1) * model.n_inputs])  # without the moves of the outside
        total = np.bincount(idx[cells], weights=width[cells], minlength=n)
    else:
        pair = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
        total = np.bincount(pair // model.n_inputs, weights=width, minlength=n)
    gap = result.own_upper - result.lower
    return np.where(gap > _DECIDED, gap * total, 0.0)[: n - 1]


def _axes(system, lo, hi, rule: str) -> np.ndarray:
    """The coordinate along which each box is halved: the edge whose image under one of the affine
    bounds is longest, or, as in the source, the one that is stretched most."""
    best = np.zeros(lo.shape)
    for u in system.input_space.points:
        U = np.broadcast_to(u, (len(lo), u.size))
        B = system.affine_bounds(lo, hi, U, U)
        for A in (B.A_lo, B.A_hi):
            best = np.maximum(best, np.sqrt((A**2).sum(axis=1)))  # half the image of each edge
    if rule == "source":
        best = best / (0.5 * (hi - lo))
    # a map that is constant on the cell has no such edge: take the longest side
    return np.where(best.max(axis=1) > 0, best.argmax(axis=1), (hi - lo).argmax(axis=1))


def refine_for_trace(
    system: AffineBoundSystem, cells, formula, sets: Mapping, *, rounds: int, per_round: int,
    score: str = "into", axis: str = "longest_image", stay_inside: bool = True,
) -> TraceRefinement:  # fmt: skip
    """Make the model, find a controller, halve the ``per_round`` cells with the largest score and
    repeat ``rounds`` times (`adams2022formal`, Sec. V-A).

    - ``cells``: the first partition of :math:`X_{safe}`, a grid or an
      :class:`~ddma.core.AdaptiveBoxPartition`;
    - ``sets``: name -> set of states, or a mask over the first cells, best from
      :func:`~ddma.methods.formula_refinement.aligned_masks` for sets that are unions of cells;
    - ``score``: ``"into"`` is the score :math:`\\theta` as printed, with the uncertainty of the
      moves into a cell; ``"out_of"`` takes the moves out of it;
    - ``axis``: ``"longest_image"`` halves the edge of the cell whose image is longest. ``"source"``
      halves the edge that is stretched most (App. I-B). That ratio does not depend on how long
      the edge is, so on a part of the state space where the network is affine it always gives the
      same coordinate, and the cells never get smaller in the others (``R-0113``, item 4).

    A cell without a gap (up to 1e-7) is never split. The result is that of the last round; a
    bound can get worse by a split (see :func:`ddma.core.interval_abstraction`)."""
    if not isinstance(system, AffineBoundSystem):
        raise TypeError("the system needs affine bounds (network_system, AffineBoundSystem)")
    if not isinstance(system.input_space, FiniteSet):
        raise TypeError("the input set has to be finite")
    if score not in SCORES or axis not in AXES:
        raise ValueError(f"score must be one of {SCORES} and axis one of {AXES}")
    if rounds < 0 or per_round < 1:
        raise ValueError("rounds must be >= 0 and per_round >= 1")
    if not isinstance(cells, AdaptiveBoxPartition):
        cells = AdaptiveBoxPartition(cells)
    inputs = FinitePointPartition(system.input_space)
    first, model, history = cells, None, []
    for left in range(rounds, -1, -1):
        model = interval_abstraction(system, cells, inputs, previous=model)
        now = _given(sets, _parents(cells, first), first.n_cells)
        result = trace_bounds(model, formula, now, stay_inside=stay_inside)
        lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
        size = np.prod(hi - lo, axis=1) / np.prod(cells.hi - cells.lo)
        history.append(
            (cells.n_cells, float(size @ result.lower[:-1]), float(size @ result.own_upper[:-1]))
        )
        theta = _score(model.abstract.stochastic_transitions(), result, score)
        split = np.argsort(-theta, kind="stable")[:per_round]
        split = split[theta[split] > 0]
        if not left or not split.size:
            break
        along, middle = _axes(system, lo[split], hi[split], axis), 0.5 * (lo + hi)[split]
        for i in np.unique(along):  # the numbers of the cells change with every cut
            cells = cells.split(cells.index_of(middle[along == i]), axes=[i])
    return TraceRefinement(cells, model, result, history)
