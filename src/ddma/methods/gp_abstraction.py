"""Grid abstractions of systems whose unknown part is learned with Gaussian processes
([hashimoto2022learning]).

The system is

.. math::

    x_{t+1} = f(x_t, u_t) + d(x_t) + v_t, \\qquad |v_{t,i}| \\le \\bar v_i,

with :math:`f` known, :math:`d` unknown, and each :math:`d_i` learned by a
:class:`~ddma.numerics.rkhs_regression.NoisyGaussianProcess` (known kernel, known bound :math:`B_i`
on its RKHS norm). The deterministic error bound of the process gives a set that contains
every successor, and with it a finite abstraction.

Two constructions:

- :func:`definition5_box`: the successor set of a lattice point exactly as printed in
  [hashimoto2022learning], Def. 5, with the margins :math:`L_f\\varepsilon +
  L_i\\sqrt{\\varepsilon} + \\eta_x`. :math:`R(\\varepsilon) = \\{(x_q, x): \\|x_q - x\\|_\\infty
  \\le \\varepsilon\\}` is then an approximate alternating simulation relation (Prop. 1);
- :class:`GPOracle`: the same idea per cell and per coordinate, as a successor oracle
  (:mod:`ddma.core.bound.oracles`): the known part on the cell, plus the range of each :math:`d_i`
  over the cell, plus the noise of each coordinate. "x lies in the cell" is a feedback
  refinement relation [elementary] (theory page R-0123, item 5). No lattice margin is needed,
  coordinates without an unknown part get none, and for
  :math:`\\varepsilon = \\eta_x` the box is never larger than that of Def. 5.

:func:`gp_safety` runs the safety game, and :func:`safe_exploration` the loop of
[hashimoto2022learning], Algs. 2 to 5: explore inside the invariant set, learn, abstract
again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Assumption, Citation
from ..core.geometry.sets import widen
from ..numerics.rkhs_regression import NoisyGaussianProcess

__all__ = [
    "AffineImage",
    "Exploration",
    "ExplorationRound",
    "GPOracle",
    "Residual",
    "definition5_box",
    "definition5_margin",
    "gp_safety",
    "safe_exploration",
]

SOURCE = "hashimoto2022learning"


@dataclass(frozen=True)
class AffineImage:
    """Box image of the known part :math:`f(x, u) = Ax + Bu + c` over boxes of states:
    ``(lo, hi, u) -> (ylo, yhi)``, exact per coordinate."""

    A: np.ndarray
    B: np.ndarray
    c: np.ndarray

    def __call__(self, lo, hi, u):
        A = np.asarray(self.A, float)
        mid = ((lo + hi) / 2) @ A.T + np.asarray(u) @ np.asarray(self.B, float).T + self.c
        r = ((hi - lo) / 2) @ np.abs(A).T
        return mid - r, mid + r


@dataclass(frozen=True)
class Residual:
    """The unknown part :math:`d_i` of one successor coordinate.

    - ``output``: the coordinate i; ``features``: the state coordinates it depends on;
    - ``gp``: what is known about it, a :class:`~ddma.numerics.rkhs_regression.NoisyGaussianProcess`
      on these features.
    """

    output: int
    features: tuple
    gp: NoisyGaussianProcess


class GPOracle:
    """Successor boxes of :math:`f(x, u) + d(x) + v` over boxes of states.

    - ``known(lo, hi, u) -> (ylo, yhi)``: a box that contains :math:`f` on the box ``[lo, hi]``
      (for example :class:`AffineImage`);
    - ``residuals``: one :class:`Residual` per coordinate with an unknown part;
    - ``noise``: :math:`\\bar v` per coordinate;
    - ``parts``: parts per axis for the range of :math:`d_i` over a cell
      (:meth:`~ddma.numerics.rkhs_regression.NoisyGaussianProcess.box_range`);
    - ``clip``: ``{coordinate: (lo, hi)}``, ranges in which a successor coordinate is ASSUMED
      to stay whatever the controller does (the speed of the car in front, for example). It
      becomes an uncertified assumption: the guarantee is then conditional on it. A cell with no
      successor in the range is refused, so the grid must fit the range;
    - ``freeze``: :math:`\\rho` of [hashimoto2022learning], Alg. 4: the range over a cell is not
      computed again by :meth:`update` once its half width is at most ``freeze`` (0: only
      exact ranges are kept).

    The ranges over cells depend on the feature coordinates only, so they are computed once per
    distinct feature box and kept.
    """

    name = "Gaussian process"
    #: relative margin against rounding on every box (:func:`ddma.core.geometry.sets.widen`)
    margin = 1e-12

    def __init__(self, known, residuals, noise, parts: int = 4, clip=None, freeze: float = 0.0):
        self.known, self.residuals = known, tuple(residuals)
        self.noise = np.asarray(noise, float)
        self.parts, self.freeze = int(parts), float(freeze)
        self.clip = {int(i): (float(a), float(b)) for i, (a, b) in (clip or {}).items()}
        outs = [int(r.output) for r in self.residuals]
        if len(set(outs)) != len(outs):
            raise ValueError("at most one residual per output coordinate")
        if self.noise.ndim != 1 or not np.all(np.isfinite(self.noise)) or np.any(self.noise < 0):
            raise ValueError("noise must give one finite bound >= 0 per coordinate")
        if any(not 0 <= i < self.noise.size for i in (*outs, *self.clip)):
            raise ValueError("a residual or clip names a coordinate that does not exist")
        for r in self.residuals:
            if len(r.features) != r.gp.dim:
                raise ValueError("a residual's features must match its process's dimension")
        self._ranges = [{} for _ in self.residuals]
        #: feature boxes whose range was computed, over the life of the oracle
        self.n_ranges_computed = 0

    def update(self, gps) -> GPOracle:
        """The oracle with new processes (one per residual, in order; more data for the same
        functions). Ranges already known are intersected with the new ones, and those within
        ``freeze`` are kept as they are."""
        new = GPOracle(
            self.known,
            [Residual(r.output, r.features, g) for r, g in zip(self.residuals, gps, strict=True)],
            self.noise,
            self.parts,
            self.clip,
            self.freeze,
        )
        old = getattr(self, "_old", [{} for _ in self.residuals])
        new._old = [{**a, **b} for a, b in zip(old, self._ranges)]
        new.n_ranges_computed = self.n_ranges_computed
        return new

    def residual_range(self, j: int, lo, hi):
        """``(rlo, rhi)``: the range of residual ``j`` over the feature boxes of the state
        boxes ``[lo, hi]`` (k, n)."""
        res = self.residuals[j]
        feats = list(res.features)
        keys, back = np.unique(np.hstack([lo[:, feats], hi[:, feats]]), axis=0, return_inverse=True)
        store, old = self._ranges[j], getattr(self, "_old", None)
        names = [key.tobytes() for key in keys]
        todo = []
        for i, name in enumerate(names):
            if name in store:
                continue
            known = None if old is None else old[j].get(name)
            if known is not None and (known[1] - known[0]) / 2 <= self.freeze:
                store[name] = known
            else:
                todo.append(i)
        if todo:
            m = len(feats)
            a, b = res.gp.box_range(keys[todo, :m], keys[todo, m:], self.parts)
            self.n_ranges_computed += len(todo)
            for i, x, y in zip(todo, a, b):
                known = None if old is None else old[j].get(names[i])
                if known is not None:  # both contain d on the box
                    x, y = max(x, known[0]), min(y, known[1])
                    if x > y:
                        raise ValueError("new data contradict the earlier range of a cell")
                store[names[i]] = (float(x), float(y))
        table = np.array([store[name] for name in names])
        return table[np.ravel(back)].T

    def box_image(self, lo, hi, u):
        """Boxes that contain every successor of ``[lo, hi]`` under ``u``."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        ylo, yhi = (np.array(a, float) for a in self.known(lo, hi, u))
        for j, res in enumerate(self.residuals):
            a, b = self.residual_range(j, lo, hi)
            ylo[:, res.output] += a
            yhi[:, res.output] += b
        ylo, yhi = ylo - self.noise, yhi + self.noise
        for i, (a, b) in self.clip.items():
            slack = self.margin * (1 + np.maximum(np.abs(ylo[:, i]), np.abs(yhi[:, i])))
            if np.any(ylo[:, i] > b + slack) or np.any(yhi[:, i] < a - slack):
                raise ValueError(f"coordinate {i} cannot stay in its assumed range")
            ylo[:, i], yhi[:, i] = np.clip(ylo[:, i], a, b), np.clip(yhi[:, i], a, b)
        return widen(ylo, yhi, self.margin)

    def assumption(self) -> Assumption:
        """The RKHS norm bounds, the noise bounds and, if any, the assumed ranges."""
        parts = [f"d_{r.output}: {r.gp.assumption().statement}" for r in self.residuals]
        parts.append(f"|v_i| <= {self.noise.tolist()}")
        params = {
            f"d_{r.output}": dict(r.gp.assumption().parameters, features=list(r.features))
            for r in self.residuals
        }
        params["noise"] = self.noise.tolist()
        name = "rkhs_norm_bound"
        if self.clip:
            parts.append(f"not checked: coordinates stay in their ranges {self.clip}")
            params["assumed_ranges"] = {str(i): list(r) for i, r in self.clip.items()}
            name = "rkhs_norm_bound_and_environment"
        return Assumption(
            name=name,
            statement="; ".join(parts),
            parameters=params,
            certified=not self.clip,
            # processes whose bounds hold with a probability only (R-0124): union bound
            confidence=max(
                0.0, 1.0 - sum(1.0 - r.gp.assumption().confidence for r in self.residuals)
            ),
            source=Citation(SOURCE, "Assumptions 1 and 2"),
        )

    @property
    def sources(self) -> tuple:
        """Citations of the error bounds and of the idea of the abstraction."""
        out = [Citation(SOURCE, "Def. 5, Prop. 1")]
        for r in self.residuals:
            out += [c for c in r.gp.sources if c not in out]
        return tuple(out)


def definition5_margin(epsilon, eta_x, lipschitz, holder, noise) -> np.ndarray:
    """What [hashimoto2022learning], Def. 5, adds on each side of a successor interval:
    :math:`\\sigma_v + L_f\\varepsilon + L_i\\sqrt\\varepsilon + \\eta_x`, per coordinate
    (``holder``: the :math:`L_i` of Lemma 1, 0 for a coordinate without unknown part)."""
    if not epsilon >= eta_x > 0:
        raise ValueError("Prop. 1 needs epsilon >= eta_x > 0")
    return noise + lipschitz * epsilon + np.asarray(holder, float) * np.sqrt(epsilon) + eta_x


def definition5_box(f, residuals, x, u, margin):
    """The successor box of lattice points ``x`` (k, n) under ``u`` (k, m) exactly as in
    [hashimoto2022learning], Def. 5 (iii): ``[f_i + r_lo,i - margin_i, f_i + r_hi,i +
    margin_i]``, with ``[r_lo,i, r_hi,i]`` the interval of the process at the lattice point.
    The successors are the lattice points in it."""
    y = np.asarray(f(x, u), float)
    lo, hi = y - margin, y + margin
    for r in residuals:
        a, b = r.gp.interval(x[:, list(r.features)])
        lo[:, r.output] += a
        hi[:, r.output] += b
    return lo, hi


def gp_safety(oracle, X, inputs, cells, safe, known_winning=None, *, system=None):
    """Grid abstraction from ``oracle`` and its maximal safety controller.

    - ``X``, ``inputs``, ``cells``: as in :func:`ddma.core.bound.oracles.build_oracle_abstraction`
      (``cells`` may be a partition whose box is X);
    - ``safe(lo, hi) -> mask``: which cells ``[lo, hi]`` lie in the safe set;
    - ``known_winning``: a set of cells known to be controlled invariant, from an earlier
      round ([hashimoto2022learning], Alg. 5; :func:`ddma.safety`).

    Returns the :class:`ddma.Controller`; its ``abstraction`` is the grid abstraction."""
    from ..core.bound.oracles import build_oracle_abstraction
    from ..synthesis.controllers import safety

    abst = build_oracle_abstraction(
        oracle, X, inputs, cells, system=system, method_name="ddma.gp_abstraction"
    )
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    mask = np.asarray(safe(lo, hi), bool)
    return safety(abst, mask, known_winning=known_winning)


@dataclass
class ExplorationRound:
    """One round of :func:`safe_exploration`: the number of data points used, the winning
    cells, the state at its start, the visited states and the largest half width of each
    residual over the cells of the invariant set."""

    n_data: int
    winning: np.ndarray
    x: np.ndarray
    states: np.ndarray
    n_ranges_computed: int = 0

    @property
    def n_winning(self) -> int:
        """Number of winning cells."""
        return int(np.sum(self.winning))


@dataclass
class Exploration:
    """Result of :func:`safe_exploration`: the rounds, the last oracle and controller, and
    why it stopped (``"fixed point"``, ``"max_rounds"``)."""

    rounds: list = field(default_factory=list)
    oracle: GPOracle | None = None
    controller: object = None
    stopped: str = "max_rounds"

    @property
    def sizes(self) -> list:
        """Winning cells per round."""
        return [r.n_winning for r in self.rounds]


def safe_exploration(
    plant,
    f,
    oracle: GPOracle,
    X,
    inputs,
    cells,
    safe,
    x0,
    *,
    steps: int,
    max_rounds: int = 20,
    observe=None,
    reuse: bool = True,
    patience: int = 1,
) -> Exploration:
    """The loop of [hashimoto2022learning], Alg. 2: abstract, explore ``steps`` steps inside
    the invariant set, learn from the visited states, repeat until the set stops growing.

    - ``plant(x, u) -> x'``: the real system, one state at a time;
    - ``f(x, u)``: the known part on rows;
    - ``oracle``: the first model (data that already make the first invariant set non-empty and
      contain ``x0`` in it: Alg. 2's first phase, which needs a controller given by the user);
    - ``observe(x, u, x') -> values per residual``: how an observation of each :math:`d_i` is
      made; default :math:`x'_i - f_i(x, u)`, whose error is the noise :math:`\\bar v_i`;
    - ``reuse``: keep earlier winning cells (Alg. 5);
    - ``patience``: stop after this many rounds in a row without a new cell. Alg. 2 stops
      after one, which says only that the last ``steps`` observations did not help, not that
      no further observation can.

    Among the allowed inputs of the current cell the one whose noise-free predicted successor
    has the largest summed posterior variance is applied (Alg. 3, line 4). A state of the
    invariant set stays in it, so every visited state is safe.

    Alg. 2 only tests that the first invariant set is non-empty before it hands over to this
    loop; the state must also lie IN it (R-0123, item 7), and a ValueError says so when it
    does not."""
    out = Exploration()
    x = np.asarray(x0, float).ravel()
    known, idle = None, 0
    if observe is None:
        for r in oracle.residuals:
            if np.isinf(r.gp.noise_bound):
                raise ValueError(
                    f"the process of coordinate {r.output} expects random errors with mean 0, but "
                    "the noise of the system is only bounded; use NoisyGaussianProcess or pass "
                    "observe"
                )
            if r.gp.noise_bound < oracle.noise[r.output]:
                raise ValueError(
                    f"the process of coordinate {r.output} assumes errors up to "
                    f"{r.gp.noise_bound:g}, but the noise there is up to "
                    f"{oracle.noise[r.output]:g}; pass observe if d is measured more exactly"
                )
    gps = [r.gp for r in oracle.residuals]
    for k in range(int(max_rounds)):
        ctrl = gp_safety(oracle, X, inputs, cells, safe, known if reuse else None)
        win = ctrl.domain
        out.rounds.append(
            ExplorationRound(
                max((len(g) for g in gps), default=0),
                win.copy(),
                x.copy(),
                np.zeros((0, x.size)),
                oracle.n_ranges_computed,
            )
        )
        out.oracle, out.controller = oracle, ctrl
        idle = idle + 1 if known is not None and np.array_equal(win, known) else 0
        if idle >= int(patience):
            out.stopped = "fixed point"
            break
        if k == int(max_rounds) - 1:
            break
        known = win
        visited, applied, nxt = [x.copy()], [], []
        for _ in range(int(steps)):
            ps = ctrl.input_cells(x)
            if ps.size == 0:
                raise ValueError(
                    "the state is not in the invariant set: keep the initial controller until it is"
                    if k == 0 and not applied
                    else "the state left the invariant set: an assumption does not hold"
                )
            U = ctrl.abstraction.U.points[ps]
            pred = np.asarray(f(np.repeat(x[None], len(U), 0), U), float)
            for r, g in zip(oracle.residuals, gps):
                pred[:, r.output] += g.posterior(x[None, list(r.features)])[0]
            score = sum(
                g.posterior(pred[:, list(r.features)])[1] for r, g in zip(oracle.residuals, gps)
            )
            u = U[int(np.argmax(score))]
            xn = np.asarray(plant(x, u), float).ravel()
            applied.append(u)
            nxt.append(xn)
            x = xn
            visited.append(x.copy())
        Xv, Uv, Xn = np.array(visited[:-1]), np.array(applied), np.array(nxt)
        out.rounds[-1].states = np.array(visited)
        if observe is None:
            D = Xn - np.asarray(f(Xv, Uv), float)
            values = [D[:, r.output] for r in oracle.residuals]
        else:
            values = observe(Xv, Uv, Xn)
        gps = [
            g.add(Xv[:, list(r.features)], y)
            for r, g, y in zip(oracle.residuals, gps, values, strict=True)
        ]
        oracle = oracle.update(gps)
    return out
