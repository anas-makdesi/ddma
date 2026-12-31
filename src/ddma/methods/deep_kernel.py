"""Gaussian processes on the outputs of a network (deep kernels) as models of an unknown system,
and what they prove about it (Reed, Laurenti and Lahijanian 2023, `reed2023promises`; theory page
``R-0133``).

The system is :math:`x^+ = f_a(x) + v` with finitely many inputs :math:`a`, an unknown
:math:`f_a` and Gaussian noise :math:`v` with known independent coordinates. For every input and
every coordinate :math:`j` a network :math:`g_a` is trained on data; then :math:`f_{a,j}` is
modelled as a draw from a Gaussian process with the deep kernel

.. math::

    k(x, x') = s^2 \\exp\\big(-\\tfrac12 |g_a(x) - g_a(x')|^2 / \\ell^2\\big),

and conditioned on a few hundred transitions. The network does the work of a good prior, so few
transitions are enough and the regression stays small.

- :class:`DeepKernelModel`: the posterior mean and standard deviation, their ranges on boxes of
  states, and a bound on the error that holds on a whole box; :func:`fit_deep_kernel` makes one
  from data;
- :func:`fixed_error_system`: the system with the error of the model as a *worst-case*
  disturbance. With probability :math:`1 - \\delta` over the unknown function, given the data, the
  real system is one of its runs, for all times. **Use this one.**
- :func:`redrawn_error_system`: the system of the source, in which the error of the model is part of
  the noise and is drawn again in every step. Its finite model is a model of *that* system. The
  source claims it for the real one (Thm. 2), and that is false as soon as a run has two steps:
  the unknown function is drawn once and its error comes back at every visit (``R-0133``, item 3).

Both are :class:`~ddma.core.StochasticSystem` records, for
:func:`ddma.core.interval_abstraction` and :func:`~ddma.methods.stochastic_network.trace_bounds`,
or for :mod:`ddma.methods.sparse_traces` when there are many cells.

That the unknown function is a draw from this process is an assumption. The data cannot prove it,
and a network that maps two states with different successors to one point makes it false.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core import Box, DiscreteTimeSystem, FiniteSet, GaussianNoise, StochasticSystem
from ..core.guarantee.guarantees import Assumption, Citation
from ..numerics.gaussian_process import GaussianProcess

__all__ = [
    "DeepKernelModel",
    "fit_deep_kernel",
    "fit_hyperparameters",
    "fixed_error_system",
    "model_assumption",
    "redrawn_error_system",
    "split_axis",
]

FEATURES = ("all", "own")
#: added to the noise variance in the likelihood, times the signal variance
_JITTER = 1e-10
_SOURCE = "reed2023promises"
_RESULT = "R-0133"


def fit_hyperparameters(Z, y, *, noise=None, start=None) -> tuple:
    """``(lengthscale, signal, noise)`` of a squared-exponential kernel with one length scale that
    make the marginal likelihood of the data large (one output ``y``). ``noise``: a known standard
    deviation of the errors in ``y``; None: fitted too. A local search from ``start`` and from two
    other points; no guarantee that it is the best. A fitted noise is at least 1e-5 times the
    signal."""
    from scipy.linalg import cho_solve, cholesky
    from scipy.optimize import minimize
    from scipy.spatial.distance import cdist

    Z = np.atleast_2d(np.asarray(Z, float))
    y = np.asarray(y, float).reshape(-1)
    sq = np.maximum((Z * Z).sum(1)[:, None] + (Z * Z).sum(1) - 2 * Z @ Z.T, 0.0)
    if (Z * Z).sum(1).max() > 1e5 * sq.max():  # far from the origin these differences cancel
        sq = cdist(Z, Z, "sqeuclidean")
    N = len(y)
    size = max(float(np.sqrt(np.mean(y**2))), 1e-6)
    width = max(float(np.sqrt(sq.max() / 2)), 1e-6)

    def loss(p):
        ell, s = np.exp(p[:2])
        sn = np.exp(p[2]) if noise is None else float(noise)
        E = s**2 * np.exp(-0.5 * sq / ell**2)
        try:
            L = cholesky(E + (sn**2 + _JITTER * s**2) * np.eye(N), lower=True)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros(p.size)
        inv = cho_solve((L, True), np.eye(N))
        a = inv @ y
        M = inv - np.outer(a, a)
        grad = [0.5 * np.sum(M * E * sq) / ell**2, np.sum(M * E)]
        if noise is None:
            grad.append(sn**2 * np.trace(M))
        return 0.5 * y @ a + np.log(np.diag(L)).sum(), np.array(grad)

    first = [] if start is None else [np.log(np.asarray(start, float))]
    first += [np.log([w * width, size, 0.05 * size]) for w in (0.3, 1.0)]
    n = 3 if noise is None else 2
    near = [(np.log(1e-3 * width), np.log(1e3 * width)), (np.log(1e-2 * size), np.log(1e3 * size)),
            (np.log(1e-5 * size), np.log(10 * size))][:n]  # fmt: skip
    best = min(
        (minimize(loss, p[:n], jac=True, method="L-BFGS-B", bounds=near) for p in first),
        key=lambda r: r.fun,
    )
    ell, s = (float(v) for v in np.exp(best.x[:2]))
    if noise is not None:
        return ell, s, float(noise)
    # the likelihood was that of this noise; without the added part the matrix of the process can
    # fail to be positive definite in floating point, and the deviations depend on rounding
    return ell, s, float(np.sqrt(np.exp(2 * best.x[2]) + _JITTER * s**2))


def _cut(lo, hi, cuts) -> tuple:
    """The parts of the boxes, ``cuts[i]`` along axis i, those of one box in a row."""
    if max(cuts) == 1:
        return lo, hi
    n, k = len(cuts), np.asarray(cuts)
    at = np.stack(np.meshgrid(*[np.arange(c) for c in cuts], indexing="ij"), -1).reshape(1, -1, n)
    step = (hi - lo)[:, None] / k
    low = lo[:, None] + at * step
    high = np.where(at == k - 1, hi[:, None], lo[:, None] + (at + 1) * step)
    return low.reshape(-1, n), np.maximum(low, high).reshape(-1, n)


class DeepKernelModel:
    """The posterior of a system's map for one input: per output one Gaussian process on features.

    Parameters
    ----------
    X, Y : the transitions that are conditioned on, rows (N, n) and (N, m).
    lengthscales, signals, noises : one number per output (or one for all).
    features : the network :math:`g_a` (a :class:`~ddma.methods.neural_network.NeuralNetwork`, or
        any function of rows with ``box_bounds``); None: the states themselves (a plain process).
    use : ``"all"``: the process of every output sees all features; ``"own"``: that of output j
        sees feature j only. The source calls these two DKL^F and DKL^S.
    prior_mean : a network that is subtracted from the data and added to the mean (the model NN-GP
        of the source); None: the prior mean is zero.
    cuts : how many parts of a box of states are given to the network, one number per axis
        (default 1). The box of the features is the hull over the parts. The bounds of a deep
        network on a wide box are loose, and this makes them closer.
    """

    def __init__(self, X, Y, lengthscales, signals, noises, *, features=None, use="all",
                 prior_mean=None, cuts=None):  # fmt: skip
        if use not in FEATURES:
            raise ValueError(f"use must be one of {FEATURES}")
        X, Y = np.atleast_2d(np.asarray(X, float)), np.asarray(Y, float)
        self.n_in, self.n_out = X.shape[1], Y.shape[1]
        self.features, self.use, self.prior_mean = features, use, prior_mean
        cuts = np.broadcast_to(1 if cuts is None else np.asarray(cuts, int), (self.n_in,))
        if np.any(cuts < 1):
            raise ValueError("cuts must be positive")
        self.cuts = tuple(int(v) for v in cuts)
        Z = self._features(X)
        if use == "own" and Z.shape[1] != self.n_out:
            raise ValueError("use='own' needs one feature per output")
        rest = Y if prior_mean is None else Y - prior_mean(X)
        self.n_data = len(X)
        par = [np.broadcast_to(np.asarray(v, float), (self.n_out,))
               for v in (lengthscales, signals, noises)]  # fmt: skip
        self.processes = tuple(
            GaussianProcess(Z[:, self._of(j)], rest[:, j], ell, signal=s, noise=sn)
            for j, (ell, s, sn) in enumerate(zip(*par))
        )

    def _features(self, x):
        return x if self.features is None else np.asarray(self.features(x), float)

    def _of(self, j: int):
        return slice(None) if self.use == "all" else slice(j, j + 1)

    def mean(self, x) -> np.ndarray:
        """The posterior mean of the successor without noise (k, m)."""
        x = np.atleast_2d(np.asarray(x, float))
        Z = self._features(x)
        out = np.hstack([g.mean(Z[:, self._of(j)]) for j, g in enumerate(self.processes)])
        return out if self.prior_mean is None else out + self.prior_mean(x)

    def std(self, x) -> np.ndarray:
        """The posterior standard deviation of the successor without noise (k, m)."""
        Z = self._features(np.atleast_2d(np.asarray(x, float)))
        return np.stack([g.std(Z[:, self._of(j)]) for j, g in enumerate(self.processes)], axis=1)

    # ------------------------------------------------------------------ boxes
    def feature_boxes(self, x_lo, x_hi) -> tuple:
        """Boxes that contain the features of every state of the boxes (rows)."""
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi))
        if self.features is None:
            return x_lo, x_hi
        parts = int(np.prod(self.cuts))
        size, out = max(1, 4096 // parts), []
        for at in range(0, len(x_lo), size):
            lo, hi = _cut(x_lo[at : at + size], x_hi[at : at + size], self.cuts)
            a, b = self.features.box_bounds(lo, hi)
            a, b = np.minimum(a, b), np.maximum(a, b)  # on a point the two cross by rounding
            out.append((a.reshape(-1, parts, a.shape[1]).min(axis=1),
                        b.reshape(-1, parts, b.shape[1]).max(axis=1)))  # fmt: skip
        lo, hi = (np.concatenate(v) for v in zip(*out))
        return lo, hi

    def _pieces(self, x_lo, x_hi, pieces: int):
        """Per output its process and the feature boxes cut into ``pieces`` per axis, the pieces
        of one box in a row."""
        z_lo, z_hi = self.feature_boxes(x_lo, x_hi)
        for j, g in enumerate(self.processes):
            lo, hi = z_lo[:, self._of(j)], z_hi[:, self._of(j)]
            yield j, g, *_cut(lo, hi, (pieces,) * lo.shape[1]), pieces ** lo.shape[1]

    def box_moments(self, x_lo, x_hi, *, pieces: int = 1) -> tuple:
        """``(mean_lo, mean_hi, std_lo, std_hi)``, each (k, m): bounds of :meth:`mean` and
        :meth:`std` over boxes of states (rows). ``pieces`` cuts the box of the features along every
        axis; more pieces, closer bounds."""
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi))
        out = np.empty((4, len(x_lo), self.n_out))
        for j, g, lo, hi, n in self._pieces(x_lo, x_hi, pieces):
            a, b, s, t = g.box_moments(lo, hi)
            for i, (v, best) in enumerate(((a, np.min), (b, np.max), (s, np.min), (t, np.max))):
                out[i, :, j] = best(v.reshape(-1, n), axis=1)
        if self.prior_mean is not None:
            lo, hi = self.prior_mean.box_bounds(x_lo, x_hi)
            out[0] += np.minimum(lo, hi)
            out[1] += np.maximum(lo, hi)
        return tuple(out)

    def error_bound(self, x_lo, x_hi, beta, *, pieces: int = 1) -> np.ndarray:
        """Per box and output a number e (k, m) with :math:`|f_j(x) - \\mu_j(x)| \\le e` for all x
        of the box at once, with probability at least :math:`1 - \\beta` for each output, given the
        data, when :math:`f_j` is a draw from the process (``R-0133``, item 4). ``beta``: one number
        or one per box."""
        x_lo = np.atleast_2d(np.asarray(x_lo, float))
        beta = np.broadcast_to(np.asarray(beta, float), (len(x_lo),))
        out = np.empty((len(x_lo), self.n_out))
        for j, g, lo, hi, n in self._pieces(x_lo, x_hi, pieces):
            out[:, j] = g.sample_error(lo, hi, np.repeat(beta / n, n))[:, 0].reshape(-1, n).max(1)
        return out


def fit_deep_kernel(X, Y, *, features=None, use="all", prior_mean=None, noise=None,
                    hyper_data=None, cuts=None) -> DeepKernelModel:  # fmt: skip
    """A :class:`DeepKernelModel` on the transitions ``(X, Y)`` with hyperparameters from
    :func:`fit_hyperparameters`.

    - ``noise``: the known standard deviations of the noise (one per output); None: fitted, as in
      the source;
    - ``hyper_data``: ``(X', Y')``, other transitions for the hyperparameters. The source takes
      ``(X, Y)`` for both. Then the process depends on the data it is conditioned on, and its
      posterior is not one of a fixed prior; the same holds for a network that was trained on
      ``(X, Y)``. Data that were used for neither keep the two apart (``R-0133``, item 5);
    - the other arguments: see :class:`DeepKernelModel`."""
    X, Y = np.atleast_2d(np.asarray(X, float)), np.asarray(Y, float)
    Xh, Yh = (X, Y) if hyper_data is None else (np.asarray(v, float) for v in hyper_data)
    noise = [None] * Y.shape[1] if noise is None else np.broadcast_to(noise, (Y.shape[1],))
    Z = Xh if features is None else np.asarray(features(Xh), float)
    rest = Yh if prior_mean is None else Yh - prior_mean(Xh)
    found = [
        fit_hyperparameters(Z if use == "all" else Z[:, [j]], rest[:, j], noise=noise[j])
        for j in range(Y.shape[1])
    ]
    return DeepKernelModel(
        X, Y, *zip(*found), features=features, use=use, prior_mean=prior_mean, cuts=cuts
    )


# ------------------------------------------------------------------ systems
class _Modes:
    """The models of all inputs 0, 1, ...: every function groups its rows by input."""

    def __init__(self, models, pieces: int):
        self.models, self.pieces = tuple(models), int(pieces)
        self._last = None

    def _by_input(self, a, function, shape):
        out = np.empty(shape)
        for i in np.unique(a):
            rows = a == i
            out[..., rows, :] = function(self.models[i], rows)
        return out

    def mean(self, x, u):
        a = np.asarray(u)[:, 0].astype(int)
        return self._by_input(a, lambda m, r: m.mean(x[r]), x.shape)

    def std(self, x, u):
        a = np.asarray(u)[:, 0].astype(int)
        return self._by_input(a, lambda m, r: m.std(x[r]), x.shape)

    def moments(self, x_lo, x_hi, u_lo, u_hi):
        """As :meth:`DeepKernelModel.box_moments`, stacked. The last answer is kept: a model asks
        for the same rows several times."""
        if np.any(u_lo != u_hi):
            raise ValueError("the bounds need one input value per row: a point as the input cell")
        a = u_lo[:, 0].astype(int)
        if self._last is not None:
            key, out = self._last
            if all(np.array_equal(p, q) for p, q in zip(key, (x_lo, x_hi, a))):
                return out
        out = self._by_input(
            a, lambda m, r: np.stack(m.box_moments(x_lo[r], x_hi[r], pieces=self.pieces)),
            (4, *x_lo.shape),
        )  # fmt: skip
        self._last = ((x_lo.copy(), x_hi.copy(), a.copy()), out)
        return out


def _check(models, states: Box, noise) -> GaussianNoise:
    models = tuple(models)
    if not models or any(m.n_in != states.dim or m.n_out != states.dim for m in models):
        raise ValueError(f"give models from R^{states.dim} to itself, one per input")
    if not isinstance(noise, GaussianNoise) or noise.components is None:
        raise TypeError("the noise must be GaussianNoise with independent coordinates")
    if noise.cut_off is not None or np.any(noise.mean != 0):
        raise ValueError("the noise must have mean zero and no cut-off")
    return noise


def redrawn_error_system(
    models: Sequence[DeepKernelModel], states: Box, noise: GaussianNoise, *, pieces: int = 1
) -> StochasticSystem:
    """:math:`x^+ = \\mu_a(x) + \\sqrt{\\sigma_a^2(x) + V}\\,\\varsigma` with standard normal
    :math:`\\varsigma`: the transition kernel of `reed2023promises`, eq. (7), as a system.

    **It is not the real system.** One step from a known state has the right distribution. In a run
    the kernel draws the error of the model again in every step, while the unknown function is one
    fixed function. Probabilities of this system for goals of more than one step are not bounds for
    the real one, on neither side (``R-0133``, item 3). It is here to reproduce the source and to
    compare; use :func:`fixed_error_system` for a guarantee."""
    noise = _check(models, states, noise)
    V = np.diag(noise.cov)
    maps = _Modes(models, pieces)
    nominal = DiscreteTimeSystem(
        lambda x, u, w=None: maps.mean(x, u), states,
        FiniteSet(np.arange(len(models), dtype=float)[:, None]),
        name="deep-kernel model, error redrawn in every step", input_names=("input",),
    )  # fmt: skip

    def scale_box(*boxes):
        return tuple(np.sqrt(v**2 + V) for v in maps.moments(*boxes)[2:])

    return StochasticSystem.from_nominal(
        nominal, GaussianNoise(0.0, std=np.ones(states.dim)),
        nominal_box=lambda *boxes: tuple(maps.moments(*boxes)[:2]),
        scale=lambda x, u, w=None: np.sqrt(maps.std(x, u) ** 2 + V), scale_box=scale_box,
    )  # fmt: skip


class _ErrorTable:
    """The error bounds on the cells of a grid, and their maximum over any box."""

    def __init__(self, models, cover, delta: float, pieces: int):
        self.cover = cover
        lo, hi = cover.cell_boxes(np.arange(cover.n_cells))
        volume = np.prod(hi - lo, axis=1)
        share = delta * volume / volume.sum() / (len(models) * models[0].n_out)
        self.table = np.stack([m.error_bound(lo, hi, share, pieces=pieces) for m in models])

    def _inside(self, lo, hi):
        slack = 1e-9 * (self.cover.hi - self.cover.lo)
        if np.any(lo < self.cover.lo - slack) or np.any(hi > self.cover.hi + slack):
            raise ValueError("the error of the model is bounded on the states of the cover only")

    def at(self, x, u):
        """The bound of the cell of each state, the smallest one on a common side of cells."""
        self._inside(x, x)
        a = np.asarray(u)[:, 0].astype(int)
        x = np.clip(x, self.cover.lo, self.cover.hi)
        at = np.stack(np.unravel_index(self.cover.index_of(x), self.cover.shape), axis=1)
        sides = [e[at[:, i]] == x[:, i] for i, e in enumerate(self.cover.edges)]
        side = np.stack(sides, axis=1) & (at > 0)
        out = np.full(x.shape, np.inf)
        for shift in np.ndindex(*(side.any(axis=0) + 1)):
            rows = np.all(side | (np.asarray(shift) == 0), axis=1)
            q = np.ravel_multi_index(tuple((at[rows] - shift).T), self.cover.shape)
            out[rows] = np.minimum(out[rows], self.table[a[rows], q])
        return out

    def over(self, x_lo, x_hi, u):
        """The largest bound of the cells that meet each box."""
        self._inside(x_lo, x_hi)
        first, last = self.cover.box_to_cells(x_lo, x_hi)
        # a box that ends on a side of a cell does not need the cell behind it: the bound of a cell
        # holds on its closure, as the error is continuous
        for i, e in enumerate(self.cover.edges):
            on_side = (x_hi[:, i] == e[last[:, i]]) & (last[:, i] > first[:, i])
            last[:, i] -= on_side
        a = u[:, 0].astype(int)
        out = np.zeros(x_lo.shape)
        count = last - first + 1
        for shift in np.ndindex(*count.max(axis=0, initial=1)):
            rows = np.all(np.asarray(shift) < count, axis=1)
            q = np.ravel_multi_index(tuple((first[rows] + shift).T), self.cover.shape)
            out[rows] = np.maximum(out[rows], self.table[a[rows], q])
        return out


def fixed_error_system(
    models: Sequence[DeepKernelModel], states: Box, noise: GaussianNoise, *, cover, delta: float,
    pieces: int = 1,
) -> StochasticSystem:  # fmt: skip
    """:math:`x^+ = \\mu_a(x) + e_a(x) \\odot w + v` with a worst-case :math:`w \\in [-1, 1]^n` and
    the noise :math:`v` alone as the random part.

    When the :math:`f_{a,j}` are independent draws from their processes, then with probability at
    least
    :math:`1 - \\delta`, given the data, :math:`|f_{a,j}(x) - \\mu_{a,j}(x)| \\le e_{a,j}(x)` for
    all states of ``states``, all inputs and all coordinates at once (``R-0133``, item 5). Then the
    real system is this one for one choice of :math:`w`, in every step of every run. A lower bound
    p for a controller of this system gives the real system p, with that confidence
    :math:`1 - \\delta` about the unknown function; over the function and the noise together the
    probability is at least :math:`(1 - \\delta) p`.

    - ``cover``: a :class:`~ddma.core.RectangularPartition` of ``states`` with one error bound per
      cell. Each cell gets the share of :math:`\\delta` of its volume.
      The cells of the finite model may be other ones. Outside the cover nothing is known, so a
      state or a box there is refused (also when a simulated run leaves it);
    - ``pieces``: see :meth:`DeepKernelModel.box_moments`.

    :func:`model_assumption` states what this rests on."""
    noise = _check(models, states, noise)
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie between 0 and 1")
    if np.any(cover.lo > states.lo) or np.any(cover.hi < states.hi):
        raise ValueError("cover must contain the states")
    std = np.sqrt(np.diag(noise.cov))
    if any(abs(g.noise - s) > 1e-6 * s for m in models for g, s in zip(m.processes, std)):
        raise ValueError(
            "the processes must be conditioned with the standard deviation of the noise "
            "(fit_deep_kernel(..., noise=std))"
        )
    maps, error = _Modes(models, pieces), _ErrorTable(tuple(models), cover, delta, pieces)
    n = states.dim
    # An infinite bound means that nothing is known about the next state. The cover and this much
    # around it say the same for every grid of a size that occurs, also for one that is much larger
    # than the cover: they hold the best and the worst place for every cell.
    far = np.maximum(1e100, 1e6 * (cover.hi - cover.lo + std))

    def step(x, u, w):
        e = error.at(x, u)
        return maps.mean(x, u) + np.where(np.isinf(e), far, e) * w

    nominal = DiscreteTimeSystem(
        step, states,
        FiniteSet(np.arange(len(models), dtype=float)[:, None]),
        disturbance=Box(-np.ones(n), np.ones(n)), name="deep-kernel model with a fixed error",
        input_names=("input",),
    )  # fmt: skip

    def box(x_lo, x_hi, u_lo, u_hi):
        lo, hi, _, _ = maps.moments(x_lo, x_hi, u_lo, u_hi)
        e = error.over(x_lo, x_hi, u_lo)
        no = np.isinf(e)
        e = np.where(no, far, e)
        lo = np.where(no, np.minimum(lo, cover.lo), lo)
        hi = np.where(no, np.maximum(hi, cover.hi), hi)
        return lo - e, hi + e

    return StochasticSystem.from_nominal(nominal, noise, nominal_box=box)


def model_assumption(models: Sequence[DeepKernelModel], delta: float) -> Assumption:
    """What :func:`fixed_error_system` assumes about the unknown system, with its confidence."""
    return Assumption(
        "gaussian_process",
        "every coordinate of every f_a is a draw from its Gaussian process, independent of the "
        "other coordinates and inputs; network and hyperparameters "
        "do not depend on the conditioning data; the data have "
        "independent Gaussian errors with the variance used in the process",
        parameters={"inputs": len(models), "data": [m.n_data for m in models]},
        certified=False,
        confidence=1.0 - float(delta),
        source=Citation(_SOURCE, "Sec. II and III"),
        results=(_RESULT,),
    )


def split_axis(models: Sequence[DeepKernelModel]):
    """The rule of `reed2023promises`, Sec. V, for ``split_axis`` of
    :func:`~ddma.methods.sparse_traces.sparse_trace_bounds`: halve the box along the axis that makes
    the volume of the feature boxes :math:`Z_{q,a}` smallest. The affine bounds of the networks
    are computed once per box and used for all its halves, as in the source, which does not say how
    the inputs :math:`a` are combined; here the volumes are added. Without a network
    every axis gives the same volume, and the longest side is halved."""

    def axis(lo, hi):
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        k, n = lo.shape
        total = np.zeros((k, n))
        for m in models:
            if m.features is None:
                return (hi - lo).argmax(axis=1)
            for at in range(0, k, 4096):
                B = m.features.linear_bounds(lo[at : at + 4096], hi[at : at + 4096])
                for i in range(n):
                    for side in (-0.5, 0.5):  # t_i in [-1, 0] or [0, 1]
                        half = np.ones(n)
                        half[i] = 0.5
                        low = B.b_lo + side * B.A_lo[..., i] - np.abs(B.A_lo) @ half
                        high = B.b_hi + side * B.A_hi[..., i] + np.abs(B.A_hi) @ half
                        total[at : at + 4096, i] += np.maximum(high - low, 0).prod(axis=1)
        return total.argmin(axis=1)

    return axis
