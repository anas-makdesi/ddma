"""Finite dynamic Bayesian networks with an error that uses the dependency graph
(Esmaeil Zadeh Soudjani, Abate and Majumdar 2015 and 2017, [soudjani2015dynamic],
[soudjani2017dynamic]).

For :math:`x_j^+ = f_j(x) + \\sigma_j \\varsigma_j` with independent Gaussian noise the law of the
next state is a product, and coordinate :math:`j` depends only on some of the states. The source
takes one point per cell, stores one table per coordinate (a dynamic Bayesian network), and bounds
the error of the probability of staying in a box :math:`A = \\prod_j D_j` for :math:`N` steps by

.. math:: N \\sum_i O_i \\, \\delta_i, \\qquad O_i = \\sum_j d_{ij} \\, |D_j|, \\qquad
          d_{ij} = \\frac{\\sup |\\partial f_j / \\partial x_i|}{\\sigma_j^2 \\sqrt{2 \\pi e}}

(Thm. 9, whose other term is 0 because the grid fills the box; :math:`\\delta_i` is the width of
the slices of coordinate :math:`i`). The source gives this :math:`d_{ij}` for a linear :math:`f`; it
holds in the same way for bounded slopes. The bound grows with the number of dependencies and not
exponentially with the dimension.

The network is a :class:`~ddma.methods.product_form.ProductTransitions` with equal lower and upper
bounds. For most problems :func:`~ddma.methods.product_form.product_abstraction` gives better
bounds on the same grid and covers inputs, targets and goals without a time limit. The error here
is known before anything is computed, so it can choose the grid: :func:`slices_needed`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, e, pi, sqrt

import numpy as np

from ..core.finite_model.rectangular import RectangularPartition
from ..core.system.noise import GaussianNoise, Normal1D
from .product_form import ProductTransitions, _grid_states, _slice_rows, _with_outside

__all__ = ["NetworkSafety", "network_safety", "out_weights", "slices_needed"]

SOURCE = "soudjani2015dynamic"


def out_weights(slopes, sigma, widths) -> np.ndarray:
    """:math:`O_i` for each state: ``slopes`` (n, n) with entry :math:`(j, i)` at least
    :math:`|\\partial f_j / \\partial x_i|` (for a linear system :math:`|A|`), ``sigma`` the
    standard deviations of the noise, ``widths`` the edges of the safe box."""
    slopes = np.abs(np.atleast_2d(np.asarray(slopes, float)))
    sigma, widths = np.asarray(sigma, float), np.asarray(widths, float)
    n = slopes.shape[0]
    if slopes.shape != (n, n) or sigma.shape != (n,) or widths.shape != (n,):
        raise ValueError("needs slopes (n, n), sigma (n,) and widths (n,)")
    if not (np.all(sigma > 0) and np.all(widths > 0) and np.all(np.isfinite(slopes))):
        raise ValueError("sigma and widths must be positive, slopes finite")
    return (slopes * (widths / sigma**2)[:, None]).sum(axis=0) / sqrt(2 * pi * e)


def slices_needed(slopes, sigma, widths, horizon: int, error: float) -> np.ndarray:
    """The number of equal slices per coordinate for which the bound of Thm. 9 is at most
    ``error``, with the same width everywhere up to rounding (the choice of the source's
    Table 1)."""
    if not error > 0 or horizon < 1:
        raise ValueError("error must be positive and horizon at least 1")
    total = horizon * out_weights(slopes, sigma, widths).sum()
    return np.array([max(1, ceil(w * total / error * (1 - 1e-12))) for w in np.asarray(widths)])


@dataclass(frozen=True, eq=False)
class NetworkSafety:
    """The probability of staying in the box for ``horizon`` steps.

    - ``probability`` (cells,): computed on the network, for the cell of the initial state;
    - ``error``: the true probability of every state of a cell differs from it by at most this;
    - ``source_error``: the bound as printed in Thm. 9, for any point of a cell. ``error`` is half
      of it, because the points are the centres (``R-0144``, item 8);
    - ``model``: the network."""

    probability: np.ndarray
    error: float
    source_error: float
    model: ProductTransitions

    @property
    def lower(self) -> np.ndarray:
        """Lower bound per cell."""
        return np.maximum(self.probability - self.error, 0.0)

    @property
    def upper(self) -> np.ndarray:
        """Upper bound per cell."""
        return np.minimum(self.probability + self.error, 1.0)


def network_safety(system, X: RectangularPartition, slopes, horizon: int) -> NetworkSafety:
    """Probability that :math:`x_0, \\dots, x_N` stay in the box of the grid ``X``, by the method of
    [soudjani2015dynamic] (Algs. 1 and 2, Thm. 9).

    ``system``: a :class:`~ddma.core.StochasticSystem` from ``from_nominal`` without inputs that
    matter (the input 0 is used) and with independent Gaussian noise of constant size;
    ``slopes``: see :func:`out_weights`. They must hold on the whole box."""
    form, n = system._form("network_safety"), system.n_x
    if not isinstance(X, RectangularPartition) or X.ndim != n:
        raise TypeError(f"X must be a RectangularPartition with {n} axes")
    laws = system.law.components if isinstance(system.law, GaussianNoise) else None
    if laws is None or not all(isinstance(v, Normal1D) for v in laws):
        raise TypeError("the noise must be Gaussian with independent coordinates")
    if any(np.isfinite([v.lower, v.upper]).any() for v in laws):
        raise ValueError("Gaussian noise with a cut-off has a density that jumps")
    if system.n_w or callable(form.scale) or form.clip_to is not None:
        raise ValueError("needs a constant noise size, no disturbance and no clip_to")
    scale = np.ones(n) if form.scale is None else np.broadcast_to(form.scale, (n,))
    sigma = scale * np.array([v.std for v in laws])
    error = 0.0
    weights = out_weights(slopes, sigma, X.hi - X.lo)
    for w, edges in zip(weights, X.edges):
        error += horizon * w * np.diff(edges).max()
    K = X.n_cells
    lo, hi = X.cell_boxes(np.arange(K))
    centre = form.nominal(0.5 * (lo + hi), np.zeros((K, system.n_u)), None)
    marginals, rows = [], np.empty((K + 1, n), np.int32)
    for i, law in enumerate(laws):
        m, of = np.unique(centre[:, i], return_inverse=True)
        point = np.repeat(m[:, None], 2, axis=1)
        low, high = _slice_rows(law, X.edges[i], point, np.full_like(point, scale[i]), None)
        p = 0.5 * (low + high)
        p /= p.sum(axis=1, keepdims=True)
        r, k = np.nonzero(p)
        marginals.append(
            _with_outside(X.shape[i] + 1, np.bincount(r, minlength=m.size), k, p[r, k], p[r, k])
        )
        rows[:-1, i], rows[-1, i] = of.reshape(-1), m.size
    model = ProductTransitions(K + 1, 1, marginals, np.arange(K + 1), rows, _grid_states(X.shape))
    safe = np.arange(K + 1) < K
    p = model.safety_probability(safe, horizon, upper=False).lower[:-1]
    return NetworkSafety(p, 0.5 * error, error, model)
