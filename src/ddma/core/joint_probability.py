"""How likely all parts of a network keep their promises together (core part 14c, R-0241).

Every part :math:`i` keeps its promise with probability at least :math:`p_i`, whatever its
neighbours do inside their promises. The noise of the parts is sorted into **groups**: the noise of
different groups is independent at each step, given the past; inside a group the parts may share it,
in any way. Then all promises are kept together with probability at least

.. math:: \\prod_{\\text{groups } B} \\max\\Big(0,\\ 1 - \\sum_{i \\in B} (1 - p_i)\\Big).

- Every part a group of its own (independent noise): the product :math:`p_1 p_2 \\cdots p_n`.
  Published for parts with continuous states: Lavaei et al. 2023, Thm. 3.3
  (``lavaei2023compositional``); for two finite parts whose neighbour keeps its promise: Kazemi et
  al. 2024, Thm. 10 (``kazemi2024assume``).
- One group (shared noise, such as the same weather): :math:`1 - \\sum_i (1 - p_i)`. Published for
  two contracts on whole traces: Vin et al. 2025, Thm. 4(1) (``vin2025scenicprover``); for parts
  that rely on each other step by step, and for several groups, the short proof is in R-0241.

Ten rooms with 0.99 each: 0.904 with independent noise, 0.90 with shared noise.
"""

from __future__ import annotations

from math import fsum, prod

import numpy as np

__all__ = ["joint_probability", "share_probability"]


def _partition(n: int, groups) -> list:
    groups = [(i,) for i in range(n)] if groups is None else [tuple(map(int, g)) for g in groups]
    if sorted(i for g in groups for i in g) != list(range(n)) or not all(groups):
        raise ValueError("the groups must hold every part exactly once")
    return groups


def joint_probability(probabilities, groups=None) -> float:
    """The probability with which all parts together keep their promises, at least (module
    docstring). ``probabilities``: one number per part. ``groups``: lists of part numbers whose
    noise may depend on each other; default: every part alone. ``[range(n)]``: all may share."""
    p = [float(v) for v in probabilities]
    if not all(0.0 <= v <= 1.0 for v in p):
        raise ValueError("a probability lies in [0, 1]")
    return prod(max(0.0, 1.0 - fsum(1.0 - p[i] for i in g)) for g in _partition(len(p), groups))


def share_probability(total: float, n: int, *, weights=None, groups=None) -> np.ndarray:
    """What each of ``n`` parts must promise so that all together keep their promises with
    probability ``total``, by :func:`joint_probability`: every part gets the same share of the
    allowed failures, or a share in proportion to its positive ``weights`` [elementary]. Between
    groups the shares are exponents, :math:`p_B = P^{W_B / W}`; inside a group they split
    :math:`1 - p_B`. Ten rooms that must reach 0.9: 0.98952 each with independent noise, 0.99 each
    with shared noise."""
    if not 0.0 <= total <= 1.0:
        raise ValueError("a probability lies in [0, 1]")
    w = np.ones(int(n)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (int(n),) or not np.all(np.isfinite(w)) or not np.all(w > 0):
        raise ValueError("give one positive weight per part")
    out = np.empty(int(n))
    for g in _partition(int(n), groups):
        at = list(g)
        size = w[at].sum()
        out[at] = 1.0 - (1.0 - total ** (size / w.sum())) * w[at] / size
    return out
