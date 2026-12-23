"""Sets that are unions of the cells of a grid."""

import numpy as np

__all__ = []


def face_slack(lo, hi):
    """``(tlo, thi)`` for cells ``[lo, hi]`` (K, n): how far a set face may be from each cell face
    to count as the same, since both are rounded.

    It is 1e-9 of the distance g to the next cell face of that axis or, if more, 4 units of
    rounding of the largest coordinate, but **never more than 1e-6 g**: at most a millionth of the
    smaller of the two cells that meet there, whatever the grid. The largest coordinate is that of
    the face or of any face but the two outermost (the edges of a grid carry the rounding of its
    ends, but an outer cell can be huge). Where the next face is closer than about 1e6
    units of rounding (a tiny cell, or cuts of other rows that differ by rounding), only nearly
    exact faces count."""
    tlo, thi = np.zeros(lo.shape), np.zeros(hi.shape)
    for j in range(lo.shape[1]):
        e = np.unique(np.concatenate([lo[:, j], hi[:, j]]))
        gap = np.diff(e)
        gap = np.minimum(np.append(gap, np.inf), np.insert(gap, 0, np.inf))
        gap[~np.isfinite(gap)] = 0.0  # a single face, or an overflow: exact
        size = np.maximum(np.abs(e), np.max(np.abs(e[1:-1]), initial=0.0))
        t = np.minimum(np.maximum(1e-9 * gap, 4 * np.spacing(size)), 1e-6 * gap)
        tlo[:, j], thi[:, j] = t[np.searchsorted(e, lo[:, j])], t[np.searchsorted(e, hi[:, j])]
    return tlo, thi


def cells_in_box(lo, hi, slack, box, what: str = "a set") -> np.ndarray:
    """The mask of the cells ``[lo, hi]`` (K, n), which fill a box, that make up the part of ``box``
    on them (empty for a box beside them), with ``slack`` from :func:`face_slack`. ``ValueError``
    if ``box`` cuts through a cell, or lies on the cells but is too thin to hold one."""
    a, b = np.asarray(box.lo, float), np.asarray(box.hi, float)
    if a.shape != lo.shape[1:]:
        raise ValueError(f"{what} must have {lo.shape[1]} coordinates")
    tlo, thi = slack
    inside = np.all((lo - a >= -tlo) & (b - hi >= -thi), axis=1)
    if np.any(np.all((b - lo > tlo) & (hi - a > thi), axis=1) & ~inside):
        raise ValueError(f"{what} cuts through cells: choose a grid whose edges contain its faces")
    if not np.any(inside):
        low, high, slow, shigh = outer_faces(lo, hi, slack)
        beside = ((a < low) & (b - low <= slow)) | ((b > high) & (high - a <= shigh))
        if not np.any(beside):
            raise ValueError(f"{what} is thinner than a cell and holds none")
    return inside


def outer_faces(lo, hi, slack):
    """``(low, high, slow, shigh)``: the box that the cells fill and the slack of its faces."""
    axes = np.arange(lo.shape[1])
    i, k = lo.argmin(axis=0), hi.argmax(axis=0)
    return lo[i, axes], hi[k, axes], slack[0][i, axes], slack[1][k, axes]
