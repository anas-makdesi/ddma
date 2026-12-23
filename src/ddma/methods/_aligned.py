"""Sets that are unions of the cells of a grid."""

import numpy as np

__all__ = []


def _gaps(e):
    """The distance from each of the sorted faces ``e`` to the next one, on either side."""
    d = np.diff(e)
    return np.minimum(np.append(d, np.inf), np.insert(d, 0, np.inf))


def face_slack(cells):
    """``(tlo, thi)`` for the cells of a partition, (K, n) each: how far a set face may be from
    each cell face to count as the same, since both are rounded.

    It is 1e-9 of the distance to the next cell face of that axis or, if more, 4 units of rounding
    of the face, but at most 1e-3 of that distance. For a face of the grid that an
    ``AdaptiveBoxPartition`` was split from, the 1e-9 refer to the distance in that grid, since
    the face is as inexact as before the splits. A huge cell on one side never adds slack."""
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    root = getattr(cells, "root", cells)
    rlo, rhi = root.cell_boxes(np.arange(root.n_cells))
    tlo, thi = np.empty(lo.shape), np.empty(hi.shape)
    for j in range(lo.shape[1]):
        e, r = (np.unique(np.concatenate([a[:, j], b[:, j]])) for a, b in ((lo, hi), (rlo, rhi)))
        gap = _gaps(e)
        first = gap.copy()
        first[np.searchsorted(e, r)] = _gaps(r)  # the splits keep the faces of the grid
        t = np.minimum(np.maximum(1e-9 * first, 4 * np.spacing(np.abs(e))), 1e-3 * gap)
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
