"""Sets that are unions of the cells of a grid."""

import numpy as np

__all__ = []


def face_slack(width, face) -> np.ndarray:
    """How far a set face may be from a cell face to count as the same, since both are rounded:
    1e-9 of the smallest cell ``width`` (n,) or 4 units of rounding of ``face`` (..., n), and never
    more than a quarter of that width. Never the width of the cell itself: the outer cells of a
    grid can be huge."""
    return np.minimum(np.maximum(1e-9 * width, 4 * np.spacing(np.abs(face))), width / 4)


def cells_in_box(lo, hi, box, what: str = "a set") -> np.ndarray:
    """The mask of the cells ``[lo, hi]`` (K, n), which fill a box, that make up the part of ``box``
    on them (empty for a box beside them). ``ValueError`` if ``box`` cuts through a cell, or lies on
    the cells but is too thin to hold one."""
    width = np.min(hi - lo, axis=0)
    low, high = lo.min(axis=0), hi.max(axis=0)
    a, b = np.asarray(box.lo, float), np.asarray(box.hi, float)
    tlo, thi = face_slack(width, lo), face_slack(width, hi)
    inside = np.all((lo - a >= -tlo) & (b - hi >= -thi), axis=1)
    if np.any(np.all((b - lo > tlo) & (hi - a > thi), axis=1) & ~inside):
        raise ValueError(f"{what} cuts through cells: choose a grid whose edges contain its faces")
    beside = ((a < low) & (b - low <= face_slack(width, low))) | (
        (b > high) & (high - a <= face_slack(width, high))
    )
    if not np.any(inside) and not np.any(beside):
        raise ValueError(f"{what} is thinner than a cell and holds none")
    return inside
