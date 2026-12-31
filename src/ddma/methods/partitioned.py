"""Tightest interval-valued simulating map on a fixed rectangular partition.

Given a partition (R_q) of the input box, the map

    sigma(q) = [ S_lo(lower corner of R_q), S_hi(upper corner of R_q) ]

composed with the quantizer z -> q (cell containing z) is a simulating map of the
data, and it is the smallest interval-valued map on this partition with that property
(TAC 2024, Sec. II-C, eq. (11), Thm. 2; thesis Sec. 2.2.1). It is computed with the
paper's efficient algorithm (TAC 2024, Sec. II-C.2, eqs. (13)-(16), Props. 5-6 and Fig. 7;
thesis Sec. 2.2.1, eqs. (2.16)-(2.19), Props. 5-6 and Fig. 2.9): each data point is
written only at the corner of the cell(s) it bounds, then a running min (upper bound) or
max (lower bound) is propagated along every axis, which is the recursion of Prop. 5 over
the adjacent cells. Cost: O(|K| sum_i log K_i + |Q| n m) time, O(|Q| m) memory.
"""

from __future__ import annotations

import numpy as np

from .._deprecation import deprecated_attribute, renamed_keywords
from ..core.finite_model.rectangular import RectangularPartition
from ..numerics._reading_error import error_bounds, shifted_points, sign_shift
from ..numerics._signs import normalize_signs
from ._records import RecordsData
from .msm import _as_bounds, _as_data, _same_error

try:  # optional compiled kernel (C++), identical results, ~10x faster on large data
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None


def compiled_backend_available() -> bool:
    """Whether the compiled C++ kernel (ddma._core) is installed."""
    return _core is not None


__all__ = ["PartitionedSimulatingMap"]


def _round32(a, down):
    """float32 copy of a, rounded toward -inf (down) or +inf (up)."""
    b = a.astype(np.float32)
    with np.errstate(invalid="ignore"):
        bad = (b > a) if down else (b < a)
    if bad.any():
        b[bad] = np.nextafter(b[bad], np.float32(-np.inf if down else np.inf))
    return b


def _sweep(out, reverse, ufunc):
    """Running min/max along every axis (in place where possible)."""
    for ax, rev in enumerate(reverse):
        if rev:
            view = np.flip(out, ax)
            ufunc.accumulate(view, axis=ax, out=view)
        else:
            ufunc.accumulate(out, axis=ax, out=out)
    return out


def _scatter(shape, flat, valid, values, init, ufunc):
    out = np.full(int(np.prod(shape)), init)
    if valid is None:
        ufunc.at(out, flat, values)
    elif valid.any():
        ufunc.at(out, flat[valid], values[valid])
    return out.reshape(shape)


def _sided_data(Z, R, signs, z_error, r_error):
    """``(Z_up, Z_lo, R_up, R_lo)`` of readings ``(Z, R)`` for a monotone function
    (R-0206): places per output (m, K, n), values (K, m)."""
    m = signs.shape[0]
    if z_error is None:
        Z_up = Z_lo = [Z] * m
    else:
        h = 0.5 * (z_error[1] - z_error[0])
        sides = [shifted_points(Z, z_error, sign_shift(s, h)[0]) for s in signs]
        Z_up, Z_lo = [a for a, _ in sides], [b for _, b in sides]
    v_lo, v_hi = (0.0, 0.0) if r_error is None else r_error
    return Z_up, Z_lo, R - v_lo, R - v_hi


class PartitionedSimulatingMap(RecordsData):
    """Interval-valued simulating map sigma on a fixed rectangular partition.

    Attributes
    ----------
    partition : RectangularPartition of the input box.
    lower, upper : arrays of shape (*partition.shape, m), the bounds of sigma(q).
        Entries are -inf/+inf where no data point constrains the cell.
    w_lo, w_hi, signs : as in :class:`ddma.MinimalSimulatingMap`.
    z_error, r_error : the error boxes ``(lo, hi)`` of readings the map was learned from, or
        None (exact data).
    """

    z_error = None
    r_error = None

    # deprecated names (roadmap M1.6)
    d_lo = deprecated_attribute("d_lo", "w_lo")
    d_hi = deprecated_attribute("d_hi", "w_hi")

    #: assumption records that replace the given ones in :attr:`guarantee` (e.g.
    #: :func:`ddma.core.estimated_bounds_assumptions` for estimated bounds); None: given
    assumption_records = None

    @property
    def guarantee(self):
        """What the model is worth: a :class:`ddma.core.Guarantee` with claim
        ``ModelContainment``, its assumptions and its source (roadmap M1.1)."""
        from ..core.guarantee._views import model_guarantee

        return model_guarantee(self)

    @renamed_keywords(d_lo="w_lo", d_hi="w_hi")
    def __init__(self, partition, lower, upper, w_lo, w_hi, signs):
        self.partition = partition
        self.lower = lower
        self.upper = upper
        self.w_lo = w_lo
        self.w_hi = w_hi
        self.signs = signs

    # ------------------------------------------------------------------ construction
    @classmethod
    @renamed_keywords(Y="R", d_lo="w_lo", d_hi="w_hi")
    def from_data(
        cls,
        Z,
        R,
        partition: RectangularPartition,
        w_lo=0.0,
        w_hi=0.0,
        signs=None,
        backend: str = "auto",
        compact: bool = False,
        record: bool = True,
        z_error=None,
        r_error=None,
    ):
        """Compute sigma from data (Z, R) on ``partition``.

        Data points outside the partitioned box are allowed: they still bound the cells
        they dominate (or are dominated by).

        ``backend``: "auto" (compiled kernel if installed, else NumPy), "cpp" or "numpy".
        Both backends give identical results.

        ``compact=True`` stores the bounds as float32 (half the memory), rounded outward
        (lower bounds down, upper bounds up), so the map stays a sound over-approximation.

        ``record``: keep the fingerprints of the rows (:attr:`data_basis`, CR-11); internal
        maps of other models, which record their data themselves, pass False.

        ``z_error``, ``r_error``: for data read by a sensor with an error. The rows are then
        readings :math:`\\hat z = z + v_z`, :math:`\\hat r = r + v_r` of true pairs, with the
        errors in these boxes: a number or array ``e`` for :math:`[-e, e]`, a tuple ``(lo, hi)``
        or a :class:`ddma.core.Box`; 0 for a coordinate that is exact, such as the input. Each
        reading bounds the map from above only from its lowest possible true point down, and
        from below only from its highest one up, so the map contains the **true** f + W
        (theory register R-0206; the readings themselves may lie outside).
        When a known part g was subtracted from the values, ``r_error`` must also cover the
        change of g between a true point and its reading.
        """
        Z, R = _as_data(Z, R)
        if Z.shape[1] != partition.ndim:
            raise ValueError(f"data has dimension {Z.shape[1]}, partition has {partition.ndim}")
        m, n, shape = R.shape[1], Z.shape[1], partition.shape
        w_lo, w_hi = _as_bounds(w_lo, w_hi, m)
        signs = normalize_signs(signs, m, n)
        theta = w_hi - w_lo
        z_error, r_error = error_bounds(z_error, n, "z_error"), error_bounds(r_error, m, "r_error")
        if z_error is not None or r_error is not None:
            Z_up, Z_lo, R_up, R_lo = _sided_data(Z, R, signs, z_error, r_error)
            out = cls._from_sides(
                Z_up, R_up, Z_lo, R_lo, partition, w_lo, w_hi, signs, backend, compact
            )
            out.z_error, out.r_error = z_error, r_error
            if record:
                out._record_rows(Z, R)
            return out
        if backend not in ("auto", "cpp", "numpy"):
            raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
        if backend == "cpp" and _core is None:
            raise RuntimeError("compiled kernel ddma._core is not installed")
        if backend in ("auto", "cpp") and _core is not None:
            lower, upper = _core.fit_sigma(
                Z,
                R,
                partition.edges,
                theta,
                np.ascontiguousarray(signs, dtype=np.int8),
                bool(compact),
            )
            out = cls(partition, lower, upper, w_lo, w_hi, signs)
            if record:
                out._record_rows(Z, R)
            return out

        # For every coordinate j: "ub" = index of the last cell whose upper edge is <= z,
        # "lb" = index of the first cell whose lower edge is >= z. A data point bounds
        # the upper bound of every cell q with q <= ub (componentwise, in the order of the
        # output) and the lower bound of every cell with q >= lb; the scatter writes it at
        # that corner and the sweep propagates it.
        last = np.array(shape) - 1
        strides = np.array([int(np.prod(shape[j + 1 :])) for j in range(n)], dtype=np.intp)
        ub = np.empty(Z.shape, dtype=np.intp)
        lb = np.empty(Z.shape, dtype=np.intp)
        for j in range(n):
            ub[:, j] = partition.search(j, Z[:, j], "right") - 2
            lb[:, j] = partition.search(j, Z[:, j], "left")
        ub_ok = ub >= 0
        lb_ok = lb <= last
        np.minimum(ub, last, out=ub)
        np.maximum(lb, 0, out=lb)

        def corner(s, upper):
            """Flat index and validity of the corner each point writes to."""
            flat = np.zeros(Z.shape[0], dtype=np.intp)
            valid = None
            for j in range(n):
                use_ub = (s[j] > 0) if upper else (s[j] < 0)
                if s[j] == 0:
                    col, ok = last[j], None
                elif use_ub:
                    col, ok = ub[:, j], ub_ok[:, j]
                else:
                    col, ok = lb[:, j], lb_ok[:, j]
                flat += col * strides[j]
                if ok is not None:
                    valid = ok.copy() if valid is None else (valid & ok)
            return flat, valid

        cache = {}
        lower = np.empty(shape + (m,))
        upper = np.empty(shape + (m,))
        for i in range(m):
            s = signs[i]
            key = tuple(s)
            if key not in cache:
                cache[key] = (corner(s, True), corner(s, False))
            (fu, vu), (fl, vl) = cache[key]
            upper[..., i] = _sweep(
                _scatter(shape, fu, vu, R[:, i] + theta[i], np.inf, np.minimum), s >= 0, np.minimum
            )
            lower[..., i] = _sweep(
                _scatter(shape, fl, vl, R[:, i] - theta[i], -np.inf, np.maximum), s <= 0, np.maximum
            )
        out = cls(partition, lower, upper, w_lo, w_hi, signs)
        if record:
            out._record_rows(Z, R)
        return out.compact() if compact else out

    @classmethod
    def _from_sides(
        cls, Z_up, R_up, Z_lo, R_lo, partition, w_lo, w_hi, signs, backend="auto", compact=False
    ):
        """Map whose upper bounds come from the points ``(Z_up, R_up)`` and whose lower bounds
        come from ``(Z_lo, R_lo)``. The places depend on the output: ``Z_up``, ``Z_lo`` are
        (m, K, n), the values ``R_up``, ``R_lo`` (K, m)."""
        m = signs.shape[0]
        dtype = np.float32 if compact else float
        lower = np.empty(partition.shape + (m,), dtype)
        upper = np.empty(partition.shape + (m,), dtype)
        kw = {"backend": backend, "compact": compact, "record": False}
        for i in range(m):
            at = (partition, w_lo[i], w_hi[i], signs[i])
            upper[..., i] = cls.from_data(Z_up[i], R_up[:, i], *at, **kw).upper[..., 0]
            lower[..., i] = cls.from_data(Z_lo[i], R_lo[:, i], *at, **kw).lower[..., 0]
        return cls(partition, lower, upper, w_lo, w_hi, signs)

    # ------------------------------------------------------------------ queries
    @property
    def m(self) -> int:
        """Output dimension."""
        return self.lower.shape[-1]

    @property
    def n(self) -> int:
        """Input dimension."""
        return self.partition.ndim

    def bounds_at(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """sigma(q) for cell indices ``idx`` (N, n)."""
        idx = tuple(np.atleast_2d(np.asarray(idx, dtype=np.intp)).T)
        return self.lower[idx], self.upper[idx]

    def bounds(self, z) -> tuple[np.ndarray, np.ndarray]:
        """sigma(phi(z)) at points ``z`` (M, n) inside the partitioned box."""
        return self.bounds_at(self.partition.locate(z))

    __call__ = bounds

    def f_bounds(self, z) -> tuple[np.ndarray, np.ndarray]:
        """Bounds on the unknown function f: [lower - w_lo, upper - w_hi]."""
        lo, hi = self.bounds(z)
        return lo - self.w_lo, hi - self.w_hi

    @renamed_keywords(y="r")
    def contains(self, z, r, tol: float = 1e-12) -> np.ndarray:
        """Whether each pair (z, r) satisfies r in sigma(phi(z))."""
        lo, hi = self.bounds(z)
        r = np.asarray(r, dtype=float).reshape(lo.shape)
        return np.all((lo - tol <= r) & (r <= hi + tol), axis=1)

    # ------------------------------------------------------------------ data updates
    def _check_compatible(self, other: PartitionedSimulatingMap):
        if not (
            self.partition.same_as(other.partition)
            and np.array_equal(self.w_lo, other.w_lo)
            and np.array_equal(self.w_hi, other.w_hi)
            and np.array_equal(self.signs, other.signs)
        ):
            raise ValueError("maps must share partition, disturbance bounds and sign pattern")
        if not (
            _same_error(self.z_error, other.z_error) and _same_error(self.r_error, other.r_error)
        ):
            raise ValueError("maps must share the reading errors z_error and r_error")

    def compact(self) -> PartitionedSimulatingMap:
        """Store the bounds as float32, rounded outward (sound). Returns self."""
        self.lower = _round32(self.lower, down=True)
        self.upper = _round32(self.upper, down=False)
        return self

    def intersect_(self, other: PartitionedSimulatingMap) -> PartitionedSimulatingMap:
        """In-place intersection (no copy of the bound arrays). Returns self."""
        self._check_compatible(other)
        if self.lower.dtype == np.float32 and other.lower.dtype != np.float32:
            olo, ohi = _round32(other.lower, True), _round32(other.upper, False)  # outward
        else:
            olo, ohi = other.lower, other.upper
        np.maximum(self.lower, olo, out=self.lower)
        np.minimum(self.upper, ohi, out=self.upper)
        self._merge_records(self, other)
        return self

    def intersect(self, other: PartitionedSimulatingMap) -> PartitionedSimulatingMap:
        """Map of the union of both data sets (intersection of the two maps)."""
        self._check_compatible(other)
        out = PartitionedSimulatingMap(
            self.partition,
            np.maximum(self.lower, other.lower),
            np.minimum(self.upper, other.upper),
            self.w_lo,
            self.w_hi,
            self.signs,
        )
        out.z_error, out.r_error = self.z_error, self.r_error
        out._merge_records(self, other)
        out.data_columns = self.data_columns
        return out

    @renamed_keywords(Y="R")
    def update(self, Z, R) -> PartitionedSimulatingMap:
        """Refine the map with new data, without revisiting the old data (records the new
        rows with the old ones, :attr:`data_basis`)."""
        new = PartitionedSimulatingMap.from_data(
            Z,
            R,
            self.partition,
            self.w_lo,
            self.w_hi,
            self.signs,
            record=self._seen is not None,
            z_error=self.z_error,
            r_error=self.r_error,
        )
        new.data_columns = self.data_columns
        return self.intersect(new)

    # ------------------------------------------------------------------ diagnostics
    def widths(self) -> np.ndarray:
        """upper - lower per cell and output (inf where unbounded)."""
        return self.upper - self.lower

    def bounded_fraction(self) -> float:
        """Fraction of cells whose interval is bounded in every output."""
        return float(np.mean(np.all(np.isfinite(self.widths()), axis=-1)))

    def is_empty(self) -> np.ndarray:
        """Cells where lower > upper. Never happens for consistent data."""
        return np.any(self.lower > self.upper, axis=-1)
