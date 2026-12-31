"""Systems with bounded derivatives, and estimation of the bounds from data.

TAC paper, Sections III-C and IV. The unknown part f of

    x+ in f(x, u) + g(x, u) + W

need not be monotone; its partial derivatives are assumed to lie in known intervals

    df_i/dx_j in [A_lo_ij, A_hi_ij],   df_i/du_j in [B_lo_ij, B_hi_ij].

With A- = min(A_lo, 0), A+ = max(A_hi, 0) (same for B), the functions

    f- = f - A- x - B- u   and   f+ = A+ x + B+ u - f

are monotone. Their simulating maps S-, S+ are learned from the transformed data

    y-_k = x'_k - g-(x_k, u_k),   y+_k = g+(x_k, u_k) - x'_k,
    g- = g + A- x + B- u,         g+ = g + A+ x + B+ u,

and give the model (Proposition 8)

    f + g + W  in  (g- + S-)  intersected with  (g+ - S+).

This is approach 1 ("2 matrix") of the thesis, Section 3.4. The model offers the
other four with ``method=`` (thesis Chapter 3; see :mod:`ddma.methods._bd_components`):

    method          thesis      idea
    "two_matrix"    approach 1  the two transforms above, interval final step (default)
    "all_matrix"    approach 2  all 2^n slope choices per output (coordinate flips)
    "lin_mono"      approach 3  as "all_matrix", linear-programming final step
    "growth"        approach 4  growth cones evaluated at the grid vertices
    "lin_growth"    approach 5  as "growth", linear-programming final step

The bounds themselves can be estimated with the scenario approach (Section IV):
:func:`estimate_derivative_bounds`.
"""

from __future__ import annotations

import copy
from typing import Callable, Optional

import numpy as np

from .._deprecation import (
    N_W_PAIRS_REMOVED,
    deprecated_attribute,
    removed_keywords,
    renamed_keywords,
)
from ..core.bound.change import ChangeLimit, ValidDates, as_dates
from ..core.bound.data import TransitionData, as_transition_arrays
from ..core.bound.sampling import ANY_TRUE_TRANSITIONS, ANY_TRUE_TRANSITIONS_READ, TooFewSamples
from ..core.finite_model.rectangular import RectangularPartition
from ..numerics._reading_error import error_bounds, shifted_points, slope_shift
from ._bd_components import GrowthComponent, SignMatrixComponent
from .data_abstraction import affine_bounds
from .partitioned import PartitionedSimulatingMap

METHODS = ("two_matrix", "all_matrix", "lin_mono", "growth", "lin_growth")

__all__ = [
    "METHODS",
    "BoundedDerivativeModel",
    "DerivativeBoxes",
    "estimate_derivative_bounds",
    "scenario_confidence",
]


def _split(lo, hi):
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or np.any(lo > hi):
        raise ValueError("derivative bounds must have equal shapes and satisfy lo <= hi")
    return np.minimum(lo, 0.0), np.maximum(hi, 0.0)


class BoundedDerivativeModel:
    """Data-driven model of f + g + W for f with bounded partial derivatives.

    Use :meth:`from_data` (and :meth:`update` to add data in batches). The model is defined
    on a rectangular partition of the joint (x, u) space and can be passed to
    :class:`ddma.SymbolicAbstraction` in place of a simulating map (``g_bounds`` is then not
    used: g is already part of the model).

    ``features[i]`` (optional) lists the (x, u) coordinates that output i depends on. Each
    output is then learned on that sub-grid only, which can save orders of magnitude of
    memory (e.g. Lorenz: x+ depends on (x, y) only). Derivative bounds outside the listed
    coordinates are taken as zero: listing features asserts that f_i does not depend on
    the other coordinates.

    ``method`` selects one of the five approaches of the thesis (module docstring).
    All of them are sound; "lin_*" are the tightest and the slowest (one small linear
    program per cell). "growth" and "lin_growth" bound every cell as soon as there is data;
    the others leave cells unbounded where no data point lies on the right side. For
    methods other than "two_matrix", :meth:`update` refits exactly (same result as
    fitting all data at once), and for "growth" / "lin_growth" :meth:`update_local`
    offers the cheaper windowed update.

    **Data read by a sensor with an error** (``v_error`` of :meth:`from_data`): the states and
    successors are readings :math:`\\hat x = x + v`, :math:`v \\in V`, and the model still
    contains the true f + g + W (theory register R-0206; Jin, Khajenejad and Yong 2022,
    Thm. 1). Works with all five methods.

    **A system that changes while it runs** (``change``, ``times`` and ``valid_dates`` of
    :meth:`from_data`): every transition has a date, a :class:`~ddma.core.ChangeLimit` says how much
    f can differ between two dates, and the model contains f + g + W at every date of the period
    ``valid_dates``. A measurement counts with a margin, the largest change that is possible between
    its date and any date of the period. The guarantee, and everything built on it, holds for that
    period only (new, R-0248). The derivative bounds must hold at every date of the period, W and
    g also at the date of every measurement. Works with all five methods and with ``v_error``.
    """

    #: limit on the change of f (:class:`~ddma.core.ChangeLimit`), None for a fixed system
    change = None
    #: dates for which the model holds (:class:`~ddma.core.ValidDates`), None for a fixed system
    valid_dates = None

    _slopes = None  # limits of the slopes as given, zero outside the features

    #: error box ``(lo, hi)`` of the state readings the model learns from, None for exact states
    v_error = None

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
    def __init__(
        self,
        partition,
        n_x,
        groups,
        Am,
        Ap,
        Bm,
        Bp,
        g,
        g_bounds,
        w_lo,
        w_hi,
        backend,
        compact,
        method="two_matrix",
        components=None,
    ):
        self.partition = partition
        self.n_x = n_x
        self.groups = groups  # list of (features, outputs, map_minus, map_plus)
        self.Am, self.Ap, self.Bm, self.Bp = Am, Ap, Bm, Bp
        self.g, self.g_bounds = g, g_bounds
        self.w_lo, self.w_hi = w_lo, w_hi
        self.backend, self.compact = backend, compact
        self.method = method
        self.components = components  # list of (features, component), one per output
        self.changed_boxes = []  # cell boxes changed by update_local, for abstraction.refresh
        self._seen = None  # fingerprints of the transitions learnt (set), for data_basis
        self._gm = affine_bounds(Am, Bm)
        self._gp = affine_bounds(Ap, Bp)

    def _record(self, X, U, Xn, times=None) -> None:
        """Add the fingerprints of transitions the model has just learnt (as a set); with a
        limit on the change the date is part of a transition."""
        from ..core.bound.updates import fingerprint_rows

        rows = [X, U, Xn] if self.change is None else [X, U, Xn, times[:, None]]
        fp = fingerprint_rows(np.hstack(rows))
        seen = getattr(self, "_seen", None)
        self._seen = np.unique(fp) if seen is None else np.union1d(seen, fp)

    @property
    def data_basis(self):
        """The transitions the model has learnt (:class:`ddma.core.DataBasis`, CR-11), with
        response ``"tightens"``: more data only intersect the maps (:meth:`update`), so a
        result proven with this model holds for the model after any update. Read by
        :attr:`guarantee` and :func:`ddma.core.after_update`. None for a model that has
        not recorded its data (one pickled before ddma recorded them): its results are
        then recomputed after new data."""
        from ..core.bound.updates import DataBasis

        seen = getattr(self, "_seen", None)
        if seen is None:
            return None
        return DataBasis(seen, "tightens", dated=self.change is not None)

    @property
    def m(self) -> int:
        """Number of outputs (the state dimension)."""
        return self.n_x

    @property
    def sigma_minus(self):
        """Map of f- (only when all outputs share one set of inputs)."""
        if self.components is not None or len(self.groups) != 1:
            raise AttributeError("only for method='two_matrix' with one feature group")
        return self.groups[0][2]

    @property
    def sigma_plus(self):
        """Map of f+ (only when all outputs share one set of inputs)."""
        if self.components is not None or len(self.groups) != 1:
            raise AttributeError("only for method='two_matrix' with one feature group")
        return self.groups[0][3]

    @classmethod
    @renamed_keywords(d_lo="w_lo", d_hi="w_hi")
    def from_data(
        cls,
        X,
        U,
        Xnext,
        partition: RectangularPartition,
        A_lo,
        A_hi,
        B_lo,
        B_hi,
        w_lo=0.0,
        w_hi=0.0,
        g: Optional[Callable] = None,
        g_bounds: Optional[Callable] = None,
        backend: str = "auto",
        features=None,
        compact: bool = False,
        method: str = "two_matrix",
        local: Optional[str] = None,
        v_error=None,
        times=None,
        change=None,
        valid_dates=None,
    ) -> BoundedDerivativeModel:
        """Learn the model from transitions (x_k, u_k, x'_k).

        ``partition`` partitions the joint (x, u) box. ``g`` (vectorized, (X, U) -> R^n)
        and ``g_bounds`` (interval bounds of g over boxes, see :func:`ddma.affine_bounds`)
        describe the known part; leave both None when g = 0. ``features``: see the class
        docstring. ``compact=True`` stores the bounds as float32, rounded outward
        ("two_matrix", "all_matrix", "lin_mono"). ``method``: see the class docstring.
        ``local`` ("growth" / "lin_growth" only): also intersect with the cones of the data
        points in each cell (``"cell"``) or in the cell's slabs (``"slab"``, tighter and
        never looser than min over data of the cone's max over the cell); see
        :class:`ddma.methods._bd_components.GrowthComponent`.
        ``v_error``: the error box V of the sensor when ``X`` and ``Xnext`` are readings
        (class docstring): a number or array ``e`` for :math:`[-e, e]`, a tuple ``(lo, hi)`` or
        a :class:`ddma.core.Box`; the inputs are exact. ``w_lo``, ``w_hi`` stay the bounds of
        the disturbance alone. The derivative bounds must hold between the true points, so also
        where a true state lies outside the partition.
        ``times``, ``change``, ``valid_dates``: for a system that changes (class docstring). The
        date of every transition (K,), the limit on the change (a :class:`~ddma.core.ChangeLimit`,
        or a number or array: largest change of x' per unit of time) and the period
        ``(first, last)`` for which the model shall hold. Without a limit, or with the limit 0, the
        system is a fixed one: dates and period are then not used and the model holds without end.
        """
        change = ChangeLimit.of(change)
        if change is not None and (times is None or valid_dates is None):
            raise ValueError(
                "a limit on the change needs the date of every transition (times) and the period "
                "for which the model shall hold (valid_dates=(first, last))"
            )
        if local is not None and method not in ("growth", "lin_growth"):
            raise ValueError("local is available for method='growth' or 'lin_growth'")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        X = np.atleast_2d(np.asarray(X, float))
        U = np.atleast_2d(np.asarray(U, float))
        n_x, n_u = X.shape[1], U.shape[1]
        if (g is None) != (g_bounds is None):
            raise ValueError("give both g and g_bounds, or neither")
        Am, Ap = _split(A_lo, A_hi)
        Bm, Bp = _split(B_lo, B_hi)
        if features is None:
            features = [list(range(n_x + n_u))] * n_x
        if len(features) != n_x:
            raise ValueError("features needs one list of coordinates per state output")
        for i, f in enumerate(features):  # outside its features, output i is constant
            mask = np.ones(n_x + n_u, bool)
            mask[list(f)] = False
            Am[i, mask[:n_x]] = Ap[i, mask[:n_x]] = 0.0
            Bm[i, mask[n_x:]] = Bp[i, mask[n_x:]] = 0.0
        w_lo = np.broadcast_to(np.asarray(w_lo, float), (n_x,)).copy()
        w_hi = np.broadcast_to(np.asarray(w_hi, float), (n_x,)).copy()
        by_feats = {}
        for i, f in enumerate(features):
            by_feats.setdefault(tuple(int(j) for j in f), []).append(i)
        groups = [(list(f), outs, None, None) for f, outs in by_feats.items()]
        components = None
        if method != "two_matrix":
            g_lo_all = np.hstack(
                [np.atleast_2d(np.asarray(A_lo, float)), np.atleast_2d(np.asarray(B_lo, float))]
            )
            g_hi_all = np.hstack(
                [np.atleast_2d(np.asarray(A_hi, float)), np.atleast_2d(np.asarray(B_hi, float))]
            )
            final = "lp" if method.startswith("lin_") else "box"
            components = []
            for i, f in enumerate(features):
                f = [int(j) for j in f]
                P = partition.project(f)
                gl, gh = g_lo_all[i, f], g_hi_all[i, f]
                if method in ("growth", "lin_growth"):
                    comp = GrowthComponent(
                        P, gl, gh, w_lo[i], w_hi[i], final=final, local=local, backend=backend
                    )
                else:
                    comp = SignMatrixComponent(
                        P, gl, gh, w_lo[i], w_hi[i], final=final, backend=backend, compact=compact
                    )
                components.append((f, comp))
            groups = []
        model = cls(
            partition,
            n_x,
            groups,
            Am,
            Ap,
            Bm,
            Bp,
            g,
            g_bounds,
            w_lo,
            w_hi,
            backend,
            compact,
            method,
            components,
        )
        model.v_error = error_bounds(v_error, n_x, "v_error")
        given = (
            np.hstack([np.atleast_2d(np.asarray(a, float)) for a in pair])
            for pair in ((A_lo, B_lo), (A_hi, B_hi))
        )
        used = np.zeros((n_x, n_x + n_u))
        for i, f in enumerate(features):
            used[i, list(f)] = 1.0
        model._slopes = tuple(np.where(used > 0, J, 0.0) for J in given)
        if change is not None:
            change.outputs(n_x)
            if not isinstance(valid_dates, ValidDates):
                valid_dates = ValidDates(*valid_dates)
            if valid_dates.empty or not np.all(np.isfinite([valid_dates.first, valid_dates.last])):
                raise ValueError("valid_dates must be finite, with first <= last")
            model.change, model.valid_dates = change, valid_dates
        model.update(X, U, Xnext, times=times)
        return model

    def _drift(self, times, K):
        """``(dates, margin)`` of ``K`` transitions: the margin (K, n_x) is how much f can have
        changed between the date and any date of :attr:`valid_dates` (R-0248). Both None for a
        fixed system."""
        if self.change is None:
            return None, None
        if times is None:
            raise ValueError("the model has a limit on the change: give the dates (times)")
        times = as_dates(times, K)
        return times, self.change.over(times, self.valid_dates, self.n_x)

    def _transformed(self, X, U, Xn):
        gx = np.zeros_like(Xn) if self.g is None else self.g(X, U)
        y_minus = Xn - (gx + X @ self.Am.T + U @ self.Bm.T)
        y_plus = (gx + X @ self.Ap.T + U @ self.Bp.T) - Xn
        return np.hstack([X, U]), y_minus, y_plus

    def _dated_data(self, X, U, Xn, margin):
        """Exact transitions of another date as points for one-sided bounds (R-0248), in the
        form of :meth:`_sided_data`: the value is ``margin`` higher for upper bounds and lower
        for lower bounds."""
        Z, R = self._component_data(X, U, Xn)
        up, lo = R + margin, R - margin
        return [(Z, up[:, i], Z, lo[:, i]) for i in range(self.n_x)]

    def _sided_data(self, X, U, Xn):
        """The readings as exact points for one-sided bounds (R-0206): per output i the
        tuple ``(Z_up, r_up, Z_lo, r_lo)`` with places (K, n_x + n_u) and values (K,)."""
        v_lo, v_hi = self.v_error
        r_up, r_lo = Xn - v_lo, Xn - v_hi
        if self.g is not None:  # g at the true state: anywhere in its box
            g_lo, g_hi = self.g_bounds(X - v_hi, X - v_lo, U, U)
            r_up, r_lo = r_up - g_lo, r_lo - g_hi
        zero = np.zeros(U.shape[1])
        box = np.concatenate([v_lo, zero]), np.concatenate([v_hi, zero])
        Z = np.hstack([X, U])
        out = []
        for i in range(self.n_x):
            J_lo = np.concatenate([self.Am[i], self.Bm[i]])
            J_hi = np.concatenate([self.Ap[i], self.Bp[i]])
            shift, delta = slope_shift(J_lo, J_hi, 0.5 * (box[1] - box[0]))
            Z_up, Z_lo = shifted_points(Z, box, shift)
            out.append((Z_up, r_up[:, i] + delta.sum(), Z_lo, r_lo[:, i] - delta.sum()))
        return out

    def _update_sides(self, X, U, Xn, margin):
        """:meth:`update` with states read with the error ``v_error``, or measured at another
        date (``margin`` of :meth:`_drift`), or both."""
        if self.v_error is None:
            sides = self._dated_data(X, U, Xn, margin)
        else:
            sides = self._sided_data(X, U, Xn)
            if margin is not None:
                sides = [
                    (Zu, ru + margin[:, i], Zl, rl - margin[:, i])
                    for i, (Zu, ru, Zl, rl) in enumerate(sides)
                ]
        if self.components is not None:
            for (f, comp), (Z_up, r_up, Z_lo, r_lo) in zip(self.components, sides):
                comp.update_sides(Z_up[:, f], r_up, Z_lo[:, f], r_lo)
            return
        Gm, Gp = np.hstack([self.Am, self.Bm]), np.hstack([self.Ap, self.Bp])
        for k, (feats, outs, sm, sp) in enumerate(self.groups):
            P = self.partition.project(feats)
            signs = np.where((Gm[np.ix_(outs, feats)] == 0) & (Gp[np.ix_(outs, feats)] == 0), 0, 1)
            signs = signs.astype(np.int8)
            Zu = [sides[i][0] for i in outs]
            Zl = [sides[i][2] for i in outs]
            # y- = r - (A- x + B- u) and y+ = (A+ x + B+ u) - r at the shifted points; an
            # upper bound of f is an upper bound of f- and a lower bound of f+
            ym_up = np.column_stack([sides[i][1] - z @ Gm[i] for i, z in zip(outs, Zu)])
            ym_lo = np.column_stack([sides[i][3] - z @ Gm[i] for i, z in zip(outs, Zl)])
            yp_lo = np.column_stack([z @ Gp[i] - sides[i][1] for i, z in zip(outs, Zu)])
            yp_up = np.column_stack([z @ Gp[i] - sides[i][3] for i, z in zip(outs, Zl)])
            Zu, Zl = [z[:, feats] for z in Zu], [z[:, feats] for z in Zl]
            w_lo, w_hi = self.w_lo[outs], self.w_hi[outs]
            how = (signs, self.backend, self.compact)
            sides_map = PartitionedSimulatingMap._from_sides
            new_m = sides_map(Zu, ym_up, Zl, ym_lo, P, w_lo, w_hi, *how)
            new_p = sides_map(Zl, yp_up, Zu, yp_lo, P, -w_hi, -w_lo, *how)
            sm = new_m if sm is None else sm.intersect_(new_m)
            sp = new_p if sp is None else sp.intersect_(new_p)
            self.groups[k] = (feats, outs, sm, sp)

    def _check_error(self, data) -> None:
        """Refuse a data record whose reading error is not covered by ``v_error``."""
        lo, hi = data.reading_error
        v_lo, v_hi = (0.0, 0.0) if self.v_error is None else self.v_error
        if np.any(lo < v_lo) or np.any(hi > v_hi):
            raise ValueError(
                "the data were read with an error outside the model's error box v_error; build "
                "the model with a box that contains every error"
            )

    def _component_data(self, X, U, Xn):
        gx = np.zeros_like(Xn) if self.g is None else self.g(X, U)
        return np.hstack([X, U]), Xn - gx

    def update(self, X, U=None, Xnext=None, times=None) -> BoundedDerivativeModel:
        """Add a batch of transitions (in place; maps are intersected).

        The map of the union of two data sets is the intersection of their maps: TAC 2024,
        Prop. 3 gives this for minimal simulating maps, and Sec. II-C states, after Thm. 2,
        that similar results to Props. 2 and 3 hold for the partitioned map
        :math:`\\sigma \\circ \\phi` of eq. (11). Here the maps are those of the
        transformed data :math:`D^-`, :math:`D^+`
        (TAC 2024, Sec. III-C, Prop. 8) with signs 0 or 1; the transformation acts on each
        data point separately, so the union of two batches transforms to the union of
        their transformed data.

        ``X`` may also be a :class:`ddma.core.TransitionData` (``U``, ``Xnext`` left out). Its
        reading error, if any, must lie in the model's ``v_error``. Plain arrays are taken as
        read with ``v_error``. ``times``: the dates of the transitions, needed (here or in the
        data record) when the model has a limit on the change; the period of the model stays.
        """
        data, exact = X, self.v_error is None
        X, U, Xnext = as_transition_arrays(
            X, U, Xnext, needs=ANY_TRUE_TRANSITIONS if exact else ANY_TRUE_TRANSITIONS_READ
        )
        if isinstance(data, TransitionData):
            self._check_error(data)
            times = data.times if times is None else times
        X = np.atleast_2d(np.asarray(X, float))
        U = np.atleast_2d(np.asarray(U, float))
        Xn = np.atleast_2d(np.asarray(Xnext, float))
        times, margin = self._drift(times, X.shape[0])
        if not exact or (margin is not None and np.any(margin)):
            self._update_sides(X, U, Xn, margin)
            self._record(X, U, Xn, times)
            return self
        if self.components is not None:
            Z, Y = self._component_data(X, U, Xn)
            for i, (f, comp) in enumerate(self.components):
                comp.update(Z[:, f], Y[:, i])
            self._record(X, U, Xn, times)
            return self
        Z, ym, yp = self._transformed(X, U, Xn)
        # f- and f+ are non-decreasing in every coordinate; where both derivative bounds
        # are zero they do not depend on it at all (sign 0: constant along that axis)
        Gm = np.hstack([self.Am, self.Bm])
        Gp = np.hstack([self.Ap, self.Bp])
        for k, (feats, outs, sm, sp) in enumerate(self.groups):
            P = self.partition.project(feats)
            signs = np.where(
                (Gm[np.ix_(outs, feats)] == 0) & (Gp[np.ix_(outs, feats)] == 0), 0, 1
            ).astype(np.int8)
            new_m = PartitionedSimulatingMap.from_data(
                Z[:, feats],
                ym[:, outs],
                P,
                self.w_lo[outs],
                self.w_hi[outs],
                signs=signs,
                backend=self.backend,
                compact=self.compact,
                record=False,
            )
            new_p = PartitionedSimulatingMap.from_data(
                Z[:, feats],
                yp[:, outs],
                P,
                -self.w_hi[outs],
                -self.w_lo[outs],
                signs=signs,
                backend=self.backend,
                compact=self.compact,
                record=False,
            )
            sm = new_m if sm is None else sm.intersect_(new_m)
            del new_m
            sp = new_p if sp is None else sp.intersect_(new_p)
            del new_p
            self.groups[k] = (feats, outs, sm, sp)
        self._record(X, U, Xn, times)
        return self

    def update_local(self, X, U, Xnext, window, times=None) -> BoundedDerivativeModel:
        """Windowed update for "growth" / "lin_growth" (thesis Section 3.2, Prop. 13).

        Each transition tightens the model only on the cells within ``window`` cells of
        its own cell (an int, or one int per coordinate of the output's features). Meant
        for online use, one or a few points at a time. Sound; not as tight as
        :meth:`update`, which spreads each point over the whole grid. ``times``: as there.
        """
        if self.method not in ("growth", "lin_growth"):
            raise ValueError("update_local is available for method='growth' or 'lin_growth'")
        if self.v_error is not None:
            raise NotImplementedError(
                "the windowed update does not take readings with an error; use update"
            )
        X = np.atleast_2d(np.asarray(X, float))
        U = np.atleast_2d(np.asarray(U, float))
        Xn = np.atleast_2d(np.asarray(Xnext, float))
        times, margin = self._drift(times, X.shape[0])
        Z, Y = self._component_data(X, U, Xn)
        for i, (f, comp) in enumerate(self.components):
            extra = None if margin is None else margin[:, i]
            w = window if np.ndim(window) == 0 else np.asarray(window)[f]
            for first, last in comp.update_local(Z[:, f], Y[:, i], w, extra):
                self.changed_boxes.append((f, first, last))
        self._record(X, U, Xn, times)
        return self

    def f_bounds_at(self, joint_idx):
        """Bounds of f(x, u) + W per cell, without g (methods other than "two_matrix")."""
        if self.components is None:
            raise AttributeError("available for methods other than 'two_matrix'")
        joint_idx = np.atleast_2d(np.asarray(joint_idx, np.intp))
        lo = np.empty((joint_idx.shape[0], self.n_x))
        hi = np.empty_like(lo)
        for i, (f, comp) in enumerate(self.components):
            ix = tuple(joint_idx[:, f].T)
            lo[:, i], hi[:, i] = comp.lower[ix], comp.upper[ix]
        return lo, hi

    def successor_bounds(self, joint_idx, x_lo, x_hi, u_lo, u_hi):
        """Box containing f(x, u) + g(x, u) + W for all (x, u) in the given cells."""
        joint_idx = np.atleast_2d(joint_idx)
        if self.components is not None:
            lo, hi = self.f_bounds_at(joint_idx)
            if self.g_bounds is not None:
                g_lo, g_hi = self.g_bounds(x_lo, x_hi, u_lo, u_hi)
                lo, hi = lo + g_lo, hi + g_hi
            return lo, hi
        k = joint_idx.shape[0]
        sm_lo = np.empty((k, self.n_x))
        sm_hi = np.empty((k, self.n_x))
        sp_lo = np.empty((k, self.n_x))
        sp_hi = np.empty((k, self.n_x))
        for feats, outs, sm, sp in self.groups:
            sm_lo[:, outs], sm_hi[:, outs] = sm.bounds_at(joint_idx[:, feats])
            sp_lo[:, outs], sp_hi[:, outs] = sp.bounds_at(joint_idx[:, feats])
        gm_lo, gm_hi = self._gm(x_lo, x_hi, u_lo, u_hi)
        gp_lo, gp_hi = self._gp(x_lo, x_hi, u_lo, u_hi)
        if self.g_bounds is not None:
            g_lo, g_hi = self.g_bounds(x_lo, x_hi, u_lo, u_hi)
            gm_lo, gm_hi, gp_lo, gp_hi = gm_lo + g_lo, gm_hi + g_hi, gp_lo + g_lo, gp_hi + g_hi
        with np.errstate(invalid="ignore"):
            lo = np.maximum(gm_lo + sm_lo, gp_lo - sp_hi)
            hi = np.minimum(gm_hi + sm_hi, gp_hi - sp_lo)
        return lo, hi

    @property
    def slope_limits(self) -> tuple:
        """``(J_lo, J_hi)``, the limits of the partial derivatives of f in (x, u) that the model
        was learned with, (n_x, n_x + n_u) each, without g."""
        if self._slopes is None:  # a model from before they were kept: widened to contain 0
            return np.hstack([self.Am, self.Bm]), np.hstack([self.Ap, self.Bp])
        return self._slopes

    def point_bounds(self, x, u, *, known: bool = True, output: int | None = None) -> tuple:
        """Rows ``(lo, hi)`` that contain f(x, u) + g(x, u) + W at the rows of ``x`` and ``u``,
        tighter than :meth:`bounds` for "growth" and "lin_growth", which know more about a point
        than about its cell. ``known=False``: without g. ``output``: this output only, (k,)."""
        x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
        Z = np.hstack([x, u])
        if not np.all(self.partition.contains(Z)):
            raise ValueError("some points lie outside the partitioned box")
        some = range(self.n_x) if output is None else [output]
        if self.method in ("growth", "lin_growth"):
            ends = [self.components[i][1].point_bounds(Z[:, self.components[i][0]]) for i in some]
            lo, hi = (np.stack(e, axis=1) for e in zip(*ends))
        else:
            bare = copy.copy(self)
            bare.g = bare.g_bounds = None
            lo, hi = bare.successor_bounds(self.partition.locate(Z), x, x, u, u)
            lo, hi = lo[:, list(some)], hi[:, list(some)]
        if known and self.g_bounds is not None:
            g_lo, g_hi = self.g_bounds(x, x, u, u)
            lo, hi = lo + g_lo[:, list(some)], hi + g_hi[:, list(some)]
        return (lo, hi) if output is None else (lo[:, 0], hi[:, 0])

    def bounds(self, x, u):
        """Box containing f(x, u) + g(x, u) + W at given points (via their cells)."""
        x, u = np.atleast_2d(x), np.atleast_2d(u)
        idx = self.partition.locate(np.hstack([x, u]))
        lo, hi = self.partition.cell_bounds(idx)
        n = self.n_x
        return self.successor_bounds(idx, lo[:, :n], hi[:, :n], lo[:, n:], hi[:, n:])

    def on_boxes(self, max_cells: int = 100_000) -> DerivativeBoxes:
        """The same model for boxes of any place and size, as plans need it
        (:func:`ddma.core.check_plan`): give it to a :class:`~ddma.core.DataDrivenSystem` as its
        ``model``."""
        return DerivativeBoxes(self, max_cells)


class DerivativeBoxes:
    """A :class:`BoundedDerivativeModel` that answers for any pair of boxes and not only for cells
    (:class:`~ddma.core.BoxDynamics`): the box is cut along the cells, and the result is a box
    around the answers of the parts [elementary]. Outside of the partition nothing is known, and the
    answer is unbounded; where the data
    contradict the bounds it is empty (``lo > hi``). ``max_cells``: a box pair that meets more
    cells is refused.

    The part inside a cell is used by the method ``"two_matrix"`` only; the other methods give one
    answer per cell, so there small boxes need small cells."""

    def __init__(self, model: BoundedDerivativeModel, max_cells: int = 100_000):
        self.model, self.max_cells = model, int(max_cells)

    @property
    def guarantee(self):
        """The guarantee of the model, with its dates."""
        return self.model.guarantee

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)`` that contain f + g + W over the box pairs."""
        x_lo, x_hi, u_lo, u_hi = (
            np.atleast_2d(np.asarray(a, float)) for a in (x_lo, x_hi, u_lo, u_hi)
        )
        z_lo, z_hi = np.hstack([x_lo, u_lo]), np.hstack([x_hi, u_hi])
        if np.any(z_lo > z_hi):
            raise ValueError("a box must have lo <= hi")
        P, n = self.model.partition, self.model.n_x
        lo, hi = np.full((len(z_lo), n), -np.inf), np.full((len(z_lo), n), np.inf)
        for r in np.flatnonzero(np.all((z_lo >= P.lo) & (z_hi <= P.hi), axis=1)):
            first, last = (np.ravel(a) for a in P.box_to_cells(z_lo[r : r + 1], z_hi[r : r + 1]))
            if np.prod(last - first + 1.0) > self.max_cells:
                raise ValueError(f"the box meets more than {self.max_cells} cells")
            axes = [np.arange(a, b + 1) for a, b in zip(first, last)]
            idx = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
            c_lo, c_hi = P.cell_bounds(idx)
            c_lo, c_hi = np.maximum(c_lo, z_lo[r]), np.minimum(c_hi, z_hi[r])
            a, b = self.model.successor_bounds(
                idx, c_lo[:, :n], c_hi[:, :n], c_lo[:, n:], c_hi[:, n:]
            )
            if np.any(a > b):  # the data contradict the bounds: empty, also if other cells are fine
                lo[r], hi[r] = np.inf, -np.inf
            else:
                lo[r], hi[r] = np.min(a, axis=0), np.max(b, axis=0)
        return lo, hi


_W_CHUNK = 1_000_000  # step-2 pairs evaluated at once


@renamed_keywords(Y="R")
def estimate_derivative_bounds(
    Z,
    R,
    n_lp_pairs: int = 50_000,
    n_w_pairs: int = 1_000_000,
    rng: Optional[np.random.Generator] = None,
    w_weight: float = 1.0,
    n_lp_points: Optional[int] = None,
    full_output: bool = False,
):
    """Estimate derivative and disturbance bounds from data (TAC paper, Section IV).

    Data (z_k, r_k) (data targets ``R``) with r_k in f(z_k) + [-w, w], drawn independently
    from one distribution. The data are split at random into two disjoint parts, as the
    paper's D' and D'' (Sec. IV):

    1. Step 1, the linear program (32), runs on ``n_lp_pairs`` random pairs of the
       ``n_lp_points`` points of D' (default ``min(K // 2, 2 * n_lp_pairs)``) and gives the
       derivative bounds (row i of ``J_lo``, ``J_hi``).
    2. Step 2, equation (33), sets w_i from the K'' = K - n_lp_points points of D'': first
       a fixed disjoint matching (x_1, x_2), (x_3, x_4), ... of N = floor(K''/2) pairs,
       then random pairs of D'' up to ``n_w_pairs`` pairs in all (none if
       ``n_w_pairs <= N``).

    The guarantee of Proposition 9 (:func:`scenario_confidence`) holds with
    ``N = floor(K''/2)``, the number of independent pairs, and not with ``n_w_pairs``: the
    extra pairs share points, so they are not independent scenarios (Campi and Garatti
    2008, Thm. 1, needs independent constraints). Adding them keeps the guarantee with
    the same N [elementary]: they can only raise w, and a larger w can only lower the
    violation level (theory register R-0008). The confidence needs step 1 to use other
    points than step 2, which is why the data are split. Step 2 uses every point of D'',
    so its time grows with K; its memory does not (pairs are evaluated in chunks).

    ``w_weight`` multiplies the disturbance term of the LP cost (1 = equation (32) of the
    paper). Larger values trade slightly wider derivative bounds for a smaller disturbance
    bound; the original MATLAB experiments used 50. Any value keeps the guarantee of
    Proposition 9, because step 1 only fixes J_lo, J_hi, and the guarantee holds for any
    J_lo, J_hi chosen without the points of step 2.

    Returns (J_lo, J_hi, w) with shapes (m, n), (m, n), (m,). The disturbance interval is
    [-w, w]. With ``full_output=True`` a fourth element, a dict, gives ``n_scenarios`` (N,
    the number to pass to :func:`scenario_confidence` and
    :func:`ddma.core.estimated_bounds_assumptions`), ``lp_pairs`` and ``w_pairs`` (index
    arrays (a, b) into the rows of ``Z``; the first N rows of ``w_pairs`` are the
    matching).
    """
    from scipy.optimize import linprog

    rng = np.random.default_rng() if rng is None else rng
    Z = np.atleast_2d(np.asarray(Z, float))
    R = np.asarray(R, float)
    R = R[:, None] if R.ndim == 1 else R
    K, n = Z.shape
    m = R.shape[1]
    n_lp_pairs = int(n_lp_pairs)
    if R.shape[0] != K:
        raise ValueError(f"Z has {K} rows but R has {R.shape[0]}")
    n_lp = min(K // 2, 2 * n_lp_pairs) if n_lp_points is None else int(n_lp_points)
    if n_lp < 2 or K - n_lp < 2:
        raise TooFewSamples(
            f"need at least 2 points for each step; got K = {K}, n_lp_points = {n_lp}"
        )
    perm = rng.permutation(K)
    D1, D2 = perm[:n_lp], perm[n_lp:]
    N = len(D2) // 2
    a1 = D1[rng.integers(0, n_lp, n_lp_pairs)]
    b1 = D1[rng.integers(0, n_lp, n_lp_pairs)]
    n_extra = max(int(n_w_pairs) - N, 0)
    a2 = np.concatenate([D2[0 : 2 * N : 2], D2[rng.integers(0, len(D2), n_extra)]])
    b2 = np.concatenate([D2[1 : 2 * N : 2], D2[rng.integers(0, len(D2), n_extra)]])

    def diffs(a, b):
        dz = Z[a] - Z[b]
        return np.maximum(dz, 0), np.minimum(dz, 0), R[a] - R[b]

    P1, N1, dY1 = diffs(a1, b1)
    J_lo = np.zeros((m, n))
    J_hi = np.zeros((m, n))
    w = np.zeros(m)
    # variables: [J_lo (n), J_hi (n), w]
    c = np.concatenate([N1.sum(0), P1.sum(0), [2.0 * n_lp_pairs * w_weight]])
    A_ub = np.vstack(
        [
            -np.hstack([N1, P1, 2 * np.ones((n_lp_pairs, 1))]),
            np.hstack([np.eye(n), -np.eye(n), np.zeros((n, 1))]),
        ]
    )
    bounds = [(None, None)] * (2 * n) + [(0, None)]
    for i in range(m):
        b_ub = np.concatenate([-dY1[:, i], np.zeros(n)])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"LP for output {i} failed: {res.message}")
        J_hi[i] = res.x[n : 2 * n]
        J_lo[i] = np.minimum(res.x[:n], J_hi[i])  # J_lo <= J_hi up to solver tolerance
    # step 2 in chunks, so that memory does not grow with K
    for k0 in range(0, len(a2), _W_CHUNK):
        P2, N2, dY2 = diffs(a2[k0 : k0 + _W_CHUNK], b2[k0 : k0 + _W_CHUNK])
        slack = dY2 - P2 @ J_hi.T - N2 @ J_lo.T
        w = np.maximum(w, 0.5 * slack.max(axis=0))
    if full_output:
        info = {"n_scenarios": N, "lp_pairs": (a1, b1), "w_pairs": (a2, b2)}
        return J_lo, J_hi, w, info
    return J_lo, J_hi, w


@removed_keywords(n_w_pairs=N_W_PAIRS_REMOVED)
def scenario_confidence(n_scenarios: int, beta: float) -> float:
    """Proposition 9 (TAC paper): with probability >= 1 - beta, a fresh pair of independent
    samples satisfies the estimated bounds with probability >= beta ** (1 / n_scenarios).

    ``n_scenarios`` is N, the number of independent pairs in step 2: floor(K''/2) for
    :func:`estimate_derivative_bounds` (its ``full_output`` gives it), not the number of
    pairs drawn. The formula is the scenario bound of Campi and Garatti (2008, Thm. 1)
    with one decision variable: P^N{V(w*) > eps} <= (1 - eps)^N.
    """
    if int(n_scenarios) < 1:
        raise ValueError("n_scenarios must be at least 1")
    return float(beta ** (1.0 / int(n_scenarios)))
