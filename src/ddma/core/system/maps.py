"""Static set-valued maps (roadmap M1.5): the targets of the model task.

A :class:`SetValuedMap` is :math:`F : Z \\rightrightarrows \\mathbb{R}^{n_r}`,
:math:`F(z) = \\{f(z, w) : w \\in W\\}`: a map with no state and no time. The maps of the
sources have the additive form :math:`F(z) = f(z) + W` of the Concepts page (TAC 2024, Sec. V-A,
eq. (37); thesis, eq. (3.36)), i.e. :math:`f(z, w)` is the value plus :math:`w`; the general
form with a non-additive :math:`w` is a generalisation of ddma (new). The core interface spec
makes such a map a record of its own, not a system with :math:`n_x = 0` (review M11); its
``time`` is the
:class:`~ddma.core.StaticMap` marker, so :func:`ddma.core.is_static_map` recognises it. The
class design is new (core interface spec, 6 Dec 2026). MATLAB: ``ddma.set_valued_map``.

The two sides of a model-task record (core change 2, 11 Dec 2026) are maps too:
:class:`UnknownMap` is the real map known only through its domain, its disturbance bound and
data (the static counterpart of :class:`~ddma.core.UnknownSystem`), and :class:`ModelMap`
is a set-valued model :math:`S` of it (the static counterpart of
:class:`~ddma.core.DataDrivenSystem`). A model's record relates the two by its containment
guarantee :math:`F(z) \\subseteq S(z)` (:class:`~ddma.core.ModelContainment`; TAC 2024,
Def. 3, 4; thesis Sec. 3.1), with no system relation: a map has no transitions. These two
record classes are a software design (new; no source).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .statespace import (
    _as_uncertainty,
    _dim,
    _labels,
    _n_w_of,
    _rows,
    _sample_set,
    _sample_uncertainty,
)
from .timedomain import StaticMap

__all__ = ["SetValuedMap", "UnknownMap", "ModelMap"]


def _pairs_record(m, domain):
    """The :class:`~ddma.core.Sampling` of :meth:`SetValuedMap.sample_pairs`."""
    from ..bound.sampling import Sampling, SetLaw
    from .statespace import _data_disturbance

    return Sampling(
        "iid",
        laws={"z": SetLaw(domain)},
        disturbance=_data_disturbance(m),
        source=f"{getattr(m, 'name', '') or type(m).__name__}.sample_pairs",
    )


@dataclass(frozen=True, eq=False)
class SetValuedMap:
    """:math:`F(z) = \\{f(z, w) : w \\in W\\}` on a domain :math:`Z` (roadmap M1.5).

    Parameters
    ----------
    function : callable ``f(z, w)`` on rows: ``z`` (k, n_z), ``w`` (k, n_w); returns
        (k, n_r). It is called on 2-D arrays only.
    domain : Euclidean ``SetLike`` :math:`Z` (e.g. :class:`~ddma.core.Box`); its ``dim``
        gives n_z.
    n_r : number of values (columns of ``f``).
    disturbance : :class:`~ddma.core.Uncertainty`, or a set (taken as its support), or None.
    n_w : number of disturbance inputs; read from the disturbance support when omitted.
    name, input_names, disturbance_names, value_names : labels.

    Capabilities: :meth:`evaluate` (point values) and :meth:`sample_pairs` (data). For code
    written against the provisional benchmark record, ``n_x`` is 0 and ``n_u`` is n_z
    (read-only), and ``time`` is :class:`~ddma.core.StaticMap`.
    """

    function: Callable = None
    domain: Any = None
    n_r: int = 1
    disturbance: Any = None
    n_w: int | None = None
    name: str = ""
    input_names: tuple = ()
    disturbance_names: tuple = ()
    value_names: tuple = ()

    def __post_init__(self):
        if not callable(self.function):
            raise TypeError("function must be callable f(z, w)")
        if _dim(self.domain) is None:
            raise ValueError("the domain has no dimension (needs a Euclidean set)")
        object.__setattr__(self, "n_r", int(self.n_r))
        object.__setattr__(self, "disturbance", _as_uncertainty(self.disturbance))
        object.__setattr__(self, "n_w", _n_w_of(self.disturbance, self.n_w))
        sup = None if self.disturbance is None else self.disturbance.support
        if _dim(sup) is not None and _dim(sup) != self.n_w:
            raise ValueError(f"n_w is {self.n_w} but the disturbance support has dim {_dim(sup)}")
        for k in ("input_names", "disturbance_names", "value_names"):
            object.__setattr__(self, k, _labels(getattr(self, k)))

    @property
    def time(self) -> StaticMap:
        """The :class:`~ddma.core.StaticMap` marker: a map has no time."""
        return StaticMap()

    @property
    def n_z(self) -> int:
        """Dimension of the domain :math:`Z`."""
        return _dim(self.domain)

    @property
    def n_x(self) -> int:
        """0: a map has no state (compatibility with the provisional benchmark record)."""
        return 0

    @property
    def n_u(self) -> int:
        """n_z, the regressor dimension (compatibility with the provisional benchmark
        record, where the regressor was the input)."""
        return self.n_z

    def evaluate(self, z, w=None) -> np.ndarray:
        """:math:`f(z, w)` for one point (1-D ``z``) or rows (2-D ``z``); ``w`` defaults to
        zero, and a single row of ``w`` is used for every ``z``. One point gives a 1-D
        array of length n_r. With the default, the value lies in :math:`F(z)` only when
        :math:`0 \\in W` (true for every benchmark entry)."""
        single = np.ndim(z) <= 1
        za = np.asarray(z, dtype=float)
        k = 1 if single else za.shape[0]
        Z = _rows(za, k, self.n_z, "z")
        W = _rows(w, k, self.n_w, "w")
        out = np.asarray(self.function(Z, W), dtype=float)
        if out.ndim == 1 and self.n_r == 1 and out.size == k:
            out = out.reshape(k, 1)
        if out.shape != (k, self.n_r):
            raise ValueError(f"the map returned shape {out.shape}, expected {(k, self.n_r)}")
        return out[0] if single else out

    def sample_pairs(self, rng, n: int, *, domain=None):
        """``n`` pairs :math:`(z_i, f(z_i, w_i))` as a :class:`~ddma.core.TransitionData`
        with no state (``states`` has 0 columns, ``inputs`` holds :math:`z_i`,
        ``successors`` the values; :meth:`~ddma.core.TransitionData.regression` with no
        features gives them back).

        :math:`z_i` is drawn from ``domain`` (default :math:`Z`), then :math:`w_i` from its
        law, or uniformly on its support when no law is given (as for
        :meth:`ddma.core.DiscreteTimeSystem.sample_transitions`). The record's sampling is
        ``"iid"`` with the law of the domain's own ``sample``.
        """
        from ..bound.data import TransitionData

        n = int(n)
        D = self.domain if domain is None else domain
        Z = _sample_set(D, rng, n, "the domain")
        W = _sample_uncertainty(self.disturbance, rng, n, self.n_w)
        sampling = _pairs_record(self, D)
        return TransitionData(np.zeros((n, 0)), Z, self.evaluate(Z, W), sampling=sampling)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""

        def d(v):
            return v.to_dict() if hasattr(v, "to_dict") else None

        return {
            "type": "set_valued_map",
            "name": self.name,
            "domain": d(self.domain),
            "disturbance": d(self.disturbance),
            "n_z": self.n_z,
            "n_w": self.n_w,
            "n_r": self.n_r,
        }


def _map_dict(kind, name, domain, n_r, **extra) -> dict:
    def d(v):
        return v.to_dict() if hasattr(v, "to_dict") else None

    out = {"type": kind, "name": name, "domain": d(domain), "n_z": _dim(domain), "n_r": n_r}
    for k, v in extra.items():
        out[k] = d(v) if hasattr(v, "to_dict") else v
    return out


@dataclass(frozen=True, eq=False)
class UnknownMap:
    """The real map :math:`F(z) = f(z) + W` known only through its domain :math:`Z`, the
    number of values, its disturbance bound and data: the concrete side of a model-task
    record when the method sees data only (the static counterpart of
    :class:`~ddma.core.UnknownSystem`). It offers no evaluation.

    ``domain``: Euclidean set :math:`Z`; ``n_r``: number of values; ``disturbance``: an
    :class:`~ddma.core.Uncertainty` or a set (its support), the bound :math:`W` the method
    assumes; ``name``: a label.
    """

    domain: Any = None
    n_r: int = 1
    disturbance: Any = None
    name: str = ""

    def __post_init__(self):
        if _dim(self.domain) is None:
            raise ValueError("the domain has no dimension (needs a Euclidean set)")
        object.__setattr__(self, "n_r", int(self.n_r))
        object.__setattr__(self, "disturbance", _as_uncertainty(self.disturbance))

    @property
    def time(self) -> StaticMap:
        """The :class:`~ddma.core.StaticMap` marker."""
        return StaticMap()

    @property
    def n_z(self) -> int:
        """Dimension of the domain."""
        return _dim(self.domain)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: nothing (the map is not known)."""
        return ()

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return _map_dict(
            "unknown_map", self.name, self.domain, self.n_r, disturbance=self.disturbance
        )


@dataclass(frozen=True, eq=False)
class ModelMap:
    """A set-valued model :math:`S(z) = [\\underline s(z), \\overline s(z)]` of a map on the
    domain :math:`Z`: the abstract side of a model-task record (the static counterpart of
    :class:`~ddma.core.DataDrivenSystem`).

    ``model`` is the fitted object; it gives ``bounds(z) -> (lo, hi)`` on rows of z (n_r
    columns each), which :meth:`bounds` forwards. ``domain``: Euclidean set :math:`Z` on
    which the model is defined; ``n_r``: number of values; ``name``: a label. The model's
    containment guarantee is not part of this record: it is the guarantee of the
    :class:`~ddma.core.Abstraction` that holds both sides.
    """

    domain: Any = None
    model: Any = None
    n_r: int = 1
    name: str = ""

    def __post_init__(self):
        if _dim(self.domain) is None:
            raise ValueError("the domain has no dimension (needs a Euclidean set)")
        if not callable(getattr(self.model, "bounds", None)):
            raise TypeError("the model must give bounds(z) -> (lo, hi)")
        object.__setattr__(self, "n_r", int(self.n_r))

    @property
    def time(self) -> StaticMap:
        """The :class:`~ddma.core.StaticMap` marker."""
        return StaticMap()

    @property
    def n_z(self) -> int:
        """Dimension of the domain."""
        return _dim(self.domain)

    def bounds(self, z) -> tuple:
        """``(lo, hi)`` (k, n_r) of the model at the rows of ``z`` (the model's own
        ``bounds``, reshaped to rows; on a one-dimensional domain a 1-D ``z`` is k points)."""
        z = np.asarray(z, float)
        z = z.reshape(-1, 1) if (z.ndim == 1 and self.n_z == 1) else np.atleast_2d(z)
        k = z.shape[0]
        lo, hi = self.model.bounds(z)
        return np.asarray(lo, float).reshape(k, self.n_r), np.asarray(hi, float).reshape(
            k, self.n_r
        )

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); the model by its class name."""
        return _map_dict(
            "model_map", self.name, self.domain, self.n_r, model=type(self.model).__name__
        )
