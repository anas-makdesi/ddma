"""How a data set was drawn (core change 9, the data and sampling contract).

Every data-driven statement in ddma rests on two things: the transitions themselves
(:class:`~ddma.core.TransitionData`) and how they were drawn. This module records the
second part, :class:`Sampling`, and what a method needs of it, :class:`DataNeeds`:

- a worst-case model built from given bounds holds for *any* data set of true
  transitions, however the points were chosen: TAC 2024, Def. 3, Thm. 1 and Prop. 8 assume
  only that every data point comes from the map, and Makdesi, Girard and Fribourg, ADHS
  2024, Sec. 2, say of their method that it "does not require the use of independent
  samples" (recorded runs with :math:`x_k^+ = x_{k+1}`); ddma reads this for every
  worst-case model from given bounds;
- an estimate with a confidence level :math:`1 - \\beta` needs independent, identically
  distributed samples: TAC 2024, Prop. 9 assumes the quadruples
  :math:`(z_k, y_k, z'_k, y'_k)` are i.i.d. (from i.i.d. points, pairs formed from
  disjoint rows), from Campi and Garatti 2008, Thm. 1, and its violation level is about a
  fresh sample from the same law;
- the scenario growth bounds of Kazemi et al. 2024 (Alg. 1) draw, for each pair of a state
  cell and an input point, N i.i.d. points uniformly on the cell times :math:`W` (the input
  fixed); the confidence is split over the pairs, so no independence across pairs is
  assumed;
- conformal statements need only exchangeable data (Shafer and Vovk 2008, Sec. 3 and
  App. A), which i.i.d. data are.

The kinds of sampling form an open registry (:func:`register_sampling_scheme`), like the
relation kinds, so that later statements (Bayesian, conformal, mixing trajectories) add a
scheme instead of changing the record. The record design is new (no source).

Room left on purpose (requirements accepted by Anas on 2026-12-11, memory
``core-requirements-gaps``):

- trajectory data and incremental updates (item 12): scheme ``"trajectory"`` with run and
  step indices on the data, update batches (:meth:`TransitionData.extend`);
- unknown constants vs disturbances (item 8): :class:`UnknownConstants` is a parameter
  :math:`\\lambda \\in \\Lambda` fixed over the whole data set, unlike the disturbance
  :math:`w`, which is drawn again at every transition;
- measurement noise :math:`v` on the data: ``measured`` names the fields read through the
  noise (outputs, or the states and successors themselves), ``measurement_noise`` its
  support and law;
- coordinate changes: :meth:`Sampling.transformed` records the image law
  :math:`\\mu \\circ (\\Phi \\times \\Psi)^{-1}` and only needs the forward maps
  [elementary];
- sampled continuous-time systems: ``period`` is the sampling period :math:`\\tau`;
- distances: nothing here measures a distance, so a later metric object plugs in freely.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable

import numpy as np

__all__ = [
    "SamplingScheme",
    "register_sampling_scheme",
    "sampling_schemes",
    "SampleLimitExceeded",
    "TooFewSamples",
    "SampleMeter",
    "SetLaw",
    "ProductLaw",
    "ImageLaw",
    "PerCellLaw",
    "UnknownConstants",
    "Sampling",
    "DataNeeds",
    "ANY_TRUE_TRANSITIONS",
    "ANY_TRUE_TRANSITIONS_READ",
    "INDEPENDENT_DRAWS",
    "require",
]


# --------------------------------------------------------------------------- schemes
@dataclass(frozen=True)
class SamplingScheme:
    """One way of drawing data.

    - ``name``: key of the registry (e.g. ``"iid"``).
    - ``independent``: True when the data points are independent draws of one law
      :math:`\\mu` (what a scenario or PAC statement needs).
    - ``exchangeable``: True when the joint law is invariant under permutations of the
      points (what a conformal statement needs; true for i.i.d. data).
    - ``random``: False when the points were chosen, not drawn.
    - ``description``, ``source``: what it means and where it is used.
    """

    name: str
    independent: bool
    exchangeable: bool
    random: bool
    description: str
    source: str = ""


_SCHEMES: dict[str, SamplingScheme] = {}


def register_sampling_scheme(
    name: str,
    *,
    independent: bool,
    exchangeable: bool | None = None,
    random: bool = True,
    description: str,
    source: str = "",
) -> SamplingScheme:
    """Add a kind of sampling to the open registry (``exchangeable`` defaults to
    ``independent``: i.i.d. points are exchangeable). Re-registering a name replaces it."""
    if not name or not isinstance(name, str):
        raise ValueError("a sampling scheme needs a non-empty name")
    scheme = SamplingScheme(
        name,
        bool(independent),
        bool(independent if exchangeable is None else exchangeable),
        bool(random),
        description,
        source,
    )
    if scheme.independent and not scheme.exchangeable:
        raise ValueError("independent identically distributed points are exchangeable")
    _SCHEMES[name] = scheme
    return scheme


def sampling_schemes() -> Mapping[str, SamplingScheme]:
    """The registered kinds of sampling (read-only view)."""
    return MappingProxyType(_SCHEMES)


register_sampling_scheme(
    "unknown",
    independent=False,
    exchangeable=False,
    random=False,
    description="nothing is known about how the points were chosen; only worst-case "
    "statements that hold for any true transitions apply",
)
register_sampling_scheme(
    "iid",
    independent=True,
    description="independent points, all drawn from one law mu (of z = (x, u), with w "
    "drawn independently at each point)",
    source="makdesi2024datadriven, Prop. 9; campi2008exact, Thm. 1",
)
register_sampling_scheme(
    "per_cell",
    independent=False,
    exchangeable=False,
    description="points drawn separately for each cell (and input point), i.i.d. within a "
    "cell, each cell with its own law; the data set as a whole is not one i.i.d. draw",
    source="kazemi2024datadriven, Alg. 1",
)
register_sampling_scheme(
    "stratified",
    independent=False,
    exchangeable=False,
    description="one point drawn uniformly in each of k^n equal sub-cells of every cell "
    "(stratified), separately for each cell; not i.i.d. within a cell (the sub-cell "
    "centres, ddma's default, are the designed case)",
    source="ajeleye2023datadriven, Sec. III-C, Alg. 1 (one representative point per "
    "sub-cell; drawing it uniformly is ddma's choice)",
)
register_sampling_scheme(
    "trajectory",
    independent=False,
    exchangeable=False,
    description="consecutive transitions of runs of the system: the successor of a step "
    "is the state of the next step of the same run (x_k^+ = x_{k+1}); not independent",
    source="makdesi2024online, Sec. 2",
)
register_sampling_scheme(
    "exchangeable",
    independent=False,
    exchangeable=True,
    description="the joint law of the points does not change when they are permuted "
    "(weaker than i.i.d.; enough for conformal statements). No method of ddma uses it yet",
    source="shafer2008tutorial, Sec. 3 and App. A",
)
register_sampling_scheme(
    "designed",
    independent=False,
    exchangeable=False,
    random=False,
    description="points chosen by the experimenter (a grid, a simulator queried at points "
    "of the method's choice); only the disturbance may be random",
)


# --------------------------------------------------------------------------- laws
def _describe(obj) -> Any:
    """Plain description of a set, law or uncertainty (its ``to_dict`` or class name)."""
    if obj is None:
        return None
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:  # a description must never fail
            pass
    return {"type": type(obj).__name__}


@dataclass(frozen=True, eq=False)
class SetLaw:
    """The law of the points a set draws with its own ``sample`` method (uniform for a
    :class:`~ddma.core.Box` and among the points of a finite set). ``set`` must be
    ``Sampleable``."""

    set: Any

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points of the set, shape (n, dim)."""
        return np.asarray(self.set.sample(rng, int(n)), dtype=float).reshape(int(n), -1)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "set_law", "set": _describe(self.set)}


@dataclass(frozen=True, eq=False)
class ProductLaw:
    """Independent parts drawn one after the other and concatenated (e.g. :math:`x` and
    :math:`u` drawn independently): the product law of its ``parts``."""

    parts: tuple

    def __post_init__(self):
        object.__setattr__(self, "parts", tuple(self.parts))
        if not self.parts:
            raise ValueError("a product law needs at least one part")

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points, each the concatenation of one draw of every part (in order)."""
        n = int(n)
        return np.hstack(
            [np.asarray(p.sample(rng, n), dtype=float).reshape(n, -1) for p in self.parts]
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "product_law", "parts": [_describe(p) for p in self.parts]}


@dataclass(frozen=True, eq=False)
class ImageLaw:
    """The image law :math:`\\mu \\circ \\Phi^{-1}` of ``base`` under the map ``forward``
    (a vectorized function on rows; for data, :math:`\\Phi \\times \\Psi` on
    :math:`z = (x, u)`): draw from ``base``, then apply ``forward``. Only the forward map
    is needed. A uniform law stays uniform under an affine bijection
    (constant Jacobian determinant); under a nonlinear map it is in general not uniform."""

    base: Any
    forward: Callable
    name: str = ""

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` points of the image law."""
        n = int(n)
        return np.asarray(self.forward(self.base.sample(rng, n)), dtype=float).reshape(n, -1)

    def to_dict(self) -> dict:
        """Plain-data form (the map by its name only)."""
        return {"type": "image_law", "base": _describe(self.base), "map": self.name}


@dataclass(frozen=True, eq=False)
class PerCellLaw:
    """Where the points of each cell of a partition were placed, for data drawn cell by
    cell (schemes ``"per_cell"``, ``"stratified"`` and ``"designed"`` on a grid): one law
    per cell, not one law of the whole data set (so no ``sample(rng, n)``; use
    :meth:`law` for the law of one cell, and :meth:`sample` with a cell index).

    - ``partition``: the cells (any partition with ``cell_boxes``).
    - ``placement``: ``"uniform"`` (i.i.d. uniform on the cell), ``"stratified"`` (one
      uniform point in each of k^n equal sub-cells) or ``"centres"`` (the centres
      of those sub-cells, no randomness).
    - ``k``: sub-cells per axis (stratified and centres), else None.
    - ``per_input``: True when the points were drawn again for every abstract input, False
      when one set of points per cell served all inputs.
    - ``n_per_cell``: points per cell (per input when ``per_input``).
    """

    partition: Any
    placement: str
    n_per_cell: int
    k: int | None = None
    per_input: bool = True

    def __post_init__(self):
        if self.placement not in ("uniform", "stratified", "centres"):
            raise ValueError("placement must be 'uniform', 'stratified' or 'centres'")
        if self.placement != "uniform":
            if self.k is None or int(self.k) < 1:
                raise ValueError("stratified points and sub-cell centres need k >= 1")
            n = getattr(self.partition, "ndim", None)
            if n is not None and int(self.n_per_cell) != int(self.k) ** int(n):
                raise ValueError(
                    f"n_per_cell must be k^n = {int(self.k) ** int(n)} for this placement"
                )

    def law(self, q: int):
        """The law of the points of cell ``q``: a :class:`SetLaw` (uniform on the cell box)
        for ``"uniform"``; ``None`` otherwise (the points are not one i.i.d. law)."""
        if self.placement != "uniform":
            return None
        from ..geometry.sets import Box

        lo, hi = self.partition.cell_boxes([int(q)])
        return SetLaw(Box(lo[0], hi[0]))

    def sample(self, rng, q: int) -> np.ndarray:
        """``n_per_cell`` points of cell ``q`` placed as recorded (a fresh draw), shape
        (n_per_cell, n)."""
        lo, hi = self.partition.cell_boxes([int(q)])
        lo, hi = lo[0], hi[0]
        if self.placement == "uniform":
            return rng.uniform(lo, hi, (int(self.n_per_cell), lo.size))
        k = int(self.k)
        w = (hi - lo) / k
        idx = np.stack(np.meshgrid(*[np.arange(k)] * lo.size, indexing="ij"), -1)
        idx = idx.reshape(-1, lo.size)
        off = 0.5 if self.placement == "centres" else rng.uniform(size=idx.shape)
        return lo + (idx + off) * w

    def to_dict(self) -> dict:
        """Plain-data form (the partition by its shape)."""
        shape = getattr(self.partition, "shape", None)
        return {
            "type": "per_cell_law",
            "placement": self.placement,
            "n_per_cell": int(self.n_per_cell),
            "k": None if self.k is None else int(self.k),
            "per_input": bool(self.per_input),
            "cells": None if shape is None else [int(v) for v in shape],
        }


# --------------------------------------------------------------------------- constants
@dataclass(frozen=True, eq=False)
class UnknownConstants:
    """Unknown constants :math:`\\lambda \\in \\Lambda` that took one value for the whole
    data set (a mass, a friction coefficient), unlike a disturbance :math:`w`, which takes a
    new value at every transition. Treating :math:`\\lambda` as a disturbance with support
    :math:`\\Lambda` is sound for worst-case models from given bounds (but may be
    conservative); a bound estimated from data covers only the value :math:`\\lambda` took
    in the data [elementary, ddma]. A Bayesian or set-membership method can learn it.

    ``support`` is the set :math:`\\Lambda`, ``prior`` an optional law on it (for Bayesian
    statements), ``names`` labels of its coordinates. Families of systems with unknown
    constants, the constant as a disturbance, one result per range of values and set
    membership from data: :mod:`ddma.core.system.constants` (CR-4).
    """

    support: Any = None
    prior: Any = None
    names: tuple = ()
    note: str = ""

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "unknown_constants",
            "support": _describe(self.support),
            "prior": _describe(self.prior),
            "names": list(self.names),
            "note": self.note,
        }


# --------------------------------------------------------------------------- record
#: fields of a :class:`~ddma.core.TransitionData` that a measurement may concern
DATA_FIELDS = ("states", "inputs", "successors", "outputs", "successor_outputs")


@dataclass(frozen=True, eq=False)
class Sampling:
    """How a data set was drawn.

    - ``scheme``: a registered kind (:func:`sampling_schemes`): ``"unknown"`` (default),
      ``"iid"``, ``"per_cell"``, ``"trajectory"``, ``"exchangeable"``, ``"designed"``, ...
    - ``laws``: the laws the points were drawn from, by role: ``"z"`` the law :math:`\\mu`
      of :math:`z_i = (x_i, u_i)` of i.i.d. data, ``"x0"`` and ``"u"`` the laws of the
      initial states and of the inputs of trajectories, ... (any object with
      ``sample(rng, n)``; :class:`SetLaw`, :class:`ProductLaw`, :class:`ImageLaw`).
    - ``disturbance``: how :math:`w` was drawn for the data (an
      :class:`~ddma.core.Uncertainty`: support, and law when known).
    - ``measured``: the data fields read through the measurement noise :math:`v`
      (default: the measured outputs; the states are exact).
    - ``measurement_noise``: the :class:`~ddma.core.Uncertainty` of :math:`v`.
    - ``constants``: :class:`UnknownConstants`, fixed over the data set.
    - ``period``: the sampling period :math:`\\tau` when the data are samples of a
      continuous-time system.
    - ``frame``: the coordinate changes applied to the data since they were drawn, in
      order (names; empty: the system's own coordinates).
    - ``source``, ``note``: where the data come from, free text.

    The record describes the draw; it does not check it (ddma cannot test independence
    from a finite sample).
    """

    scheme: str = "unknown"
    laws: Mapping = field(default_factory=dict)
    disturbance: Any = None
    measured: tuple = ("outputs", "successor_outputs")
    measurement_noise: Any = None
    constants: UnknownConstants | None = None
    period: float | None = None
    frame: tuple = ()
    source: str = ""
    note: str = ""

    def __post_init__(self):
        if self.scheme not in _SCHEMES:
            raise ValueError(
                f"unknown sampling scheme {self.scheme!r}; registered: {sorted(_SCHEMES)} "
                "(add one with register_sampling_scheme)"
            )
        object.__setattr__(self, "laws", MappingProxyType(dict(self.laws)))
        object.__setattr__(self, "measured", tuple(self.measured))
        object.__setattr__(self, "frame", tuple(self.frame))
        bad = set(self.measured) - set(DATA_FIELDS)
        if bad:
            raise ValueError(f"measured must name data fields {DATA_FIELDS}, got {sorted(bad)}")
        if self.period is not None:
            p = float(self.period)
            if not (np.isfinite(p) and p > 0):
                raise ValueError("the sampling period must be a positive number")
            object.__setattr__(self, "period", p)

    # ------------------------------------------------------------------ properties
    @property
    def kind(self) -> SamplingScheme:
        """The registered :class:`SamplingScheme` of this record."""
        return _SCHEMES[self.scheme]

    @property
    def independent(self) -> bool:
        """True for i.i.d. data (independent draws of one law)."""
        return self.kind.independent

    @property
    def exchangeable(self) -> bool:
        """True when the joint law is invariant under permutations of the points."""
        return self.kind.exchangeable

    @property
    def law(self):
        """The law :math:`\\mu` of :math:`z_i` (``laws["z"]``), or None."""
        return self.laws.get("z")

    @property
    def exact_states(self) -> bool:
        """True when the states and successors are exact (not read through :math:`v`)."""
        return not ({"states", "successors"} & set(self.measured))

    @property
    def error_box(self):
        """``(lo, hi)`` arrays of the box of measurement errors :math:`v` (the support of
        ``measurement_noise``), or None when no box is recorded."""
        s = getattr(self.measurement_noise, "support", None)
        if not (hasattr(s, "lo") and hasattr(s, "hi")):
            return None
        return np.array(s.lo, float).reshape(-1), np.array(s.hi, float).reshape(-1)

    def __reduce__(self):
        kw = {f: getattr(self, f) for f in self.__dataclass_fields__}
        kw["laws"] = dict(self.laws)  # a mapping proxy does not pickle
        return (_rebuild_sampling, (kw,))

    def replace(self, **changes) -> Sampling:
        """A copy with some fields changed."""
        kw = {f: getattr(self, f) for f in self.__dataclass_fields__}
        kw.update(changes)
        return Sampling(**kw)

    # ------------------------------------------------------------------ frames
    def transformed(self, state_map: Callable, input_map: Callable | None, name: str,
                    n_x: int) -> Sampling:  # fmt: skip
        """The record of the data in new coordinates :math:`\\xi = \\Phi(x)`,
        :math:`\\upsilon = \\Psi(u)` (``input_map`` None: :math:`\\Psi` the identity).

        :math:`\\Phi` and :math:`\\Psi` are bijections, measurable with measurable inverses.
        The law of :math:`z` becomes the image law :math:`\\mu \\circ (\\Phi \\times
        \\Psi)^{-1}`: an event of the new data is an event of the old ones, so a statement
        about a fresh sample carries over [elementary]; every step that turns probability
        into geometry, e.g. a uniform density on a cell, must be redone in the new frame. The
        laws of initial states (``"x0"``) and inputs (``"u"``) are mapped the same way;
        other laws are dropped (a note says so). Refused when the states are measured with
        noise (:math:`\\Phi(x + v)` is not :math:`\\Phi(x)` plus a known noise).
        """
        if not self.exact_states:
            raise ValueError(
                "the states are measured with noise; ddma does not transport the noise "
                "through a coordinate change"
            )
        phi_z = _SplitMap(state_map, input_map, int(n_x))
        laws, dropped = {}, []
        for role, law in self.laws.items():
            if role == "z":
                laws[role] = ImageLaw(law, phi_z, name)
            elif role == "x0":
                laws[role] = ImageLaw(law, state_map, name)
            elif role == "u":
                laws[role] = law if input_map is None else ImageLaw(law, input_map, name)
            else:
                dropped.append(role)
        note = self.note
        if dropped:
            extra = f"laws {sorted(dropped)} not carried into frame {name!r}"
            note = f"{note}; {extra}" if note else extra
        return self.replace(laws=laws, frame=(*self.frame, name), note=note)

    # ------------------------------------------------------------------ records
    def to_dict(self) -> dict:
        """Plain-data form (laws and sets by their description)."""
        return {
            "type": "sampling",
            "scheme": self.scheme,
            "laws": {k: _describe(v) for k, v in self.laws.items()},
            "disturbance": _describe(self.disturbance),
            "measured": list(self.measured),
            "measurement_noise": _describe(self.measurement_noise),
            "constants": _describe(self.constants),
            "period": self.period,
            "frame": list(self.frame),
            "source": self.source,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> Sampling:
        """Inverse of :meth:`to_dict` for the plain fields; laws, the disturbance, the
        noise and the constants are descriptions only, so they are not restored (the
        note says so when any was present)."""
        lost = [k for k in ("laws", "disturbance", "measurement_noise", "constants") if d.get(k)]
        note = d.get("note", "")
        if lost:
            extra = f"restored from a plain record without {', '.join(lost)}"
            note = f"{note}; {extra}" if note else extra
        return cls(
            scheme=d.get("scheme", "unknown"),
            measured=tuple(d.get("measured", ("outputs", "successor_outputs"))),
            period=d.get("period"),
            frame=tuple(d.get("frame", ())),
            source=d.get("source", ""),
            note=note,
        )

    def __repr__(self) -> str:
        bits = [self.scheme]
        if self.laws:
            bits.append(f"laws={sorted(self.laws)}")
        if self.period is not None:
            bits.append(f"period={self.period:g}")
        if self.frame:
            bits.append(f"frame={list(self.frame)}")
        if self.constants is not None:
            bits.append("unknown constants")
        return f"Sampling({', '.join(bits)})"


def _rebuild_sampling(kw):
    return Sampling(**kw)


@dataclass(frozen=True)
class _SplitMap:
    """:math:`(x, u) \\mapsto (\\Phi(x), \\Psi(u))` on rows of :math:`z = (x, u)` (picklable
    when the maps are)."""

    state_map: Callable
    input_map: Callable | None
    n_x: int

    def __call__(self, Z):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        k = Z.shape[0]
        X, U = Z[:, : self.n_x], Z[:, self.n_x :]
        if self.n_x and k:
            X = np.asarray(self.state_map(X), dtype=float).reshape(k, -1)
        if self.input_map is not None and k:
            U = np.asarray(self.input_map(U), dtype=float).reshape(k, -1)
        return np.hstack([X, U])


# --------------------------------------------------------------------------- needs
@dataclass(frozen=True)
class DataNeeds:
    """What a method needs of its data, checked by :meth:`check` and :func:`require`.

    - ``schemes``: the sampling schemes it accepts (None: any, as a worst-case model from
      given bounds); a scheme is accepted when it is listed, or when ``independent`` /
      ``exchangeable`` is asked for and the data's scheme has it.
    - ``independent``: needs i.i.d. points (scenario and PAC statements).
    - ``exchangeable``: needs exchangeable points (conformal statements).
    - ``exact_states``: needs exact states and successors (False: the method accounts for the
      error of the readings, :attr:`Sampling.error_box`).
    - ``states``: needs states at all (False for a method that learns from outputs only).
    - ``why``: the source of the need, shown in the refusal.
    """

    schemes: tuple | None = None
    independent: bool = False
    exchangeable: bool = False
    exact_states: bool = True
    states: bool = True
    why: str = ""

    def check_sampling(self, sampling: Sampling | None) -> list[str]:
        """Reasons the sampling record does not meet the needs (empty: it does)."""
        s = Sampling() if sampling is None else sampling
        out = []
        listed = self.schemes is not None and s.scheme in self.schemes
        if listed:
            pass
        elif self.independent and not s.independent:
            out.append(f"needs independent identically distributed points, got {s.scheme!r}")
        elif self.exchangeable and not s.exchangeable:
            out.append(f"needs exchangeable points, got {s.scheme!r}")
        elif (self.schemes is not None and not self.independent and not self.exchangeable
              and s.scheme not in self.schemes):  # fmt: skip
            out.append(f"needs data sampled as {list(self.schemes)}, got {s.scheme!r}")
        if self.exact_states and not s.exact_states:
            out.append("needs exact states, but the states are measured with noise")
        return out

    def check(self, data) -> list[str]:
        """Reasons the data (a :class:`~ddma.core.TransitionData`) do not meet the needs."""
        out = []
        if self.states and not data.has_states:
            out.append("needs states, but these are output-only data (measured outputs, no states)")
        out.extend(self.check_sampling(data.sampling))
        return out


#: needs of a worst-case model built from given bounds: any true transitions, exact states
#: (makdesi2024datadriven, Def. 3, Thm. 1, Prop. 8 assume only data from the map;
#: makdesi2024online, Sec. 2; ddma reads this for every worst-case model from given bounds)
ANY_TRUE_TRANSITIONS = DataNeeds(
    why="a worst-case model from given bounds holds for any true transitions "
    "(makdesi2024datadriven, Thm. 1; makdesi2024online, Sec. 2)"
)

#: as :data:`ANY_TRUE_TRANSITIONS`, for a model that accounts for states and successors read
#: with a bounded error (theory register R-0206; jin2022datadriven, Thm. 1)
ANY_TRUE_TRANSITIONS_READ = DataNeeds(
    exact_states=False,
    why="a worst-case model from given bounds holds for any true transitions read with an "
    "error in the given box (jin2022datadriven, Thm. 1)",
)

#: needs of a scenario statement (confidence over the draw of the data): i.i.d. points
#: (makdesi2024datadriven, Prop. 9; campi2008exact, Thm. 1)
INDEPENDENT_DRAWS = DataNeeds(
    independent=True,
    why="a confidence level over the draw of the data needs i.i.d. samples "
    "(makdesi2024datadriven, Prop. 9; campi2008exact, Thm. 1)",
)


def require(data, needs: DataNeeds) -> None:
    """Raise ValueError, with the reasons and their source, when ``data`` do not meet
    ``needs``."""
    reasons = needs.check(data)
    if reasons:
        why = f" ({needs.why})" if needs.why else ""
        raise ValueError("; ".join(reasons) + why)


# ----------------------------------------------------------------------------- sample limit


class SampleLimitExceeded(RuntimeError):
    """More samples were asked for than a :class:`SampleMeter` allows. Nothing is delivered and
    nothing is counted, so the caller may ask again for fewer."""


class TooFewSamples(ValueError):
    """The data are too few, or excite the system too little, for the method. The comparison
    reports it as "not applicable" when the method had used up its sample limit."""


class SampleMeter:
    """Counts the samples taken from one system and refuses any beyond ``limit``.

    One sample is one observed transition :math:`(x, u, x^+)`, whether it was recorded
    beforehand or asked from a simulator. ``limit=None`` only counts. The design is new (no
    source).

    - :meth:`charge`: count ``n`` new samples, or raise :class:`SampleLimitExceeded`;
    - :meth:`charge_recorded`: the same for the first ``n`` rows of a recorded data set, where
      rows that were handed out before are not counted again;
    - :meth:`query`: a step map that charges one sample per row;
    - :meth:`fit`: the first of several designs that the samples left can pay for.
    """

    def __init__(self, limit: int | None = None):
        if limit is not None:
            if isinstance(limit, bool) or int(limit) != limit or limit < 1:
                raise ValueError(f"the sample limit must be a whole number >= 1, got {limit!r}")
            limit = int(limit)
        self.limit = limit
        self.used = 0
        self._recorded: dict[Any, int] = {}

    @property
    def left(self) -> int | None:
        """Samples that may still be taken (``None``: no limit)."""
        return None if self.limit is None else self.limit - self.used

    def charge(self, n: int) -> None:
        """Count ``n`` new samples; raise :class:`SampleLimitExceeded`, counting nothing, when
        fewer are left."""
        n = int(n)
        if n < 0:
            raise ValueError("cannot charge a negative number of samples")
        if self.limit is not None and n > self.limit - self.used:
            raise SampleLimitExceeded(
                f"asks for {n:,} more samples after {self.used:,}; the limit is {self.limit:,}"
            )
        self.used += n

    def charge_recorded(self, source, n: int) -> None:
        """Count the first ``n`` rows of the recorded data set named ``source`` (hashable);
        only rows beyond those already counted are new."""
        new = max(0, int(n) - self._recorded.get(source, 0))
        self.charge(new)
        if new:
            self._recorded[source] = int(n)

    def query(self, step: Callable) -> Callable:
        """``step(x, u, ...)`` behind this meter: each call is charged one sample per row (the
        largest number of rows among its array arguments) before the system is asked."""

        def metered(*args, **kwargs):
            values = [np.asarray(a) for a in (*args, *kwargs.values()) if a is not None]
            self.charge(max((a.shape[0] for a in values if a.ndim > 1), default=1))
            return step(*args, **kwargs)

        return metered

    def fit(self, cost: Callable[[Any], int], designs, *, limit: int | None = None):
        """The first of ``designs`` (in order of preference) whose ``cost(design)`` in samples
        is at most what is left, and at most ``limit`` if given. Without a sample limit the
        first design, whatever it costs. Raises :class:`SampleLimitExceeded` when none fits."""
        designs = list(designs)
        if not designs:
            raise ValueError("fit needs at least one design")
        if self.limit is None:
            return designs[0]
        most = self.left if limit is None else min(self.left, int(limit))
        for d in designs:
            if cost(d) <= most:
                return d
        least = min(int(cost(d)) for d in designs)
        raise SampleLimitExceeded(
            f"needs at least {least:,} {'more ' if self.used else ''}samples where {most:,} may "
            f"be used; the limit is {self.limit:,}" + (f", {self.used:,} used" if self.used else "")
        )
